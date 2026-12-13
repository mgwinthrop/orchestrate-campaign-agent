"""Batch evaluator, case-eval applicability, the three demonstration outcomes, and figure attribution.

    code/.venv/bin/python -m unittest discover -s code/tests -v
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = CODE_DIR / "evaluation"
RUNS = CODE_DIR / "runs"
DATASET = CODE_DIR.parent / "dataset"
SAMPLE_REQUESTS = DATASET / "sample_marketing_requests.csv"
MAIN = EVAL_DIR / "main.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


main = _load("evaluation_main", MAIN)
ce, rp, cc = main.case_evals, main.rp, main.rp.cc

try:
    import imageio_ffmpeg  # noqa: F401  (verifier reads video duration for timestamp checks)
    HAVE_FFMPEG = True
except ImportError:
    HAVE_FFMPEG = False


def _tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            h.update(str(p.relative_to(d)).encode() + p.read_bytes())
    return h.hexdigest()


def _cli(*args):
    boot = ("import sys, runpy; sys.modules['anthropic'] = None; "
            f"sys.argv = {[str(MAIN), *map(str, args)]!r}; runpy.run_path({str(MAIN)!r}, run_name='__main__')")
    return subprocess.run([sys.executable, "-c", boot], capture_output=True, text=True)


class CaseEvalApplicabilityTest(unittest.TestCase):
    def test_sample_request_gets_its_eval(self):
        req = ce.resolve_request("case_03", DATASET, SAMPLE_REQUESTS)
        self.assertEqual([Path(m.__file__).name for m in ce.applicable(req)], ["case_03.py"])

    def test_scored_request_with_same_case_id_does_not_inherit_it(self):
        # A scored request that reuses the sample's case ID, built from a real scored row.
        with tempfile.TemporaryDirectory() as tmp:
            scored = next(iter(ce.read_requests(DATASET / "marketing_requests.csv").values()))
            scored["case_id"] = "case_03"
            path = Path(tmp) / "marketing_requests.csv"
            with path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(scored), lineterminator="\n")
                w.writeheader()
                w.writerow(scored)
            req = ce.resolve_request("case_03", Path(tmp))
            self.assertEqual(req["requests_file"], "marketing_requests.csv")
            self.assertEqual(ce.applicable(req), [])

    def test_identical_case_id_and_file_but_changed_request_does_not_match(self):
        req = ce.resolve_request("case_03", DATASET, SAMPLE_REQUESTS)
        changed = dict(req["row"], budget_usd="186")
        self.assertEqual(ce.applicable(dict(req, row=changed, request_sha256=ce.request_sha256(changed))), [])
        self.assertEqual(ce.applicable(dict(req, requests_file="marketing_requests.csv")), [])

    def test_every_eval_declares_request_identity(self):
        for m in ce.all_evals():
            spec = getattr(m, "APPLIES_TO", None)
            self.assertTrue(spec and len(spec.get("request_sha256", "")) == 64, m.__file__)


@unittest.skipUnless(HAVE_FFMPEG, "needs imageio-ffmpeg (use code/.venv)")
class ThreeOutcomesTest(unittest.TestCase):
    """The same entry point (main.py replay) gives all three expected outcomes, offline."""

    @classmethod
    def setUpClass(cls):
        cls.before = _tree_hash(RUNS)
        cls.v = {}
        for run, case in (("case_01", "case_01"), ("case_03_attempt1", "case_03"), ("case_03", "case_03")):
            out = Path(tempfile.mkdtemp()) / "v.json"
            proc = _cli("replay", case, RUNS / run, "--requests", SAMPLE_REQUESTS, "--out", out)
            cls.v[run] = (proc.returncode, json.loads(out.read_text()))

    def test_saved_runs_unchanged(self):
        self.assertEqual(_tree_hash(RUNS), self.before)

    def test_starbucks_fails_on_five_citations_but_received_all_records(self):
        code, v = self.v["case_01"]
        self.assertEqual((code, v["status"], v["underlying_failures"]), (1, "fail", 5))
        self.assertTrue(all(c["cause"].startswith("evidence_refs[") for c in v["causes"]))
        recs = v["trace_retrieval"]["records"]
        self.assertEqual((len(recs), {r["status"] for r in recs}), (15, {"received"}))

    def test_target_attempt1_fails_only_on_the_cohort_check(self):
        code, v = self.v["case_03_attempt1"]
        self.assertEqual((code, v["status"]), (1, "fail"))
        self.assertEqual({f["section"] for f in v["failures"]}, {"case_checks"})
        self.assertEqual([c["cause"] for c in v["causes"]], ["case_03.py: tolerance cohort"])

    def test_corrected_target_passes_shared_and_case_checks(self):
        code, v = self.v["case_03"]
        self.assertEqual((code, v["status"]), (0, "pass"))
        self.assertEqual(v["applicable_case_evals"], ["case_03.py"])
        self.assertTrue(v["case_checks"] and all(c["ok"] for c in v["case_checks"]))


@unittest.skipUnless(HAVE_FFMPEG, "needs imageio-ffmpeg (use code/.venv)")
class BatchTest(unittest.TestCase):
    def _runs(self, tmp, selection, dirs=("case_01", "case_03", "case_03_attempt1")):
        root = Path(tmp) / "runs"
        root.mkdir()
        for d in dirs:
            shutil.copytree(RUNS / d, root / d)
        (root / "sel.json").write_text(json.dumps(selection))
        return root / "sel.json"

    def test_sample_batch_covers_every_expected_case_once(self):
        r = main.batch(SAMPLE_REQUESTS, RUNS / "sample_selection.json")
        expected = list(ce.read_requests(SAMPLE_REQUESTS))
        self.assertEqual([v["case_id"] for v in r["verdicts"]], expected)
        by = {v["case_id"]: v for v in r["verdicts"]}
        self.assertEqual((by["case_01"]["status"], by["case_03"]["status"]), ("fail", "pass"))
        self.assertEqual(by["case_02"]["status"], "incomplete")
        self.assertIn("no final run", by["case_02"]["problems"][0]["problem"])
        self.assertEqual(r["underlying_failures"], 5)
        reg = r["regressions"][0]
        self.assertTrue(reg["holds"])
        self.assertEqual(reg["causes_only_here"], ["case_03.py: tolerance cohort"])

    def test_multiple_candidates_without_selection_is_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            sel = self._runs(tmp, {"final": {"case_01": "case_01"}})
            r = main.batch(SAMPLE_REQUESTS, sel)
            by = {v["case_id"]: v for v in r["verdicts"]}
            self.assertEqual(by["case_03"]["status"], "incomplete")
            self.assertEqual(by["case_03"]["selection"]["status"], "ambiguous")
            self.assertEqual([f["finding"] for f in r["findings"]], ["ambiguous final run"])
            self.assertEqual(main.batch_exit(r), 1)  # case_01 still fails

    def test_listed_earlier_attempt_is_not_a_candidate(self):
        with tempfile.TemporaryDirectory() as tmp:
            sel = self._runs(tmp, {"final": {"case_01": "case_01"},
                                   "earlier": [{"case_id": "case_03", "run": "case_03_attempt1", "expected_status": "fail"}]})
            by = {v["case_id"]: v for v in main.batch(SAMPLE_REQUESTS, sel)["verdicts"]}
            self.assertEqual(by["case_03"]["selection"]["status"], "missing")
            self.assertIn("1 unselected candidate", by["case_03"]["problems"][0]["problem"])

    def test_missing_selected_run_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            sel = self._runs(tmp, {"final": {"case_03": "no_such_run"}}, dirs=())
            by = {v["case_id"]: v for v in main.batch(SAMPLE_REQUESTS, sel)["verdicts"]}
            self.assertEqual(by["case_03"]["status"], "incomplete")

    def test_changed_regression_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            sel = self._runs(tmp, {"final": {"case_03": "case_03"},
                                   "earlier": [{"case_id": "case_03", "run": "case_03_attempt1", "expected_status": "pass"}]})
            r = main.batch(SAMPLE_REQUESTS, sel)
            self.assertFalse(r["regressions"][0]["holds"])
            self.assertEqual(main.batch_exit(r), 1)

    def test_output_csv_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            sel = self._runs(tmp, {"final": {"case_01": "case_01", "case_03": "case_03"}})
            two = [r for r in ce.read_requests(SAMPLE_REQUESTS).values() if r["case_id"] in ("case_01", "case_03")]
            reqs = Path(tmp) / "requests.csv"
            with reqs.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(two[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(two)
            out = Path(tmp) / "output.csv"
            lines = [(RUNS / d / "plan.csv").read_text(encoding="utf-8").splitlines() for d in ("case_01", "case_03")]
            out.write_text("\n".join([lines[0][0], lines[0][1], lines[1][1]]) + "\n", encoding="utf-8")
            r = main.batch(reqs, sel, output_csv=out)
            self.assertTrue(r["output_coverage"]["ok"], r["output_coverage"])
            out.write_text("\n".join([lines[0][0], lines[0][1], lines[0][1]]) + "\n", encoding="utf-8")
            cov = main.batch(reqs, sel, output_csv=out)["output_coverage"]
            self.assertEqual((cov["ok"], cov["missing"], cov["duplicates"]), (False, ["case_03"], ["case_01"]))

    def test_report_is_labelled_and_has_one_row_per_case(self):
        r = main.batch(SAMPLE_REQUESTS, RUNS / "sample_selection.json")
        md = main.render_report(r, "SAMPLE", "cmd")
        self.assertIn("**SAMPLE report.** This is not the scored evaluation", md)
        rows = [l for l in md.splitlines() if l.startswith("| case_") and l.count("|") == 5]
        self.assertEqual(len(rows), len(ce.read_requests(SAMPLE_REQUESTS)))
        for cid in ce.read_requests(SAMPLE_REQUESTS):
            self.assertIn(f"| {cid} |", md)
        for part in ("Evidence retrieval", "Reasoning", "Decision", "Not assessed", "Comparisons", "Case-specific"):
            self.assertIn(part, md)


class SubjectAttributionTest(unittest.TestCase):
    """A two-ad comparison cited to one ad's record: valid when the record's figure sits next to
    its own ad, invalid when the record's figure is written as the other ad's result."""

    @classmethod
    def setUpClass(cls):
        from campaign_agent import data
        cls.conn = data.open_dataset(data.dataset_dir())
        # Two single-ad records of the same event and scope, from the source tables.
        cls.a, cls.b = cls.conn.execute(
            "SELECT o.report_id, o.count, d.ad_id FROM outcome_reports.outcome_reports o "
            "JOIN delivery_report.delivery_report d USING (delivery_id) "
            "WHERE o.count IS NOT NULL AND d.scope_id = (SELECT d2.scope_id FROM outcome_reports.outcome_reports o2 "
            "JOIN delivery_report.delivery_report d2 USING (delivery_id) WHERE o2.report_id = o.report_id) "
            "AND o.event = 'first_fulfilled_attributed_app_order' AND d.scope_id = 'scope_110' "
            "ORDER BY o.report_id").fetchall()[:2]
        assert cls.a["ad_id"] != cls.b["ad_id"] and cls.a["count"] != cls.b["count"]

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def _support(self, detail, cited):
        row = {"evidence_refs_json": [{"source_id": cited["report_id"], "detail": detail}]}
        return cc.source_support(row, [], self.conn, "9999-12-31")[0]

    def test_valid_two_ad_comparison(self):
        a, b = self.a, self.b
        s = self._support(f"{a['ad_id']} had {a['count']} first orders, more than {b['ad_id']}.", a)
        self.assertTrue(s["ok"], s)
        self.assertTrue(s["parts"]["figure_attribution"]["ok"])

    def test_result_assigned_to_the_other_ad_is_rejected(self):
        a, b = self.a, self.b
        s = self._support(f"{b['ad_id']} had {a['count']} first orders, more than {a['ad_id']}.", a)
        self.assertTrue(s["parts"]["subject"]["ok"])            # both ads named: the set check alone passes
        self.assertTrue(s["parts"]["figures_match"]["ok"] is None)  # not supplied here (verify_row's part)
        self.assertFalse(s["parts"]["figure_attribution"]["ok"])  # the figure is attributed to the wrong ad
        self.assertFalse(s["ok"])
        self.assertIn(b["ad_id"], s["parts"]["figure_attribution"]["detail"])

    def test_equidistant_figure_is_unverifiable(self):
        a, b = self.a, self.b
        s = self._support(f"{a['ad_id']} {a['count']} {b['ad_id']}", a)
        self.assertIsNone(s["parts"]["figure_attribution"]["ok"])

    def test_limitation_is_in_every_verdict(self):
        self.assertTrue(any(n["check"].startswith("figure attribution") for n in cc.NOT_ASSESSED))


if __name__ == "__main__":
    unittest.main()
