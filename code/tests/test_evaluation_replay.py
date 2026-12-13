"""Offline evaluator runner (code/evaluation/replay.py) against the saved case_01 run.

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
RUN = CODE_DIR / "runs" / "case_01"
SCRIPT = CODE_DIR / "evaluation" / "replay.py"

_spec = importlib.util.spec_from_file_location("replay", SCRIPT)
replay = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(replay)
cc = replay.cc

try:
    import imageio_ffmpeg  # noqa: F401  (verifier reads video duration for timestamp checks)
    HAVE_FFMPEG = True
except ImportError:
    HAVE_FFMPEG = False


def _hashes(d: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir()) if p.is_file()}


def _run_cli(*args):
    # Block the Anthropic SDK in the child: any attempt to import it (and so call a model) raises.
    boot = ("import sys, runpy; sys.modules['anthropic'] = None; "
            f"sys.argv = {[str(SCRIPT), *map(str, args)]!r}; runpy.run_path({str(SCRIPT)!r}, run_name='__main__')")
    return subprocess.run([sys.executable, "-c", boot], capture_output=True, text=True)


@unittest.skipUnless(HAVE_FFMPEG, "needs imageio-ffmpeg (use code/.venv)")
class ReplaySavedRunTest(unittest.TestCase):
    def test_case_01_replay_is_offline_and_leaves_run_unchanged(self):
        before = _hashes(RUN)
        proc = _run_cli("case_01", RUN)
        self.assertEqual(_hashes(RUN), before)
        v = json.loads(proc.stdout)
        self.assertEqual(v["case_id"], "case_01")
        self.assertEqual(v["model_calls"], 0)
        self.assertEqual(v["problems"], [])
        self.assertGreaterEqual(v["checks_run"], len(v["checks"]))  # verify_row plus cross-campaign checks
        self.assertGreater(len(v["checks"]), 0)
        self.assertEqual(v["failed"], len(v["failures"]))
        self.assertEqual(v["status"], "fail" if v["failures"] else "pass")
        self.assertEqual(proc.returncode, replay.EXIT[v["status"]])
        for name in replay.REQUIRED_ARTIFACTS:
            self.assertEqual(v["artifacts"][name]["sha256"], before[name])

    def test_checks_are_the_verifier_output_as_is(self):
        from campaign_agent.output import read_rows
        from campaign_agent.verify import verify_row
        expected = verify_row(read_rows(RUN / "plan.csv")[0])
        v = replay.replay("case_01", RUN)
        self.assertEqual([(c["check"], c["ok"]) for c in v["checks"]], [(c["check"], bool(c["ok"])) for c in expected])

    def test_failure_is_located(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            shutil.copytree(RUN, run)
            with (run / "plan.csv").open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            rows[0]["unallocated_budget_usd"] = str(float(rows[0]["unallocated_budget_usd"]) + 1)
            with (run / "plan.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            v = replay.replay("case_01", run)
            self.assertEqual(v["status"], "fail")
            budget = [f for f in v["failures"] if f["check"].startswith("budget")]
            self.assertTrue(budget)
            self.assertEqual(budget[0]["location"]["field"], "allocations_json")
            self.assertEqual(v["checks"][budget[0]["index"]]["check"], budget[0]["check"])


def _copy_run(tmp):
    run = Path(tmp) / "run"
    shutil.copytree(RUN, run)
    return run


def _edit_plan(run, mutate):
    with (run / "plan.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    refs = json.loads(rows[0]["evidence_refs_json"])
    mutate(rows[0], refs)
    rows[0]["evidence_refs_json"] = json.dumps(refs, separators=(",", ":"), ensure_ascii=False)
    with (run / "plan.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _edit_trace(run, mutate_event):
    lines = (run / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    out = []
    for l in lines:
        e = mutate_event(json.loads(l))
        if e is not None:
            out.append(json.dumps(e, ensure_ascii=False))
    (run / "trace.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")


class CrossCampaignChecksTest(unittest.TestCase):
    """New coverage: ad-limit aggregate and the snapshot/subject parts of source support."""

    def setUp(self):
        from campaign_agent import data
        self.conn = data.open_dataset(data.dataset_dir())
        self.addCleanup(self.conn.close)

    def test_ad_limit_aggregate_sums_lines_sharing_a_limit(self):
        lim = self.conn.execute("SELECT * FROM ad_limits.ad_limits WHERE max_spend_usd > 10 "
                                "ORDER BY limit_id LIMIT 1").fetchone()
        line = lambda amt: {"ad_variant_id": lim["ad_id"], "scope": {"scope_id": lim["scope_id"]}, "allocation_usd": amt}
        half = lim["max_spend_usd"] / 2
        over = cc.ad_limit_aggregate({"allocations_json": [line(half), line(half + 1)]}, self.conn, lim["reported_on"])
        self.assertEqual([c["ok"] for c in over], [False])
        self.assertIn(lim["limit_id"], over[0]["detail"])
        within = cc.ad_limit_aggregate({"allocations_json": [line(half), line(half)]}, self.conn, lim["reported_on"])
        self.assertEqual([c["ok"] for c in within], [True])
        # Before the limit was reported there is nothing to resolve at the cutoff.
        early = cc.ad_limit_aggregate({"allocations_json": [line(half), line(half + 1)]}, self.conn, "2000-01-01")
        self.assertEqual([c["ok"] for c in early], [True])
        # A pair funded once is left to verify_row's per-line check.
        self.assertEqual(cc.ad_limit_aggregate({"allocations_json": [line(1)]}, self.conn, lim["reported_on"]), [])

    def test_superseded_snapshot_does_not_support(self):
        pair = self.conn.execute(
            "SELECT a.report_id AS old, b.report_id AS new, b.reported_on AS as_of FROM outcome_reports.outcome_reports a "
            "JOIN outcome_reports.outcome_reports b ON a.delivery_id=b.delivery_id AND a.event=b.event "
            "AND a.reported_on<b.reported_on ORDER BY a.report_id LIMIT 1").fetchone()
        self.assertIsNotNone(pair)
        row = lambda rid: {"evidence_refs_json": [{"source_id": rid, "detail": "count"}]}
        stale = cc.source_support(row(pair["old"]), [], self.conn, pair["as_of"])[0]
        self.assertFalse(stale["parts"]["latest_snapshot"]["ok"])
        self.assertIn(pair["new"], stale["parts"]["latest_snapshot"]["detail"])
        self.assertTrue(cc.source_support(row(pair["new"]), [], self.conn, pair["as_of"])[0]["parts"]["latest_snapshot"]["ok"])

    def test_detail_naming_another_ad_does_not_support(self):
        d = self.conn.execute("SELECT delivery_id, ad_id, scope_id FROM delivery_report.delivery_report "
                              "ORDER BY delivery_id LIMIT 1").fetchone()
        other = self.conn.execute("SELECT ad_id FROM delivery_report.delivery_report WHERE ad_id<>? LIMIT 1",
                                  (d["ad_id"],)).fetchone()[0]
        ref = lambda detail: {"evidence_refs_json": [{"source_id": d["delivery_id"], "detail": detail}]}
        bad = cc.source_support(ref(f"{other} spend"), [], self.conn, "9999-12-31")[0]
        self.assertFalse(bad["parts"]["subject"]["ok"])
        ok = cc.source_support(ref(f"{d['ad_id']} in {d['scope_id']}, unlike {other}"), [], self.conn, "9999-12-31")[0]
        self.assertTrue(ok["parts"]["subject"]["ok"])


@unittest.skipUnless(HAVE_FFMPEG, "needs imageio-ffmpeg (use code/.venv)")
class TraceRetrievalTest(unittest.TestCase):
    def test_saved_case_01_records_were_received(self):
        v = replay.replay("case_01", RUN)
        recs = v["trace_retrieval"]["records"]
        self.assertTrue(recs)
        self.assertEqual({r["status"] for r in recs}, {"received"})
        self.assertTrue(v["trace_retrieval"]["plan_matches_trace"]["ok"])

    def _first_cited(self, run):
        plan = json.loads((run / "plan.json").read_text())
        return next(r["source_id"] for r in plan["evidence_refs"] if cc.kind_of(r["source_id"]) == "outcome-report")

    def test_record_removed_from_tool_results_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _copy_run(tmp)
            target = self._first_cited(run)

            def strip(e):
                if e.get("type") == "tool_call" and e["tool"] != "submit_plan":
                    for b in e["output"]:
                        if b.get("type") == "text":
                            b["text"] = b["text"].replace(target, "outcome-report_999999")
                return e
            _edit_trace(run, strip)
            v = replay.replay("case_01", run)
            rec = next(r for r in v["trace_retrieval"]["records"] if r["source_id"] == target)
            self.assertEqual(rec["status"], "not_retrieved")
            self.assertEqual(v["status"], "fail")

    def test_record_received_only_after_the_plan_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _copy_run(tmp)
            target = self._first_cited(run)
            events = [json.loads(l) for l in (run / "trace.jsonl").read_text().splitlines()]
            carrier = next(e for e in events if e.get("type") == "tool_call" and e["tool"] != "submit_plan"
                           and any(target in b.get("text", "") for b in e["output"]))
            moved = json.loads(json.dumps(carrier))
            _edit_trace(run, lambda e: None if e == carrier else e)
            with (run / "trace.jsonl").open("a", encoding="utf-8") as fh:  # after submit_plan
                fh.write(json.dumps(moved) + "\n")
            rec = next(r for r in cc.trace_retrieval(replay.read_rows(run / "plan.csv")[0], run)["records"]
                       if r["source_id"] == target)
            self.assertIn(rec["status"], ("not_retrieved", "referenced_only"))

    def test_trace_without_outputs_is_unverifiable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _copy_run(tmp)

            def drop(e):
                e.pop("output", None)
                return e
            _edit_trace(run, drop)
            v = replay.replay("case_01", run)
            self.assertEqual({r["status"] for r in v["trace_retrieval"]["records"]}, {"unverifiable"})
            self.assertIn("do not record tool outputs", v["unverifiable_checks"][0]["detail"])
            self.assertNotEqual(v["status"], "pass")
            self.assertNotEqual(replay.EXIT[v["status"]], 0)

    def test_record_only_in_plain_text_is_unverifiable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _copy_run(tmp)
            target = self._first_cited(run)

            def to_text(e):
                if e.get("type") == "tool_call" and e["tool"] != "submit_plan":
                    for b in e["output"]:
                        if b.get("type") == "text" and target in b["text"]:
                            b["text"] = "summary: " + b["text"]  # no longer parses as JSON
                return e
            _edit_trace(run, to_text)
            v = replay.replay("case_01", run)
            rec = next(r for r in v["trace_retrieval"]["records"] if r["source_id"] == target)
            self.assertEqual(rec["status"], "unverifiable")
            self.assertIn("non-JSON", rec["detail"])

    def test_plan_csv_differing_from_submitted_plan_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = _copy_run(tmp)
            _edit_plan(run, lambda row, refs: refs.append({"source_id": refs[0]["source_id"], "detail": "added later"}))
            v = replay.replay("case_01", run)
            self.assertFalse(v["trace_retrieval"]["plan_matches_trace"]["ok"])
            self.assertTrue(any(f["check"] == "plan.csv is the plan submitted in the trace" for f in v["failures"]))


class IncompleteRunTest(unittest.TestCase):
    def _copy_without(self, tmp, *names):
        run = Path(tmp) / "run"
        shutil.copytree(RUN, run)
        for n in names:
            (run / n).unlink()
        return run

    def test_missing_plan_is_incomplete_and_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._copy_without(tmp, "plan.csv")
            proc = _run_cli("case_01", run)
            v = json.loads(proc.stdout)
            self.assertEqual(v["status"], "incomplete")
            self.assertEqual(proc.returncode, 2)
            self.assertIn({"artifact": "plan.csv", "problem": "missing"}, v["problems"])
            self.assertFalse(v["artifacts"]["plan.csv"]["present"])
            self.assertEqual(v["checks_run"], 0)

    @unittest.skipUnless(HAVE_FFMPEG, "needs imageio-ffmpeg (use code/.venv)")
    def test_missing_trace_and_usage_still_checks_plan_but_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._copy_without(tmp, "trace.jsonl", "usage.json")
            v = replay.replay("case_01", run)
            self.assertEqual(v["status"], "incomplete")
            self.assertEqual(sorted(p["artifact"] for p in v["problems"]), ["trace.jsonl", "usage.json"])
            self.assertGreater(v["checks_run"], 0)

    def test_unfinished_trace_is_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self._copy_without(tmp)
            lines = (run / "trace.jsonl").read_text(encoding="utf-8").splitlines()
            (run / "trace.jsonl").write_text("\n".join(l for l in lines if '"run_end"' not in l) + "\n")
            _, problems = replay._artifacts(run)
            self.assertEqual([p["artifact"] for p in problems], ["trace.jsonl"])

    def test_wrong_case_id_is_incomplete(self):
        v = replay.replay("case_02", RUN)
        self.assertEqual(v["status"], "incomplete")
        self.assertIn("expected 1 row for case_02", v["problems"][0]["problem"])

    def test_missing_run_dir_is_incomplete(self):
        v = replay.replay("case_01", RUN.parent / "no_such_run")
        self.assertEqual(v["status"], "incomplete")

    def test_out_inside_run_dir_is_refused(self):
        before = _hashes(RUN)
        proc = _run_cli("case_01", RUN, "--out", RUN / "verdict.json")
        self.assertEqual(proc.returncode, 2)  # argparse usage error
        self.assertEqual(_hashes(RUN), before)


if __name__ == "__main__":
    unittest.main()
