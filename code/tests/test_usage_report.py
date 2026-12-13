"""Usage accounting, run membership, the run ledger, and the submission-readiness check.

    code/.venv/bin/python -m unittest discover -s code/tests -v

build_mini_run() is the fixture: a recorded run with one request (case_03) and two attempts.
The first is a failed retry that made model calls but produced no plan. The second is the
selected final plan. The fixture also contains an unrelated experiment and a stray run
directory that must not be counted. It is built from the saved case_03 traces, so its token
counts are real.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

CODE_DIR = Path(__file__).resolve().parents[1]
RUNS = CODE_DIR / "runs"
DATASET = CODE_DIR.parent / "dataset"
sys.path.insert(0, str(CODE_DIR))

_spec = importlib.util.spec_from_file_location("evaluation_main_u", CODE_DIR / "evaluation" / "main.py")
main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main)
ur = main.ur

from campaign_agent import pricing  # noqa: E402
from campaign_agent.run_record import RunLedger, attempt_members  # noqa: E402

try:
    import imageio_ffmpeg  # noqa: F401
    HAVE_FFMPEG = True
except ImportError:
    HAVE_FFMPEG = False
try:
    import anthropic  # noqa: F401
    HAVE_SDK = True
except ImportError:
    HAVE_SDK = False


def _events(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def _calls(path):
    return [e for e in _events(path) if e["type"] == "model_call"]


def _usage_from_trace(path):
    u = {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0,
         "cache_read_input_tokens": 0}
    for e in _calls(path):
        u["model_calls"] += 1
        for k in list(u)[1:]:
            u[k] += e["usage"][k]
    return u


def build_mini_run(tmp: Path) -> dict:
    root = Path(tmp) / "mini-run"
    with (DATASET / "sample_marketing_requests.csv").open(newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["case_id"] == "case_03"]
    reqs = Path(tmp) / "requests.csv"
    with reqs.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    ledger = RunLedger(root, "mini-run", "scored", reqs)

    # Attempt 1: a retry that failed after its model calls (no plan, run_end status error).
    a1 = ledger.new_attempt("case_03")
    ev = [e for e in _events(RUNS / "case_03_attempt1" / "trace.jsonl") if e["type"] != "run_end"]
    ev.append({"type": "run_end", "status": "error", "error": "RuntimeError('simulated')"})
    (a1 / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev), encoding="utf-8")
    (a1 / "usage.json").write_text(json.dumps(_usage_from_trace(a1 / "trace.jsonl")))
    ledger.finish_attempt(a1, "error", "simulated")

    # Attempt 2: the selected final plan.
    a2 = ledger.new_attempt("case_03")
    for f in ("trace.jsonl", "plan.json", "plan.csv", "usage.json"):
        shutil.copy(RUNS / "case_03" / f, a2 / f)
    ledger.finish_attempt(a2, "completed")
    ledger.select_final("case_03", a2)

    # Not part of this run: an experiment from another run, and a stray directory with a trace.
    other = RunLedger(root / "experiments", "probe-experiment", "experiment")
    x = other.new_attempt("case_03")
    for f in ("trace.jsonl", "plan.json", "plan.csv", "usage.json"):
        shutil.copy(RUNS / "case_01" / f, x / f)
    stray = root / "stray"
    shutil.copytree(RUNS / "case_01", stray)

    out = Path(tmp) / "output.csv"
    shutil.copy(a2 / "plan.csv", out)
    return {"root": root, "selection": root / "selection.json", "requests": reqs, "output": out, "a1": a1, "a2": a2}


class CostArithmeticTest(unittest.TestCase):
    U = {"input_tokens": 10, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 1000, "output_tokens": 5}

    def test_cache_fields_each_counted_once(self):
        acc = ur._zero()
        ur._add(acc, self.U, 1.0)
        acc = ur._finish(acc)
        self.assertEqual(acc["total_input_tokens"], 1110)  # not 2210: input_tokens already excludes cache
        self.assertEqual(acc["total_tokens"], 1115)
        cost, notes = pricing.call_cost("claude-opus-5-5", self.U)
        self.assertAlmostEqual(cost, (10 * 4 + 5 * 20 + 100 * 5 + 1000 * 0.20) / 1e6)
        self.assertEqual(notes, ["cache-write TTL not recorded; counted as 5-minute writes"])

    def test_ttl_breakdown_splits_rather_than_adds(self):
        u = dict(self.U, cache_creation={"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 0})
        acc = ur._finish((lambda a: (ur._add(a, u, 0.0), a)[1])(ur._zero()))
        self.assertEqual(acc["total_input_tokens"], 1110)
        self.assertEqual(pricing.call_cost("claude-opus-5-5", u)[0], pricing.call_cost("claude-opus-5-5", self.U)[0])

    def test_unpriced_usage_is_missing_not_zero(self):
        self.assertIsNone(pricing.call_cost("claude-unknown-model", self.U)[0])
        u = dict(self.U, cache_creation={"ephemeral_5m_input_tokens": 40, "ephemeral_1h_input_tokens": 60})
        self.assertIsNone(pricing.call_cost("claude-opus-5-5", u)[0])
        self.assertIsNone(pricing.call_cost("claude-opus-5-5", dict(self.U, speed="fast"))[0])


class SampleUsageTest(unittest.TestCase):
    def test_sample_totals_match_saved_traces(self):
        u = ur.collect(RUNS / "sample_selection.json")
        self.assertTrue(u["complete"], u["problems"])
        self.assertEqual(len(u["attempts"]), 3)
        self.assertEqual(u["requests_in_run"], 2)
        traces = [RUNS / d / "trace.jsonl" for d in ("case_01", "case_03", "case_03_attempt1")]
        self.assertEqual(u["overall"]["model_calls"], sum(len(_calls(t)) for t in traces))
        self.assertEqual(u["overall"]["output_tokens"], sum(_usage_from_trace(t)["output_tokens"] for t in traces))
        saved = sum(json.loads((t.parent / "usage.json").read_text())["estimated_cost_usd"] for t in traces)
        self.assertAlmostEqual(u["overall"]["estimated_cost_usd"], saved, places=3)
        self.assertTrue(any("legacy selection" in n for n in u["notes"]))

    def test_listing_the_same_run_twice_counts_it_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            shutil.copytree(RUNS / "case_03", root / "case_03")
            (root / "sel.json").write_text(json.dumps({
                "final": {"case_03": "case_03"}, "earlier": [{"case_id": "case_03", "run": "case_03"}]}))
            u = ur.collect(root / "sel.json")
            self.assertEqual(u["overall"]["model_calls"], len(_calls(RUNS / "case_03" / "trace.jsonl")))


class MiniRunTest(unittest.TestCase):
    """One request, a failed retry plus a final attempt, one selected plan, unrelated runs present."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.fx = build_mini_run(Path(self._tmp.name))

    def test_usage_includes_both_attempts_once_and_divides_by_one_request(self):
        u = ur.collect(self.fx["selection"])
        self.assertTrue(u["complete"], u["problems"])
        n1, n2 = len(_calls(self.fx["a1"] / "trace.jsonl")), len(_calls(self.fx["a2"] / "trace.jsonl"))
        self.assertEqual(u["overall"]["model_calls"], n1 + n2)
        self.assertEqual(sorted(a["role"] for a in u["attempts"]), ["final", "superseded"])
        self.assertEqual(sorted(a["status"] for a in u["attempts"]), ["completed", "error"])
        self.assertEqual(u["requests_in_run"], 1)
        self.assertEqual(u["per_request"]["model_calls"], n1 + n2)
        self.assertAlmostEqual(u["per_request"]["estimated_cost_usd"], u["overall"]["estimated_cost_usd"], places=6)

    def test_unrelated_runs_are_excluded(self):
        u = ur.collect(self.fx["selection"])
        dirs = {a["dir"] for a in u["attempts"]}
        self.assertEqual(dirs, {str(self.fx["a1"].resolve()), str(self.fx["a2"].resolve())})
        why = " ".join(e["why"] for e in u["excluded"])
        self.assertIn("probe-experiment", why)
        self.assertIn("no attempt.json", why)

    def test_duplicate_request_ids_are_counted_once(self):
        shutil.copy(self.fx["a2"] / "trace.jsonl", self.fx["a1"] / "trace.jsonl")
        (self.fx["a1"] / "usage.json").unlink()
        u = ur.collect(self.fx["selection"])
        self.assertEqual(u["overall"]["model_calls"], len(_calls(self.fx["a2"] / "trace.jsonl")))
        self.assertTrue(any("counted once" in n for n in u["notes"]))

    def test_missing_or_disagreeing_usage_is_incomplete(self):
        (self.fx["a1"] / "usage.json").write_text(json.dumps({"model_calls": 1}))
        self.assertTrue(any("disagrees" in p for p in ur.collect(self.fx["selection"])["problems"]))
        (self.fx["a1"] / "trace.jsonl").unlink()
        u = ur.collect(self.fx["selection"])
        self.assertFalse(u["complete"])
        self.assertTrue(any("no trace.jsonl" in p for p in u["problems"]))

    def test_interrupted_trace_is_incomplete(self):
        t = self.fx["a1"] / "trace.jsonl"
        t.write_text("".join(json.dumps(e) + "\n" for e in _events(t) if e["type"] != "run_end"))
        self.assertTrue(any("interrupted" in p for p in ur.collect(self.fx["selection"])["problems"]))

    @unittest.skipUnless(HAVE_FFMPEG, "needs imageio-ffmpeg (use code/.venv)")
    def test_one_verdict_for_the_selected_plan(self):
        r = main.batch(None, self.fx["selection"], output_csv=self.fx["output"])
        self.assertEqual(len(r["verdicts"]), 1)
        v = r["verdicts"][0]
        self.assertEqual(Path(v["run_dir"]), self.fx["a2"].resolve())
        self.assertEqual(v["status"], "pass")
        self.assertTrue(r["output_coverage"]["ok"], r["output_coverage"])

    @unittest.skipUnless(HAVE_FFMPEG, "needs imageio-ffmpeg (use code/.venv)")
    def test_final_builds_both_reports_and_readiness_passes(self):
        ev, us = Path(self._tmp.name) / "evaluation.md", Path(self._tmp.name) / "usage_report.md"
        res = main.final(self.fx["selection"], self.fx["output"], ev, us)
        self.assertTrue(res["readiness"]["ok"], res["readiness"]["problems"])
        text = ev.read_text()
        for part in ("**Evidence retrieval:**", "**Reasoning:**", "**Decision:**", "**Not assessed:**"):
            self.assertEqual(text.count(part), 1, part)  # one verdict, each covering all four
        self.assertIn("superseded", us.read_text())
        # A different output.csv makes both reports stale.
        self.fx["output"].write_text(self.fx["output"].read_text() + "\n")
        stale = main.check_submission(ev, us, self.fx["output"])
        self.assertFalse(stale["ok"])
        self.assertTrue(any("different output.csv" in p for p in stale["problems"]))

    def test_final_refuses_sample_selection(self):
        with self.assertRaises(ValueError):
            main.final(RUNS / "sample_selection.json", self.fx["output"], Path(self._tmp.name) / "e.md",
                       Path(self._tmp.name) / "u.md")


class ReadinessTest(unittest.TestCase):
    def _check(self, ev_text, us_text):
        with tempfile.TemporaryDirectory() as tmp:
            ev, us, out = Path(tmp) / "e.md", Path(tmp) / "u.md", Path(tmp) / "output.csv"
            ev.write_text(ev_text)
            us.write_text(us_text)
            out.write_text("x\n")
            return main.check_submission(ev, us, out)

    def test_current_canonical_files_are_judged_by_their_own_status(self):
        """Pending notices are rejected; generated reports pass only if every report is complete."""
        res = main.check_submission()
        metas = [ur.read_meta(path.read_text()) for path in (main.EVALUATION_MD, main.USAGE_MD)]
        if any(m.get("status") == "pending" for m in metas):
            self.assertFalse(res["ok"])
            self.assertTrue(any("pending" in p for p in res["problems"]))
            return
        incomplete = [m["report"] for m in metas if not m.get("complete")]
        if incomplete:
            self.assertFalse(res["ok"])
            for r in incomplete:
                self.assertTrue(any("marked incomplete" in p for p in res["problems"]), res["problems"])

    def test_empty_files_rejected(self):
        self.assertTrue(any("empty" in p for p in self._check("", "")["problems"]))

    def test_sample_reports_rejected(self):
        ev = (CODE_DIR / "evaluation" / "sample_evaluation.md").read_text()
        us = (CODE_DIR / "evaluation" / "sample_usage_report.md").read_text()
        probs = self._check(ev, us)["problems"]
        self.assertTrue(any("labelled SAMPLE" in p for p in probs), probs)

    def test_incomplete_accounting_rejected(self):
        meta = {"label": "SCORED", "kind": "scored", "run_id": "r", "selection_sha256": "s"}
        ev = ur.report_meta(dict(meta, report="evaluation", complete=True))
        us = ur.report_meta(dict(meta, report="usage", complete=False))
        self.assertIn("u.md: marked incomplete", self._check(ev, us)["problems"])


class LedgerTest(unittest.TestCase):
    def test_attempts_are_numbered_and_membership_is_by_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            led = RunLedger(Path(tmp) / "r", "run-a")
            a1, a2 = led.new_attempt("case_9"), led.new_attempt("case_9")
            self.assertEqual((a1.name, a2.name), ("attempt_01", "attempt_02"))
            led.select_final("case_9", a2)
            self.assertEqual(json.loads((led.root / "selection.json").read_text())["final"], {"case_9": "case_9/attempt_02"})
            RunLedger(Path(tmp) / "r" / "x", "run-b").new_attempt("case_9")
            members, excluded = attempt_members(Path(tmp) / "r", "run-a")
            self.assertEqual(sorted(m.name for m in members), ["attempt_01", "attempt_02"])
            self.assertEqual(len(excluded), 1)
            with self.assertRaises(ValueError):
                RunLedger(Path(tmp) / "r", "run-c")

    @unittest.skipUnless(HAVE_SDK, "anthropic SDK not installed (use code/.venv)")
    def test_failed_attempt_keeps_its_usage_and_never_overwrites(self):
        from campaign_agent.agent import AgentRunError, run_agent

        usage = SimpleNamespace(input_tokens=7, output_tokens=3, cache_creation_input_tokens=11,
                                cache_read_input_tokens=13)
        first = SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="t1", name="get_request_and_brief",
                                                         input={}, to_dict=lambda: {"type": "tool_use"})],
                                stop_reason="tool_use", usage=usage, model="claude-opus-5-5",
                                _request_id="req_1", stop_details=None)
        calls = []

        class Flaky:
            def create(self, **kw):
                calls.append(1)
                if len(calls) == 1:
                    return first
                raise ConnectionError("network down")

        client = SimpleNamespace(beta=SimpleNamespace(messages=Flaky()))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AgentRunError) as cm:
                run_agent("case_01", Path(tmp), client=client)
            self.assertEqual(cm.exception.usage["model_calls"], 1)
            self.assertEqual(cm.exception.usage["cache_read_input_tokens"], 13)
            end = _events(Path(tmp) / "trace.jsonl")[-1]
            self.assertEqual((end["type"], end["status"]), ("run_end", "error"))
            with self.assertRaises(FileExistsError):
                run_agent("case_01", Path(tmp), client=client)


if __name__ == "__main__":
    unittest.main()


class ProviderReconciliationTest(unittest.TestCase):
    """provider_reconciliation.json resolves lost requests only when every window balances exactly."""

    MODEL = "claude-opus-5-5"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.fx = build_mini_run(Path(self._tmp.name))
        # Attempt 1 ends in a timeout: a request was sent and no response arrived.
        t = self.fx["a1"] / "trace.jsonl"
        ev = [e for e in _events(t) if e["type"] != "run_end"]
        ev.append({"type": "run_end", "status": "error", "error": "APITimeoutError('Request timed out.')"})
        t.write_text("".join(json.dumps(e) + "\n" for e in ev), encoding="utf-8")
        self.unrecorded = {"model": self.MODEL, "requests": 2, "uncached_input_tokens": 4, "cache_write_5m_tokens": 1500,
                           "cache_write_1h_tokens": 0, "cache_read_input_tokens": 900, "output_tokens": 700}

    def _provider_minutes(self, extra_minute):
        """Per-minute usage as the provider would report it: the traced calls plus the unrecorded requests."""
        by = {}
        for a in (self.fx["a1"], self.fx["a2"]):
            evs = _events(a / "trace.jsonl")
            for t, e in zip(ur.call_times(evs), [e for e in evs if e["type"] == "model_call"]):
                self.assertIsNotNone(t)
                k = t.strftime("%Y-%m-%dT%H:%MZ")
                r = by.setdefault(k, {"minute": k, "model": self.MODEL, "requests": 0, "uncached_input_tokens": 0,
                                      "cache_write_5m_tokens": 0, "cache_write_1h_tokens": 0,
                                      "cache_read_input_tokens": 0, "output_tokens": 0})
                u = e["usage"]
                r["requests"] += 1
                r["uncached_input_tokens"] += u["input_tokens"]
                r["cache_write_5m_tokens"] += u["cache_creation_input_tokens"]
                r["cache_read_input_tokens"] += u["cache_read_input_tokens"]
                r["output_tokens"] += u["output_tokens"]
        r = by.setdefault(extra_minute, dict(self.unrecorded, minute=extra_minute, requests=0, uncached_input_tokens=0,
                                             cache_write_5m_tokens=0, cache_read_input_tokens=0, output_tokens=0))
        for f in ("requests", "uncached_input_tokens", "cache_write_5m_tokens", "cache_read_input_tokens", "output_tokens"):
            r[f] += self.unrecorded[f]
        return sorted(by.values(), key=lambda r: r["minute"])

    def _write(self, **over):
        times = [t for a in (self.fx["a1"], self.fx["a2"]) for t in ur.call_times(_events(a / "trace.jsonl"))]
        lo, hi = min(times), max(times)
        minute = (lo).strftime("%Y-%m-%dT%H:%MZ")
        rec = {"run_id": "mini-run", "source": {"endpoint": "test"},
               "provider_minutes": self._provider_minutes(minute),
               "check_windows": [[(lo - ur.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%MZ"),
                                  (hi + ur.timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%MZ")]],
               "unrecorded_billed": [dict(self.unrecorded, minute=minute, attributed_to=[
                   {"case_id": "case_03", "attempt": "attempt_01", "requests": 2, "what": "lost call and its retry"}])],
               "per_call_split": "per minute only"}
        rec.update(over)
        (self.fx["root"] / ur.RECONCILIATION).write_text(json.dumps(rec), encoding="utf-8")
        return rec

    def test_without_provider_records_the_lost_call_stays_unknown(self):
        u = ur.collect(self.fx["selection"])
        self.assertFalse(u["complete"])
        self.assertEqual([c["status"] for c in u["unknown_calls"]], ["unknown"])
        self.assertIsNone(u["reconciliation"])

    def test_balanced_records_resolve_the_lost_call_and_add_billed_usage(self):
        self._write()
        u = ur.collect(self.fx["selection"])
        self.assertTrue(u["complete"], u["problems"])
        [c] = u["unknown_calls"]
        self.assertEqual((c["status"], c["provider_requests"]), ("billed (provider-confirmed)", 2))
        cost, _ = pricing.call_cost(self.MODEL, ur._as_raw(self.unrecorded))
        cf = u["reconciliation"]["confirmed"]
        self.assertEqual((cf["model_calls"], cf["output_tokens"]), (2, 700))
        self.assertAlmostEqual(cf["estimated_cost_usd"], cost, places=6)  # cost computed here, never taken from the file
        self.assertEqual(u["billed_total"]["model_calls"], u["overall"]["model_calls"] + 2)
        self.assertAlmostEqual(u["billed_total"]["estimated_cost_usd"], u["overall"]["estimated_cost_usd"] + cost, places=5)
        self.assertEqual(u["unknown_exposure_usd_max"], 0)  # nothing left unknown
        self.assertTrue(any("balances" in n for n in u["notes"]))
        md = ur.render(u, "TEST", "cmd", {"label": "TEST"})
        self.assertIn("provider-confirmed", md)
        self.assertIn("Total billed usage for the run", md)
        self.assertNotIn("## Calls with unknown usage", md)

    def test_a_window_off_by_one_token_keeps_the_report_incomplete(self):
        rec = self._write()
        rec["provider_minutes"][0]["output_tokens"] += 1
        (self.fx["root"] / ur.RECONCILIATION).write_text(json.dumps(rec), encoding="utf-8")
        u = ur.collect(self.fx["selection"])
        self.assertFalse(u["complete"])
        self.assertTrue(any("does not balance" in p for p in u["problems"]))
        self.assertEqual([c["status"] for c in u["unknown_calls"]], ["unknown"])
        self.assertIsNone(u["billed_total"])

    def test_attribution_that_does_not_add_up_or_names_another_attempt_is_rejected(self):
        self._write(unrecorded_billed=[dict(self.unrecorded, minute=self._write()["unrecorded_billed"][0]["minute"],
                                            attributed_to=[{"case_id": "case_03", "attempt": "attempt_01", "requests": 1}])])
        self.assertTrue(any("attributes 1" in p for p in ur.collect(self.fx["selection"])["problems"]))
        rec = self._write()
        rec["unrecorded_billed"][0]["attributed_to"][0]["attempt"] = "attempt_09"
        (self.fx["root"] / ur.RECONCILIATION).write_text(json.dumps(rec), encoding="utf-8")
        self.assertTrue(any("not an attempt of this run" in p for p in ur.collect(self.fx["selection"])["problems"]))

    def test_records_for_another_run_are_refused(self):
        self._write(run_id="some-other-run")
        u = ur.collect(self.fx["selection"])
        self.assertFalse(u["complete"])
        self.assertTrue(any("is for run" in p for p in u["problems"]))

    @unittest.skipUnless((RUNS / "scored-2026-12" / ur.RECONCILIATION).is_file(), "scored run not present")
    def test_scored_run_reconciles(self):
        u = ur.collect(RUNS / "scored-2026-12" / "selection.json")
        self.assertTrue(u["complete"], u["problems"][:3])
        self.assertEqual(u["overall"]["model_calls"], 2038)
        self.assertEqual(u["reconciliation"]["confirmed"]["model_calls"], 12)
        self.assertEqual(sorted((c["case_id"], c["provider_requests"]) for c in u["unknown_calls"]),
                         [("case_465", 3), ("case_466", 3), ("case_467", 3)])
        self.assertEqual(sum("balances" in n for n in u["notes"]), 3)
