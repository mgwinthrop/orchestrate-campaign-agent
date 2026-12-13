"""code/main.py end to end, offline: a scripted client double stands in for the Messages API.

    code/.venv/bin/python -m unittest discover -s code/tests -v

The fixture is three sample requests (case_01, case_02, case_03) in a temporary requests
file. The double answers each attempt with two calls: read the request, then submit a
plan. It can fail a chosen call, or answer as a different model.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET = CODE_DIR.parent / "dataset"
RUNS = CODE_DIR / "runs"
sys.path.insert(0, str(CODE_DIR))

try:
    import anthropic  # noqa: F401
    import imageio_ffmpeg  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CASES = ["case_01", "case_02", "case_03"]


class _Block(SimpleNamespace):
    def to_dict(self):
        return dict(self.__dict__)


class FakeAPI:
    """Test double for client.beta.messages. Counts every create() invocation."""

    def __init__(self, fail=None, model_for=None, bad_submits=None, fail_with=ConnectionError):
        self.bad_submits = dict(bad_submits or {})  # case_id -> how many submits carry an unsupported figure
        self.fail_with = fail_with
        self.submits = {}
        self.models_requested = []
        self.invocations = 0
        self.by_case = {}
        self.fail = dict(fail or {})        # case_id -> invocation number (per case) that raises, once
        self.model_for = model_for or {}    # case_id -> model name to answer as
        self.beta = SimpleNamespace(messages=self)

    def create(self, **kw):
        self.invocations += 1
        self.models_requested.append(kw["model"])
        case = re.search(r"Case (case_\d+)", kw["messages"][0]["content"]).group(1)
        n = self.by_case[case] = self.by_case.get(case, 0) + 1
        if self.fail.get(case) == n:
            del self.fail[case]
            raise self.fail_with(f"simulated network failure on {case} call {n}")
        turn = len([m for m in kw["messages"] if m["role"] == "assistant"]) + 1
        if turn == 1:
            blocks = [_Block(type="tool_use", id=f"toolu_{self.invocations}", name="get_request_and_brief", input={})]
        else:
            with (DATASET / "sample_marketing_requests.csv").open(newline="", encoding="utf-8") as fh:
                budget = float(next(r for r in csv.DictReader(fh) if r["case_id"] == case)["budget_usd"])
            k = self.submits[case] = self.submits.get(case, 0) + 1
            detail = "The request, with 987654 orders." if k <= self.bad_submits.get(case, 0) else "The request."
            plan = {"allocations": [], "unallocated_budget_usd": budget, "creative_recommendations": [],
                    "comparisons": [], "evidence_refs": [{"source_id": case, "detail": detail}],
                    "rationale": "Offline test plan: nothing funded."}
            blocks = [_Block(type="tool_use", id=f"toolu_{self.invocations}", name="submit_plan", input=plan)]
        usage = SimpleNamespace(input_tokens=10 * turn, output_tokens=100, cache_creation_input_tokens=1000,
                                cache_read_input_tokens=500 * (turn - 1))
        return SimpleNamespace(content=blocks, stop_reason="tool_use", usage=usage, stop_details=None,
                               model=self.model_for.get(case, kw["model"]),
                               _request_id=f"req_{self.invocations:04d}")


def _tree(d: Path) -> dict:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


@unittest.skipUnless(HAVE_DEPS, "needs the anthropic SDK and imageio-ffmpeg (use code/.venv)")
class BatchEntryPointTest(unittest.TestCase):
    def setUp(self):
        self.main = _load("code_main", CODE_DIR / "main.py")
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        with (DATASET / "sample_marketing_requests.csv").open(newline="", encoding="utf-8") as fh:
            rows = [r for r in csv.DictReader(fh) if r["case_id"] in CASES]
        self.requests = self.tmp / "requests.csv"
        self._write_requests(rows)
        self.root = self.tmp / "runs" / "fixture-run"
        self.output = self.tmp / "output.csv"
        self.logs = []

    def _write_requests(self, rows, path=None):
        with (path or self.requests).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=self.main.REQUEST_HEADER, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    def _run(self, api, resume=False, **kw):
        return self.main.run(self.requests, self.root, "fixture-run", resume=resume, output=self.output,
                             client=api, log=self.logs.append, **kw)

    def test_interrupt_resume_retry_and_output(self):
        from campaign_agent.run_record import RunLedger
        class ConnectError(Exception):  # connect-phase failure: the request was never sent
            pass
        api = FakeAPI(fail={"case_02": 2}, fail_with=ConnectError)  # case_02's first attempt fails on its second call
        real_select = RunLedger.select_final

        def crash_once(ledger, case_id, d):
            if case_id == "case_01":
                raise KeyboardInterrupt("simulated stop between finishing and selecting")
            return real_select(ledger, case_id, d)

        with mock.patch.object(RunLedger, "select_final", crash_once):
            with self.assertRaises(KeyboardInterrupt):
                self._run(api)
        self.assertEqual(api.invocations, 2)  # case_01's two calls, then the stop
        a1 = json.loads((self.root / "case_01" / "attempt_01" / "attempt.json").read_text())
        self.assertEqual(a1["status"], "completed")
        self.assertEqual(json.loads((self.root / "selection.json").read_text())["final"], {})
        self.assertFalse(self.output.exists())

        s = self._run(api, resume=True)
        # Resume: case_01 recovered with no call; case_02 failed attempt (2 invocations, 1 answered) + retry (2);
        # case_03 (2). Exactly 6 more invocations, 8 in all.
        self.assertEqual(api.invocations, 8)
        outcomes = {r["case_id"]: r["outcome"] for r in s["results"]}
        self.assertEqual(outcomes, {"case_01": "recovered", "case_02": "completed", "case_03": "completed"})
        self.assertEqual(s["needs_attention"], [])
        self.assertTrue(s["output"]["written"])
        sel = json.loads((self.root / "selection.json").read_text())["final"]
        self.assertEqual(sel, {"case_01": "case_01/attempt_01", "case_02": "case_02/attempt_02",
                               "case_03": "case_03/attempt_01"})
        st = json.loads((self.root / "case_02" / "attempt_01" / "attempt.json").read_text())["status"]
        self.assertEqual(st, "error")

        # One row per request, in request order, equal to the selected plans.
        from campaign_agent.output import read_rows
        out = read_rows(self.output)
        self.assertEqual([r["case_id"] for r in out], CASES)
        self.assertEqual(out, [read_rows(self.root / sel[c] / "plan.csv")[0] for c in CASES])

        # A second resume changes nothing and calls nothing.
        s2 = self._run(api, resume=True)
        self.assertEqual(api.invocations, 8)
        self.assertEqual({r["outcome"] for r in s2["results"]}, {"already selected"})

        # Usage: every attempt, failed one included; 7 answered calls; 3 requests.
        ev = _load("ev_main_b", CODE_DIR / "evaluation" / "main.py")
        u = ev.ur.collect(self.root / "selection.json")
        self.assertTrue(u["complete"], u["problems"])
        self.assertEqual(u["overall"]["model_calls"], 7)
        self.assertEqual(u["requests_in_run"], 3)
        c2 = sorted((a["dir"].rsplit("/", 1)[1], a["role"], a["status"], a["usage"]["model_calls"])
                    for a in u["attempts"] if a["case_id"] == "case_02")
        self.assertEqual(c2, [("attempt_01", "superseded", "error", 1), ("attempt_02", "final", "completed", 2)])

        # The evaluator selects the same plans and agrees with output.csv.
        r = ev.batch(None, self.root / "selection.json", output_csv=self.output)
        self.assertTrue(r["output_coverage"]["ok"], r["output_coverage"])
        self.assertEqual([Path(v["run_dir"]).relative_to(self.root.resolve()).as_posix() for v in r["verdicts"]],
                         [sel[c] for c in CASES])
        self.produced = sorted(_tree(self.root))

    def test_validation_happens_before_any_call(self):
        with self.requests.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        bad = [dict(rows[0]), dict(rows[0], question=""), dict(rows[1], budget_usd="lots")]
        self._write_requests(bad)
        api = FakeAPI()
        with self.assertRaises(self.main.InputError) as cm:
            self._run(api)
        msg = str(cm.exception)
        self.assertIn("duplicate case_id", msg)
        self.assertIn("question is empty", msg)
        self.assertIn("budget_usd='lots'", msg)
        self.assertEqual(api.invocations, 0)
        self.assertFalse(self.root.exists())

    def test_resume_against_changed_input_is_refused(self):
        api = FakeAPI()
        self._run(api)
        calls = api.invocations
        with self.requests.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        rows[0]["question"] += " (edited)"
        self._write_requests(rows)
        with self.assertRaises(self.main.InputError) as cm:
            self._run(api, resume=True)
        self.assertIn("changed input", str(cm.exception))
        self.assertEqual(api.invocations, calls)
        with self.assertRaises(self.main.InputError):
            self._run(api)  # a fresh run on an existing root needs --resume

    def test_incomplete_run_keeps_existing_output_and_names_missing_cases(self):
        self.output.write_text("previous output\n")
        api = FakeAPI(fail={"case_02": 1})
        s = self._run(api, max_attempts=1)
        self.assertFalse(s["output"]["written"])
        self.assertEqual(s["output"]["missing"], ["case_02"])
        self.assertEqual([r["case_id"] for r in s["needs_attention"]], ["case_02"])
        self.assertEqual(self.output.read_text(), "previous output\n")
        # The bound holds across resumes: no further attempt, no call.
        before = api.invocations
        s = self._run(api, resume=True, max_attempts=1)
        self.assertEqual(api.invocations, before)
        self.assertEqual(s["output"]["missing"], ["case_02"])

    def test_unexpected_model_is_surfaced_and_kept(self):
        api = FakeAPI(model_for={"case_03": "claude-mystery-9"})
        s = self._run(api)
        self.assertTrue(s["output"]["written"])
        self.assertEqual({g["model"] for g in s["pricing_gaps"]}, {"claude-mystery-9"})
        self.assertTrue(any(l.startswith("PRICING GAP: case_03") for l in self.logs))
        trace = (self.root / "case_03" / "attempt_01" / "trace.jsonl").read_text()
        self.assertIn('"model": "claude-mystery-9"', trace)
        self.assertIn('"cache_creation_input_tokens": 1000', trace)
        ev = _load("ev_main_c", CODE_DIR / "evaluation" / "main.py")
        u = ev.ur.collect(self.root / "selection.json")
        self.assertFalse(u["complete"])
        self.assertTrue(any("no price for model claude-mystery-9" in p for p in u["problems"]))
        self.assertIn("claude-mystery-9", u["by_model"])

    def test_unpriced_configured_model_is_refused_before_launch(self):
        api = FakeAPI()
        with mock.patch.object(self.main, "configured_models", return_value=["claude-unpriced"]):
            with self.assertRaises(self.main.InputError):
                self._run(api)
        self.assertEqual(api.invocations, 0)
        self.assertFalse(self.root.exists())

    def test_restricted_pilot_then_unrestricted_resume(self):
        api = FakeAPI()
        s = self._run(api, case_ids=["case_03", "case_01"])
        self.assertEqual(api.invocations, 4)  # two cases, two calls each
        self.assertEqual(s["restricted_to"], ["case_01", "case_03"])  # request-file order
        self.assertFalse(s["output"]["written"])
        self.assertEqual(s["output"]["missing"], ["case_02"])
        self.assertFalse(self.output.exists())
        run_meta = json.loads((self.root / "run.json").read_text())
        import hashlib as h
        self.assertEqual(run_meta["requests_sha256"], h.sha256(self.requests.read_bytes()).hexdigest())
        self.assertFalse((self.root / "case_02").exists())  # unstarted
        s = self._run(api, resume=True)
        self.assertEqual(api.invocations, 6)  # only case_02
        self.assertEqual({r["case_id"]: r["outcome"] for r in s["results"]},
                         {"case_01": "already selected", "case_02": "completed", "case_03": "already selected"})
        self.assertTrue(s["output"]["written"])

    def test_restricted_unknown_case_is_refused_before_any_call(self):
        api = FakeAPI()
        with self.assertRaises(self.main.InputError):
            self._run(api, case_ids=["case_01", "case_999"])
        with self.assertRaises(self.main.InputError):
            self._run(api, case_ids=["case_01", "case_01"])
        self.assertEqual(api.invocations, 0)
        self.assertFalse(self.root.exists())

    def test_record_check_refuses_then_accepts_the_corrected_plan(self):
        api = FakeAPI(bad_submits={"case_01": 1})
        s = self._run(api, case_ids=["case_01"])
        self.assertEqual(api.invocations, 3)  # request, refused submit, corrected submit
        trace = [json.loads(l) for l in (self.root / "case_01" / "attempt_01" / "trace.jsonl").read_text().splitlines()]
        refused = [e for e in trace if e["type"] == "tool_call" and e["is_error"]]
        self.assertEqual(len(refused), 1)
        self.assertIn("987654", str(refused[0]["output"]))
        from campaign_agent.output import read_rows
        row = read_rows(self.root / "case_01" / "attempt_01" / "plan.csv")[0]
        self.assertEqual(row["evidence_refs_json"][0]["detail"], "The request.")
        meta = json.loads((self.root / "case_01" / "attempt_01" / "attempt.json").read_text())
        from campaign_agent.run_record import solution_fingerprint
        self.assertEqual(meta["solution_sha256"], solution_fingerprint())

    def test_unresolved_violation_fails_the_attempt_closed(self):
        api = FakeAPI(bad_submits={"case_01": 99})
        s = self._run(api, max_attempts=2)
        self.assertEqual(api.invocations, 2 * 4 + 2 * 2)  # case_01: 2 attempts x (request + 3 submits); others 2 each
        for n in ("attempt_01", "attempt_02"):
            d = self.root / "case_01" / n
            meta = json.loads((d / "attempt.json").read_text())
            self.assertEqual(meta["status"], "rejected")
            self.assertIn("blocking check", meta["error"])
            self.assertFalse((d / "plan.csv").exists())          # never accepted as a plan
            self.assertTrue((d / "usage.json").is_file())         # usage kept
        self.assertNotIn("case_01", json.loads((self.root / "selection.json").read_text())["final"])
        self.assertEqual([r["case_id"] for r in s["needs_attention"]], ["case_01"])
        self.assertFalse(s["output"]["written"])
        self.assertFalse(self.output.exists())
        self.assertEqual(s["output"]["missing"], ["case_01"])

    def test_attempt_records_route_prices_timing_and_usage(self):
        self._run(FakeAPI(), case_ids=["case_02"])
        meta = json.loads((self.root / "case_02" / "attempt_01" / "attempt.json").read_text())
        from campaign_agent.run_record import solution_fingerprint
        self.assertEqual(meta["route"]["policy"], "opus-only")
        self.assertEqual(meta["model_requested"], "claude-opus-5-5")
        self.assertEqual(meta["price_requested_usd_per_mtok"]["output"], 20.0)
        self.assertEqual(meta["prices_usd_per_mtok"], {"claude-opus-5-5": {"input": 4.0, "output": 20.0,
                                                                           "cache_write_5m": 5.0, "cache_read": 0.2}})
        self.assertIsInstance(meta["elapsed_s"], float)
        self.assertEqual(meta["usage_summary"]["model_calls"], 2)
        self.assertGreater(meta["usage_summary"]["estimated_cost_usd"], 0)
        self.assertEqual(meta["solution_sha256"], solution_fingerprint())
        trace = [json.loads(l) for l in (self.root / "case_02" / "attempt_01" / "trace.jsonl").read_text().splitlines()]
        self.assertEqual([e["type"] for e in trace].count("model_request"), 2)
        self.assertTrue(all(e.get("ts") for e in trace if e["type"] in ("model_request", "model_call", "tool_call")))

    def test_tiered_policy_escalates_to_opus_after_a_failed_lower_cost_attempt(self):
        from campaign_agent import routing
        api = FakeAPI(bad_submits={"case_01": 3})  # the first attempt's three submits all fail the checks
        with mock.patch.object(routing, "signals", lambda ev, dd=None: [] if ev["request"]["case_id"] == "case_01" else ["x"]):
            s = self._run(api, case_ids=["case_01"], policy="tiered")
        a1 = json.loads((self.root / "case_01" / "attempt_01" / "attempt.json").read_text())
        a2 = json.loads((self.root / "case_01" / "attempt_02" / "attempt.json").read_text())
        self.assertEqual((a1["route"]["tier"], a1["model_requested"], a1["status"]),
                         ("lower-cost", "claude-sonnet-5-5", "rejected"))
        self.assertEqual((a2["route"]["tier"], a2["model_requested"], a2["status"]),
                         ("escalated", "claude-opus-5-5", "completed"))
        self.assertIn("escalated: lower-cost attempt 1 ended rejected", a2["route"]["reason"])
        self.assertEqual(api.models_requested, ["claude-sonnet-5-5"] * 4 + ["claude-opus-5-5"] * 2)
        self.assertEqual(json.loads((self.root / "selection.json").read_text())["final"]["case_01"], "case_01/attempt_02")
        self.assertEqual(s["model_policy"], "tiered")

    def test_resume_keeps_the_recorded_policy(self):
        self._run(FakeAPI(), case_ids=["case_01"], policy="tiered")
        self.assertEqual(json.loads((self.root / "run.json").read_text())["model_policy"], "tiered")
        with self.assertRaises(self.main.InputError) as cm:
            self._run(FakeAPI(), resume=True, policy="opus-only")
        self.assertIn("refusing to resume", str(cm.exception))
        s = self._run(FakeAPI(), resume=True)  # no flag: the recorded policy
        self.assertEqual(s["model_policy"], "tiered")

    def test_a_run_without_a_recorded_policy_resumes_as_opus_only(self):
        self._run(FakeAPI(), case_ids=["case_01"])
        meta = json.loads((self.root / "run.json").read_text())
        meta.pop("model_policy")
        (self.root / "run.json").write_text(json.dumps(meta))  # like scored-2026-12, made before policies
        with self.assertRaises(self.main.InputError):
            self._run(FakeAPI(), resume=True, policy="tiered")
        api = FakeAPI()
        s = self._run(api, resume=True)
        self.assertEqual(s["model_policy"], "opus-only")
        self.assertEqual(set(api.models_requested), {"claude-opus-5-5"})

    def test_spend_cap_is_enforced_before_every_request(self):
        # Measure one fake call's cost, then set a cap that fits case_01 (2 calls) and case_02's first
        # call, but not its second: committed + the $0.05 minimum reservation must stay under the cap.
        probe = self.tmp / "runs" / "probe"
        self.main.run(self.requests, probe, "probe", output=self.output, client=FakeAPI(), log=self.logs.append,
                      case_ids=["case_01"])
        per_call = json.loads((probe / "case_01" / "attempt_01" / "usage.json").read_text())["estimated_cost_usd"] / 2
        cap = 3 * per_call + 0.05 - per_call / 2
        api = FakeAPI()
        s = self._run(api, max_spend_usd=cap)
        out = {r["case_id"]: r["outcome"] for r in s["results"]}
        self.assertEqual(out, {"case_01": "completed", "case_02": "needs attention", "case_03": "needs attention"})
        self.assertEqual(api.invocations, 3)  # case_01: 2 calls; case_02: 1 call, then the cap stops it
        a = json.loads((self.root / "case_02" / "attempt_01" / "attempt.json").read_text())
        self.assertEqual(a["status"], "stopped")          # cut off mid-attempt, never selected
        self.assertIn("spend cap", a["error"])
        self.assertFalse((self.root / "case_02" / "attempt_01" / "plan.csv").exists())
        self.assertNotIn("case_02", json.loads((self.root / "selection.json").read_text())["final"])
        self.assertFalse((self.root / "case_03").exists())  # no attempt started
        self.assertFalse(s["output"]["written"])
        # The refused request was never logged as sent, so it is not counted as unknown usage.
        trace = [json.loads(l) for l in (self.root / "case_02" / "attempt_01" / "trace.jsonl").read_text().splitlines()]
        self.assertEqual(sum(e["type"] == "model_request" for e in trace), sum(e["type"] == "model_call" for e in trace))
        self.assertLessEqual(s["recorded_cost_usd"], cap)

    def test_spend_cap_counts_unknown_usage_bounds_from_earlier_invocations(self):
        class ReadTimeout(Exception):
            pass
        self._run(FakeAPI(fail={"case_01": 2}, fail_with=ReadTimeout), case_ids=["case_01"], max_attempts=1)
        cap = self.main.SpendCap(self.main.RunLedger(self.root, "fixture-run"), 10.0)
        recorded = cap.recorded()
        self.assertGreater(cap.base, recorded + 0.5)  # the lost request's bound (about $1) is counted

    def test_tiered_run_json_names_its_models(self):
        self._run(FakeAPI(), case_ids=["case_01"], policy="tiered")
        meta = json.loads((self.root / "run.json").read_text())
        self.assertIsNone(meta["model"])
        self.assertEqual(meta["models"], ["claude-opus-5-5", "claude-sonnet-5-5"])
        self.root = self.tmp / "runs" / "opus"
        self.main.run(self.requests, self.root, "opus", output=self.output, client=FakeAPI(), log=self.logs.append,
                      case_ids=["case_01"])
        meta = json.loads((self.root / "run.json").read_text())
        self.assertEqual((meta["model"], meta["models"], meta["model_policy"]),
                         ("claude-opus-5-5", ["claude-opus-5-5"], "opus-only"))

    def test_output_is_not_written_when_the_independent_rules_fail(self):
        sys.path.insert(0, str(CODE_DIR / "evaluation"))
        import independent_check as ic
        real = ic.check_row
        with mock.patch.object(ic, "check_row", lambda row, root=None, reqs=None: real(row, root, reqs) + (
                [{"rule": "R1", "ok": False, "detail": "forced"}] if row["case_id"] == "case_02" else [])):
            s = self._run(FakeAPI())
        self.assertFalse(s["output"]["written"])
        self.assertIn("independent rule check failed for 1 plan(s): case_02: R1 forced", s["output"]["reason"])
        self.assertFalse(self.output.exists())

    def test_experiment_runs_never_write_output_csv(self):
        s = self._run(FakeAPI(), kind="experiment")
        self.assertFalse(s["output"]["written"])
        self.assertFalse(self.output.exists())

    def test_canary_gate(self):
        from campaign_agent import routing
        base_root = self.root
        self._run(FakeAPI())  # baseline (opus-only, scored)
        self.root = self.tmp / "runs" / "canary"
        with mock.patch.object(routing, "signals", lambda ev, dd=None: []):
            self.main.run(self.requests, self.root, "canary", output=self.output, client=FakeAPI(),
                          log=self.logs.append, policy="tiered", kind="experiment")
        can = _load("canary_mod", CODE_DIR / "evaluation" / "canary.py")
        r = can.compare(self.root / "selection.json", base_root / "selection.json")
        self.assertTrue(r["gate"]["expand_lower_cost_route"], r["gate"])
        self.assertEqual(r["lower_cost_cases"], CASES)
        self.assertEqual(r["quality"]["hard_failures"], 0)
        self.assertEqual(r["quality"]["decision_agrees"], 3)
        self.assertLess(r["cost"]["canary_usd"], r["cost"]["baseline_usd"])  # Sonnet prices
        self.assertIsNotNone(r["time"]["canary_s"])
        # An escalation blocks expansion.
        root2 = self.tmp / "runs" / "canary2"
        with mock.patch.object(routing, "signals", lambda ev, dd=None: []):
            self.main.run(self.requests, root2, "canary2", output=self.output, client=FakeAPI(bad_submits={"case_02": 3}),
                          log=self.logs.append, policy="tiered", kind="experiment")
        r2 = can.compare(root2 / "selection.json", base_root / "selection.json")
        self.assertFalse(r2["gate"]["expand_lower_cost_route"])
        self.assertEqual(r2["gate"]["blocking_cases"], ["case_02"])

    def test_rerun_makes_a_new_selected_attempt_and_keeps_the_old(self):
        api = FakeAPI()
        self._run(api)
        first = self.output.read_text()
        s = self._run(api, resume=True, case_ids=["case_02"], rerun=True)
        self.assertEqual(api.invocations, 8)  # 6 + one new case_02 attempt
        self.assertEqual(s["results"][0]["outcome"], "rerun")
        sel = json.loads((self.root / "selection.json").read_text())["final"]
        self.assertEqual(sel["case_02"], "case_02/attempt_02")
        self.assertTrue((self.root / "case_02" / "attempt_01" / "trace.jsonl").is_file())
        self.assertEqual(self.output.read_text(), first)  # restricted: output.csv untouched
        s = self._run(api, resume=True)
        self.assertEqual(api.invocations, 8)
        self.assertTrue(s["output"]["written"])
        ev = _load("ev_main_r", CODE_DIR / "evaluation" / "main.py")
        u = ev.ur.collect(self.root / "selection.json")
        self.assertEqual(sorted((a["dir"].rsplit("/", 1)[1], a["role"]) for a in u["attempts"] if a["case_id"] == "case_02"),
                         [("attempt_01", "superseded"), ("attempt_02", "final")])
        with self.assertRaises(self.main.InputError):
            self._run(api, resume=True, rerun=True)  # --rerun without --case-id

    def test_unknown_usage_call_is_listed_bounded_and_blocks_readiness(self):
        class APITimeoutError(Exception):
            pass
        api = FakeAPI(fail={"case_02": 2}, fail_with=APITimeoutError)
        self._run(api)
        ev = _load("ev_main_u", CODE_DIR / "evaluation" / "main.py")
        u = ev.ur.collect(self.root / "selection.json")
        self.assertEqual(u["overall"]["model_calls"], 7)  # answered calls only; nothing invented
        [c] = u["unknown_calls"]
        self.assertTrue(c["sent_at"])  # the request was logged before it was sent
        self.assertEqual((c["case_id"], c["attempt"], c["tokens"], c["cost"]), ("case_02", "attempt_01", "unknown", "unknown"))
        b = c["bound"]
        self.assertEqual((b["output_tokens_max_per_request"], b["requests_max"]), (16000, 3))
        self.assertGreater(b["input_tokens_max_per_request"], 1000 + 10 + 100)  # previous call's input + output + results
        self.assertFalse(u["complete"])
        self.assertAlmostEqual(u["potential_total_usd_max"], u["overall"]["estimated_cost_usd"] + b["cost_usd_max"], places=4)
        md = ev.ur.render(u, "TEST", "cmd", {"label": "TEST"})
        self.assertIn("Calls with unknown usage", md)
        self.assertIn("Recorded estimated cost", md)
        # The final command writes both reports but the readiness check rejects the incomplete accounting.
        e_md, u_md = self.tmp / "e.md", self.tmp / "u.md"
        res = ev.final(self.root / "selection.json", self.output, e_md, u_md)
        self.assertFalse(res["readiness"]["ok"])
        self.assertIn("u.md: marked incomplete", res["readiness"]["problems"])
        self.assertNotIn("e.md: marked incomplete", res["readiness"]["problems"])

    def test_bound_uses_the_agents_max_tokens(self):
        ur = _load("usage_report_b", CODE_DIR / "evaluation" / "usage_report.py")
        self.assertIn(f"max_tokens={ur.MAX_TOKENS},", (CODE_DIR / "campaign_agent" / "agent.py").read_text())

    def test_parallel_workers_give_the_same_output(self):
        s = self._run(FakeAPI(), workers=3)
        self.assertTrue(s["output"]["written"])
        from campaign_agent.output import read_rows
        self.assertEqual([r["case_id"] for r in read_rows(self.output)], CASES)
        self.assertEqual(len(json.loads((self.root / "selection.json").read_text())["final"]), 3)

    def test_cli_exit_codes(self):
        self.assertEqual(self.main.main(["--requests", str(self.requests), "--run-root", str(self.root),
                                         "--run-id", "fixture-run", "--output", str(self.output)], client=FakeAPI()), 0)
        self.assertEqual(self.main.main(["--requests", str(self.requests), "--run-root", str(self.root),
                                         "--run-id", "fixture-run", "--output", str(self.output)], client=FakeAPI()), 4)


@unittest.skipUnless(HAVE_DEPS, "needs the anthropic SDK and imageio-ffmpeg (use code/.venv)")
class VerifyOnlyLeavesSavedRunsTest(unittest.TestCase):
    def test_verify_only_on_a_temporary_copy(self):
        run_case = _load("run_case_v", CODE_DIR / "run_case.py")
        before = _tree(RUNS)
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "case_03"
            shutil.copytree(RUNS / "case_03", copy)
            (copy / "verification.json").unlink()
            run_case.main(["case_03", "--verify-only", "--run-dir", str(copy)])
            self.assertFalse((copy / "verification.json").exists())  # read-only by default
            run_case.main(["case_03", "--verify-only", "--run-dir", str(copy), "--write-verification"])
            self.assertEqual(json.loads((copy / "verification.json").read_text())["verdict"], "pass")
            run_case.main(["case_03", "--verify-only"])  # the saved run itself: prints only
        self.assertEqual(_tree(RUNS), before)


if __name__ == "__main__":
    unittest.main()
