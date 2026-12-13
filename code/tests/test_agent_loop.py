"""Agent loop mechanics with a scripted client (no network, no credentials).

    code/.venv/bin/python -m unittest discover -s code/tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import anthropic  # noqa: F401
    HAVE_SDK = True
except ImportError:
    HAVE_SDK = False


class _Block(SimpleNamespace):
    def to_dict(self):
        return dict(self.__dict__)


def _tool_use(i, name, args):
    return _Block(type="tool_use", id=f"toolu_{i}", name=name, input=args)


def _response(blocks, stop="tool_use"):
    usage = SimpleNamespace(input_tokens=100, output_tokens=50, cache_creation_input_tokens=0,
                            cache_read_input_tokens=0)
    return SimpleNamespace(content=blocks, stop_reason=stop, usage=usage, model="claude-opus-5-5",
                           _request_id="req_test", stop_details=None)


PLAN = {
    "allocations": [{"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 55},
                    {"ad_variant_id": "ad_13", "scope_id": "scope_29", "allocation_usd": 110}],
    "unallocated_budget_usd": 15,
    "creative_recommendations": [{"ad_variant_id": "ad_13", "element": "video opening", "reference": "00:02–00:04",
                                  "observation": "phone shot", "proposed_change": "open with it",
                                  "reason": "hypothesis", "source_id": "video-segment_02"}],
    "comparisons": [
        {"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_01", "arm_02"],
         "varied": ["media"], "held_fixed": ["copy"], "finding": "video cheaper but missed limit"},
        {"status": "proposed", "comparison_id": None, "arms": ["current", "phone first"],
         "varied": ["opening"], "held_fixed": ["audience"], "decision_rule": "switch if ..."}],
    "evidence_refs": [{"source_id": s, "detail": "x"} for s in
                      ("case_01", "delivery_02", "outcome-report_04", "secondary-report_02",
                       "delivery_03", "outcome-report_06", "secondary-report_03", "ab-test_01",
                       "ad-limit_01", "scope_29", "video-segment_02")],
    "rationale": "Fund what passes the limit.",
}


@unittest.skipUnless(HAVE_SDK, "anthropic SDK not installed (use code/.venv)")
class AgentLoopTest(unittest.TestCase):
    def test_loop_traces_tools_and_produces_verifiable_row(self):
        from campaign_agent.agent import run_agent
        from campaign_agent.output import plan_to_row, read_rows, write_rows
        from campaign_agent.verify import verify_row

        script = [
            _response([_tool_use(1, "get_request_and_brief", {}), _tool_use(2, "get_scope_evidence", {})]),
            _response([_tool_use(3, "view_video_frames", {"ad_id": "ad_13", "start_s": 0, "end_s": 1, "step_s": 0.5})]),
            _response([_tool_use(4, "submit_plan", {**PLAN, "unallocated_budget_usd": "oops"})]),  # shape error
            _response([_tool_use(5, "submit_plan", PLAN)]),
        ]
        sent = []

        class FakeMessages:
            def create(self, **kw):
                sent.append({**kw, "messages": list(kw["messages"])})  # snapshot: the loop keeps appending
                return script[len(sent) - 1]

        client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages()))
        with tempfile.TemporaryDirectory() as tmp:
            out = run_agent("case_01", Path(tmp), client=client)
            trace = [json.loads(l) for l in (Path(tmp) / "trace.jsonl").read_text().splitlines()]
            row = plan_to_row(out["plan"], out["tools"].evidence)
            write_rows(Path(tmp) / "plan.csv", [row])
            row = read_rows(Path(tmp) / "plan.csv")[0]

        self.assertEqual(len(sent), 4)
        self.assertEqual(sent[0]["model"], "claude-opus-5-5")
        tool_calls = [r for r in trace if r["type"] == "tool_call"]
        self.assertEqual([r["tool"] for r in tool_calls],
                         ["get_request_and_brief", "get_scope_evidence", "view_video_frames",
                          "submit_plan", "submit_plan"])
        self.assertTrue(tool_calls[3]["is_error"])  # shape error returned to the model
        frames = [b for b in tool_calls[2]["output"] if b["type"] == "image"]
        self.assertEqual(len(frames), 2)
        self.assertNotIn("data", frames[0])  # images stored as hashes, not base64
        # Tool results sent back carry the real image for the model.
        last_user = sent[2]["messages"][-1]["content"][0]["content"]
        self.assertTrue(any(b["type"] == "image" and b["source"]["data"] for b in last_user))
        self.assertEqual(trace[-1]["type"], "run_end")
        self.assertEqual(out["usage"]["model_calls"], 4)
        bad = [c for c in verify_row(row) if not c["ok"]]
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
