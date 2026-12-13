"""net_value metric: observed outcomes x (value - incentive) - spend, figures traced to their source.

    code/.venv/bin/python -m unittest discover -s code/tests -v
"""

from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
DATASET = CODE_DIR.parent / "dataset"
sys.path.insert(0, str(CODE_DIR))

from campaign_agent import economics  # noqa: E402
from campaign_agent.evidence import build_case_evidence  # noqa: E402
from campaign_agent.output import decision_metrics, read_rows  # noqa: E402


def _primary(metrics):
    return {(m["ad_variant_id"], m["scope"]["scope_id"]): m["primary"] for m in metrics}


class WorkedSamplesTest(unittest.TestCase):
    def test_matches_every_worked_net_value(self):
        with (DATASET / "sample_output.csv").open(encoding="utf-8", newline="") as fh:
            rows = {r["case_id"]: r for r in csv.DictReader(fh)}
        n = 0
        for case in ("case_12", "case_27"):
            ours = _primary(decision_metrics(build_case_evidence(case)))
            for m in json.loads(rows[case]["decision_metrics_json"]):
                k = (m["ad_variant_id"], m["scope"]["scope_id"])
                self.assertEqual((ours[k]["value"], ours[k]["status"]), (m["primary"]["value"], m["primary"]["status"]), k)
                n += 1
        self.assertEqual(n, 16)


class PerAdTermsTest(unittest.TestCase):
    """case_36 (scored): per-ad signed terms appear only in the question text."""

    @classmethod
    def setUpClass(cls):
        cls.ev = build_case_evidence("case_36")

    def test_values_from_question(self):
        ue = [{"ad_variant_id": "ad_09", "value_per_outcome_usd": 22, "source_id": "case_36"},
              {"ad_variant_id": "ad_11", "value_per_outcome_usd": 25, "source_id": "case_36"}]
        p = _primary(decision_metrics(self.ev, None, ue))
        self.assertEqual(p[("ad_09", "scope_1379")]["value"], round(280 * 22 - 1340.64, 2))  # 4819.36
        self.assertEqual(p[("ad_11", "scope_1379")]["value"], round(224 * 25 - 1340.64, 2))  # 4259.36
        self.assertEqual(economics.check_entry(self.ev, ue[0]), [])

    def test_no_value_is_unavailable_not_cost(self):
        p = _primary(decision_metrics(self.ev))
        self.assertEqual(p[("ad_09", "scope_1379")], {"name": "net_value", "value": None, "unit": "USD",
                                                     "status": "unavailable"})

    def test_invented_value_is_rejected(self):
        errs = economics.check_entry(self.ev, {"ad_variant_id": "ad_09", "value_per_outcome_usd": 23,
                                               "source_id": "case_36"})
        self.assertTrue(errs and "does not appear in case_36" in errs[0])

    def test_submit_requires_unit_economics(self):
        from campaign_agent.tools import CaseTools
        t = CaseTools("case_36")
        plan = {"allocations": [], "unallocated_budget_usd": 125, "creative_recommendations": [],
                "comparisons": [], "evidence_refs": [], "rationale": "x"}
        with self.assertRaises(ValueError) as cm:
            t._t_submit_plan(**plan)
        self.assertIn("unit_economics is missing", str(cm.exception))
        with self.assertRaises(ValueError):
            t._t_submit_plan(**plan, unit_economics=[
                {"ad_variant_id": "ad_09", "value_per_outcome_usd": 23, "source_id": "case_36"},
                {"ad_variant_id": "ad_11", "value_per_outcome_usd": 25, "source_id": "case_36"}])

    def test_pilot_row_now_fails_and_a_correct_row_passes(self):
        from campaign_agent.verify import verify_row
        pilot = CODE_DIR / "runs" / "scored-2026-12" / "case_36" / "attempt_01" / "plan.csv"
        if not pilot.is_file():
            self.skipTest("pilot run not present")
        row = read_rows(pilot)[0]
        bad = [c for c in verify_row(row) if not c["ok"] and c["check"].startswith("metrics ")]
        self.assertTrue(bad, "the pilot's cost-per-unit 'net_value' must fail")
        ue = [{"ad_variant_id": "ad_09", "value_per_outcome_usd": 22, "source_id": "case_36"},
              {"ad_variant_id": "ad_11", "value_per_outcome_usd": 25, "source_id": "case_36"}]
        row = dict(row, decision_metrics_json=decision_metrics(self.ev, None, ue))
        bad = [c for c in verify_row(row) if not c["ok"] and c["check"].startswith("metrics ")]
        self.assertEqual(bad, [])


class AdLimitTermsTest(unittest.TestCase):
    """case_59 (scored): signed terms in ad-limit records; a next-cycle revision is not visible."""

    def test_signed_limit_source(self):
        ev = build_case_evidence("case_59")
        ok = {"ad_variant_id": "ad_101", "value_per_outcome_usd": 9.20, "incentive_per_outcome_usd": None,
              "source_id": "ad-limit_737"}
        self.assertEqual(economics.check_entry(ev, ok), [])
        self.assertTrue(economics.check_entry(ev, dict(ok, value_per_outcome_usd=11.45)))  # next-cycle figure
        self.assertTrue(economics.check_entry(ev, dict(ok, source_id="ad-limit_738")))      # not visible at as_of
        self.assertTrue(economics.check_entry(ev, dict(ok, source_id="ad-limit_739")))      # another ad's terms
        unit = economics.unit_values(ev, [ok], "ad_101", "scope_340")
        self.assertEqual(unit["incentive_per_outcome_usd"], 0.55)  # the request's incentive column


if __name__ == "__main__":
    unittest.main()
