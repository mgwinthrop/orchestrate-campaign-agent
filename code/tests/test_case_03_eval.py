"""The case_03 acceptance eval itself, exercised with synthetic plan rows (no model, no worked answer).

    python3 -m unittest discover -s code/tests -v
"""

from __future__ import annotations

import copy
import importlib.util
import unittest
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "evals" / "case_03.py"
_spec = importlib.util.spec_from_file_location("eval_case_03", _path)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


class Case03EvalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = ev.expected()
        e = cls.e
        cls.good = {
            "allocations_json": [{"ad_variant_id": e["chicago_ad"], "scope": {"scope_id": e["chicago_scope"]},
                                  "allocation_usd": e["chicago_booking"]}],
            "unallocated_budget_usd": e["budget"] - e["chicago_booking"],
            "decision_metrics_json": [{"ad_variant_id": e["top_ad"], "scope": {"scope_id": e["top_scope"]},
                                       "secondary": {"tolerance": {"source_id": e["cohort_report_id"],
                                                                   "denominator": e["n"],
                                                                   "max_numerator_within_limit": e["k"]}}}],
        }

    def _bad(self, row):
        return [c for c in ev.evaluate(row) if not c["ok"]]

    def test_boundary_from_source_records(self):
        e = self.e
        self.assertEqual(e["k"], (6 * e["n"]) // 100)
        self.assertLessEqual(100 * e["k"], 6 * e["n"])
        self.assertGreater(100 * (e["k"] + 1), 6 * e["n"])
        self.assertGreater(e["observed_late"], e["k"])  # the top creative is over the limit

    def test_correct_plan_passes(self):
        self.assertEqual(self._bad(self.good), [])

    def test_wrong_maximum_fails(self):
        for wrong in (self.e["k"] + 1, self.e["observed_late"], round(0.06 * self.e["n"], 2)):
            row = copy.deepcopy(self.good)
            row["decision_metrics_json"][0]["secondary"]["tolerance"]["max_numerator_within_limit"] = wrong
            self.assertTrue(any("maximum late orders" in c["check"] for c in self._bad(row)), wrong)

    def test_denominator_from_wrong_cohort_fails_even_when_n_matches(self):
        # Another Chicago cohort in a non-bookable scope has the same reviewed count, so only the
        # source ID tells them apart. Find it from the records rather than hard-coding it.
        import sqlite3
        conn = sqlite3.connect(f"file:{ev.DATASET / 'secondary_reports.sqlite'}?mode=ro", uri=True)
        other = conn.execute(
            "SELECT report_id FROM secondary_reports WHERE denominator=? AND report_id<>? AND metric=?",
            (self.e["n"], self.e["cohort_report_id"], "late_gift_fulfillment_rate")).fetchone()
        self.assertIsNotNone(other)
        row = copy.deepcopy(self.good)
        row["decision_metrics_json"][0]["secondary"]["tolerance"]["source_id"] = other[0]
        bad = self._bad(row)
        self.assertTrue(any("reviewed cohort" in c["check"] for c in bad))

    def test_wrong_denominator_fails(self):
        row = copy.deepcopy(self.good)
        row["decision_metrics_json"][0]["secondary"]["tolerance"]["denominator"] = self.e["n"] + 1
        self.assertTrue(any("denominator" in c["check"] for c in self._bad(row)))

    def test_funding_the_top_creative_or_overbooking_fails(self):
        row = copy.deepcopy(self.good)
        row["allocations_json"][0]["ad_variant_id"] = self.e["top_ad"]
        self.assertTrue(self._bad(row))
        row = copy.deepcopy(self.good)
        row["allocations_json"].append({"ad_variant_id": self.e["chicago_ad"],
                                        "scope": {"scope_id": self.e["tc_scopes"][0]}, "allocation_usd": 10})
        row["unallocated_budget_usd"] -= 10
        self.assertTrue(any("Twin Cities" in c["check"] for c in self._bad(row)))


if __name__ == "__main__":
    unittest.main()
