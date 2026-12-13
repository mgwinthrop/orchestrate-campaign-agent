"""Regression checks for evidence retrieval.

    python3 -m unittest discover -s code/tests -v
"""

from __future__ import annotations

import csv
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from campaign_agent import data  # noqa: E402
from campaign_agent.evidence import build_case_evidence  # noqa: E402
from campaign_agent.sample_check import compare, load_sample_plan  # noqa: E402

REQUEST_HEADER = ["case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd",
                  "objective", "success_event", "outcome_value_usd", "incentive_cost_usd",
                  "secondary_metric", "secondary_operator", "secondary_limit_pct"]


def _make_fixture(root: Path) -> None:
    """Tiny dataset with the real schemas: one city, two scopes, opposite eligibility."""
    for table in data.TABLES:
        src = sqlite3.connect(f"file:{data.DEFAULT_DATASET_DIR / (table + '.sqlite')}?mode=ro", uri=True)
        ddl = src.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
        src.close()
        dst = sqlite3.connect(root / f"{table}.sqlite")
        dst.execute(ddl)
        dst.commit()
        dst.close()

    def ins(table, rows):
        conn = sqlite3.connect(root / f"{table}.sqlite")
        for r in rows:
            cols = ",".join(r)
            conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({','.join('?' * len(r))})", list(r.values()))
        conn.commit()
        conn.close()

    scope = dict(case_id="case_t", country="US", region="Sameville", platform="Facebook",
                 channel="facebook_feed", device="mobile", os="iOS", language="en-US")
    ins("case_scopes", [
        # The non-bookable scope sorts first and has the better-looking results.
        {**scope, "scope_id": "scope_a", "audience": "owners", "age_band": "18–24", "eligible": 0, "max_spend_usd": None},
        {**scope, "scope_id": "scope_b", "audience": "owners", "age_band": "18+", "eligible": 1, "max_spend_usd": 50.0},
    ])
    ins("ads", [{"ad_id": "ad_x", "campaign_id": "camp_t", "ad_copy": "copy", "cta": "Go",
                 "media_path": "", "ad_source": "campaign", "brand": "T"}])
    ins("delivery_report", [
        {"delivery_id": "del_a", "scope_id": "scope_a", "delivery_date": "2026-01-02", "impressions": 1000,
         "clicks": 50, "spend_usd": 40.0, "ad_id": "ad_x"},
        {"delivery_id": "del_b", "scope_id": "scope_b", "delivery_date": "2026-01-02", "impressions": 1000,
         "clicks": 40, "spend_usd": 40.0, "ad_id": "ad_x"},
        {"delivery_id": "del_late", "scope_id": "scope_b", "delivery_date": "2026-01-20", "impressions": 1,
         "clicks": 0, "spend_usd": 1.0, "ad_id": "ad_x"},
    ])
    ins("outcome_reports", [
        {"report_id": "out_a", "delivery_id": "del_a", "event": "goal", "stage": "outcome", "count": 20,
         "reported_on": "2026-01-05"},
        {"report_id": "out_b", "delivery_id": "del_b", "event": "goal", "stage": "outcome", "count": 0,
         "reported_on": "2026-01-05"},
    ])
    ins("secondary_reports", [
        {"report_id": "sec_a", "delivery_id": "del_a", "metric": "reject_rate", "numerator": 1, "denominator": 20,
         "window_days": 3, "reported_on": "2026-01-06"},
        {"report_id": "sec_b_pending", "delivery_id": "del_b", "metric": "reject_rate", "numerator": None,
         "denominator": 10, "window_days": 3, "reported_on": "2026-01-06", "settles_on": "2026-01-12"},
        {"report_id": "sec_b_final", "delivery_id": "del_b", "metric": "reject_rate", "numerator": 0,
         "denominator": 10, "window_days": 3, "reported_on": "2026-01-12"},
    ])
    with (root / "sample_marketing_requests.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(REQUEST_HEADER)
        w.writerow(["case_t", "camp_t", "q", "2026-01-10", "2026-01-11", "100", "cost_per_outcome", "goal",
                    "", "", "reject_rate", "<=", "8"])


class EligibilityJoinTest(unittest.TestCase):
    """Fails if eligibility is joined by city/region instead of by the delivery's scope_id."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _make_fixture(Path(cls.tmp.name))
        cls.ev = build_case_evidence("case_t", cls.tmp.name)
        cls.by_id = {d["delivery_id"]: d for d in cls.ev["deliveries"]}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_city_deliveries_take_their_own_scope_eligibility(self):
        a, b = self.by_id["del_a"], self.by_id["del_b"]
        self.assertEqual(a["audience"]["region"], b["audience"]["region"])  # precondition: same city
        self.assertEqual(a["ad_id"], b["ad_id"])  # same ad too, so ad+city is no better
        self.assertIs(a["bookable"], False)
        self.assertEqual(a["eligibility_source_id"], "scope_a")
        self.assertIs(b["bookable"], True)
        self.assertEqual(b["eligibility_source_id"], "scope_b")

    def test_capacity_only_counts_bookable_scopes(self):
        cap = self.ev["capacity"]
        self.assertEqual([p["scope_id"] for p in cap["per_scope"]], ["scope_b"])
        placement = {(p["ad_id"], p["scope_id"]): p for p in self.ev["placements"]}
        self.assertIs(placement[("ad_x", "scope_a")]["bookable"], False)

    def test_pending_and_measured_zero_are_distinct(self):
        b = self.by_id["del_b"]
        self.assertEqual(b["primary_outcome"]["count"], 0)
        self.assertEqual(b["primary_outcome"]["status"], "confirmed")
        self.assertIsNone(b["cost_per_outcome"]["value"])
        self.assertEqual(b["cost_per_outcome"]["status"], "unavailable")
        # The settled 0/10 report is after as_of, so the pending snapshot wins.
        self.assertEqual(b["secondary"]["status"], "pending")
        self.assertIsNone(b["secondary"]["numerator"])
        self.assertIsNone(b["secondary"]["meets_limit"])
        self.assertEqual(b["secondary"]["report_id"], "sec_b_pending")
        self.assertIn("sec_b_final", b["secondary"]["hidden_after_cutoff"])

    def test_deliveries_after_cutoff_are_excluded(self):
        self.assertNotIn("del_late", self.by_id)
        self.assertIn("del_late", {x["source_id"] for x in self.ev["excluded_after_cutoff"]})


class SampleCase02Test(unittest.TestCase):
    """Acceptance check against the IKEA worked sample."""

    @classmethod
    def setUpClass(cls):
        cls.ev = build_case_evidence("case_02")

    def test_matches_worked_sample(self):
        bad = [c for c in compare(self.ev, load_sample_plan("case_02")) if not c["ok"]]
        self.assertEqual(bad, [])

    def test_highest_chicago_line_is_not_bookable(self):
        chicago = [d for d in self.ev["deliveries"] if d["audience"]["region"] == "Chicago"]
        top = max(chicago, key=lambda d: d["primary_outcome"]["count"] or -1)
        self.assertEqual((top["delivery_id"], top["primary_outcome"]["count"]), ("delivery_20", 30))
        self.assertIs(top["bookable"], False)
        self.assertEqual(top["eligibility_source_id"], "scope_35")
        self.assertTrue(any(d["bookable"] for d in chicago))  # Chicago itself is bookable elsewhere


class SampleCase01ComparisonTest(unittest.TestCase):
    """Completed comparison evidence: both arms, pooled from their own deliveries, diffed from records."""

    @classmethod
    def setUpClass(cls):
        cls.ev = build_case_evidence("case_01")

    def test_both_arms_with_counts(self):
        (comp,) = self.ev["comparisons"]
        arms = {a["arm_id"]: a for a in comp["arms"]}
        self.assertEqual(set(arms), {"arm_01", "arm_02"})
        for arm in arms.values():
            self.assertEqual(len(arm["delivery_ids"]), 1)
            self.assertEqual(arm["primary_status"], "confirmed")
            self.assertIsNotNone(arm["secondary"]["denominator"])
        # The arm that fails the secondary limit is the cheaper one: the tension the case is about.
        fail = [a for a in arms.values() if a["secondary"]["meets_limit"] is False]
        ok = [a for a in arms.values() if a["secondary"]["meets_limit"] is True]
        self.assertEqual(len(fail), 1)
        self.assertEqual(len(ok), 1)
        self.assertLess(fail[0]["cost_per_outcome"]["value"], ok[0]["cost_per_outcome"]["value"])

    def test_record_diff_isolates_the_attachment(self):
        (comp,) = self.ev["comparisons"]
        self.assertEqual(comp["record_diff"]["varied"], ["media attachment"])
        self.assertIn("ad copy", comp["record_diff"]["held_fixed"])
        self.assertIn("arm spend", comp["record_diff"]["held_fixed"])

    def test_pending_report_blocks_booking_until_it_settles(self):
        blocked = [b for s in self.ev["scope_reports"] for b in s["cannot_book_yet"]
                   if b["why"] == "secondary metric pending at as_of"]
        self.assertTrue(blocked)
        pending = [p for s in self.ev["scope_reports"] for p in s["pending_reports"]]
        self.assertTrue(all(p["settles_on"] > self.ev["request"]["as_of"] for p in pending))


if __name__ == "__main__":
    unittest.main()
