"""Detail-text figure check in the verifier.

    python3 -m unittest discover -s code/tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from campaign_agent import data  # noqa: E402
from campaign_agent.detail_check import RecordFacts, check_detail, parse_figures  # noqa: E402
from campaign_agent.evidence import build_case_evidence  # noqa: E402
from campaign_agent.output import read_rows  # noqa: E402


def _facts(case_id):
    root = data.dataset_dir()
    ev = build_case_evidence(case_id, root)
    return RecordFacts(data.open_dataset(root), ev, data.load_brief(root, ev["request"]["campaign_id"]))


class ParseFiguresTest(unittest.TestCase):
    def test_ids_dates_and_timestamps_are_not_read_as_numbers(self):
        nums, dates, stamps = parse_figures(
            "ad_12 in scope_110 (outcome-report_04) ran May 31 and settles 2026-06-08; 7,430 impressions, "
            "3.33% at 00:03–00:04.5", 2026)
        self.assertEqual([raw for _, _, raw in nums], ["7,430", "3.33"])
        self.assertEqual(dates, ["2026-06-08", "2026-05-31"])
        self.assertEqual(stamps, [3.0, 4.5])


class DetailCheckTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = _facts("case_01")

    def test_figures_from_the_cited_record_pass(self):
        ok, why = check_detail(self.f, "secondary-report_02", "Boston text had 1 uninstall from 25 reviewed installs (4%).")
        self.assertTrue(ok, why)
        ok, why = check_detail(self.f, "outcome-report_04", "8 qualifying orders on $72 spend, $9.00 per order.")
        self.assertTrue(ok, why)

    def test_figure_from_another_record_fails_and_names_where_it_is(self):
        # Installs live in the funnel report, not in the delivery row.
        ok, why = check_detail(self.f, "delivery_02", "$72 spend, 25 attributed new installs.")
        self.assertFalse(ok)
        self.assertIn("outcome-report_03", why)

    def test_wrong_date_and_out_of_window_timestamp_fail(self):
        ok, why = check_detail(self.f, "delivery_04", "ad_12 ran in Seattle on Jun 1 and spent $90.")
        self.assertFalse(ok)
        self.assertIn("2026-06-01", why)
        ok, why = check_detail(self.f, "video-segment_02", "Phone shot at 00:05–00:06.")
        self.assertFalse(ok)
        self.assertIn("outside", why)

    def test_unknown_source_fails(self):
        ok, why = check_detail(self.f, "outcome-report_99999", "anything")
        self.assertFalse(ok)


class RequestLimitContextTest(unittest.TestCase):
    """The request's secondary limit may be quoted as a limit, never as an observed figure (Starbucks, 10%)."""

    @classmethod
    def setUpClass(cls):
        cls.f = _facts("case_01")

    def test_limit_stated_as_a_limit_passes(self):
        ok, why = check_detail(self.f, "secondary-report_02", "The uninstall limit is 10%.")
        self.assertTrue(ok, why)

    def test_observed_rate_equal_to_the_limit_fails_without_cohort_counts(self):
        # secondary-report_02 is 1/25 = 4%; nothing in it establishes 10%.
        ok, why = check_detail(self.f, "secondary-report_02", "The observed uninstall rate was 10%.")
        self.assertFalse(ok)
        self.assertIn("10", why)

    def test_dollar_figure_matching_only_the_percentage_limit_fails(self):
        # outcome-report_04: delivery_02 spent $72 for 8 orders = $9.00; only the 10% limit says 10.
        ok, why = check_detail(self.f, "outcome-report_04", "Cost per order was $10.")
        self.assertFalse(ok)

    def test_dollar_figure_passes_with_the_correct_cost_per_order_record(self):
        # outcome-report_08: delivery_04 spent $90 for 9 orders = $10.00.
        ok, why = check_detail(self.f, "outcome-report_08", "Cost per order was $10.")
        self.assertTrue(ok, why)


class DerivedMaximumTest(unittest.TestCase):
    """The largest count within the request limit for a report's denominator is a figure of that report."""

    @classmethod
    def setUpClass(cls):
        cls.f = _facts("case_03")  # secondary-report_39: 4 late of 23 reviewed; limit <= 6%

    def test_correct_maximum_passes(self):
        ok, why = check_detail(self.f, "secondary-report_39",
                               "4 late orders out of 23 = 17.39%. The most it could tolerate is 1 out of 23.")
        self.assertTrue(ok, why)

    def test_wrong_maximum_fails(self):
        # 2/23 = 8.70% breaks the 6% limit, so 2 is not a maximum this report supports.
        ok, why = check_detail(self.f, "secondary-report_39", "The most it could tolerate is 2 out of 23.")
        self.assertFalse(ok)
        self.assertIn("2 not in secondary-report_39", why)


class WithinLimitPhraseTest(unittest.TestCase):
    """"within 6.0%" states the request's limit (Target case_03, <= 6%)."""

    @classmethod
    def setUpClass(cls):
        cls.f = _facts("case_03")

    def test_within_limit_passes(self):
        ok, why = check_detail(self.f, "secondary-report_40", "ad_06 scope_76: 1/24 late = 4.17%, confirmed, within 6.0%.")
        self.assertTrue(ok, why)

    def test_within_does_not_vouch_for_a_second_six(self):
        # One limit phrase covers one figure; the "$6" is not in secondary-report_40 (1 of 24).
        ok, why = check_detail(self.f, "secondary-report_40", "Cost per unit was $6, within 6%.")
        self.assertFalse(ok)


class WorkedSamplesHaveNoFalsePositivesTest(unittest.TestCase):
    def test_every_sample_detail_passes(self):
        bad = []
        for row in read_rows(data.dataset_dir() / "sample_output.csv"):
            f = _facts(row["case_id"])
            for ref in row["evidence_refs_json"]:
                ok, why = check_detail(f, ref["source_id"], ref["detail"])
                if not ok:
                    bad.append((row["case_id"], ref["source_id"], why))
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
