"""Starbucks case_01 plan fixtures, verified offline.

    python3 -m unittest discover -s code/tests -v

case_01_plan_original.csv is an unchanged copy of the saved model run (code/runs/case_01/plan.csv).
case_01_plan_corrected.csv attributes the install counts to the funnel reports and keeps each
detail to its own record.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from campaign_agent.output import read_rows  # noqa: E402
from campaign_agent.verify import verify_row  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"

try:
    import imageio_ffmpeg  # noqa: F401  (verifier reads video duration for timestamp checks)
    HAVE_FFMPEG = True
except ImportError:
    HAVE_FFMPEG = False


def _failures(name):
    row = read_rows(FIXTURES / name)[0]
    return [c for c in verify_row(row) if not c["ok"]]


@unittest.skipUnless(HAVE_FFMPEG, "needs imageio-ffmpeg (use code/.venv)")
class Case01FixturesTest(unittest.TestCase):
    def test_original_fails_only_on_misattributed_figures(self):
        bad = _failures("case_01_plan_original.csv")
        self.assertEqual(sorted(c["check"].split(":")[0] for c in bad), sorted([
            "evidence_refs[4] delivery_02", "evidence_refs[7] delivery_01", "evidence_refs[11] delivery_03",
            "evidence_refs[14] delivery_04", "evidence_refs[16] secondary-report_04"]))
        installs = {c["check"].split()[1].rstrip(":"): c["detail"] for c in bad if "delivery_" in c["check"]}
        self.assertIn("outcome-report_03", installs["delivery_02"])
        self.assertIn("outcome-report_01", installs["delivery_01"])
        self.assertIn("outcome-report_05", installs["delivery_03"])
        self.assertIn("outcome-report_07", installs["delivery_04"])
        sec = next(c["detail"] for c in bad if "secondary-report_04" in c["check"])
        self.assertIn("10 not in secondary-report_04", sec)  # newly exposed: $10 matched only the 10% limit
        self.assertIn("6 not in secondary-report_04", sec)
        self.assertIn("outcome-report_06", sec)

    def test_corrected_passes_everything(self):
        self.assertEqual(_failures("case_01_plan_corrected.csv"), [])

    def test_original_fixture_is_the_saved_run(self):
        saved = CODE_DIR / "runs" / "case_01" / "plan.csv"
        if not saved.exists():
            self.skipTest("saved run not present")
        self.assertEqual(saved.read_bytes(), (FIXTURES / "case_01_plan_original.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()
