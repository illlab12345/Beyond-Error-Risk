import unittest
from pathlib import Path

from r2ctrl.stage3.evaluate import run_stage3


class Stage3Tests(unittest.TestCase):
    def test_stage3_report_passes(self):
        report = run_stage3()
        fixture = Path(__file__).resolve().parents[1]/"data/stage2/llm_base_rollout_summaries.jsonl"
        if fixture.exists():
            self.assertTrue(report["passed"])
        else:
            checks = {k:v for k,v in report["checks"].items() if k != "rollout_taxonomy_available"}
            self.assertTrue(checks)
            self.assertTrue(all(checks.values()), checks)
            self.assertFalse(report["checks"]["rollout_taxonomy_available"])
        self.assertGreaterEqual(report["counts"]["decision_points"], 5000)
        self.assertIn("R2-CTRL-trained", report["main_metrics"])


if __name__ == "__main__":
    unittest.main()
