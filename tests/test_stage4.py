from pathlib import Path
import unittest

from r2ctrl.stage4.evaluate import run_stage4


@unittest.skipUnless((Path(__file__).resolve().parents[1]/"data/stage2/llm_base_rollout_decision_points.jsonl").exists(), "Optional legacy rollout fixture is not part of the public paper artifact")
class Stage4Tests(unittest.TestCase):
    def test_stage4_quick_report_has_statistics(self):
        report = run_stage4(
            seeds=[11, 23],
            family_scales=[12],
            bootstrap_samples=50,
            min_rollout_points=1000,
            min_rollout_per_domain=250,
        )
        self.assertIn("statistics", report)
        self.assertIn("R2-CTRL-trained", report["method_summary"])
        self.assertGreaterEqual(report["rollout_evidence"]["counts"]["decision_points"], 1000)


if __name__ == "__main__":
    unittest.main()
