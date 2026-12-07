import unittest
from pathlib import Path

from r2ctrl.stage2.evaluate import run_stage2
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios


class Stage2Tests(unittest.TestCase):
    def test_stage2_generator_shape(self):
        scenarios = generate_stage2_scenarios()
        decisions = decision_rows_from_scenarios(scenarios)
        self.assertEqual(len(scenarios), 576)
        self.assertGreaterEqual(len(decisions), 5000)

    def test_stage2_report_passes(self):
        report = run_stage2()
        fixture = Path(__file__).resolve().parents[1]/"data/stage2/llm_base_rollout_decision_points.jsonl"
        if fixture.exists():
            self.assertTrue(report["passed"])
        else:
            # Preserve every controlled-data check; absent legacy rollouts do
            # not become evidence for external validation.
            external = {"real_base_rollout_points_collected", "real_base_rollout_not_proxy", "llm_base_rollout_available"}
            checks = {k:v for k,v in report["checks"].items() if k not in external}
            self.assertTrue(checks)
            self.assertTrue(all(checks.values()), checks)
            self.assertFalse(report["checks"]["llm_base_rollout_available"])


if __name__ == "__main__":
    unittest.main()

