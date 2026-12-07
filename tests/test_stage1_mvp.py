import unittest

from r2ctrl.stage1.evaluate import run_stage1_mvp
from r2ctrl.stage1.scenario_factory import generate_mvp_scenarios


class Stage1MvpTests(unittest.TestCase):
    def test_generate_64_scenarios_across_8_families(self):
        scenarios = generate_mvp_scenarios()
        families = {scenario.family_id for scenario in scenarios}
        self.assertEqual(len(scenarios), 64)
        self.assertEqual(len(families), 8)

    def test_stage1_mvp_report_passes(self):
        report = run_stage1_mvp()
        self.assertTrue(report["passed"])


if __name__ == "__main__":
    unittest.main()

