import unittest
from pathlib import Path

from r2ctrl.validation.stage0 import run_stage0_acceptance


ROOT = Path(__file__).resolve().parents[1]


class Stage0ValidationTests(unittest.TestCase):
    def test_stage0_acceptance_passes_for_toy_adapter(self):
        report = run_stage0_acceptance(environment="toy")
        self.assertTrue(report.passed)
        self.assertGreaterEqual(len(report.checks), 8)

    def test_stage0_acceptance_passes_for_tau3_static(self):
        if not (ROOT / "external" / "tau2-bench").exists():
            self.skipTest("optional external tau2-bench checkout is not included in the archive")
        report = run_stage0_acceptance(environment="tau3-static")
        self.assertTrue(report.passed)
        self.assertTrue(any(check.name == "tau3_static_presence" for check in report.checks))


if __name__ == "__main__":
    unittest.main()
