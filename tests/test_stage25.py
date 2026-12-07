from pathlib import Path
import unittest

from r2ctrl.stage25.evaluate import run_stage25


@unittest.skipUnless((Path(__file__).resolve().parents[1]/"data/stage2/llm_base_rollout_decision_points.jsonl").exists(), "Optional legacy rollout fixture is not part of the public paper artifact")
class Stage25Tests(unittest.TestCase):
    def test_stage25_current_data_is_validatable(self):
        report = run_stage25(
            min_points=1,
            min_per_domain=0,
            min_successful_rollouts=1,
            max_infra_failure_rate=1.0,
        )
        self.assertGreaterEqual(report["counts"]["decision_points"], 1)
        self.assertTrue(report["checks"]["llm_source_only"])


if __name__ == "__main__":
    unittest.main()
