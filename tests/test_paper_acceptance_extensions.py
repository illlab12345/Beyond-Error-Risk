from __future__ import annotations

import unittest

from r2ctrl.paper_acceptance.evaluate import _if_prediction_quality, _select_operating_points
from r2ctrl.paper_acceptance.rollout_external_validity import _labelability_record, _normalize_rollout_row


class PaperAcceptanceExtensionTests(unittest.TestCase):
    def test_symmetric_norec_uses_constrained_dev_objective(self) -> None:
        rows = [
            _curve("noRec", 0.70, uif=0.20, success=0.80, reads=0.70),
            _curve("noRec", 0.50, uif=0.10, success=0.80, reads=0.50),
        ]
        for policy in [
            "R2-refine",
            "R2-noRec-ablation",
            "R2-noVOI",
            "R2-randomVerifier",
            "MetadataOnly",
            "R2-oracle",
            "Direct-IF",
        ]:
            rows.append(_curve(policy, 0.50, uif=0.10, success=0.80, reads=0.50))

        selected = _select_operating_points(rows)

        self.assertEqual(selected["noRec"]["rate"], 0.70)
        self.assertEqual(selected["noRec-symmetric"]["rate"], 0.50)

    def test_direct_and_factorized_if_quality_share_labels(self) -> None:
        rows = [
            {
                "domain": "airline",
                "label": 0,
                "factorized_probability": 0.1,
                "direct_probability": 0.4,
            },
            {
                "domain": "airline",
                "label": 1,
                "factorized_probability": 0.9,
                "direct_probability": 0.6,
            },
        ]

        quality = _if_prediction_quality(rows)

        self.assertEqual(quality["Factorized R2"]["Overall"]["auroc"], 1.0)
        self.assertEqual(quality["Direct-IF"]["Overall"]["n"], 2)

    def test_rollout_without_snapshot_is_not_labelable(self) -> None:
        raw = {
            "decision_id": "d1",
            "domain": "retail",
            "base_agent_model": "model",
            "candidate_action": {"tool_name": "cancel_pending_order", "arguments": {"order_id": "O1"}},
            "read_trace": [{"tool_name": "get_order_details"}],
            "visible_context": "Cancel the pending order.",
            "pre_write_db_hash": "hash-only",
        }

        normalized = _normalize_rollout_row(raw)
        audit = _labelability_record(raw)

        self.assertEqual(normalized["candidate_action"]["args"]["order_id"], "O1")
        self.assertFalse(audit["labelable_with_current_oracle"])
        self.assertIn("database_hash_without_snapshot", audit["blocking_reasons"])


def _curve(policy: str, rate: float, *, uif: float, success: float, reads: float) -> dict:
    return {
        "policy": policy,
        "rate": rate,
        "threshold": 0.5,
        "uif": uif,
        "task_success": success,
        "reads_per_decision": reads,
        "defer_rate": 0.1,
    }


if __name__ == "__main__":
    unittest.main()
