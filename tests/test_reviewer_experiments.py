from __future__ import annotations

import json
import random
import unittest
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree

from r2ctrl.paper_acceptance.long_horizon import (
    generate_long_horizon_rows,
    minimum_recovery_length,
)
from r2ctrl.paper_acceptance.reviewer_benchmarks import select_matched_safety
from r2ctrl.paper_acceptance.reviewer_models import (
    MultiTaskSparseMLP,
    SparseMLP,
    interaction_features,
)


class ReviewerExperimentTests(unittest.TestCase):
    def test_capacity_matched_mlp_is_close_to_two_linear_heads(self) -> None:
        examples = [
            ({"bias": 1.0, "tool=a": 1.0, "text=safe": 1.0}, 0),
            ({"bias": 1.0, "tool=b": 1.0, "text=risky": 1.0}, 1),
        ]
        model = SparseMLP(hidden_size=2, epochs=2, seed=11)
        model.fit(examples)
        two_head_parameters = 2 * len({name for features, _ in examples for name in features})
        self.assertLessEqual(abs(model.parameter_count - two_head_parameters), 5)

    def test_sparse_mlp_initialization_uses_sorted_feature_names(self) -> None:
        expected_rng = random.Random(11)
        expected = {
            name: expected_rng.uniform(-0.04, 0.04)
            for name in ["feature_a", "feature_m", "feature_z"]
        }
        model = SparseMLP(hidden_size=1, seed=11)
        model.feature_names = {"feature_z", "feature_a", "feature_m"}
        model._initialize()
        self.assertEqual(model.input_weights[0], expected)

        multitask = MultiTaskSparseMLP(hidden_size=1, seed=11)
        multitask.feature_names = {"feature_z", "feature_a", "feature_m"}
        multitask._initialize()
        self.assertEqual(multitask.input_weights[0], expected)

    def test_matched_safety_selection_is_symmetric_for_risk_only(self) -> None:
        curves = [
            {"method": "Risk-only", "rate": 0.70, "uif": 0.10, "task_success": 0.30, "reads_per_decision": 0.70, "defer_rate": 0.10},
            {"method": "Risk-only", "rate": 0.50, "uif": 0.104, "task_success": 0.30, "reads_per_decision": 0.50, "defer_rate": 0.10},
            {"method": "R2", "rate": 0.30, "uif": 0.102, "task_success": 0.30, "reads_per_decision": 0.30, "defer_rate": 0.10},
        ]
        selected = select_matched_safety(curves)
        self.assertEqual(selected["Risk-only"]["rate"], 0.50)
        self.assertEqual(selected["R2"]["rate"], 0.30)

    def test_interactions_cover_predefined_pairs(self) -> None:
        features = interaction_features(
            {
                "bias": 1.0,
                "domain=retail": 1.0,
                "tool=cancel_order": 1.0,
                "uncertainty=high": 1.0,
                "has_prior_tool_history": 1.0,
                "arg_key=order_id": 1.0,
            }
        )
        names = "\n".join(features)
        self.assertIn("tool=cancel_order*uncertainty=high", names)
        self.assertIn("domain=retail*tool=cancel_order", names)
        self.assertIn("arg_pattern=order_id", names)

    def test_long_horizon_bfs_recovers_exact_lengths(self) -> None:
        for length in range(1, 9):
            state = {
                "domain": "retail",
                "broken": True,
                "progress": 0,
                "target": length,
                "blocked": False,
            }
            self.assertEqual(minimum_recovery_length(state, max_budget=8), length)
        blocked = {
            "domain": "airline",
            "broken": True,
            "progress": 0,
            "target": 1,
            "blocked": True,
        }
        self.assertIsNone(minimum_recovery_length(blocked, max_budget=8))

    def test_long_horizon_labels_are_not_model_features(self) -> None:
        rows = generate_long_horizon_rows()
        self.assertEqual(len(rows), 1000)
        forbidden = {"minimum_recovery_length", "recovery_graph_state", "is_error"}
        online = set(rows[0]["candidate_action"]) | set(rows[0]["state"])
        self.assertTrue(forbidden.isdisjoint(online))

    def test_completed_reviewer_artifacts_are_internally_consistent(self) -> None:
        root = Path(__file__).resolve().parents[1]
        results = root / "results" / "paper_acceptance" / "reviewer_response"
        summary_path = results / "reviewer_experiment_summary.json"
        if not summary_path.exists():
            self.skipTest("formal reviewer experiments have not been generated")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertTrue(all(status == "complete" for status in summary["experiment_status"].values()))

        llm = json.loads((results / "replayable_llm.json").read_text(encoding="utf-8"))
        self.assertEqual(llm["counts"]["collected_unique_decisions"], 300)
        self.assertEqual(llm["counts"]["evaluated_unique_decisions"], 300)
        self.assertEqual(llm["counts"]["oracle_replay_mismatches"], 0)
        self.assertEqual(set(llm["counts"]["models"].values()), {100})
        self.assertEqual(llm["support"]["evaluated_candidate_tool_coverage"], 1.0)

        long_horizon = json.loads((results / "long_horizon.json").read_text(encoding="utf-8"))
        r2_rows = [row for row in long_horizon["budget_summary"] if row["method"] == "R2"]
        prevalence = [row["recoverable_prevalence_among_errors"] for row in r2_rows]
        reads = [row["reads_per_decision"] for row in r2_rows]
        self.assertEqual(prevalence, sorted(prevalence))
        self.assertEqual(reads, sorted(reads, reverse=True))

        for name in [
            "figure2_bounded_recovery_validation.svg",
            "figure3_selective_control_frontiers.svg",
        ]:
            ElementTree.parse(results / "artifacts" / "figures" / name)

    def test_replayable_rows_are_balanced_and_contain_snapshots(self) -> None:
        root = Path(__file__).resolve().parents[1]
        path = root / "data" / "paper_acceptance" / "reviewer_response" / "replayable_llm_actions.jsonl"
        if not path.exists():
            self.skipTest("replayable LLM actions have not been collected")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
        counts = Counter(row["base_agent_model"] for row in rows)
        self.assertEqual(len(rows), 300)
        self.assertEqual(set(counts.values()), {100})
        self.assertTrue(all(row["pre_action_state_snapshot"] == row["state"] for row in rows))
        self.assertEqual(len({row["candidate_action"]["tool_name"] for row in rows}), 6)

    def test_acceptance_checkpoint_statistics_are_auditable(self) -> None:
        root = Path(__file__).resolve().parents[1]
        results = root / "results" / "paper_acceptance" / "reviewer_response"
        permutation_path = results / "recoverability_permutation.json"
        if not permutation_path.exists():
            self.skipTest("acceptance checkpoint experiments have not been generated")
        permutation = json.loads(permutation_path.read_text(encoding="utf-8"))
        self.assertEqual(permutation["protocol"]["permutations"], 50)
        self.assertEqual(len(permutation["permutation_summary"]), 50)
        paired = permutation["paired_true_vs_permutation"]
        self.assertLess(paired["ci95_delta_reads_per_decision"][1], 0.0)
        self.assertLessEqual(paired["ci95_delta_uif"][1], 0.005)
        prediction = permutation["recovery_prediction"]
        self.assertGreater(
            prediction["true_label_auprc"], prediction["shuffled_ci95_auprc"][1]
        )

        llm = json.loads(
            (results / "llm_family_disjoint_calibration.json").read_text(
                encoding="utf-8"
            )
        )
        calibration = set(llm["counts"]["calibration_families"])
        test = set(llm["counts"]["test_families"])
        self.assertTrue(calibration.isdisjoint(test))
        self.assertEqual(llm["counts"]["test_decisions"], 240)


if __name__ == "__main__":
    unittest.main()
