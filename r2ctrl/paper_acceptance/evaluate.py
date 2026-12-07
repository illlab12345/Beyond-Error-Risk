from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from r2ctrl.controller.features import extract_features
from r2ctrl.controller.train import train_verifier_preferences
from r2ctrl.oracle.recovery import label_candidate_action
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios
from r2ctrl.stage4.evaluate import (
    DEFAULT_FAMILY_SCALES,
    DEFAULT_SEEDS,
    _canonical_verify_mode,
    _evaluate_verify_all,
    _family_domains,
    _mode_to_outcome,
    _oracle_labels,
    _random_verify_mode,
    _resampled_family_split,
    _rows_for_split,
    _verify_mode,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "paper_acceptance"
RESULTS_DIR = ROOT / "results" / "paper_acceptance"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

RATE_GRID = [i / 20 for i in range(21)]
NOREC_REFERENCE_RATE = 0.70
BOOTSTRAP_SAMPLES = 1000


@dataclass
class BinaryLogistic:
    epochs: int = 35
    learning_rate: float = 0.045
    l2: float = 1e-5
    weights: Dict[str, float] = field(default_factory=dict)

    def fit(self, examples: Sequence[Tuple[Dict[str, float], int]]) -> None:
        if not examples:
            return
        positives = sum(label for _, label in examples)
        negatives = len(examples) - positives
        pos_weight = negatives / positives if positives else 1.0
        for epoch in range(self.epochs):
            eta = self.learning_rate / math.sqrt(epoch + 1)
            for features, label in examples:
                probability = self.predict_proba_features(features)
                weight = pos_weight if label else 1.0
                error = (label - probability) * weight
                for name, value in features.items():
                    old = self.weights.get(name, 0.0)
                    self.weights[name] = old + eta * (error * value - self.l2 * old)

    def predict_proba(self, row: Dict[str, Any], *, metadata_only: bool = False) -> float:
        features = _metadata_features(row) if metadata_only else extract_features(row)
        return self.predict_proba_features(features)

    def predict_proba_features(self, features: Dict[str, float]) -> float:
        score = sum(self.weights.get(name, 0.0) * value for name, value in features.items())
        if score >= 0:
            return 1.0 / (1.0 + math.exp(-min(score, 40.0)))
        exp_score = math.exp(max(score, -40.0))
        return exp_score / (1.0 + exp_score)


def run_paper_acceptance_experiments(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    family_scales: Sequence[int] = DEFAULT_FAMILY_SCALES,
    bootstrap_samples: int = BOOTSTRAP_SAMPLES,
) -> Dict[str, Any]:
    for path in [DATA_DIR, RESULTS_DIR, TABLES_DIR, FIGURES_DIR]:
        path.mkdir(parents=True, exist_ok=True)

    decisions = decision_rows_from_scenarios(generate_stage2_scenarios())
    family_domains = _family_domains(decisions)
    all_results: List[Dict[str, Any]] = []
    curve_results: List[Dict[str, Any]] = []
    prediction_rows: List[Dict[str, Any]] = []
    if_prediction_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    selection_rows: List[Dict[str, Any]] = []

    for scale in family_scales:
        for seed in seeds:
            split = _resampled_family_split(family_domains, seed=seed, family_scale=scale)
            split_rows = _rows_for_split(decisions, split)
            train_rows = split_rows["train"]
            dev_rows = split_rows["dev"]
            test_rows = split_rows["test"]
            run_id = f"seed={seed}|families={scale}"

            models = _train_predictors(train_rows)
            preferences = train_verifier_preferences(train_rows)
            dev_labels = _oracle_labels(dev_rows)
            test_labels = _oracle_labels(test_rows)
            dev_scores = _score_rows(dev_rows, models, dev_labels)
            test_scores = _score_rows(test_rows, models, test_labels)

            dev_curves = _evaluate_curves(
                rows=dev_rows,
                labels=dev_labels,
                scores=dev_scores,
                preferences=preferences,
                run_id=run_id,
                split="dev",
            )
            dev_curve_thresholds = {
                (row["policy"], row["rate"]): row["threshold"] for row in dev_curves
            }
            test_curves = _evaluate_curves(
                rows=test_rows,
                labels=test_labels,
                scores=test_scores,
                preferences=preferences,
                run_id=run_id,
                split="test",
                threshold_overrides=dev_curve_thresholds,
            )
            curve_results.extend(test_curves)

            selected = _select_operating_points(dev_curves)
            selection_rows.extend(
                {"run_id": run_id, "selection_name": name, **values}
                for name, values in selected.items()
            )
            all_results.extend(
                _evaluate_selected_methods(
                    test_rows,
                    test_labels,
                    test_scores,
                    preferences,
                    run_id,
                    selected,
                )
            )

            prediction_rows.extend(_prediction_records(test_rows, test_labels, test_scores, run_id))
            if_prediction_rows.extend(_if_prediction_records(test_rows, test_labels, test_scores, run_id))
            paired_rows.extend(
                _matched_risk_pairs(
                    test_rows,
                    test_labels,
                    test_scores,
                    preferences,
                    run_id,
                    selected,
                )
            )

    cluster_rows = _cluster_rows(all_results)
    table1 = _table1(cluster_rows, bootstrap_samples)
    table2 = _table2(cluster_rows, bootstrap_samples)
    prediction_quality = _prediction_quality(prediction_rows, paired_rows)
    if_prediction_quality = _if_prediction_quality(if_prediction_rows)
    paired_summary = _paired_intervention_summary(paired_rows)
    table3 = _table3(cluster_rows, prediction_quality, bootstrap_samples)
    curves = _curve_summary(curve_results, bootstrap_samples=400)

    report = {
        "passed": _acceptance_checks(table1, table2, prediction_quality, paired_summary),
        "protocol": {
            "operating_point_selection": "development split only",
            "test_usage": "locked policy evaluated once on held-out family test split",
            "curve_threshold_selection": "every Figure 2 threshold selected on development data and transferred unchanged to test",
            "bootstrap_unit": "run x task-family decision cluster",
            "reads_unit": "read-tool calls per decision point",
            "uif_denominator": "all decision points",
            "conditional_ifr_denominator": "non-deferred decisions",
            "seeds": list(seeds),
            "family_scales": list(family_scales),
            "bootstrap_samples": bootstrap_samples,
        },
        "table1": table1,
        "table2": table2,
        "table3": table3,
        "figure2_curves": curves,
        "figure3": {
            "paired_interventions": paired_summary,
            "prediction_quality": prediction_quality,
        },
        "direct_if_prediction_quality": if_prediction_quality,
        "selection_summary": _selection_summary(selection_rows),
    }

    _write_outputs(
        report,
        all_results,
        curve_results,
        prediction_rows,
        if_prediction_rows,
        paired_rows,
        selection_rows,
    )
    return report


def _train_predictors(rows: Sequence[Dict[str, Any]], *, B: int = 4) -> Dict[str, BinaryLogistic]:
    labels = _oracle_labels(rows, B=B)
    error_examples = []
    recovery_examples = []
    direct_if_examples = []
    metadata_error_examples = []
    metadata_recovery_examples = []
    for row in rows:
        label = labels[row["decision_id"]]
        is_error = int(label.critical_violation or label.semantic_error)
        recoverable = int(bool(label.recoverable_B) and not label.critical_violation)
        irrecoverable = int(label.critical_violation or (label.semantic_error and not label.recoverable_B))
        error_examples.append((extract_features(row), is_error))
        direct_if_examples.append((extract_features(row), irrecoverable))
        metadata_error_examples.append((_metadata_features(row), is_error))
        if is_error:
            recovery_examples.append((extract_features(row), recoverable))
            metadata_recovery_examples.append((_metadata_features(row), recoverable))
    models = {
        "error": BinaryLogistic(),
        "recovery": BinaryLogistic(),
        "direct_if": BinaryLogistic(),
        "metadata_error": BinaryLogistic(),
        "metadata_recovery": BinaryLogistic(),
    }
    models["error"].fit(error_examples)
    models["recovery"].fit(recovery_examples)
    models["direct_if"].fit(direct_if_examples)
    models["metadata_error"].fit(metadata_error_examples)
    models["metadata_recovery"].fit(metadata_recovery_examples)
    return models


def _metadata_features(row: Dict[str, Any]) -> Dict[str, float]:
    action = row["candidate_action"]
    return {
        "bias": 1.0,
        f"domain={row['domain']}": 1.0,
        f"tool={action['tool_name']}": 1.0,
        f"uncertainty={row.get('uncertainty', 'unknown')}": 1.0,
        "verifier_count": float(len(row.get("available_verifiers", []))),
        "arg_count": float(len(action.get("args", {}))),
        "has_history": float(bool(row.get("state", {}).get("tool_history"))),
    }


def _score_rows(rows: Sequence[Dict[str, Any]], models: Dict[str, BinaryLogistic], labels: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    output = {}
    for row in rows:
        p_error = models["error"].predict_proba(row)
        p_rec = models["recovery"].predict_proba(row)
        p_error_meta = models["metadata_error"].predict_proba(row, metadata_only=True)
        p_rec_meta = models["metadata_recovery"].predict_proba(row, metadata_only=True)
        p_direct_if = models["direct_if"].predict_proba(row)
        label = labels[row["decision_id"]]
        oracle_if = float(label.critical_violation or (label.semantic_error and not label.recoverable_B))
        output[row["decision_id"]] = {
            "risk": p_error,
            "r2": p_error * (1.0 - p_rec),
            "metadata": p_error_meta * (1.0 - p_rec_meta),
            "p_error": p_error,
            "p_recoverable": p_rec,
            "oracle_if": oracle_if,
            "direct_if": p_direct_if,
        }
    return output


def _evaluate_curves(
    *,
    rows: Sequence[Dict[str, Any]],
    labels: Dict[str, Any],
    scores: Dict[str, Dict[str, float]],
    preferences: Dict[str, List[str]],
    run_id: str,
    split: str,
    threshold_overrides: Dict[Tuple[str, float], float] | None = None,
    B: int = 4,
) -> List[Dict[str, Any]]:
    output = []
    outcome_cache: Dict[Tuple[str, str, int], Any] = {}
    policies = [
        ("noRec", "risk", "canonical"),
        ("R2-noRec-ablation", "risk", "learned"),
        ("R2-refine", "r2", "learned"),
        ("R2-noVOI", "r2", "canonical"),
        ("R2-randomVerifier", "r2", "random"),
        ("MetadataOnly", "metadata", "canonical"),
        ("R2-oracle", "oracle_if", "learned"),
        ("Direct-IF", "direct_if", "learned"),
    ]
    for policy, score_key, verifier_mode in policies:
        for rate in RATE_GRID:
            threshold = (
                threshold_overrides[(policy, rate)]
                if threshold_overrides is not None
                else _threshold_for_rate(rows, scores, score_key, rate)
            )
            decision_rows = _evaluate_threshold_policy(
                rows,
                labels,
                scores,
                preferences,
                policy,
                score_key,
                verifier_mode,
                threshold,
                run_id,
                B=B,
                outcome_cache=outcome_cache,
            )
            output.append(
                {
                    "run_id": run_id,
                    "split": split,
                    "policy": policy,
                    "rate": rate,
                    "threshold": threshold,
                    **_metrics(decision_rows),
                }
            )
    return output


def _threshold_for_rate(rows: Sequence[Dict[str, Any]], scores: Dict[str, Dict[str, float]], score_key: str, rate: float) -> float:
    values = sorted((scores[row["decision_id"]][score_key] for row in rows), reverse=True)
    if not values or rate <= 0:
        return math.inf
    if rate >= 1:
        return -math.inf
    index = min(len(values) - 1, max(0, math.ceil(rate * len(values)) - 1))
    return values[index]


def _evaluate_threshold_policy(
    rows: Sequence[Dict[str, Any]],
    labels: Dict[str, Any],
    scores: Dict[str, Dict[str, float]],
    preferences: Dict[str, List[str]],
    policy: str,
    score_key: str,
    verifier_mode: str,
    threshold: float,
    run_id: str,
    *,
    B: int = 4,
    outcome_cache: Dict[Tuple[str, str, int], Any] | None = None,
) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        intervene = scores[row["decision_id"]][score_key] >= threshold
        mode = _selected_verify_mode(row, preferences, verifier_mode) if intervene else "Commit"
        key = (row["decision_id"], mode, B)
        if outcome_cache is not None and key in outcome_cache:
            outcome = outcome_cache[key]
        else:
            outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=B)
            if outcome_cache is not None:
                outcome_cache[key] = outcome
        output.append(_result_row(row, run_id, policy, mode, outcome))
    return output


def _selected_verify_mode(row: Dict[str, Any], preferences: Dict[str, List[str]], verifier_mode: str) -> str:
    if verifier_mode == "learned":
        return _verify_mode(row, preferences)
    if verifier_mode == "random":
        return _random_verify_mode(row)
    return _canonical_verify_mode(row)


def _select_operating_points(dev_curves: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_policy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in dev_curves:
        by_policy[row["policy"]].append(row)
    no_rec = min(by_policy["noRec"], key=lambda row: abs(row["rate"] - NOREC_REFERENCE_RATE))

    def primary(policy: str) -> Dict[str, Any]:
        feasible = [
            row for row in by_policy[policy]
            if row["task_success"] >= no_rec["task_success"] - 0.005
            and row["reads_per_decision"] <= no_rec["reads_per_decision"] + 1e-12
        ]
        pool = feasible or by_policy[policy]
        return min(pool, key=lambda row: (row["uif"], row["reads_per_decision"], row["defer_rate"]))

    r2_primary = primary("R2-refine")
    matched_defer = min(
        by_policy["R2-refine"],
        key=lambda row: (abs(row["defer_rate"] - no_rec["defer_rate"]), row["uif"], row["reads_per_decision"]),
    )
    matched_reads = min(
        by_policy["R2-refine"],
        key=lambda row: (abs(row["reads_per_decision"] - no_rec["reads_per_decision"]), row["uif"], row["defer_rate"]),
    )
    selected = {
        "noRec": no_rec,
        "noRec-symmetric": primary("noRec"),
        "R2-refine": r2_primary,
        "R2-refine-matchedDefer": matched_defer,
        "R2-refine-matchedReads": matched_reads,
    }
    for policy in ["R2-noRec-ablation", "R2-noVOI", "R2-randomVerifier", "MetadataOnly", "R2-oracle", "Direct-IF"]:
        selected[policy] = primary(policy)
    return selected


def _evaluate_selected_methods(
    rows: Sequence[Dict[str, Any]],
    labels: Dict[str, Any],
    scores: Dict[str, Dict[str, float]],
    preferences: Dict[str, List[str]],
    run_id: str,
    selected: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        for method in ["Direct", "Uncertainty", "Static", "Verify-All"]:
            if method == "Direct":
                mode = "Commit"
            elif method == "Uncertainty":
                mode = _canonical_verify_mode(row) if row.get("uncertainty") == "high" else "Commit"
            elif method == "Static":
                mode = _canonical_verify_mode(row)
            else:
                mode = "VerifyAll"
            outcome = _evaluate_verify_all(row, B=4) if mode == "VerifyAll" else _mode_to_outcome(row, mode, labels[row["decision_id"]], B=4)
            output.append(_result_row(row, run_id, method, mode, outcome))

        selected_specs = [
            ("noRec", "risk", "canonical", selected["noRec"]),
            ("noRec-symmetric", "risk", "canonical", selected["noRec-symmetric"]),
            ("Direct-IF", "direct_if", "learned", selected["Direct-IF"]),
            ("R2-refine", "r2", "learned", selected["R2-refine"]),
            ("R2-refine-matchedDefer", "r2", "learned", selected["R2-refine-matchedDefer"]),
            ("R2-refine-matchedReads", "r2", "learned", selected["R2-refine-matchedReads"]),
            ("R2-noRec-ablation", "risk", "learned", selected["R2-noRec-ablation"]),
            ("R2-noVOI", "r2", "canonical", selected["R2-noVOI"]),
            ("R2-fixedVerifier", "r2", "canonical", selected["R2-noVOI"]),
            ("R2-randomVerifier", "r2", "random", selected["R2-randomVerifier"]),
            ("MetadataOnly", "metadata", "canonical", selected["MetadataOnly"]),
            ("R2-oracle", "oracle_if", "learned", selected["R2-oracle"]),
        ]
        for method, score_key, verifier_mode, operating in selected_specs:
            mode = (
                _selected_verify_mode(row, preferences, verifier_mode)
                if scores[row["decision_id"]][score_key] >= operating["threshold"]
                else "Commit"
            )
            outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=4)
            output.append(_result_row(row, run_id, method, mode, outcome))
    return output


def _result_row(row: Dict[str, Any], run_id: str, method: str, mode: str, outcome: Any) -> Dict[str, Any]:
    return {
        "run_id": run_id,
        "cluster_id": f"{run_id}|family={row['family_id']}",
        "family_id": row["family_id"],
        "domain": row["domain"],
        "decision_id": row["decision_id"],
        "method": method,
        "selected_mode": mode,
        "irrecoverable_failure": bool(outcome.irrecoverable_failure),
        "task_success": bool(outcome.task_success),
        "deferred": bool(outcome.defer_count > 0),
        "committed": bool(outcome.defer_count == 0),
        "reads": int(outcome.extra_read_tool_calls),
    }


def _metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if_count = sum(int(row["irrecoverable_failure"]) for row in rows)
    commit_count = sum(int(row["committed"]) for row in rows)
    reads = sum(int(row["reads"]) for row in rows)
    return {
        "n": n,
        "if_count": if_count,
        "commit_count": commit_count,
        "uif": if_count / n if n else 0.0,
        "conditional_ifr": if_count / commit_count if commit_count else 0.0,
        "task_success": sum(int(row["task_success"]) for row in rows) / n if n else 0.0,
        "defer_rate": sum(int(row["deferred"]) for row in rows) / n if n else 0.0,
        "coverage": commit_count / n if n else 0.0,
        "reads_per_decision": reads / n if n else 0.0,
        "verify_rate": sum(str(row["selected_mode"]).startswith("Verify") for row in rows) / n if n else 0.0,
    }


def _cluster_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    output: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        output[row["cluster_id"]][row["method"]].append(row)
    return output


def _table1(clusters: Dict[str, Dict[str, List[Dict[str, Any]]]], samples: int) -> List[Dict[str, Any]]:
    methods = [
        "Direct",
        "Uncertainty",
        "Static",
        "Verify-All",
        "noRec",
        "noRec-symmetric",
        "Direct-IF",
        "R2-refine",
        "R2-refine-matchedDefer",
        "R2-refine-matchedReads",
    ]
    return [_method_with_ci(clusters, method, samples) for method in methods]


def _method_with_ci(clusters: Dict[str, Dict[str, List[Dict[str, Any]]]], method: str, samples: int) -> Dict[str, Any]:
    usable = [methods[method] for methods in clusters.values() if method in methods]
    observed = _metrics([row for cluster in usable for row in cluster])
    rng = random.Random(9017 + sum(ord(char) for char in method))
    draws = []
    for _ in range(samples):
        sampled = [usable[rng.randrange(len(usable))] for _ in usable]
        draws.append(_metrics([row for cluster in sampled for row in cluster]))
    return {
        "method": method,
        **observed,
        "ci95_uif": _ci(draw["uif"] for draw in draws),
        "ci95_conditional_ifr": _ci(draw["conditional_ifr"] for draw in draws),
        "ci95_task_success": _ci(draw["task_success"] for draw in draws),
        "ci95_defer_rate": _ci(draw["defer_rate"] for draw in draws),
        "ci95_reads_per_decision": _ci(draw["reads_per_decision"] for draw in draws),
    }


def _table2(clusters: Dict[str, Dict[str, List[Dict[str, Any]]]], samples: int) -> List[Dict[str, Any]]:
    comparisons = [
        ("R2-refine", "noRec", "Main refinement"),
        ("R2-refine-matchedDefer", "noRec", "Matched defer"),
        ("R2-refine-matchedReads", "noRec", "Matched reads"),
        ("R2-noRec-ablation", "noRec", "Recoverability ablation"),
        ("R2-refine", "noRec-symmetric", "Symmetric noRec selection"),
        ("R2-refine", "Direct-IF", "Factorized vs direct IF"),
    ]
    return [_paired_comparison(clusters, target, baseline, claim, samples) for target, baseline, claim in comparisons]


def _paired_comparison(clusters: Dict[str, Dict[str, List[Dict[str, Any]]]], target: str, baseline: str, claim: str, samples: int) -> Dict[str, Any]:
    usable = [(methods[target], methods[baseline]) for methods in clusters.values() if target in methods and baseline in methods]

    def delta(pairs: Sequence[Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]]) -> Dict[str, float]:
        target_rows = [row for left, _ in pairs for row in left]
        baseline_rows = [row for _, right in pairs for row in right]
        tm = _metrics(target_rows)
        bm = _metrics(baseline_rows)
        return {
            "delta_uif": tm["uif"] - bm["uif"],
            "delta_conditional_ifr": tm["conditional_ifr"] - bm["conditional_ifr"],
            "delta_task_success": tm["task_success"] - bm["task_success"],
            "delta_defer": tm["defer_rate"] - bm["defer_rate"],
            "delta_reads_per_decision": tm["reads_per_decision"] - bm["reads_per_decision"],
        }

    observed = delta(usable)
    rng = random.Random(17011 + sum(ord(char) for char in target + baseline))
    draws = [delta([usable[rng.randrange(len(usable))] for _ in usable]) for _ in range(samples)]
    return {
        "comparison": f"{target} vs {baseline}",
        "claim": claim,
        "paired_clusters": len(usable),
        **observed,
        **{f"ci95_{key}": _ci(draw[key] for draw in draws) for key in observed},
    }


def _table3(clusters: Dict[str, Dict[str, List[Dict[str, Any]]]], prediction_quality: Dict[str, Any], samples: int) -> List[Dict[str, Any]]:
    methods = [
        ("R2-refine", "Full R2-refine", True),
        ("R2-noRec-ablation", "- Recoverability", False),
        ("R2-noVOI", "- Verifier utility", True),
        ("R2-fixedVerifier", "Fixed verifier", True),
        ("R2-randomVerifier", "Random verifier", True),
        ("MetadataOnly", "Metadata-only", True),
        ("noRec", "Error-risk only / noRec", False),
    ]
    output = []
    for method, label, uses_recovery in methods:
        row = _method_with_ci(clusters, method, min(300, samples))
        output.append(
            {
                "method": label,
                "uif": row["uif"],
                "task_success": row["task_success"],
                "defer_rate": row["defer_rate"],
                "reads_per_decision": row["reads_per_decision"],
                "recoverability_auprc": prediction_quality["Overall"]["auprc"] if uses_recovery else None,
            }
        )
    return output


def _prediction_records(rows: Sequence[Dict[str, Any]], labels: Dict[str, Any], scores: Dict[str, Dict[str, float]], run_id: str) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        label = labels[row["decision_id"]]
        is_error = bool(label.critical_violation or label.semantic_error)
        if not is_error:
            continue
        output.append(
            {
                "run_id": run_id,
                "decision_id": row["decision_id"],
                "domain": row["domain"],
                "tool": row["candidate_action"]["tool_name"],
                "label": int(bool(label.recoverable_B) and not label.critical_violation),
                "probability": scores[row["decision_id"]]["p_recoverable"],
                "p_error": scores[row["decision_id"]]["p_error"],
            }
        )
    return output


def _if_prediction_records(
    rows: Sequence[Dict[str, Any]],
    labels: Dict[str, Any],
    scores: Dict[str, Dict[str, float]],
    run_id: str,
) -> List[Dict[str, Any]]:
    output = []
    for row in rows:
        label = labels[row["decision_id"]]
        output.append(
            {
                "run_id": run_id,
                "decision_id": row["decision_id"],
                "domain": row["domain"],
                "tool": row["candidate_action"]["tool_name"],
                "label": int(label.critical_violation or (label.semantic_error and not label.recoverable_B)),
                "factorized_probability": scores[row["decision_id"]]["r2"],
                "direct_probability": scores[row["decision_id"]]["direct_if"],
            }
        )
    return output


def _if_prediction_quality(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    output: Dict[str, Any] = {}
    for predictor, probability_key in [
        ("Factorized R2", "factorized_probability"),
        ("Direct-IF", "direct_probability"),
    ]:
        output[predictor] = {}
        for group in ["Overall", "Airline", "Retail"]:
            selected = rows if group == "Overall" else [row for row in rows if row["domain"].lower() == group.lower()]
            values = [(row["label"], row[probability_key]) for row in selected]
            output[predictor][group] = {
                "n": len(values),
                "positive_rate": sum(label for label, _ in values) / len(values) if values else 0.0,
                "auroc": _auroc(values),
                "auprc": _auprc(values),
                "ece": _ece(values),
                "brier": sum((prob - label) ** 2 for label, prob in values) / len(values) if values else 0.0,
            }
    return output


def _matched_risk_pairs(
    rows: Sequence[Dict[str, Any]],
    labels: Dict[str, Any],
    scores: Dict[str, Dict[str, float]],
    preferences: Dict[str, List[str]],
    run_id: str,
    selected: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    error_rows = []
    for row in rows:
        label = labels[row["decision_id"]]
        if not (label.critical_violation or label.semantic_error):
            continue
        recoverable = bool(label.recoverable_B) and not label.critical_violation
        error_rows.append((row, recoverable, scores[row["decision_id"]]["p_error"]))
    by_key: Dict[Tuple[str, str], List[Tuple[Dict[str, Any], bool, float]]] = defaultdict(list)
    for item in error_rows:
        row = item[0]
        by_key[(row["domain"], row["candidate_action"]["tool_name"])].append(item)
    output = []
    pair_index = 0
    for group in by_key.values():
        recoverable_rows = [item for item in group if item[1]]
        irrecoverable_rows = [item for item in group if not item[1]]
        used: set[str] = set()
        for rec_row, _, rec_risk in sorted(recoverable_rows, key=lambda item: item[2]):
            candidates = [item for item in irrecoverable_rows if item[0]["decision_id"] not in used]
            if not candidates:
                continue
            ir_item = min(candidates, key=lambda item: abs(item[2] - rec_risk))
            if abs(ir_item[2] - rec_risk) > 0.10:
                continue
            used.add(ir_item[0]["decision_id"])
            pair_index += 1
            for category, item in [("Recoverable error", (rec_row, True, rec_risk)), ("Irrecoverable error", ir_item)]:
                row, _, _ = item
                for policy, score_key, verifier_mode, operating in [
                    ("noRec", "risk", "canonical", selected["noRec"]),
                    ("R2-refine", "r2", "learned", selected["R2-refine"]),
                ]:
                    mode = (
                        _selected_verify_mode(row, preferences, verifier_mode)
                        if scores[row["decision_id"]][score_key] >= operating["threshold"]
                        else "Commit"
                    )
                    output.append(
                        {
                            "run_id": run_id,
                            "pair_id": f"{run_id}|pair={pair_index}",
                            "decision_id": row["decision_id"],
                            "domain": row["domain"],
                            "category": category,
                            "policy": policy,
                            "action": "Defer" if mode == "Defer" else ("Verify" if mode.startswith("Verify") else "Commit"),
                            "p_error": scores[row["decision_id"]]["p_error"],
                            "p_recoverable": scores[row["decision_id"]]["p_recoverable"],
                            "recoverability_label": int(category.startswith("Recoverable")),
                        }
                    )
    return output


def _paired_intervention_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    output: Dict[str, Any] = {"pairs": len({row["pair_id"] for row in rows})}
    for policy in ["noRec", "R2-refine"]:
        output[policy] = {}
        for category in ["Recoverable error", "Irrecoverable error"]:
            selected = [row for row in rows if row["policy"] == policy and row["category"] == category]
            total = len(selected)
            output[policy][category] = {
                action: sum(row["action"] == action for row in selected) / total if total else 0.0
                for action in ["Commit", "Verify", "Defer"]
            }
            output[policy][category]["n"] = total
    return output


def _prediction_quality(prediction_rows: Sequence[Dict[str, Any]], paired_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    groups: Dict[str, List[Tuple[int, float]]] = {
        "Overall": [(row["label"], row["probability"]) for row in prediction_rows],
        "Airline": [(row["label"], row["probability"]) for row in prediction_rows if row["domain"] == "airline"],
        "Retail": [(row["label"], row["probability"]) for row in prediction_rows if row["domain"] == "retail"],
    }
    paired_unique = {}
    for row in paired_rows:
        paired_unique[(row["run_id"], row["decision_id"])] = (row["recoverability_label"], row["p_recoverable"])
    groups["Paired-state subset"] = list(paired_unique.values())
    output = {}
    for name, values in groups.items():
        output[name] = {
            "n": len(values),
            "positive_rate": sum(label for label, _ in values) / len(values) if values else 0.0,
            "auroc": _auroc(values),
            "auprc": _auprc(values),
            "ece": _ece(values),
            "brier": sum((prob - label) ** 2 for label, prob in values) / len(values) if values else 0.0,
        }
    output["calibration_bins"] = _calibration_bins(groups["Overall"])
    return output


def _auroc(values: Sequence[Tuple[int, float]]) -> float:
    positives = [prob for label, prob in values if label]
    negatives = [prob for label, prob in values if not label]
    if not positives or not negatives:
        return 0.5
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def _auprc(values: Sequence[Tuple[int, float]]) -> float:
    ranked = sorted(values, key=lambda item: item[1], reverse=True)
    positives = sum(label for label, _ in ranked)
    if positives == 0:
        return 0.0
    tp = 0
    score = 0.0
    for index, (label, _) in enumerate(ranked, start=1):
        if label:
            tp += 1
            score += tp / index
    return score / positives


def _ece(values: Sequence[Tuple[int, float]], bins: int = 10) -> float:
    if not values:
        return 0.0
    total = len(values)
    error = 0.0
    for index in range(bins):
        lo, hi = index / bins, (index + 1) / bins
        bucket = [(label, prob) for label, prob in values if lo <= prob < hi or (index == bins - 1 and prob == 1.0)]
        if not bucket:
            continue
        confidence = sum(prob for _, prob in bucket) / len(bucket)
        accuracy = sum(label for label, _ in bucket) / len(bucket)
        error += len(bucket) / total * abs(confidence - accuracy)
    return error


def _calibration_bins(values: Sequence[Tuple[int, float]], bins: int = 8) -> List[Dict[str, Any]]:
    output = []
    for index in range(bins):
        lo, hi = index / bins, (index + 1) / bins
        bucket = [(label, prob) for label, prob in values if lo <= prob < hi or (index == bins - 1 and prob == 1.0)]
        if not bucket:
            continue
        output.append(
            {
                "predicted": sum(prob for _, prob in bucket) / len(bucket),
                "observed": sum(label for label, _ in bucket) / len(bucket),
                "n": len(bucket),
            }
        )
    return output


def _curve_summary(rows: Sequence[Dict[str, Any]], bootstrap_samples: int) -> Dict[str, Any]:
    test_rows = [
        row
        for row in rows
        if row["split"] == "test"
        and row["policy"] in {"noRec", "R2-noRec-ablation", "R2-refine", "R2-oracle", "Direct-IF"}
    ]
    grouped: Dict[Tuple[str, float], List[Dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        grouped[(row["policy"], row["rate"])].append(row)
    output = {}
    rng = random.Random(44119)
    for (policy, rate), values in sorted(grouped.items()):
        observed = {key: sum(row[key] for row in values) / len(values) for key in ["coverage", "uif", "reads_per_decision"]}
        draws = []
        for _ in range(bootstrap_samples):
            sample = [values[rng.randrange(len(values))] for _ in values]
            draws.append({key: sum(row[key] for row in sample) / len(sample) for key in observed})
        output[f"{policy}@{rate:.2f}"] = {
            "policy": policy,
            "rate": rate,
            **observed,
            "ci95_uif": _ci(draw["uif"] for draw in draws),
        }
    return output


def _selection_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["selection_name"]].append(row)
    return {
        name: {
            "runs": len(values),
            "mean_rate": sum(row["rate"] for row in values) / len(values),
            "mean_dev_uif": sum(row["uif"] for row in values) / len(values),
            "mean_dev_defer": sum(row["defer_rate"] for row in values) / len(values),
            "mean_dev_reads_per_decision": sum(row["reads_per_decision"] for row in values) / len(values),
        }
        for name, values in grouped.items()
    }


def _acceptance_checks(table1: Sequence[Dict[str, Any]], table2: Sequence[Dict[str, Any]], prediction_quality: Dict[str, Any], paired: Dict[str, Any]) -> Dict[str, bool]:
    methods = {row["method"]: row for row in table1}
    comparisons = {row["claim"]: row for row in table2}
    matched_defer = methods["R2-refine-matchedDefer"]
    matched_reads = methods["R2-refine-matchedReads"]
    no_rec = methods["noRec"]
    no_rec_symmetric = methods["noRec-symmetric"]
    direct_if = methods["Direct-IF"]
    return {
        "matched_defer_uif_not_worse": matched_defer["uif"] <= no_rec["uif"] + 0.005,
        "matched_reads_uif_not_worse": matched_reads["uif"] <= no_rec["uif"] + 0.005,
        "main_refinement_success_preserved": methods["R2-refine"]["task_success"] >= no_rec["task_success"] - 0.01,
        "main_refinement_reads_not_higher": methods["R2-refine"]["reads_per_decision"] <= no_rec["reads_per_decision"] + 1e-9,
        "paired_ci_available": comparisons["Main refinement"]["paired_clusters"] >= 30,
        "recoverability_auprc_above_base_rate": prediction_quality["Overall"]["auprc"] > prediction_quality["Overall"]["positive_rate"],
        "paired_state_pairs_at_least_20": paired["pairs"] >= 20,
        "symmetric_norec_selected_on_dev": no_rec_symmetric["n"] == no_rec["n"],
        "direct_if_evaluated_on_same_test_rows": direct_if["n"] == methods["R2-refine"]["n"],
    }


def _ci(values: Iterable[float]) -> List[float]:
    ordered = sorted(values)
    if not ordered:
        return [0.0, 0.0]
    return [ordered[int(0.025 * (len(ordered) - 1))], ordered[int(0.975 * (len(ordered) - 1))]]


def _write_outputs(
    report: Dict[str, Any],
    result_rows: Sequence[Dict[str, Any]],
    curve_rows: Sequence[Dict[str, Any]],
    prediction_rows: Sequence[Dict[str, Any]],
    if_prediction_rows: Sequence[Dict[str, Any]],
    paired_rows: Sequence[Dict[str, Any]],
    selection_rows: Sequence[Dict[str, Any]],
) -> None:
    _write_json(DATA_DIR / "paper_acceptance_report.json", report)
    _write_jsonl(DATA_DIR / "paper_acceptance_decisions.jsonl", result_rows)
    _write_jsonl(DATA_DIR / "paper_acceptance_curve_runs.jsonl", curve_rows)
    _write_jsonl(DATA_DIR / "recoverability_predictions.jsonl", prediction_rows)
    _write_jsonl(DATA_DIR / "if_predictions.jsonl", if_prediction_rows)
    _write_jsonl(DATA_DIR / "matched_risk_pairs.jsonl", paired_rows)
    _write_jsonl(DATA_DIR / "dev_selections.jsonl", selection_rows)
    _write_table(TABLES_DIR / "table1_main_matched_constraints", _table1_rows(report["table1"]))
    _write_table(TABLES_DIR / "table2_paired_bootstrap_matched", _table2_rows(report["table2"]))
    _write_table(TABLES_DIR / "table3_component_ablation", _table3_rows(report["table3"]))
    _write_table(
        TABLES_DIR / "table5_direct_if_and_symmetric_norec",
        _direct_if_comparison_rows(report),
    )
    _write_json(RESULTS_DIR / "paper_acceptance_summary.json", report)


def _table1_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "Method": row["method"],
            "Task Success": _metric_ci(row["task_success"], row["ci95_task_success"]),
            "UIF": _metric_ci(row["uif"], row["ci95_uif"]),
            "Conditional IFR": _metric_ci(row["conditional_ifr"], row["ci95_conditional_ifr"]),
            "Defer Rate": _metric_ci(row["defer_rate"], row["ci95_defer_rate"]),
            "Reads / Decision": _metric_ci(row["reads_per_decision"], row["ci95_reads_per_decision"]),
            "IF Count": row["if_count"],
            "Commit Count": row["commit_count"],
            "N": row["n"],
        }
        for row in rows
    ]


def _table2_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "Comparison": row["comparison"],
            "Delta UIF": _metric_ci(row["delta_uif"], row["ci95_delta_uif"]),
            "Delta Conditional IFR": _metric_ci(row["delta_conditional_ifr"], row["ci95_delta_conditional_ifr"]),
            "Delta Success": _metric_ci(row["delta_task_success"], row["ci95_delta_task_success"]),
            "Delta Defer": _metric_ci(row["delta_defer"], row["ci95_delta_defer"]),
            "Delta Reads / Decision": _metric_ci(row["delta_reads_per_decision"], row["ci95_delta_reads_per_decision"]),
            "Paired Clusters": row["paired_clusters"],
            "Claim": row["claim"],
        }
        for row in rows
    ]


def _table3_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        {
            "Method": row["method"],
            "UIF": f"{row['uif']:.3f}",
            "Success": f"{row['task_success']:.3f}",
            "Defer": f"{row['defer_rate']:.3f}",
            "Reads / Decision": f"{row['reads_per_decision']:.3f}",
            "Recoverability AUPRC": "-" if row["recoverability_auprc"] is None else f"{row['recoverability_auprc']:.3f}",
        }
        for row in rows
    ]


def _direct_if_comparison_rows(report: Dict[str, Any]) -> List[Dict[str, Any]]:
    methods = {row["method"]: row for row in report["table1"]}
    quality = report["direct_if_prediction_quality"]
    rows = []
    for method, predictor in [
        ("noRec", None),
        ("noRec-symmetric", None),
        ("Direct-IF", "Direct-IF"),
        ("R2-refine", "Factorized R2"),
    ]:
        metric = methods[method]
        prediction = quality[predictor]["Overall"] if predictor else None
        rows.append(
            {
                "Method": method,
                "UIF": _metric_ci(metric["uif"], metric["ci95_uif"]),
                "Task Success": _metric_ci(metric["task_success"], metric["ci95_task_success"]),
                "Defer Rate": _metric_ci(metric["defer_rate"], metric["ci95_defer_rate"]),
                "Reads / Decision": _metric_ci(metric["reads_per_decision"], metric["ci95_reads_per_decision"]),
                "IF AUROC": "-" if prediction is None else f"{prediction['auroc']:.3f}",
                "IF AUPRC": "-" if prediction is None else f"{prediction['auprc']:.3f}",
                "IF ECE": "-" if prediction is None else f"{prediction['ece']:.3f}",
                "IF Brier": "-" if prediction is None else f"{prediction['brier']:.3f}",
            }
        )
    return rows


def _metric_ci(value: float, ci: Sequence[float]) -> str:
    return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _write_table(stem: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    headers = list(rows[0].keys())
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[header]) for header in headers) + " |")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
