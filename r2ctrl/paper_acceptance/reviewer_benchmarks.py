from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Callable, Dict, Mapping, Sequence

from r2ctrl.controller.features import extract_features
from r2ctrl.controller.train import train_verifier_preferences
from r2ctrl.paper_acceptance.evaluate import (
    RATE_GRID,
    BinaryLogistic,
    _auprc,
    _auroc,
    _ece,
    _evaluate_threshold_policy,
    _family_domains,
    _metadata_features,
    _metrics,
    _oracle_labels,
    _resampled_family_split,
    _rows_for_split,
    _threshold_for_rate,
)
from r2ctrl.paper_acceptance.reviewer_models import (
    MultiTaskSparseMLP,
    SparseMLP,
    drop_feature_prefixes,
    interaction_features,
    visible_context_features,
)
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios


FeatureFn = Callable[[Dict[str, Any]], Dict[str, float]]


METHOD_SPECS = {
    "Risk-only": ("risk", "learned"),
    "Direct-IF Logistic": ("direct_logistic", "learned"),
    "Direct-IF + interactions": ("direct_interactions", "learned"),
    "Direct-IF MLP": ("direct_mlp", "learned"),
    "Multi-task direct head": ("multitask_direct", "learned"),
    "Multi-task factorized": ("multitask_factorized", "learned"),
    "R2": ("r2", "learned"),
    "R2 canonical verifier": ("r2", "canonical"),
    "R2 shuffled recovery": ("r2_shuffled", "learned"),
    "No uncertainty": ("r2_no_uncertainty", "learned"),
    "No tool identity": ("r2_no_tool", "learned"),
    "No arguments": ("r2_no_args", "learned"),
    "Visible-context only": ("r2_visible", "learned"),
    "Metadata-only": ("r2_metadata", "learned"),
}


def run_capacity_and_ablation(
    *, seeds: Sequence[int], family_scale: int = 36
) -> Dict[str, Any]:
    decisions = decision_rows_from_scenarios(generate_stage2_scenarios())
    family_domains = _family_domains(decisions)
    result_rows: list[Dict[str, Any]] = []
    curve_rows: list[Dict[str, Any]] = []
    prediction_rows: list[Dict[str, Any]] = []
    parameter_rows: list[Dict[str, Any]] = []
    selection_rows: list[Dict[str, Any]] = []

    for seed in seeds:
        split = _resampled_family_split(family_domains, seed=seed, family_scale=family_scale)
        by_split = _rows_for_split(decisions, split)
        train_rows, dev_rows, test_rows = (
            by_split["train"], by_split["dev"], by_split["test"]
        )
        run_id = f"reviewer|seed={seed}|families={family_scale}"
        train_labels = _oracle_labels(train_rows)
        dev_labels = _oracle_labels(dev_rows)
        test_labels = _oracle_labels(test_rows)
        models = _train_all(train_rows, train_labels, seed)
        preferences = train_verifier_preferences(train_rows)
        dev_scores = _score_all(dev_rows, models)
        test_scores = _score_all(test_rows, models)

        dev_curves = _curves(
            dev_rows, dev_labels, dev_scores, preferences, run_id, split="dev"
        )
        selected = _select_symmetric(dev_curves)
        selection_rows.extend(
            {"run_id": run_id, "method": method, **point}
            for method, point in selected.items()
        )
        threshold_overrides = {
            (row["method"], row["rate"]): row["threshold"] for row in dev_curves
        }
        test_curves = _curves(
            test_rows,
            test_labels,
            test_scores,
            preferences,
            run_id,
            split="test",
            threshold_overrides=threshold_overrides,
            methods={"Risk-only", "Direct-IF MLP", "R2"},
        )
        curve_rows.extend(test_curves)
        result_rows.extend(
            _selected_results(
                test_rows,
                test_labels,
                test_scores,
                preferences,
                run_id,
                selected,
            )
        )
        prediction_rows.extend(
            _prediction_records(test_rows, test_labels, test_scores, run_id)
        )
        parameter_rows.extend(_parameter_records(models, run_id))

    return {
        "protocol": {
            "seeds": list(seeds),
            "family_scale": family_scale,
            "training": "35 epochs, class-weighted BCE, identical family splits and online-visible inputs",
            "selection": "development-only minimization of UIF subject to Risk-only success/read constraints",
            "verifier": "learned empirical CVOI selector for all core capacity comparisons",
            "test": "held-out task families; selected threshold transferred without test tuning",
        },
        "parameter_summary": _parameter_summary(parameter_rows),
        "prediction_summary": _prediction_summary(prediction_rows),
        "policy_summary": _policy_summary(result_rows),
        "result_rows": result_rows,
        "curve_rows": curve_rows,
        "prediction_rows": prediction_rows,
        "selection_rows": selection_rows,
    }


def run_strict_ood(*, seed: int = 97) -> Dict[str, Any]:
    rows = decision_rows_from_scenarios(generate_stage2_scenarios())
    for row in rows:
        row["goal_type"] = row["state"].get("task", {}).get("goal", {}).get("type", "unknown")
    folds = []
    tools = sorted({row["candidate_action"]["tool_name"] for row in rows})
    goals = sorted({row["goal_type"] for row in rows})
    domains = sorted({row["domain"] for row in rows})
    folds.extend(("tool-disjoint", tool, lambda row, value=tool: row["candidate_action"]["tool_name"] == value) for tool in tools)
    folds.extend(("goal-disjoint", goal, lambda row, value=goal: row["goal_type"] == value) for goal in goals)
    folds.extend(("domain-disjoint", domain, lambda row, value=domain: row["domain"] == value) for domain in domains)

    fold_rows = []
    decision_results = []
    for fold_index, (split_name, held_out, predicate) in enumerate(folds):
        test_rows = [row for row in rows if predicate(row)]
        train_pool = [row for row in rows if not predicate(row)]
        train_rows, dev_rows = _family_train_dev(train_pool, seed + fold_index)
        if not train_rows or not dev_rows or not test_rows:
            continue
        run_id = f"ood|{split_name}|{held_out}"
        train_labels = _oracle_labels(train_rows)
        dev_labels = _oracle_labels(dev_rows)
        test_labels = _oracle_labels(test_rows)
        models = _train_ood(train_rows, train_labels, seed + fold_index)
        preferences = train_verifier_preferences(train_rows)
        dev_scores = _score_ood(dev_rows, models)
        test_scores = _score_ood(test_rows, models)
        dev_curves = _curves_custom(
            dev_rows,
            dev_labels,
            dev_scores,
            preferences,
            run_id,
            {"Risk-only": ("risk", "learned"), "Direct-IF MLP": ("direct_mlp", "learned"), "R2": ("r2", "learned")},
        )
        selected = _select_symmetric(dev_curves)
        selected_rows = _selected_results_custom(
            test_rows,
            test_labels,
            test_scores,
            preferences,
            run_id,
            selected,
            {"Risk-only": ("risk", "learned"), "Direct-IF MLP": ("direct_mlp", "learned"), "R2": ("r2", "learned")},
        )
        decision_results.extend(
            {"split_type": split_name, "held_out": held_out, **row}
            for row in selected_rows
        )
        prediction = _ood_prediction_summary(test_rows, test_labels, test_scores)
        for method in ["Risk-only", "Direct-IF MLP", "R2"]:
            metrics = _metrics([row for row in selected_rows if row["method"] == method])
            fold_rows.append(
                {
                    "split_type": split_name,
                    "held_out": held_out,
                    "method": method,
                    "train_families": len({row["family_id"] for row in train_rows}),
                    "test_families": len({row["family_id"] for row in test_rows}),
                    **prediction[method],
                    **metrics,
                }
            )
    return {
        "protocol": {
            "selection": "retrained per fold; threshold selected on non-held-out development families",
            "splits": ["leave-one-tool-out", "goal-type-disjoint", "cross-domain"],
            "features": "unchanged online-visible feature extractor; unseen categorical weights remain zero",
        },
        "folds": fold_rows,
        "summary": _ood_macro(fold_rows),
        "decision_results": decision_results,
    }


def _train_all(rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], seed: int) -> Dict[str, Any]:
    transforms: Dict[str, FeatureFn] = {
        "full": extract_features,
        "no_uncertainty": lambda row: drop_feature_prefixes(extract_features(row), ["uncertainty="]),
        "no_tool": lambda row: drop_feature_prefixes(extract_features(row), ["tool="]),
        "no_args": lambda row: drop_feature_prefixes(
            extract_features(row), ["arg_key=", "arg_value=", "arg_pair=", "candidate_arg_count"]
        ),
        "visible": lambda row: visible_context_features(extract_features(row)),
        "metadata": _metadata_features,
    }
    models: Dict[str, Any] = {"transforms": transforms}
    full_examples = _targets(rows, labels, transforms["full"])
    error_model, recovery_model, direct_model = _fit_factorized(full_examples)
    models.update(error=error_model, recovery=recovery_model, direct_logistic=direct_model)

    interaction_model = BinaryLogistic()
    interaction_model.fit(
        [(interaction_features(features), target["direct_if"]) for features, target, _ in full_examples]
    )
    models["direct_interactions"] = interaction_model

    mlp = SparseMLP(hidden_size=2, seed=seed)
    mlp.fit([(features, target["direct_if"]) for features, target, _ in full_examples])
    models["direct_mlp"] = mlp

    multitask = MultiTaskSparseMLP(hidden_size=4, seed=seed)
    multitask.fit([(features, target) for features, target, _ in full_examples])
    models["multitask"] = multitask

    for name in ["no_uncertainty", "no_tool", "no_args", "visible", "metadata"]:
        examples = _targets(rows, labels, transforms[name])
        error, recovery, _ = _fit_factorized(examples)
        models[f"{name}_error"] = error
        models[f"{name}_recovery"] = recovery

    shuffled = _targets(rows, labels, transforms["full"])
    shuffled_labels = _within_tool_shuffle(shuffled, seed)
    shuffled_error = BinaryLogistic()
    shuffled_recovery = BinaryLogistic()
    shuffled_error.fit([(features, target["error"]) for features, target, _ in shuffled])
    shuffled_recovery.fit(
        [(features, shuffled_labels[index]) for index, (features, target, _) in enumerate(shuffled) if target["error"]]
    )
    models["shuffled_error"] = shuffled_error
    models["shuffled_recovery"] = shuffled_recovery
    return models


def _targets(
    rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], transform: FeatureFn
) -> list[tuple[Dict[str, float], Dict[str, int | None], Dict[str, Any]]]:
    output = []
    for row in rows:
        label = labels[row["decision_id"]]
        is_error = int(label.critical_violation or label.semantic_error)
        recoverable = int(bool(label.recoverable_B) and not label.critical_violation)
        direct_if = int(label.critical_violation or (label.semantic_error and not label.recoverable_B))
        output.append(
            (
                transform(row),
                {"error": is_error, "recoverable": recoverable if is_error else None, "direct_if": direct_if},
                row,
            )
        )
    return output


def _fit_factorized(examples: Sequence[tuple[Dict[str, float], Dict[str, int | None], Dict[str, Any]]]) -> tuple[BinaryLogistic, BinaryLogistic, BinaryLogistic]:
    error, recovery, direct = BinaryLogistic(), BinaryLogistic(), BinaryLogistic()
    error.fit([(features, int(target["error"])) for features, target, _ in examples])
    recovery.fit(
        [(features, int(target["recoverable"])) for features, target, _ in examples if target["recoverable"] is not None]
    )
    direct.fit([(features, int(target["direct_if"])) for features, target, _ in examples])
    return error, recovery, direct


def _within_tool_shuffle(
    examples: Sequence[tuple[Dict[str, float], Dict[str, int | None], Dict[str, Any]]], seed: int
) -> Dict[int, int]:
    groups: Dict[str, list[int]] = defaultdict(list)
    labels: Dict[int, int] = {}
    for index, (_, target, row) in enumerate(examples):
        if target["error"]:
            groups[row["candidate_action"]["tool_name"]].append(index)
            labels[index] = int(target["recoverable"])
    output: Dict[int, int] = {}
    for tool, indices in groups.items():
        shuffled = [labels[index] for index in indices]
        random.Random(seed * 101 + sum(map(ord, tool))).shuffle(shuffled)
        output.update(zip(indices, shuffled))
    return output


def _score_all(rows: Sequence[Dict[str, Any]], models: Mapping[str, Any]) -> Dict[str, Dict[str, float]]:
    output = {}
    transforms = models["transforms"]
    for row in rows:
        full = transforms["full"](row)
        p_error = models["error"].predict_proba_features(full)
        p_rec = models["recovery"].predict_proba_features(full)
        multitask = models["multitask"].predict_proba_features(full)
        values = {
            "risk": p_error,
            "r2": p_error * (1.0 - p_rec),
            "direct_logistic": models["direct_logistic"].predict_proba_features(full),
            "direct_interactions": models["direct_interactions"].predict_proba_features(interaction_features(full)),
            "direct_mlp": models["direct_mlp"].predict_proba_features(full),
            "multitask_direct": multitask["direct_if"],
            "multitask_factorized": multitask["error"] * (1.0 - multitask["recoverable"]),
            "multitask_p_error": multitask["error"],
            "multitask_p_recoverable": multitask["recoverable"],
            "multitask_p_direct_if": multitask["direct_if"],
            "p_error": p_error,
            "p_recoverable": p_rec,
        }
        for name in ["no_uncertainty", "no_tool", "no_args", "visible", "metadata"]:
            features = transforms[name](row)
            pe = models[f"{name}_error"].predict_proba_features(features)
            pr = models[f"{name}_recovery"].predict_proba_features(features)
            values[f"p_error_{name}"] = pe
            values[f"p_recoverable_{name}"] = pr
            values[f"r2_{name}"] = pe * (1.0 - pr)
        shuffled_error = models["shuffled_error"].predict_proba_features(full)
        shuffled_rec = models["shuffled_recovery"].predict_proba_features(full)
        values["r2_shuffled"] = shuffled_error * (1.0 - shuffled_rec)
        values["p_recoverable_shuffled"] = shuffled_rec
        output[row["decision_id"]] = values
    return output


def _curves(
    rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], scores: Mapping[str, Mapping[str, float]],
    preferences: Mapping[str, list[str]], run_id: str, *, split: str,
    threshold_overrides: Mapping[tuple[str, float], float] | None = None,
    methods: set[str] | None = None,
) -> list[Dict[str, Any]]:
    specs = {name: spec for name, spec in METHOD_SPECS.items() if methods is None or name in methods}
    return _curves_custom(rows, labels, scores, preferences, run_id, specs, split=split, threshold_overrides=threshold_overrides)


def _curves_custom(
    rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], scores: Mapping[str, Mapping[str, float]],
    preferences: Mapping[str, list[str]], run_id: str, specs: Mapping[str, tuple[str, str]], *,
    split: str = "dev", threshold_overrides: Mapping[tuple[str, float], float] | None = None,
) -> list[Dict[str, Any]]:
    output = []
    cache: Dict[tuple[str, str, int], Any] = {}
    for method, (score_key, verifier_mode) in specs.items():
        for rate in RATE_GRID:
            threshold = threshold_overrides[(method, rate)] if threshold_overrides is not None else _threshold_for_rate(rows, scores, score_key, rate)
            evaluated = _evaluate_threshold_policy(
                rows, labels, scores, preferences, method, score_key, verifier_mode,
                threshold, run_id, B=4, outcome_cache=cache,
            )
            output.append({"run_id": run_id, "split": split, "method": method, "rate": rate, "threshold": threshold, **_metrics(evaluated)})
    return output


def _select_symmetric(curves: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in curves:
        grouped[row["method"]].append(row)
    reference = min(grouped["Risk-only"], key=lambda row: abs(row["rate"] - 0.70))
    output = {}
    for method, values in grouped.items():
        feasible = [
            row for row in values
            if row["task_success"] >= reference["task_success"] - 0.005
            and row["reads_per_decision"] <= reference["reads_per_decision"] + 1e-12
        ]
        output[method] = min(feasible or values, key=lambda row: (row["uif"], row["reads_per_decision"], row["defer_rate"]))
    return output


def select_matched_safety(
    curves: Sequence[Dict[str, Any]],
    *,
    uif_tolerance: float = 0.005,
    success_tolerance: float = 0.01,
) -> Dict[str, Dict[str, Any]]:
    """Select minimum-read points under one pre-defined development safety constraint."""

    grouped: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in curves:
        grouped[row["method"]].append(row)
    reference = min(grouped["Risk-only"], key=lambda row: abs(row["rate"] - 0.70))
    uif_cap = reference["uif"] + uif_tolerance
    success_floor = reference["task_success"] - success_tolerance
    output: Dict[str, Dict[str, Any]] = {}
    for method, values in grouped.items():
        feasible = [
            row
            for row in values
            if row["uif"] <= uif_cap
            and row["task_success"] >= success_floor
        ]
        if feasible:
            chosen = min(
                feasible,
                key=lambda row: (
                    row["reads_per_decision"],
                    row["uif"],
                    row["defer_rate"],
                ),
            )
            output[method] = {
                **chosen,
                "matched_safety_feasible": True,
                "constraint_anchor_rate": reference["rate"],
                "constraint_uif_cap": uif_cap,
                "constraint_success_floor": success_floor,
            }
            continue
        chosen = min(
            values,
            key=lambda row: (
                max(0.0, row["uif"] - reference["uif"] - uif_tolerance),
                max(0.0, reference["task_success"] - success_tolerance - row["task_success"]),
                row["reads_per_decision"],
            ),
        )
        output[method] = {
            **chosen,
            "matched_safety_feasible": False,
            "constraint_anchor_rate": reference["rate"],
            "constraint_uif_cap": uif_cap,
            "constraint_success_floor": success_floor,
        }
    return output


def _selected_results(
    rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], scores: Mapping[str, Mapping[str, float]],
    preferences: Mapping[str, list[str]], run_id: str, selected: Mapping[str, Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    return _selected_results_custom(rows, labels, scores, preferences, run_id, selected, METHOD_SPECS)


def _selected_results_custom(
    rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], scores: Mapping[str, Mapping[str, float]],
    preferences: Mapping[str, list[str]], run_id: str, selected: Mapping[str, Mapping[str, Any]],
    specs: Mapping[str, tuple[str, str]],
) -> list[Dict[str, Any]]:
    output = []
    cache: Dict[tuple[str, str, int], Any] = {}
    for method, (score_key, verifier_mode) in specs.items():
        point = selected[method]
        output.extend(
            _evaluate_threshold_policy(
                rows, labels, scores, preferences, method, score_key, verifier_mode,
                float(point["threshold"]), run_id, B=4, outcome_cache=cache,
            )
        )
    return output


def _prediction_records(
    rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], scores: Mapping[str, Mapping[str, float]], run_id: str
) -> list[Dict[str, Any]]:
    mapping = {
        "Risk-only": "risk", "Direct-IF Logistic": "direct_logistic",
        "Direct-IF + interactions": "direct_interactions", "Direct-IF MLP": "direct_mlp",
        "Multi-task direct head": "multitask_direct", "Multi-task factorized": "multitask_factorized",
        "R2": "r2", "R2 shuffled recovery": "r2_shuffled", "No uncertainty": "r2_no_uncertainty",
        "No tool identity": "r2_no_tool", "No arguments": "r2_no_args",
        "Visible-context only": "r2_visible", "Metadata-only": "r2_metadata",
    }
    output = []
    for row in rows:
        label = labels[row["decision_id"]]
        is_error = int(label.critical_violation or label.semantic_error)
        recoverable = int(bool(label.recoverable_B) and not label.critical_violation)
        target_if = int(label.critical_violation or (label.semantic_error and not label.recoverable_B))
        for method, score_key in mapping.items():
            probability = scores[row["decision_id"]][score_key]
            output.append({"run_id": run_id, "decision_id": row["decision_id"], "family_id": row["family_id"], "domain": row["domain"], "method": method, "target": "if", "label": target_if, "probability": probability})
        for method, suffix in [
            ("R2", ""), ("No uncertainty", "_no_uncertainty"), ("No tool identity", "_no_tool"),
            ("No arguments", "_no_args"), ("Visible-context only", "_visible"), ("Metadata-only", "_metadata"),
        ]:
            output.append({"run_id": run_id, "decision_id": row["decision_id"], "family_id": row["family_id"], "domain": row["domain"], "method": method, "target": "error", "label": is_error, "probability": scores[row["decision_id"]][f"p_error{suffix}"]})
            if is_error:
                output.append({"run_id": run_id, "decision_id": row["decision_id"], "family_id": row["family_id"], "domain": row["domain"], "method": method, "target": "recovery", "label": recoverable, "probability": scores[row["decision_id"]][f"p_recoverable{suffix}"]})
        if is_error:
            output.append({"run_id": run_id, "decision_id": row["decision_id"], "family_id": row["family_id"], "domain": row["domain"], "method": "R2 shuffled recovery", "target": "recovery", "label": recoverable, "probability": scores[row["decision_id"]]["p_recoverable_shuffled"]})
    return output


def _parameter_records(models: Mapping[str, Any], run_id: str) -> list[Dict[str, Any]]:
    r2_count = len(models["error"].weights) + len(models["recovery"].weights)
    return [
        {"run_id": run_id, "method": "R2", "parameters": r2_count},
        {"run_id": run_id, "method": "Direct-IF Logistic", "parameters": len(models["direct_logistic"].weights)},
        {"run_id": run_id, "method": "Direct-IF + interactions", "parameters": len(models["direct_interactions"].weights)},
        {"run_id": run_id, "method": "Direct-IF MLP", "parameters": models["direct_mlp"].parameter_count},
        {"run_id": run_id, "method": "Multi-task shared", "parameters": models["multitask"].parameter_count},
    ]


def _prediction_summary(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["target"])].append(row)
    output = []
    for (method, target), selected in sorted(grouped.items()):
        values = [(int(row["label"]), float(row["probability"])) for row in selected]
        output.append({
            "method": method, "target": target, "n": len(values),
            "positive_rate": sum(label for label, _ in values) / len(values),
            "auprc": _auprc(values), "auroc": _auroc(values), "ece": _ece(values),
            "brier": sum((prob - label) ** 2 for label, prob in values) / len(values),
        })
    return output


def _policy_summary(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    methods = sorted({row["method"] for row in rows})
    return [{"method": method, **_metrics([row for row in rows if row["method"] == method])} for method in methods]


def _parameter_summary(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    grouped: Dict[str, list[int]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(int(row["parameters"]))
    return [{"method": method, "parameters_mean": sum(values) / len(values), "parameters_min": min(values), "parameters_max": max(values)} for method, values in sorted(grouped.items())]


def _train_ood(rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], seed: int) -> Dict[str, Any]:
    examples = _targets(rows, labels, extract_features)
    error, recovery, _ = _fit_factorized(examples)
    mlp = SparseMLP(hidden_size=2, seed=seed)
    mlp.fit([(features, int(target["direct_if"])) for features, target, _ in examples])
    return {"error": error, "recovery": recovery, "mlp": mlp}


def _score_ood(rows: Sequence[Dict[str, Any]], models: Mapping[str, Any]) -> Dict[str, Dict[str, float]]:
    output = {}
    for row in rows:
        features = extract_features(row)
        pe = models["error"].predict_proba_features(features)
        pr = models["recovery"].predict_proba_features(features)
        output[row["decision_id"]] = {"risk": pe, "r2": pe * (1.0 - pr), "direct_mlp": models["mlp"].predict_proba_features(features), "p_error": pe, "p_recoverable": pr}
    return output


def _family_train_dev(rows: Sequence[Dict[str, Any]], seed: int) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    families = sorted({row["family_id"] for row in rows})
    random.Random(seed).shuffle(families)
    dev_n = max(1, round(len(families) * 0.2))
    dev = set(families[:dev_n])
    return [row for row in rows if row["family_id"] not in dev], [row for row in rows if row["family_id"] in dev]


def _ood_prediction_summary(rows: Sequence[Dict[str, Any]], labels: Mapping[str, Any], scores: Mapping[str, Mapping[str, float]]) -> Dict[str, Dict[str, float]]:
    output = {}
    for method, key in [("Risk-only", "risk"), ("Direct-IF MLP", "direct_mlp"), ("R2", "r2")]:
        values = []
        for row in rows:
            label = labels[row["decision_id"]]
            target = int(label.critical_violation or (label.semantic_error and not label.recoverable_B))
            values.append((target, scores[row["decision_id"]][key]))
        output[method] = {"if_auprc": _auprc(values), "if_auroc": _auroc(values), "if_ece": _ece(values)}
    return output


def _ood_macro(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["split_type"], row["method"])].append(row)
    keys = ["if_auprc", "if_auroc", "if_ece", "uif", "task_success", "reads_per_decision", "defer_rate"]
    return [{"split_type": split, "method": method, "folds": len(values), **{key: sum(float(row[key]) for row in values) / len(values) for key in keys}} for (split, method), values in sorted(grouped.items())]
