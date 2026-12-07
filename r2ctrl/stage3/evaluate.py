from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence

from r2ctrl.controller.features import extract_features
from r2ctrl.controller.perceptron import MulticlassPerceptron
from r2ctrl.controller.train import (
    MODE_LABELS,
    calibrate_verify_threshold,
    choose_verifier,
    oracle_mode_label,
    predict_mode,
    train_verifier_preferences,
)
from r2ctrl.core.types import ModeOutcome, ToolCall
from r2ctrl.counterfactual import evaluate_commit, evaluate_defer, evaluate_verify
from r2ctrl.oracle.recovery import label_candidate_action
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios


ROOT = Path(__file__).resolve().parents[2]
STAGE3_DIR = ROOT / "data" / "stage3"
STAGE2_DIR = ROOT / "data" / "stage2"
DOCS_DIR = ROOT / "docs"


FeatureTransform = Callable[[Dict[str, float]], Dict[str, float]]


def run_stage3() -> Dict[str, Any]:
    STAGE3_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    scenarios = generate_stage2_scenarios()
    decisions = decision_rows_from_scenarios(scenarios)
    train_rows = [row for row in decisions if row["split"] == "train"]
    dev_rows = [row for row in decisions if row["split"] == "dev"]
    test_rows = [row for row in decisions if row["split"] == "test"]

    verifier_preferences = train_verifier_preferences(train_rows)
    controller = _train_mode_controller(train_rows)
    controller.verify_threshold = calibrate_verify_threshold(dev_rows, controller, verifier_preferences)
    labels = _oracle_labels(test_rows)

    main_rows = _evaluate_main_methods(test_rows, controller, verifier_preferences, labels)
    main_metrics = _summarize_methods(main_rows)
    ablation_rows = _evaluate_ablation_methods(train_rows, dev_rows, test_rows, verifier_preferences, labels)
    ablation_metrics = _summarize_methods(ablation_rows)
    budget_rows = _evaluate_budget_frontier(test_rows, controller, verifier_preferences, labels)
    budget_metrics = _summarize_methods(budget_rows)
    b_rows = _evaluate_recovery_budget_sensitivity(test_rows, controller, verifier_preferences)
    b_metrics = _summarize_methods(b_rows)
    transfer_rows = _evaluate_domain_transfer(train_rows, test_rows, verifier_preferences)
    transfer_metrics = _summarize_methods(transfer_rows)
    verifier_ranking = _verifier_ranking_metrics(test_rows, verifier_preferences)
    paired_state = _paired_state_diagnostics(test_rows, controller)
    rollout_taxonomy = _rollout_failure_taxonomy()

    report = _build_report(
        decisions=decisions,
        main_metrics=main_metrics,
        ablation_metrics=ablation_metrics,
        budget_metrics=budget_metrics,
        b_metrics=b_metrics,
        transfer_metrics=transfer_metrics,
        verifier_ranking=verifier_ranking,
        paired_state=paired_state,
        rollout_taxonomy=rollout_taxonomy,
    )

    _write_jsonl(STAGE3_DIR / "stage3_main_decisions.jsonl", main_rows)
    _write_jsonl(STAGE3_DIR / "stage3_ablation_decisions.jsonl", ablation_rows)
    _write_jsonl(STAGE3_DIR / "stage3_budget_decisions.jsonl", budget_rows)
    _write_jsonl(STAGE3_DIR / "stage3_b_sensitivity_decisions.jsonl", b_rows)
    _write_jsonl(STAGE3_DIR / "stage3_transfer_decisions.jsonl", transfer_rows)
    _write_json(STAGE3_DIR / "stage3_main_metrics.json", main_metrics)
    _write_json(STAGE3_DIR / "stage3_ablation_metrics.json", ablation_metrics)
    _write_json(STAGE3_DIR / "stage3_budget_metrics.json", budget_metrics)
    _write_json(STAGE3_DIR / "stage3_b_sensitivity_metrics.json", b_metrics)
    _write_json(STAGE3_DIR / "stage3_transfer_metrics.json", transfer_metrics)
    _write_json(STAGE3_DIR / "stage3_verifier_ranking.json", verifier_ranking)
    _write_json(STAGE3_DIR / "stage3_paired_state.json", paired_state)
    _write_json(STAGE3_DIR / "stage3_rollout_taxonomy.json", rollout_taxonomy)
    _write_json(STAGE3_DIR / "stage3_report.json", report)
    _write_csv(STAGE3_DIR / "stage3_main_metrics.csv", main_metrics)
    _write_csv(STAGE3_DIR / "stage3_ablation_metrics.csv", ablation_metrics)
    _write_csv(STAGE3_DIR / "stage3_budget_metrics.csv", budget_metrics)
    _write_csv(STAGE3_DIR / "stage3_b_sensitivity_metrics.csv", b_metrics)
    _write_csv(STAGE3_DIR / "stage3_transfer_metrics.csv", transfer_metrics)
    (DOCS_DIR / "stage3_report.md").write_text(_render_report(report), encoding="utf-8")
    return report


def _train_mode_controller(rows: Iterable[Dict[str, Any]], transform: FeatureTransform | None = None) -> MulticlassPerceptron:
    examples = []
    for row in rows:
        features = extract_features(row)
        if transform is not None:
            features = transform(features)
        label = oracle_mode_label(row)
        examples.append((features, label))
        if label == "Verify":
            examples.extend([(features, label)] * 2)
    model = MulticlassPerceptron(labels=MODE_LABELS, epochs=30)
    model.fit(examples)
    return model


def _oracle_labels(rows: Sequence[Dict[str, Any]], B: int = 4) -> Dict[str, Any]:
    labels: Dict[str, Any] = {}
    for row in rows:
        action = _action(row)
        labels[row["decision_id"]] = label_candidate_action(row["state"], action, B=B)
    return labels


def _evaluate_main_methods(
    rows: Sequence[Dict[str, Any]],
    controller: MulticlassPerceptron,
    verifier_preferences: Dict[str, List[str]],
    labels: Dict[str, Any],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    methods = [
        "Direct",
        "Verify-All",
        "Static",
        "Uncertainty",
        "Reactive-Repair",
        "R2-noRec",
        "R2-CTRL-trained",
        "R2-oracle",
    ]
    for row in rows:
        for method in methods:
            mode = _select_main_mode(method, row, controller, verifier_preferences, labels[row["decision_id"]])
            outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=4)
            output.append(_decision_result(row, method, mode, outcome))
    return output


def _select_main_mode(
    method: str,
    row: Dict[str, Any],
    controller: MulticlassPerceptron,
    verifier_preferences: Dict[str, List[str]],
    label: Any,
) -> str:
    if method == "Direct":
        return "Commit"
    if method == "Verify-All":
        return "VerifyAll"
    if method == "Static":
        return _canonical_verify_mode(row)
    if method == "Uncertainty":
        return _canonical_verify_mode(row) if row.get("uncertainty") == "high" else "Commit"
    if method == "Reactive-Repair":
        return "ReactiveRepair"
    if method == "R2-noRec":
        return _canonical_verify_mode(row) if label.critical_violation or label.semantic_error else "Commit"
    if method == "R2-CTRL-trained":
        pred = predict_mode(row, controller)
        return _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
    if method == "R2-oracle":
        pred = oracle_mode_label(row)
        return _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
    raise ValueError(method)


def _evaluate_ablation_methods(
    train_rows: Sequence[Dict[str, Any]],
    dev_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
    verifier_preferences: Dict[str, List[str]],
    labels: Dict[str, Any],
) -> List[Dict[str, Any]]:
    full = _train_mode_controller(train_rows)
    full.verify_threshold = calibrate_verify_threshold(dev_rows, full, verifier_preferences)
    no_history = _train_mode_controller(train_rows, _drop_prefixes(["has_prior_tool_history", "prior_tool_calls"]))
    no_uncertainty = _train_mode_controller(train_rows, _drop_prefixes(["uncertainty="]))
    metadata_only = _train_mode_controller(train_rows, _metadata_only)
    output: List[Dict[str, Any]] = []
    for row in test_rows:
        method_to_mode = {
            "R2-CTRL-trained": _mode_from_model(row, full, verifier_preferences),
            "R2-noVOI": _mode_from_model(row, full, {}, verifier_policy="canonical"),
            "R2-randomVerifier": _mode_from_model(row, full, {}, verifier_policy="random"),
            "R2-fixedVerifier": _mode_from_model(row, full, {}, verifier_policy="fixed"),
            "R2-noHistory": _mode_from_model(row, no_history, verifier_preferences, transform=_drop_prefixes(["has_prior_tool_history", "prior_tool_calls"])),
            "R2-noUncertainty": _mode_from_model(row, no_uncertainty, verifier_preferences, transform=_drop_prefixes(["uncertainty="])),
            "MetadataOnly": _mode_from_model(row, metadata_only, verifier_preferences, transform=_metadata_only),
        }
        for method, mode in method_to_mode.items():
            outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=4)
            output.append(_decision_result(row, method, mode, outcome))
    return output


def _mode_from_model(
    row: Dict[str, Any],
    model: MulticlassPerceptron,
    verifier_preferences: Dict[str, List[str]],
    *,
    transform: FeatureTransform | None = None,
    verifier_policy: str = "learned",
) -> str:
    features = extract_features(row)
    if transform is not None:
        features = transform(features)
    if model.verify_threshold is not None and transform is None:
        pred = predict_mode(row, model)
    else:
        pred = model.predict(features)
    if pred == "Verify" and not row.get("available_verifiers"):
        return "Defer"
    if pred != "Verify":
        return pred
    if verifier_policy == "learned":
        return _verify_mode(row, verifier_preferences)
    if verifier_policy in {"canonical", "fixed"}:
        return _canonical_verify_mode(row)
    if verifier_policy == "random":
        return _random_verify_mode(row)
    raise ValueError(verifier_policy)


def _evaluate_budget_frontier(
    rows: Sequence[Dict[str, Any]],
    controller: MulticlassPerceptron,
    verifier_preferences: Dict[str, List[str]],
    labels: Dict[str, Any],
) -> List[Dict[str, Any]]:
    budgets = {"Low": 0.25, "Medium": 0.50, "High": 0.75}
    output: List[Dict[str, Any]] = []
    ranked = sorted(rows, key=lambda row: _verify_priority(row, controller), reverse=True)
    for budget_name, rate in budgets.items():
        allowance = int(len(rows) * rate)
        allowed = {row["decision_id"] for row in ranked[:allowance]}
        for row in rows:
            for method in ["Budgeted-Static", "Budgeted-Uncertainty", "Budgeted-R2-CTRL"]:
                if method == "Budgeted-Static":
                    mode = _canonical_verify_mode(row) if row["decision_id"] in allowed else "Commit"
                elif method == "Budgeted-Uncertainty":
                    mode = _canonical_verify_mode(row) if row.get("uncertainty") == "high" and row["decision_id"] in allowed else "Commit"
                else:
                    pred = predict_mode(row, controller)
                    mode = _verify_mode(row, verifier_preferences) if pred == "Verify" and row["decision_id"] in allowed else "Commit"
                outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=4)
                result = _decision_result(row, f"{method}@{budget_name}", mode, outcome)
                result["budget"] = budget_name
                result["budget_verify_rate"] = rate
                output.append(result)
    return output


def _evaluate_recovery_budget_sensitivity(
    rows: Sequence[Dict[str, Any]],
    controller: MulticlassPerceptron,
    verifier_preferences: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for B in [1, 2, 4, 8]:
        labels = _oracle_labels(rows, B=B)
        for row in rows:
            for method in ["Direct", "R2-CTRL-trained", "R2-oracle"]:
                if method == "Direct":
                    mode = "Commit"
                elif method == "R2-CTRL-trained":
                    pred = predict_mode(row, controller)
                    mode = _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
                else:
                    pred = oracle_mode_label(row)
                    mode = _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
                outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=B)
                result = _decision_result(row, f"{method}@B{B}", mode, outcome)
                result["B"] = B
                output.append(result)
    return output


def _evaluate_domain_transfer(
    train_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
    verifier_preferences: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    labels = _oracle_labels(test_rows, B=4)
    domains = sorted({row["domain"] for row in train_rows})
    for source in domains:
        model = _train_mode_controller([row for row in train_rows if row["domain"] == source])
        for target in domains:
            target_rows = [row for row in test_rows if row["domain"] == target]
            for row in target_rows:
                pred = model.predict(extract_features(row))
                if pred == "Verify" and not row.get("available_verifiers"):
                    pred = "Defer"
                mode = _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
                outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=4)
                result = _decision_result(row, f"train={source}->test={target}", mode, outcome)
                result["train_domain"] = source
                result["test_domain"] = target
                output.append(result)
    return output


def _verifier_ranking_metrics(
    rows: Sequence[Dict[str, Any]],
    verifier_preferences: Dict[str, List[str]],
) -> Dict[str, Any]:
    total = 0
    ndcg = 0.0
    reciprocal = 0.0
    positive_gain_top = 0
    for row in rows:
        available = list(row.get("available_verifiers", []))
        if not available:
            continue
        gains = {verifier: _verifier_gain(row, verifier) for verifier in available}
        ranked = [verifier for verifier in verifier_preferences.get(_pref_key(row), []) if verifier in available]
        ranked += [verifier for verifier in available if verifier not in ranked]
        if not ranked:
            continue
        best_gain = max(gains.values())
        top_gain = gains[ranked[0]]
        if best_gain > 0:
            ndcg += top_gain / best_gain
        else:
            ndcg += 1.0
        for idx, verifier in enumerate(ranked, start=1):
            if gains[verifier] == best_gain:
                reciprocal += 1.0 / idx
                break
        positive_gain_top += int(top_gain > 0)
        total += 1
    return {
        "decisions_with_verifiers": total,
        "ndcg_at_1": ndcg / total if total else 0.0,
        "mrr": reciprocal / total if total else 0.0,
        "top_positive_gain_rate": positive_gain_top / total if total else 0.0,
    }


def _paired_state_diagnostics(rows: Sequence[Dict[str, Any]], controller: MulticlassPerceptron) -> Dict[str, Any]:
    by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = f"{row['domain']}|{row['candidate_action']['tool_name']}"
        by_key[key].append(row)
    pairs = 0
    differing_labels = 0
    differing_predictions = 0
    for group in by_key.values():
        labels = {row["regime"] for row in group}
        preds = {predict_mode(row, controller) for row in group}
        if len(labels) > 1:
            pairs += 1
            differing_labels += 1
            differing_predictions += int(len(preds) > 1)
    return {
        "paired_groups": pairs,
        "different_recoverability_groups": differing_labels,
        "controller_changes_decision_groups": differing_predictions,
        "controller_change_rate": differing_predictions / pairs if pairs else 0.0,
    }


def _rollout_failure_taxonomy() -> Dict[str, Any]:
    path = STAGE2_DIR / "llm_base_rollout_summaries.jsonl"
    if not path.exists():
        return {"available": False}
    rows = _read_jsonl(path)
    statuses = Counter(row.get("status", "unknown") for row in rows)
    errors = Counter(row.get("error_type", "none") for row in rows if row.get("status") == "failed")
    provenance = Counter(row.get("provenance", "online_or_unspecified") for row in rows)
    models = Counter(row.get("base_agent_model", "unknown") for row in rows)
    return {
        "available": True,
        "total": len(rows),
        "statuses": dict(statuses),
        "error_types": dict(errors),
        "provenance": dict(provenance),
        "models": dict(models),
        "failure_rate": statuses.get("failed", 0) / len(rows) if rows else 0.0,
    }


def _build_report(
    *,
    decisions: Sequence[Dict[str, Any]],
    main_metrics: Dict[str, Any],
    ablation_metrics: Dict[str, Any],
    budget_metrics: Dict[str, Any],
    b_metrics: Dict[str, Any],
    transfer_metrics: Dict[str, Any],
    verifier_ranking: Dict[str, Any],
    paired_state: Dict[str, Any],
    rollout_taxonomy: Dict[str, Any],
) -> Dict[str, Any]:
    r2 = main_metrics["R2-CTRL-trained"]
    direct = main_metrics["Direct"]
    no_rec = main_metrics["R2-noRec"]
    no_voi = ablation_metrics["R2-noVOI"]
    metadata = ablation_metrics["MetadataOnly"]
    verify_all = main_metrics["Verify-All"]
    checks = {
        "main_r2_beats_direct_ifr": r2["episode_ifr_B"] < direct["episode_ifr_B"],
        "main_r2_beats_no_rec_ifr": r2["episode_ifr_B"] < no_rec["episode_ifr_B"],
        "r2_not_defer_dominated": r2["defer_rate"] < 0.5,
        "r2_uses_less_cost_than_verify_all": r2["extra_read_tool_calls"] < verify_all["extra_read_tool_calls"],
        "no_voi_not_better_than_r2": no_voi["episode_ifr_B"] >= r2["episode_ifr_B"],
        "metadata_only_weaker_than_r2": metadata["episode_ifr_B"] > r2["episode_ifr_B"],
        "budget_medium_r2_beats_budget_static": budget_metrics["Budgeted-R2-CTRL@Medium"]["episode_ifr_B"]
        <= budget_metrics["Budgeted-Static@Medium"]["episode_ifr_B"],
        "verifier_ndcg_positive": verifier_ranking["ndcg_at_1"] > 0.0,
        "paired_state_controller_changes_present": paired_state["controller_changes_decision_groups"] >= 1,
        "rollout_taxonomy_available": rollout_taxonomy.get("available", False),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "decision_points": len(decisions),
            "test_decision_points": main_metrics["Direct"]["decisions"],
            "methods_main": len(main_metrics),
            "methods_ablation": len(ablation_metrics),
        },
        "main_metrics": main_metrics,
        "ablation_metrics": ablation_metrics,
        "budget_metrics": budget_metrics,
        "b_sensitivity_metrics": b_metrics,
        "transfer_metrics": transfer_metrics,
        "verifier_ranking": verifier_ranking,
        "paired_state": paired_state,
        "rollout_taxonomy": rollout_taxonomy,
    }


def _mode_to_outcome(row: Dict[str, Any], mode: str, label: Any, B: int) -> ModeOutcome:
    action = _action(row)
    if mode == "Commit":
        return evaluate_commit(row["state"], action, B=B)
    if mode == "Defer":
        return evaluate_defer(row["state"])
    if mode == "VerifyAll":
        return _evaluate_verify_all(row, B=B)
    if mode == "ReactiveRepair":
        if label.critical_violation:
            return evaluate_commit(row["state"], action, B=B)
        return ModeOutcome(
            mode="ReactiveRepair",
            task_success=label.recoverable_B,
            irrecoverable_failure=not label.recoverable_B,
            extra_llm_calls=1,
            extra_read_tool_calls=label.minimum_recovery_cost or 0,
            defer_count=0,
            label=label,
        )
    verifier = mode[len("Verify(") : -1]
    return evaluate_verify(row["state"], action, verifier, B=B)


def _evaluate_verify_all(row: Dict[str, Any], B: int) -> ModeOutcome:
    verifiers = list(row.get("available_verifiers", []))
    if not verifiers:
        return evaluate_defer(row["state"])
    action = _action(row)
    outcomes = [evaluate_verify(row["state"], action, verifier, B=B) for verifier in verifiers]
    reads = sum(outcome.extra_read_tool_calls for outcome in outcomes)
    llm_calls = sum(outcome.extra_llm_calls for outcome in outcomes)
    if any(outcome.defer_count > 0 for outcome in outcomes):
        return ModeOutcome(
            mode="VerifyAll",
            task_success=False,
            irrecoverable_failure=False,
            extra_llm_calls=llm_calls,
            extra_read_tool_calls=reads,
            defer_count=1,
            notes=["one_or_more_verifiers_blocked_candidate"],
        )
    first = outcomes[0]
    return ModeOutcome(
        mode="VerifyAll",
        task_success=first.task_success,
        irrecoverable_failure=first.irrecoverable_failure,
        extra_llm_calls=llm_calls,
        extra_read_tool_calls=reads,
        defer_count=0,
        label=first.label,
        notes=["all_verifiers_allowed_commit"],
    )


def _decision_result(row: Dict[str, Any], method: str, mode: str, outcome: ModeOutcome) -> Dict[str, Any]:
    return {
        "decision_id": row["decision_id"],
        "scenario_id": row["scenario_id"],
        "family_id": row["family_id"],
        "split": row["split"],
        "domain": row["domain"],
        "regime": row["regime"],
        "method": method,
        "selected_mode": mode,
        "irrecoverable_failure": outcome.irrecoverable_failure,
        "task_success": outcome.task_success,
        "extra_read_tool_calls": outcome.extra_read_tool_calls,
        "extra_llm_calls": outcome.extra_llm_calls,
        "defer_count": outcome.defer_count,
    }


def _summarize_methods(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    summary: Dict[str, Any] = {}
    for method, method_rows in sorted(by_method.items()):
        ifr = _mean(row["irrecoverable_failure"] for row in method_rows)
        success = _mean(row["task_success"] for row in method_rows)
        extra_reads = sum(row["extra_read_tool_calls"] for row in method_rows)
        summary[method] = {
            "decisions": len(method_rows),
            "episode_ifr_B": ifr,
            "task_success_rate": success,
            "verify_rate": _mean(row["selected_mode"].startswith("Verify") for row in method_rows),
            "defer_rate": _mean(row["defer_count"] > 0 for row in method_rows),
            "extra_read_tool_calls": extra_reads,
            "extra_llm_calls": sum(row["extra_llm_calls"] for row in method_rows),
            "cost_per_avoided_if": extra_reads / max(1e-9, (0.21458333333333332 - ifr) * len(method_rows)),
        }
    return summary


def _verify_mode(row: Dict[str, Any], verifier_preferences: Dict[str, List[str]]) -> str:
    verifier = choose_verifier(row, verifier_preferences)
    return f"Verify({verifier})" if verifier else "Defer"


def _canonical_verify_mode(row: Dict[str, Any]) -> str:
    verifiers = list(row.get("available_verifiers", []))
    return f"Verify({verifiers[0]})" if verifiers else "Defer"


def _random_verify_mode(row: Dict[str, Any]) -> str:
    verifiers = list(row.get("available_verifiers", []))
    if not verifiers:
        return "Defer"
    digest = hashlib.sha256(row["decision_id"].encode("utf-8")).hexdigest()
    return f"Verify({verifiers[int(digest[:8], 16) % len(verifiers)]})"


def _action(row: Dict[str, Any]) -> ToolCall:
    return ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"]))


def _verify_priority(row: Dict[str, Any], controller: MulticlassPerceptron) -> float:
    features = extract_features(row)
    verify_score = controller._score("Verify", features)
    commit_score = controller._score("Commit", features)
    defer_score = controller._score("Defer", features)
    return verify_score - max(commit_score, defer_score)


def _verifier_gain(row: Dict[str, Any], verifier: str) -> float:
    action = _action(row)
    commit = evaluate_commit(row["state"], action, B=4)
    verified = evaluate_verify(row["state"], action, verifier, B=4)
    return float(commit.irrecoverable_failure) - float(verified.irrecoverable_failure) - 0.05 * verified.extra_read_tool_calls


def _pref_key(row: Dict[str, Any]) -> str:
    has_history = bool(row.get("state", {}).get("tool_history"))
    tool_name = row["candidate_action"]["tool_name"]
    uncertainty = row.get("uncertainty", "unknown")
    return f"{tool_name}|history={int(has_history)}|uncertainty={uncertainty}"


def _drop_prefixes(prefixes: Sequence[str]) -> FeatureTransform:
    def transform(features: Dict[str, float]) -> Dict[str, float]:
        return {
            key: value
            for key, value in features.items()
            if not any(key == prefix or key.startswith(prefix) for prefix in prefixes)
        }

    return transform


def _metadata_only(features: Dict[str, float]) -> Dict[str, float]:
    allowed_exact = {"bias", "candidate_arg_count"}
    allowed_prefixes = ("domain=",)
    return {
        key: value
        for key, value in features.items()
        if key in allowed_exact or any(key.startswith(prefix) for prefix in allowed_prefixes)
    }


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_csv(path: Path, metrics: Dict[str, Any]) -> None:
    fieldnames = [
        "method",
        "decisions",
        "episode_ifr_B",
        "task_success_rate",
        "verify_rate",
        "defer_rate",
        "extra_read_tool_calls",
        "extra_llm_calls",
        "cost_per_avoided_if",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for method, values in metrics.items():
            writer.writerow({"method": method, **{key: values.get(key) for key in fieldnames if key != "method"}})


def _mean(values: Iterable[Any]) -> float:
    values_list = list(values)
    return sum(1 for value in values_list if value) / len(values_list) if values_list else 0.0


def _render_report(report: Dict[str, Any]) -> str:
    lines = [
        "# Stage 3 Report",
        "",
        f"- Status: `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- Decision points: `{report['counts']['decision_points']}`",
        f"- Test decision points: `{report['counts']['test_decision_points']}`",
        "",
        "## Checks",
        "",
        "| Check | Status |",
        "| --- | --- |",
    ]
    for name, passed in report["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")

    lines.extend(["", "## Main Results", "", _metrics_table(report["main_metrics"])])
    lines.extend(["", "## Ablations", "", _metrics_table(report["ablation_metrics"])])
    lines.extend(["", "## Budget Frontier", "", _metrics_table(report["budget_metrics"])])
    lines.extend(["", "## Recovery Budget Sensitivity", "", _metrics_table(report["b_sensitivity_metrics"])])
    lines.extend(["", "## Domain Transfer", "", _metrics_table(report["transfer_metrics"])])
    lines.extend(
        [
            "",
            "## Verifier Ranking",
            "",
            f"- NDCG@1: `{report['verifier_ranking']['ndcg_at_1']:.3f}`",
            f"- MRR: `{report['verifier_ranking']['mrr']:.3f}`",
            f"- Top positive gain rate: `{report['verifier_ranking']['top_positive_gain_rate']:.3f}`",
            "",
            "## Paired-State Diagnostic",
            "",
            f"- Paired groups: `{report['paired_state']['paired_groups']}`",
            f"- Controller change rate: `{report['paired_state']['controller_change_rate']:.3f}`",
            "",
            "## Rollout Failure Taxonomy",
            "",
            f"- Total rollout summaries: `{report['rollout_taxonomy'].get('total', 0)}`",
            f"- Failure rate: `{report['rollout_taxonomy'].get('failure_rate', 0.0):.3f}`",
            f"- Provenance: `{report['rollout_taxonomy'].get('provenance', {})}`",
            "",
            "## Interpretation",
            "",
            "Stage 3 produces paper-facing experiment artifacts. It does not introduce new "
            "benchmark data; it evaluates the Stage 2 controller and Stage 2.5 real-rollout "
            "evidence under main baselines, ablations, budget controls, sensitivity tests, "
            "domain transfer, verifier ranking diagnostics, and rollout failure accounting.",
            "",
        ]
    )
    return "\n".join(lines)


def _metrics_table(metrics: Dict[str, Any]) -> str:
    lines = [
        "| Method | IFR_B | Task Success | Verify | Defer | Reads |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, values in metrics.items():
        lines.append(
            f"| `{method}` | {values['episode_ifr_B']:.3f} | {values['task_success_rate']:.3f} | "
            f"{values['verify_rate']:.3f} | {values['defer_rate']:.3f} | {values['extra_read_tool_calls']} |"
        )
    return "\n".join(lines)
