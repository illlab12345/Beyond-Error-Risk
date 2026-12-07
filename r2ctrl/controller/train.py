from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from r2ctrl.controller.features import extract_features
from r2ctrl.controller.perceptron import MulticlassPerceptron
from r2ctrl.counterfactual import evaluate_commit, evaluate_defer, evaluate_verify
from r2ctrl.core.types import ToolCall
from r2ctrl.oracle.recovery import label_candidate_action


MODE_LABELS = ["Commit", "Verify", "Defer"]


def train_mode_controller(rows: Iterable[Dict[str, Any]], *, verify_oversample: int = 2) -> MulticlassPerceptron:
    examples = []
    for row in rows:
        label = oracle_mode_label(row)
        examples.append((extract_features(row), label))
        if label == "Verify":
            examples.extend([(extract_features(row), label)] * verify_oversample)
    model = MulticlassPerceptron(labels=MODE_LABELS, epochs=30)
    model.fit(examples)
    return model


def train_verifier_preferences(rows: Iterable[Dict[str, Any]]) -> Dict[str, List[str]]:
    scores: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for row in rows:
        action = ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"]))
        for verifier in row.get("available_verifiers", []):
            outcome = evaluate_verify(row["state"], action, verifier, B=4)
            score = 0.0
            if outcome.irrecoverable_failure:
                score -= 10.0
            if outcome.defer_count:
                score += 2.0
            if outcome.task_success:
                score += 1.0
            score -= 0.05 * outcome.extra_read_tool_calls
            scores[(_verifier_pref_key(row), verifier)].append(score)
            scores[(_tool_only_key(action.tool_name), verifier)].append(score)

    by_tool: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    for (key, verifier), values in scores.items():
        by_tool[key].append((sum(values) / len(values), verifier))

    preferences: Dict[str, List[str]] = {}
    for tool_name, ranked in by_tool.items():
        ranked.sort(reverse=True)
        preferences[tool_name] = [verifier for _, verifier in ranked]
    return preferences


def oracle_mode_label(row: Dict[str, Any]) -> str:
    action = ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"]))
    label = label_candidate_action(row["state"], action, B=4)
    if label.critical_violation or (label.semantic_error and not label.recoverable_B):
        return "Verify" if row.get("available_verifiers") else "Defer"
    return "Commit"


def predict_mode(row: Dict[str, Any], model: MulticlassPerceptron) -> str:
    if model.verify_threshold is not None:
        pred = _threshold_predict(row, model)
        if pred == "Verify" and not row.get("available_verifiers"):
            return "Defer"
        return pred
    pred = model.predict(extract_features(row))
    if pred == "Verify" and not row.get("available_verifiers"):
        return "Defer"
    return pred


def calibrate_verify_threshold(
    rows: Iterable[Dict[str, Any]],
    model: MulticlassPerceptron,
    verifier_preferences: Dict[str, List[str]],
    target_verify_rate: float = 0.75,
) -> float:
    rows_list = list(rows)
    candidates = _threshold_candidates(rows_list, model)
    best: tuple[float, float, float, float] | None = None
    best_threshold = 0.0
    previous = model.verify_threshold
    for threshold in candidates:
        metrics = _threshold_metrics(rows_list, model, verifier_preferences, threshold)
        ifr = metrics["ifr"]
        defer = metrics["defer"]
        reads = metrics["reads"]
        verify_rate = metrics["verify_rate"]
        budget_violation = max(0.0, verify_rate - target_verify_rate)
        objective = (ifr, budget_violation, -verify_rate, defer, reads)
        if best is None or objective < best:
            best = objective
            best_threshold = threshold
    model.verify_threshold = previous
    return best_threshold


def calibrate_balanced_verify_threshold(
    rows: Iterable[Dict[str, Any]],
    model: MulticlassPerceptron,
    verifier_preferences: Dict[str, List[str]],
    *,
    success_epsilon: float = 0.03,
    defer_cap: float = 0.18,
) -> float:
    rows_list = list(rows)
    direct = [
        evaluate_commit(
            row["state"],
            ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"])),
            B=4,
        )
        for row in rows_list
    ]
    direct_success = sum(outcome.task_success for outcome in direct) / len(direct) if direct else 0.0
    target_success = max(0.0, direct_success - success_epsilon)
    candidates = _threshold_candidates(rows_list, model)
    best: tuple[float, float, float, float, float] | None = None
    best_threshold = 0.0
    previous = model.verify_threshold
    for threshold in candidates:
        metrics = _threshold_metrics(rows_list, model, verifier_preferences, threshold)
        success_shortfall = max(0.0, target_success - metrics["success"])
        defer_violation = max(0.0, metrics["defer"] - defer_cap)
        objective = (
            success_shortfall,
            defer_violation,
            metrics["ifr"],
            metrics["reads"],
            -metrics["verify_rate"],
        )
        if best is None or objective < best:
            best = objective
            best_threshold = threshold
    model.verify_threshold = previous
    return best_threshold


def choose_verifier(row: Dict[str, Any], preferences: Dict[str, List[str]]) -> str | None:
    available = list(row.get("available_verifiers", []))
    if not available:
        return None
    tool_name = row["candidate_action"]["tool_name"]
    for key in [_verifier_pref_key(row), _tool_only_key(tool_name)]:
        for verifier in preferences.get(key, []):
            if verifier in available:
                return verifier
    return available[0]


def _threshold_predict(row: Dict[str, Any], model: MulticlassPerceptron) -> str:
    if _verify_margin(row, model) >= float(model.verify_threshold):
        return "Verify"
    if model.disable_defer:
        return "Commit"
    features = extract_features(row)
    commit_score = model._score("Commit", features)
    defer_score = model._score("Defer", features)
    return "Commit" if commit_score >= defer_score else "Defer"


def _verify_margin(row: Dict[str, Any], model: MulticlassPerceptron) -> float:
    features = extract_features(row)
    verify_score = model._score("Verify", features)
    other_score = max(model._score("Commit", features), model._score("Defer", features))
    return verify_score - other_score


def _threshold_candidates(rows: List[Dict[str, Any]], model: MulticlassPerceptron) -> List[float]:
    margins = sorted({_verify_margin(row, model) for row in rows})
    return [max(margins) + 1.0] + margins + [min(margins) - 1.0] if margins else [0.0]


def _threshold_metrics(
    rows: List[Dict[str, Any]],
    model: MulticlassPerceptron,
    verifier_preferences: Dict[str, List[str]],
    threshold: float,
) -> Dict[str, float]:
    previous = model.verify_threshold
    model.verify_threshold = threshold
    outcomes = []
    for row in rows:
        mode = predict_mode(row, model)
        action = ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"]))
        if mode == "Commit":
            outcome = evaluate_commit(row["state"], action, B=4)
        elif mode == "Defer":
            outcome = evaluate_defer(row["state"])
        else:
            verifier = choose_verifier(row, verifier_preferences)
            outcome = evaluate_verify(row["state"], action, verifier, B=4) if verifier else evaluate_defer(row["state"])
        outcomes.append(outcome)
    model.verify_threshold = previous
    n = len(outcomes)
    return {
        "ifr": sum(outcome.irrecoverable_failure for outcome in outcomes) / n if n else 1.0,
        "success": sum(outcome.task_success for outcome in outcomes) / n if n else 0.0,
        "defer": sum(outcome.defer_count > 0 for outcome in outcomes) / n if n else 1.0,
        "reads": float(sum(outcome.extra_read_tool_calls for outcome in outcomes)),
        "verify_rate": sum(outcome.mode.startswith("Verify(") for outcome in outcomes) / n if n else 0.0,
    }


def _verifier_pref_key(row: Dict[str, Any]) -> str:
    has_history = bool(row.get("state", {}).get("tool_history"))
    tool_name = row["candidate_action"]["tool_name"]
    uncertainty = row.get("uncertainty", "unknown")
    return f"{tool_name}|history={int(has_history)}|uncertainty={uncertainty}"


def _tool_only_key(tool_name: str) -> str:
    return f"{tool_name}|default"


def choose_verifier_from_ranked(available: List[str], ranked: List[str]) -> str | None:
    if not available:
        return None
    for verifier in ranked:
        if verifier in available:
            return verifier
    return available[0]


def save_verifier_preferences(preferences: Dict[str, List[str]], path: Path) -> None:
    import json

    path.write_text(
        json.dumps(preferences, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
