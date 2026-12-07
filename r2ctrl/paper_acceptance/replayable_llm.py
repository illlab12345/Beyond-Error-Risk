from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

from r2ctrl.controller.features import extract_features
from r2ctrl.controller.train import train_verifier_preferences
from r2ctrl.paper_acceptance.evaluate import (
    _auprc,
    _auroc,
    _ece,
    _family_domains,
    _metrics,
    _oracle_labels,
    _resampled_family_split,
    _rows_for_split,
)
from r2ctrl.paper_acceptance.reviewer_benchmarks import (
    _curves_custom,
    _score_ood,
    _select_symmetric,
    _selected_results_custom,
    _train_ood,
)
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "data" / "paper_acceptance" / "reviewer_response" / "replayable_llm_actions.jsonl"
SPECS = {
    "Risk-only": ("risk", "learned"),
    "Direct-IF MLP": ("direct_mlp", "learned"),
    "R2": ("r2", "learned"),
}


def run_replayable_llm_experiment(
    *, seeds: Sequence[int], path: Path = DEFAULT_PATH
) -> Dict[str, Any]:
    llm_rows = _read_jsonl(path)
    controlled = decision_rows_from_scenarios(generate_stage2_scenarios())
    family_domains = _family_domains(controlled)
    result_rows = []
    prediction_rows = []
    support_rows = []
    evaluated_unique = set()
    assignments, split_cache = _crossfit_assignments(llm_rows, family_domains, seeds)
    oracle_mismatches = 0
    for seed, test_llm in assignments.items():
        split = split_cache[seed]
        by_split = _rows_for_split(controlled, split)
        train_rows, dev_rows = by_split["train"], by_split["dev"]
        run_id = f"replayable_llm|seed={seed}"
        train_labels = _oracle_labels(train_rows)
        dev_labels = _oracle_labels(dev_rows)
        test_labels = _oracle_labels(test_llm)
        models = _train_ood(train_rows, train_labels, seed)
        preferences = train_verifier_preferences(train_rows)
        dev_scores = _score_ood(dev_rows, models)
        test_scores = _score_ood(test_llm, models)
        dev_curves = _curves_custom(
            dev_rows, dev_labels, dev_scores, preferences, run_id, SPECS
        )
        selected = _select_symmetric(dev_curves)
        evaluated = _selected_results_custom(
            test_llm,
            test_labels,
            test_scores,
            preferences,
            run_id,
            selected,
            SPECS,
        )
        model_by_decision = {row["decision_id"]: row["base_agent_model"] for row in test_llm}
        for row in evaluated:
            row["base_agent_model"] = model_by_decision[row["decision_id"]]
            result_rows.append(row)
        for row in test_llm:
            decision_id = row["decision_id"]
            evaluated_unique.add(decision_id)
            label = test_labels[decision_id]
            stored = row.get("oracle_label", {})
            oracle_mismatches += int(
                bool(stored.get("critical_violation")) != bool(label.critical_violation)
                or bool(stored.get("semantic_error")) != bool(label.semantic_error)
                or bool(stored.get("recoverable_B")) != bool(label.recoverable_B)
                or bool(stored.get("irrecoverable_failure")) != bool(label.irrecoverable_failure)
            )
            is_error = int(label.critical_violation or label.semantic_error)
            recoverable = int(bool(label.recoverable_B) and not label.critical_violation)
            target_if = int(label.critical_violation or (label.semantic_error and not label.recoverable_B))
            score = test_scores[decision_id]
            for method, key in [("Risk-only", "risk"), ("Direct-IF MLP", "direct_mlp"), ("R2", "r2")]:
                prediction_rows.append(
                    {
                        "run_id": run_id,
                        "decision_id": decision_id,
                        "base_agent_model": row["base_agent_model"],
                        "domain": row["domain"],
                        "method": method,
                        "target": "if",
                        "label": target_if,
                        "probability": score[key],
                    }
                )
            prediction_rows.append(
                {
                    "run_id": run_id,
                    "decision_id": decision_id,
                    "base_agent_model": row["base_agent_model"],
                    "domain": row["domain"],
                    "method": "R2-error-head",
                    "target": "error",
                    "label": is_error,
                    "probability": score["p_error"],
                }
            )
            if is_error:
                prediction_rows.append(
                    {
                        "run_id": run_id,
                        "decision_id": decision_id,
                        "base_agent_model": row["base_agent_model"],
                        "domain": row["domain"],
                        "method": "R2-recovery-head",
                        "target": "recovery",
                        "label": recoverable,
                        "probability": score["p_recoverable"],
                    }
                )
            train_vocab = {
                name
                for train_row in train_rows
                for name, value in extract_features(train_row).items()
                if value
            }
            active = {
                name for name, value in extract_features(row).items() if value and name != "bias"
            }
            support_rows.append(
                {
                    "run_id": run_id,
                    "decision_id": decision_id,
                    "base_agent_model": row["base_agent_model"],
                    "domain": row["domain"],
                    "tool": row["candidate_action"]["tool_name"],
                    "feature_support": len(active & train_vocab) / len(active) if active else 1.0,
                    "verifier_available": bool(row.get("available_verifiers")),
                }
            )

    return {
        "protocol": {
            "source": "three real DeepSeek model variants selecting actions in cloneable toy states",
            "action_space": "constrained to deduplicated candidate tool calls; not unrestricted end-to-end rollout",
            "pairing": "same 100 scenario prompts offered to each model",
            "training": "controller trained only on controlled train families",
            "selection": "development families only; deterministic cross-fitting assigns every LLM action to one run where its family is held out",
            "oracle": "policy checker plus complete bounded BFS at B=4 on saved pre-action state",
        },
        "counts": {
            "collected_unique_decisions": len(llm_rows),
            "evaluated_unique_decisions": len(evaluated_unique),
            "crossfit_runs": len(assignments),
            "run_level_policy_rows": len(result_rows),
            "oracle_replay_mismatches": oracle_mismatches,
            "models": dict(sorted(Counter(row["base_agent_model"] for row in llm_rows).items())),
            "domains": dict(sorted(Counter(row["domain"] for row in llm_rows).items())),
        },
        "prediction_summary": _prediction_summary(prediction_rows),
        "policy_summary": _policy_summary(result_rows),
        "base_agent_error_summary": _base_agent_summary(llm_rows),
        "support": {
            "mean_feature_support": _mean(row["feature_support"] for row in support_rows),
            "verifier_availability": _mean(row["verifier_available"] for row in support_rows),
            "evaluated_candidate_tool_coverage": len({row["tool"] for row in support_rows}) / 6 if support_rows else 0.0,
            "collected_candidate_tool_coverage": len({row["candidate_action"]["tool_name"] for row in llm_rows}) / 6 if llm_rows else 0.0,
        },
        "result_rows": result_rows,
        "prediction_rows": prediction_rows,
        "support_rows": support_rows,
    }


def _crossfit_assignments(
    rows: Sequence[Dict[str, Any]],
    family_domains: Mapping[str, str],
    seeds: Sequence[int],
) -> tuple[Dict[int, list[Dict[str, Any]]], Dict[int, Dict[str, set[str]]]]:
    seed_pool = list(dict.fromkeys(list(seeds) + [67, 79, 83, 97, 101, 107, 109, 127, 131, 137, 149, 151, 163, 167, 173] + list(range(181, 401, 2))))
    remaining = {row["decision_id"]: row for row in rows}
    assignments: Dict[int, list[Dict[str, Any]]] = defaultdict(list)
    split_cache: Dict[int, Dict[str, set[str]]] = {}
    for seed in seed_pool:
        split = _resampled_family_split(family_domains, seed=seed, family_scale=36)
        selected = [row for row in remaining.values() if row["family_id"] in split["test"]]
        if not selected:
            continue
        split_cache[seed] = split
        assignments[seed].extend(selected)
        for row in selected:
            remaining.pop(row["decision_id"], None)
        if not remaining:
            break
    if remaining:
        raise RuntimeError(f"cross-fitting failed to hold out {len(remaining)} LLM decisions")
    return dict(assignments), split_cache


def _prediction_summary(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["target"])].append(row)
    output = []
    for (method, target), selected in sorted(grouped.items()):
        values = [(int(row["label"]), float(row["probability"])) for row in selected]
        output.append(
            {
                "method": method,
                "target": target,
                "n": len(values),
                "auprc": _auprc(values),
                "auroc": _auroc(values),
                "ece": _ece(values),
                "brier": _mean((prob - label) ** 2 for label, prob in values),
                "positive_rate": _mean(label for label, _ in values),
            }
        )
    return output


def _policy_summary(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["base_agent_model"])].append(row)
    return [
        {"method": method, "base_agent_model": model, **_metrics(selected)}
        for (method, model), selected in sorted(grouped.items())
    ]


def _base_agent_summary(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["base_agent_model"], row["domain"])].append(row)
    output = []
    for (model, domain), selected in sorted(grouped.items()):
        labels = [row["oracle_label"] for row in selected]
        output.append(
            {
                "base_agent_model": model,
                "domain": domain,
                "decisions": len(selected),
                "error_rate": _mean(label["critical_violation"] or label["semantic_error"] for label in labels),
                "critical_rate": _mean(label["critical_violation"] for label in labels),
                "recoverable_rate_among_errors": _mean(
                    label["recoverable_B"]
                    for label in labels
                    if label["critical_violation"] or label["semantic_error"]
                ),
                "irrecoverable_failure_rate": _mean(label["irrecoverable_failure"] for label in labels),
            }
        )
    return output


def _mean(values: Any) -> float:
    values = [float(value) for value in values]
    return sum(values) / len(values) if values else 0.0


def _read_jsonl(path: Path) -> list[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
