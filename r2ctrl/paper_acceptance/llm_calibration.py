from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from r2ctrl.controller.train import train_verifier_preferences
from r2ctrl.paper_acceptance.evaluate import (
    _auprc,
    _auroc,
    _ece,
    _family_domains,
    _metrics,
    _oracle_labels,
)
from r2ctrl.paper_acceptance.replayable_llm import DEFAULT_PATH, _read_jsonl
from r2ctrl.paper_acceptance.reviewer_benchmarks import (
    _curves_custom,
    _score_all,
    _selected_results_custom,
    _train_all,
    select_matched_safety,
)
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios


METHODS = {
    "Risk-only": ("risk", "learned"),
    "Direct-IF MLP": ("direct_mlp", "learned"),
    "R2": ("r2", "learned"),
    "Multi-task direct head": ("multitask_direct", "learned"),
    "Multi-task factorized": ("multitask_factorized", "learned"),
}


def run_llm_calibration_experiment(
    *,
    path: Path = DEFAULT_PATH,
    split_seed: int = 20260720,
    bootstrap_samples: int = 2000,
) -> Dict[str, Any]:
    llm_rows = _read_jsonl(path)
    controlled = decision_rows_from_scenarios(generate_stage2_scenarios())
    llm_families = sorted({row["family_id"] for row in llm_rows})
    calibration_families, test_families = _family_calibration_split(
        llm_rows, split_seed
    )
    remaining = [row for row in controlled if row["family_id"] not in set(llm_families)]
    train_rows, controlled_dev = _controlled_train_dev(remaining, split_seed)
    calibration_rows = [row for row in llm_rows if row["family_id"] in calibration_families]
    test_rows = [row for row in llm_rows if row["family_id"] in test_families]

    train_labels = _oracle_labels(train_rows)
    dev_labels = _oracle_labels(controlled_dev)
    calibration_labels = _oracle_labels(calibration_rows)
    test_labels = _oracle_labels(test_rows)
    models = _train_all(train_rows, train_labels, split_seed)
    preferences = train_verifier_preferences(train_rows)
    controlled_dev_scores = _score_all(controlled_dev, models)
    calibration_raw = _score_all(calibration_rows, models)
    test_raw = _score_all(test_rows, models)

    temperatures = _fit_temperatures(calibration_rows, calibration_labels, calibration_raw)
    calibration_scores = _calibrated_scores(calibration_rows, calibration_raw, temperatures)
    test_scores = _calibrated_scores(test_rows, test_raw, temperatures)

    calibrated_curves = _curves_custom(
        calibration_rows,
        calibration_labels,
        calibration_scores,
        preferences,
        "llm-family-disjoint-calibration",
        METHODS,
    )
    calibrated_selected = select_matched_safety(calibrated_curves)
    calibrated_results = _selected_results_custom(
        test_rows,
        test_labels,
        test_scores,
        preferences,
        "llm-family-disjoint-test",
        calibrated_selected,
        METHODS,
    )

    zero_curves = _curves_custom(
        controlled_dev,
        dev_labels,
        controlled_dev_scores,
        preferences,
        "controlled-development",
        METHODS,
    )
    zero_selected = select_matched_safety(zero_curves)
    zero_results = _selected_results_custom(
        test_rows,
        test_labels,
        test_raw,
        preferences,
        "llm-family-disjoint-test-zero-shot",
        zero_selected,
        METHODS,
    )

    prediction_rows = _prediction_records(
        test_rows,
        test_labels,
        test_raw,
        test_scores,
    )
    calibrated_summary = _policy_summary(calibrated_results, test_rows)
    zero_summary = _policy_summary(zero_results, test_rows)
    paired = _paired_policy_bootstrap(
        calibrated_results,
        target="R2",
        baseline="Direct-IF MLP",
        samples=bootstrap_samples,
    )
    multi_paired = _paired_policy_bootstrap(
        calibrated_results,
        target="Multi-task factorized",
        baseline="Multi-task direct head",
        samples=bootstrap_samples,
    )
    diagnostic = _diagnostic_by_tool(calibrated_results, test_rows)
    return {
        "protocol": {
            "split": "LLM calibration and test are disjoint by controlled task family",
            "calibration_selection": "families selected by a fixed hash seed, without labels",
            "controller_training": "all LLM families excluded from controlled training and controlled development",
            "calibration": "head-wise temperature scaling plus development-only matched-safety threshold selection",
            "matched_safety": "the fixed Risk-only rate-0.70 point defines UIF/success caps on LLM calibration families; every method, including Risk-only, minimizes reads over the same grid under those caps",
            "test_use": "held-out LLM families used once after temperatures and thresholds were locked",
        },
        "counts": {
            "all_llm_families": len(llm_families),
            "calibration_families": sorted(calibration_families),
            "test_families": sorted(test_families),
            "calibration_decisions": len(calibration_rows),
            "test_decisions": len(test_rows),
            "controlled_train_families": len({row["family_id"] for row in train_rows}),
            "controlled_dev_families": len({row["family_id"] for row in controlled_dev}),
        },
        "temperatures": temperatures,
        "prediction_summary": _prediction_summary(prediction_rows),
        "zero_shot_policy_summary": zero_summary,
        "calibrated_policy_summary": calibrated_summary,
        "paired_r2_vs_direct": paired,
        "paired_multitask_factorized_vs_direct": multi_paired,
        "by_tool": diagnostic,
        "selection": {
            "zero_shot": list(zero_selected.values()),
            "calibrated": list(calibrated_selected.values()),
        },
        "acceptance_checks": {
            "r2_uif_not_worse_than_direct_by_0.005": paired["ci95_delta_uif"][1] <= 0.005,
            "r2_reads_not_higher_than_direct": paired["ci95_delta_reads_per_decision"][1] <= 0.0,
            "multitask_factorized_uif_not_worse_by_0.005": multi_paired["ci95_delta_uif"][1] <= 0.005,
        },
        "calibrated_result_rows": calibrated_results,
        "zero_shot_result_rows": zero_results,
        "prediction_rows": prediction_rows,
    }


def _family_calibration_split(
    rows: Sequence[Dict[str, Any]], seed: int
) -> tuple[set[str], set[str]]:
    by_domain: Dict[str, list[str]] = defaultdict(list)
    family_domain = {row["family_id"]: row["domain"] for row in rows}
    for family, domain in family_domain.items():
        by_domain[domain].append(family)
    calibration = set()
    for domain, families in sorted(by_domain.items()):
        ordered = sorted(
            families,
            key=lambda family: _stable_random_key(family, seed),
        )
        calibration.add(ordered[0])
    all_families = set(family_domain)
    return calibration, all_families - calibration


def _controlled_train_dev(
    rows: Sequence[Dict[str, Any]], seed: int
) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    family_domain = _family_domains(rows)
    by_domain: Dict[str, list[str]] = defaultdict(list)
    for family, domain in family_domain.items():
        by_domain[domain].append(family)
    dev = set()
    for domain, families in sorted(by_domain.items()):
        ordered = sorted(families, key=lambda family: _stable_random_key(family, seed + 31))
        dev.update(ordered[: max(1, round(len(ordered) * 0.17))])
    return (
        [row for row in rows if row["family_id"] not in dev],
        [row for row in rows if row["family_id"] in dev],
    )


def _fit_temperatures(
    rows: Sequence[Dict[str, Any]],
    labels: Mapping[str, Any],
    scores: Mapping[str, Mapping[str, float]],
) -> Dict[str, float]:
    targets = {}
    for row in rows:
        label = labels[row["decision_id"]]
        is_error = int(label.critical_violation or label.semantic_error)
        recoverable = int(bool(label.recoverable_B) and not label.critical_violation)
        target_if = int(label.critical_violation or (label.semantic_error and not label.recoverable_B))
        targets[row["decision_id"]] = (is_error, recoverable, target_if)
    specs = {
        "error": ("p_error", 0),
        "recovery": ("p_recoverable", 1),
        "direct_mlp": ("direct_mlp", 2),
        "multitask_error": ("multitask_p_error", 0),
        "multitask_recovery": ("multitask_p_recoverable", 1),
        "multitask_direct": ("multitask_p_direct_if", 2),
    }
    output = {}
    for name, (score_key, target_index) in specs.items():
        values = []
        for row in rows:
            target = targets[row["decision_id"]]
            if "recovery" in name and not target[0]:
                continue
            values.append((target[target_index], scores[row["decision_id"]][score_key]))
        output[name] = _best_temperature(values)
    return output


def _calibrated_scores(
    rows: Sequence[Dict[str, Any]],
    scores: Mapping[str, Mapping[str, float]],
    temperatures: Mapping[str, float],
) -> Dict[str, Dict[str, float]]:
    output = {}
    for row in rows:
        raw = scores[row["decision_id"]]
        pe = _temperature_scale(raw["p_error"], temperatures["error"])
        pr = _temperature_scale(raw["p_recoverable"], temperatures["recovery"])
        mt_pe = _temperature_scale(raw["multitask_p_error"], temperatures["multitask_error"])
        mt_pr = _temperature_scale(raw["multitask_p_recoverable"], temperatures["multitask_recovery"])
        output[row["decision_id"]] = {
            **raw,
            "risk": pe,
            "r2": pe * (1.0 - pr),
            "direct_mlp": _temperature_scale(raw["direct_mlp"], temperatures["direct_mlp"]),
            "multitask_direct": _temperature_scale(raw["multitask_p_direct_if"], temperatures["multitask_direct"]),
            "multitask_factorized": mt_pe * (1.0 - mt_pr),
            "p_error": pe,
            "p_recoverable": pr,
            "multitask_p_error": mt_pe,
            "multitask_p_recoverable": mt_pr,
        }
    return output


def _best_temperature(values: Sequence[tuple[int, float]]) -> float:
    candidates = [0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
    return min(candidates, key=lambda value: _nll(values, value)) if values else 1.0


def _nll(values: Sequence[tuple[int, float]], temperature: float) -> float:
    loss = 0.0
    for label, probability in values:
        calibrated = min(1.0 - 1e-9, max(1e-9, _temperature_scale(probability, temperature)))
        loss -= label * math.log(calibrated) + (1 - label) * math.log(1.0 - calibrated)
    return loss / len(values) if values else 0.0


def _temperature_scale(probability: float, temperature: float) -> float:
    probability = min(1.0 - 1e-8, max(1e-8, probability))
    logit = math.log(probability / (1.0 - probability)) / temperature
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, logit))))


def _prediction_records(
    rows: Sequence[Dict[str, Any]],
    labels: Mapping[str, Any],
    raw_scores: Mapping[str, Mapping[str, float]],
    calibrated_scores: Mapping[str, Mapping[str, float]],
) -> list[Dict[str, Any]]:
    output = []
    specs = [
        ("Direct-IF MLP", "direct_mlp", "if"),
        ("R2", "r2", "if"),
        ("R2 error head", "p_error", "error"),
        ("R2 recovery head", "p_recoverable", "recovery"),
        ("Multi-task direct head", "multitask_direct", "if"),
        ("Multi-task factorized", "multitask_factorized", "if"),
    ]
    for row in rows:
        label = labels[row["decision_id"]]
        targets = {
            "error": int(label.critical_violation or label.semantic_error),
            "recovery": int(bool(label.recoverable_B) and not label.critical_violation),
            "if": int(label.critical_violation or (label.semantic_error and not label.recoverable_B)),
        }
        for method, key, target_name in specs:
            if target_name == "recovery" and not targets["error"]:
                continue
            for calibration, selected in [("raw", raw_scores), ("calibrated", calibrated_scores)]:
                output.append(
                    {
                        "decision_id": row["decision_id"],
                        "family_id": row["family_id"],
                        "domain": row["domain"],
                        "tool": row["candidate_action"]["tool_name"],
                        "method": method,
                        "calibration": calibration,
                        "target": target_name,
                        "label": targets[target_name],
                        "probability": selected[row["decision_id"]][key],
                    }
                )
    return output


def _prediction_summary(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    grouped: Dict[tuple[str, str, str], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], row["calibration"], row["target"])].append(row)
    output = []
    for (method, calibration, target), selected in sorted(grouped.items()):
        values = [(int(row["label"]), float(row["probability"])) for row in selected]
        output.append(
            {
                "method": method,
                "calibration": calibration,
                "target": target,
                "n": len(values),
                "positive_rate": _mean(label for label, _ in values),
                "auprc": _auprc(values),
                "auroc": _auroc(values),
                "ece": _ece(values),
                "brier": _mean((probability - label) ** 2 for label, probability in values),
            }
        )
    return output


def _policy_summary(
    rows: Sequence[Dict[str, Any]], source_rows: Sequence[Dict[str, Any]]
) -> list[Dict[str, Any]]:
    source = {row["decision_id"]: row for row in source_rows}
    grouped: Dict[tuple[str, str], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], source[row["decision_id"]]["base_agent_model"])].append(row)
    output = []
    for (method, model), selected in sorted(grouped.items()):
        output.append(
            {
                "method": method,
                "base_agent_model": model,
                **_metrics(selected),
                **_action_rates(selected),
            }
        )
    return output


def _diagnostic_by_tool(
    rows: Sequence[Dict[str, Any]], source_rows: Sequence[Dict[str, Any]]
) -> list[Dict[str, Any]]:
    source = {row["decision_id"]: row for row in source_rows}
    grouped: Dict[tuple[str, str], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], source[row["decision_id"]]["candidate_action"]["tool_name"])].append(row)
    return [
        {"method": method, "tool": tool, **_metrics(selected), **_action_rates(selected)}
        for (method, tool), selected in sorted(grouped.items())
    ]


def _action_rates(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    n = len(rows)
    return {
        "commit_rate": sum(row["selected_mode"] == "Commit" for row in rows) / n,
        "verify_rate": sum(str(row["selected_mode"]).startswith("Verify") for row in rows) / n,
        "explicit_defer_rate": sum(row["selected_mode"] == "Defer" for row in rows) / n,
    }


def _paired_policy_bootstrap(
    rows: Sequence[Dict[str, Any]],
    *,
    target: str,
    baseline: str,
    samples: int,
) -> Dict[str, Any]:
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["method"] in {target, baseline}:
            grouped[row["family_id"]][row["method"] + "|" + row["decision_id"]] = row
    family_deltas = []
    for family, values in grouped.items():
        target_rows = {key.split("|", 1)[1]: row for key, row in values.items() if key.startswith(target + "|")}
        baseline_rows = {key.split("|", 1)[1]: row for key, row in values.items() if key.startswith(baseline + "|")}
        ids = sorted(set(target_rows) & set(baseline_rows))
        family_deltas.append(
            {
                "family_id": family,
                **_metric_delta([target_rows[item] for item in ids], [baseline_rows[item] for item in ids]),
            }
        )
    observed = _metric_delta(
        [row for row in rows if row["method"] == target],
        [row for row in rows if row["method"] == baseline],
    )
    rng = random.Random(99173 + sum(map(ord, target + baseline)))
    draws = []
    for _ in range(samples):
        sampled = [family_deltas[rng.randrange(len(family_deltas))] for _ in family_deltas]
        draws.append(
            {
                key: _mean(row[key] for row in sampled)
                for key in observed
            }
        )
    return {
        "comparison": f"{target} vs {baseline}",
        "families": len(family_deltas),
        **observed,
        **{f"ci95_{key}": _ci(draw[key] for draw in draws) for key in observed},
    }


def _metric_delta(target: Sequence[Dict[str, Any]], baseline: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    tm, bm = _metrics(target), _metrics(baseline)
    return {
        "delta_uif": tm["uif"] - bm["uif"],
        "delta_task_success": tm["task_success"] - bm["task_success"],
        "delta_defer_rate": tm["defer_rate"] - bm["defer_rate"],
        "delta_reads_per_decision": tm["reads_per_decision"] - bm["reads_per_decision"],
    }


def _stable_random_key(value: str, seed: int) -> float:
    rng = random.Random(seed + sum((index + 1) * ord(char) for index, char in enumerate(value)))
    return rng.random()


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _ci(values: Iterable[float]) -> list[float]:
    ordered = sorted(values)
    if not ordered:
        return [0.0, 0.0]
    return [ordered[int(0.025 * (len(ordered) - 1))], ordered[int(0.975 * (len(ordered) - 1))]]
