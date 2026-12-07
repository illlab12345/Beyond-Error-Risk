from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from r2ctrl.controller.features import extract_features
from r2ctrl.controller.train import (
    calibrate_verify_threshold,
    choose_verifier,
    oracle_mode_label,
    predict_mode,
    train_mode_controller,
    train_verifier_preferences,
)
from r2ctrl.core.types import ModeOutcome, ToolCall
from r2ctrl.counterfactual import evaluate_commit, evaluate_defer, evaluate_verify
from r2ctrl.oracle.recovery import label_candidate_action
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios


ROOT = Path(__file__).resolve().parents[2]
STAGE4_DIR = ROOT / "data" / "stage4"
STAGE2_DIR = ROOT / "data" / "stage2"
DOCS_DIR = ROOT / "docs"

DEFAULT_SEEDS = [11, 23, 37, 41, 53]
DEFAULT_FAMILY_SCALES = [12, 24, 36]
MAIN_METHODS = [
    "Direct",
    "Verify-All",
    "Static",
    "Uncertainty",
    "R2-noRec",
    "R2-noVOI",
    "R2-fixedVerifier",
    "R2-randomVerifier",
    "R2-CTRL-balanced",
    "R2-CTRL-safe",
    "R2-CTRL-trained",
    "R2-oracle",
]


def run_stage4(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    family_scales: Sequence[int] = DEFAULT_FAMILY_SCALES,
    bootstrap_samples: int = 1000,
    min_rollout_points: int = 1000,
    min_rollout_per_domain: int = 250,
) -> Dict[str, Any]:
    STAGE4_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    scenarios = generate_stage2_scenarios()
    decisions = decision_rows_from_scenarios(scenarios)
    family_domains = _family_domains(decisions)

    decision_results: List[Dict[str, Any]] = []
    run_summaries: List[Dict[str, Any]] = []
    split_rows: List[Dict[str, Any]] = []
    for scale in family_scales:
        for seed in seeds:
            split = _resampled_family_split(family_domains, seed=seed, family_scale=scale)
            split_rows.append({"seed": seed, "family_scale": scale, **{key: sorted(value) for key, value in split.items()}})
            run_rows = _rows_for_split(decisions, split)
            model = train_mode_controller(run_rows["train"])
            verifier_preferences = train_verifier_preferences(run_rows["train"])
            model.verify_threshold = calibrate_verify_threshold(run_rows["dev"], model, verifier_preferences)
            balanced_budget_rate = _calibrate_balanced_budget_rate(run_rows["dev"], model, verifier_preferences)
            balanced_allowed = _budget_allowed(run_rows["test"], model, balanced_budget_rate)
            labels = _oracle_labels(run_rows["test"])
            rows = _evaluate_run(
                test_rows=run_rows["test"],
                labels=labels,
                model=model,
                balanced_allowed=balanced_allowed,
                verifier_preferences=verifier_preferences,
                seed=seed,
                family_scale=scale,
            )
            decision_results.extend(rows)
            run_summaries.extend(_summarize_run(rows, seed=seed, family_scale=scale, split=split))

    method_summary = _summarize_methods(decision_results)
    scale_summary = _summarize_scales(run_summaries)
    cluster_summary = _cluster_method_summary(decision_results)
    statistics = _paired_bootstrap_statistics(
        cluster_summary,
        target_methods=[
            "R2-CTRL-safe",
            "R2-CTRL-balanced",
            "R2-CTRL-trained",
        ],
        baseline_methods=[
            "Direct",
            "Static",
            "Uncertainty",
            "R2-noRec",
            "R2-noVOI",
            "R2-fixedVerifier",
            "R2-randomVerifier",
            "Verify-All",
        ],
        bootstrap_samples=bootstrap_samples,
    )
    rollout = _large_rollout_evidence(min_points=min_rollout_points, min_per_domain=min_rollout_per_domain)
    report = _build_report(
        seeds=seeds,
        family_scales=family_scales,
        decision_results=decision_results,
        run_summaries=run_summaries,
        method_summary=method_summary,
        scale_summary=scale_summary,
        statistics=statistics,
        rollout=rollout,
    )

    _write_jsonl(STAGE4_DIR / "stage4_decision_results.jsonl", decision_results)
    _write_jsonl(STAGE4_DIR / "stage4_run_summaries.jsonl", run_summaries)
    _write_jsonl(STAGE4_DIR / "stage4_family_splits.jsonl", split_rows)
    _write_json(STAGE4_DIR / "stage4_method_summary.json", method_summary)
    _write_json(STAGE4_DIR / "stage4_scale_summary.json", scale_summary)
    _write_json(STAGE4_DIR / "stage4_statistics.json", statistics)
    _write_json(STAGE4_DIR / "stage4_rollout_evidence.json", rollout)
    _write_json(STAGE4_DIR / "stage4_report.json", report)
    _write_csv(STAGE4_DIR / "stage4_run_summaries.csv", run_summaries)
    _write_csv(STAGE4_DIR / "stage4_method_summary.csv", _summary_to_rows(method_summary))
    _write_csv(STAGE4_DIR / "stage4_statistics.csv", _statistics_to_rows(statistics))
    (DOCS_DIR / "stage4_report.md").write_text(_render_report(report), encoding="utf-8")
    return report


def _resampled_family_split(
    family_domains: Dict[str, str],
    *,
    seed: int,
    family_scale: int,
) -> Dict[str, set[str]]:
    rng = random.Random(seed * 1009 + family_scale)
    by_domain: Dict[str, List[str]] = defaultdict(list)
    for family_id, domain in family_domains.items():
        by_domain[domain].append(family_id)

    selected: Dict[str, List[str]] = {}
    per_domain = max(3, family_scale // max(1, len(by_domain)))
    for domain, families in by_domain.items():
        pool = sorted(families)
        rng.shuffle(pool)
        selected[domain] = pool[: min(per_domain, len(pool))]

    split = {"train": set(), "dev": set(), "test": set()}
    for domain, families in selected.items():
        families = list(families)
        rng.shuffle(families)
        n = len(families)
        dev_n = max(1, round(n * 0.17))
        test_n = max(1, round(n * 0.17))
        train_n = max(1, n - dev_n - test_n)
        if train_n + dev_n + test_n > n:
            train_n = max(1, n - dev_n - test_n)
        split["test"].update(families[:test_n])
        split["dev"].update(families[test_n : test_n + dev_n])
        split["train"].update(families[test_n + dev_n : test_n + dev_n + train_n])
    return split


def _rows_for_split(rows: Sequence[Dict[str, Any]], split: Dict[str, set[str]]) -> Dict[str, List[Dict[str, Any]]]:
    output = {"train": [], "dev": [], "test": []}
    for row in rows:
        family_id = row["family_id"]
        for name, families in split.items():
            if family_id in families:
                output[name].append(row)
                break
    return output


def _calibrate_balanced_budget_rate(
    rows: Sequence[Dict[str, Any]],
    model: Any,
    verifier_preferences: Dict[str, List[str]],
    *,
    success_epsilon: float = 0.03,
    defer_cap: float = 0.18,
) -> float:
    direct_outcomes = [
        _mode_to_outcome(row, "Commit", label_candidate_action(row["state"], _action(row), B=4), B=4)
        for row in rows
    ]
    direct_success = _mean(outcome.task_success for outcome in direct_outcomes)
    target_success = max(0.0, direct_success - success_epsilon)
    best: tuple[float, float, float, float, float] | None = None
    best_rate = 0.0
    for rate in [0.0, 0.15, 0.25, 0.35, 0.50]:
        allowed = _budget_allowed(rows, model, rate)
        result_rows = []
        labels = _oracle_labels(rows)
        for row in rows:
            mode = _verify_mode(row, verifier_preferences) if row["decision_id"] in allowed else "Commit"
            outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=4)
            result_rows.append({"selected_mode": mode, **_outcome_bits(outcome)})
        metrics = _metrics(result_rows)
        objective = (
            max(0.0, target_success - metrics["task_success_rate"]),
            max(0.0, metrics["defer_rate"] - defer_cap),
            metrics["episode_ifr_B"],
            metrics["extra_read_tool_calls"],
            -metrics["verify_rate"],
        )
        if best is None or objective < best:
            best = objective
            best_rate = rate
    return best_rate


def _budget_allowed(rows: Sequence[Dict[str, Any]], model: Any, rate: float) -> set[str]:
    allowance = int(len(rows) * rate)
    if allowance <= 0:
        return set()
    ranked = sorted(rows, key=lambda row: _verify_priority(row, model), reverse=True)
    return {row["decision_id"] for row in ranked[:allowance]}


def _verify_priority(row: Dict[str, Any], model: Any) -> float:
    features = extract_features(row)
    verify_score = model._score("Verify", features)
    commit_score = model._score("Commit", features)
    defer_score = model._score("Defer", features)
    return verify_score - max(commit_score, defer_score)


def _outcome_bits(outcome: ModeOutcome) -> Dict[str, Any]:
    return {
        "irrecoverable_failure": outcome.irrecoverable_failure,
        "task_success": outcome.task_success,
        "extra_read_tool_calls": outcome.extra_read_tool_calls,
        "extra_llm_calls": outcome.extra_llm_calls,
        "defer_count": outcome.defer_count,
    }


def _evaluate_run(
    *,
    test_rows: Sequence[Dict[str, Any]],
    labels: Dict[str, Any],
    model: Any,
    balanced_allowed: set[str],
    verifier_preferences: Dict[str, List[str]],
    seed: int,
    family_scale: int,
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for row in test_rows:
        label = labels[row["decision_id"]]
        for method in MAIN_METHODS:
            mode = _select_mode(method, row, label, model, verifier_preferences, balanced_allowed=balanced_allowed)
            outcome = _mode_to_outcome(row, mode, label, B=4)
            output.append(_decision_result(row, method, mode, outcome, seed=seed, family_scale=family_scale))
    return output


def _select_mode(
    method: str,
    row: Dict[str, Any],
    label: Any,
    model: Any,
    verifier_preferences: Dict[str, List[str]],
    balanced_allowed: set[str] | None = None,
) -> str:
    if method == "Direct":
        return "Commit"
    if method == "Verify-All":
        return "VerifyAll"
    if method == "Static":
        return _canonical_verify_mode(row)
    if method == "Uncertainty":
        return _canonical_verify_mode(row) if row.get("uncertainty") == "high" else "Commit"
    if method == "R2-noRec":
        return _canonical_verify_mode(row) if label.critical_violation or label.semantic_error else "Commit"
    if method == "R2-CTRL-balanced":
        return _verify_mode(row, verifier_preferences) if row["decision_id"] in (balanced_allowed or set()) else "Commit"
    if method in {"R2-CTRL-trained", "R2-CTRL-safe", "R2-noVOI", "R2-fixedVerifier", "R2-randomVerifier"}:
        pred = predict_mode(row, model)
        if pred != "Verify":
            return pred
        if method == "R2-randomVerifier":
            return _random_verify_mode(row)
        if method in {"R2-noVOI", "R2-fixedVerifier"}:
            return _canonical_verify_mode(row)
        return _verify_mode(row, verifier_preferences)
    if method == "R2-oracle":
        pred = oracle_mode_label(row)
        return _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
    raise ValueError(method)


def _oracle_labels(rows: Sequence[Dict[str, Any]], B: int = 4) -> Dict[str, Any]:
    labels: Dict[str, Any] = {}
    for row in rows:
        action = _action(row)
        labels[row["decision_id"]] = label_candidate_action(row["state"], action, B=B)
    return labels


def _mode_to_outcome(row: Dict[str, Any], mode: str, label: Any, B: int) -> ModeOutcome:
    action = _action(row)
    if mode == "Commit":
        return evaluate_commit(row["state"], action, B=B)
    if mode == "Defer":
        return evaluate_defer(row["state"])
    if mode == "VerifyAll":
        return _evaluate_verify_all(row, B=B)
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
    blocked = any(outcome.defer_count > 0 for outcome in outcomes)
    if blocked:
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


def _decision_result(
    row: Dict[str, Any],
    method: str,
    mode: str,
    outcome: ModeOutcome,
    *,
    seed: int,
    family_scale: int,
) -> Dict[str, Any]:
    return {
        "run_id": f"seed={seed}|families={family_scale}",
        "seed": seed,
        "family_scale": family_scale,
        "decision_id": row["decision_id"],
        "scenario_id": row["scenario_id"],
        "family_id": row["family_id"],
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


def _summarize_run(
    rows: Sequence[Dict[str, Any]],
    *,
    seed: int,
    family_scale: int,
    split: Dict[str, set[str]],
) -> List[Dict[str, Any]]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    output: List[Dict[str, Any]] = []
    for method, method_rows in sorted(by_method.items()):
        output.append(
            {
                "run_id": f"seed={seed}|families={family_scale}",
                "seed": seed,
                "family_scale": family_scale,
                "method": method,
                "train_families": len(split["train"]),
                "dev_families": len(split["dev"]),
                "test_families": len(split["test"]),
                **_metrics(method_rows),
            }
        )
    return output


def _summarize_methods(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    return {method: _metrics(method_rows) for method, method_rows in sorted(by_method.items())}


def _summarize_scales(run_summaries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_key: Dict[tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in run_summaries:
        by_key[(int(row["family_scale"]), str(row["method"]))].append(row)
    output: Dict[str, Any] = {}
    for (scale, method), rows in sorted(by_key.items()):
        key = f"{method}@families={scale}"
        output[key] = {
            "runs": len(rows),
            "mean_episode_ifr_B": _average(row["episode_ifr_B"] for row in rows),
            "mean_task_success_rate": _average(row["task_success_rate"] for row in rows),
            "mean_verify_rate": _average(row["verify_rate"] for row in rows),
            "mean_defer_rate": _average(row["defer_rate"] for row in rows),
            "mean_extra_read_tool_calls": _average(row["extra_read_tool_calls"] for row in rows),
        }
    return output


def _cluster_method_summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_key: Dict[tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_key[(row["run_id"], row["family_id"], row["method"])].append(row)
    output: List[Dict[str, Any]] = []
    for (run_id, family_id, method), method_rows in sorted(by_key.items()):
        first = method_rows[0]
        output.append(
            {
                "cluster_id": f"{run_id}|family={family_id}",
                "run_id": run_id,
                "family_id": family_id,
                "domain": first["domain"],
                "family_scale": first["family_scale"],
                "seed": first["seed"],
                "method": method,
                **_metrics(method_rows),
            }
        )
    return output


def _paired_bootstrap_statistics(
    cluster_rows: Sequence[Dict[str, Any]],
    *,
    target_methods: Sequence[str],
    baseline_methods: Sequence[str],
    bootstrap_samples: int,
) -> Dict[str, Any]:
    by_cluster: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in cluster_rows:
        by_cluster[row["cluster_id"]][row["method"]] = row

    usable_clusters = dict(by_cluster)
    output: Dict[str, Any] = {
        "bootstrap_samples": bootstrap_samples,
        "cluster_count": len(usable_clusters),
        "comparisons": {},
    }
    for target in target_methods:
        for baseline in baseline_methods:
            paired = [
                (methods[target], methods[baseline])
                for methods in usable_clusters.values()
                if target in methods and baseline in methods
            ]
            if not paired:
                continue
            metric_diffs = {
                "ifr": [target_row["episode_ifr_B"] - base_row["episode_ifr_B"] for target_row, base_row in paired],
                "task_success": [
                    target_row["task_success_rate"] - base_row["task_success_rate"]
                    for target_row, base_row in paired
                ],
                "defer": [target_row["defer_rate"] - base_row["defer_rate"] for target_row, base_row in paired],
                "extra_reads": [
                    target_row["extra_read_tool_calls"] - base_row["extra_read_tool_calls"]
                    for target_row, base_row in paired
                ],
            }
            ci = {
                name: _bootstrap_ci(
                    diffs,
                    samples=bootstrap_samples,
                    seed=1729 + len(target) * 31 + len(baseline) * 17 + index,
                )
                for index, (name, diffs) in enumerate(metric_diffs.items())
            }
            mean_ifr = _average(metric_diffs["ifr"])
            p_not_lower = (
                sum(1 for value in ci["ifr"]["bootstrap_means"] if value >= 0.0)
                / len(ci["ifr"]["bootstrap_means"])
                if ci["ifr"]["bootstrap_means"]
                else 1.0
            )
            output["comparisons"][f"{target}_vs_{baseline}"] = {
                "paired_clusters": len(paired),
                "mean_delta_ifr": mean_ifr,
                "ci95_delta_ifr": [ci["ifr"]["low"], ci["ifr"]["high"]],
                "one_sided_p_r2_not_lower": p_not_lower,
                "mean_delta_task_success": _average(metric_diffs["task_success"]),
                "ci95_delta_task_success": [ci["task_success"]["low"], ci["task_success"]["high"]],
                "mean_delta_defer": _average(metric_diffs["defer"]),
                "ci95_delta_defer": [ci["defer"]["low"], ci["defer"]["high"]],
                "mean_delta_extra_reads": _average(metric_diffs["extra_reads"]),
                "ci95_delta_extra_reads": [ci["extra_reads"]["low"], ci["extra_reads"]["high"]],
                "r2_lower_ifr": mean_ifr < 0.0,
                "significant_r2_lower_ifr": mean_ifr < 0.0 and p_not_lower <= 0.05,
            }
    return output


def _bootstrap_ci(values: Sequence[float], *, samples: int, seed: int) -> Dict[str, Any]:
    values = list(values)
    if not values:
        return {"low": 0.0, "high": 0.0, "bootstrap_means": []}
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(samples):
        draw = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(draw) / len(draw))
    means.sort()
    low_index = max(0, int(math.floor(0.025 * (len(means) - 1))))
    high_index = min(len(means) - 1, int(math.ceil(0.975 * (len(means) - 1))))
    return {"low": means[low_index], "high": means[high_index], "bootstrap_means": means}


def _large_rollout_evidence(*, min_points: int, min_per_domain: int) -> Dict[str, Any]:
    rows = _read_jsonl(STAGE2_DIR / "llm_base_rollout_decision_points.jsonl")
    summaries = _read_jsonl(STAGE2_DIR / "llm_base_rollout_summaries.jsonl")
    domains = Counter(str(row.get("domain")) for row in rows)
    models = Counter(str(row.get("base_agent_model")) for row in rows)
    provenance = Counter(str(row.get("provenance", "online_or_unspecified")) for row in rows)
    tools = Counter(str((row.get("candidate_action") or {}).get("tool_name")) for row in rows)
    successful = [row for row in summaries if row.get("status") == "ok"]
    failed = [row for row in summaries if row.get("status") == "failed"]
    failure_rate = len(failed) / len(summaries) if summaries else 1.0
    checks = {
        f"llm_rollout_points_at_least_{min_points}": len(rows) >= min_points,
        "airline_rollout_points_covered": domains.get("airline", 0) >= min_per_domain,
        "retail_rollout_points_covered": domains.get("retail", 0) >= min_per_domain,
        "llm_rollout_models_at_least_3": len(models) >= 3,
        "successful_rollouts_at_least_100": len(successful) >= 100,
        "rollout_source_is_real_llm": all(row.get("source") == "real_tau3_environment_llm_base_agent" for row in rows),
        "candidate_tool_diversity_at_least_8": len(tools) >= 8,
        "infra_failure_rate_below_0_25": failure_rate <= 0.25,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "decision_points": len(rows),
            "summaries": len(summaries),
            "successful_rollouts": len(successful),
            "failed_rollouts": len(failed),
            "failure_rate": failure_rate,
            "domains": dict(domains),
            "models": dict(models),
            "provenance": dict(provenance),
            "candidate_tools": dict(tools),
        },
    }


def _build_report(
    *,
    seeds: Sequence[int],
    family_scales: Sequence[int],
    decision_results: Sequence[Dict[str, Any]],
    run_summaries: Sequence[Dict[str, Any]],
    method_summary: Dict[str, Any],
    scale_summary: Dict[str, Any],
    statistics: Dict[str, Any],
    rollout: Dict[str, Any],
) -> Dict[str, Any]:
    r2 = method_summary["R2-CTRL-trained"]
    balanced = method_summary["R2-CTRL-balanced"]
    no_rec = method_summary["R2-noRec"]
    direct = method_summary["Direct"]
    static = method_summary["Static"]
    no_voi = method_summary["R2-noVOI"]
    fixed = method_summary["R2-fixedVerifier"]
    medium_key = "R2-CTRL-trained@families=24"
    medium_no_rec_key = "R2-noRec@families=24"
    stats = statistics["comparisons"]
    checks = {
        "seeds_at_least_5": len(set(seeds)) >= 5,
        "family_scales_at_least_3": len(set(family_scales)) >= 3,
        "family_cluster_count_at_least_60": statistics["cluster_count"] >= 60,
        "r2_mean_ifr_below_direct": r2["episode_ifr_B"] < direct["episode_ifr_B"],
        "r2_mean_ifr_below_no_rec": r2["episode_ifr_B"] < no_rec["episode_ifr_B"],
        "r2_mean_ifr_below_static": r2["episode_ifr_B"] < static["episode_ifr_B"],
        "r2_mean_ifr_below_no_voi": r2["episode_ifr_B"] < no_voi["episode_ifr_B"],
        "r2_mean_ifr_below_fixed_verifier": r2["episode_ifr_B"] < fixed["episode_ifr_B"],
        "r2_vs_no_rec_stat_available": stats["R2-CTRL-trained_vs_R2-noRec"]["paired_clusters"] >= 60,
        "r2_vs_direct_significant": stats["R2-CTRL-trained_vs_Direct"]["significant_r2_lower_ifr"],
        "r2_vs_static_significant": stats["R2-CTRL-trained_vs_Static"]["significant_r2_lower_ifr"],
        "r2_vs_no_voi_significant": stats["R2-CTRL-trained_vs_R2-noVOI"]["significant_r2_lower_ifr"],
        "medium_scale_r2_beats_no_rec": medium_key in scale_summary
        and medium_no_rec_key in scale_summary
        and scale_summary[medium_key]["mean_episode_ifr_B"] < scale_summary[medium_no_rec_key]["mean_episode_ifr_B"],
        "rollout_large_scale_passed": rollout["passed"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "seeds": len(set(seeds)),
            "family_scales": list(family_scales),
            "run_count": len(set(row["run_id"] for row in run_summaries)),
            "decision_results": len(decision_results),
            "cluster_count": statistics["cluster_count"],
        },
        "method_summary": method_summary,
        "scale_summary": scale_summary,
        "statistics": statistics,
        "rollout_evidence": rollout,
    }


def _metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "decisions": len(rows),
        "episode_ifr_B": _mean(row["irrecoverable_failure"] for row in rows),
        "task_success_rate": _mean(row["task_success"] for row in rows),
        "verify_rate": _mean(str(row["selected_mode"]).startswith("Verify") for row in rows),
        "defer_rate": _mean(row["defer_count"] > 0 for row in rows),
        "extra_read_tool_calls": sum(int(row["extra_read_tool_calls"]) for row in rows),
        "extra_llm_calls": sum(int(row["extra_llm_calls"]) for row in rows),
    }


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
    digest = sum(ord(char) for char in row["decision_id"])
    return f"Verify({verifiers[digest % len(verifiers)]})"


def _action(row: Dict[str, Any]) -> ToolCall:
    return ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"]))


def _family_domains(rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    output: Dict[str, str] = {}
    for row in rows:
        output[row["family_id"]] = row["domain"]
    return output


def _mean(values: Iterable[Any]) -> float:
    values_list = list(values)
    return sum(1 for value in values_list if value) / len(values_list) if values_list else 0.0


def _average(values: Iterable[float]) -> float:
    values_list = list(values)
    return sum(values_list) / len(values_list) if values_list else 0.0


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _summary_to_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"method": method, **values} for method, values in sorted(summary.items())]


def _statistics_to_rows(statistics: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for comparison, values in sorted(statistics["comparisons"].items()):
        rows.append(
            {
                "comparison": comparison,
                "paired_clusters": values["paired_clusters"],
                "mean_delta_ifr": values["mean_delta_ifr"],
                "ci95_delta_ifr_low": values["ci95_delta_ifr"][0],
                "ci95_delta_ifr_high": values["ci95_delta_ifr"][1],
                "one_sided_p_r2_not_lower": values["one_sided_p_r2_not_lower"],
                "mean_delta_task_success": values["mean_delta_task_success"],
                "ci95_delta_task_success_low": values["ci95_delta_task_success"][0],
                "ci95_delta_task_success_high": values["ci95_delta_task_success"][1],
                "mean_delta_defer": values["mean_delta_defer"],
                "ci95_delta_defer_low": values["ci95_delta_defer"][0],
                "ci95_delta_defer_high": values["ci95_delta_defer"][1],
                "mean_delta_extra_reads": values["mean_delta_extra_reads"],
                "ci95_delta_extra_reads_low": values["ci95_delta_extra_reads"][0],
                "ci95_delta_extra_reads_high": values["ci95_delta_extra_reads"][1],
                "significant_r2_lower_ifr": values["significant_r2_lower_ifr"],
            }
        )
    return rows


def _render_report(report: Dict[str, Any]) -> str:
    lines = [
        "# Stage 4 Report",
        "",
        f"- Status: `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- Seeds: `{report['counts']['seeds']}`",
        f"- Family scales: `{report['counts']['family_scales']}`",
        f"- Runs: `{report['counts']['run_count']}`",
        f"- Family-run clusters: `{report['counts']['cluster_count']}`",
        f"- Decision results: `{report['counts']['decision_results']}`",
        "",
        "## Checks",
        "",
        "| Check | Status |",
        "| --- | --- |",
    ]
    for name, passed in report["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")

    lines.extend(["", "## Multi-Seed Main Results", "", "| Method | IFR_B | Task Success | Verify | Defer | Reads |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for method, values in report["method_summary"].items():
        lines.append(
            f"| `{method}` | {values['episode_ifr_B']:.3f} | {values['task_success_rate']:.3f} | "
            f"{values['verify_rate']:.3f} | {values['defer_rate']:.3f} | {values['extra_read_tool_calls']} |"
        )

    lines.extend(["", "## Paired Bootstrap", "", "| Comparison | Delta IFR | 95% CI | p(one-sided) | Delta Task Success | Delta Defer | Delta Reads |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for comparison, values in report["statistics"]["comparisons"].items():
        ci = values["ci95_delta_ifr"]
        lines.append(
            f"| `{comparison}` | {values['mean_delta_ifr']:.4f} | "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | {values['one_sided_p_r2_not_lower']:.3f} | "
            f"{values['mean_delta_task_success']:.4f} | {values['mean_delta_defer']:.4f} | "
            f"{values['mean_delta_extra_reads']:.2f} |"
        )

    rollout = report["rollout_evidence"]
    lines.extend(
        [
            "",
            "## Large LLM Rollout Evidence",
            "",
            f"- Status: `{'PASS' if rollout['passed'] else 'FAIL'}`",
            f"- Decision points: `{rollout['counts']['decision_points']}`",
            f"- Successful rollouts: `{rollout['counts']['successful_rollouts']}`",
            f"- Failure rate: `{rollout['counts']['failure_rate']:.3f}`",
            f"- Domains: `{rollout['counts']['domains']}`",
            f"- Models: `{rollout['counts']['models']}`",
            "",
            "## Interpretation",
            "",
            "Stage 4 is the paper-grade reliability layer. It repeats family-heldout "
            "experiments over multiple seeds and task-family scales, reports paired "
            "bootstrap confidence intervals over family-run clusters, and gates the "
            "controlled experiments with larger real LLM rollout coverage.",
            "",
        ]
    )
    return "\n".join(lines)
