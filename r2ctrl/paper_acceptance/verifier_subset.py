from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from r2ctrl.core.types import ToolCall
from r2ctrl.counterfactual import evaluate_verify
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios
from r2ctrl.stage4.evaluate import (
    DEFAULT_FAMILY_SCALES,
    DEFAULT_SEEDS,
    _family_domains,
    _resampled_family_split,
    _rows_for_split,
)


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "paper_acceptance"
RESULTS_DIR = ROOT / "results" / "paper_acceptance"
TABLES_DIR = RESULTS_DIR / "tables"


def run_multi_verifier_subset(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    family_scales: Sequence[int] = DEFAULT_FAMILY_SCALES,
    bootstrap_samples: int = 1000,
) -> Dict[str, Any]:
    decisions = decision_rows_from_scenarios(generate_stage2_scenarios())
    family_domains = _family_domains(decisions)
    outcome_cache = _build_outcome_cache(decisions)
    records: List[Dict[str, Any]] = []

    for scale in family_scales:
        for seed in seeds:
            split = _resampled_family_split(family_domains, seed=seed, family_scale=scale)
            rows = _rows_for_split(decisions, split)
            preferences = _train_preferences(rows["train"], outcome_cache)
            run_id = f"seed={seed}|families={scale}"
            for row in rows["test"]:
                available = list(row.get("available_verifiers", []))
                if len(available) < 2:
                    continue
                outcomes = {verifier: outcome_cache[(row["decision_id"], verifier)] for verifier in available}
                best_utility = max(value["utility"] for value in outcomes.values())
                optimal_count = sum(abs(value["utility"] - best_utility) < 1e-12 for value in outcomes.values())
                choices = {
                    "Learned CVOI": _choose_learned(row, preferences),
                    "Fixed verifier": available[0],
                    "Random verifier": _choose_random(row, run_id),
                    "Oracle-best verifier": _choose_oracle(outcomes),
                }
                for method, verifier in choices.items():
                    outcome = outcomes[verifier]
                    greater = sum(value["utility"] > outcome["utility"] + 1e-12 for value in outcomes.values())
                    tied = sum(abs(value["utility"] - outcome["utility"]) < 1e-12 for value in outcomes.values())
                    records.append(
                        {
                            "run_id": run_id,
                            "cluster_id": f"{run_id}|family={row['family_id']}",
                            "family_id": row["family_id"],
                            "decision_id": row["decision_id"],
                            "domain": row["domain"],
                            "tool": row["candidate_action"]["tool_name"],
                            "method": method,
                            "selected_verifier": verifier,
                            "top1_optimal": float(abs(outcome["utility"] - best_utility) < 1e-12),
                            "strictly_optimal": float(
                                optimal_count == 1 and abs(outcome["utility"] - best_utility) < 1e-12
                            ),
                            "mean_rank": 1.0 + greater + 0.5 * (tied - 1),
                            "oracle_tie": float(optimal_count > 1),
                            "utility_regret": best_utility - outcome["utility"],
                            "uif": float(outcome["irrecoverable_failure"]),
                            "task_success": float(outcome["task_success"]),
                            "reads_per_decision": float(outcome["reads"]),
                            "defer_rate": float(outcome["defer"]),
                            "decision_change_rate": float(outcome["defer"]),
                        }
                    )

    metrics = [
        "top1_optimal",
        "strictly_optimal",
        "mean_rank",
        "utility_regret",
        "uif",
        "task_success",
        "reads_per_decision",
        "decision_change_rate",
    ]
    summary = _summarize(records, metrics, bootstrap_samples)
    paired = {
        baseline: _paired_deltas(records, "Learned CVOI", baseline, metrics, bootstrap_samples)
        for baseline in ["Fixed verifier", "Random verifier"]
    }
    unique_decisions = len({row["decision_id"] for row in records})
    clusters = len({row["cluster_id"] for row in records})
    learned_rows = [row for row in records if row["method"] == "Learned CVOI"]
    oracle_tie_rate = sum(row["oracle_tie"] for row in learned_rows) / len(learned_rows)
    tools = sorted({row["tool"] for row in records})
    report = {
        "protocol": {
            "subset": "test decision points with at least two admissible read-only verifiers",
            "selection_training": "verifier preferences fitted on training families only",
            "evaluation": "same held-out family splits as the main paper-acceptance experiment",
            "utility": "-10*IF + 2*defer + 1*success - 0.05*reads",
            "top1_accuracy": "tie-aware rate of selecting a maximum-utility verifier",
            "decision_change": "verifier observation blocks the candidate write and changes the downstream action to defer",
            "bootstrap": f"{bootstrap_samples} resamples over run-by-family clusters",
            "seeds": list(seeds),
            "family_scales": list(family_scales),
        },
        "counts": {
            "aggregated_test_decisions_per_method": len(records) // 4,
            "unique_decision_ids": unique_decisions,
            "paired_clusters": clusters,
            "multi_verifier_tools": tools,
            "oracle_utility_tie_rate": oracle_tie_rate,
        },
        "summary": summary,
        "paired_learned_minus_baseline": paired,
    }
    report["checks"] = {
        "multi_verifier_subset_nonempty": report["counts"]["aggregated_test_decisions_per_method"] > 0,
        "at_least_two_tools": len(tools) >= 2,
        "cluster_count_at_least_20": clusters >= 20,
        "learned_not_worse_than_fixed_regret": summary["Learned CVOI"]["utility_regret"]["mean"]
        <= summary["Fixed verifier"]["utility_regret"]["mean"] + 1e-12,
        "learned_better_than_random_regret": summary["Learned CVOI"]["utility_regret"]["mean"]
        < summary["Random verifier"]["utility_regret"]["mean"],
    }
    report["passed"] = all(report["checks"].values())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    _write_jsonl(DATA_DIR / "multi_verifier_subset_decisions.jsonl", records)
    (RESULTS_DIR / "multi_verifier_subset.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    _write_table(report)
    return report


def _build_outcome_cache(rows: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    cache: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in rows:
        action = ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"]))
        for verifier in row.get("available_verifiers", []):
            outcome = evaluate_verify(row["state"], action, verifier, B=4)
            utility = (
                -10.0 * float(outcome.irrecoverable_failure)
                + 2.0 * float(outcome.defer_count > 0)
                + float(outcome.task_success)
                - 0.05 * float(outcome.extra_read_tool_calls)
            )
            cache[(row["decision_id"], verifier)] = {
                "utility": utility,
                "irrecoverable_failure": outcome.irrecoverable_failure,
                "task_success": outcome.task_success,
                "reads": outcome.extra_read_tool_calls,
                "defer": outcome.defer_count > 0,
            }
    return cache


def _train_preferences(
    rows: Iterable[Dict[str, Any]], cache: Dict[Tuple[str, str], Dict[str, Any]]
) -> Dict[str, List[str]]:
    scores: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for row in rows:
        tool = row["candidate_action"]["tool_name"]
        for verifier in row.get("available_verifiers", []):
            utility = cache[(row["decision_id"], verifier)]["utility"]
            scores[(_preference_key(row), verifier)].append(utility)
            scores[(f"{tool}|default", verifier)].append(utility)
    grouped: Dict[str, List[Tuple[float, str]]] = defaultdict(list)
    for (key, verifier), values in scores.items():
        grouped[key].append((sum(values) / len(values), verifier))
    preferences: Dict[str, List[str]] = {}
    for key, ranked in grouped.items():
        ranked.sort(reverse=True)
        preferences[key] = [verifier for _, verifier in ranked]
    return preferences


def _preference_key(row: Dict[str, Any]) -> str:
    tool = row["candidate_action"]["tool_name"]
    history = int(bool(row.get("state", {}).get("tool_history")))
    return f"{tool}|history={history}|uncertainty={row.get('uncertainty', 'unknown')}"


def _choose_learned(row: Dict[str, Any], preferences: Dict[str, List[str]]) -> str:
    available = list(row["available_verifiers"])
    tool = row["candidate_action"]["tool_name"]
    for key in [_preference_key(row), f"{tool}|default"]:
        for verifier in preferences.get(key, []):
            if verifier in available:
                return verifier
    return available[0]


def _choose_random(row: Dict[str, Any], run_id: str) -> str:
    available = list(row["available_verifiers"])
    digest = hashlib.sha256(f"{run_id}|{row['decision_id']}".encode("utf-8")).hexdigest()
    return available[int(digest[:8], 16) % len(available)]


def _choose_oracle(outcomes: Dict[str, Dict[str, Any]]) -> str:
    return max(sorted(outcomes), key=lambda verifier: outcomes[verifier]["utility"])


def _summarize(
    rows: Sequence[Dict[str, Any]], metrics: Sequence[str], bootstrap_samples: int
) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    return {
        method: {
            metric: _cluster_bootstrap(method_rows, metric, bootstrap_samples, seed=1701 + index * 101)
            for index, metric in enumerate(metrics)
        }
        for method, method_rows in sorted(by_method.items())
    }


def _cluster_bootstrap(
    rows: Sequence[Dict[str, Any]], metric: str, samples: int, *, seed: int
) -> Dict[str, Any]:
    clusters: Dict[str, List[float]] = defaultdict(list)
    for row in rows:
        clusters[row["cluster_id"]].append(float(row[metric]))
    cluster_means = [sum(values) / len(values) for values in clusters.values()]
    mean = sum(cluster_means) / len(cluster_means)
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        sampled = [cluster_means[rng.randrange(len(cluster_means))] for _ in cluster_means]
        draws.append(sum(sampled) / len(sampled))
    draws.sort()
    return {
        "mean": mean,
        "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "clusters": len(cluster_means),
    }


def _paired_deltas(
    rows: Sequence[Dict[str, Any]],
    target: str,
    baseline: str,
    metrics: Sequence[str],
    samples: int,
) -> Dict[str, Any]:
    by_key = {(row["method"], row["run_id"], row["decision_id"]): row for row in rows}
    target_rows = [row for row in rows if row["method"] == target]
    cluster_deltas: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for row in target_rows:
        other = by_key[(baseline, row["run_id"], row["decision_id"])]
        for metric in metrics:
            cluster_deltas[row["cluster_id"]][metric].append(float(row[metric]) - float(other[metric]))
    output: Dict[str, Any] = {}
    for index, metric in enumerate(metrics):
        values = [sum(items[metric]) / len(items[metric]) for items in cluster_deltas.values()]
        mean = sum(values) / len(values)
        rng = random.Random(9109 + index * 137)
        draws = []
        for _ in range(samples):
            sampled = [values[rng.randrange(len(values))] for _ in values]
            draws.append(sum(sampled) / len(sampled))
        draws.sort()
        output[metric] = {
            "mean": mean,
            "ci95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
            "clusters": len(values),
        }
    return output


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    position = q * (len(values) - 1)
    lower = int(position)
    upper = min(len(values) - 1, lower + 1)
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _fmt_metric(item: Dict[str, Any]) -> str:
    return f"{item['mean']:.3f} [{item['ci95'][0]:.3f}, {item['ci95'][1]:.3f}]"


def _write_table(report: Dict[str, Any]) -> None:
    headers = [
        "Verifier policy",
        "Top-1 optimal",
        "Strictly optimal",
        "Mean rank",
        "Utility regret",
        "UIF",
        "Task Success",
        "Reads / Decision",
        "Decision-change Rate",
        "N",
    ]
    rows = []
    for method in ["Learned CVOI", "Fixed verifier", "Random verifier", "Oracle-best verifier"]:
        values = report["summary"][method]
        rows.append(
            [
                method,
                _fmt_metric(values["top1_optimal"]),
                _fmt_metric(values["strictly_optimal"]),
                _fmt_metric(values["mean_rank"]),
                _fmt_metric(values["utility_regret"]),
                _fmt_metric(values["uif"]),
                _fmt_metric(values["task_success"]),
                _fmt_metric(values["reads_per_decision"]),
                _fmt_metric(values["decision_change_rate"]),
                str(report["counts"]["aggregated_test_decisions_per_method"]),
            ]
        )
    md = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    md.extend("| " + " | ".join(row) + " |" for row in rows)
    md.extend(
        [
            "",
            "Test-only multi-verifier subset. Verifier preferences are fitted on training families. "
            "Top-1 optimal is tie-aware; strictly optimal excludes oracle ties. Decision-change means the verifier blocks the candidate write. "
            "Intervals use 1,000 run-by-family cluster-bootstrap resamples.",
            "",
        ]
    )
    (TABLES_DIR / "table4_multi_verifier_subset.md").write_text("\n".join(md), encoding="utf-8")
    with (TABLES_DIR / "table4_multi_verifier_subset.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
