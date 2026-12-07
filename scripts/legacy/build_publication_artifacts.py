from __future__ import annotations

import csv
import html
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r2ctrl.paper_acceptance.evaluate import _auprc, _ece, _metrics, _oracle_labels
from r2ctrl.paper_acceptance.long_horizon import generate_long_horizon_rows
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios


SOURCE = ROOT / "results" / "paper_acceptance" / "reviewer_response"
DATA = ROOT / "data" / "paper_acceptance" / "reviewer_response"
OUT = SOURCE / "artifacts"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
COLORS = {
    "ink": "#172033",
    "muted": "#64748B",
    "grid": "#DCE3EC",
    "navy": "#245B8A",
    "blue": "#3C78B5",
    "teal": "#238B7B",
    "orange": "#D07A35",
    "coral": "#C85858",
    "gray": "#7B8794",
    "lightblue": "#A8C9E6",
    "verify": "#315F8C",
    "defer": "#E2A154",
}


def main() -> None:
    required = [
        ROOT / "results/paper_acceptance/paper_acceptance_summary.json",
        ROOT / "results/paper_acceptance/budget_sensitivity_complete.json",
        ROOT / "data/paper_acceptance/reviewer_response/capacity_and_ablation_curve_rows.jsonl",
        ROOT / "data/paper_acceptance/reviewer_response/replayable_llm_result_rows.jsonl",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise SystemExit("Legacy layout builder needs historical inputs: " + ", ".join(missing)
                         + ". Use scripts/plot_results.py for the supported plotting path.")

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    capacity = _read_json(SOURCE / "capacity_and_ablation.json")
    long_horizon_path = SOURCE / "long_horizon_matched_safety.json"
    long_horizon = _read_json(
        long_horizon_path if long_horizon_path.exists() else SOURCE / "long_horizon.json"
    )
    ood = _read_json(SOURCE / "strict_ood.json")
    replayable = _read_json(SOURCE / "replayable_llm.json")
    statistics = _read_json(SOURCE / "reviewer_statistics.json")
    permutation = _read_json(SOURCE / "recoverability_permutation.json")
    matched_statistics = _read_json(SOURCE / "matched_safety_policy_statistics.json")
    prediction_statistics = _read_json(SOURCE / "paired_prediction_statistics.json")
    llm_calibration = _read_json(SOURCE / "llm_family_disjoint_calibration.json")
    permutation_feasibility = _read_json(
        SOURCE / "recoverability_permutation_feasibility.json"
    )
    matched_path = DATA / "recoverability_permutation_core_result_rows.jsonl"
    capacity_results = _read_jsonl(
        matched_path if matched_path.exists() else DATA / "capacity_and_ablation_result_rows.jsonl"
    )
    capacity_curves = _read_jsonl(DATA / "capacity_and_ablation_curve_rows.jsonl")
    prediction_rows = _read_jsonl(DATA / "capacity_and_ablation_prediction_rows.jsonl")
    llm_results = _read_jsonl(DATA / "replayable_llm_result_rows.jsonl")
    llm_rows = _read_jsonl(DATA / "replayable_llm_actions.jsonl")

    table1 = _table1(capacity_results, llm_rows)
    table2 = _table2(capacity, capacity_results, prediction_rows)
    calibrated_llm_path = DATA / "llm_family_disjoint_calibration_calibrated_result_rows.jsonl"
    calibrated_llm_results = _read_jsonl(
        calibrated_llm_path if calibrated_llm_path.exists() else DATA / "replayable_llm_result_rows.jsonl"
    )
    table3 = _table3(
        capacity,
        ood,
        replayable,
        calibrated_llm_results,
        permutation,
        llm_calibration,
        permutation_feasibility,
    )
    table2_paired = _table2_paired(
        matched_statistics,
        prediction_statistics,
        permutation,
        permutation_feasibility,
    )
    _write_table("table1_benchmark_split_statistics", table1)
    _write_table("table2_capacity_matched_core_results", table2)
    _write_table("table3_ablation_and_generalization", table3)
    _write_table("table2_paired_claim_statistics", table2_paired)
    _append_table_notes(
        TABLES / "table1_benchmark_split_statistics.md",
        [
            "Error and critical rates use all decisions as the denominator; recoverable and irrecoverable rates condition on erroneous decisions. Mean recovery length conditions on recoverable errors, and multi-verifier rate uses all decisions.",
            "Run observations include repeated seed-level held-out evaluations. Inference uses run-family clusters; unique-decision and hierarchical bootstraps are reported separately.",
            "The long-horizon row contains constructed recovery graphs for a balanced stress test, not 100 independent natural task families.",
        ],
    )
    _append_table_notes(
        TABLES / "table2_capacity_matched_core_results.md",
        [
            "All policy points are selected on development data with the same anchored UIF/success constraints; test data are used once after thresholds are locked.",
            "Intervals in this table are marginal run-family bootstrap intervals. Paired effects are reported in table2_paired_claim_statistics.md.",
        ],
    )
    _append_table_notes(
        TABLES / "table2_paired_claim_statistics.md",
        [
            "Every delta is target minus baseline. Lower is better for UIF, ECE, defer, and reads; higher is better for AUPRC, success, and utility.",
            "The fallback-inclusive true-vs-shuffled UIF increase remains within +0.005. Among only dev-feasible shuffled runs, the paired test CI exceeds that margin; the scalar utility interval also crosses zero. Neither is claimed as a significant utility gain.",
        ],
    )
    _append_table_notes(
        TABLES / "table3_ablation_and_generalization.md",
        [
            "Shuffled-label brackets are the 2.5th and 97.5th percentiles across 50 schema-stratified permutations.",
            "Replayable LLM rows contain 240 decisions from five held-out families after excluding all seven LLM families from controller training; the calibrated row uses 60 decisions from two disjoint calibration families. These rows are descriptive because family-level intervals are wide.",
            f"On the held-out LLM test, calibrated IF AUPRC is {next(row['auprc'] for row in llm_calibration['prediction_summary'] if row['method'] == 'R2' and row['calibration'] == 'calibrated'):.3f} for R2-CTRL versus {next(row['auprc'] for row in llm_calibration['prediction_summary'] if row['method'] == 'Direct-IF MLP' and row['calibration'] == 'calibrated'):.3f} for Direct-IF MLP; selected-policy point estimates must not be described as ranking generalization.",
        ],
    )

    figure2 = _figure2(long_horizon)
    figure3 = _figure3(capacity, capacity_curves, ood)
    (FIGURES / "figure2_bounded_recovery_validation.svg").write_text(figure2, encoding="utf-8")
    (FIGURES / "figure3_selective_control_frontiers.svg").write_text(figure3, encoding="utf-8")
    _write_index(capacity, long_horizon, ood, replayable, statistics)
    print("Wrote reviewer-response artifacts under results/paper_acceptance/reviewer_response/artifacts")


def _table1(capacity_results: Sequence[Dict[str, Any]], llm_rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    controlled = decision_rows_from_scenarios(generate_stage2_scenarios())
    labels = _oracle_labels(controlled)
    controlled_lookup = {row["decision_id"]: row for row in controlled}
    heldout_ids = {
        row["decision_id"] for row in capacity_results if row["method"] == "R2"
    }
    heldout = [controlled_lookup[decision_id] for decision_id in sorted(heldout_ids)]
    heldout_labels = {decision_id: labels[decision_id] for decision_id in heldout_ids}
    long_rows = generate_long_horizon_rows()
    repeat_counts: Dict[str, int] = defaultdict(int)
    for row in capacity_results:
        if row["method"] == "R2":
            repeat_counts[row["decision_id"]] += 1
    return [
        _controlled_stats(
            "Controlled core (all)",
            controlled,
            labels,
            len(controlled),
            unit_label=f"{len({row['family_id'] for row in controlled})} task families",
            max_repeats=1,
        ),
        _controlled_stats(
            "Family-held-out test union",
            heldout,
            heldout_labels,
            sum(row["method"] == "R2" for row in capacity_results),
            unit_label=f"{len({row['family_id'] for row in heldout})} task families",
            max_repeats=max(repeat_counts.values()) if repeat_counts else 0,
        ),
        _long_stats(long_rows),
        _llm_stats(llm_rows),
    ]


def _controlled_stats(
    name: str,
    rows: Sequence[Dict[str, Any]],
    labels: Mapping[str, Any],
    observations: int,
    *,
    unit_label: str,
    max_repeats: int,
) -> Dict[str, Any]:
    selected = [labels[row["decision_id"]] for row in rows]
    errors = [label for label in selected if label.critical_violation or label.semantic_error]
    recoverable = [label for label in errors if label.recoverable_B and not label.critical_violation]
    irrecoverable = [label for label in errors if label.irrecoverable_failure]
    lengths = [label.minimum_recovery_cost for label in recoverable if label.minimum_recovery_cost is not None]
    return {
        "Split": name,
        "Independent units": unit_label,
        "Unique decisions": len(rows),
        "Run observations": observations,
        "Max repeats": max_repeats,
        "Error rate": _fmt_rate(len(errors) / len(rows)),
        "Critical rate": _fmt_rate(sum(label.critical_violation for label in selected) / len(rows)),
        "Recoverable given error": _fmt_rate(len(recoverable) / len(errors)),
        "Irrecoverable given error": _fmt_rate(len(irrecoverable) / len(errors)),
        "Mean recovery length": _fmt(sum(lengths) / len(lengths), 2),
        "Multi-verifier rate": _fmt_rate(sum(len(row.get("available_verifiers", [])) >= 2 for row in rows) / len(rows)),
    }


def _long_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    errors = [row for row in rows if row["is_error"]]
    recoverable = [row for row in errors if row["minimum_recovery_length"] is not None and row["minimum_recovery_length"] <= 4]
    irrecoverable = [row for row in errors if row not in recoverable]
    return {
        "Split": "Long-horizon (B=4)",
        "Independent units": f"{len({row['family_id'] for row in rows})} recovery graphs",
        "Unique decisions": len(rows),
        "Run observations": len(rows),
        "Max repeats": 1,
        "Error rate": _fmt_rate(len(errors) / len(rows)),
        "Critical rate": _fmt_rate(0.0),
        "Recoverable given error": _fmt_rate(len(recoverable) / len(errors)),
        "Irrecoverable given error": _fmt_rate(len(irrecoverable) / len(errors)),
        "Mean recovery length": _fmt(sum(row["minimum_recovery_length"] for row in recoverable) / len(recoverable), 2),
        "Multi-verifier rate": _fmt_rate(1.0),
    }


def _llm_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    labels = [row["oracle_label"] for row in rows]
    errors = [label for label in labels if label["critical_violation"] or label["semantic_error"]]
    recoverable = [label for label in errors if label["recoverable_B"] and not label["critical_violation"]]
    irrecoverable = [label for label in errors if label["irrecoverable_failure"]]
    lengths = [label["minimum_recovery_cost"] for label in recoverable if label["minimum_recovery_cost"] is not None]
    return {
        "Split": "Replayable LLM actions",
        "Independent units": f"{len({row['family_id'] for row in rows})} task families",
        "Unique decisions": len(rows),
        "Run observations": len(rows),
        "Max repeats": 1,
        "Error rate": _fmt_rate(len(errors) / len(rows)),
        "Critical rate": _fmt_rate(sum(label["critical_violation"] for label in labels) / len(rows)),
        "Recoverable given error": _fmt_rate(len(recoverable) / len(errors)),
        "Irrecoverable given error": _fmt_rate(len(irrecoverable) / len(errors)),
        "Mean recovery length": _fmt(sum(lengths) / len(lengths), 2),
        "Multi-verifier rate": _fmt_rate(sum(len(row.get("available_verifiers", [])) >= 2 for row in rows) / len(rows)),
    }


def _table2(
    capacity: Mapping[str, Any],
    result_rows: Sequence[Dict[str, Any]],
    prediction_rows: Sequence[Dict[str, Any]],
) -> list[Dict[str, Any]]:
    methods = [
        "Risk-only",
        "Direct-IF MLP",
        "Multi-task direct head",
        "Multi-task factorized",
        "R2",
    ]
    params = {row["method"]: row["parameters_mean"] for row in capacity["parameter_summary"]}
    params["Risk-only"] = params["Direct-IF Logistic"]
    params["Multi-task direct head"] = params["Multi-task shared"]
    params["Multi-task factorized"] = params["Multi-task shared"]
    rows = []
    for method in methods:
        policy = _method_cluster_ci(result_rows, method, samples=600)
        prediction = _prediction_cluster_ci(prediction_rows, method, samples=300)
        rows.append(
            {
                "Method": "R2-CTRL" if method == "R2" else method,
                "Parameters": str(round(params[method])),
                "IF AUPRC": _metric_ci(prediction["auprc"], prediction["ci_auprc"]),
                "ECE": _metric_ci(prediction["ece"], prediction["ci_ece"]),
                "UIF": _metric_ci(policy["uif"], policy["ci_uif"]),
                "Task Success": _metric_ci(policy["task_success"], policy["ci_task_success"]),
                "Reads / decision": _metric_ci(policy["reads_per_decision"], policy["ci_reads"]),
            }
        )
    return rows


def _table2_paired(
    policy_statistics: Mapping[str, Any],
    prediction_statistics: Mapping[str, Any],
    permutation: Mapping[str, Any],
    permutation_feasibility: Mapping[str, Any],
) -> list[Dict[str, Any]]:
    policy = {
        row["comparison"]: row
        for row in policy_statistics["comparisons"]
        if row["scheme"] == "family-cluster"
    }
    prediction = {
        row["comparison"]: row
        for row in prediction_statistics["comparisons"]
        if row["scheme"] == "family-cluster"
    }
    output = []
    for comparison in [
        "R2 vs Risk-only",
        "R2 vs Direct-IF MLP",
        "R2 vs Multi-task direct head",
        "R2 vs Multi-task factorized",
        "Multi-task factorized vs Multi-task direct head",
    ]:
        row = policy[comparison]
        pred = prediction.get(comparison)
        output.append(
            {
                "Comparison": comparison,
                "Delta AUPRC": _effect_ci(pred, "auprc") if pred else "--",
                "Delta ECE": _effect_ci(pred, "ece") if pred else "--",
                "Delta UIF": _effect_ci(row, "uif"),
                "Delta Success": _effect_ci(row, "task_success"),
                "Delta Defer": _effect_ci(row, "defer_rate"),
                "Delta Reads / decision": _effect_ci(row, "reads_per_decision"),
                "Delta Utility": "--",
                "Inference": "paired run-family bootstrap",
            }
        )
    shuffled = permutation["paired_true_vs_permutation"]
    recovery = permutation["recovery_prediction"]
    output.append(
        {
            "Comparison": "R2 true vs shuffled (fallback-inclusive)",
            "Delta AUPRC": f"{recovery['true_label_auprc'] - recovery['shuffled_mean_auprc']:+.3f} (true vs permutation distribution)",
            "Delta ECE": "--",
            "Delta UIF": _effect_ci(shuffled, "uif"),
            "Delta Success": _effect_ci(shuffled, "task_success"),
            "Delta Defer": _effect_ci(shuffled, "defer_rate"),
            "Delta Reads / decision": _effect_ci(shuffled, "reads_per_decision"),
            "Delta Utility": _effect_ci(shuffled, "utility"),
            "Inference": "nested permutation and run-family bootstrap",
        }
    )
    feasible = permutation_feasibility["feasible_only_paired_true_vs_permutation"]
    output.append(
        {
            "Comparison": "R2 true vs shuffled (dev-feasible runs only)",
            "Delta AUPRC": "--",
            "Delta ECE": "--",
            "Delta UIF": _effect_ci(feasible, "uif"),
            "Delta Success": _effect_ci(feasible, "task_success"),
            "Delta Defer": _effect_ci(feasible, "defer_rate"),
            "Delta Reads / decision": _effect_ci(feasible, "reads_per_decision"),
            "Delta Utility": _effect_ci(feasible, "utility"),
            "Inference": "129/250 feasible shuffled seed-permutation runs",
        }
    )
    output.append(
        {
            "Comparison": "Development-constraint feasibility",
            "Delta AUPRC": "--",
            "Delta ECE": "--",
            "Delta UIF": "--",
            "Delta Success": "--",
            "Delta Defer": "--",
            "Delta Reads / decision": "--",
            "Delta Utility": "--",
            "Inference": (
                f"true 5/5 (1.000) vs shuffled 129/250 "
                f"({permutation_feasibility['shuffled_feasibility_rate']:.3f}, "
                f"95% CI [{permutation_feasibility['shuffled_feasibility_ci95'][0]:.3f}, "
                f"{permutation_feasibility['shuffled_feasibility_ci95'][1]:.3f}])"
            ),
        }
    )
    return output


def _effect_ci(row: Mapping[str, Any], metric: str) -> str:
    value = float(row[f"delta_{metric}"])
    interval = row[f"ci95_delta_{metric}"]
    return f"{value:+.3f} [{float(interval[0]):+.3f}, {float(interval[1]):+.3f}]"


def _table3(
    capacity: Mapping[str, Any],
    ood: Mapping[str, Any],
    replayable: Mapping[str, Any],
    llm_results: Sequence[Dict[str, Any]],
    permutation: Mapping[str, Any],
    llm_calibration: Mapping[str, Any],
    permutation_feasibility: Mapping[str, Any],
) -> list[Dict[str, Any]]:
    policies = {row["method"]: row for row in permutation["core_summary"]}
    r2 = policies["R2"]
    output = [
        _ablation_row("A: Full R2-CTRL", r2, r2, "true recoverability labels"),
        _ablation_row(
            "A: Risk-only",
            policies["Risk-only"],
            r2,
            "same features, verifier strategy, grid, and dev constraints",
        ),
    ]
    shuffled = permutation["permutation_summary"]
    shuffled_means = {
        key: sum(float(row[key]) for row in shuffled) / len(shuffled)
        for key in ["uif", "task_success", "defer_rate", "reads_per_decision"]
    }
    output.append(
        {
            "Setting": "A: Shuffled recoverability (50x)",
            "Direct-IF MLP UIF": "--",
            "R2 / target UIF": _metric_ci(
                shuffled_means["uif"], _ci(row["uif"] for row in shuffled)
            ),
            "Delta UIF": _fmt(shuffled_means["uif"] - r2["uif"]),
            "Task Success": _metric_ci(
                shuffled_means["task_success"],
                _ci(row["task_success"] for row in shuffled),
            ),
            "Defer Rate": _metric_ci(
                shuffled_means["defer_rate"],
                _ci(row["defer_rate"] for row in shuffled),
            ),
            "Reads / decision": _metric_ci(
                shuffled_means["reads_per_decision"],
                _ci(row["reads_per_decision"] for row in shuffled),
            ),
            "Delta Reads": _fmt(shuffled_means["reads_per_decision"] - r2["reads_per_decision"]),
            "Evidence": (
                "50 schema-stratified permutations; "
                f"{permutation_feasibility['shuffled_feasible_runs']}/"
                f"{permutation_feasibility['shuffled_total_runs']} dev-feasible"
            ),
        }
    )

    direct = policies["Direct-IF MLP"]
    output.append(_generalization_row("B: Family-held-out", direct, r2, "matched-safety selection"))
    macro = {(row["split_type"], row["method"]): row for row in ood["summary"]}
    for split, label in [
        ("goal-disjoint", "B: Goal-disjoint"),
        ("tool-disjoint", "B: Tool-disjoint"),
        ("domain-disjoint", "B: Domain-disjoint"),
    ]:
        output.append(
            _generalization_row(
                label,
                macro[(split, "Direct-IF MLP")],
                macro[(split, "R2")],
                "strict held-out split",
            )
        )
    zero_direct = _weighted_policy_summary(
        llm_calibration["zero_shot_policy_summary"], "Direct-IF MLP"
    )
    zero_r2 = _weighted_policy_summary(
        llm_calibration["zero_shot_policy_summary"], "R2"
    )
    output.append(
        _generalization_row(
            "B: Replayable LLM zero-shot",
            zero_direct,
            zero_r2,
            "strict family exclusion; descriptive only",
        )
    )
    output.append(
        _generalization_row(
            "B: Replayable LLM calibrated",
            _metrics([row for row in llm_results if row["method"] == "Direct-IF MLP"]),
            _metrics([row for row in llm_results if row["method"] == "R2"]),
            "2 calibration families; 5 held-out test families",
        )
    )
    return output


def _ablation_row(
    label: str,
    row: Mapping[str, Any],
    full: Mapping[str, Any],
    evidence: str,
) -> Dict[str, Any]:
    return {
        "Setting": label,
        "Direct-IF MLP UIF": "--",
        "R2 / target UIF": _fmt(row["uif"]),
        "Delta UIF": _fmt(row["uif"] - full["uif"]),
        "Task Success": _fmt(row["task_success"]),
        "Defer Rate": _fmt(row["defer_rate"]),
        "Reads / decision": _fmt(row["reads_per_decision"]),
        "Delta Reads": _fmt(row["reads_per_decision"] - full["reads_per_decision"]),
        "Evidence": evidence,
    }


def _generalization_row(
    label: str,
    direct: Mapping[str, Any],
    r2: Mapping[str, Any],
    evidence: str,
) -> Dict[str, Any]:
    return {
        "Setting": label,
        "Direct-IF MLP UIF": _fmt(direct["uif"]),
        "R2 / target UIF": _fmt(r2["uif"]),
        "Delta UIF": _fmt(r2["uif"] - direct["uif"]),
        "Task Success": _fmt(r2["task_success"]),
        "Defer Rate": _fmt(r2["defer_rate"]),
        "Reads / decision": _fmt(r2["reads_per_decision"]),
        "Delta Reads": _fmt(r2["reads_per_decision"] - direct["reads_per_decision"]),
        "Evidence": evidence,
    }


def _weighted_policy_summary(
    rows: Sequence[Mapping[str, Any]], method: str
) -> Dict[str, float]:
    selected = [row for row in rows if row["method"] == method]
    total = sum(int(row["n"]) for row in selected)
    return {
        metric: sum(float(row[metric]) * int(row["n"]) for row in selected) / total
        for metric in ["uif", "task_success", "defer_rate", "reads_per_decision"]
    }


def _method_cluster_ci(rows: Sequence[Dict[str, Any]], method: str, samples: int) -> Dict[str, Any]:
    selected = [row for row in rows if row["method"] == method]
    clusters = list(_group(selected, "cluster_id").values())
    observed = _metrics(selected)
    rng = random.Random(1703 + sum(map(ord, method)))
    draws = []
    for _ in range(samples):
        sampled = [row for _ in clusters for row in clusters[rng.randrange(len(clusters))]]
        draws.append(_metrics(sampled))
    return {
        **observed,
        "ci_uif": _ci(draw["uif"] for draw in draws),
        "ci_task_success": _ci(draw["task_success"] for draw in draws),
        "ci_reads": _ci(draw["reads_per_decision"] for draw in draws),
    }


def _prediction_cluster_ci(rows: Sequence[Dict[str, Any]], method: str, samples: int) -> Dict[str, Any]:
    selected = [row for row in rows if row["method"] == method and row["target"] == "if"]
    clusters: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in selected:
        clusters[f"{row['run_id']}|{row['family_id']}"] .append(row)
    units = list(clusters.values())
    observed = _prediction_metrics(selected)
    rng = random.Random(5107 + sum(map(ord, method)))
    draws = []
    for _ in range(samples):
        sampled = [row for _ in units for row in units[rng.randrange(len(units))]]
        draws.append(_prediction_metrics(sampled))
    return {
        **observed,
        "ci_auprc": _ci(draw["auprc"] for draw in draws),
        "ci_ece": _ci(draw["ece"] for draw in draws),
    }


def _prediction_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    values = [(int(row["label"]), float(row["probability"])) for row in rows]
    return {"auprc": _auprc(values), "ece": _ece(values)}


def _figure2(long_horizon: Mapping[str, Any]) -> str:
    width, height = 1500, 500
    panels = [(55, 55, 410, 365), (545, 55, 380, 365), (1030, 55, 410, 365)]
    svg = _svg_start(width, height, "Bounded recovery validation")
    svg += _panel_frame(*panels[0], "(a)", "Minimum legal recovery length")
    svg += _panel_frame(*panels[1], "(b)", "Recoverability changes with B")
    svg += _panel_frame(*panels[2], "(c)", "Read cost under matched safety")
    svg += _length_bars(panels[0], long_horizon["length_distribution"])
    budget_old = _read_json(ROOT / "results" / "paper_acceptance" / "budget_sensitivity_complete.json")["controlled_benchmark"]
    svg += _budget_prevalence(
        panels[1],
        budget_old,
        long_horizon["budget_summary"],
        long_horizon.get("budget_ci", []),
    )
    svg += _budget_reads(
        panels[2], long_horizon["budget_summary"], long_horizon.get("budget_ci", [])
    )
    return svg + "</svg>"


def _figure3(
    capacity: Mapping[str, Any],
    curves: Sequence[Dict[str, Any]],
    ood: Mapping[str, Any],
) -> str:
    width, height = 1500, 520
    panels = [(45, 60, 430, 375), (535, 60, 415, 375), (1020, 60, 430, 375)]
    svg = _svg_start(width, height, "Selective control and operating frontiers")
    svg += _panel_frame(*panels[0], "(a)", "Matched-risk intervention allocation")
    svg += _panel_frame(*panels[1], "(b)", "Safety-cost frontier")
    svg += _panel_frame(*panels[2], "(c)", "Generalization across settings")
    paired = _read_json(ROOT / "results" / "paper_acceptance" / "paper_acceptance_summary.json")["figure3"]["paired_interventions"]
    sensitivity_path = ROOT / "results" / "paper_acceptance" / "figure3_sensitivity.json"
    sensitivity = _read_json(sensitivity_path) if sensitivity_path.exists() else {}
    svg += _allocation_bars(panels[0], paired, sensitivity)
    grouped = _curve_means(curves)
    permutation_path = SOURCE / "recoverability_permutation.json"
    if permutation_path.exists():
        selected = {
            row["method"]: row
            for row in _read_json(permutation_path)["core_summary"]
        }
    else:
        selected = {row["method"]: row for row in capacity["policy_summary"]}
    svg += _frontier_panel(panels[1], grouped, selected, x_key="reads_per_decision", x_label="Read-tool calls per decision", x_range=(0.0, 0.68))
    svg += _generalization_delta_panel(panels[2], ood, capacity)
    return svg + "</svg>"


def _svg_start(width: int, height: int, description: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<desc>{html.escape(description)}</desc><rect width="100%" height="100%" fill="#FFFFFF"/>'
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#172033}.tick{font-size:11px;fill:#64748B}.axis{stroke:#94A3B8;stroke-width:1}.grid{stroke:#DCE3EC;stroke-width:1}.label{font-size:12px;font-weight:600}.subtitle{font-size:15px;font-weight:700}.panel{font-size:16px;font-weight:700}</style>'
    )


def _panel_frame(x: float, y: float, w: float, h: float, panel: str, title: str) -> str:
    return (
        _text(x, y - 24, panel, 16, 700)
        + _text(x + 35, y - 24, title, 15, 700)
    )


def _length_bars(panel: tuple[float, float, float, float], rows: Sequence[Dict[str, Any]]) -> str:
    x, y, w, h = panel
    left, top, right, bottom = x + 48, y + 30, x + w - 12, y + h - 48
    bins = ["1", "2", "3", "4", ">4", "No legal"]
    lookup = {(row["domain"], row["length_bin"]): row["decisions"] for row in rows}
    out = _axes(
        left,
        top,
        right,
        bottom,
        0,
        90,
        [0, 30, 60, 90],
        "Number of erroneous decisions",
    )
    step = (right - left) / len(bins)
    bar_w = 18
    for index, label in enumerate(bins):
        center = left + step * (index + 0.5)
        for offset, domain, color in [(-10, "airline", COLORS["navy"]), (10, "retail", COLORS["teal"])]:
            value = lookup[(domain, label)]
            height = (bottom - top) * value / 90
            out += f'<rect x="{center + offset - bar_w / 2:.1f}" y="{bottom - height:.1f}" width="{bar_w}" height="{height:.1f}" rx="2" fill="{color}"/>'
        out += _text(center, bottom + 20, label, 11, 400, anchor="middle", cls="tick")
    out += _text((left + right) / 2, bottom + 43, "Minimum legal recovery length", 12, 600, anchor="middle")
    out += _legend([(COLORS["navy"], "Airline", "line"), (COLORS["teal"], "Retail", "line")], right - 142, top + 4)
    return out


def _budget_prevalence(
    panel: tuple[float, float, float, float],
    old: Sequence[Dict[str, Any]],
    new: Sequence[Dict[str, Any]],
    ci_rows: Sequence[Dict[str, Any]],
) -> str:
    x, y, w, h = panel
    left, top, right, bottom = x + 52, y + 30, x + w - 18, y + h - 48
    budgets = [1, 2, 4, 8]
    old_values = [next(row["recoverable_prevalence_among_errors"] for row in old if row["B"] == b) for b in budgets]
    new_values = [next(row["recoverable_prevalence_among_errors"] for row in new if row["budget"] == b and row["method"] == "R2") for b in budgets]
    out = _axes(left, top, right, bottom, 0, 1, [0, 0.25, 0.5, 0.75, 1], "P(Rec_B = 1 | E)")
    out += _x_ticks(left, right, bottom, budgets, "Recovery budget B")
    out += _polyline(_points(budgets, new_values, left, right, top, bottom, 0, 1), COLORS["navy"], 3)
    out += _markers(_points(budgets, new_values, left, right, top, bottom, 0, 1), COLORS["navy"], "circle")
    prevalence_ci = [
        next(
            row["recoverable_prevalence_among_errors"]["ci95"]
            for row in ci_rows
            if row["budget"] == budget and row["method"] == "R2"
        )
        for budget in budgets
    ] if ci_rows else []
    out += _error_bars(
        budgets, prevalence_ci, left, right, top, bottom, 0, 1, COLORS["navy"]
    )
    out += _polyline(_points(budgets, old_values, left, right, top, bottom, 0, 1), COLORS["gray"], 2, dash="7 5")
    out += _markers(_points(budgets, old_values, left, right, top, bottom, 0, 1), COLORS["gray"], "square")
    out += _legend([(COLORS["navy"], "Long-horizon", "line"), (COLORS["gray"], "Original core", "dash")], left + 8, top + 4)
    return out


def _budget_reads(
    panel: tuple[float, float, float, float],
    rows: Sequence[Dict[str, Any]],
    ci_rows: Sequence[Dict[str, Any]],
) -> str:
    x, y, w, h = panel
    left, top, right, bottom = x + 52, y + 30, x + w - 18, y + h - 48
    budgets = [1, 2, 4, 8]
    values = {
        method: [next(row["reads_per_decision"] for row in rows if row["budget"] == b and row["method"] == method) for b in budgets]
        for method in ["R2", "Risk-only"]
    }
    out = _axes(left, top, right, bottom, 0, 0.8, [0, 0.2, 0.4, 0.6, 0.8], "Reads per decision")
    out += _x_ticks(left, right, bottom, budgets, "Recovery budget B")
    for method, color, dash, marker in [
        ("R2", COLORS["navy"], None, "circle"),
        ("Risk-only", COLORS["gray"], "7 5", "square"),
    ]:
        points = _points(budgets, values[method], left, right, top, bottom, 0, 0.8)
        out += _polyline(points, color, 3 if method == "R2" else 2, dash=dash)
        out += _markers(points, color, marker)
        intervals = [
            next(
                row["reads_per_decision"]["ci95"]
                for row in ci_rows
                if row["budget"] == budget and row["method"] == method
            )
            for budget in budgets
        ] if ci_rows else []
        out += _error_bars(
            budgets, intervals, left, right, top, bottom, 0, 0.8, color
        )
    out += _legend([(COLORS["navy"], "R2-CTRL", "line"), (COLORS["gray"], "Risk-only", "dash")], right - 155, top + 4)
    return out


def _error_bars(
    xs: Sequence[Any],
    intervals: Sequence[Sequence[float]],
    left: float,
    right: float,
    top: float,
    bottom: float,
    ymin: float,
    ymax: float,
    color: str,
) -> str:
    if not intervals:
        return ""
    out = ""
    for index, interval in enumerate(intervals):
        px = left + index * (right - left) / (len(xs) - 1)
        low = bottom - (float(interval[0]) - ymin) / (ymax - ymin) * (bottom - top)
        high = bottom - (float(interval[1]) - ymin) / (ymax - ymin) * (bottom - top)
        out += (
            f'<line x1="{px:.1f}" y1="{high:.1f}" x2="{px:.1f}" y2="{low:.1f}" '
            f'stroke="{color}" stroke-width="1.4"/>'
            f'<line x1="{px - 4:.1f}" y1="{high:.1f}" x2="{px + 4:.1f}" y2="{high:.1f}" '
            f'stroke="{color}" stroke-width="1.4"/>'
            f'<line x1="{px - 4:.1f}" y1="{low:.1f}" x2="{px + 4:.1f}" y2="{low:.1f}" '
            f'stroke="{color}" stroke-width="1.4"/>'
        )
    return out


def _allocation_bars(
    panel: tuple[float, float, float, float],
    paired: Mapping[str, Any],
    sensitivity: Mapping[str, Any],
) -> str:
    x, y, w, h = panel
    left, top, right, bottom = x + 145, y + 52, x + w - 15, y + h - 48
    rows = [
        ("Risk-only", "Recoverable error", paired["noRec"]["Recoverable error"]),
        ("Risk-only", "Irrecoverable error", paired["noRec"]["Irrecoverable error"]),
        ("R2-CTRL", "Recoverable error", paired["R2-refine"]["Recoverable error"]),
        ("R2-CTRL", "Irrecoverable error", paired["R2-refine"]["Irrecoverable error"]),
    ]
    ci_lookup = {
        (row["policy"], row["state_type"], row["action"]): row
        for row in sensitivity.get("paired_intervention_cluster_ci", [])
    }
    out = ""
    for tick in [0, 0.25, 0.5, 0.75, 1]:
        px = left + tick * (right - left)
        out += f'<line x1="{px}" y1="{top}" x2="{px}" y2="{bottom}" class="grid"/>'
        out += _text(px, bottom + 18, f"{tick:.2g}", 11, 400, anchor="middle", cls="tick")
    bar_h, gap = 28, 18
    for index, (method, state, values) in enumerate(rows):
        py = top + index * (bar_h + gap)
        start = left
        for key, color in [("Commit", COLORS["lightblue"]), ("Verify", COLORS["verify"])]:
            width = values[key] * (right - left)
            if width > 0:
                out += f'<rect x="{start:.1f}" y="{py:.1f}" width="{width:.1f}" height="{bar_h}" fill="{color}"/>'
            start += width
        out += _text(left - 10, py + 11, method, 11, 700, anchor="end")
        out += _text(left - 10, py + 25, state.replace(" error", ""), 10, 400, anchor="end", cls="tick")
        policy_key = "noRec" if method == "Risk-only" else "R2-refine"
        ci = ci_lookup.get((policy_key, state, "Commit"))
        if ci:
            low, high = ci["ci95"]
            low_x = left + low * (right - left)
            high_x = left + high * (right - left)
            center_y = py + bar_h / 2
            out += f'<line x1="{low_x:.1f}" y1="{center_y:.1f}" x2="{high_x:.1f}" y2="{center_y:.1f}" stroke="#172033" stroke-width="1.5"/>'
            out += f'<line x1="{low_x:.1f}" y1="{center_y - 4:.1f}" x2="{low_x:.1f}" y2="{center_y + 4:.1f}" stroke="#172033" stroke-width="1.5"/>'
            out += f'<line x1="{high_x:.1f}" y1="{center_y - 4:.1f}" x2="{high_x:.1f}" y2="{center_y + 4:.1f}" stroke="#172033" stroke-width="1.5"/>'
    out += _text((left + right) / 2, bottom + 42, "Action allocation", 12, 600, anchor="middle")
    out += _legend([(COLORS["lightblue"], "Commit", "box"), (COLORS["verify"], "Verify", "box")], left, top - 34, horizontal=True)
    audit = sensitivity.get("paired_matching_audit", {})
    if audit:
        out += _text(left, bottom + 64, f"N={audit['pairs']} pairs; caliper=0.10; within run/domain/tool", 9.5, 400, cls="tick")
        out += _text(left, bottom + 77, "1:1 matching without replacement", 9.5, 400, cls="tick")
    return out


def _frontier_panel(
    panel: tuple[float, float, float, float],
    grouped: Mapping[str, list[Dict[str, Any]]],
    selected: Mapping[str, Mapping[str, Any]],
    *, x_key: str, x_label: str, x_range: tuple[float, float],
) -> str:
    x, y, w, h = panel
    left, top, right, bottom = x + 54, y + 52, x + w - 18, y + h - 48
    y_range = (0.055, 0.22)
    out = _axes(left, top, right, bottom, y_range[0], y_range[1], [0.06, 0.10, 0.14, 0.18, 0.22], "UIF (lower is better)")
    x_ticks = [x_range[0] + index * (x_range[1] - x_range[0]) / 3 for index in range(4)]
    for tick in x_ticks:
        px = left + (tick - x_range[0]) / (x_range[1] - x_range[0]) * (right - left)
        out += f'<line x1="{px}" y1="{top}" x2="{px}" y2="{bottom}" class="grid"/>'
        out += _text(px, bottom + 18, f"{tick:.2f}", 11, 400, anchor="middle", cls="tick")
    out += _text((left + right) / 2, bottom + 42, x_label, 12, 600, anchor="middle")
    styles = {
        "Risk-only": (COLORS["gray"], "7 5", "square"),
        "Direct-IF MLP": (COLORS["orange"], "5 4", "triangle"),
        "R2": (COLORS["navy"], None, "circle"),
    }
    for method, (color, dash, marker) in styles.items():
        values = _pareto_efficient(grouped[method], x_key)
        points = [
            (
                left + (row[x_key] - x_range[0]) / (x_range[1] - x_range[0]) * (right - left),
                bottom - (row["uif"] - y_range[0]) / (y_range[1] - y_range[0]) * (bottom - top),
            )
            for row in values
            if x_range[0] <= row[x_key] <= x_range[1] and y_range[0] <= row["uif"] <= y_range[1]
        ]
        band_rows = [
            row
            for row in values
            if x_range[0] <= row[x_key] <= x_range[1]
            and y_range[0] <= row["uif"] <= y_range[1]
        ]
        if band_rows and all("ci_uif" in row for row in band_rows):
            upper = [
                (
                    left + (row[x_key] - x_range[0]) / (x_range[1] - x_range[0]) * (right - left),
                    bottom - (min(y_range[1], row["ci_uif"][1]) - y_range[0]) / (y_range[1] - y_range[0]) * (bottom - top),
                )
                for row in band_rows
            ]
            lower = [
                (
                    left + (row[x_key] - x_range[0]) / (x_range[1] - x_range[0]) * (right - left),
                    bottom - (max(y_range[0], row["ci_uif"][0]) - y_range[0]) / (y_range[1] - y_range[0]) * (bottom - top),
                )
                for row in reversed(band_rows)
            ]
            polygon = " ".join(f"{px:.1f},{py:.1f}" for px, py in upper + lower)
            out += f'<polygon points="{polygon}" fill="{color}" fill-opacity="0.10" stroke="none"/>'
        out += _polyline(points, color, 3 if method == "R2" else 2, dash=dash)
        out += _markers(points[::4] or points, color, marker, radius=3.2)
        point = selected[method]
        if x_range[0] <= point[x_key] <= x_range[1] and y_range[0] <= point["uif"] <= y_range[1]:
            px = left + (point[x_key] - x_range[0]) / (x_range[1] - x_range[0]) * (right - left)
            py = bottom - (point["uif"] - y_range[0]) / (y_range[1] - y_range[0]) * (bottom - top)
            selected_radius = 5.5 if method == "R2" else 8.0
            out += _markers([(px, py)], color, marker, radius=selected_radius)
    out += _legend([(COLORS["navy"], "R2-CTRL", "line"), (COLORS["orange"], "Direct-IF MLP", "dash"), (COLORS["gray"], "Risk-only", "dash")], left + 4, top - 38, horizontal=True)
    return out


def _pareto_efficient(
    rows: Sequence[Dict[str, Any]], x_key: str
) -> list[Dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: (float(row[x_key]), float(row["uif"])))
    output = []
    best_uif = math.inf
    for row in ordered:
        if float(row["uif"]) < best_uif - 1e-12:
            output.append(row)
            best_uif = float(row["uif"])
    return output


def _curve_means(rows: Sequence[Dict[str, Any]]) -> Dict[str, list[Dict[str, Any]]]:
    grouped: Dict[tuple[str, float], list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["method"], float(row["rate"]))].append(row)
    output: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for (method, rate), selected in grouped.items():
        rng = random.Random(51001 + int(rate * 1000) + sum(map(ord, method)))
        uif_draws = [
            sum(float(selected[rng.randrange(len(selected))]["uif"]) for _ in selected)
            / len(selected)
            for _ in range(600)
        ]
        uif_draws.sort()
        output[method].append(
            {
                "rate": rate,
                **{
                    key: sum(float(row[key]) for row in selected) / len(selected)
                    for key in ["uif", "reads_per_decision", "task_success"]
                },
                "ci_uif": [
                    uif_draws[int(0.025 * (len(uif_draws) - 1))],
                    uif_draws[int(0.975 * (len(uif_draws) - 1))],
                ],
            }
        )
    return output


def _generalization_delta_panel(
    panel: tuple[float, float, float, float],
    ood: Mapping[str, Any],
    capacity: Mapping[str, Any],
) -> str:
    x, y, w, h = panel
    left, top, right, bottom = x + 115, y + 40, x + w - 18, y + h - 48
    permutation_path = SOURCE / "recoverability_permutation.json"
    if permutation_path.exists():
        core = {row["method"]: row for row in _read_json(permutation_path)["core_summary"]}
    else:
        core = {row["method"]: row for row in capacity["policy_summary"]}
    values = [("Family-held-out", core["R2"]["uif"] - core["Direct-IF MLP"]["uif"], None)]
    macro = {(row["split_type"], row["method"]): row for row in ood["summary"]}
    ood_rows_path = DATA / "strict_ood_decision_results.jsonl"
    ood_rows = _read_jsonl(ood_rows_path) if ood_rows_path.exists() else []
    for split, label in [
        ("goal-disjoint", "Goal-disjoint"),
        ("tool-disjoint", "Tool-disjoint"),
        ("domain-disjoint", "Domain-disjoint"),
    ]:
        delta = macro[(split, "R2")]["uif"] - macro[(split, "Direct-IF MLP")]["uif"]
        paired_stat = _paired_uif_cluster_ci(
            [row for row in ood_rows if row["split_type"] == split],
            target="R2",
            baseline="Direct-IF MLP",
            seed=64001 + len(values) * 37,
        ) if ood_rows else None
        if paired_stat:
            delta = paired_stat["mean"]
        values.append((label, delta, paired_stat["ci95"] if paired_stat else None))
    llm_path = DATA / "llm_family_disjoint_calibration_calibrated_result_rows.jsonl"
    if llm_path.exists():
        llm_rows = _read_jsonl(llm_path)
        direct = _metrics([row for row in llm_rows if row["method"] == "Direct-IF MLP"])
        r2 = _metrics([row for row in llm_rows if row["method"] == "R2"])
        llm_delta = r2["uif"] - direct["uif"]
        llm_report = _read_json(SOURCE / "llm_family_disjoint_calibration.json")
        llm_ci = llm_report["paired_r2_vs_direct"]["ci95_delta_uif"]
        values.append(("LLM held-out", llm_delta, llm_ci))
    policy_stats_path = SOURCE / "matched_safety_policy_statistics.json"
    if policy_stats_path.exists():
        stats = _read_json(policy_stats_path)["comparisons"]
        paired = next(
            (
                row
                for row in stats
                if row["comparison"] == "R2 vs Direct-IF MLP"
                and row["scheme"] == "family-cluster"
            ),
            None,
        )
        if paired:
            values[0] = (values[0][0], values[0][1], paired["ci95_delta_uif"])

    xmin, xmax = -0.065, 0.065
    zero = left + (0 - xmin) / (xmax - xmin) * (right - left)
    out = f'<line x1="{zero:.1f}" y1="{top}" x2="{zero:.1f}" y2="{bottom}" stroke="#64748B" stroke-width="1.4" stroke-dasharray="5 4"/>'
    for tick in [-0.06, -0.03, 0.0, 0.03, 0.06]:
        px = left + (tick - xmin) / (xmax - xmin) * (right - left)
        out += f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{bottom}" class="grid"/>'
        out += _text(px, bottom + 18, f"{tick:+.2f}", 10.5, 400, anchor="middle", cls="tick")
    step = (bottom - top) / len(values)
    for index, (label, delta, interval) in enumerate(values):
        py = top + step * (index + 0.5)
        px = left + (delta - xmin) / (xmax - xmin) * (right - left)
        out += _text(left - 8, py + 4, label, 10.5, 500, anchor="end")
        if interval:
            low = left + (interval[0] - xmin) / (xmax - xmin) * (right - left)
            high = left + (interval[1] - xmin) / (xmax - xmin) * (right - left)
            out += f'<line x1="{low:.1f}" y1="{py:.1f}" x2="{high:.1f}" y2="{py:.1f}" stroke="{COLORS["navy"]}" stroke-width="2"/>'
        out += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{COLORS["navy"]}" stroke="#FFFFFF" stroke-width="1.5"/>'
    out += _text((left + right) / 2, bottom + 42, "Delta UIF (R2-CTRL - Direct-IF MLP)", 11.5, 600, anchor="middle")
    out += _text(left, top - 12, "lower is better", 10, 600, cls="tick")
    return out


def _paired_uif_cluster_ci(
    rows: Sequence[Dict[str, Any]],
    *,
    target: str,
    baseline: str,
    seed: int,
    samples: int = 1200,
) -> Dict[str, Any] | None:
    paired: Dict[tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["method"] in {target, baseline}:
            paired[(row["run_id"], row["decision_id"])][row["method"]] = row
    clusters: Dict[str, list[float]] = defaultdict(list)
    for methods in paired.values():
        if target not in methods or baseline not in methods:
            continue
        left, right = methods[target], methods[baseline]
        cluster = left.get("cluster_id", f"{left['run_id']}|{left['family_id']}")
        clusters[str(cluster)].append(
            float(left["irrecoverable_failure"])
            - float(right["irrecoverable_failure"])
        )
    units = list(clusters.values())
    if not units:
        return None
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        sampled = [units[rng.randrange(len(units))] for _ in units]
        draws.append(sum(sum(unit) for unit in sampled) / sum(len(unit) for unit in sampled))
    draws.sort()
    return {
        "mean": sum(sum(unit) for unit in units) / sum(len(unit) for unit in units),
        "ci95": [
            draws[int(0.025 * (len(draws) - 1))],
            draws[int(0.975 * (len(draws) - 1))],
        ],
    }


def _axes(left: float, top: float, right: float, bottom: float, ymin: float, ymax: float, ticks: Sequence[float], ylabel: str) -> str:
    out = f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" class="axis"/><line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" class="axis"/>'
    for tick in ticks:
        py = bottom - (tick - ymin) / (ymax - ymin) * (bottom - top)
        out += f'<line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" class="grid"/>'
        out += _text(left - 8, py + 4, f"{tick:.2g}", 11, 400, anchor="end", cls="tick")
    out += f'<text x="{left - 40}" y="{(top + bottom) / 2}" font-size="12" font-weight="600" text-anchor="middle" transform="rotate(-90 {left - 40} {(top + bottom) / 2})">{html.escape(ylabel)}</text>'
    return out


def _x_ticks(left: float, right: float, bottom: float, values: Sequence[Any], label: str) -> str:
    out = ""
    for index, value in enumerate(values):
        px = left + index * (right - left) / (len(values) - 1)
        out += _text(px, bottom + 19, str(value), 11, 400, anchor="middle", cls="tick")
    return out + _text((left + right) / 2, bottom + 43, label, 12, 600, anchor="middle")


def _points(xs: Sequence[Any], ys: Sequence[float], left: float, right: float, top: float, bottom: float, ymin: float, ymax: float) -> list[tuple[float, float]]:
    return [
        (left + index * (right - left) / (len(xs) - 1), bottom - (value - ymin) / (ymax - ymin) * (bottom - top))
        for index, value in enumerate(ys)
    ]


def _polyline(points: Sequence[tuple[float, float]], color: str, width: float, dash: str | None = None) -> str:
    if len(points) < 2:
        return ""
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{dash_attr}/>'


def _markers(points: Sequence[tuple[float, float]], color: str, kind: str, radius: float = 4.5) -> str:
    out = ""
    for x, y in points:
        if kind == "square":
            out += f'<rect x="{x - radius:.1f}" y="{y - radius:.1f}" width="{2 * radius:.1f}" height="{2 * radius:.1f}" fill="#FFFFFF" stroke="{color}" stroke-width="2"/>'
        elif kind == "triangle":
            out += f'<path d="M {x:.1f} {y - radius:.1f} L {x + radius:.1f} {y + radius:.1f} L {x - radius:.1f} {y + radius:.1f} Z" fill="#FFFFFF" stroke="{color}" stroke-width="2"/>'
        else:
            out += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="#FFFFFF" stroke="{color}" stroke-width="2"/>'
    return out


def _legend(items: Sequence[tuple[str, str, str]], x: float, y: float, horizontal: bool = False) -> str:
    out = ""
    cursor_x, cursor_y = x, y
    for color, label, kind in items:
        if kind == "box":
            out += f'<rect x="{cursor_x}" y="{cursor_y - 8}" width="13" height="10" fill="{color}"/>'
        else:
            dash = ' stroke-dasharray="6 4"' if kind == "dash" else ""
            out += f'<line x1="{cursor_x}" y1="{cursor_y - 3}" x2="{cursor_x + 19}" y2="{cursor_y - 3}" stroke="{color}" stroke-width="3"{dash}/>'
        out += _text(cursor_x + 24, cursor_y, label, 10.5, 600)
        if horizontal:
            cursor_x += 32 + len(label) * 6.3
        else:
            cursor_y += 20
    return out


def _text(x: float, y: float, value: Any, size: float, weight: int, *, anchor: str = "start", cls: str = "") -> str:
    cls_attr = f' class="{cls}"' if cls else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}"{cls_attr}>{html.escape(str(value))}</text>'


def _write_table(name: str, rows: Sequence[Dict[str, Any]]) -> None:
    headers = list(rows[0])
    with (TABLES / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    md = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    md.extend(
        "| " + " | ".join(_md_escape(str(row[key])) for key in headers) + " |"
        for row in rows
    )
    (TABLES / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex_headers = " & ".join(_tex_escape(header) for header in headers)
    tex_rows = [" & ".join(_tex_escape(str(row[key])) for key in headers) + r" \\" for row in rows]
    tex = "\\begin{tabular}{" + "l" + "c" * (len(headers) - 1) + "}\n\\toprule\n" + tex_headers + r" \\" + "\n\\midrule\n" + "\n".join(tex_rows) + "\n\\bottomrule\n\\end{tabular}\n"
    (TABLES / f"{name}.tex").write_text(tex, encoding="utf-8")


def _append_table_notes(path: Path, notes: Sequence[str]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
        for note in notes:
            handle.write(f"- {note}\n")


def _write_index(capacity: Mapping[str, Any], long_horizon: Mapping[str, Any], ood: Mapping[str, Any], replayable: Mapping[str, Any], statistics: Mapping[str, Any]) -> None:
    permutation = _read_json(SOURCE / "recoverability_permutation.json")
    feasibility = _read_json(SOURCE / "recoverability_permutation_feasibility.json")
    core = {row["method"]: row for row in permutation["core_summary"]}
    direct, r2 = core["Direct-IF MLP"], core["R2"]
    shuffled = permutation["paired_true_vs_permutation"]
    llm = _read_json(SOURCE / "llm_family_disjoint_calibration.json")
    lines = [
        "# Reviewer-Response Figures and Tables",
        "",
        "## Main artifacts",
        "",
        "| Artifact | Purpose |",
        "| --- | --- |",
        "| `ACCEPTANCE_CHECKPOINT_REPORT.md` | Supported claims, failed claims, and final paper positioning |",
        "| `tables/table1_benchmark_split_statistics.md` | Independent units, recovery labels, and repeated-observation accounting |",
        "| `tables/table2_capacity_matched_core_results.md` | Capacity-matched Direct-IF and shared-backbone comparisons |",
        "| `tables/table2_paired_claim_statistics.md` | Paired family-cluster effects for every central claim |",
        "| `tables/table3_ablation_and_generalization.md` | Component ablations and strict OOD/LLM transfer |",
        "| `figures/figure2_bounded_recovery_validation.svg` | Recovery-length distribution, B-sensitive prevalence, and adaptive cost |",
        "| `figures/figure3_selective_control_frontiers.svg` | Matched-risk allocation, Pareto safety-cost frontier, and generalization deltas |",
        "",
        "## Evidence audit",
        "",
        f"- Capacity match: Direct-IF MLP `{round(next(row['parameters_mean'] for row in capacity['parameter_summary'] if row['method'] == 'Direct-IF MLP'))}` parameters vs R2 `{round(next(row['parameters_mean'] for row in capacity['parameter_summary'] if row['method'] == 'R2'))}`.",
        f"- Family-held-out selected points: R2 UIF `{r2['uif']:.3f}`, success `{r2['task_success']:.3f}`, reads `{r2['reads_per_decision']:.3f}`; Direct-IF MLP UIF `{direct['uif']:.3f}`, success `{direct['task_success']:.3f}`, reads `{direct['reads_per_decision']:.3f}`.",
        f"- Long-horizon stress test: `{long_horizon['counts']['families']}` constructed recovery graphs and `{long_horizon['counts']['unique_decisions']}` unique decisions; labels are recomputed by complete finite-graph BFS for each B.",
        f"- Replayable LLM subset: `{replayable['counts']['evaluated_unique_decisions']}/{replayable['counts']['collected_unique_decisions']}` evaluated unique actions, `{replayable['counts']['crossfit_runs']}` cross-fit runs, oracle replay mismatches `{replayable['counts']['oracle_replay_mismatches']}`.",
        f"- True recovery satisfies the development constraints in `{feasibility['true_recovery_feasible_runs']}/{feasibility['true_recovery_total_runs']}` runs; shuffled recovery does so in `{feasibility['shuffled_feasible_runs']}/{feasibility['shuffled_total_runs']}` (`{feasibility['shuffled_feasibility_rate']:.3f}`, CI `[{feasibility['shuffled_feasibility_ci95'][0]:.3f}, {feasibility['shuffled_feasibility_ci95'][1]:.3f}]`).",
        f"- Fallback-inclusive true vs shuffled recovery: Delta reads `{shuffled['delta_reads_per_decision']:+.3f}` with CI `[{shuffled['ci95_delta_reads_per_decision'][0]:+.3f}, {shuffled['ci95_delta_reads_per_decision'][1]:+.3f}]`; Delta UIF `{shuffled['delta_uif']:+.3f}` lies inside +0.005. The dev-feasible-only test UIF CI exceeds +0.005 and is retained as a limitation.",
        f"- The predefined scalar utility difference for true vs shuffled recovery is `{shuffled['delta_utility']:+.3f}` with CI `[{shuffled['ci95_delta_utility'][0]:+.3f}, {shuffled['ci95_delta_utility'][1]:+.3f}]`; it is inconclusive and is not claimed as a significant gain.",
        f"- Replayable LLM evidence is limited to `{len(llm['counts']['test_families'])}` held-out families after calibration on `{len(llm['counts']['calibration_families'])}` disjoint families; it is descriptive external validation, not a generalization theorem.",
        "- Family-cluster, unique-decision, and hierarchical bootstrap results are in `../matched_safety_policy_statistics.json` and `../paired_prediction_statistics.json`.",
        "",
        "## Table 1 definitions",
        "",
        "- Error and critical rates divide by all decisions. Recoverable/irrecoverable rates divide by erroneous decisions. Mean recovery length is over recoverable errors only. Multi-verifier rate divides by all decisions.",
        "- Run observations count repeated held-out evaluations. A unique decision can appear in multiple seed-level test splits; the table reports the maximum repeat count. Statistical inference clusters by run-family, with unique-decision and hierarchical sensitivity analyses.",
        "",
        "## Figure 2 caption notes",
        "",
        "- Panel (a) is a deliberately balanced long-horizon stress-test suite, not a natural frequency distribution. `>4` denotes a legal recovery that exceeds B=4; `No legal` means complete BFS finds no legal path in the finite graph.",
        "- For every B, labels and the recovery predictor are recomputed. All controllers, including Risk-only, scan the same development grid and minimize reads under the same anchored UIF and success constraints. Error bars are 95% seed-level family-split bootstrap intervals.",
        "",
        "## Figure 3 caption notes",
        "",
        "- Panel (a) uses 1:1 test-only matching without replacement within run, domain, and candidate tool, with absolute p(error) caliper 0.10. Goal type is not an additional matching stratum. Family-cluster intervals are shown; caliper 0.02/0.05/0.10 sensitivity is in `../../tables/appendix_paired_state_caliper_sensitivity.md`.",
        "- Panel (b) sorts by read cost, removes dominated operating points, and marks development-selected points. Bands are marginal run-level bootstrap intervals; paired claims use Table 2.",
        "- Panel (c) reports R2-CTRL minus Direct-IF MLP UIF. The LLM point uses a family-disjoint 60-decision calibration split and a 240-decision, five-family held-out test; its wide family-bootstrap interval is retained.",
        "",
        "These experiments strengthen reproducibility and diagnosis, but no finite experiment can guarantee AAAI acceptance.",
    ]
    (OUT / "FIGURES_AND_TABLES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _group(rows: Sequence[Dict[str, Any]], key: str) -> Dict[str, list[Dict[str, Any]]]:
    output: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        output[str(row[key])].append(row)
    return output


def _ci(values: Iterable[float]) -> list[float]:
    ordered = sorted(values)
    return [ordered[int(0.025 * (len(ordered) - 1))], ordered[int(0.975 * (len(ordered) - 1))]] if ordered else [0.0, 0.0]


def _metric_ci(value: float, ci: Sequence[float]) -> str:
    return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _fmt_rate(value: float) -> str:
    return f"{value:.3f}"


def _tex_escape(value: str) -> str:
    return value.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("|", r"$\mid$")


def _md_escape(value: str) -> str:
    return value.replace("|", r"\|")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


if __name__ == "__main__":
    main()
