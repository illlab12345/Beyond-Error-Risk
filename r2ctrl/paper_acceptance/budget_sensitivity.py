from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from r2ctrl.controller.train import train_verifier_preferences
from r2ctrl.paper_acceptance.evaluate import (
    _evaluate_curves,
    _evaluate_threshold_policy,
    _family_domains,
    _metrics,
    _oracle_labels,
    _prediction_quality,
    _prediction_records,
    _resampled_family_split,
    _rows_for_split,
    _score_rows,
    _select_operating_points,
    _train_predictors,
)
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios
from r2ctrl.stage4.evaluate import DEFAULT_FAMILY_SCALES, DEFAULT_SEEDS


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "paper_acceptance"
B_SUBSET_PATH = ROOT / "data" / "stage5" / "b_sensitive_summary.json"


def run_budget_sensitivity(
    *,
    budgets: Sequence[int] = (1, 2, 4, 8),
    seeds: Sequence[int] = DEFAULT_SEEDS,
    family_scales: Sequence[int] = DEFAULT_FAMILY_SCALES,
) -> Dict[str, Any]:
    decisions = decision_rows_from_scenarios(generate_stage2_scenarios())
    family_domains = _family_domains(decisions)
    rows = []
    for B in budgets:
        r2_results: List[Dict[str, Any]] = []
        no_rec_results: List[Dict[str, Any]] = []
        prediction_rows: List[Dict[str, Any]] = []
        error_count = 0
        recoverable_error_count = 0
        for scale in family_scales:
            for seed in seeds:
                run_id = f"B={B}|seed={seed}|families={scale}"
                split = _resampled_family_split(family_domains, seed=seed, family_scale=scale)
                split_rows = _rows_for_split(decisions, split)
                train_rows = split_rows["train"]
                dev_rows = split_rows["dev"]
                test_rows = split_rows["test"]
                models = _train_predictors(train_rows, B=B)
                preferences = train_verifier_preferences(train_rows)
                dev_labels = _oracle_labels(dev_rows, B=B)
                test_labels = _oracle_labels(test_rows, B=B)
                dev_scores = _score_rows(dev_rows, models, dev_labels)
                test_scores = _score_rows(test_rows, models, test_labels)
                selected = _select_operating_points(
                    _evaluate_curves(
                        rows=dev_rows,
                        labels=dev_labels,
                        scores=dev_scores,
                        preferences=preferences,
                        run_id=run_id,
                        split="dev",
                        B=B,
                    )
                )
                r2_results.extend(
                    _evaluate_threshold_policy(
                        test_rows,
                        test_labels,
                        test_scores,
                        preferences,
                        "R2-refine",
                        "r2",
                        "learned",
                        selected["R2-refine"]["threshold"],
                        run_id,
                        B=B,
                    )
                )
                no_rec_results.extend(
                    _evaluate_threshold_policy(
                        test_rows,
                        test_labels,
                        test_scores,
                        preferences,
                        "noRec-symmetric",
                        "risk",
                        "canonical",
                        selected["noRec-symmetric"]["threshold"],
                        run_id,
                        B=B,
                    )
                )
                prediction_rows.extend(_prediction_records(test_rows, test_labels, test_scores, run_id))
                for label in test_labels.values():
                    if label.critical_violation or label.semantic_error:
                        error_count += 1
                        recoverable_error_count += int(bool(label.recoverable_B) and not label.critical_violation)

        r2 = _metrics(r2_results)
        no_rec = _metrics(no_rec_results)
        quality = _prediction_quality(prediction_rows, [])["Overall"]
        rows.append(
            {
                "B": B,
                "test_observations": r2["n"],
                "recoverable_prevalence_among_errors": recoverable_error_count / error_count if error_count else 0.0,
                "recoverability_auroc": quality["auroc"],
                "recoverability_auprc": quality["auprc"],
                "r2_uif": r2["uif"],
                "r2_success": r2["task_success"],
                "r2_defer": r2["defer_rate"],
                "r2_reads_per_decision": r2["reads_per_decision"],
                "norec_uif": no_rec["uif"],
                "norec_success": no_rec["task_success"],
                "norec_defer": no_rec["defer_rate"],
                "norec_reads_per_decision": no_rec["reads_per_decision"],
                "delta_uif_r2_minus_norec": r2["uif"] - no_rec["uif"],
                "delta_reads_r2_minus_norec": r2["reads_per_decision"] - no_rec["reads_per_decision"],
            }
        )

    b_subset = json.loads(B_SUBSET_PATH.read_text(encoding="utf-8"))
    for row in rows:
        subset = b_subset["budget_summary"][str(row["B"])]
        row["horizon_subset_recoverable_rate"] = subset["recoverable_rate"]
        row["horizon_subset_irrecoverable_rate"] = subset["irrecoverable_rate"]
    report = {
        "protocol": {
            "budgets": list(budgets),
            "seeds": list(seeds),
            "family_scales": list(family_scales),
            "selection": "retrained and development-selected independently for each B",
            "norec": "symmetric constrained development selection",
        },
        "controlled_benchmark": rows,
        "b_sensitive_subset": b_subset,
        "interpretation": _interpretation(rows, b_subset),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(OUT_DIR / "budget_sensitivity_complete.json", report)
    _write_table(OUT_DIR / "tables" / "appendix_budget_sensitivity_complete", rows)
    _write_report(OUT_DIR / "BUDGET_SENSITIVITY_COMPLETE.md", report)
    return report


def _interpretation(rows: Sequence[Dict[str, Any]], subset: Dict[str, Any]) -> str:
    prevalences = [row["recoverable_prevalence_among_errors"] for row in rows]
    controlled_sensitive = max(prevalences) - min(prevalences) > 1e-9
    subset_rates = [subset["budget_summary"][str(B)]["recoverable_rate"] for B in [1, 2, 4, 8]]
    return (
        "The controlled main benchmark is B-sensitive." if controlled_sensitive else
        "The controlled main benchmark is effectively insensitive to B because its enumerated recoveries are short or critical."
    ) + (
        " The dedicated horizon subset changes monotonically with B."
        if all(left <= right for left, right in zip(subset_rates, subset_rates[1:]))
        else " The dedicated horizon subset did not satisfy the expected monotonicity check."
    )


def _write_table(stem: Path, rows: Sequence[Dict[str, Any]]) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    headers = list(rows[0]) if rows else []
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(f"{row[key]:.3f}" if isinstance(row[key], float) else str(row[key]) for key in headers) + " |")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_report(path: Path, report: Dict[str, Any]) -> None:
    lines = [
        "# Complete Recovery-Budget Sensitivity",
        "",
        f"- Budgets: `{report['protocol']['budgets']}`",
        f"- Selection: {report['protocol']['selection']}",
        f"- NoRec comparator: {report['protocol']['norec']}",
        "",
        report["interpretation"],
        "",
        "The dedicated B-sensitive subset contains 108 decisions and is reported separately from the main controlled benchmark.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
