from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r2ctrl.paper_acceptance.recoverability_permutation import (
    analyze_permutation_feasibility,
    run_recoverability_permutations,
)


OUT = ROOT / "results" / "paper_acceptance" / "reviewer_response"
DATA = ROOT / "data" / "paper_acceptance" / "reviewer_response"
SEEDS = [11, 23, 37, 41, 53]


def main() -> None:
    summaries = []
    for tolerance in [0.0, 0.0025]:
        tag = f"uif_margin_{str(tolerance).replace('.', 'p')}"
        print(f"Running {tag}")
        report = run_recoverability_permutations(
            seeds=SEEDS,
            permutations=50,
            bootstrap_samples=2000,
            uif_tolerance=tolerance,
            success_tolerance=0.01,
        )
        feasibility = analyze_permutation_feasibility(
            report["selection_rows"],
            report["family_delta_rows"],
            bootstrap_samples=2000,
            uif_noninferiority_margin=0.005,
        )
        _write_report(tag, report)
        _write_json(OUT / f"{tag}_feasibility.json", feasibility)
        summaries.append(_summary_row(tolerance, report, feasibility))

    baseline = _read_json(OUT / "recoverability_permutation.json")
    baseline_feasibility = _read_json(
        OUT / "recoverability_permutation_feasibility.json"
    )
    summaries.append(_summary_row(0.005, baseline, baseline_feasibility))
    summaries.sort(key=lambda row: row["development_uif_tolerance"])
    output = {
        "protocol": {
            "reported_tolerances": [0.0, 0.0025, 0.005],
            "selection": "all tolerances are reported; no test-based operating-point selection",
            "seeds": SEEDS,
            "permutations_per_tolerance": 50,
        },
        "summary": summaries,
    }
    _write_json(OUT / "recoverability_margin_sensitivity.json", output)
    print(json.dumps(output, indent=2))


def _summary_row(
    tolerance: float,
    report: dict[str, Any],
    feasibility: dict[str, Any],
) -> dict[str, Any]:
    paired = report["paired_true_vs_permutation"]
    feasible = feasibility["feasible_only_paired_true_vs_permutation"]
    return {
        "development_uif_tolerance": tolerance,
        "shuffled_dev_feasibility_rate": feasibility["shuffled_feasibility_rate"],
        "shuffled_dev_feasibility_ci95": feasibility["shuffled_feasibility_ci95"],
        "fallback_inclusive_delta_uif": paired["delta_uif"],
        "fallback_inclusive_ci95_delta_uif": paired["ci95_delta_uif"],
        "fallback_inclusive_delta_reads": paired["delta_reads_per_decision"],
        "fallback_inclusive_ci95_delta_reads": paired["ci95_delta_reads_per_decision"],
        "feasible_only_delta_uif": feasible["delta_uif"],
        "feasible_only_ci95_delta_uif": feasible["ci95_delta_uif"],
        "feasible_only_delta_reads": feasible["delta_reads_per_decision"],
        "feasible_only_ci95_delta_reads": feasible["ci95_delta_reads_per_decision"],
        "feasible_only_delta_success": feasible["delta_task_success"],
        "feasible_only_ci95_delta_success": feasible["ci95_delta_task_success"],
    }


def _write_report(name: str, report: dict[str, Any]) -> None:
    raw_keys = ["core_result_rows", "family_delta_rows", "selection_rows"]
    compact = {key: value for key, value in report.items() if key not in raw_keys}
    _write_json(OUT / f"{name}.json", compact)
    for key in raw_keys:
        _write_jsonl(DATA / f"{name}_{key}.jsonl", report[key])


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True), encoding="utf-8"
    )


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
