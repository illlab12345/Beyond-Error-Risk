from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r2ctrl.paper_acceptance.llm_calibration import run_llm_calibration_experiment
from r2ctrl.paper_acceptance.long_horizon import run_long_horizon_experiment
from r2ctrl.paper_acceptance.recoverability_permutation import (
    run_recoverability_permutations,
)
from r2ctrl.paper_acceptance.reviewer_statistics import (
    run_prediction_statistics,
    run_reviewer_statistics,
)


OUT = ROOT / "results" / "paper_acceptance" / "reviewer_response"
DATA = ROOT / "data" / "paper_acceptance" / "reviewer_response"
DEFAULT_SEEDS = [11, 23, 37, 41, 53]


def main() -> None:
    args = _parse_args()
    seeds = [11] if args.quick else DEFAULT_SEEDS
    permutations = 2 if args.quick else args.permutations
    bootstrap_samples = 50 if args.quick else args.bootstrap_samples
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    print("[1/4] repeated schema-stratified recoverability permutations")
    permutation = run_recoverability_permutations(
        seeds=seeds,
        permutations=permutations,
        bootstrap_samples=bootstrap_samples,
    )
    _write_report(
        "recoverability_permutation",
        permutation,
        ["core_result_rows", "family_delta_rows", "selection_rows"],
    )

    print("[2/4] matched-safety paired policy and prediction statistics")
    policy_statistics = run_reviewer_statistics(
        permutation["core_result_rows"], samples=bootstrap_samples
    )
    _write_json(OUT / "matched_safety_policy_statistics.json", policy_statistics)
    prediction_rows = _read_jsonl(
        DATA / "capacity_and_ablation_prediction_rows.jsonl"
    )
    prediction_statistics = run_prediction_statistics(
        prediction_rows, samples=bootstrap_samples
    )
    _write_json(OUT / "paired_prediction_statistics.json", prediction_statistics)

    print("[3/4] family-disjoint replayable LLM calibration and held-out test")
    llm = run_llm_calibration_experiment(bootstrap_samples=bootstrap_samples)
    _write_report(
        "llm_family_disjoint_calibration",
        llm,
        ["calibrated_result_rows", "zero_shot_result_rows", "prediction_rows"],
    )

    print("[4/4] matched-safety long-horizon budget sensitivity")
    long_horizon = run_long_horizon_experiment(seeds=seeds)
    _write_report(
        "long_horizon_matched_safety",
        long_horizon,
        ["decision_results", "run_summaries", "prediction_records"],
    )

    summary = {
        "protocol": {
            "seeds": seeds,
            "permutations": permutations,
            "bootstrap_samples": bootstrap_samples,
            "selection": "development-only matched-safety selection",
        },
        "acceptance_checks": {
            "recoverability_permutation": permutation["acceptance_checks"],
            "llm_external_validity": llm["acceptance_checks"],
        },
        "key_results": {
            "permutation": permutation["paired_true_vs_permutation"],
            "llm_r2_vs_direct": llm["paired_r2_vs_direct"],
            "long_horizon": long_horizon["budget_summary"],
        },
    }
    _write_json(OUT / "acceptance_checkpoint_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _write_report(
    name: str, report: dict[str, Any], raw_keys: Sequence[str]
) -> None:
    compact = {key: value for key, value in report.items() if key not in raw_keys}
    _write_json(OUT / f"{name}.json", compact)
    for key in raw_keys:
        _write_jsonl(DATA / f"{name}_{key}.jsonl", report.get(key, []))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--permutations", type=int, default=50)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    return parser.parse_args()


if __name__ == "__main__":
    main()
