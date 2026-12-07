from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from r2ctrl.paper_acceptance.long_horizon import run_long_horizon_experiment
from r2ctrl.paper_acceptance.reviewer_benchmarks import (
    run_capacity_and_ablation,
    run_strict_ood,
)
from r2ctrl.paper_acceptance.replayable_llm import run_replayable_llm_experiment
from r2ctrl.paper_acceptance.reviewer_statistics import run_reviewer_statistics


OUT = ROOT / "results" / "paper_acceptance" / "reviewer_response"
DATA = ROOT / "data" / "paper_acceptance" / "reviewer_response"
DEFAULT_SEEDS = [11, 23, 37, 41, 53]


def main() -> None:
    args = _parse_args()
    seeds = [11] if args.quick else DEFAULT_SEEDS
    family_scale = 12 if args.quick else 36
    bootstrap_samples = 100 if args.quick else args.bootstrap_samples
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    print("[1/5] capacity-matched Direct-IF and shortcut ablations")
    capacity = run_capacity_and_ablation(seeds=seeds, family_scale=family_scale)
    _write_report("capacity_and_ablation", capacity, ["result_rows", "curve_rows", "prediction_rows", "selection_rows"])

    print("[2/5] B-sensitive long-horizon recovery")
    long_horizon = run_long_horizon_experiment(seeds=seeds)
    _write_report("long_horizon", long_horizon, ["decision_results", "run_summaries"])

    print("[3/5] strict OOD generalization")
    ood = run_strict_ood(seed=97)
    _write_report("strict_ood", ood, ["decision_results"])

    print("[4/5] independent-unit paired statistics")
    statistics = run_reviewer_statistics(
        capacity["result_rows"], samples=bootstrap_samples
    )
    _write_json(OUT / "reviewer_statistics.json", statistics)

    print("[5/5] replayable real-LLM collection precondition audit")
    replayable_status = _replayable_status()
    if replayable_status["status"] == "collected_pending_evaluation":
        replayable = run_replayable_llm_experiment(seeds=seeds)
        _write_report(
            "replayable_llm",
            replayable,
            ["result_rows", "prediction_rows", "support_rows"],
        )
        replayable_status = {
            "status": "complete",
            **replayable["counts"],
        }
    _write_json(OUT / "replayable_llm_status.json", replayable_status)

    summary = {
        "protocol": {
            "quick": args.quick,
            "seeds": seeds,
            "family_scale": family_scale,
            "bootstrap_samples": bootstrap_samples,
        },
        "experiment_status": {
            "capacity_matched_direct_if": "complete",
            "long_horizon_recovery": "complete",
            "strict_ood": "complete",
            "shortcut_metadata": "complete",
            "replayable_llm": replayable_status["status"],
            "independent_unit_statistics": "complete",
        },
        "key_counts": {
            "capacity_policy_rows": len(capacity["result_rows"]),
            "long_horizon_policy_rows": len(long_horizon["decision_results"]),
            "ood_policy_rows": len(ood["decision_results"]),
            "bootstrap_comparisons": len(statistics["comparisons"]),
        },
    }
    _write_json(OUT / "reviewer_experiment_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _write_report(name: str, report: dict[str, Any], raw_keys: Sequence[str]) -> None:
    compact = {key: value for key, value in report.items() if key not in raw_keys}
    _write_json(OUT / f"{name}.json", compact)
    for key in raw_keys:
        _write_jsonl(DATA / f"{name}_{key}.jsonl", report.get(key, []))


def _replayable_status() -> dict[str, Any]:
    path = DATA / "replayable_llm_actions.jsonl"
    if path.exists():
        rows = _read_jsonl(path)
        return {
            "status": "collected_pending_evaluation",
            "path": str(path.relative_to(ROOT)),
            "decisions": len(rows),
            "models": sorted({row.get("base_agent_model", "unknown") for row in rows}),
        }
    key_visible = bool(__import__("os").environ.get("DEEPSEEK_API_KEY"))
    return {
        "status": "blocked_external_precondition",
        "reason": (
            "No replayable LLM-action file exists and DEEPSEEK_API_KEY is not visible "
            "to the current process. Archived Tau2/Tau3 rows contain hashes rather than "
            "cloneable pre-action snapshots, so effectiveness labels cannot be reconstructed."
        ),
        "api_key_visible": key_visible,
        "historical_unlabeled_rows": 3002,
        "historical_rows_used_as_effectiveness_evidence": 0,
    }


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
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser.parse_args()


if __name__ == "__main__":
    main()
