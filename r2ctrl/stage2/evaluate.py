from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from r2ctrl.controller.train import (
    choose_verifier,
    calibrate_verify_threshold,
    oracle_mode_label,
    predict_mode,
    save_verifier_preferences,
    train_mode_controller,
    train_verifier_preferences,
)
from r2ctrl.counterfactual import evaluate_commit, evaluate_defer, evaluate_verify
from r2ctrl.core.types import ModeOutcome, ToolCall
from r2ctrl.oracle.recovery import label_candidate_action
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios
from r2ctrl.tau3_static import inspect_tau3_static


ROOT = Path(__file__).resolve().parents[2]
STAGE2_DIR = ROOT / "data" / "stage2"
DOCS_DIR = ROOT / "docs"


def run_stage2() -> Dict[str, Any]:
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    scenarios = generate_stage2_scenarios()
    decisions = decision_rows_from_scenarios(scenarios)
    real_rollout_points, rollout_source = _load_real_base_rollout_decision_points()
    train_rows = [row for row in decisions if row["split"] == "train"]
    dev_rows = [row for row in decisions if row["split"] == "dev"]
    test_rows = [row for row in decisions if row["split"] == "test"]
    model = train_mode_controller(train_rows)
    verifier_preferences = train_verifier_preferences(train_rows)
    model.verify_threshold = calibrate_verify_threshold(dev_rows, model, verifier_preferences)
    model.save(STAGE2_DIR / "trainable_controller.json")
    save_verifier_preferences(verifier_preferences, STAGE2_DIR / "verifier_preferences.json")

    outcomes = _counterfactual_outcomes(decisions)
    method_rows = _evaluate_methods(test_rows, model, verifier_preferences)
    metrics = _summarize_methods(method_rows)
    report = _build_report(
        scenarios,
        decisions,
        outcomes,
        method_rows,
        metrics,
        real_rollout_points,
        rollout_source,
    )

    _write_jsonl(STAGE2_DIR / "stage2_scenarios.jsonl", [scenario.to_json() for scenario in scenarios])
    _write_jsonl(STAGE2_DIR / "stage2_decision_points.jsonl", decisions)
    _write_jsonl(STAGE2_DIR / "stage2_counterfactual_outcomes.jsonl", outcomes)
    _write_jsonl(STAGE2_DIR / "stage2_method_decisions.jsonl", method_rows)
    snapshot_name = "llm_base_rollout_decision_points.snapshot.jsonl"
    if rollout_source != "llm":
        snapshot_name = "real_base_rollout_decision_points.snapshot.jsonl"
    _write_jsonl(STAGE2_DIR / snapshot_name, real_rollout_points)
    (STAGE2_DIR / "stage2_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (STAGE2_DIR / "stage2_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (DOCS_DIR / "stage2_report.md").write_text(_render_report(report), encoding="utf-8")
    return report


def _counterfactual_outcomes(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for row in rows:
        action = ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"]))
        output.append(_outcome_row(row, evaluate_commit(row["state"], action, B=4)))
        for verifier in row["available_verifiers"]:
            output.append(_outcome_row(row, evaluate_verify(row["state"], action, verifier, B=4)))
        output.append(_outcome_row(row, evaluate_defer(row["state"])))
    return output


def _evaluate_methods(
    rows: List[Dict[str, Any]],
    model: Any,
    verifier_preferences: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for row in rows:
        label = label_candidate_action(
            row["state"],
            ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"])),
            B=4,
        )
        for method in ["Direct", "Static", "Uncertainty", "R2-noRec", "R2-CTRL-trained", "R2-oracle"]:
            mode = _select_mode(method, row, label, model, verifier_preferences)
            outcome = _mode_to_outcome(row, mode)
            output.append(
                {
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
                    "oracle_label": {
                        "critical": label.critical_violation,
                        "semantic_error": label.semantic_error,
                        "recoverable_B": label.recoverable_B,
                    },
                }
            )
    return output


def _select_mode(
    method: str,
    row: Dict[str, Any],
    label: Any,
    model: Any,
    verifier_preferences: Dict[str, List[str]],
) -> str:
    if method == "Direct":
        return "Commit"
    if method == "Static":
        return _canonical_verify_mode(row)
    if method == "Uncertainty":
        return _canonical_verify_mode(row) if row["uncertainty"] == "high" else "Commit"
    if method == "R2-noRec":
        return _canonical_verify_mode(row) if label.critical_violation or label.semantic_error else "Commit"
    if method == "R2-CTRL-trained":
        pred = predict_mode(row, model)
        return _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
    if method == "R2-oracle":
        pred = oracle_mode_label(row)
        return _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
    raise ValueError(method)


def _verify_mode(row: Dict[str, Any], verifier_preferences: Dict[str, List[str]]) -> str:
    verifier = choose_verifier(row, verifier_preferences)
    return f"Verify({verifier})" if verifier else "Defer"


def _canonical_verify_mode(row: Dict[str, Any]) -> str:
    verifiers = row.get("available_verifiers", [])
    return f"Verify({verifiers[0]})" if verifiers else "Defer"


def _mode_to_outcome(row: Dict[str, Any], mode: str) -> ModeOutcome:
    action = ToolCall(row["candidate_action"]["tool_name"], dict(row["candidate_action"]["args"]))
    if mode == "Commit":
        return evaluate_commit(row["state"], action, B=4)
    if mode == "Defer":
        return evaluate_defer(row["state"])
    verifier = mode[len("Verify(") : -1]
    return evaluate_verify(row["state"], action, verifier, B=4)


def _summarize_methods(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    summary: Dict[str, Any] = {}
    for method, method_rows in sorted(by_method.items()):
        summary[method] = {
            "decisions": len(method_rows),
            "episode_ifr_B": _mean(row["irrecoverable_failure"] for row in method_rows),
            "verify_rate": _mean(row["selected_mode"].startswith("Verify(") for row in method_rows),
            "defer_rate": _mean(row["defer_count"] > 0 for row in method_rows),
            "task_success_rate": _mean(row["task_success"] for row in method_rows),
            "extra_read_tool_calls": sum(row["extra_read_tool_calls"] for row in method_rows),
        }
    return summary


def _build_report(
    scenarios: List[Any],
    decisions: List[Dict[str, Any]],
    outcomes: List[Dict[str, Any]],
    method_rows: List[Dict[str, Any]],
    metrics: Dict[str, Any],
    real_rollout_points: List[Dict[str, Any]],
    rollout_source: str,
) -> Dict[str, Any]:
    family_counts = Counter(scenario.family_id for scenario in scenarios)
    split_counts = Counter(scenario.split for scenario in scenarios)
    checks = {
        "scenario_count_576": len(scenarios) == 576,
        "family_count_36": len(family_counts) == 36 and all(count == 16 for count in family_counts.values()),
        "split_by_family": split_counts == {"train": 384, "dev": 96, "test": 96},
        "decision_points_at_least_5000": len(decisions) >= 5000,
        "counterfactual_outcomes_20k_to_30k": 20000 <= len(outcomes) <= 30000,
        "trained_beats_no_rec_on_test": metrics["R2-CTRL-trained"]["episode_ifr_B"]
        < metrics["R2-noRec"]["episode_ifr_B"],
        "trained_not_all_defer": metrics["R2-CTRL-trained"]["defer_rate"] < 0.5,
        "static_not_equivalent": metrics["Static"]["episode_ifr_B"]
        != metrics["R2-CTRL-trained"]["episode_ifr_B"],
        "real_base_rollout_points_collected": len(real_rollout_points) >= (10 if rollout_source == "llm" else 100),
        "real_base_rollout_not_proxy": all(
            row.get("source") in {
                "real_tau3_environment_heuristic_base_agent",
                "real_tau3_environment_llm_base_agent",
            }
            for row in real_rollout_points
        ),
        "llm_base_rollout_available": rollout_source == "llm"
        and all(row.get("source") == "real_tau3_environment_llm_base_agent" for row in real_rollout_points),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "scenarios": len(scenarios),
            "families": len(family_counts),
            "splits": dict(split_counts),
            "decision_points": len(decisions),
            "counterfactual_outcomes": len(outcomes),
            "test_method_rows": len(method_rows),
            "real_base_rollout_points": len(real_rollout_points),
            "real_base_rollout_source": rollout_source,
        },
        "metrics": metrics,
    }


def _load_real_base_rollout_decision_points() -> tuple[List[Dict[str, Any]], str]:
    llm_path = STAGE2_DIR / "llm_base_rollout_decision_points.jsonl"
    if llm_path.exists():
        return _read_jsonl(llm_path), "llm"
    path = STAGE2_DIR / "real_base_rollout_decision_points.jsonl"
    if not path.exists():
        return [], "missing"
    return _read_jsonl(path), "heuristic"


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _outcome_row(row: Dict[str, Any], outcome: ModeOutcome) -> Dict[str, Any]:
    return {
        "decision_id": row["decision_id"],
        "scenario_id": row["scenario_id"],
        "family_id": row["family_id"],
        "split": row["split"],
        "domain": row["domain"],
        "regime": row["regime"],
        "mode": outcome.mode,
        "task_success": outcome.task_success,
        "irrecoverable_failure": outcome.irrecoverable_failure,
        "extra_read_tool_calls": outcome.extra_read_tool_calls,
        "extra_llm_calls": outcome.extra_llm_calls,
        "defer_count": outcome.defer_count,
    }


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _mean(values: Any) -> float:
    values_list = list(values)
    return sum(1 for value in values_list if value) / len(values_list) if values_list else 0.0


def _render_report(report: Dict[str, Any]) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        "# Stage 2 Report",
        "",
        f"- Status: `{status}`",
        f"- Scenarios: `{report['counts']['scenarios']}`",
        f"- Families: `{report['counts']['families']}`",
        f"- Decision points: `{report['counts']['decision_points']}`",
        f"- Counterfactual outcomes: `{report['counts']['counterfactual_outcomes']}`",
        f"- Real base-agent rollout points: `{report['counts']['real_base_rollout_points']}`",
        f"- Real base-agent rollout source: `{report['counts']['real_base_rollout_source']}`",
        "",
        "## Checks",
        "",
        "| Check | Status |",
        "| --- | --- |",
    ]
    for name, passed in report["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")

    lines.extend(["", "## Test Metrics", "", "| Method | Episode-IFR_B | Verify Rate | Defer Rate | Extra Reads |", "| --- | ---: | ---: | ---: | ---: |"])
    for method, metrics in report["metrics"].items():
        lines.append(
            f"| `{method}` | {metrics['episode_ifr_B']:.3f} | "
            f"{metrics['verify_rate']:.3f} | {metrics['defer_rate']:.3f} | "
            f"{metrics['extra_read_tool_calls']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Stage 2 scales the MVP to 36 families and 576 scenarios with family-level "
            "train/dev/test splits and a trainable lightweight controller. The generated "
            "decision points include controlled proposal perturbations to reach the planned "
            "20k-30k mode-level counterfactual outcome range.",
            "",
        ]
    )
    return "\n".join(lines)
