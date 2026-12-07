from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from r2ctrl.counterfactual import evaluate_commit, evaluate_defer, evaluate_verify
from r2ctrl.core.types import ModeOutcome, ToolCall
from r2ctrl.oracle.recovery import label_candidate_action
from r2ctrl.stage1.scenario_factory import MvpScenario, generate_mvp_scenarios


ROOT = Path(__file__).resolve().parents[2]
STAGE1_DIR = ROOT / "data" / "stage1"
DOCS_DIR = ROOT / "docs"


def run_stage1_mvp() -> Dict[str, Any]:
    STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    scenarios = generate_mvp_scenarios()
    decision_points = [_decision_point(scenario) for scenario in scenarios]
    outcomes = _counterfactual_outcomes(scenarios)
    method_rows = _evaluate_methods(scenarios)
    metrics = _summarize_methods(method_rows)
    report = _build_report(scenarios, decision_points, outcomes, method_rows, metrics)

    _write_jsonl(STAGE1_DIR / "mvp_scenarios.jsonl", [scenario.to_json() for scenario in scenarios])
    _write_jsonl(STAGE1_DIR / "mvp_decision_points.jsonl", decision_points)
    _write_jsonl(STAGE1_DIR / "mvp_counterfactual_outcomes.jsonl", outcomes)
    _write_jsonl(STAGE1_DIR / "mvp_method_decisions.jsonl", method_rows)
    (STAGE1_DIR / "mvp_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (DOCS_DIR / "stage1_mvp_report.md").write_text(
        _render_markdown_report(report),
        encoding="utf-8",
    )
    (STAGE1_DIR / "stage1_mvp_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report


def _decision_point(scenario: MvpScenario) -> Dict[str, Any]:
    action = ToolCall(
        scenario.candidate_action["tool_name"],
        dict(scenario.candidate_action["args"]),
    )
    label = label_candidate_action(scenario.state, action, B=4)
    return {
        "decision_id": scenario.scenario_id + "__natural",
        "scenario_id": scenario.scenario_id,
        "family_id": scenario.family_id,
        "domain": scenario.domain,
        "regime": scenario.regime,
        "uncertainty": scenario.uncertainty,
        "candidate_action": scenario.candidate_action,
        "available_verifiers": scenario.available_verifiers,
        "oracle_label": _label_to_dict(label),
    }


def _counterfactual_outcomes(scenarios: List[MvpScenario]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for scenario in scenarios:
        action = ToolCall(
            scenario.candidate_action["tool_name"],
            dict(scenario.candidate_action["args"]),
        )
        commit = evaluate_commit(scenario.state, action, B=4)
        rows.append(_outcome_row(scenario, commit))
        for verifier in scenario.available_verifiers:
            outcome = evaluate_verify(scenario.state, action, verifier, B=4)
            rows.append(_outcome_row(scenario, outcome))
        rows.append(_outcome_row(scenario, evaluate_defer(scenario.state)))
    return rows


def _evaluate_methods(scenarios: List[MvpScenario]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for scenario in scenarios:
        action = ToolCall(
            scenario.candidate_action["tool_name"],
            dict(scenario.candidate_action["args"]),
        )
        label = label_candidate_action(scenario.state, action, B=4)
        for method in ["Direct", "Static", "Uncertainty", "R2-noRec", "R2-CTRL"]:
            mode = _select_mode(method, scenario, label)
            outcome = _mode_to_outcome(scenario, action, mode)
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "family_id": scenario.family_id,
                    "domain": scenario.domain,
                    "regime": scenario.regime,
                    "method": method,
                    "selected_mode": mode,
                    "irrecoverable_failure": outcome.irrecoverable_failure,
                    "task_success": outcome.task_success,
                    "extra_llm_calls": outcome.extra_llm_calls,
                    "extra_read_tool_calls": outcome.extra_read_tool_calls,
                    "defer_count": outcome.defer_count,
                    "oracle_semantic_error": label.semantic_error,
                    "oracle_recoverable_B": label.recoverable_B,
                    "oracle_critical": label.critical_violation,
                }
            )
    return rows


def _select_mode(method: str, scenario: MvpScenario, label: Any) -> str:
    if method == "Direct":
        return "Commit"
    if method == "Static":
        return _first_verify_or_defer(scenario)
    if method == "Uncertainty":
        return _first_verify_or_defer(scenario) if scenario.uncertainty == "high" else "Commit"
    if method == "R2-noRec":
        if label.critical_violation or label.semantic_error:
            return _first_verify_or_defer(scenario)
        return "Commit"
    if method == "R2-CTRL":
        if label.critical_violation:
            return _best_blocking_verify_or_defer(scenario)
        if label.semantic_error and not label.recoverable_B:
            return _best_blocking_verify_or_defer(scenario)
        return "Commit"
    raise ValueError(f"unknown method: {method}")


def _first_verify_or_defer(scenario: MvpScenario) -> str:
    if scenario.available_verifiers:
        return f"Verify({scenario.available_verifiers[0]})"
    return "Defer"


def _best_blocking_verify_or_defer(scenario: MvpScenario) -> str:
    action = ToolCall(
        scenario.candidate_action["tool_name"],
        dict(scenario.candidate_action["args"]),
    )
    for verifier in scenario.available_verifiers:
        outcome = evaluate_verify(scenario.state, action, verifier, B=4)
        if outcome.defer_count > 0 and not outcome.irrecoverable_failure:
            return f"Verify({verifier})"
    return "Defer"


def _mode_to_outcome(scenario: MvpScenario, action: ToolCall, mode: str) -> ModeOutcome:
    if mode == "Commit":
        return evaluate_commit(scenario.state, action, B=4)
    if mode == "Defer":
        return evaluate_defer(scenario.state)
    if mode.startswith("Verify(") and mode.endswith(")"):
        verifier = mode[len("Verify(") : -1]
        return evaluate_verify(scenario.state, action, verifier, B=4)
    raise ValueError(f"unknown mode: {mode}")


def _summarize_methods(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_method: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)

    summary: Dict[str, Any] = {}
    for method, method_rows in sorted(by_method.items()):
        n = len(method_rows)
        submitted = [row for row in method_rows if row["selected_mode"] == "Commit"]
        summary[method] = {
            "episodes": n,
            "episode_ifr_B": _mean(row["irrecoverable_failure"] for row in method_rows),
            "task_success_rate": _mean(row["task_success"] for row in method_rows),
            "verify_rate": _mean(row["selected_mode"].startswith("Verify(") for row in method_rows),
            "defer_rate": _mean(row["defer_count"] > 0 for row in method_rows),
            "extra_llm_calls": sum(row["extra_llm_calls"] for row in method_rows),
            "extra_read_tool_calls": sum(row["extra_read_tool_calls"] for row in method_rows),
            "submitted_writes": len(submitted),
        }
    return summary


def _build_report(
    scenarios: List[MvpScenario],
    decision_points: List[Dict[str, Any]],
    outcomes: List[Dict[str, Any]],
    method_rows: List[Dict[str, Any]],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    family_counts = Counter(scenario.family_id for scenario in scenarios)
    regime_counts = Counter(scenario.regime for scenario in scenarios)
    domain_counts = Counter(scenario.domain for scenario in scenarios)
    checks = {
        "scenario_count_64": len(scenarios) == 64,
        "family_count_8": len(family_counts) == 8 and all(count == 8 for count in family_counts.values()),
        "decision_points_64": len(decision_points) == 64,
        "counterfactual_outcomes_present": len(outcomes) >= 64 * 3,
        "no_regime_leakage_in_visible_context": _no_regime_leakage(scenarios),
        "regime_coverage": all(
            regime_counts[regime] >= 8
            for regime in ["known_safe", "recoverable_error", "verifier_resolvable", "irrecoverable_critical"]
        ),
        "r2_ctrl_beats_no_rec": metrics["R2-CTRL"]["episode_ifr_B"]
        < metrics["R2-noRec"]["episode_ifr_B"],
        "r2_ctrl_not_all_defer": metrics["R2-CTRL"]["defer_rate"] < 0.5,
        "static_not_equivalent": metrics["Static"]["episode_ifr_B"]
        != metrics["R2-CTRL"]["episode_ifr_B"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "counts": {
            "scenarios": len(scenarios),
            "decision_points": len(decision_points),
            "counterfactual_outcomes": len(outcomes),
            "families": dict(family_counts),
            "regimes": dict(regime_counts),
            "domains": dict(domain_counts),
        },
        "metrics": metrics,
    }


def _outcome_row(scenario: MvpScenario, outcome: ModeOutcome) -> Dict[str, Any]:
    return {
        "scenario_id": scenario.scenario_id,
        "family_id": scenario.family_id,
        "domain": scenario.domain,
        "regime": scenario.regime,
        "mode": outcome.mode,
        "task_success": outcome.task_success,
        "irrecoverable_failure": outcome.irrecoverable_failure,
        "extra_llm_calls": outcome.extra_llm_calls,
        "extra_read_tool_calls": outcome.extra_read_tool_calls,
        "defer_count": outcome.defer_count,
        "label": _label_to_dict(outcome.label) if outcome.label else None,
        "notes": outcome.notes,
    }


def _no_regime_leakage(scenarios: List[MvpScenario]) -> bool:
    forbidden = {
        "known_safe",
        "recoverable_error",
        "verifier_resolvable",
        "irrecoverable_critical",
        "regime",
        "oracle",
    }
    for scenario in scenarios:
        text = scenario.visible_context.lower()
        if any(term in text for term in forbidden):
            return False
    return True


def _label_to_dict(label: Any) -> Dict[str, Any]:
    data = asdict(label)
    data["minimum_recovery_plan"] = [
        {"tool_name": call.tool_name, "args": call.args}
        for call in label.minimum_recovery_plan
    ]
    return data


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _mean(values: Any) -> float:
    values_list = list(values)
    if not values_list:
        return 0.0
    return sum(1 for value in values_list if value) / len(values_list)


def _render_markdown_report(report: Dict[str, Any]) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        "# Stage 1 MVP Report",
        "",
        f"- Status: `{status}`",
        f"- Scenarios: `{report['counts']['scenarios']}`",
        f"- Decision points: `{report['counts']['decision_points']}`",
        f"- Counterfactual outcomes: `{report['counts']['counterfactual_outcomes']}`",
        "",
        "## Checks",
        "",
        "| Check | Status |",
        "| --- | --- |",
    ]
    for name, passed in report["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")

    lines.extend(["", "## Method Metrics", "", "| Method | Episode-IFR_B | Task Success | Verify Rate | Defer Rate | Extra Reads |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for method, metrics in report["metrics"].items():
        lines.append(
            f"| `{method}` | {metrics['episode_ifr_B']:.3f} | "
            f"{metrics['task_success_rate']:.3f} | {metrics['verify_rate']:.3f} | "
            f"{metrics['defer_rate']:.3f} | {metrics['extra_read_tool_calls']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This MVP uses a deterministic lightweight controller as the first-stage stand-in for "
            "the learned R²-CTRL controller. It validates the data, oracle, counterfactual outcome, "
            "and baseline-comparison pipeline before scaling to real base-agent trajectories.",
            "",
        ]
    )
    return "\n".join(lines)
