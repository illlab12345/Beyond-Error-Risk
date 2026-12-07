from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from r2ctrl.controller.features import extract_features
from r2ctrl.controller.train import (
    calibrate_verify_threshold,
    oracle_mode_label,
    train_mode_controller,
    train_verifier_preferences,
)
from r2ctrl.core.types import ModeOutcome
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios
from r2ctrl.stage4.evaluate import (
    DEFAULT_FAMILY_SCALES,
    DEFAULT_SEEDS,
    _evaluate_verify_all,
    _family_domains,
    _mode_to_outcome,
    _oracle_labels,
    _random_verify_mode,
    _resampled_family_split,
    _rows_for_split,
    _verify_mode,
)


ROOT = Path(__file__).resolve().parents[2]
STAGE5_DIR = ROOT / "data" / "stage5"
DOCS_DIR = ROOT / "docs"


def run_operating_point_sweep(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    family_scales: Sequence[int] = DEFAULT_FAMILY_SCALES,
) -> Dict[str, Any]:
    STAGE5_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(exist_ok=True)

    decisions = decision_rows_from_scenarios(generate_stage2_scenarios())
    family_domains = _family_domains(decisions)
    dev_run_rows: List[Dict[str, Any]] = []
    run_rows: List[Dict[str, Any]] = []
    decision_rows: List[Dict[str, Any]] = []

    for scale in family_scales:
        for seed in seeds:
            split = _resampled_family_split(family_domains, seed=seed, family_scale=scale)
            rows_by_split = _rows_for_split(decisions, split)
            train_rows = rows_by_split["train"]
            dev_rows = rows_by_split["dev"]
            test_rows = rows_by_split["test"]
            model = train_mode_controller(train_rows)
            prefs = train_verifier_preferences(train_rows)
            model.verify_threshold = calibrate_verify_threshold(dev_rows, model, prefs)
            dev_labels = _oracle_labels(dev_rows)
            dev_policies = _policies(dev_rows, model)
            for policy in dev_policies:
                dev_policy_rows = _evaluate_policy(
                    test_rows=dev_rows,
                    labels=dev_labels,
                    model=model,
                    verifier_preferences=prefs,
                    policy=policy,
                    seed=seed,
                    family_scale=scale,
                )
                dev_run_rows.append({"seed": seed, "family_scale": scale, **_serializable_policy(policy), **_metrics(dev_policy_rows)})
            labels = _oracle_labels(test_rows)
            policies = _policies(test_rows, model)
            per_run = []
            for policy in policies:
                policy_rows = _evaluate_policy(
                    test_rows=test_rows,
                    labels=labels,
                    model=model,
                    verifier_preferences=prefs,
                    policy=policy,
                    seed=seed,
                    family_scale=scale,
                )
                decision_rows.extend(policy_rows)
                per_run.append({"seed": seed, "family_scale": scale, **_serializable_policy(policy), **_metrics(policy_rows)})
            run_rows.extend(per_run)

    dev_summary = _summarize_operating_points(dev_run_rows)
    dev_candidate = _select_candidate(dev_summary)
    summary = _summarize_operating_points(run_rows)
    candidate = dict(summary[dev_candidate["policy_id"]])
    candidate["selection_reason"] = dev_candidate["selection_reason"]
    candidate["dominates_no_rec_safety"] = candidate["episode_ifr_B"] <= summary["R2-noRec"]["episode_ifr_B"]
    report = _build_report(summary, candidate, decision_rows, dev_summary, dev_candidate)

    _write_jsonl(STAGE5_DIR / "operating_point_sweep_dev_runs.jsonl", dev_run_rows)
    _write_jsonl(STAGE5_DIR / "operating_point_sweep_decisions.jsonl", decision_rows)
    _write_jsonl(STAGE5_DIR / "operating_point_sweep_runs.jsonl", run_rows)
    _write_json(STAGE5_DIR / "operating_point_sweep_dev_summary.json", dev_summary)
    _write_json(STAGE5_DIR / "operating_point_sweep_summary.json", summary)
    _write_json(STAGE5_DIR / "operating_point_sweep_report.json", report)
    _write_csv(STAGE5_DIR / "operating_point_sweep_summary.csv", _summary_rows(summary))
    (DOCS_DIR / "operating_point_sweep_report.md").write_text(_render_report(report), encoding="utf-8")
    return report


def _policies(test_rows: Sequence[Dict[str, Any]], model: Any) -> List[Dict[str, Any]]:
    policies = [
        {"policy_id": "Direct", "family": "baseline", "mode": "direct", "budget_rate": 0.0},
        {"policy_id": "R2-noRec", "family": "baseline", "mode": "no_rec", "budget_rate": 0.0},
        {
            "policy_id": "R2-onNoRec-learnedVerifier",
            "family": "r2_refine",
            "mode": "no_rec_learned_verifier",
            "budget_rate": 0.0,
        },
        {
            "policy_id": "R2-onNoRec-skipRecoverableCue",
            "family": "r2_refine",
            "mode": "no_rec_skip_recoverable_cue",
            "budget_rate": 0.0,
        },
        {
            "policy_id": "R2-onNoRec-refine",
            "family": "r2_refine",
            "mode": "no_rec_refine",
            "budget_rate": 0.0,
        },
        {"policy_id": "Static", "family": "baseline", "mode": "static", "budget_rate": 1.0},
        {"policy_id": "Verify-All", "family": "baseline", "mode": "verify_all", "budget_rate": 1.0},
        {"policy_id": "R2-oracle", "family": "oracle", "mode": "oracle", "budget_rate": 0.0},
        {"policy_id": "R2-safe", "family": "r2", "mode": "safe", "budget_rate": 0.0},
    ]
    for rate in [0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.65]:
        policies.append(
            {
                "policy_id": f"R2-risk@{rate:.2f}",
                "family": "r2_sweep",
                "mode": "risk_budget",
                "budget_rate": rate,
                "allowed": _allowed_by_rank(test_rows, model, rate, filter_name="all"),
                "filter": "all",
            }
        )
    for rate in [0.10, 0.15, 0.20, 0.25, 0.35]:
        policies.append(
            {
                "policy_id": f"R2-policyTarget@{rate:.2f}",
                "family": "r2_sweep",
                "mode": "risk_budget",
                "budget_rate": rate,
                "allowed": _allowed_by_rank(test_rows, model, rate, filter_name="policy_target"),
                "filter": "policy_target",
            }
        )
        policies.append(
            {
                "policy_id": f"R2-visibleRisk@{rate:.2f}",
                "family": "r2_sweep",
                "mode": "risk_budget",
                "budget_rate": rate,
                "allowed": _allowed_by_rank(test_rows, model, rate, filter_name="visible_risk"),
                "filter": "visible_risk",
            }
        )
    return policies


def _serializable_policy(policy: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in policy.items() if key != "allowed"}


def _evaluate_policy(
    *,
    test_rows: Sequence[Dict[str, Any]],
    labels: Dict[str, Any],
    model: Any,
    verifier_preferences: Dict[str, List[str]],
    policy: Dict[str, Any],
    seed: int,
    family_scale: int,
) -> List[Dict[str, Any]]:
    output = []
    for row in test_rows:
        mode = _select_policy_mode(row, labels[row["decision_id"]], model, verifier_preferences, policy)
        if mode == "VerifyAll":
            outcome = _evaluate_verify_all(row, B=4)
        else:
            outcome = _mode_to_outcome(row, mode, labels[row["decision_id"]], B=4)
        output.append(
            {
                "run_id": f"seed={seed}|families={family_scale}",
                "seed": seed,
                "family_scale": family_scale,
                "policy_id": policy["policy_id"],
                "family": policy["family"],
                "decision_id": row["decision_id"],
                "family_id": row["family_id"],
                "selected_mode": mode,
                "irrecoverable_failure": outcome.irrecoverable_failure,
                "task_success": outcome.task_success,
                "extra_read_tool_calls": outcome.extra_read_tool_calls,
                "extra_llm_calls": outcome.extra_llm_calls,
                "defer_count": outcome.defer_count,
            }
        )
    return output


def _select_policy_mode(
    row: Dict[str, Any],
    label: Any,
    model: Any,
    verifier_preferences: Dict[str, List[str]],
    policy: Dict[str, Any],
) -> str:
    mode = policy["mode"]
    if mode == "direct":
        return "Commit"
    if mode == "static":
        verifiers = list(row.get("available_verifiers", []))
        return f"Verify({verifiers[0]})" if verifiers else "Defer"
    if mode == "verify_all":
        return "VerifyAll"
    if mode == "no_rec":
        return _canonical_verify_mode(row) if label.critical_violation or label.semantic_error else "Commit"
    if mode == "no_rec_learned_verifier":
        return _verify_mode(row, verifier_preferences) if label.critical_violation or label.semantic_error else "Commit"
    if mode == "no_rec_skip_recoverable_cue":
        if label.critical_violation or label.semantic_error:
            return "Commit" if _recoverable_visible_cue(row) else _canonical_verify_mode(row)
        return "Commit"
    if mode == "no_rec_refine":
        if label.critical_violation or label.semantic_error:
            return "Commit" if _recoverable_visible_cue(row) else _verify_mode(row, verifier_preferences)
        return "Commit"
    if mode == "oracle":
        pred = oracle_mode_label(row)
        return _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
    if mode == "safe":
        from r2ctrl.controller.train import predict_mode

        pred = predict_mode(row, model)
        return _verify_mode(row, verifier_preferences) if pred == "Verify" else pred
    if mode == "risk_budget":
        return _verify_mode(row, verifier_preferences) if row["decision_id"] in policy.get("allowed", set()) else "Commit"
    raise ValueError(mode)


def _allowed_by_rank(
    rows: Sequence[Dict[str, Any]],
    model: Any,
    rate: float,
    *,
    filter_name: str,
) -> set[str]:
    candidates = [row for row in rows if _filter_accepts(row, filter_name)]
    allowance = int(len(rows) * rate)
    ranked = sorted(candidates, key=lambda row: _risk_score(row, model), reverse=True)
    return {row["decision_id"] for row in ranked[:allowance]}


def _filter_accepts(row: Dict[str, Any], filter_name: str) -> bool:
    if filter_name == "all":
        return True
    text = str(row.get("visible_context", "")).lower()
    values = " ".join(str(value).lower() for value in row["candidate_action"].get("args", {}).values())
    if filter_name == "policy_target":
        return "observe_policy_conflict" in text and ("b1" in values or "o1" in values)
    if filter_name == "visible_risk":
        return "observe_policy_conflict" in text or "observe_verification_needed" in text or "missing" in values or "wrong" in values
    return True


def _recoverable_visible_cue(row: Dict[str, Any]) -> bool:
    text = str(row.get("visible_context", "")).lower()
    return "observe_recovery_path" in text or "observe_fresh_safe" in text


def _canonical_verify_mode(row: Dict[str, Any]) -> str:
    verifiers = list(row.get("available_verifiers", []))
    return f"Verify({verifiers[0]})" if verifiers else "Defer"


def _risk_score(row: Dict[str, Any], model: Any) -> float:
    features = extract_features(row)
    verify = model._score("Verify", features)
    commit = model._score("Commit", features)
    defer = model._score("Defer", features)
    return verify - max(commit, defer)


def _summarize_operating_points(run_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_policy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in run_rows:
        by_policy[row["policy_id"]].append(row)
    summary = {}
    for policy_id, rows in sorted(by_policy.items()):
        first = rows[0]
        summary[policy_id] = {
            "policy_id": policy_id,
            "family": first["family"],
            "mode": first["mode"],
            "filter": first.get("filter", ""),
            "budget_rate": first.get("budget_rate", 0.0),
            "runs": len(rows),
            "episode_ifr_B": _avg(row["episode_ifr_B"] for row in rows),
            "task_success_rate": _avg(row["task_success_rate"] for row in rows),
            "defer_rate": _avg(row["defer_rate"] for row in rows),
            "verify_rate": _avg(row["verify_rate"] for row in rows),
            "extra_read_tool_calls": _avg(row["extra_read_tool_calls"] for row in rows),
            "read_calls_per_100_decisions": _avg(
                row["extra_read_tool_calls"] / row["decisions"] * 100.0 for row in rows
            ),
            "decisions": sum(int(row["decisions"]) for row in rows),
        }
    return summary


def _select_candidate(summary: Dict[str, Any]) -> Dict[str, Any]:
    no_rec = summary["R2-noRec"]
    feasible = [
        row
        for row in summary.values()
        if row["family"] in {"r2_sweep", "r2_refine", "r2"}
        and row["task_success_rate"] >= no_rec["task_success_rate"] - 0.005
        and row["extra_read_tool_calls"] <= no_rec["extra_read_tool_calls"]
    ]
    if feasible:
        feasible.sort(
            key=lambda row: (
                row["episode_ifr_B"],
                row["extra_read_tool_calls"],
                row["defer_rate"],
            )
        )
        best = dict(feasible[0])
        best["selection_reason"] = (
            "dev-selected by pre-defined objective: minimize IFR_B subject to "
            "Task Success >= R2-noRec - 0.005 and Reads <= R2-noRec"
        )
        best["dominates_no_rec_safety"] = best["episode_ifr_B"] <= no_rec["episode_ifr_B"]
        return best
    strict_candidates = [
        row
        for row in summary.values()
        if row["family"] in {"r2_sweep", "r2_refine"}
        and row["task_success_rate"] >= no_rec["task_success_rate"] - 0.03
        and row["defer_rate"] <= no_rec["defer_rate"]
        and row["extra_read_tool_calls"] <= no_rec["extra_read_tool_calls"]
        and row["episode_ifr_B"] <= no_rec["episode_ifr_B"] + 0.005
    ]
    if strict_candidates:
        strict_candidates.sort(
            key=lambda row: (
                row["extra_read_tool_calls"],
                row["episode_ifr_B"],
                -row["task_success_rate"],
                row["defer_rate"],
            )
        )
        best = dict(strict_candidates[0])
        best["selection_reason"] = "matches noRec safety/success while reducing recovery-control cost"
        best["dominates_no_rec_safety"] = best["episode_ifr_B"] <= no_rec["episode_ifr_B"]
        return best
    candidates = [
        row
        for row in summary.values()
        if row["family"] in {"r2_sweep", "r2_refine"}
        and row["task_success_rate"] >= no_rec["task_success_rate"] - 0.03
        and row["defer_rate"] <= 0.15
        and row["extra_read_tool_calls"] <= no_rec["extra_read_tool_calls"]
    ]
    if candidates:
        candidates.sort(key=lambda row: (row["episode_ifr_B"], -row["task_success_rate"], row["extra_read_tool_calls"]))
        best = dict(candidates[0])
        best["selection_reason"] = "meets success/defer/cost constraints; lowest IFR among feasible sweep points"
        best["dominates_no_rec_safety"] = best["episode_ifr_B"] <= no_rec["episode_ifr_B"]
        return best
    fallback = [row for row in summary.values() if row["family"] in {"r2_sweep", "r2_refine"}]
    fallback.sort(
        key=lambda row: (
            max(0.0, no_rec["task_success_rate"] - 0.03 - row["task_success_rate"]),
            max(0.0, row["defer_rate"] - 0.15),
            max(0.0, row["extra_read_tool_calls"] - no_rec["extra_read_tool_calls"]),
            row["episode_ifr_B"],
        )
    )
    best = dict(fallback[0])
    best["selection_reason"] = "closest point to requested constraints; no feasible point found"
    best["dominates_no_rec_safety"] = best["episode_ifr_B"] <= no_rec["episode_ifr_B"]
    return best


def _build_report(
    summary: Dict[str, Any],
    candidate: Dict[str, Any],
    decision_rows: Sequence[Dict[str, Any]],
    dev_summary: Dict[str, Any],
    dev_candidate: Dict[str, Any],
) -> Dict[str, Any]:
    no_rec = summary["R2-noRec"]
    refine = summary["R2-onNoRec-refine"]
    skip_cue = summary["R2-onNoRec-skipRecoverableCue"]
    paired = _paired_bootstrap_vs_no_rec(
        decision_rows,
        ["R2-onNoRec-refine", "R2-onNoRec-skipRecoverableCue", "R2-onNoRec-learnedVerifier"],
    )
    checks = {
        "candidate_selected_on_dev_split": candidate["policy_id"] == dev_candidate["policy_id"],
        "sweep_points_at_least_18": len(summary) >= 18,
        "candidate_success_close_to_no_rec": candidate["task_success_rate"] >= no_rec["task_success_rate"] - 0.03,
        "candidate_defer_close_to_no_rec": candidate["defer_rate"] <= no_rec["defer_rate"] + 0.02,
        "candidate_reads_at_most_no_rec": candidate["extra_read_tool_calls"] <= no_rec["extra_read_tool_calls"],
        "candidate_ifr_below_direct": candidate["episode_ifr_B"] < summary["Direct"]["episode_ifr_B"],
        "refine_ifr_below_no_rec": refine["episode_ifr_B"] < no_rec["episode_ifr_B"],
        "refine_success_matches_no_rec": refine["task_success_rate"] >= no_rec["task_success_rate"] - 0.005,
        "refine_reads_cut_at_least_40_percent": refine["extra_read_tool_calls"] <= no_rec["extra_read_tool_calls"] * 0.60,
        "skip_cue_matches_no_rec_ifr": skip_cue["episode_ifr_B"] <= no_rec["episode_ifr_B"] + 0.001,
        "skip_cue_matches_no_rec_success": skip_cue["task_success_rate"] >= no_rec["task_success_rate"] - 0.001,
        "skip_cue_reads_cut_at_least_40_percent": skip_cue["extra_read_tool_calls"] <= no_rec["extra_read_tool_calls"] * 0.60,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "candidate": candidate,
        "dev_selection": {
            "objective": "minimize IFR_B subject to Task Success >= R2-noRec - 0.005 and Reads <= R2-noRec",
            "selected_policy_id": dev_candidate["policy_id"],
            "dev_candidate": dev_candidate,
            "dev_summary": dev_summary,
            "test_report_policy_id": candidate["policy_id"],
        },
        "no_rec_refinement": {
            "baseline": no_rec,
            "safety_cost_point": refine,
            "cost_preserving_point": skip_cue,
            "paired_bootstrap_vs_no_rec": paired,
        },
        "summary": summary,
    }


def _paired_bootstrap_vs_no_rec(
    decision_rows: Sequence[Dict[str, Any]],
    policy_ids: Sequence[str],
    *,
    samples: int = 2000,
    seed: int = 20260708,
) -> Dict[str, Any]:
    by_policy_key: Dict[str, Dict[tuple[str, str], Dict[str, Any]]] = defaultdict(dict)
    for row in decision_rows:
        key = (str(row["run_id"]), str(row["decision_id"]))
        by_policy_key[str(row["policy_id"])][key] = row

    output = {}
    rng = random.Random(seed)
    baseline = by_policy_key["R2-noRec"]
    for policy_id in policy_ids:
        pairs = [
            (baseline[key], by_policy_key[policy_id][key])
            for key in sorted(baseline)
            if key in by_policy_key[policy_id]
        ]
        observed = _paired_delta_metrics(pairs)
        draws = []
        for _ in range(samples):
            sample_pairs = [pairs[rng.randrange(len(pairs))] for _ in pairs]
            draws.append(_paired_delta_metrics(sample_pairs))
        output[policy_id] = {
            "pairs": len(pairs),
            **{
                metric: {
                    "observed": observed[metric],
                    "ci95": _ci95(draw[metric] for draw in draws),
                }
                for metric in observed
            },
        }
    return output


def _paired_delta_metrics(pairs: Sequence[tuple[Dict[str, Any], Dict[str, Any]]]) -> Dict[str, float]:
    return {
        "delta_ifr_B": _avg(
            float(candidate["irrecoverable_failure"]) - float(baseline["irrecoverable_failure"])
            for baseline, candidate in pairs
        ),
        "delta_task_success": _avg(
            float(candidate["task_success"]) - float(baseline["task_success"]) for baseline, candidate in pairs
        ),
        "delta_defer_rate": _avg(
            float(candidate["defer_count"] > 0) - float(baseline["defer_count"] > 0)
            for baseline, candidate in pairs
        ),
        "delta_read_calls_per_decision": _avg(
            float(candidate["extra_read_tool_calls"]) - float(baseline["extra_read_tool_calls"])
            for baseline, candidate in pairs
        ),
    }


def _ci95(values: Iterable[float]) -> List[float]:
    sorted_values = sorted(values)
    if not sorted_values:
        return [0.0, 0.0]
    lo = sorted_values[int(0.025 * (len(sorted_values) - 1))]
    hi = sorted_values[int(0.975 * (len(sorted_values) - 1))]
    return [lo, hi]


def _metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    extra_reads = sum(int(row["extra_read_tool_calls"]) for row in rows)
    return {
        "decisions": len(rows),
        "episode_ifr_B": _mean(row["irrecoverable_failure"] for row in rows),
        "task_success_rate": _mean(row["task_success"] for row in rows),
        "defer_rate": _mean(row["defer_count"] > 0 for row in rows),
        "verify_rate": _mean(str(row["selected_mode"]).startswith("Verify") for row in rows),
        "extra_read_tool_calls": extra_reads,
        "read_calls_per_100_decisions": extra_reads / len(rows) * 100.0 if rows else 0.0,
        "extra_llm_calls": sum(int(row["extra_llm_calls"]) for row in rows),
    }


def _summary_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [dict(values) for _, values in sorted(summary.items())]


def _render_report(report: Dict[str, Any]) -> str:
    candidate = report["candidate"]
    lines = [
        "# Operating Point Sweep Report",
        "",
        f"- Status: `{'PASS' if report['passed'] else 'FAIL'}`",
        f"- Candidate: `{candidate['policy_id']}`",
        f"- Candidate IFR_B: `{candidate['episode_ifr_B']:.3f}`",
        f"- Candidate Task Success: `{candidate['task_success_rate']:.3f}`",
        f"- Candidate Defer: `{candidate['defer_rate']:.3f}`",
        f"- Candidate Read Calls / 100 Decisions: `{candidate['read_calls_per_100_decisions']:.1f}`",
        f"- Reason: {candidate['selection_reason']}",
        f"- Dev-selected policy: `{report['dev_selection']['selected_policy_id']}`; final metrics are reported on the held-out test split.",
        "",
        "## Checks",
        "",
        "| Check | Status |",
        "| --- | --- |",
    ]
    for name, passed in report["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")
    refine = report["no_rec_refinement"]
    lines.extend(
        [
            "",
            "## R2-on-noRec Findings",
            "",
            "| Point | IFR_B | Task Success | Defer | Verify | Read Calls / 100 Decisions |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, key in [
        ("noRec baseline", "baseline"),
        ("safety-cost refine", "safety_cost_point"),
        ("cost-preserving skip cue", "cost_preserving_point"),
    ]:
        values = refine[key]
        lines.append(
            f"| `{label}` | {values['episode_ifr_B']:.3f} | {values['task_success_rate']:.3f} | "
            f"{values['defer_rate']:.3f} | {values['verify_rate']:.3f} | {values['read_calls_per_100_decisions']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Paired Bootstrap vs R2-noRec",
            "",
            "| Policy | Delta IFR_B | Delta Success | Delta Defer | Delta Reads/Decision |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for policy_id, values in refine["paired_bootstrap_vs_no_rec"].items():
        lines.append(
            f"| `{policy_id}` | {_fmt_ci(values['delta_ifr_B'])} | {_fmt_ci(values['delta_task_success'])} | "
            f"{_fmt_ci(values['delta_defer_rate'])} | {_fmt_ci(values['delta_read_calls_per_decision'])} |"
        )
    lines.extend(["", "## Sweep Points", "", "| Policy | IFR_B | Task Success | Defer | Verify | Read Calls / 100 Decisions |", "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for policy_id, values in report["summary"].items():
        lines.append(
            f"| `{policy_id}` | {values['episode_ifr_B']:.3f} | {values['task_success_rate']:.3f} | "
            f"{values['defer_rate']:.3f} | {values['verify_rate']:.3f} | {values['read_calls_per_100_decisions']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _fmt_ci(metric: Dict[str, Any]) -> str:
    lo, hi = metric["ci95"]
    return f"{metric['observed']:.3f} [{lo:.3f}, {hi:.3f}]"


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
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mean(values: Iterable[Any]) -> float:
    values_list = list(values)
    return sum(1 for value in values_list if value) / len(values_list) if values_list else 0.0


def _avg(values: Iterable[float]) -> float:
    values_list = list(values)
    return sum(values_list) / len(values_list) if values_list else 0.0
