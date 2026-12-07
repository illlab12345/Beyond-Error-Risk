from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List


ROOT = Path(__file__).resolve().parents[2]
STAGE2_DIR = ROOT / "data" / "stage2"
DOCS_DIR = ROOT / "docs"
ROLL_OUT = STAGE2_DIR / "llm_base_rollout_decision_points.jsonl"
SUMMARY_OUT = STAGE2_DIR / "llm_base_rollout_summaries.jsonl"
REPORT_JSON = STAGE2_DIR / "stage25_report.json"
REPORT_MD = DOCS_DIR / "stage25_report.md"


def run_stage25(
    *,
    min_points: int = 100,
    min_per_domain: int = 25,
    min_successful_rollouts: int = 20,
    max_infra_failure_rate: float = 0.8,
) -> Dict[str, Any]:
    DOCS_DIR.mkdir(exist_ok=True)
    STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    rows = _read_jsonl(ROLL_OUT) if ROLL_OUT.exists() else []
    summaries = _read_jsonl(SUMMARY_OUT) if SUMMARY_OUT.exists() else []
    report = _build_report(
        rows,
        summaries,
        min_points=min_points,
        min_per_domain=min_per_domain,
        min_successful_rollouts=min_successful_rollouts,
        max_infra_failure_rate=max_infra_failure_rate,
    )
    REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    REPORT_MD.write_text(_render_report(report), encoding="utf-8")
    return report


def _build_report(
    rows: List[Dict[str, Any]],
    summaries: List[Dict[str, Any]],
    *,
    min_points: int,
    min_per_domain: int,
    min_successful_rollouts: int,
    max_infra_failure_rate: float,
) -> Dict[str, Any]:
    point_domains = Counter(str(row.get("domain")) for row in rows)
    point_models = Counter(str(row.get("base_agent_model")) for row in rows)
    candidate_tools = Counter(str((row.get("candidate_action") or {}).get("tool_name")) for row in rows)
    source_ok = all(row.get("source") == "real_tau3_environment_llm_base_agent" for row in rows)
    successful = [row for row in summaries if row.get("status") == "ok"]
    failed = [row for row in summaries if row.get("status") == "failed"]
    failure_rate = len(failed) / len(summaries) if summaries else 1.0
    cost = round(sum(float(row.get("cost", 0.0) or 0.0) for row in successful), 8)
    reward_values = [float(row.get("reward")) for row in successful if row.get("reward") is not None]
    checks = {
        "llm_rollout_file_present": bool(rows),
        "llm_source_only": source_ok,
        f"decision_points_at_least_{min_points}": len(rows) >= min_points,
        "airline_domain_coverage": point_domains.get("airline", 0) >= min_per_domain,
        "retail_domain_coverage": point_domains.get("retail", 0) >= min_per_domain,
        f"successful_rollouts_at_least_{min_successful_rollouts}": len(successful) >= min_successful_rollouts,
        "infra_failure_rate_bounded": failure_rate <= max_infra_failure_rate,
        "candidate_tool_diversity_at_least_4": len(candidate_tools) >= 4,
        "model_recorded": bool(point_models),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "thresholds": {
            "min_points": min_points,
            "min_per_domain": min_per_domain,
            "min_successful_rollouts": min_successful_rollouts,
            "max_infra_failure_rate": max_infra_failure_rate,
        },
        "counts": {
            "decision_points": len(rows),
            "summaries": len(summaries),
            "successful_rollouts": len(successful),
            "failed_rollouts": len(failed),
            "failure_rate": failure_rate,
            "total_cost_usd_estimate": cost,
            "domains": dict(point_domains),
            "models": dict(point_models),
            "candidate_tools": dict(candidate_tools),
        },
        "quality": {
            "mean_reward": _mean(reward_values),
            "decision_points_per_successful_rollout": len(rows) / len(successful) if successful else 0.0,
            "top_errors": _top_errors(failed),
        },
    }


def _top_errors(rows: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    counter: Counter[str] = Counter()
    for row in rows:
        key = str(row.get("error_type") or "unknown")
        counter[key] += 1
    return dict(counter.most_common(8))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _render_report(report: Dict[str, Any]) -> str:
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        "# Stage 2.5 Report",
        "",
        f"- Status: `{status}`",
        f"- LLM decision points: `{report['counts']['decision_points']}`",
        f"- Successful rollouts: `{report['counts']['successful_rollouts']}`",
        f"- Failed rollouts: `{report['counts']['failed_rollouts']}`",
        f"- Failure rate: `{report['counts']['failure_rate']:.3f}`",
        f"- Estimated rollout cost USD: `{report['counts']['total_cost_usd_estimate']}`",
        "",
        "## Checks",
        "",
        "| Check | Status |",
        "| --- | --- |",
    ]
    for name, passed in report["checks"].items():
        lines.append(f"| `{name}` | {'PASS' if passed else 'FAIL'} |")

    lines.extend(["", "## Coverage", "", "| Item | Count |", "| --- | ---: |"])
    for domain, count in sorted(report["counts"]["domains"].items()):
        lines.append(f"| domain `{domain}` | {count} |")
    for model, count in sorted(report["counts"]["models"].items()):
        lines.append(f"| model `{model}` | {count} |")
    for tool, count in sorted(report["counts"]["candidate_tools"].items()):
        lines.append(f"| tool `{tool}` | {count} |")

    lines.extend(["", "## Quality", ""])
    lines.append(f"- Mean rollout reward: `{report['quality']['mean_reward']:.3f}`")
    lines.append(
        "- Decision points per successful rollout: "
        f"`{report['quality']['decision_points_per_successful_rollout']:.3f}`"
    )
    if report["quality"]["top_errors"]:
        lines.extend(["", "## Top Errors", "", "| Error | Count |", "| --- | ---: |"])
        for error, count in report["quality"]["top_errors"].items():
            lines.append(f"| `{error}` | {count} |")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Stage 2.5 is a credibility gate before full Stage 3 experiments. It requires real "
            "LLM-generated base-agent write decisions, domain coverage, bounded infrastructure "
            "failure rate, and explicit rollout accounting. Failing this gate means Stage 3 "
            "results should not be treated as paper-ready evidence.",
            "",
        ]
    )
    return "\n".join(lines)
