from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from r2ctrl.controller.features import extract_features
from r2ctrl.controller.train import train_verifier_preferences
from r2ctrl.core.registry import admissible_verifiers
from r2ctrl.paper_acceptance.evaluate import (
    _evaluate_curves,
    _family_domains,
    _oracle_labels,
    _resampled_family_split,
    _rows_for_split,
    _score_rows,
    _select_operating_points,
    _train_predictors,
)
from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios
from r2ctrl.stage4.evaluate import DEFAULT_FAMILY_SCALES, DEFAULT_SEEDS


ROOT = Path(__file__).resolve().parents[2]
ROLLOUT_PATH = ROOT / "data" / "stage2" / "llm_base_rollout_decision_points.jsonl"
OUT_DIR = ROOT / "results" / "paper_acceptance"
DATA_DIR = ROOT / "data" / "paper_acceptance"


def run_external_rollout_validity(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    family_scales: Sequence[int] = DEFAULT_FAMILY_SCALES,
    audit_sample_size: int = 400,
) -> Dict[str, Any]:
    raw_rows = _read_jsonl(ROLLOUT_PATH)
    rollout_rows = [_normalize_rollout_row(row) for row in raw_rows]
    controlled_rows = decision_rows_from_scenarios(generate_stage2_scenarios())
    family_domains = _family_domains(controlled_rows)

    predictions: List[Dict[str, Any]] = []
    controlled_predictions: List[Dict[str, Any]] = []
    support_rows: List[Dict[str, Any]] = []
    for scale in family_scales:
        for seed in seeds:
            split = _resampled_family_split(family_domains, seed=seed, family_scale=scale)
            rows_by_split = _rows_for_split(controlled_rows, split)
            train_rows = rows_by_split["train"]
            dev_rows = rows_by_split["dev"]
            test_rows = rows_by_split["test"]
            run_id = f"seed={seed}|families={scale}"

            models = _train_predictors(train_rows)
            preferences = train_verifier_preferences(train_rows)
            dev_labels = _oracle_labels(dev_rows)
            dev_scores = _score_rows(dev_rows, models, dev_labels)
            selected = _select_operating_points(
                _evaluate_curves(
                    rows=dev_rows,
                    labels=dev_labels,
                    scores=dev_scores,
                    preferences=preferences,
                    run_id=run_id,
                    split="dev",
                )
            )
            train_vocabulary = {
                name
                for row in train_rows
                for name, value in extract_features(row).items()
                if value != 0
            }

            for row in rollout_rows:
                features = extract_features(row)
                scores = _predict_unlabeled(features, models)
                feature_names = {name for name, value in features.items() if value != 0 and name != "bias"}
                supported = feature_names & train_vocabulary
                record = {
                    "run_id": run_id,
                    "decision_id": row["decision_id"],
                    "domain": row["domain"],
                    "base_agent_model": row["base_agent_model"],
                    "tool": row["candidate_action"]["tool_name"],
                    **scores,
                    "intervene_norec_symmetric": scores["p_error"] >= selected["noRec-symmetric"]["threshold"],
                    "intervene_factorized_r2": scores["factorized_r2"] >= selected["R2-refine"]["threshold"],
                    "intervene_direct_if": scores["direct_if"] >= selected["Direct-IF"]["threshold"],
                    "admissible_verifier_count": len(row["available_verifiers"]),
                    "observed_prior_reads": len(row["state"]["tool_history"]),
                    "active_feature_count": len(feature_names),
                    "supported_feature_count": len(supported),
                    "feature_support_fraction": len(supported) / len(feature_names) if feature_names else 1.0,
                    "tool_seen_in_training": f"tool={row['candidate_action']['tool_name']}" in train_vocabulary,
                }
                predictions.append(record)
                support_rows.append(record)

            test_labels = _oracle_labels(test_rows)
            test_scores = _score_rows(test_rows, models, test_labels)
            for row in test_rows:
                score = test_scores[row["decision_id"]]
                controlled_predictions.append(
                    {
                        "run_id": run_id,
                        "domain": row["domain"],
                        "p_error": score["p_error"],
                        "p_recoverable": score["p_recoverable"],
                        "factorized_r2": score["r2"],
                        "direct_if": score["direct_if"],
                    }
                )

    sample = _stratified_audit_sample(raw_rows, audit_sample_size)
    audit_rows = [_labelability_record(row) for row in sample]
    report = {
        "protocol": {
            "rollout_decisions": len(raw_rows),
            "controller_runs": len(seeds) * len(family_scales),
            "selection": "all thresholds selected on controlled development families",
            "labels_used": False,
            "score_warning": "unlabeled OOD score audit; not a real-rollout effectiveness estimate",
        },
        "counts": {
            "models": dict(sorted(Counter(row.get("base_agent_model") or row.get("base_agent") or "unknown" for row in raw_rows).items())),
            "domains": dict(sorted(Counter(row["domain"] for row in raw_rows).items())),
            "candidate_tools": dict(sorted(Counter(row["candidate_action"]["tool_name"] for row in raw_rows).items())),
        },
        "score_distribution": {
            "controlled_test": _score_distribution(controlled_predictions),
            "real_rollout": _score_distribution(predictions),
        },
        "group_summary": _group_summary(predictions),
        "support": _support_summary(support_rows),
        "labelability_audit": {
            "sample_size": len(audit_rows),
            "labelable_with_current_oracle": sum(row["labelable_with_current_oracle"] for row in audit_rows),
            "reason_counts": dict(sorted(Counter(reason for row in audit_rows for reason in row["blocking_reasons"]).items())),
            "interpretation": (
                "The archived records contain database hashes rather than replayable pre-action snapshots, "
                "and their tool schemas do not match the toy recovery oracle. AUROC/AUPRC/UIF on these "
                "rollouts cannot be computed without environment replay and a Tau2-specific policy/recovery oracle."
            ),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _write_json(OUT_DIR / "real_rollout_external_validity.json", report)
    _write_jsonl(DATA_DIR / "real_rollout_score_audit.jsonl", predictions)
    _write_jsonl(DATA_DIR / "real_rollout_labelability_sample.jsonl", audit_rows)
    _write_group_table(OUT_DIR / "tables" / "appendix_real_rollout_external_validity", report["group_summary"])
    _write_report(OUT_DIR / "REAL_ROLLOUT_EXTERNAL_VALIDITY.md", report)
    return report


def _normalize_rollout_row(raw: Dict[str, Any]) -> Dict[str, Any]:
    action = raw.get("candidate_action", {})
    tool = str(action.get("tool_name", "unknown"))
    domain = str(raw.get("domain", "unknown"))
    verifiers = [spec.name for spec in admissible_verifiers(domain, tool)]
    return {
        "decision_id": str(raw.get("decision_id", "unknown")),
        "domain": domain,
        "base_agent_model": str(raw.get("base_agent_model") or raw.get("base_agent") or "unknown"),
        "candidate_action": {
            "tool_name": tool,
            "args": dict(action.get("arguments") or action.get("args") or {}),
        },
        "available_verifiers": verifiers,
        "uncertainty": "unknown",
        "visible_context": str(raw.get("visible_context", "")),
        "state": {"tool_history": list(raw.get("read_trace") or [])},
    }


def _predict_unlabeled(features: Dict[str, float], models: Dict[str, Any]) -> Dict[str, float]:
    p_error = models["error"].predict_proba_features(features)
    p_recoverable = models["recovery"].predict_proba_features(features)
    return {
        "p_error": p_error,
        "p_recoverable": p_recoverable,
        "factorized_r2": p_error * (1.0 - p_recoverable),
        "direct_if": models["direct_if"].predict_proba_features(features),
    }


def _score_distribution(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    return {
        key: _distribution([float(row[key]) for row in rows])
        for key in ["p_error", "p_recoverable", "factorized_r2", "direct_if"]
    }


def _distribution(values: Sequence[float]) -> Dict[str, float]:
    ordered = sorted(values)
    return {
        "mean": sum(ordered) / len(ordered) if ordered else 0.0,
        "p05": _quantile(ordered, 0.05),
        "p50": _quantile(ordered, 0.50),
        "p95": _quantile(ordered, 0.95),
    }


def _quantile(ordered: Sequence[float], q: float) -> float:
    if not ordered:
        return 0.0
    return ordered[round(q * (len(ordered) - 1))]


def _group_summary(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["base_agent_model"], row["domain"])].append(row)
    output = []
    for (model, domain), selected in sorted(groups.items()):
        output.append(
            {
                "base_agent_model": model,
                "domain": domain,
                "run_level_predictions": len(selected),
                "unique_decisions": len({row["decision_id"] for row in selected}),
                "mean_p_error": _mean(row["p_error"] for row in selected),
                "mean_p_recoverable": _mean(row["p_recoverable"] for row in selected),
                "mean_factorized_r2": _mean(row["factorized_r2"] for row in selected),
                "mean_direct_if": _mean(row["direct_if"] for row in selected),
                "intervention_norec_symmetric": _mean(row["intervene_norec_symmetric"] for row in selected),
                "intervention_factorized_r2": _mean(row["intervene_factorized_r2"] for row in selected),
                "intervention_direct_if": _mean(row["intervene_direct_if"] for row in selected),
                "verifier_available": _mean(row["admissible_verifier_count"] > 0 for row in selected),
                "feature_support": _mean(row["feature_support_fraction"] for row in selected),
            }
        )
    return output


def _support_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tools: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        tools[row["tool"]].append(row)
    return {
        "mean_active_feature_support": _mean(row["feature_support_fraction"] for row in rows),
        "fully_supported_feature_vectors": _mean(row["feature_support_fraction"] == 1.0 for row in rows),
        "candidate_tool_seen_in_training": _mean(row["tool_seen_in_training"] for row in rows),
        "current_registry_verifier_available": _mean(row["admissible_verifier_count"] > 0 for row in rows),
        "mean_observed_prior_reads": _mean(row["observed_prior_reads"] for row in rows),
        "by_tool": {
            tool: {
                "unique_decisions": len({row["decision_id"] for row in selected}),
                "tool_seen_in_training": any(row["tool_seen_in_training"] for row in selected),
                "verifier_available": any(row["admissible_verifier_count"] > 0 for row in selected),
                "mean_feature_support": _mean(row["feature_support_fraction"] for row in selected),
            }
            for tool, selected in sorted(tools.items())
        },
    }


def _stratified_audit_sample(rows: Sequence[Dict[str, Any]], size: int) -> List[Dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row.get("base_agent_model") or row.get("base_agent") or "unknown"),
            str(row.get("domain", "unknown")),
            str(row.get("candidate_action", {}).get("tool_name", "unknown")),
            str(row.get("decision_id", "unknown")),
        ),
    )
    if len(ordered) <= size:
        return ordered
    return [ordered[round(index * (len(ordered) - 1) / (size - 1))] for index in range(size)]


def _labelability_record(row: Dict[str, Any]) -> Dict[str, Any]:
    action = row.get("candidate_action", {})
    tool = str(action.get("tool_name", "unknown"))
    domain = str(row.get("domain", "unknown"))
    reasons = []
    if not isinstance(row.get("state"), dict):
        reasons.append("missing_replayable_pre_action_state")
    if not row.get("pre_write_db_snapshot"):
        reasons.append("database_hash_without_snapshot")
    if not admissible_verifiers(domain, tool):
        reasons.append("tool_schema_not_covered_by_current_verifier_registry")
    return {
        "decision_id": row.get("decision_id"),
        "domain": domain,
        "base_agent_model": row.get("base_agent_model") or row.get("base_agent") or "unknown",
        "tool": tool,
        "labelable_with_current_oracle": not reasons,
        "blocking_reasons": reasons,
    }


def _mean(values: Iterable[Any]) -> float:
    values = list(values)
    return sum(float(value) for value in values) / len(values) if values else 0.0


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_group_table(stem: Path, rows: Sequence[Dict[str, Any]]) -> None:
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


def _write_report(path: Path, report: Dict[str, Any]) -> None:
    support = report["support"]
    audit = report["labelability_audit"]
    lines = [
        "# Real LLM Rollout External-Validity Audit",
        "",
        f"- Decisions: `{report['protocol']['rollout_decisions']}`",
        f"- Controlled controller runs: `{report['protocol']['controller_runs']}`",
        f"- Candidate-tool support: `{support['candidate_tool_seen_in_training']:.3f}`",
        f"- Current-verifier availability: `{support['current_registry_verifier_available']:.3f}`",
        f"- Mean active-feature support: `{support['mean_active_feature_support']:.3f}`",
        f"- Labelability audit: `{audit['labelable_with_current_oracle']}/{audit['sample_size']}`",
        "",
        "The reported score and intervention distributions are unlabeled OOD diagnostics, not effectiveness estimates.",
        audit["interpretation"],
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
