from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from r2ctrl.stage2.scenario_factory import decision_rows_from_scenarios, generate_stage2_scenarios
from r2ctrl.stage4.evaluate import (
    DEFAULT_FAMILY_SCALES,
    DEFAULT_SEEDS,
    _family_domains,
    _resampled_family_split,
    _rows_for_split,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper_acceptance"


def _values(rows: list[dict], field: str) -> set[str]:
    if field == "family":
        return {row["family_id"] for row in rows}
    if field == "context":
        return {str(row["state"].get("conversation", [""])[0]) for row in rows}
    if field == "tool":
        return {row["candidate_action"]["tool_name"] for row in rows}
    if field == "goal":
        return {str(row["state"].get("task", {}).get("goal", {}).get("type")) for row in rows}
    if field == "entity":
        return {
            str(value)
            for row in rows
            for key, value in row["candidate_action"].get("args", {}).items()
            if key.endswith("_id")
        }
    if field == "regime":
        return {row["regime"] for row in rows}
    raise ValueError(field)


def main() -> None:
    decisions = decision_rows_from_scenarios(generate_stage2_scenarios())
    domains = _family_domains(decisions)
    fields = ["family", "context", "tool", "goal", "entity", "regime"]
    shared_all_three = {field: 0 for field in fields}
    overlap_violations = {"family": 0, "context": 0, "decision": 0}
    runs = 0
    for scale in DEFAULT_FAMILY_SCALES:
        for seed in DEFAULT_SEEDS:
            split = _resampled_family_split(domains, seed=seed, family_scale=scale)
            rows = _rows_for_split(decisions, split)
            runs += 1
            for field in fields:
                sets = [_values(rows[name], field) for name in ["train", "dev", "test"]]
                if set.intersection(*sets):
                    shared_all_three[field] += 1
            overlap_violations["family"] += sum(
                len(split[a] & split[b]) for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]
            )
            contexts = {name: _values(rows[name], "context") for name in rows}
            overlap_violations["context"] += sum(
                len(contexts[a] & contexts[b])
                for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]
            )
            ids = {name: {row["decision_id"] for row in rows[name]} for name in rows}
            overlap_violations["decision"] += sum(
                len(ids[a] & ids[b]) for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]
            )

    report = {
        "runs": runs,
        "split_unit": "family_id = domain + context/task template + candidate write tool",
        "grouping_rule": "all state regimes, scenario variants, and action perturbations derived from one family stay in one split",
        "overlap_violations": overlap_violations,
        "runs_with_dimension_shared_across_train_dev_test": shared_all_three,
        "predictor_input_policy": {
            "excluded": ["family_id", "split", "regime", "oracle labels", "state.database", "state.task.goal"],
            "included": ["domain", "candidate tool and arguments", "uncertainty", "tool-history count", "visible context tokens"],
        },
        "interpretation": {
            "strictly_held_out": ["family_id", "base context/task template", "all derivatives of the held-out family"],
            "not_a_holdout_dimension": ["domain", "tool schema", "broad goal type", "database entity identifier", "state regime"],
            "recommended_name": "held-out context/task-family split",
            "do_not_call": "entity-disjoint or tool-schema-disjoint split",
        },
    }
    report["checks"] = {
        "family_id_disjoint": overlap_violations["family"] == 0,
        "decision_id_disjoint": overlap_violations["decision"] == 0,
        "raw_context_string_disjoint": overlap_violations["context"] == 0,
    }
    report["grouped_family_split_passed"] = (
        report["checks"]["family_id_disjoint"] and report["checks"]["decision_id_disjoint"]
    )
    report["strict_semantic_template_split_passed"] = all(report["checks"].values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split_audit.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({
        "grouped_family_split_passed": report["grouped_family_split_passed"],
        "strict_semantic_template_split_passed": report["strict_semantic_template_split_passed"],
        "runs": runs,
        "shared": shared_all_three,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
