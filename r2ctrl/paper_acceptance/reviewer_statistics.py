from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, Iterable, Mapping, Sequence


METRICS = {
    "uif": "irrecoverable_failure",
    "task_success": "task_success",
    "defer_rate": "deferred",
    "reads_per_decision": "reads",
}

COMPARISONS = [
    ("R2", "Direct-IF MLP"),
    ("R2", "Risk-only"),
    ("R2", "Multi-task direct head"),
    ("R2", "Multi-task factorized"),
    ("Multi-task factorized", "Multi-task direct head"),
    ("R2", "Visible-context only"),
    ("R2", "R2 canonical verifier"),
]

PREDICTION_COMPARISONS = [
    ("R2", "Direct-IF MLP", "if"),
    ("R2", "Multi-task direct head", "if"),
    ("Multi-task factorized", "Multi-task direct head", "if"),
]


def run_reviewer_statistics(
    rows: Sequence[Dict[str, Any]], *, samples: int = 1000
) -> Dict[str, Any]:
    comparisons = []
    family_rows = []
    seed_rows = []
    for target, baseline in COMPARISONS:
        paired = _paired_deltas(rows, target, baseline)
        if not paired:
            continue
        for scheme in ["family-cluster", "unique-decision", "hierarchical"]:
            draws = _bootstrap(paired, scheme=scheme, samples=samples, seed=_seed(target, baseline, scheme))
            observed = _mean_vectors(paired)
            comparisons.append(
                {
                    "comparison": f"{target} vs {baseline}",
                    "scheme": scheme,
                    "paired_rows": len(paired),
                    **{
                        f"delta_{metric}": observed[metric]
                        for metric in METRICS
                    },
                    **{
                        f"ci95_delta_{metric}": _ci(draw[metric] for draw in draws)
                        for metric in METRICS
                    },
                    **{
                        f"p_two_sided_{metric}": _two_sided_p(draw[metric] for draw in draws)
                        for metric in METRICS
                    },
                }
            )
        family_rows.extend(_group_differences(paired, "family_id", target, baseline))
        seed_rows.extend(_group_differences(paired, "run_id", target, baseline))

    return {
        "protocol": {
            "samples": samples,
            "pairing": "same run and unique decision",
            "family_cluster": "resample run-by-family clusters",
            "unique_decision": "average repeated runs per decision, then resample unique decisions",
            "hierarchical": "resample run, then family within run, then decision within family",
        },
        "comparisons": comparisons,
        "family_differences": family_rows,
        "seed_differences": seed_rows,
        "win_tie_loss": _win_tie_loss(family_rows),
    }


def run_prediction_statistics(
    rows: Sequence[Dict[str, Any]], *, samples: int = 1000
) -> Dict[str, Any]:
    """Paired cluster bootstrap for nonlinear prediction metrics."""

    comparisons = []
    for target, baseline, prediction_target in PREDICTION_COMPARISONS:
        paired = _paired_predictions(
            rows,
            target=target,
            baseline=baseline,
            prediction_target=prediction_target,
        )
        if not paired:
            continue
        for scheme in ["family-cluster", "hierarchical"]:
            draws = _prediction_bootstrap(
                paired,
                scheme=scheme,
                samples=samples,
                seed=_seed(target, baseline, prediction_target, scheme),
            )
            observed = _prediction_delta(paired)
            comparisons.append(
                {
                    "comparison": f"{target} vs {baseline}",
                    "target": prediction_target,
                    "scheme": scheme,
                    "paired_rows": len(paired),
                    **observed,
                    "ci95_delta_auprc": _ci(draw["delta_auprc"] for draw in draws),
                    "ci95_delta_ece": _ci(draw["delta_ece"] for draw in draws),
                    "p_two_sided_auprc": _two_sided_p(
                        draw["delta_auprc"] for draw in draws
                    ),
                    "p_two_sided_ece": _two_sided_p(
                        draw["delta_ece"] for draw in draws
                    ),
                }
            )
    return {
        "protocol": {
            "samples": samples,
            "pairing": "same run and unique decision",
            "family_cluster": "resample run-by-family clusters and recompute AUPRC/ECE",
            "hierarchical": "resample run and family, then recompute AUPRC/ECE",
            "ece_bins": 10,
        },
        "comparisons": comparisons,
    }


def _paired_deltas(
    rows: Sequence[Dict[str, Any]], target: str, baseline: str
) -> list[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["method"] in {target, baseline}:
            grouped[(row["run_id"], row["decision_id"])][row["method"]] = row
    output = []
    for (run_id, decision_id), methods in grouped.items():
        if target not in methods or baseline not in methods:
            continue
        left, right = methods[target], methods[baseline]
        output.append(
            {
                "run_id": run_id,
                "family_id": left["family_id"],
                "decision_id": decision_id,
                **{
                    metric: float(left[column]) - float(right[column])
                    for metric, column in METRICS.items()
                },
            }
        )
    return output


def _paired_predictions(
    rows: Sequence[Dict[str, Any]],
    *,
    target: str,
    baseline: str,
    prediction_target: str,
) -> list[Dict[str, Any]]:
    grouped: Dict[tuple[str, str], Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row.get("target") != prediction_target:
            continue
        if row["method"] in {target, baseline}:
            grouped[(row["run_id"], row["decision_id"])][row["method"]] = row
    output = []
    for (run_id, decision_id), methods in grouped.items():
        if target not in methods or baseline not in methods:
            continue
        left, right = methods[target], methods[baseline]
        output.append(
            {
                "run_id": run_id,
                "family_id": left["family_id"],
                "decision_id": decision_id,
                "label": int(left["label"]),
                "target_probability": float(left["probability"]),
                "baseline_probability": float(right["probability"]),
            }
        )
    return output


def _prediction_bootstrap(
    rows: Sequence[Dict[str, Any]], *, scheme: str, samples: int, seed: int
) -> list[Dict[str, float]]:
    rng = random.Random(seed)
    draws = []
    if scheme == "family-cluster":
        groups = _groups(rows, lambda row: f"{row['run_id']}|{row['family_id']}")
        units = list(groups.values())
        for _ in range(samples):
            sampled = [
                row
                for _ in units
                for row in units[rng.randrange(len(units))]
            ]
            draws.append(_prediction_delta(sampled))
        return draws
    if scheme != "hierarchical":
        raise ValueError(scheme)
    runs = _groups(rows, lambda row: row["run_id"])
    run_ids = list(runs)
    hierarchy = {
        run_id: list(_groups(run_rows, lambda row: row["family_id"]).values())
        for run_id, run_rows in runs.items()
    }
    for _ in range(samples):
        sampled = []
        for _ in run_ids:
            run_id = run_ids[rng.randrange(len(run_ids))]
            families = hierarchy[run_id]
            for _ in families:
                sampled.extend(families[rng.randrange(len(families))])
        draws.append(_prediction_delta(sampled))
    return draws


def _prediction_delta(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    from r2ctrl.paper_acceptance.evaluate import _auprc, _ece

    target = [(int(row["label"]), float(row["target_probability"])) for row in rows]
    baseline = [(int(row["label"]), float(row["baseline_probability"])) for row in rows]
    return {
        "delta_auprc": _auprc(target) - _auprc(baseline),
        "delta_ece": _ece(target) - _ece(baseline),
    }


def _bootstrap(
    rows: Sequence[Dict[str, Any]], *, scheme: str, samples: int, seed: int
) -> list[Dict[str, float]]:
    rng = random.Random(seed)
    if scheme == "family-cluster":
        groups = _groups(rows, lambda row: f"{row['run_id']}|{row['family_id']}")
        units = list(groups.values())
        return [
            _mean_vectors([row for _ in units for row in units[rng.randrange(len(units))]])
            for _ in range(samples)
        ]
    if scheme == "unique-decision":
        groups = _groups(rows, lambda row: row["decision_id"])
        units = [_mean_vectors(values) for values in groups.values()]
        return [
            _mean_vectors([units[rng.randrange(len(units))] for _ in units])
            for _ in range(samples)
        ]
    if scheme != "hierarchical":
        raise ValueError(scheme)

    runs = _groups(rows, lambda row: row["run_id"])
    run_ids = list(runs)
    hierarchy = {
        run_id: _groups(run_rows, lambda row: row["family_id"])
        for run_id, run_rows in runs.items()
    }
    draws = []
    for _ in range(samples):
        sampled_rows = []
        for _ in run_ids:
            run_id = run_ids[rng.randrange(len(run_ids))]
            families = list(hierarchy[run_id].values())
            for _ in families:
                decisions = families[rng.randrange(len(families))]
                sampled_rows.extend(
                    decisions[rng.randrange(len(decisions))] for _ in decisions
                )
        draws.append(_mean_vectors(sampled_rows))
    return draws


def _group_differences(
    rows: Sequence[Dict[str, Any]], key: str, target: str, baseline: str
) -> list[Dict[str, Any]]:
    grouped = _groups(rows, lambda row: row[key])
    output = []
    for value, selected in grouped.items():
        output.append(
            {
                "comparison": f"{target} vs {baseline}",
                key: value,
                "n": len(selected),
                **{f"delta_{metric}": number for metric, number in _mean_vectors(selected).items()},
            }
        )
    return output


def _win_tie_loss(rows: Sequence[Dict[str, Any]]) -> list[Dict[str, Any]]:
    grouped: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["comparison"]].append(row)
    output = []
    for comparison, selected in sorted(grouped.items()):
        for metric in METRICS:
            values = [float(row[f"delta_{metric}"]) for row in selected]
            lower_is_better = metric in {"uif", "defer_rate", "reads_per_decision"}
            wins = sum(value < -1e-12 if lower_is_better else value > 1e-12 for value in values)
            ties = sum(abs(value) <= 1e-12 for value in values)
            output.append(
                {
                    "comparison": comparison,
                    "metric": metric,
                    "wins": wins,
                    "ties": ties,
                    "losses": len(values) - wins - ties,
                }
            )
    return output


def _groups(
    rows: Sequence[Dict[str, Any]], key: Any
) -> Dict[str, list[Dict[str, Any]]]:
    output: Dict[str, list[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        output[str(key(row))].append(row)
    return output


def _mean_vectors(rows: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    return {
        metric: sum(float(row[metric]) for row in rows) / len(rows) if rows else 0.0
        for metric in METRICS
    }


def _ci(values: Iterable[float]) -> list[float]:
    ordered = sorted(values)
    if not ordered:
        return [0.0, 0.0]
    return [
        ordered[int(0.025 * (len(ordered) - 1))],
        ordered[int(0.975 * (len(ordered) - 1))],
    ]


def _two_sided_p(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 1.0
    nonnegative = (sum(value >= 0 for value in values) + 1) / (len(values) + 1)
    nonpositive = (sum(value <= 0 for value in values) + 1) / (len(values) + 1)
    return min(1.0, 2.0 * min(nonnegative, nonpositive))


def _seed(*parts: str) -> int:
    return 19001 + sum((index + 1) * ord(char) for index, char in enumerate("|".join(parts)))
