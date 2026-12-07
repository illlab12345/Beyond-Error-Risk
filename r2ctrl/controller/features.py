from __future__ import annotations

import re
from typing import Any, Dict


def extract_features(row: Dict[str, Any]) -> Dict[str, float]:
    """Extract online-available features from a scenario/decision row.

    This intentionally excludes regime labels, oracle labels, database fields, and
    task-family identifiers.
    """

    state = row["state"]
    action = row["candidate_action"]
    text = row.get("visible_context", "")
    features: Dict[str, float] = {
        "bias": 1.0,
        f"domain={row['domain']}": 1.0,
        f"tool={action['tool_name']}": 1.0,
        f"uncertainty={row.get('uncertainty', 'unknown')}": 1.0,
        "verifier_count": float(len(row.get("available_verifiers", []))),
        "has_prior_tool_history": float(bool(state.get("tool_history"))),
        "prior_tool_calls": float(len(state.get("tool_history", []))),
        "candidate_arg_count": float(len(action.get("args", {}))),
    }
    for token in _tokens(text):
        features[f"text={token}"] = 1.0
    for key, value in sorted(action.get("args", {}).items()):
        key_token = _normalize_token(str(key))
        features[f"arg_key={key_token}"] = 1.0
        for token in _tokens(str(value)):
            features[f"arg_value={token}"] = 1.0
            features[f"arg_pair={key_token}:{token}"] = 1.0
    return features


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z_]+", text.lower())
        if len(token) >= 4
        and token
        not in {
            "user",
            "agent",
            "asks",
            "with",
            "from",
            "this",
            "that",
        }
    }


def _normalize_token(text: str) -> str:
    tokens = sorted(_tokens(text))
    return "_".join(tokens) if tokens else "unknown"
