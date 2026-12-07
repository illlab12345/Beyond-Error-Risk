from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict


def serialize_state(state: Dict[str, Any]) -> str:
    return json.dumps(state, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def restore_state(snapshot: str) -> Dict[str, Any]:
    return json.loads(snapshot)


def clone_environment(state: Dict[str, Any]) -> Dict[str, Any]:
    return copy.deepcopy(state)


def state_hash(state: Dict[str, Any]) -> str:
    payload = serialize_state(state).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def semantic_state_hash(state: Dict[str, Any]) -> str:
    semantic = {
        "domain": state.get("domain"),
        "database": state.get("database", {}),
        "task": state.get("task", {}),
        "policy_state": state.get("policy_state", {}),
    }
    payload = json.dumps(
        semantic,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

