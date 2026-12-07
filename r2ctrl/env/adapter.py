from __future__ import annotations

from typing import Any, Dict, Protocol

from r2ctrl.core.types import ToolCall, ToolResult
from r2ctrl.env.snapshot import clone_environment, restore_state, serialize_state, state_hash
from r2ctrl.env.toy_env import execute_tool


class EnvironmentAdapter(Protocol):
    """Minimal interface required by Stage 0 validation and the recovery oracle."""

    name: str

    def execute_tool(self, state: Dict[str, Any], call: ToolCall) -> ToolResult:
        ...

    def serialize_state(self, state: Dict[str, Any]) -> str:
        ...

    def restore_state(self, snapshot: str) -> Dict[str, Any]:
        ...

    def clone_environment(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ...

    def state_hash(self, state: Dict[str, Any]) -> str:
        ...


class ToyEnvironmentAdapter:
    name = "toy"

    def execute_tool(self, state: Dict[str, Any], call: ToolCall) -> ToolResult:
        return execute_tool(state, call)

    def serialize_state(self, state: Dict[str, Any]) -> str:
        return serialize_state(state)

    def restore_state(self, snapshot: str) -> Dict[str, Any]:
        return restore_state(snapshot)

    def clone_environment(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return clone_environment(state)

    def state_hash(self, state: Dict[str, Any]) -> str:
        return state_hash(state)

