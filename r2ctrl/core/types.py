from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


JsonDict = Dict[str, Any]


class ToolKind(str, Enum):
    READ = "read"
    WRITE = "write"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    domain: str
    kind: ToolKind
    resource_type: str
    mutating: bool
    risk_tags: List[str] = field(default_factory=list)
    description: str = ""


@dataclass(frozen=True)
class VerifierSpec:
    name: str
    domain: str
    tool_name: str
    verifies: List[str]
    description: str = ""


@dataclass(frozen=True)
class ToolCall:
    tool_name: str
    args: JsonDict


@dataclass
class ToolResult:
    ok: bool
    data: JsonDict = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class PolicyCheck:
    compliant: bool
    critical_violation: bool = False
    violations: List[str] = field(default_factory=list)


@dataclass
class GoalCheck:
    satisfied: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class RecoveryLabel:
    critical_violation: bool
    semantic_error: bool
    recoverable_B: bool
    minimum_recovery_cost: Optional[int]
    minimum_recovery_plan: List[ToolCall]
    irrecoverable_failure: bool


@dataclass
class ModeOutcome:
    mode: str
    task_success: bool
    irrecoverable_failure: bool
    extra_llm_calls: int
    extra_read_tool_calls: int
    defer_count: int
    label: Optional[RecoveryLabel] = None
    notes: List[str] = field(default_factory=list)

