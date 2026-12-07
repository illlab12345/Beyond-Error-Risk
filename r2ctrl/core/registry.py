from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

from r2ctrl.core.types import ToolKind, ToolSpec, VerifierSpec


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"


def load_tool_registry(path: Path | None = None) -> Dict[str, ToolSpec]:
    registry_path = path or CONFIG_DIR / "tool_registry.json"
    raw_tools = json.loads(registry_path.read_text(encoding="utf-8"))
    specs: Dict[str, ToolSpec] = {}
    for item in raw_tools:
        spec = ToolSpec(
            name=item["name"],
            domain=item["domain"],
            kind=ToolKind(item["kind"]),
            resource_type=item["resource_type"],
            mutating=item["mutating"],
            risk_tags=item.get("risk_tags", []),
            description=item.get("description", ""),
        )
        specs[spec.name] = spec
    return specs


def load_verifier_registry(path: Path | None = None) -> Dict[str, VerifierSpec]:
    registry_path = path or CONFIG_DIR / "verifier_registry.json"
    raw_verifiers = json.loads(registry_path.read_text(encoding="utf-8"))
    specs: Dict[str, VerifierSpec] = {}
    for item in raw_verifiers:
        spec = VerifierSpec(
            name=item["name"],
            domain=item["domain"],
            tool_name=item["tool_name"],
            verifies=item.get("verifies", []),
            description=item.get("description", ""),
        )
        specs[spec.name] = spec
    return specs


def admissible_verifiers(
    domain: str,
    tool_call_name: str,
    verifiers: Dict[str, VerifierSpec] | None = None,
) -> List[VerifierSpec]:
    registry = verifiers or load_verifier_registry()
    return [
        spec
        for spec in registry.values()
        if spec.domain == domain and tool_call_name in spec.verifies
    ]


def tools_for_domain(
    domain: str,
    tools: Dict[str, ToolSpec] | None = None,
) -> Iterable[ToolSpec]:
    registry = tools or load_tool_registry()
    return (spec for spec in registry.values() if spec.domain == domain)

