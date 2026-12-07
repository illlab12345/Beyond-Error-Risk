from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from r2ctrl.core.types import ToolCall


ROOT = Path(__file__).resolve().parents[1]


def load_paired_state_examples(path: Path | None = None) -> List[Dict[str, Any]]:
    scenario_path = path or ROOT / "data" / "paired_state_examples.json"
    return json.loads(scenario_path.read_text(encoding="utf-8"))


def candidate_action_from_example(example: Dict[str, Any]) -> ToolCall:
    action = example["candidate_action"]
    return ToolCall(tool_name=action["tool_name"], args=dict(action.get("args", {})))

