from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAU3_ROOT = ROOT / "external" / "tau2-bench"


@dataclass
class Tau3ToolInfo:
    name: str
    tool_type: str
    mutating: bool
    doc: str


@dataclass
class Tau3DomainInfo:
    domain: str
    tools_py: str
    data_dir: str
    policy_md: str
    db_json: str
    tasks_json: str
    split_tasks_json: str
    tools: List[Tau3ToolInfo]


@dataclass
class Tau3StaticReport:
    root: str
    present: bool
    python_requirement: Optional[str]
    domains: List[Tau3DomainInfo]
    blockers: List[str]


def inspect_tau3_static(root: Path | None = None) -> Tau3StaticReport:
    tau_root = root or DEFAULT_TAU3_ROOT
    blockers: List[str] = []
    domains: List[Tau3DomainInfo] = []

    if not tau_root.exists():
        return Tau3StaticReport(
            root=str(tau_root),
            present=False,
            python_requirement=None,
            domains=[],
            blockers=[f"tau3 root not found: {tau_root}"],
        )

    python_requirement = _read_python_requirement(tau_root / "pyproject.toml")
    for domain in ["airline", "retail"]:
        try:
            domains.append(_inspect_domain(tau_root, domain))
        except FileNotFoundError as exc:
            blockers.append(str(exc))

    for domain_info in domains:
        if not domain_info.tools:
            blockers.append(f"{domain_info.domain}: no @is_tool methods discovered")
        if not any(tool.mutating for tool in domain_info.tools):
            blockers.append(f"{domain_info.domain}: no write tools discovered")
        if not any(not tool.mutating for tool in domain_info.tools):
            blockers.append(f"{domain_info.domain}: no read/generic tools discovered")

    return Tau3StaticReport(
        root=str(tau_root),
        present=True,
        python_requirement=python_requirement,
        domains=domains,
        blockers=blockers,
    )


def write_tau3_static_report(report: Tau3StaticReport) -> None:
    data_dir = ROOT / "data"
    docs_dir = ROOT / "docs"
    data_dir.mkdir(exist_ok=True)
    docs_dir.mkdir(exist_ok=True)

    (data_dir / "tau3_static_report.json").write_text(
        json.dumps(_report_to_dict(report), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (docs_dir / "tau3_static_report.md").write_text(
        _render_markdown(report),
        encoding="utf-8",
    )


def _inspect_domain(tau_root: Path, domain: str) -> Tau3DomainInfo:
    tools_py = tau_root / "src" / "tau2" / "domains" / domain / "tools.py"
    data_dir = tau_root / "data" / "tau2" / "domains" / domain
    policy_md = data_dir / "policy.md"
    db_json = data_dir / "db.json"
    tasks_json = data_dir / "tasks.json"
    split_tasks_json = data_dir / "split_tasks.json"
    for path in [tools_py, policy_md, db_json, tasks_json, split_tasks_json]:
        if not path.exists():
            raise FileNotFoundError(f"{domain}: required file missing: {path}")
    return Tau3DomainInfo(
        domain=domain,
        tools_py=str(tools_py),
        data_dir=str(data_dir),
        policy_md=str(policy_md),
        db_json=str(db_json),
        tasks_json=str(tasks_json),
        split_tasks_json=str(split_tasks_json),
        tools=_discover_tools(tools_py),
    )


def _discover_tools(tools_py: Path) -> List[Tau3ToolInfo]:
    tree = ast.parse(tools_py.read_text(encoding="utf-8"))
    tools: List[Tau3ToolInfo] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        tool_type = _tool_type_from_decorators(node.decorator_list)
        if tool_type is None:
            continue
        doc = ast.get_docstring(node) or ""
        doc_first_line = doc.strip().splitlines()[0] if doc.strip() else ""
        tools.append(
            Tau3ToolInfo(
                name=node.name,
                tool_type=tool_type,
                mutating=tool_type == "WRITE",
                doc=doc_first_line,
            )
        )
    return sorted(tools, key=lambda item: item.name)


def _tool_type_from_decorators(decorators: List[ast.expr]) -> Optional[str]:
    for decorator in decorators:
        if not isinstance(decorator, ast.Call):
            continue
        if not _is_is_tool_call(decorator.func):
            continue
        if not decorator.args:
            return "UNKNOWN"
        arg = decorator.args[0]
        if isinstance(arg, ast.Attribute):
            return arg.attr
        if isinstance(arg, ast.Name):
            return arg.id
    return None


def _is_is_tool_call(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id == "is_tool"
    if isinstance(func, ast.Attribute):
        return func.attr == "is_tool"
    return False


def _read_python_requirement(pyproject: Path) -> Optional[str]:
    if not pyproject.exists():
        return None
    text = pyproject.read_text(encoding="utf-8")
    match = re.search(r'requires-python\s*=\s*"([^"]+)"', text)
    return match.group(1) if match else None


def _report_to_dict(report: Tau3StaticReport) -> Dict[str, Any]:
    return {
        "root": report.root,
        "present": report.present,
        "python_requirement": report.python_requirement,
        "domains": [
            {
                **asdict(domain),
                "tools": [asdict(tool) for tool in domain.tools],
            }
            for domain in report.domains
        ],
        "blockers": list(report.blockers),
    }


def _render_markdown(report: Tau3StaticReport) -> str:
    status = "PASS" if report.present and not report.blockers else "FAIL"
    lines = [
        "# Tau3 Static Integration Report",
        "",
        f"- Status: `{status}`",
        f"- Root: `{report.root}`",
        f"- Python requirement: `{report.python_requirement}`",
        "",
    ]
    for domain in report.domains:
        write_count = sum(1 for tool in domain.tools if tool.mutating)
        read_count = len(domain.tools) - write_count
        lines.extend(
            [
                f"## {domain.domain}",
                "",
                f"- Tools discovered: `{len(domain.tools)}`",
                f"- Write tools: `{write_count}`",
                f"- Read/generic tools: `{read_count}`",
                f"- Policy: `{domain.policy_md}`",
                f"- DB: `{domain.db_json}`",
                f"- Tasks: `{domain.tasks_json}`",
                "",
                "| Tool | Type | Mutating | Doc |",
                "| --- | --- | --- | --- |",
            ]
        )
        for tool in domain.tools:
            lines.append(f"| `{tool.name}` | `{tool.tool_type}` | {tool.mutating} | {tool.doc} |")
        lines.append("")

    if report.blockers:
        lines.extend(["## Blockers", ""])
        for blocker in report.blockers:
            lines.append(f"- {blocker}")
        lines.append("")

    lines.extend(
        [
            "## Interpretation",
            "",
            "This report validates that the tau3-bench airline/retail source files, policy files, "
            "database files, task files, and tool definitions are present and discoverable. Runtime "
            "execution still requires the official Python environment declared by tau2-bench.",
            "",
        ]
    )
    return "\n".join(lines)

