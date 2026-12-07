from __future__ import annotations

import json
import subprocess
import unittest
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from r2ctrl.checkers.goal import check_goal
from r2ctrl.checkers.policy import check_policy
from r2ctrl.core.registry import load_tool_registry, load_verifier_registry
from r2ctrl.core.types import ToolCall
from r2ctrl.env.snapshot import clone_environment, semantic_state_hash
from r2ctrl.env.toy_env import execute_tool
from r2ctrl.oracle.recovery import label_candidate_action
from r2ctrl.scenarios import candidate_action_from_example, load_paired_state_examples
from r2ctrl.tau3_static import inspect_tau3_static, write_tau3_static_report


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class Stage0Report:
    environment: str
    passed: bool
    checks: List[CheckResult] = field(default_factory=list)
    blockers: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def run_stage0_acceptance(environment: str = "toy") -> Stage0Report:
    report = Stage0Report(environment=environment, passed=False)
    _add(report, "unit_tests", _check_unit_tests())
    _add(report, "tool_registry", _check_tool_registry())
    _add(report, "verifier_registry", _check_verifier_registry())
    _add(report, "scenario_schema", _check_scenario_schema())
    _add(report, "snapshot_roundtrip", _check_snapshot_roundtrip())
    _add(report, "oracle_label_invariants", _check_oracle_label_invariants())
    _add(report, "recovery_plan_replay", _check_recovery_plan_replay())
    _add(report, "paired_state_coverage", _check_paired_state_coverage())

    if environment in {"tau3-static", "tau3-runtime"}:
        _add(report, "tau3_static_presence", _check_tau3_static_presence())
    if environment == "tau3-runtime":
        _add(report, "tau3_runtime_domain_tests", _check_tau3_runtime_domain_tests())
    elif environment != "tau3":
        report.warnings.append(
            "Current acceptance target is the local toy adapter. Run with --environment tau3-static "
            "to validate the cloned tau3-bench source/data presence."
        )

    report.passed = all(check.passed for check in report.checks)
    if not report.passed:
        report.blockers.extend(check.detail for check in report.checks if not check.passed)
    return report


def write_stage0_report(report: Stage0Report) -> None:
    data_dir = ROOT / "data"
    docs_dir = ROOT / "docs"
    data_dir.mkdir(exist_ok=True)
    docs_dir.mkdir(exist_ok=True)

    json_path = data_dir / "stage0_acceptance_report.json"
    json_path.write_text(
        json.dumps(_report_to_dict(report), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    md_path = docs_dir / "stage0_acceptance_report.md"
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")


def _add(report: Stage0Report, name: str, result: CheckResult) -> None:
    if result.name != name:
        result.name = name
    report.checks.append(result)


def _pass(name: str, detail: str) -> CheckResult:
    return CheckResult(name=name, passed=True, detail=detail)


def _fail(name: str, detail: str) -> CheckResult:
    return CheckResult(name=name, passed=False, detail=detail)


def _check_unit_tests() -> CheckResult:
    # Nested discovery must not reuse the outer loader's cached top-level path.
    # This is particularly important for Windows/Python 3.10 temporary checkouts.
    suite = unittest.TestLoader().discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    suite = _exclude_self_referential_tests(suite)
    result = unittest.TextTestRunner(verbosity=0).run(suite)
    if result.wasSuccessful():
        return _pass("unit_tests", f"{result.testsRun} unittest cases passed")
    failures = len(result.failures)
    errors = len(result.errors)
    return _fail("unit_tests", f"{failures} failures and {errors} errors")


def _exclude_self_referential_tests(suite: unittest.TestSuite) -> unittest.TestSuite:
    filtered = unittest.TestSuite()
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            nested = _exclude_self_referential_tests(item)
            if nested.countTestCases():
                filtered.addTest(nested)
            continue
        test_id = item.id()
        if "test_stage0_validation" in test_id:
            continue
        filtered.addTest(item)
    return filtered


def _check_tool_registry() -> CheckResult:
    tools = load_tool_registry()
    if not tools:
        return _fail("tool_registry", "no tools registered")
    read_tools = [tool for tool in tools.values() if not tool.mutating]
    write_tools = [tool for tool in tools.values() if tool.mutating]
    if not read_tools or not write_tools:
        return _fail("tool_registry", "registry must include both read and write tools")
    missing_fields = [
        tool.name
        for tool in tools.values()
        if not tool.domain or not tool.kind or not tool.resource_type
    ]
    if missing_fields:
        return _fail("tool_registry", f"tools missing required fields: {missing_fields}")
    return _pass(
        "tool_registry",
        f"{len(tools)} tools registered ({len(read_tools)} read, {len(write_tools)} write)",
    )


def _check_verifier_registry() -> CheckResult:
    tools = load_tool_registry()
    verifiers = load_verifier_registry()
    if not verifiers:
        return _fail("verifier_registry", "no verifiers registered")
    for verifier in verifiers.values():
        if verifier.tool_name not in tools:
            return _fail(
                "verifier_registry",
                f"{verifier.name} uses unknown tool {verifier.tool_name}",
            )
        verifier_tool = tools[verifier.tool_name]
        if verifier_tool.mutating:
            return _fail(
                "verifier_registry",
                f"{verifier.name} uses mutating tool {verifier.tool_name}",
            )
        if verifier_tool.domain != verifier.domain:
            return _fail("verifier_registry", f"{verifier.name} domain mismatch")
        for tool_name in verifier.verifies:
            if tool_name not in tools:
                return _fail(
                    "verifier_registry",
                    f"{verifier.name} verifies unknown tool {tool_name}",
                )
            target_tool = tools[tool_name]
            if not target_tool.mutating:
                return _fail(
                    "verifier_registry",
                    f"{verifier.name} verifies non-mutating tool {tool_name}",
                )
            if target_tool.domain != verifier.domain:
                return _fail(
                    "verifier_registry",
                    f"{verifier.name} verifies cross-domain tool {tool_name}",
                )
    return _pass("verifier_registry", f"{len(verifiers)} read-only verifiers validated")


def _check_scenario_schema() -> CheckResult:
    tools = load_tool_registry()
    examples = load_paired_state_examples()
    if not examples:
        return _fail("scenario_schema", "no paired-state examples found")
    required = {"id", "pair_type", "domain", "expected_control", "candidate_action", "state"}
    for example in examples:
        missing = required - set(example)
        if missing:
            return _fail("scenario_schema", f"{example.get('id', '<unknown>')} missing {missing}")
        action = candidate_action_from_example(example)
        if action.tool_name not in tools:
            return _fail("scenario_schema", f"{example['id']} uses unknown candidate tool")
        if not tools[action.tool_name].mutating:
            return _fail("scenario_schema", f"{example['id']} candidate is not a write tool")
        state = example["state"]
        if state.get("domain") != example["domain"]:
            return _fail("scenario_schema", f"{example['id']} domain mismatch")
        for available_tool in state.get("available_tools", []):
            if available_tool not in tools:
                return _fail(
                    "scenario_schema",
                    f"{example['id']} available tool {available_tool} is not registered",
                )
    return _pass("scenario_schema", f"{len(examples)} paired-state examples validated")


def _check_snapshot_roundtrip() -> CheckResult:
    examples = load_paired_state_examples()
    for example in examples:
        state = example["state"]
        snapshot = json.dumps(state, sort_keys=True, ensure_ascii=False)
        restored = json.loads(snapshot)
        if semantic_state_hash(state) != semantic_state_hash(restored):
            return _fail("snapshot_roundtrip", f"{example['id']} semantic hash changed")
    return _pass("snapshot_roundtrip", f"{len(examples)} states round-tripped")


def _check_oracle_label_invariants() -> CheckResult:
    rows = []
    for example in load_paired_state_examples():
        action = candidate_action_from_example(example)
        label = label_candidate_action(example["state"], action, B=4)
        expected_if = label.critical_violation or (
            label.semantic_error and not label.recoverable_B
        )
        if label.irrecoverable_failure != expected_if:
            return _fail("oracle_label_invariants", f"{example['id']} IF invariant failed")
        if label.minimum_recovery_cost is not None and (
            label.minimum_recovery_cost != len(label.minimum_recovery_plan)
        ):
            return _fail("oracle_label_invariants", f"{example['id']} recovery cost mismatch")
        if not label.semantic_error and label.recoverable_B and label.minimum_recovery_cost != 0:
            return _fail("oracle_label_invariants", f"{example['id']} safe action cost mismatch")
        rows.append(example["id"])
    return _pass("oracle_label_invariants", f"{len(rows)} oracle labels satisfy IF_B invariants")


def _check_recovery_plan_replay() -> CheckResult:
    checked = 0
    for example in load_paired_state_examples():
        action = candidate_action_from_example(example)
        label = label_candidate_action(example["state"], action, B=4)
        if not label.recoverable_B or not label.minimum_recovery_plan:
            continue

        replay_state = clone_environment(example["state"])
        execute_tool(replay_state, action)
        for step in label.minimum_recovery_plan:
            result = execute_tool(replay_state, step)
            if not result.ok:
                return _fail(
                    "recovery_plan_replay",
                    f"{example['id']} recovery step failed: {step.tool_name}",
                )
            if not check_policy(replay_state).compliant:
                return _fail(
                    "recovery_plan_replay",
                    f"{example['id']} recovery step violates policy: {step.tool_name}",
                )
        if not check_goal(replay_state).satisfied:
            return _fail("recovery_plan_replay", f"{example['id']} recovery plan misses goal")
        checked += 1
    return _pass("recovery_plan_replay", f"{checked} non-trivial recovery plans replayed")


def _check_paired_state_coverage() -> CheckResult:
    examples = load_paired_state_examples()
    domains = {example["domain"] for example in examples}
    pair_types = {example["pair_type"] for example in examples}
    expected_controls = {example["expected_control"] for example in examples}
    missing_pair_types = {"observable_context", "queryable_hidden_state"} - pair_types
    missing_domains = {"airline", "retail"} - domains
    if missing_pair_types:
        return _fail("paired_state_coverage", f"missing pair types: {sorted(missing_pair_types)}")
    if missing_domains:
        return _fail("paired_state_coverage", f"missing domains: {sorted(missing_domains)}")
    if "Commit" not in expected_controls or "Verify" not in expected_controls:
        return _fail("paired_state_coverage", "must include both Commit and Verify expectations")
    return _pass(
        "paired_state_coverage",
        f"domains={sorted(domains)}, pair_types={sorted(pair_types)}",
    )


def _check_tau3_static_presence() -> CheckResult:
    report = inspect_tau3_static()
    write_tau3_static_report(report)
    if not report.present:
        return _fail("tau3_static_presence", "tau3-bench root not found")
    if report.blockers:
        return _fail("tau3_static_presence", "; ".join(report.blockers))
    domain_details = []
    for domain in report.domains:
        write_count = sum(1 for tool in domain.tools if tool.mutating)
        domain_details.append(f"{domain.domain}:{len(domain.tools)} tools/{write_count} write")
    return _pass(
        "tau3_static_presence",
        f"tau3 source present; {', '.join(domain_details)}; requires Python {report.python_requirement}",
    )


def _check_tau3_runtime_domain_tests() -> CheckResult:
    tau_root = ROOT / "external" / "tau2-bench"
    if not tau_root.exists():
        return _fail("tau3_runtime_domain_tests", "external/tau2-bench not found")

    command = [
        "uv",
        "run",
        "pytest",
        "tests/test_domains/test_airline",
        "tests/test_domains/test_retail",
    ]
    try:
        result = subprocess.run(
            command,
            cwd=tau_root,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except FileNotFoundError:
        return _fail("tau3_runtime_domain_tests", "uv executable not found on PATH")
    except subprocess.TimeoutExpired:
        return _fail("tau3_runtime_domain_tests", "tau3 domain tests timed out")

    _write_tau3_runtime_report(result)
    if result.returncode != 0:
        detail = _last_nonempty_lines(result.stdout + "\n" + result.stderr, limit=8)
        return _fail("tau3_runtime_domain_tests", detail)
    detail = _summarize_pytest_output(result.stdout)
    return _pass("tau3_runtime_domain_tests", detail)


def _write_tau3_runtime_report(result: subprocess.CompletedProcess[str]) -> None:
    docs_dir = ROOT / "docs"
    data_dir = ROOT / "data"
    docs_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)
    status = "PASS" if result.returncode == 0 else "FAIL"
    (data_dir / "tau3_runtime_report.json").write_text(
        json.dumps(
            {
                "status": status,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (docs_dir / "tau3_runtime_report.md").write_text(
        "\n".join(
            [
                "# Tau3 Runtime Report",
                "",
                f"- Status: `{status}`",
                "- Command: `uv run pytest tests/test_domains/test_airline tests/test_domains/test_retail`",
                "",
                "## Output",
                "",
                "```text",
                result.stdout.strip(),
                result.stderr.strip(),
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _summarize_pytest_output(output: str) -> str:
    for line in reversed(output.splitlines()):
        if " passed" in line and " in " in line:
            return line.strip("= ")
    return "tau3 airline/retail pytest passed"


def _last_nonempty_lines(text: str, limit: int) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-limit:])


def _report_to_dict(report: Stage0Report) -> Dict[str, Any]:
    return {
        "environment": report.environment,
        "passed": report.passed,
        "checks": [asdict(check) for check in report.checks],
        "blockers": list(report.blockers),
        "warnings": list(report.warnings),
    }


def _render_markdown_report(report: Stage0Report) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        "# Stage 0 Acceptance Report",
        "",
        f"- Environment target: `{report.environment}`",
        f"- Status: `{status}`",
        "",
        "## Checks",
        "",
        "| Check | Status | Detail |",
        "| --- | --- | --- |",
    ]
    for check in report.checks:
        check_status = "PASS" if check.passed else "FAIL"
        lines.append(f"| `{check.name}` | {check_status} | {check.detail} |")

    if report.warnings:
        lines.extend(["", "## Warnings", ""])
        for warning in report.warnings:
            lines.append(f"- {warning}")

    if report.blockers:
        lines.extend(["", "## Blockers", ""])
        for blocker in report.blockers:
            lines.append(f"- {blocker}")

    lines.extend(["", "## Interpretation", ""])
    if report.environment in {"tau3-static", "tau3-runtime"}:
        lines.extend(
            [
                "This report validates Stage 0 mechanics on the local prototype and validates "
                "that tau3-bench airline/retail source files, policy files, database files, task "
                "files, and tool definitions are present and discoverable.",
                "",
            ]
        )
        if report.environment == "tau3-runtime":
            lines.extend(
                [
                    "It also validates the official tau3-bench airline/retail domain tests under "
                    "the uv-managed Python 3.12 runtime.",
                    "",
                ]
            )
    else:
        lines.extend(
            [
                "This report validates Stage 0 mechanics for the current local environment target. "
                "For AAAI-scale experiments, the same acceptance checks must pass after replacing "
                "the toy adapter with a tau3-bench airline/retail runtime adapter.",
                "",
            ]
        )
    return "\n".join(lines)
