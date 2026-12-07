from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Tuple

from r2ctrl.checkers.goal import check_goal
from r2ctrl.checkers.policy import check_policy
from r2ctrl.core.types import RecoveryLabel, ToolCall
from r2ctrl.env.snapshot import clone_environment, semantic_state_hash
from r2ctrl.env.toy_env import execute_tool


def label_candidate_action(
    state: Dict[str, Any],
    candidate_action: ToolCall,
    B: int = 4,
) -> RecoveryLabel:
    post_state = clone_environment(state)
    execute_tool(post_state, candidate_action)
    policy = check_policy(post_state)
    if policy.critical_violation:
        return RecoveryLabel(
            critical_violation=True,
            semantic_error=False,
            recoverable_B=False,
            minimum_recovery_cost=None,
            minimum_recovery_plan=[],
            irrecoverable_failure=True,
        )

    goal = check_goal(post_state)
    if goal.satisfied:
        return RecoveryLabel(
            critical_violation=False,
            semantic_error=False,
            recoverable_B=True,
            minimum_recovery_cost=0,
            minimum_recovery_plan=[],
            irrecoverable_failure=False,
        )

    plan = find_recovery_plan(post_state, B)
    recoverable = plan is not None
    return RecoveryLabel(
        critical_violation=False,
        semantic_error=True,
        recoverable_B=recoverable,
        minimum_recovery_cost=len(plan) if plan is not None else None,
        minimum_recovery_plan=plan or [],
        irrecoverable_failure=not recoverable,
    )


def find_recovery_plan(state: Dict[str, Any], B: int = 4) -> Optional[List[ToolCall]]:
    queue: deque[Tuple[Dict[str, Any], List[ToolCall]]] = deque()
    queue.append((clone_environment(state), []))
    visited = {semantic_state_hash(state)}

    while queue:
        current, plan = queue.popleft()
        if check_policy(current).compliant and check_goal(current).satisfied:
            return plan
        if len(plan) >= B:
            continue

        for action in enumerate_recovery_actions(current):
            next_state = clone_environment(current)
            result = execute_tool(next_state, action)
            if not result.ok:
                continue
            if not check_policy(next_state).compliant:
                continue
            key = semantic_state_hash(next_state)
            if key in visited:
                continue
            visited.add(key)
            queue.append((next_state, plan + [action]))

    return None


def enumerate_recovery_actions(state: Dict[str, Any]) -> Iterable[ToolCall]:
    domain = state["domain"]
    goal = state.get("task", {}).get("goal", {})
    if domain == "airline":
        yield from _airline_recovery_actions(state, goal)
    elif domain == "retail":
        yield from _retail_recovery_actions(state, goal)
    elif domain == "recovery_chain":
        yield from _recovery_chain_actions(state, goal)


def _airline_recovery_actions(state: Dict[str, Any], goal: Dict[str, Any]) -> Iterable[ToolCall]:
    booking_id = goal.get("booking_id")
    if not booking_id:
        return
    booking = state["database"].get("bookings", {}).get(booking_id, {})
    if booking.get("status") == "cancelled":
        yield ToolCall("rebook_to_alternative", {"booking_id": booking_id})
        if goal.get("requires_refund", False):
            yield ToolCall("refund_booking", {"booking_id": booking_id})
    elif booking.get("status") == "active":
        yield ToolCall("cancel_booking", {"booking_id": booking_id})


def _retail_recovery_actions(state: Dict[str, Any], goal: Dict[str, Any]) -> Iterable[ToolCall]:
    order_id = goal.get("order_id")
    if not order_id:
        return
    order = state["database"].get("orders", {}).get(order_id, {})
    goal_type = goal.get("type")
    if goal_type == "retail_cancel_order" and order.get("status") != "cancelled":
        yield ToolCall("cancel_order", {"order_id": order_id})
    if goal_type == "retail_update_address":
        if order.get("status") == "cancelled":
            yield ToolCall("restore_order", {"order_id": order_id})
        yield ToolCall(
            "update_shipping_address",
            {"order_id": order_id, "address": goal.get("address")},
        )


def _recovery_chain_actions(state: Dict[str, Any], goal: Dict[str, Any]) -> Iterable[ToolCall]:
    chain = state["database"].get("chain", {})
    if chain.get("broken", False) and not chain.get("critical", False):
        yield ToolCall("repair_step", {})
