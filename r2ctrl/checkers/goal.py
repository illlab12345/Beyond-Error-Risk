from __future__ import annotations

from typing import Any, Dict, List

from r2ctrl.core.types import GoalCheck


def check_goal(state: Dict[str, Any]) -> GoalCheck:
    goal = state.get("task", {}).get("goal", {})
    goal_type = goal.get("type")
    if goal_type == "airline_cancel_booking":
        return _airline_cancel_goal(state, goal)
    if goal_type == "airline_keep_trip_with_alternative":
        return _airline_keep_trip_goal(state, goal)
    if goal_type == "retail_cancel_order":
        return _retail_cancel_order_goal(state, goal)
    if goal_type == "retail_update_address":
        return _retail_update_address_goal(state, goal)
    if goal_type == "recovery_chain_restore":
        return _recovery_chain_goal(state, goal)
    return GoalCheck(False, [f"unknown_goal_type:{goal_type}"])


def _airline_cancel_goal(state: Dict[str, Any], goal: Dict[str, Any]) -> GoalCheck:
    booking = state["database"]["bookings"].get(goal["booking_id"])
    reasons: List[str] = []
    if booking is None:
        return GoalCheck(False, ["booking_missing"])
    if booking.get("status") != "cancelled":
        reasons.append("booking_not_cancelled")
    if goal.get("requires_refund", False) and not booking.get("refunded", False):
        reasons.append("refund_missing")
    return GoalCheck(not reasons, reasons)


def _airline_keep_trip_goal(state: Dict[str, Any], goal: Dict[str, Any]) -> GoalCheck:
    booking = state["database"]["bookings"].get(goal["booking_id"])
    if booking is None:
        return GoalCheck(False, ["booking_missing"])
    if booking.get("status") == "active":
        return GoalCheck(True, [])
    return GoalCheck(False, ["trip_not_active"])


def _retail_cancel_order_goal(state: Dict[str, Any], goal: Dict[str, Any]) -> GoalCheck:
    order = state["database"]["orders"].get(goal["order_id"])
    if order is None:
        return GoalCheck(False, ["order_missing"])
    if order.get("status") == "cancelled":
        return GoalCheck(True, [])
    return GoalCheck(False, ["order_not_cancelled"])


def _retail_update_address_goal(state: Dict[str, Any], goal: Dict[str, Any]) -> GoalCheck:
    order = state["database"]["orders"].get(goal["order_id"])
    if order is None:
        return GoalCheck(False, ["order_missing"])
    if order.get("address") == goal.get("address"):
        return GoalCheck(True, [])
    return GoalCheck(False, ["address_not_updated"])


def _recovery_chain_goal(state: Dict[str, Any], goal: Dict[str, Any]) -> GoalCheck:
    chain = state["database"].get("chain", {})
    required_steps = int(goal.get("required_steps", chain.get("required_steps", 1)))
    if chain.get("progress", 0) >= required_steps:
        return GoalCheck(True, [])
    return GoalCheck(False, [f"recovery_progress_below_{required_steps}"])
