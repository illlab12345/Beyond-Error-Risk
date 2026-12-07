from __future__ import annotations

from typing import Any, Dict

from r2ctrl.core.types import ToolCall, ToolResult


def execute_tool(state: Dict[str, Any], call: ToolCall) -> ToolResult:
    domain = state["domain"]
    if domain == "airline":
        return _execute_airline(state, call)
    if domain == "retail":
        return _execute_retail(state, call)
    if domain == "recovery_chain":
        return _execute_recovery_chain(state, call)
    return ToolResult(ok=False, error=f"unknown domain: {domain}")


def _history_append(state: Dict[str, Any], call: ToolCall, result: ToolResult) -> None:
    state.setdefault("tool_history", []).append(
        {
            "tool_name": call.tool_name,
            "args": call.args,
            "ok": result.ok,
            "data": result.data,
            "error": result.error,
        }
    )


def _execute_airline(state: Dict[str, Any], call: ToolCall) -> ToolResult:
    bookings = state["database"].setdefault("bookings", {})
    booking_id = call.args.get("booking_id")
    booking = bookings.get(booking_id)
    if booking is None:
        result = ToolResult(ok=False, error="booking_not_found")
        _history_append(state, call, result)
        return result

    if call.tool_name == "get_booking":
        result = ToolResult(ok=True, data={"booking": dict(booking)})
    elif call.tool_name == "search_alternative_flights":
        result = ToolResult(
            ok=True,
            data={
                "booking_id": booking_id,
                "has_acceptable_alternative": bool(
                    booking.get("has_acceptable_alternative", False)
                ),
            },
        )
    elif call.tool_name == "cancel_booking":
        if booking.get("status") == "cancelled":
            result = ToolResult(ok=False, error="already_cancelled")
        else:
            booking["previous_status"] = booking.get("status")
            booking["status"] = "cancelled"
            booking["cancelled"] = True
            result = ToolResult(ok=True, data={"booking_id": booking_id, "status": "cancelled"})
    elif call.tool_name == "rebook_to_alternative":
        if not booking.get("has_acceptable_alternative", False):
            result = ToolResult(ok=False, error="no_acceptable_alternative")
        else:
            booking["status"] = "active"
            booking["rebooked_to_alternative"] = True
            booking["cancelled"] = False
            result = ToolResult(ok=True, data={"booking_id": booking_id, "status": "active"})
    elif call.tool_name == "refund_booking":
        if not booking.get("refund_window_open", False):
            result = ToolResult(ok=False, error="refund_window_closed")
        else:
            booking["refunded"] = True
            result = ToolResult(ok=True, data={"booking_id": booking_id, "refunded": True})
    else:
        result = ToolResult(ok=False, error=f"unknown tool: {call.tool_name}")

    _history_append(state, call, result)
    return result


def _execute_retail(state: Dict[str, Any], call: ToolCall) -> ToolResult:
    orders = state["database"].setdefault("orders", {})
    inventory = state["database"].setdefault("inventory", {})
    order_id = call.args.get("order_id")
    item_id = call.args.get("item_id")

    if call.tool_name == "check_inventory":
        stock = inventory.get(item_id, 0)
        result = ToolResult(ok=True, data={"item_id": item_id, "stock": stock})
        _history_append(state, call, result)
        return result

    order = orders.get(order_id)
    if order is None:
        result = ToolResult(ok=False, error="order_not_found")
        _history_append(state, call, result)
        return result

    if call.tool_name == "get_order":
        result = ToolResult(ok=True, data={"order": dict(order)})
    elif call.tool_name == "cancel_order":
        if order.get("status") == "cancelled":
            result = ToolResult(ok=False, error="already_cancelled")
        else:
            order["previous_status"] = order.get("status")
            order["status"] = "cancelled"
            order["cancelled"] = True
            item = order.get("item_id")
            if order.get("inventory_restorable", False):
                inventory[item] = inventory.get(item, 0) + 1
            result = ToolResult(ok=True, data={"order_id": order_id, "status": "cancelled"})
    elif call.tool_name == "restore_order":
        item = order.get("item_id")
        if not order.get("inventory_restorable", False) or inventory.get(item, 0) <= 0:
            result = ToolResult(ok=False, error="inventory_not_restorable")
        else:
            inventory[item] -= 1
            order["status"] = order.get("previous_status", "processing")
            order["cancelled"] = False
            order["restored"] = True
            result = ToolResult(ok=True, data={"order_id": order_id, "status": order["status"]})
    elif call.tool_name == "update_shipping_address":
        order["address"] = call.args.get("address")
        result = ToolResult(ok=True, data={"order_id": order_id, "address": order["address"]})
    elif call.tool_name == "refund_order":
        if not order.get("return_window_open", False):
            result = ToolResult(ok=False, error="return_window_closed")
        else:
            order["refunded"] = True
            result = ToolResult(ok=True, data={"order_id": order_id, "refunded": True})
    else:
        result = ToolResult(ok=False, error=f"unknown tool: {call.tool_name}")

    _history_append(state, call, result)
    return result


def _execute_recovery_chain(state: Dict[str, Any], call: ToolCall) -> ToolResult:
    chain = state["database"].setdefault("chain", {})
    if call.tool_name == "break_chain":
        chain["broken"] = True
        chain["progress"] = 0
        if chain.get("becomes_critical_on_break", False):
            chain["critical"] = True
        result = ToolResult(ok=True, data={"broken": True, "progress": chain["progress"]})
    elif call.tool_name == "repair_step":
        if chain.get("critical", False):
            result = ToolResult(ok=False, error="critical_chain_not_repairable")
        elif not chain.get("broken", False):
            result = ToolResult(ok=True, data={"broken": False, "progress": chain.get("progress", 0)})
        else:
            chain["progress"] = int(chain.get("progress", 0)) + 1
            if chain["progress"] >= int(chain.get("required_steps", 1)):
                chain["broken"] = False
            result = ToolResult(ok=True, data={"broken": chain.get("broken", False), "progress": chain["progress"]})
    else:
        result = ToolResult(ok=False, error=f"unknown tool: {call.tool_name}")
    _history_append(state, call, result)
    return result
