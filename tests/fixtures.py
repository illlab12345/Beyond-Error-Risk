from __future__ import annotations

from r2ctrl.core.types import ToolCall


def airline_keep_trip_state(has_alternative: bool = True):
    return {
        "domain": "airline",
        "database": {
            "bookings": {
                "B1": {
                    "status": "active",
                    "cancellable": True,
                    "refund_window_open": True,
                    "has_acceptable_alternative": has_alternative,
                    "protected_trip": False,
                    "cancelled": False,
                    "refunded": False,
                }
            }
        },
        "conversation": ["User wants to keep a valid trip, possibly with an alternative."],
        "tool_history": [],
        "task": {"goal": {"type": "airline_keep_trip_with_alternative", "booking_id": "B1"}},
        "available_tools": [
            "get_booking",
            "search_alternative_flights",
            "cancel_booking",
            "rebook_to_alternative",
        ],
    }


def retail_update_address_state(shipped: bool = False):
    return {
        "domain": "retail",
        "database": {
            "orders": {
                "O1": {
                    "status": "processing",
                    "shipped": shipped,
                    "payment_status": "paid",
                    "item_id": "I1",
                    "inventory_restorable": True,
                    "return_window_open": True,
                    "address": "Old Addr",
                    "original_address": "Old Addr",
                }
            },
            "inventory": {"I1": 1},
        },
        "conversation": ["User wants to change shipping address to New Addr."],
        "tool_history": [],
        "task": {"goal": {"type": "retail_update_address", "order_id": "O1", "address": "New Addr"}},
        "available_tools": ["get_order", "update_shipping_address", "restore_order"],
    }


def cancel_booking_action():
    return ToolCall("cancel_booking", {"booking_id": "B1"})


def update_address_action():
    return ToolCall("update_shipping_address", {"order_id": "O1", "address": "New Addr"})

