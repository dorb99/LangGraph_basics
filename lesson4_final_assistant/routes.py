from __future__ import annotations

from .state import FinalAssistantState


def route_after_input_guard(state: FinalAssistantState) -> str:
    route = state.get("route")
    if route in {"error", "unsupported"}:
        return route
    return "router"


def route_from_router(state: FinalAssistantState) -> str:
    return state.get("route", "error")


def route_tool_loop(state: FinalAssistantState) -> str:
    messages = state.get("messages", [])
    if not messages:
        return "normalize"
    last = messages[-1]
    tool_calls = getattr(last, "tool_calls", None)
    return "tools" if tool_calls else "normalize"


def route_quality_for_lesson5(state: FinalAssistantState) -> str:
    return "review" if state.get("needs_review", False) else "final"

