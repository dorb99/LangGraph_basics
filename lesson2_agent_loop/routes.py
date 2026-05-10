"""Routing for the Lesson 2 agent loop.

`should_continue` is the conditional edge that closes the loop. It is
intentionally tiny and side-effect-free - the PDF is explicit that
routing functions never do work, only inspect state."""
from __future__ import annotations

from langchain_core.messages import AIMessage

from .state import AgentState


def should_continue(state: AgentState) -> str:
    """Route to "tools" if the latest AIMessage requested tool calls,
    otherwise to "end"."""
    messages = state.get("messages", [])
    if not messages:
        return "end"
    last = messages[-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return "end"
