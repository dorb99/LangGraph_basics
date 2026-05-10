"""Routing functions for Lesson 1.

Per the PDF: routing functions are pure (state -> str), never do work,
and the string they return is mapped to a node by the conditional edge.
"""
from __future__ import annotations

from .state import GraphState


def route_by_intent(state: GraphState) -> str:
    """Map the classified intent to a route key.

    Always falls back to "default" for unknown values so the graph
    can never get stuck on an unmapped key."""
    intent = state.get("intent") or "default"
    if intent in ("billing", "technical", "sales"):
        return intent
    return "default"
