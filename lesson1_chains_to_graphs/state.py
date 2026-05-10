"""Typed state for the Lesson 1 request router.

Follows the PDF's state-design rules: one field per purpose, Optional
for fields populated during execution, role-named keys.
"""
from __future__ import annotations

from typing import Optional, TypedDict


class GraphState(TypedDict):
    user_input: str
    intent: Optional[str]
    response: Optional[str]


def initial_state(user_input: str) -> GraphState:
    """Build a fully-populated initial state so `invoke()` never sees
    a missing key."""
    return GraphState(
        user_input=user_input,
        intent=None,
        response=None,
    )
