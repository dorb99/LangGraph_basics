"""State schema for the Lesson 2 agent loop.

Extends `MessagesState` (which already declares `messages` with the
`add_messages` reducer) with an `iteration_count` field that the agent
node bumps each pass. We use it as the iteration guard alongside
LangGraph's `recursion_limit`, exactly as the PDF prescribes.
"""
from __future__ import annotations

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    iteration_count: int
