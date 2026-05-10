"""Graph builder for Lesson 2.

Architecture (matches `plan.md`):
    START -> agent -> {tools | END}
                         ^         |
                         +---------+
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from .config import Lesson2Config
from .nodes import make_agent_node
from .routes import should_continue
from .state import AgentState
from .tools import build_tools


def build_graph(cfg: Lesson2Config):
    """Compile and return the agent-loop graph."""
    tools = build_tools(cfg)
    agent_node = make_agent_node(cfg, tools)
    tool_node = ToolNode(tools)

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "end": END},
    )
    builder.add_edge("tools", "agent")

    return builder.compile()
