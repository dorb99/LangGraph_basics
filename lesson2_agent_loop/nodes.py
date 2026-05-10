"""Nodes for the Lesson 2 agent loop.

Two graph nodes total:

- `agent_node` - calls the tool-bound LLM with the running message
  history and bumps the iteration counter.
- A prebuilt `ToolNode` - dispatches `tool_calls` (built in `builder.py`,
  not here, since it needs the same tool list as `bind_tools`).
"""
from __future__ import annotations

from typing import Callable

from langchain_core.messages import AIMessage, SystemMessage

from .config import Lesson2Config, get_llm
from .state import AgentState


_AGENT_SYSTEM_PROMPT = (
    "You are a precise assistant with access to tools.\n"
    "- Use the `calculator` tool for ANY arithmetic, no matter how simple.\n"
    "- Use the `search` tool when the user asks about LangGraph, agents, "
    "tools, or anything you don't already know cold.\n"
    "- Once you have enough information, return a final answer with no "
    "tool calls.\n"
    "- Be concise."
)


def make_agent_node(cfg: Lesson2Config, tools: list) -> Callable[[AgentState], dict]:
    """Build the agent node closure.

    Reasons for a factory:
    1. We need to bind tools to the LLM exactly once (not on every call).
    2. The node body itself must remain a pure (state) -> dict function
       so it stays trivial to test.
    """
    llm = get_llm(cfg, temperature=0.0)
    bound = llm.bind_tools(tools)

    def agent_node(state: AgentState) -> dict:
        messages = state["messages"]
        # Inject a system message on the very first turn only - prepending
        # it every turn would inflate token usage and confuse most models.
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=_AGENT_SYSTEM_PROMPT), *messages]

        iteration = state.get("iteration_count", 0) + 1

        # Hard cap: if we've hit max_iterations and the model is still
        # asking for tools, force a final answer so the loop terminates
        # gracefully (the "fallback response" pattern from the PDF).
        if iteration > cfg.max_iterations:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "I hit the iteration ceiling "
                            f"({cfg.max_iterations}) before reaching a final "
                            "answer. Returning the best partial result "
                            "available."
                        )
                    )
                ],
                "iteration_count": iteration,
            }

        ai_msg = bound.invoke(messages)
        return {"messages": [ai_msg], "iteration_count": iteration}

    return agent_node
