from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .config import Lesson4Config
from .lesson5_modules import feedback_apply_node, human_review_node, quality_gate_enhanced
from .nodes import (
    error_node,
    final_node,
    general_node,
    input_guard_node,
    make_tool_node,
    normalize_tool_output_node,
    option_a_rule_router,
    option_b_llm_router,
    quality_gate_node,
    rag_draft_node,
    rag_retrieve_node,
    rerank_node,
    tool_agent_node,
    unsupported_node,
)
from .routes import (
    route_after_input_guard,
    route_from_router,
    route_quality_for_lesson5,
    route_tool_loop,
)
from .state import FinalAssistantState


def build_graph(cfg: Lesson4Config):
    builder = StateGraph(FinalAssistantState)
    builder.add_node("input_guard", input_guard_node)
    builder.add_node(
        "router",
        (lambda s: option_a_rule_router(s)) if cfg.router_mode == "rule" else (lambda s: option_b_llm_router(s, cfg)),
    )
    builder.add_node("general", lambda s: general_node(s, cfg))
    builder.add_node("rag_retrieve", lambda s: rag_retrieve_node(s, cfg))
    builder.add_node("rerank", rerank_node)
    builder.add_node("rag_draft", lambda s: rag_draft_node(s, cfg))
    builder.add_node("tool_agent", lambda s: tool_agent_node(s, cfg))
    builder.add_node("tools", make_tool_node())
    builder.add_node("normalize", normalize_tool_output_node)
    if cfg.review_enabled:
        builder.add_node("quality", lambda s: quality_gate_enhanced(s, cfg))
    else:
        builder.add_node("quality", quality_gate_node)
    builder.add_node("final", final_node)
    builder.add_node("unsupported", unsupported_node)
    builder.add_node("error", error_node)
    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        route_after_input_guard,
        {"router": "router", "unsupported": "unsupported", "error": "error"},
    )
    builder.add_conditional_edges(
        "router",
        route_from_router,
        {
            "general": "general",
            "rag": "rag_retrieve",
            "tool": "tool_agent",
            "unsupported": "unsupported",
            "error": "error",
        },
    )
    builder.add_edge("general", "quality")
    builder.add_edge("rag_retrieve", "rerank")
    builder.add_edge("rerank", "rag_draft")
    builder.add_edge("rag_draft", "quality")

    builder.add_conditional_edges(
        "tool_agent",
        route_tool_loop,
        {"tools": "tools", "normalize": "normalize"},
    )
    builder.add_edge("tools", "tool_agent")
    builder.add_edge("normalize", "quality")

    if cfg.review_enabled:
        builder.add_node("review", human_review_node)
        builder.add_node("feedback", feedback_apply_node)
        builder.add_conditional_edges("quality", route_quality_for_lesson5, {"review": "review", "final": "final"})
        builder.add_edge("review", "feedback")
        builder.add_edge("feedback", "final")
    else:
        builder.add_edge("quality", "final")

    builder.add_edge("final", END)
    builder.add_edge("unsupported", END)
    builder.add_edge("error", END)

    checkpointer = None
    if cfg.review_enabled:
        connection = sqlite3.connect(cfg.sqlite_path, check_same_thread=False)
        checkpointer = SqliteSaver(connection)
    return builder.compile(checkpointer=checkpointer)

