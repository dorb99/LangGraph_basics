"""
Architecture:
    START -> parse -> classify -> {billing | technical | sales | default} -> END
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .config import Lesson1Config
from .nodes import (
    handle_billing,
    handle_default,
    handle_sales,
    handle_technical,
    make_option_b_classify_intent,
    option_a_classify_intent,
    parse_input,
)
from .routes import route_by_intent
from .state import GraphState


def build_graph(cfg: Lesson1Config):
    """Compile and return the request-router graph for the given config.

    The classifier node is selected once at build time so the graph
    structure stays identical across Option A and Option B — the lesson's
    central point about LangGraph's modularity."""
    if cfg.classifier_mode == "rule":
        classify_node = option_a_classify_intent
    else:
        classify_node = make_option_b_classify_intent(cfg)

    builder = StateGraph(GraphState)
    builder.add_node("parse", parse_input)
    builder.add_node("classify", classify_node)
    builder.add_node("handle_billing", handle_billing)
    builder.add_node("handle_technical", handle_technical)
    builder.add_node("handle_sales", handle_sales)
    builder.add_node("handle_default", handle_default)

    builder.add_edge(START, "parse")
    builder.add_edge("parse", "classify")
    builder.add_conditional_edges(
        "classify",
        route_by_intent,
        {
            "billing": "handle_billing",
            "technical": "handle_technical",
            "sales": "handle_sales",
            "default": "handle_default",
        },
    )
    builder.add_edge("handle_billing", END)
    builder.add_edge("handle_technical", END)
    builder.add_edge("handle_sales", END)
    builder.add_edge("handle_default", END)

    return builder.compile()
