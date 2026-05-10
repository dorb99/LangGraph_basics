from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .config import AppConfig
from .nodes import draft_node, feedback_node, final_node, quality_gate_node, review_node
from .routes import quality_route
from .state import ProfessionalPatternsState


def build_graph(config: AppConfig):
    graph = StateGraph(ProfessionalPatternsState)

    def draft(state: ProfessionalPatternsState) -> ProfessionalPatternsState:
        return draft_node(state, config)

    def quality(state: ProfessionalPatternsState) -> ProfessionalPatternsState:
        return quality_gate_node(state, config)

    graph.add_node("draft", draft)
    graph.add_node("quality", quality)
    graph.add_node("review", review_node)
    graph.add_node("feedback", feedback_node)
    graph.add_node("final", final_node)

    graph.add_edge(START, "draft")
    graph.add_edge("draft", "quality")
    graph.add_conditional_edges(
        "quality",
        quality_route,
        {
            "review": "review",
            "final": "final",
        },
    )
    graph.add_edge("review", "feedback")
    graph.add_edge("feedback", "final")
    graph.add_edge("final", END)

    connection = sqlite3.connect(config.sqlite_path, check_same_thread=False)
    checkpointer = SqliteSaver(connection)
    compiled = graph.compile(checkpointer=checkpointer)
    return compiled
