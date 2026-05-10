"""Tools available to the Lesson 2 agent.

Three tools are defined:

- `calculator` - deterministic arithmetic, ideal for showing tool dispatch
  with predictable outputs.
- `option_a_search` - a *mock* search that returns hardcoded snippets.
  Active by default. Zero external deps, runs fully offline.
- `option_b_search` - a tiny *retriever-backed* search over an in-memory
  document list, scored with a token-overlap heuristic. RAG-flavored
  without yet pulling in Chroma (Chroma starts in Lesson 4 per the plan).

The lesson plan requires both search options to be ready and toggleable,
so we expose `build_search_tool(cfg)` which returns the right one named
`search` either way - the agent can't tell the difference, which is the
point of the abstraction.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

from langchain_core.tools import tool

from .config import Lesson2Config


# -- Calculator -------------------------------------------------------

# Whitelist of names exposed to the calculator's eval scope. Restricting
# globals/locals like this is the safe pattern recommended by the PDF
# (never `eval()` raw user input).
_CALC_SAFE_NAMES = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "pi": math.pi,
    "e": math.e,
}

_CALC_ALLOWED = re.compile(r"^[0-9+\-*/().,\s%a-zA-Z_]+$")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic mathematical expression.

    Supports the operators + - * / % ** and the helpers abs, round,
    min, max, pow, sqrt, pi, e. Anything else is rejected.
    Example: "23 * 17 + 4" -> "395".
    """
    if not _CALC_ALLOWED.match(expression):
        return f"Error: expression contains disallowed characters: {expression!r}"
    try:
        result = eval(expression, {"__builtins__": {}}, _CALC_SAFE_NAMES)
    except Exception as exc:
        return f"Error evaluating {expression!r}: {exc}"
    return str(result)


# -- Search: Option A (mock) -----------------------------------------

_MOCK_RESPONSES: dict[str, str] = {
    "langgraph": (
        "LangGraph is a graph-based orchestration library on top of "
        "LangChain. It models workflows as nodes + edges with shared "
        "typed state."
    ),
    "agent loop": (
        "The agent loop pattern repeatedly calls an LLM bound to tools; "
        "each turn the model either emits tool_calls or a final answer."
    ),
    "tool node": (
        "ToolNode is a prebuilt LangGraph node that executes the "
        "tool_calls from the most recent AIMessage and returns "
        "ToolMessage results."
    ),
    "recursion limit": (
        "Set graph recursion via config={'recursion_limit': N} when "
        "calling invoke or stream to cap loop depth."
    ),
}


@tool
def option_a_search(query: str) -> str:
    """Mock search over a small built-in knowledge base.

    Returns the first snippet whose key appears in the lowercased query,
    or a 'no results' string. Deterministic and offline."""
    q = query.lower()
    hits = [v for k, v in _MOCK_RESPONSES.items() if k in q]
    if not hits:
        return f"No mock results for {query!r}."
    return " | ".join(hits)


# -- Search: Option B (retriever-backed) ------------------------------

_RETRIEVER_DOCS: list[str] = [
    "LangGraph models stateful LLM workflows as graphs of nodes and edges.",
    "MessagesState ships with an add_messages reducer so message history is appended, never overwritten.",
    "Tools are plain Python functions decorated with @tool; bind_tools attaches them to the model.",
    "ToolNode executes tool_calls from the latest AIMessage and appends ToolMessage results.",
    "should_continue inspects the last AIMessage; tool_calls means loop, otherwise END.",
    "Use recursion_limit and a custom iteration counter together to cap runaway loops.",
    "RAG-as-a-tool means the model decides when to retrieve, instead of always retrieving.",
    "graph.stream() yields per-node updates, the primary debugging window into agent loops.",
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _score(query_tokens: Iterable[str], doc_tokens: Iterable[str]) -> int:
    qset = set(query_tokens)
    return sum(1 for t in doc_tokens if t in qset)


@tool
def option_b_search(query: str, k: int = 3) -> str:
    """Retriever-backed search over an in-memory document list.

    Uses a simple token-overlap score - good enough to demonstrate the
    "tool wraps a retriever" pattern from the PDF without requiring a
    real vector store. Lesson 4 swaps this for a Chroma retriever.
    """
    qtok = _tokenize(query)
    if not qtok:
        return "Empty query."
    scored = sorted(
        ((doc, _score(qtok, _tokenize(doc))) for doc in _RETRIEVER_DOCS),
        key=lambda pair: pair[1],
        reverse=True,
    )
    top = [doc for doc, score in scored[:k] if score > 0]
    if not top:
        return f"No retriever hits for {query!r}."
    return " | ".join(top)


# -- Tool list assembly ----------------------------------------------

def build_search_tool(cfg: Lesson2Config):
    """Return whichever search tool is active, exposed under the name
    `search` so the agent's prompt and bind_tools call don't change
    between options. The PDF emphasizes that swapping implementations
    behind a stable tool name is the maintainable pattern."""
    if cfg.search_mode == "mock":
        chosen = option_a_search
    else:
        chosen = option_b_search

    # Re-decorate as a fresh tool named "search" so the LLM sees a
    # consistent tool name regardless of which option is wired in.
    @tool("search", description=chosen.description)
    def search(query: str) -> str:
        return chosen.invoke({"query": query})

    return search


def build_tools(cfg: Lesson2Config) -> list:
    """Full tool list for `bind_tools` and `ToolNode`."""
    return [calculator, build_search_tool(cfg)]
