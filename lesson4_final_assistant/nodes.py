from __future__ import annotations

from datetime import datetime

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode

from .config import Lesson4Config, get_llm
from .state import FinalAssistantState


def input_guard_node(state: FinalAssistantState) -> dict:
    text = state.get("user_input", "").strip()
    if not text:
        return {"route": "error", "error_message": "Input is empty."}
    if len(text) > 1200:
        return {"route": "unsupported", "final_response": "Input too long for this demo assistant."}
    return {}


def option_a_rule_router(state: FinalAssistantState) -> dict:
    text = state.get("user_input", "").lower()
    if any(k in text for k in ("error", "exception", "crash")):
        return {"route": "error"}
    if any(k in text for k in ("weather", "time", "calculate", "calc")):
        return {"route": "tool"}
    if any(k in text for k in ("document", "pdf", "source", "retrieve", "rag")):
        return {"route": "rag"}
    if any(k in text for k in ("hi", "hello", "what", "explain", "help")):
        return {"route": "general"}
    return {"route": "unsupported"}


def option_b_llm_router(state: FinalAssistantState, cfg: Lesson4Config) -> dict:
    llm = get_llm(cfg, temperature=0.0)
    prompt = (
        "Classify the user request into exactly one label from this set only:\n"
        "general, rag, tool, unsupported, error.\n"
        "Return only the single label, with no explanation."
        f"\nUser: {state.get('user_input', '')}"
    )
    raw = llm.invoke(prompt).content
    text = (raw if isinstance(raw, str) else str(raw)).strip().lower()
    valid_labels = ("general", "rag", "tool", "unsupported", "error")
    label = next((candidate for candidate in valid_labels if candidate == text), None)
    if label is None:
        label = next((candidate for candidate in valid_labels if candidate in text), None)
    if label is None:
        # Deterministic fallback when the model output is noisy.
        return option_a_rule_router(state)
    return {"route": label}


def general_node(state: FinalAssistantState, cfg: Lesson4Config) -> dict:
    llm = get_llm(cfg, temperature=0.2)
    msg = llm.invoke(
        [SystemMessage(content="You are a concise helpful assistant."), HumanMessage(content=state["user_input"])]
    )
    return {"draft_response": msg.content if isinstance(msg.content, str) else str(msg.content)}


def rag_retrieve_node(state: FinalAssistantState, cfg: Lesson4Config) -> dict:
    query = state.get("user_input", "").lower()
    mock_corpus = [
        "LangGraph uses stateful graphs with nodes and edges.",
        "RAG combines retrieval and generation for grounded responses.",
        "Chroma is a local vector store option for development.",
        "Use reranking to improve retrieved document relevance.",
    ]
    docs = [d for d in mock_corpus if any(w in d.lower() for w in query.split()[:4])]
    return {"retrieved_docs": docs[: cfg.rag_k] or mock_corpus[: cfg.rag_k]}


def rerank_node(state: FinalAssistantState) -> dict:
    docs = state.get("retrieved_docs", [])
    ranked = sorted(docs, key=len, reverse=True)
    return {"reranked_docs": ranked}


def rag_draft_node(state: FinalAssistantState, cfg: Lesson4Config) -> dict:
    llm = get_llm(cfg, temperature=0.1)
    context = "\n".join(state.get("reranked_docs", []))
    prompt = f"Answer using this context only:\n{context}\n\nQuestion: {state.get('user_input', '')}"
    msg = llm.invoke(prompt)
    return {"draft_response": msg.content if isinstance(msg.content, str) else str(msg.content)}


@tool
def current_time_tool() -> str:
    """Return current UTC time."""
    return datetime.utcnow().isoformat()


@tool
def calculator_tool(expression: str) -> str:
    """Evaluate a basic arithmetic expression."""
    allowed = set("0123456789+-*/(). ")
    if any(ch not in allowed for ch in expression):
        return "Invalid characters in expression."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as exc:  # pragma: no cover - demo fallback
        return f"Calculation error: {exc}"


def tool_agent_node(state: FinalAssistantState, cfg: Lesson4Config) -> dict:
    llm = get_llm(cfg, temperature=0.0).bind_tools([current_time_tool, calculator_tool])
    messages = state.get("messages", [])
    if not messages:
        messages = [HumanMessage(content=state.get("user_input", ""))]
    ai_msg = llm.invoke(messages)
    return {"messages": [ai_msg]}


def make_tool_node() -> ToolNode:
    return ToolNode([current_time_tool, calculator_tool])


def normalize_tool_output_node(state: FinalAssistantState) -> dict:
    messages = state.get("messages", [])
    tool_lines: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.content:
            tool_lines.append(str(msg.content))
        if getattr(msg, "type", "") == "tool" and getattr(msg, "content", None):
            tool_lines.append(str(msg.content))
    text = "\n".join(tool_lines).strip() or "Tool path completed without output."
    return {"normalized_tool_result": text, "draft_response": text}


def quality_gate_node(state: FinalAssistantState) -> dict:
    draft = state.get("draft_response") or state.get("normalized_tool_result") or ""
    score = 9 if len(draft) >= 40 else 6
    return {
        "quality_score": score,
        "quality_reason": "Rule-based baseline quality gate.",
        "needs_review": False,
    }


def final_node(state: FinalAssistantState) -> dict:
    return {"final_response": state.get("draft_response", "No response generated.")}


def unsupported_node(_: FinalAssistantState) -> dict:
    return {"final_response": "Unsupported request. Try general, RAG, or tool-oriented prompts."}


def error_node(state: FinalAssistantState) -> dict:
    msg = state.get("error_message", "An error route was selected.")
    return {"final_response": f"Error path: {msg}"}

