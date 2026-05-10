"""Nodes for the Lesson 1 request router.

The plan requires both classifier implementations to coexist:
- Option A (active by default): hardcoded keyword classifier.
- Option B: LLM classifier; same node signature, swap-in friendly.

Handler nodes are kept hardcoded — Lesson 1 is about graph mechanics,
not response generation. Lessons 2+ replace them with real LLM nodes.
"""
from __future__ import annotations

from .config import Lesson1Config, get_llm
from .state import GraphState


# -- Parsing ----------------------------------------------------------

def parse_input(state: GraphState) -> dict:
    """Normalize the raw user input. Trivial today, but having a
    dedicated parse node mirrors the lesson plan's architecture and
    leaves room for tokenization / cleanup later without touching
    other nodes."""
    cleaned = state["user_input"].strip()
    return {"user_input": cleaned}


# -- Classification: Option A (hardcoded) -----------------------------

_BILLING_KEYWORDS = ("invoice", "charge", "payment", "billing", "refund")
_TECHNICAL_KEYWORDS = ("error", "bug", "crash", "not working", "broken")
_SALES_KEYWORDS = ("pricing", "upgrade", "plan", "discount", "buy")


def option_a_classify_intent(state: GraphState) -> dict:
    """Hardcoded keyword classifier. Deterministic, free, offline."""
    text = state["user_input"].lower()

    if any(k in text for k in _BILLING_KEYWORDS):
        return {"intent": "billing"}
    if any(k in text for k in _TECHNICAL_KEYWORDS):
        return {"intent": "technical"}
    if any(k in text for k in _SALES_KEYWORDS):
        return {"intent": "sales"}
    return {"intent": "default"}


# -- Classification: Option B (LLM) -----------------------------------

_VALID_INTENTS = {"billing", "technical", "sales", "default"}

_LLM_CLASSIFY_PROMPT = (
    "Classify this support message into exactly one of: "
    "billing, technical, sales, default.\n"
    "Reply with ONLY the category name, lowercase, no punctuation.\n\n"
    "Message: {message}"
)


def make_option_b_classify_intent(cfg: Lesson1Config):
    """Factory that binds the LLM at graph-build time so the node itself
    stays a clean (state) -> dict function."""
    llm = get_llm(cfg, temperature=0.0)

    def option_b_classify_intent(state: GraphState) -> dict:
        prompt = _LLM_CLASSIFY_PROMPT.format(message=state["user_input"])
        result = llm.invoke(prompt)
        # `result.content` may be a string or a list of content parts depending
        # on the provider; normalize defensively.
        raw = result.content if isinstance(result.content, str) else str(result.content)
        intent = raw.strip().lower().split()[0] if raw.strip() else "default"
        if intent not in _VALID_INTENTS:
            intent = "default"
        return {"intent": intent}

    return option_b_classify_intent


# -- Handlers (one per route) ----------------------------------------

def handle_billing(state: GraphState) -> dict:
    return {
        "response": (
            "Billing team here - I can help with invoices, charges, refunds, "
            f"or payment methods. You wrote: {state['user_input']!r}."
        )
    }


def handle_technical(state: GraphState) -> dict:
    return {
        "response": (
            "Technical support here - let's debug this together. "
            f"Reported issue: {state['user_input']!r}. "
            "Can you share the exact error message and steps to reproduce?"
        )
    }


def handle_sales(state: GraphState) -> dict:
    return {
        "response": (
            "Sales team here - happy to walk you through plans and pricing. "
            f"You asked: {state['user_input']!r}."
        )
    }


def handle_default(state: GraphState) -> dict:
    return {
        "response": (
            "Thanks for reaching out - I'll route you to a generalist agent. "
            f"Original message: {state['user_input']!r}."
        )
    }
