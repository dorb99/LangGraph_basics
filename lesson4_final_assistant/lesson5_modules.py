from __future__ import annotations

from langgraph.types import interrupt

from .config import Lesson4Config, get_llm
from .state import FinalAssistantState


def quality_gate_enhanced(state: FinalAssistantState, cfg: Lesson4Config) -> dict:
    draft = state.get("draft_response") or state.get("normalized_tool_result") or ""
    if cfg.quality_mode == "rule":
        score = 9 if len(draft) >= 40 else 5
        needs_review = score < 7
        return {
            "quality_score": score,
            "quality_reason": "Rule-based length and clarity check.",
            "needs_review": needs_review,
        }

    llm = get_llm(cfg, temperature=0.0)
    prompt = (
        "Score this assistant answer 1-10. Return: score|reason.\n\n"
        f"Answer:\n{draft}"
    )
    raw = llm.invoke(prompt).content
    text = raw if isinstance(raw, str) else str(raw)
    try:
        score_str, reason = text.split("|", 1)
        score = max(1, min(10, int(score_str.strip())))
    except Exception:
        score = 6
        reason = "LLM judge parse fallback."
    return {"quality_score": score, "quality_reason": reason.strip(), "needs_review": score < 7}


def human_review_node(state: FinalAssistantState) -> dict:
    payload = {
        "draft_response": state.get("draft_response", ""),
        "quality_score": state.get("quality_score", 0),
        "quality_reason": state.get("quality_reason", ""),
    }
    review = interrupt(payload)
    return {"human_feedback": str(review)}


def feedback_apply_node(state: FinalAssistantState) -> dict:
    draft = state.get("draft_response", "")
    feedback = state.get("human_feedback", "")
    if not feedback:
        return {}
    return {"draft_response": f"{draft}\n\n[Human feedback applied]\n{feedback}"}


# Connection guide:
# - In `builder.py`, replace the base quality node with:
#     builder.add_node("quality", lambda s: quality_gate_enhanced(s, cfg))
# - Add lesson-5 branch nodes:
#     builder.add_node("review", human_review_node)
#     builder.add_node("feedback", feedback_apply_node)
# - After `quality`, route with `route_quality_for_lesson5` and wire:
#     review -> feedback -> final

