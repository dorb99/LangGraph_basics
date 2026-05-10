from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import interrupt

from .config import AppConfig
from .state import ProfessionalPatternsState


def _build_chat_model(config: AppConfig):
    if config.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=config.model_name, temperature=0)

    from langchain_ollama import ChatOllama

    return ChatOllama(model=config.model_name, temperature=0)


def draft_node(state: ProfessionalPatternsState, app_config: AppConfig) -> ProfessionalPatternsState:
    llm = _build_chat_model(app_config)
    prompt = (
        "You are a careful assistant. Write a concise first draft response.\n"
        f"User request: {state['user_input']}"
    )
    result = llm.invoke([HumanMessage(content=prompt)])
    draft = result.content if isinstance(result.content, str) else str(result.content)
    return {
        "draft_response": draft,
        "messages": [AIMessage(content=f"Draft generated: {draft}")],
    }


def quality_gate_node(state: ProfessionalPatternsState, app_config: AppConfig) -> ProfessionalPatternsState:
    if app_config.quality_strategy == "llm":
        llm = _build_chat_model(app_config)
        judge_prompt = (
            "Score this draft from 1-10 for correctness and clarity.\n"
            "Return exactly: score=<int>; reason=<short reason>\n"
            f"User request: {state['user_input']}\n"
            f"Draft: {state['draft_response']}"
        )
        judged = llm.invoke([HumanMessage(content=judge_prompt)])
        text = judged.content if isinstance(judged.content, str) else str(judged.content)
        score = 6
        reason = text
        if "score=" in text:
            try:
                score_text = text.split("score=", maxsplit=1)[1].split(";", maxsplit=1)[0].strip()
                score = max(1, min(10, int(score_text)))
            except ValueError:
                score = 6
        needs_review = score < 8
        return {"quality_score": score, "quality_reason": reason, "needs_review": needs_review}

    draft = state.get("draft_response", "")
    score = 9
    reason = "Rule strategy accepted draft."
    if len(draft) < 80:
        score = 6
        reason = "Draft too short for confidence."
    if "I don't know" in draft:
        score = min(score, 5)
        reason = "Draft contains uncertainty phrase."
    return {"quality_score": score, "quality_reason": reason, "needs_review": score < 8}


def review_node(state: ProfessionalPatternsState) -> ProfessionalPatternsState:
    feedback = interrupt(
        {
            "type": "human_review_required",
            "draft_response": state.get("draft_response", ""),
            "quality_score": state.get("quality_score", 0),
            "quality_reason": state.get("quality_reason", ""),
            "instruction": "Provide feedback text for improvement.",
        }
    )
    return {"human_feedback": str(feedback)}


def feedback_node(state: ProfessionalPatternsState) -> ProfessionalPatternsState:
    draft = state.get("draft_response", "")
    feedback = state.get("human_feedback") or "No feedback provided."
    revised = f"{draft}\n\nReviewer notes integrated: {feedback}"
    return {"draft_response": revised}


def final_node(state: ProfessionalPatternsState) -> ProfessionalPatternsState:
    final_response = state.get("draft_response", "")
    return {"final_response": final_response}
