from typing import Annotated, Literal, Optional, TypedDict

from langgraph.graph.message import add_messages

RouteKind = Literal["general", "rag", "tool", "unsupported", "error"]


class FinalAssistantState(TypedDict, total=False):
    user_input: str
    route: RouteKind
    messages: Annotated[list, add_messages]
    retrieved_docs: list[str]
    reranked_docs: list[str]
    draft_response: str
    normalized_tool_result: str
    final_response: str
    quality_score: int
    quality_reason: str
    needs_review: bool
    human_feedback: Optional[str]
    error_message: str

