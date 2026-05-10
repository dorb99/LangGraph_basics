from typing import Annotated, Optional, TypedDict

from langgraph.graph.message import add_messages


class ProfessionalPatternsState(TypedDict, total=False):
    user_input: str
    messages: Annotated[list, add_messages]
    draft_response: str
    quality_score: int
    quality_reason: str
    needs_review: bool
    human_feedback: Optional[str]
    final_response: str
