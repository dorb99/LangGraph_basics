from langgraph.graph import END

from .state import ProfessionalPatternsState


def quality_route(state: ProfessionalPatternsState) -> str:
    return "review" if state.get("needs_review", False) else "final"


def maybe_end_route(state: ProfessionalPatternsState) -> str:
    if state.get("final_response"):
        return END
    return "final"
