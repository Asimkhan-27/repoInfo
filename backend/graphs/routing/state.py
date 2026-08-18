"""Typed state for the routing workflow."""

from typing import TypedDict

from backend.schemas.planning import RoutingSource


class RoutingState(TypedDict, total=False):
    """Internal state shared by LangGraph routing nodes."""

    repo_url: str
    question: str
    conversation_context: str
    normalized_repo_url: str
    normalized_question: str
    normalized_conversation_context: str
    validation_failed: bool
    accepted: bool
    reason: str
    selected_agents: list[str]
    raw_model_response: str
    parse_error: str
    model_failed: bool
    needs_fallback: bool
    repair_attempts: int
    repair_attempted: bool
    routing_source: RoutingSource
