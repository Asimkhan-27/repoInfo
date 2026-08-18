"""Typed LangGraph state for session-bound repository analysis."""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from backend.graphs.analysis.models import Evidence, SpecialistResult


class AnalysisState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    session_id: str
    request_id: str
    question: str
    repository_id: int
    repository_url: str
    commit_sha: str
    working_tree: str
    accepted: bool
    routing_reason: str
    routing_source: str
    selected_specialists: list[str]
    retrieved: list[Evidence]
    source_catalog: dict[str, Evidence]
    agent_contexts: dict[str, list[Evidence]]
    agent_id: str
    agent_context: list[Evidence]
    specialist_results: Annotated[list[SpecialistResult], operator.add]
    completed_specialists: list[str]
    failed_specialists: list[str]
    allowed_source_ids: list[str]
    synthesis_answer: str
    synthesis_source_ids: list[str]
    citations: list[dict[str, object]]
    answer: str
    status: str
    notices: list[str]
    retrieval_count: int
    safe_error: str
    error_code: str
    cache_key: str
    cache_identity: dict[str, str]
    cache_record: dict[str, object]
    cache_status: str
    cache_hit: bool
    cache_valid: bool
    singleflight_waited: bool
    singleflight_owned: bool
