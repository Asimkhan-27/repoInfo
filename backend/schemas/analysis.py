"""Public contracts for session-bound repository questions."""

from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.schemas.planning import MAX_QUESTION_LENGTH, RoutingSource
from backend.specialists import SPECIALIST_IDS


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    REJECTED = "rejected"
    PARTIAL = "partial"
    FAILED = "failed"


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    question: str = Field(max_length=MAX_QUESTION_LENGTH)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


class Citation(BaseModel):
    source_id: str
    relative_path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    symbol_name: str | None = None
    chunk_id: str


class QuestionResponse(BaseModel):
    request_id: str
    status: AnswerStatus
    answer: str
    citations: list[Citation]
    selected_specialists: list[str]
    completed_specialists: list[str]
    skipped_or_failed_specialists: list[str]
    routing_source: RoutingSource
    repository_id: int
    repository_url: str
    commit_sha: str
    retrieval_count: int
    notices: list[str]
    cache_hit: bool = False

    @field_validator(
        "selected_specialists", "completed_specialists", "skipped_or_failed_specialists"
    )
    @classmethod
    def validate_specialists(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)) or any(item not in SPECIALIST_IDS for item in value):
            raise ValueError("Specialist identifiers must be unique and registered.")
        return value
