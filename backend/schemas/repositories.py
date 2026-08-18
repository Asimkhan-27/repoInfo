"""Schemas for session-based repository selection and preparation."""

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, field_validator

from backend.core.github import normalize_github_url


class InspectionState(StrEnum):
    NOT_CLONED = "not_cloned"
    READY_EXISTING = "ready_existing"
    INCOMPLETE = "incomplete"
    ERROR = "error"


class PreparationAction(StrEnum):
    CLONE = "clone"
    USE_EXISTING = "use_existing"
    RECLONE = "reclone"


class PreparationState(StrEnum):
    READY = "ready"
    FAILED = "failed"


class RepositoryInspectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    repo_url: str

    @field_validator("repo_url")
    @classmethod
    def normalize_url(cls, value: str) -> str:
        return normalize_github_url(value)


class RepositoryInspectResponse(BaseModel):
    state: InspectionState
    repo_url: str
    repository_id: int | None
    local_available: bool
    commit_sha: str | None
    last_refreshed_at: datetime | None
    allowed_actions: list[PreparationAction]
    safe_error: str | None = None
    index_status: str
    indexed_commit_sha: str | None = None
    chunk_count: int | None = None
    indexed_file_count: int | None = None


class RepositoryPrepareRequest(RepositoryInspectRequest):
    action: PreparationAction


class RepositoryPrepareResponse(BaseModel):
    state: PreparationState
    repository_id: int | None
    repo_url: str
    commit_sha: str | None
    selected_action: PreparationAction
    session_id: UUID
    safe_error: str | None = None
    index_status: str
    index_result: str | None = None
    chunk_count: int | None = None
    indexed_file_count: int | None = None


class SessionQuestionRequest(BaseModel):
    """Future repeated-question contract; analysis is not implemented yet."""

    model_config = ConfigDict(extra="forbid")

    session_id: UUID
    question: str

    @field_validator("question")
    @classmethod
    def non_empty_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question
