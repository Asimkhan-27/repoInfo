"""Request and response schemas for repository routing plans."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.core.github import normalize_github_url
from backend.specialists import SPECIALIST_IDS

MAX_QUESTION_LENGTH = 2_000


class RoutingSource(StrEnum):
    """Origin of the routing decision."""

    MODEL = "model"
    REPAIR = "repair"
    FALLBACK = "fallback"


class PlanningRequest(BaseModel):
    """Validated request for a repository routing preview."""

    model_config = ConfigDict(extra="forbid")

    repo_url: str
    question: str = Field(max_length=MAX_QUESTION_LENGTH)

    @field_validator("repo_url")
    @classmethod
    def validate_repo_url(cls, value: str) -> str:
        """Validate and normalize an HTTPS github.com repository URL."""
        return normalize_github_url(value)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        """Strip and reject empty questions."""
        question = value.strip()
        if not question:
            raise ValueError("Question must not be blank.")
        return question


class PlanningResponse(BaseModel):
    """Public routing preview returned before repository analysis exists."""

    accepted: bool
    reason: str
    selected_agents: list[str] = Field(max_length=3)
    routing_source: RoutingSource
    repair_attempted: bool
    repo_url: str
    question: str

    @field_validator("selected_agents")
    @classmethod
    def validate_agents(cls, value: list[str]) -> list[str]:
        """Prevent unknown or duplicate specialist identifiers."""
        if len(value) != len(set(value)) or any(agent not in SPECIALIST_IDS for agent in value):
            raise ValueError("Selected agents must be unique registered specialists.")
        return value

    @model_validator(mode="after")
    def validate_decision_consistency(self) -> "PlanningResponse":
        """Enforce public accepted/rejected routing invariants."""
        if self.accepted and not self.selected_agents:
            raise ValueError("Accepted plans require at least one selected agent.")
        if not self.accepted and self.selected_agents:
            raise ValueError("Rejected plans cannot select agents.")
        return self
