"""Typed internal values used by repository analysis."""

import json
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError


@dataclass(frozen=True)
class Evidence:
    source_id: str
    chunk_id: str
    repository_id: int
    commit_sha: str
    relative_path: str
    language: str
    start_line: int
    end_line: int
    symbol_name: str | None
    symbol_kind: str | None
    text: str
    distance: float


class SpecialistPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    findings: list[str] = Field(max_length=12)
    source_ids: list[str] = Field(max_length=20)
    limitations: list[str] = Field(default_factory=list, max_length=8)


@dataclass(frozen=True)
class SpecialistResult:
    agent_id: str
    status: str
    findings: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    safe_error: str | None = None
    elapsed_seconds: float | None = None


class SynthesisPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    answer: str = Field(min_length=1, max_length=12_000)
    source_ids: list[str] = Field(max_length=30)
    limitations: list[str] = Field(default_factory=list, max_length=12)
    evidence_quality: str = Field(pattern="^(high|medium|low)$")


def parse_json_model(raw: str, model_type):
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        return model_type.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError("Structured model output was invalid.") from exc
