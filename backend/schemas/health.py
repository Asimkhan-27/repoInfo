"""Health-check schemas."""

from enum import StrEnum

from pydantic import BaseModel


class HealthStatus(StrEnum):
    """Possible application and dependency health states."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"


class DependencyHealth(BaseModel):
    """Ollama dependency health details."""

    status: HealthStatus
    model: str | None = None
    detail: str


class HealthResponse(BaseModel):
    """Typed response returned by the health endpoint."""

    status: HealthStatus
    app_name: str
    environment: str
    ollama: DependencyHealth
    metadata_database: DependencyHealth
    data_directory: DependencyHealth
    startup_reconciliation: DependencyHealth
    embedding: DependencyHealth
