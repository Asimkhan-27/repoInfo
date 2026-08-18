"""Application health endpoint."""

from typing import Protocol
from uuid import uuid4

from fastapi import APIRouter, Depends, Request

from backend.core.config import Settings, get_settings
from backend.schemas.health import DependencyHealth, HealthResponse, HealthStatus
from backend.services.ollama import OllamaReadiness, ReadinessStatus

router = APIRouter()


class OllamaHealthChecker(Protocol):
    """Interface used by the health route for easy substitution in tests."""

    async def readiness(self) -> OllamaReadiness: ...


def get_ollama_service(request: Request) -> OllamaHealthChecker:
    """Return the application-scoped Ollama health checker."""
    return request.app.state.ollama_service


@router.get("/health", response_model=HealthResponse)
async def health(
    request: Request,
    settings: Settings = Depends(get_settings),  # noqa: B008
    ollama: OllamaHealthChecker = Depends(get_ollama_service),  # noqa: B008
) -> HealthResponse:
    """Report application health without failing when Ollama is offline."""
    readiness = await ollama.readiness()
    ollama_status = (
        HealthStatus.HEALTHY if readiness.status is ReadinessStatus.READY else HealthStatus.DEGRADED
    )
    details = {
        ReadinessStatus.READY: "Configured model is installed and ready.",
        ReadinessStatus.MODEL_MISSING: "Ollama is available but the configured model is missing.",
        ReadinessStatus.UNAVAILABLE: "Ollama is unavailable.",
    }
    metadata = request.app.state.repository_metadata
    try:
        database_ready = metadata.ping()
    except Exception:
        database_ready = False
    database_status = HealthStatus.HEALTHY if database_ready else HealthStatus.DEGRADED

    probe = settings.data_dir / f".health-{uuid4().hex}"
    writable = False
    try:
        probe.write_text("ok", encoding="utf-8")
        writable = True
    except OSError:
        writable = False
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            writable = False
    data_status = HealthStatus.HEALTHY if writable else HealthStatus.DEGRADED

    reconciliation = request.app.state.startup_reconciliation
    reconciliation_ready = (
        reconciliation.healthy
        and reconciliation.repositories_marked == 0
        and reconciliation.indexes_marked == 0
    )
    reconciliation_status = HealthStatus.HEALTHY if reconciliation_ready else HealthStatus.DEGRADED
    embedding_ready = bool(settings.embedding_model_name and settings.embedding_device)
    embedding_status = HealthStatus.HEALTHY if embedding_ready else HealthStatus.DEGRADED
    statuses = [
        ollama_status,
        database_status,
        data_status,
        reconciliation_status,
        embedding_status,
    ]
    overall = (
        HealthStatus.HEALTHY
        if all(item is HealthStatus.HEALTHY for item in statuses)
        else HealthStatus.DEGRADED
    )
    return HealthResponse(
        status=overall,
        app_name=settings.app_name,
        environment=settings.app_env,
        ollama=DependencyHealth(
            status=ollama_status,
            model=settings.ollama_model,
            detail=details[readiness.status],
        ),
        metadata_database=DependencyHealth(
            status=database_status,
            detail=(
                "Metadata database is accessible."
                if database_ready
                else "Metadata database is unavailable."
            ),
        ),
        data_directory=DependencyHealth(
            status=data_status,
            detail=(
                "Managed data directory is writable."
                if writable
                else "Managed data directory is not writable."
            ),
        ),
        startup_reconciliation=DependencyHealth(
            status=reconciliation_status,
            detail=(
                "Startup reconciliation completed without incomplete records."
                if reconciliation_ready
                else "Startup reconciliation found or could not repair incomplete local state."
            ),
        ),
        embedding=DependencyHealth(
            status=embedding_status,
            model=settings.embedding_model_name,
            detail=(
                f"Configured for {settings.embedding_device}; health checks do not load the model."
            ),
        ),
    )
