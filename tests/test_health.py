from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from backend.api.routes.health import get_ollama_service
from backend.core.config import Settings, get_settings
from backend.main import create_app
from backend.schemas.health import HealthResponse
from backend.services.ollama import OllamaReadiness, ReadinessStatus
from backend.services.startup_reconciliation import ReconciliationResult


class FakeOllamaService:
    def __init__(self, readiness: ReadinessStatus) -> None:
        self._readiness = readiness

    async def readiness(self) -> OllamaReadiness:
        return OllamaReadiness(self._readiness)


@pytest.fixture
async def client() -> AsyncIterator[tuple[Any, httpx.AsyncClient]]:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(
        APP_NAME="RepoInfo",
        APP_ENV="development",
        OLLAMA_MODEL="qwen2.5-coder:7b",
        _env_file=None,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as test_client:
        yield app, test_client


@pytest.mark.parametrize(
    ("readiness", "expected_status", "detail_fragment"),
    [
        (ReadinessStatus.READY, "healthy", "installed"),
        (ReadinessStatus.MODEL_MISSING, "degraded", "missing"),
        (ReadinessStatus.UNAVAILABLE, "degraded", "unavailable"),
    ],
)
@pytest.mark.asyncio
async def test_health_reports_model_readiness(
    client: tuple[Any, httpx.AsyncClient],
    readiness: ReadinessStatus,
    expected_status: str,
    detail_fragment: str,
) -> None:
    app, test_client = client
    app.dependency_overrides[get_ollama_service] = lambda: FakeOllamaService(readiness)

    response = await test_client.get("/health")

    assert response.status_code == 200
    parsed = HealthResponse.model_validate(response.json())
    assert parsed.status == expected_status
    assert parsed.ollama.status == expected_status
    assert parsed.ollama.model == "qwen2.5-coder:7b"
    assert detail_fragment in parsed.ollama.detail.lower()
    assert parsed.metadata_database.status == "healthy"
    assert parsed.data_directory.status == "healthy"
    assert parsed.embedding.status == "healthy"
    assert parsed.embedding.model == "BAAI/bge-small-en-v1.5"
    assert "do not load" in parsed.embedding.detail
    assert "C:\\" not in response.text


@pytest.mark.asyncio
async def test_health_degrades_for_database_or_reconciliation_failure(
    client: tuple[Any, httpx.AsyncClient],
) -> None:
    app, test_client = client

    class FailedMetadata:
        def ping(self):
            return False

    app.state.repository_metadata = FailedMetadata()
    app.state.startup_reconciliation = ReconciliationResult(failures=1)
    app.dependency_overrides[get_ollama_service] = lambda: FakeOllamaService(ReadinessStatus.READY)

    response = await test_client.get("/health")
    parsed = HealthResponse.model_validate(response.json())

    assert parsed.status == "degraded"
    assert parsed.ollama.status == "healthy"
    assert parsed.metadata_database.status == "degraded"
    assert parsed.startup_reconciliation.status == "degraded"
