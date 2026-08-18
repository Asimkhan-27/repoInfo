from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from backend.api.routes.planning import get_routing_graph
from backend.core.config import Settings
from backend.graphs.routing import build_routing_graph
from backend.main import create_app
from backend.services.ollama import OllamaUnavailableError


class FakeGraph:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, state):
        self.calls += 1
        return {
            "accepted": True,
            "reason": "Authentication routing preview.",
            "selected_agents": ["authentication"],
            "routing_source": "model",
            "repair_attempted": False,
            "normalized_repo_url": state["repo_url"],
            "normalized_question": state["question"],
        }


class UnavailableModel:
    async def generate(self, prompt: str) -> str:
        raise OllamaUnavailableError("private transport detail")


@pytest.fixture
async def api_client() -> AsyncIterator[tuple[Any, httpx.AsyncClient]]:
    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield app, client


@pytest.mark.asyncio
async def test_plan_endpoint_invokes_graph_and_returns_typed_response(api_client) -> None:
    app, client = api_client
    graph = FakeGraph()
    app.dependency_overrides[get_routing_graph] = lambda: graph

    response = await client.post(
        "/api/v1/analysis/plan",
        json={
            "repo_url": "https://github.com/owner/repository.git",
            "question": "  How does authentication work?  ",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "accepted": True,
        "reason": "Authentication routing preview.",
        "selected_agents": ["authentication"],
        "routing_source": "model",
        "repair_attempted": False,
        "repo_url": "https://github.com/owner/repository",
        "question": "How does authentication work?",
    }
    assert graph.calls == 1


@pytest.mark.asyncio
async def test_plan_endpoint_validation_failure_returns_422(api_client) -> None:
    _, client = api_client

    response = await client.post(
        "/api/v1/analysis/plan",
        json={"repo_url": "http://example.com/repo", "question": ""},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_model_failure_returns_safe_fallback_plan(api_client) -> None:
    app, client = api_client
    graph = build_routing_graph(UnavailableModel(), Settings(_env_file=None))
    app.dependency_overrides[get_routing_graph] = lambda: graph

    response = await client.post(
        "/api/v1/analysis/plan",
        json={
            "repo_url": "https://github.com/owner/repository",
            "question": "How does authentication work?",
        },
    )

    assert response.status_code == 200
    assert response.json()["routing_source"] == "fallback"
    assert response.json()["selected_agents"] == ["authentication", "code"]
    assert "private transport detail" not in response.text
