import asyncio

import httpx
import pytest

from backend.services.ollama import (
    OllamaResponseError,
    OllamaService,
    OllamaUnavailableError,
    ReadinessStatus,
)


def service(handler) -> OllamaService:
    return OllamaService(
        base_url="http://ollama.test",
        model="qwen2.5-coder:7b",
        health_timeout_seconds=1,
        generation_timeout_seconds=1,
        temperature=0,
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        ([{"name": "qwen2.5-coder:7b"}], ReadinessStatus.READY),
        ([{"name": "another-model:latest"}], ReadinessStatus.MODEL_MISSING),
    ],
)
@pytest.mark.asyncio
async def test_readiness_parses_installed_models(models, expected) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": models})

    assert (await service(handler).readiness()).status is expected


@pytest.mark.asyncio
async def test_readiness_reports_transport_failure_as_unavailable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("private detail", request=request)

    assert (await service(handler).readiness()).status is ReadinessStatus.UNAVAILABLE


@pytest.mark.asyncio
async def test_generate_translates_timeout() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private detail", request=request)

    with pytest.raises(OllamaUnavailableError, match="generation failed"):
        await service(handler).generate("route this")


@pytest.mark.asyncio
async def test_generate_translates_malformed_response() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": "shape"})

    with pytest.raises(OllamaResponseError, match="invalid generation response"):
        await service(handler).generate("route this")


@pytest.mark.asyncio
async def test_generation_timeout_includes_waiting_for_model_slot() -> None:
    release = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return httpx.Response(200, json={"response": "{}"})

    model = service(handler)
    leader = asyncio.create_task(model.generate("first", timeout_seconds=1))
    await asyncio.sleep(0)
    with pytest.raises(OllamaUnavailableError, match="generation failed"):
        await model.generate("second", timeout_seconds=0.01)
    release.set()
    await leader
