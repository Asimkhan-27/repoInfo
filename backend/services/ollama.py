"""Ollama readiness and structured-generation service."""

import asyncio
from dataclasses import dataclass
from enum import StrEnum

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError


class OllamaError(Exception):
    """Base exception for safe Ollama service failures."""


class OllamaUnavailableError(OllamaError):
    """Raised when the Ollama server cannot complete a request."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an invalid response."""


class ReadinessStatus(StrEnum):
    """Detailed Ollama readiness states."""

    UNAVAILABLE = "unavailable"
    MODEL_MISSING = "model_missing"
    READY = "ready"


@dataclass(frozen=True)
class OllamaReadiness:
    """Safe readiness result."""

    status: ReadinessStatus


class _Tag(BaseModel):
    name: str


class _TagsResponse(BaseModel):
    models: list[_Tag]


class _GenerateResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    response: str


class OllamaService:
    """Access Ollama through its local asynchronous HTTP API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        health_timeout_seconds: float,
        generation_timeout_seconds: float,
        temperature: float,
        transport: httpx.AsyncBaseTransport | None = None,
        max_concurrency: int = 1,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._health_timeout_seconds = health_timeout_seconds
        self._generation_timeout_seconds = generation_timeout_seconds
        self._temperature = temperature
        self._transport = transport
        self._generation_limiter = asyncio.Semaphore(max_concurrency)

    async def readiness(self) -> OllamaReadiness:
        """Distinguish server availability from configured-model readiness."""
        try:
            async with httpx.AsyncClient(
                timeout=self._health_timeout_seconds, transport=self._transport
            ) as client:
                response = await client.get(f"{self._base_url}/api/tags")
                response.raise_for_status()
            tags = _TagsResponse.model_validate(response.json())
        except (httpx.HTTPError, ValueError, ValidationError):
            return OllamaReadiness(ReadinessStatus.UNAVAILABLE)

        installed = {item.name for item in tags.models}
        if self._model in installed:
            return OllamaReadiness(ReadinessStatus.READY)
        return OllamaReadiness(ReadinessStatus.MODEL_MISSING)

    async def is_available(self) -> bool:
        """Return whether both Ollama and the configured model are ready."""
        return (await self.readiness()).status is ReadinessStatus.READY

    async def generate(
        self,
        prompt: str,
        *,
        timeout_seconds: float | None = None,
        output_tokens: int | None = None,
        context_size: int | None = None,
    ) -> str:
        """Generate a JSON-formatted routing response."""
        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self._temperature,
                **({"num_predict": output_tokens} if output_tokens is not None else {}),
                **({"num_ctx": context_size} if context_size is not None else {}),
            },
        }
        effective_timeout = timeout_seconds or self._generation_timeout_seconds

        async def request_generation() -> httpx.Response:
            async with (
                self._generation_limiter,
                httpx.AsyncClient(
                    timeout=effective_timeout,
                    transport=self._transport,
                ) as client,
            ):
                result = await client.post(f"{self._base_url}/api/generate", json=payload)
                result.raise_for_status()
                return result

        try:
            # The deadline includes time queued behind another local request.
            response = await asyncio.wait_for(request_generation(), timeout=effective_timeout)
        except (
            TimeoutError,
            httpx.TimeoutException,
            httpx.TransportError,
            httpx.HTTPStatusError,
        ) as exc:
            raise OllamaUnavailableError("Ollama generation failed.") from exc
        try:
            return _GenerateResponse.model_validate(response.json()).response
        except (ValueError, ValidationError) as exc:
            raise OllamaResponseError("Ollama returned an invalid generation response.") from exc
