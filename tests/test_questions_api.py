import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request

from backend.api.routes.questions import router, stream_repository_question
from backend.schemas.analysis import QuestionRequest
from backend.services.analysis_progress import AnalysisProgressBroker


class FakeWorkflow:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, session_id, request_id, question):
        self.calls.append((session_id, request_id, question))
        return {
            "status": "answered",
            "answer": "Grounded [S1]",
            "citations": [
                {
                    "source_id": "S1",
                    "relative_path": "main.py",
                    "start_line": 1,
                    "end_line": 2,
                    "symbol_name": "run",
                    "chunk_id": "chunk",
                }
            ],
            "selected_specialists": ["code"],
            "completed_specialists": ["code"],
            "failed_specialists": [],
            "routing_source": "fallback",
            "repository_id": 4,
            "repository_url": "https://github.com/owner/repository",
            "commit_sha": "a" * 40,
            "retrieval_count": 1,
            "notices": [],
            "cache_hit": False,
        }


def make_app():
    app = FastAPI()
    app.include_router(router)
    workflow = FakeWorkflow()
    app.state.analysis_workflow = workflow
    return app, workflow


async def test_question_api_returns_typed_response_without_repository_url():
    app, workflow = make_app()
    session_id = uuid4()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/analysis/questions",
            json={"session_id": str(session_id), "question": "How does it work?"},
        )

        assert response.status_code == 200
        assert response.json()["repository_url"] == "https://github.com/owner/repository"
        assert workflow.calls[0][0] == session_id
        rejected = await client.post(
            "/api/v1/analysis/questions",
            json={
                "session_id": str(session_id),
                "question": "How does it work?",
                "repo_url": "https://github.com/other/repository",
            },
        )
        assert rejected.status_code == 422


class StreamingWorkflow(FakeWorkflow):
    def __init__(self, broker, *, cache_hit=False, delay=0, failure=None):
        super().__init__()
        self.broker = broker
        self.cache_hit = cache_hit
        self.delay = delay
        self.failure = failure

    async def ainvoke(self, session_id, request_id, question):
        self.broker.emit(request_id, "cache_check", cache_status="checking")
        if self.cache_hit:
            self.broker.emit(request_id, "cache_hit", cache_status="hit")
        else:
            self.broker.emit(request_id, "routing")
            self.broker.emit(request_id, "retrieval", count=1)
            self.broker.emit(request_id, "synthesis")
            self.broker.emit(request_id, "citation_validation")
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.failure:
            raise self.failure
        result = await super().ainvoke(session_id, request_id, question)
        result["cache_hit"] = self.cache_hit
        return result


def streaming_app(**workflow_options):
    app = FastAPI()
    app.include_router(router)
    broker = AnalysisProgressBroker()
    workflow = StreamingWorkflow(broker, **workflow_options)
    app.state.analysis_workflow = workflow
    app.state.analysis_progress = broker
    app.state.settings = SimpleNamespace(stream_heartbeat_seconds=0.005)
    return app, workflow


def parse_sse(text):
    events = []
    current = None
    for line in text.splitlines():
        if line.startswith("event: "):
            current = line.removeprefix("event: ")
        elif line.startswith("data: "):
            events.append((current, json.loads(line.removeprefix("data: "))))
    return events


async def test_streaming_endpoint_orders_safe_events_and_matches_response_shape():
    app, _ = streaming_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/analysis/questions/stream",
            json={"session_id": str(uuid4()), "question": "How?"},
        )
        non_streaming = await client.post(
            "/api/v1/analysis/questions",
            json={"session_id": str(uuid4()), "question": "How?"},
        )
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert response.headers["content-type"].startswith("text/event-stream")
    assert names == [
        "started",
        "cache_check",
        "routing",
        "retrieval",
        "synthesis",
        "citation_validation",
        "completed",
    ]
    completed = events[-1][1]
    assert completed["answer"] == "Grounded [S1]"
    assert completed["cache_hit"] is False
    assert "prompt" not in response.text.lower()
    assert "C:\\" not in response.text
    non_streaming = non_streaming.json()
    assert {key: value for key, value in completed.items() if key != "request_id"} == {
        key: value for key, value in non_streaming.items() if key != "request_id"
    }


async def test_cache_hit_stream_and_heartbeat_and_safe_error():
    app, _ = streaming_app(cache_hit=True, delay=0.02)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        hit = await client.post(
            "/api/v1/analysis/questions/stream",
            json={"session_id": str(uuid4()), "question": "How?"},
        )
    names = [name for name, _ in parse_sse(hit.text)]
    assert names[:3] == ["started", "cache_check", "cache_hit"]
    assert "heartbeat" in names
    assert names[-1] == "completed"
    assert parse_sse(hit.text)[-1][1]["cache_hit"] is True

    failed_app, _ = streaming_app(failure=RuntimeError("secret traceback path C:\\private"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=failed_app), base_url="http://test"
    ) as client:
        failed = await client.post(
            "/api/v1/analysis/questions/stream",
            json={"session_id": str(uuid4()), "question": "How?"},
        )
    assert parse_sse(failed.text)[-1] == (
        "error",
        {
            "request_id": parse_sse(failed.text)[-1][1]["request_id"],
            "detail": "Repository analysis failed safely.",
        },
    )
    assert "secret traceback" not in failed.text


def test_progress_broker_strips_non_allowlisted_payload_fields():
    broker = AnalysisProgressBroker()
    queue = broker.register("request")
    broker.emit(
        "request",
        "retrieval",
        count=2,
        source_text="private source",
        path="C:\\private",
        exception="private failure",
    )
    event = queue.get_nowait()
    assert event.data == {"count": 2}
    broker.unregister("request")


async def test_stream_disconnect_cancels_one_workflow_and_unregisters_progress():
    class CancellableWorkflow:
        def __init__(self):
            self.started = asyncio.Event()
            self.cancelled = False

        async def ainvoke(self, session_id, request_id, question):
            try:
                self.started.set()
                await asyncio.Event().wait()
            finally:
                self.cancelled = True

    app = FastAPI()
    broker = AnalysisProgressBroker()
    workflow = CancellableWorkflow()
    app.state.analysis_progress = broker
    app.state.settings = SimpleNamespace(stream_heartbeat_seconds=1)
    request = Request({"type": "http", "app": app})
    response = await stream_repository_question(
        QuestionRequest(session_id=uuid4(), question="How?"), request, workflow
    )
    iterator = response.body_iterator
    first = await anext(iterator)
    assert "event: started" in first
    await workflow.started.wait()
    await iterator.aclose()
    assert workflow.cancelled is True
    assert broker._queues == {}
