"""Session-bound repository question and safe progress-streaming API."""

import asyncio
import json
import logging
from contextlib import suppress
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from backend.graphs.analysis.workflow import AnalysisWorkflow
from backend.schemas.analysis import QuestionRequest, QuestionResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/analysis", tags=["analysis"])


def get_analysis_workflow(request: Request) -> AnalysisWorkflow:
    return request.app.state.analysis_workflow


def _response(result: dict, request_id: str) -> QuestionResponse:
    return QuestionResponse(
        request_id=request_id,
        status=result["status"],
        answer=result["answer"],
        citations=result.get("citations", []),
        selected_specialists=result.get("selected_specialists", []),
        completed_specialists=result.get("completed_specialists", []),
        skipped_or_failed_specialists=result.get("failed_specialists", []),
        routing_source=result.get("routing_source", "fallback"),
        repository_id=result["repository_id"],
        repository_url=result["repository_url"],
        commit_sha=result["commit_sha"],
        retrieval_count=result.get("retrieval_count", 0),
        notices=result.get("notices", []),
        cache_hit=bool(result.get("cache_hit")),
    )


def _sse(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


@router.post("/questions", response_model=QuestionResponse)
async def ask_repository_question(
    payload: QuestionRequest,
    workflow: AnalysisWorkflow = Depends(get_analysis_workflow),  # noqa: B008
) -> QuestionResponse:
    request_id = str(uuid4())
    try:
        result = await workflow.ainvoke(payload.session_id, request_id, payload.question)
    except Exception as exc:
        logger.exception("Unexpected repository analysis failure")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Repository analysis could not be completed safely.",
        ) from exc
    error_code = result.get("error_code")
    if error_code:
        http_status = {
            "unknown_session": status.HTTP_404_NOT_FOUND,
            "unbound_session": status.HTTP_409_CONFLICT,
            "missing_repository": status.HTTP_409_CONFLICT,
            "stale_repository": status.HTTP_409_CONFLICT,
            "stale_clone": status.HTTP_409_CONFLICT,
            "stale_commit": status.HTTP_409_CONFLICT,
            "stale_index": status.HTTP_409_CONFLICT,
            "dirty_repository": status.HTTP_409_CONFLICT,
        }.get(error_code)
        if http_status:
            raise HTTPException(status_code=http_status, detail=result["answer"])
    return _response(result, request_id)


@router.post("/questions/stream")
async def stream_repository_question(
    payload: QuestionRequest,
    request: Request,
    workflow: AnalysisWorkflow = Depends(get_analysis_workflow),  # noqa: B008
) -> StreamingResponse:
    request_id = str(uuid4())
    broker = request.app.state.analysis_progress
    heartbeat_seconds = request.app.state.settings.stream_heartbeat_seconds

    async def events():
        queue = broker.register(request_id)
        task = asyncio.create_task(
            workflow.ainvoke(payload.session_id, request_id, payload.question)
        )
        try:
            yield _sse("started", {"request_id": request_id})
            while not task.done():
                try:
                    progress = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                    yield _sse(progress.event, progress.data)
                except TimeoutError:
                    yield _sse("heartbeat", {"request_id": request_id})
            result = await task
            while not queue.empty():
                progress = queue.get_nowait()
                yield _sse(progress.event, progress.data)
            response = _response(result, request_id)
            yield _sse("completed", response.model_dump(mode="json"))
        except asyncio.CancelledError:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            raise
        except Exception:
            logger.exception("Unexpected streaming repository analysis failure")
            yield _sse(
                "error",
                {"request_id": request_id, "detail": "Repository analysis failed safely."},
            )
        finally:
            broker.unregister(request_id)
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
