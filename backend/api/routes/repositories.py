"""Session-based repository inspection and preparation endpoints."""

import logging
from typing import Protocol
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.graphs.preparation.state import PreparationGraphState
from backend.indexing.service import IndexingService
from backend.schemas.repositories import (
    PreparationState,
    RepositoryInspectRequest,
    RepositoryInspectResponse,
    RepositoryPrepareRequest,
    RepositoryPrepareResponse,
)
from backend.services.repositories import RepositoryInspector
from backend.services.sessions import SessionService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["repositories"])


class PreparationGraph(Protocol):
    async def ainvoke(self, input: PreparationGraphState) -> PreparationGraphState: ...


def get_repository_inspector(request: Request) -> RepositoryInspector:
    return request.app.state.repository_inspector


def get_preparation_graph(request: Request) -> PreparationGraph:
    return request.app.state.preparation_graph


def get_session_service(request: Request) -> SessionService:
    return request.app.state.session_service


def get_indexing_service(request: Request) -> IndexingService:
    return request.app.state.indexing_service


@router.post("/repositories/inspect", response_model=RepositoryInspectResponse)
async def inspect_repository(
    payload: RepositoryInspectRequest,
    inspector: RepositoryInspector = Depends(get_repository_inspector),  # noqa: B008
    sessions: SessionService = Depends(get_session_service),  # noqa: B008
    indexing: IndexingService = Depends(get_indexing_service),  # noqa: B008
) -> RepositoryInspectResponse:
    sessions.ensure(payload.session_id)
    inspection, record, available = inspector.inspect(payload.repo_url)
    index = indexing.inspect(record, record.commit_sha) if record and record.commit_sha else None
    index_record = (
        indexing.record_for(record, record.commit_sha) if record and record.commit_sha else None
    )
    return RepositoryInspectResponse(
        state=inspection,
        repo_url=payload.repo_url,
        repository_id=record.id if record else None,
        local_available=available,
        commit_sha=record.commit_sha if record else None,
        last_refreshed_at=record.last_refreshed_at if record else None,
        allowed_actions=inspector.allowed_actions(inspection),
        safe_error=(
            record.last_error if record and inspection.value in {"error", "incomplete"} else None
        ),
        index_status="ready" if index else (index_record.status if index_record else "missing"),
        indexed_commit_sha=index.commit_sha if index else None,
        chunk_count=index.chunk_count if index else None,
        indexed_file_count=index.indexed_file_count if index else None,
    )


@router.post("/repositories/prepare", response_model=RepositoryPrepareResponse)
async def prepare_repository(
    payload: RepositoryPrepareRequest,
    graph: PreparationGraph = Depends(get_preparation_graph),  # noqa: B008
) -> RepositoryPrepareResponse:
    try:
        result = await graph.ainvoke(
            {
                "session_id": str(payload.session_id),
                "repo_url": payload.repo_url,
                "action": payload.action.value,
            }
        )
    except Exception as exc:
        logger.exception("Unexpected repository preparation failure")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Repository preparation could not be completed safely.",
        ) from exc
    succeeded = bool(result.get("success"))
    response = RepositoryPrepareResponse(
        state=PreparationState.READY if succeeded else PreparationState.FAILED,
        repository_id=result.get("repository_id") if succeeded else None,
        repo_url=result.get("normalized_url", payload.repo_url),
        commit_sha=result.get("commit_sha") if succeeded else None,
        selected_action=payload.action,
        session_id=payload.session_id,
        safe_error=result.get("safe_error"),
        index_status=result.get("index_status", "failed"),
        index_result=result.get("index_result"),
        chunk_count=result.get("index_chunk_count"),
        indexed_file_count=result.get("index_file_count"),
    )
    if response.state is PreparationState.FAILED:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=response.safe_error)
    return response


@router.delete("/sessions/{session_id}/repository", status_code=status.HTTP_204_NO_CONTENT)
async def clear_repository_binding(
    session_id: UUID,
    request: Request,
    sessions: SessionService = Depends(get_session_service),  # noqa: B008
) -> None:
    sessions.clear(session_id)
    await request.app.state.analysis_workflow.clear(session_id)
