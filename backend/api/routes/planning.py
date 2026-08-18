"""Routing-preview API endpoint."""

import logging
from typing import Protocol

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.graphs.routing.state import RoutingState
from backend.schemas.planning import PlanningRequest, PlanningResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/analysis", tags=["analysis"])


class RoutingGraph(Protocol):
    """Compiled graph interface used by the API."""

    async def ainvoke(self, input: RoutingState) -> RoutingState: ...


def get_routing_graph(request: Request) -> RoutingGraph:
    """Return the application-scoped compiled routing graph."""
    return request.app.state.routing_graph


@router.post("/plan", response_model=PlanningResponse)
async def create_plan(
    planning_request: PlanningRequest,
    graph: RoutingGraph = Depends(get_routing_graph),  # noqa: B008
) -> PlanningResponse:
    """Return a routing preview without analyzing repository contents."""
    try:
        result = await graph.ainvoke(
            {"repo_url": planning_request.repo_url, "question": planning_request.question}
        )
        return PlanningResponse(
            accepted=result["accepted"],
            reason=result["reason"],
            selected_agents=result["selected_agents"],
            routing_source=result["routing_source"],
            repair_attempted=result["repair_attempted"],
            repo_url=result["normalized_repo_url"],
            question=result["normalized_question"],
        )
    except Exception as exc:
        logger.exception("Unexpected routing workflow failure")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The routing preview could not be completed safely.",
        ) from exc
