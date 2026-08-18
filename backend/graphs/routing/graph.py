"""Compiled LangGraph for request guarding and specialist routing."""

from typing import Protocol

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from backend.core.config import Settings
from backend.graphs.routing.nodes import (
    broad_overview_route,
    deterministic_fallback,
    parse_router_decision,
)
from backend.graphs.routing.prompts import repair_prompt, routing_prompt
from backend.graphs.routing.state import RoutingState
from backend.schemas.planning import PlanningRequest, RoutingSource
from backend.services.ollama import OllamaError


class RouterModel(Protocol):
    """Generation interface required by the routing graph."""

    async def generate(self, prompt: str) -> str: ...


def build_routing_graph(model: RouterModel, settings: Settings):
    """Build and compile one bounded routing StateGraph."""

    async def validate_request(state: RoutingState) -> RoutingState:
        try:
            request = PlanningRequest(repo_url=state["repo_url"], question=state["question"])
        except ValidationError:
            return {
                "validation_failed": True,
                "accepted": False,
                "reason": "The repository URL or question is invalid.",
                "selected_agents": [],
                "routing_source": RoutingSource.FALLBACK,
                "repair_attempted": False,
                "normalized_repo_url": state.get("repo_url", ""),
                "normalized_question": state.get("question", "").strip(),
            }
        return {
            "validation_failed": False,
            "normalized_repo_url": request.repo_url,
            "normalized_question": request.question,
            "normalized_conversation_context": state.get("conversation_context", "")[
                -settings.conversation_max_characters :
            ],
            "repair_attempts": 0,
            "repair_attempted": False,
        }

    def after_validation(state: RoutingState) -> str:
        return "finalize" if state.get("validation_failed") else "guard_and_route"

    async def guard_and_route(state: RoutingState) -> RoutingState:
        try:
            raw = await model.generate(
                routing_prompt(
                    state["normalized_repo_url"],
                    state["normalized_question"],
                    state.get("normalized_conversation_context", ""),
                )
            )
            return {"raw_model_response": raw, "model_failed": False}
        except OllamaError:
            return {"model_failed": True, "parse_error": "Model service unavailable."}

    def parse_decision(state: RoutingState) -> RoutingState:
        if state.get("model_failed"):
            return {}
        try:
            accepted, reason, selected, needs_fallback = parse_router_decision(
                state.get("raw_model_response", ""), settings.router_max_agents
            )
        except ValueError as exc:
            return {"parse_error": str(exc)[:500], "needs_fallback": False}
        overview_agents = broad_overview_route(
            state["normalized_question"], settings.router_max_agents
        )
        if overview_agents:
            was_rejected = not accepted
            accepted = True
            if was_rejected:
                reason = "This is a valid high-level repository overview question."
            selected = overview_agents
        source = RoutingSource.REPAIR if state.get("repair_attempts", 0) else RoutingSource.MODEL
        return {
            "accepted": accepted,
            "reason": reason,
            "selected_agents": selected,
            "routing_source": source,
            "parse_error": "",
            "needs_fallback": needs_fallback,
        }

    def after_parse(state: RoutingState) -> str:
        if state.get("model_failed") or state.get("needs_fallback"):
            return "deterministic_fallback"
        if state.get("parse_error"):
            if state.get("repair_attempts", 0) < settings.router_max_repair_attempts:
                return "repair_once"
            return "deterministic_fallback"
        return "finalize"

    async def repair_once(state: RoutingState) -> RoutingState:
        attempts = state.get("repair_attempts", 0) + 1
        try:
            raw = await model.generate(
                repair_prompt(state.get("raw_model_response", ""), state.get("parse_error", ""))
            )
            return {
                "raw_model_response": raw,
                "repair_attempts": attempts,
                "repair_attempted": True,
                "model_failed": False,
            }
        except OllamaError:
            return {
                "repair_attempts": attempts,
                "repair_attempted": True,
                "model_failed": True,
            }

    def fallback(state: RoutingState) -> RoutingState:
        accepted, reason, selected = deterministic_fallback(
            state["normalized_question"], settings.router_max_agents
        )
        return {
            "accepted": accepted,
            "reason": reason,
            "selected_agents": selected,
            "routing_source": RoutingSource.FALLBACK,
        }

    def finalize(state: RoutingState) -> RoutingState:
        return {
            "accepted": state.get("accepted", False),
            "reason": state.get("reason", "The request could not be routed safely."),
            "selected_agents": state.get("selected_agents", []),
            "repair_attempted": state.get("repair_attempted", False),
            "routing_source": state.get("routing_source", RoutingSource.FALLBACK),
        }

    graph = StateGraph(RoutingState)
    graph.add_node("validate_request", validate_request)
    graph.add_node("guard_and_route", guard_and_route)
    graph.add_node("parse_decision", parse_decision)
    graph.add_node("repair_once", repair_once)
    graph.add_node("deterministic_fallback", fallback)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "validate_request")
    graph.add_conditional_edges(
        "validate_request",
        after_validation,
        {"guard_and_route": "guard_and_route", "finalize": "finalize"},
    )
    graph.add_edge("guard_and_route", "parse_decision")
    graph.add_conditional_edges(
        "parse_decision",
        after_parse,
        {
            "repair_once": "repair_once",
            "deterministic_fallback": "deterministic_fallback",
            "finalize": "finalize",
        },
    )
    graph.add_edge("repair_once", "parse_decision")
    graph.add_edge("deterministic_fallback", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()
