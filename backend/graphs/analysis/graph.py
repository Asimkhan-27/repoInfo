"""Compiled session-bound, selectively fanned-out repository analysis graph."""

import asyncio
import logging
import math
import time
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langchain_core.messages import AIMessage, RemoveMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Overwrite, Send

from backend.core.config import Settings
from backend.graphs.analysis.citations import validate_citations
from backend.graphs.analysis.context import slice_contexts
from backend.graphs.analysis.models import (
    Evidence,
    SpecialistPayload,
    SpecialistResult,
    SynthesisPayload,
    parse_json_model,
)
from backend.graphs.analysis.prompts import (
    repair_prompt,
    specialist_prompt,
    specialist_repair_prompt,
    synthesis_prompt,
)
from backend.graphs.analysis.state import AnalysisState
from backend.graphs.analysis.workflow import AnalysisWorkflow
from backend.schemas.planning import RoutingSource
from backend.services.answer_cache import CacheIdentity, build_cache_identity
from backend.services.git_repositories import DirtyRepositoryError, RepositoryGitError
from backend.services.ollama import OllamaError

logger = logging.getLogger(__name__)


def _log_stage(state: AnalysisState, stage: str, started: float) -> None:
    logger.info(
        "analysis_stage request_id=%s repository_id=%s commit=%s stage=%s duration_seconds=%.3f",
        state["request_id"],
        state.get("repository_id", "unknown"),
        str(state.get("commit_sha", ""))[:12],
        stage,
        time.perf_counter() - started,
    )


@dataclass
class AnalysisServices:
    sessions: object
    metadata: object
    storage: object
    git: object
    indexer: object
    routing_graph: object
    model: object
    settings: Settings
    cache: object | None = None
    singleflight: object | None = None
    progress: object | None = None
    limiter: asyncio.Semaphore = field(init=False)

    def __post_init__(self) -> None:
        self.limiter = asyncio.Semaphore(self.settings.specialist_max_concurrency)


def _history(state: AnalysisState, settings: Settings) -> str:
    messages = state.get("messages", [])[:-1]
    selected: list[str] = []
    characters = 0
    for message in reversed(messages[-settings.conversation_max_messages :]):
        content = str(message.content)
        if characters + len(content) > settings.conversation_max_characters:
            break
        role = "User" if message.type == "human" else "Assistant"
        selected.append(f"{role}: {content}")
        characters += len(content)
    return "\n".join(reversed(selected))


async def _generate(services: AnalysisServices, prompt: str, timeout: float, tokens: int) -> str:
    async def limited_generation() -> str:
        async with services.limiter:
            return await services.model.generate(
                prompt,
                timeout_seconds=timeout,
                output_tokens=tokens,
                context_size=services.settings.ollama_context_size,
            )

    # Include time spent waiting for the analysis-level model slot.
    return await asyncio.wait_for(limited_generation(), timeout=timeout)


def build_analysis_workflow(services: AnalysisServices) -> AnalysisWorkflow:
    settings = services.settings

    async def validate_session_repository(state: AnalysisState) -> AnalysisState:
        from uuid import UUID

        session_id = UUID(state["session_id"])
        if not services.sessions.contains(session_id):
            return _failure("The session is unknown. Select a repository again.", "unknown_session")
        repository_id = services.sessions.get_binding(session_id)
        if repository_id is None:
            return _failure("The session is not bound to a repository.", "unbound_session")
        repository = services.metadata.get_by_id(repository_id)
        if repository is None:
            return _failure(
                "Repository metadata is missing. Select it again.", "missing_repository"
            )
        if repository.state != "ready" or not repository.commit_sha:
            return _failure("The repository is not ready. Prepare it again.", "stale_repository")
        working_tree = services.storage.working_tree(repository.storage_key)
        try:
            validated = await asyncio.to_thread(services.git.validate, working_tree)
        except DirtyRepositoryError:
            return _failure(
                "The repository has analyzable local changes. Reclone or prepare it again.",
                "dirty_repository",
            )
        except RepositoryGitError:
            return _failure(
                "The local repository is no longer valid. Prepare it again.", "stale_clone"
            )
        if validated.commit_sha != repository.commit_sha:
            return _failure(
                "The local commit changed. Prepare the repository again.", "stale_commit"
            )
        index = await asyncio.to_thread(services.indexer.inspect, repository, repository.commit_sha)
        if index is None:
            return _failure(
                "The current repository index is not ready. Prepare it again.", "stale_index"
            )
        return {
            "repository_id": repository.id,
            "repository_url": repository.canonical_url,
            "commit_sha": repository.commit_sha,
            "working_tree": str(working_tree),
            "routing_source": RoutingSource.FALLBACK.value,
            "retrieval_count": 0,
        }

    def after_validation(state: AnalysisState) -> str:
        return "safe_failure" if state.get("safe_error") else "build_cache_identity"

    def build_cache_identity_node(state: AnalysisState) -> AnalysisState:
        if not settings.answer_cache_enabled or services.cache is None:
            return {"cache_status": "bypassed", "cache_hit": False}
        identity = build_cache_identity(
            state["repository_id"],
            state["commit_sha"],
            state["question"],
            _history(state, settings),
            settings,
        )
        _emit(services, state, "cache_check", cache_status="checking")
        return {
            "cache_key": identity.cache_key,
            "cache_identity": asdict(identity),
            "cache_status": "miss",
            "cache_hit": False,
        }

    async def lookup_cache(state: AnalysisState) -> AnalysisState:
        if state.get("cache_status") == "bypassed":
            return {}
        try:
            record = await asyncio.to_thread(services.cache.get, state["cache_key"])
            waited = False
            acquired = False
            if record is None and services.singleflight is not None:
                waited = await services.singleflight.acquire(
                    state["cache_key"], state["request_id"]
                )
                acquired = True
                if waited:
                    logger.info(
                        "answer_cache_singleflight_wait request_id=%s repository_id=%s commit=%s",
                        state["request_id"],
                        state["repository_id"],
                        state["commit_sha"][:12],
                    )
                record = await asyncio.to_thread(services.cache.get, state["cache_key"])
            if record is None:
                logger.info(
                    "answer_cache_miss request_id=%s repository_id=%s commit=%s waited=%s",
                    state["request_id"],
                    state["repository_id"],
                    state["commit_sha"][:12],
                    waited,
                )
                return {
                    "cache_status": "miss",
                    "singleflight_waited": waited,
                    "singleflight_owned": acquired,
                }
            _emit(services, state, "cache_hit", cache_status="candidate", waited=waited)
            return {
                "cache_status": "hit",
                "cache_record": {
                    "repository_id": record.repository_id,
                    "commit_sha": record.commit_sha,
                    "answer_status": record.answer_status,
                    "answer_text": record.answer_text,
                    "public_response": record.public_response,
                    "evidence_snapshot": record.evidence_snapshot,
                },
                "singleflight_waited": waited,
                "singleflight_owned": acquired,
            }
        except Exception:
            return {
                "cache_status": "bypassed",
                "notices": [*state.get("notices", []), "Answer cache lookup failed safely."],
            }

    def after_cache_lookup(state: AnalysisState) -> str:
        return (
            "validate_cached_citations" if state.get("cache_status") == "hit" else "guard_and_route"
        )

    def validate_cached_citations(state: AnalysisState) -> AnalysisState:
        record = state["cache_record"]
        try:
            if (
                record["repository_id"] != state["repository_id"]
                or record["commit_sha"] != state["commit_sha"]
            ):
                raise ValueError("Cache identity mismatch.")
            evidence = [Evidence(**item) for item in record["evidence_snapshot"]]
            catalog = {item.source_id: item for item in evidence}
            public = record["public_response"]
            source_ids = [item["source_id"] for item in public["citations"]]
            answer, citations, notices = validate_citations(
                record["answer_text"],
                source_ids,
                set(source_ids),
                catalog,
                state["repository_id"],
                state["commit_sha"],
                Path(state["working_tree"]),
            )
            if notices or len(citations) != len(source_ids):
                raise ValueError("Cached citations are stale.")
            return {
                "cache_valid": True,
                "answer": answer,
                "citations": [item.model_dump() for item in citations],
            }
        except Exception:
            with suppress(Exception):
                services.cache.delete(state["cache_key"])
            logger.info(
                "answer_cache_stale request_id=%s repository_id=%s commit=%s",
                state["request_id"],
                state["repository_id"],
                state["commit_sha"][:12],
            )
            return {"cache_valid": False, "cache_status": "stale", "cache_hit": False}

    def after_cache_validation(state: AnalysisState) -> str:
        if state.get("cache_valid"):
            return "prepare_cached_response"
        if state.get("singleflight_owned") or services.singleflight is None:
            return "guard_and_route"
        return "coordinate_stale_miss"

    async def coordinate_stale_miss(state: AnalysisState) -> AnalysisState:
        try:
            waited = await services.singleflight.acquire(state["cache_key"], state["request_id"])
            if waited:
                logger.info(
                    "answer_cache_singleflight_wait request_id=%s repository_id=%s commit=%s",
                    state["request_id"],
                    state["repository_id"],
                    state["commit_sha"][:12],
                )
            record = await asyncio.to_thread(services.cache.get, state["cache_key"])
            if record is None:
                return {
                    "cache_status": "stale",
                    "singleflight_waited": waited,
                    "singleflight_owned": True,
                }
            _emit(services, state, "cache_hit", cache_status="candidate", waited=waited)
            return {
                "cache_status": "hit",
                "cache_record": {
                    "repository_id": record.repository_id,
                    "commit_sha": record.commit_sha,
                    "answer_status": record.answer_status,
                    "answer_text": record.answer_text,
                    "public_response": record.public_response,
                    "evidence_snapshot": record.evidence_snapshot,
                },
                "singleflight_waited": waited,
                "singleflight_owned": True,
            }
        except Exception:
            return {
                "cache_status": "bypassed",
                "notices": [
                    *state.get("notices", []),
                    "Answer cache coordination failed safely.",
                ],
            }

    def after_stale_coordination(state: AnalysisState) -> str:
        return (
            "validate_cached_citations" if state.get("cache_status") == "hit" else "guard_and_route"
        )

    def prepare_cached_response(state: AnalysisState) -> AnalysisState:
        public = state["cache_record"]["public_response"]
        with suppress(Exception):
            services.cache.mark_hit(state["cache_key"])
        logger.info(
            "answer_cache_hit request_id=%s repository_id=%s commit=%s",
            state["request_id"],
            state["repository_id"],
            state["commit_sha"][:12],
        )
        return {
            "status": public["status"],
            "answer": state["answer"],
            "citations": state["citations"],
            "selected_specialists": public["selected_specialists"],
            "completed_specialists": public["completed_specialists"],
            "failed_specialists": public["failed_specialists"],
            "routing_source": public["routing_source"],
            "retrieval_count": public["retrieval_count"],
            "notices": public["notices"],
            "cache_status": "hit",
            "cache_hit": True,
        }

    async def guard_and_route(state: AnalysisState) -> AnalysisState:
        started = time.perf_counter()
        _emit(services, state, "routing")
        try:
            decision = await services.routing_graph.ainvoke(
                {
                    "repo_url": state["repository_url"],
                    "question": state["question"],
                    "conversation_context": _history(state, settings),
                }
            )
        except Exception:
            _log_stage(state, "routing", started)
            return _failure("The question could not be routed safely.", "routing_failed")
        _log_stage(state, "routing", started)
        return {
            "accepted": bool(decision.get("accepted")),
            "routing_reason": decision.get("reason", ""),
            "selected_specialists": decision.get("selected_agents", []),
            "routing_source": str(
                getattr(
                    decision.get("routing_source", RoutingSource.FALLBACK),
                    "value",
                    decision.get("routing_source", RoutingSource.FALLBACK),
                )
            ),
        }

    def after_routing(state: AnalysisState) -> str:
        if state.get("safe_error"):
            return "safe_failure"
        return "shared_retrieval" if state.get("accepted") else "finalize_rejection"

    async def shared_retrieval(state: AnalysisState) -> AnalysisState:
        started = time.perf_counter()
        _emit(services, state, "retrieval")
        repository = services.metadata.get_by_id(state["repository_id"])
        try:
            results = await asyncio.to_thread(
                services.indexer.retrieve,
                repository,
                state["question"],
                settings.retrieval_default_k,
                settings.retrieval_fetch_k,
            )
        except Exception:
            _log_stage(state, "retrieval", started)
            return _failure("Repository evidence retrieval failed safely.", "retrieval_failed")
        evidence: list[Evidence] = []
        seen: set[str] = set()
        characters = 0
        for result in results:
            if result.chunk_id in seen or not result.text.strip():
                continue
            if result.distance is None or not math.isfinite(result.distance):
                continue
            if characters + len(result.text) > settings.retrieval_max_characters:
                continue
            seen.add(result.chunk_id)
            characters += len(result.text)
            evidence.append(
                Evidence(
                    source_id=f"S{len(evidence) + 1}",
                    chunk_id=result.chunk_id,
                    repository_id=state["repository_id"],
                    commit_sha=state["commit_sha"],
                    relative_path=result.relative_path,
                    language=result.language,
                    start_line=result.start_line,
                    end_line=result.end_line,
                    symbol_name=result.symbol_name,
                    symbol_kind=result.symbol_kind,
                    text=result.text,
                    distance=result.distance,
                )
            )
        _log_stage(state, "retrieval", started)
        return {
            "retrieved": evidence,
            "source_catalog": {item.source_id: item for item in evidence},
            "retrieval_count": len(evidence),
        }

    def after_retrieval(state: AnalysisState) -> str:
        if state.get("safe_error"):
            return "safe_failure"
        return "prepare_agent_contexts" if state.get("retrieved") else "insufficient_evidence"

    def prepare_agent_contexts(state: AnalysisState) -> AnalysisState:
        _emit(
            services,
            state,
            "specialists_started",
            count=len(state["selected_specialists"]),
        )
        return {
            "agent_contexts": slice_contexts(
                state["selected_specialists"],
                state["retrieved"],
                settings.specialist_max_chunks,
                settings.specialist_max_characters,
            )
        }

    def dispatch_specialists(state: AnalysisState):
        return [
            Send(
                "run_specialist",
                {
                    **state,
                    "agent_id": agent_id,
                    "agent_context": state["agent_contexts"][agent_id],
                    "specialist_results": [],
                },
            )
            for agent_id in state["selected_specialists"]
        ]

    async def run_specialist(state: AnalysisState) -> AnalysisState:
        agent_id = state["agent_id"]
        started = time.perf_counter()
        allowed = {item.source_id for item in state["agent_context"]}
        try:
            raw = await _generate(
                services,
                specialist_prompt(
                    agent_id,
                    state["question"],
                    state["repository_url"],
                    state["commit_sha"],
                    _history(state, settings),
                    state["agent_context"],
                ),
                settings.specialist_timeout_seconds,
                settings.specialist_output_tokens,
            )
            try:
                parsed = parse_json_model(raw, SpecialistPayload)
            except ValueError:
                repaired = await _generate(
                    services,
                    specialist_repair_prompt(raw, sorted(allowed)),
                    settings.specialist_timeout_seconds,
                    settings.specialist_output_tokens,
                )
                parsed = parse_json_model(repaired, SpecialistPayload)
            source_ids = tuple(item for item in parsed.source_ids if item in allowed)
            result = SpecialistResult(
                agent_id,
                "completed",
                tuple(parsed.findings),
                source_ids,
                tuple(parsed.limitations),
                elapsed_seconds=round(time.perf_counter() - started, 3),
            )
        except TimeoutError:
            result = SpecialistResult(
                agent_id, "timed_out", safe_error="Specialist timed out safely."
            )
        except OllamaError:
            result = SpecialistResult(
                agent_id,
                "failed",
                safe_error="Ollama specialist generation was unavailable or timed out.",
            )
        except ValueError:
            result = SpecialistResult(
                agent_id,
                "failed",
                safe_error="Specialist returned invalid structured output after one repair.",
            )
        except Exception:
            result = SpecialistResult(
                agent_id, "failed", safe_error="Specialist failed unexpectedly and safely."
            )
        if result.status != "completed":
            logger.warning(
                "specialist_incomplete request_id=%s agent_id=%s status=%s reason=%s",
                state["request_id"],
                agent_id,
                result.status,
                result.safe_error,
            )
        _emit(
            services,
            state,
            "specialist_completed" if result.status == "completed" else "specialist_failed",
            agent_id=agent_id,
        )
        _log_stage(state, f"specialist:{agent_id}", started)
        return {"specialist_results": [result]}

    def merge_specialist_results(state: AnalysisState) -> AnalysisState:
        by_id = {item.agent_id: item for item in state.get("specialist_results", [])}
        ordered = [by_id[item] for item in state["selected_specialists"] if item in by_id]
        completed = [item.agent_id for item in ordered if item.status == "completed"]
        failed = [item for item in state["selected_specialists"] if item not in completed]
        notices = [
            next(
                (
                    result.safe_error
                    for result in ordered
                    if result.agent_id == agent_id and result.safe_error
                ),
                f"{agent_id} specialist did not complete.",
            )
            for agent_id in failed
        ]
        allowed_source_ids = list(
            dict.fromkeys(
                source_id
                for result in ordered
                if result.status == "completed"
                for source_id in result.source_ids
                if source_id in state["source_catalog"]
            )
        )
        return {
            "specialist_results": Overwrite(ordered),
            "completed_specialists": completed,
            "failed_specialists": failed,
            "allowed_source_ids": allowed_source_ids,
            "notices": [*state.get("notices", []), *notices],
        }

    def after_merge(state: AnalysisState) -> str:
        if not state.get("completed_specialists"):
            return "safe_failure"
        return "synthesize_answer" if state.get("allowed_source_ids") else "ungrounded_findings"

    async def synthesize_answer(state: AnalysisState) -> AnalysisState:
        started = time.perf_counter()
        _emit(services, state, "synthesis")
        prompt = synthesis_prompt(
            state["question"],
            _history(state, settings),
            state["specialist_results"],
            state["allowed_source_ids"],
            {
                source_id: state["source_catalog"][source_id]
                for source_id in state["allowed_source_ids"]
            },
            state.get("notices", []),
        )
        raw = ""
        try:
            raw = await _generate(
                services,
                prompt,
                settings.synthesis_timeout_seconds,
                settings.synthesis_output_tokens,
            )
            parsed = parse_json_model(raw, SynthesisPayload)
        except (TimeoutError, OllamaError, ValueError):
            try:
                repaired = await _generate(
                    services,
                    repair_prompt(raw),
                    settings.synthesis_timeout_seconds,
                    settings.synthesis_output_tokens,
                )
                parsed = parse_json_model(repaired, SynthesisPayload)
            except (TimeoutError, OllamaError, ValueError):
                findings = [
                    finding
                    for result in state["specialist_results"]
                    if result.status == "completed"
                    for finding in result.findings
                ]
                source_ids = [
                    source_id
                    for result in state["specialist_results"]
                    if result.status == "completed"
                    for source_id in result.source_ids
                ]
                _log_stage(state, "synthesis", started)
                return {
                    "synthesis_answer": " ".join(dict.fromkeys(findings))
                    or "The available evidence could not be synthesized safely.",
                    "synthesis_source_ids": list(dict.fromkeys(source_ids)),
                    "status": "partial",
                    "notices": [
                        *state.get("notices", []),
                        "Structured answer synthesis failed; validated specialist findings "
                        "were used.",
                    ],
                }
        _log_stage(state, "synthesis", started)
        return {
            "synthesis_answer": parsed.answer,
            "synthesis_source_ids": parsed.source_ids,
            "status": "partial" if state.get("failed_specialists") else "answered",
            "notices": [*state.get("notices", []), *parsed.limitations],
        }

    def validate_answer_citations(state: AnalysisState) -> AnalysisState:
        started = time.perf_counter()
        _emit(services, state, "citation_validation")
        answer, citations, notices = validate_citations(
            state["synthesis_answer"],
            state.get("synthesis_source_ids", []),
            set(state.get("allowed_source_ids", [])),
            state["source_catalog"],
            state["repository_id"],
            state["commit_sha"],
            Path(state["working_tree"]),
        )
        status = state.get("status", "answered")
        if not citations:
            status = "failed" if not answer else "partial"
            notices.append("No answer citations passed source validation.")
        _log_stage(state, "citation_validation", started)
        return {
            "answer": answer,
            "citations": [citation.model_dump() for citation in citations],
            "status": status,
            "notices": [*state.get("notices", []), *notices],
        }

    def write_cache(state: AnalysisState) -> AnalysisState:
        if state.get("cache_status") == "bypassed" or services.cache is None:
            return {"cache_hit": False}
        cacheable = (
            (
                state.get("status") == "answered"
                or (state.get("status") == "partial" and bool(state.get("citations")))
            )
            and bool(state.get("answer", "").strip())
            and bool(state.get("citations"))
        )
        if not cacheable:
            return {"cache_hit": False}
        cited_ids = {item["source_id"] for item in state["citations"]}
        evidence = [
            asdict(item)
            for source_id, item in state["source_catalog"].items()
            if source_id in cited_ids
        ]
        public = {
            "status": state["status"],
            "selected_specialists": state.get("selected_specialists", []),
            "completed_specialists": state.get("completed_specialists", []),
            "failed_specialists": state.get("failed_specialists", []),
            "routing_source": state.get("routing_source", "fallback"),
            "retrieval_count": state.get("retrieval_count", 0),
            "notices": state.get("notices", []),
            "citations": state["citations"],
        }
        try:
            identity = CacheIdentity(**state["cache_identity"])
            services.cache.put(
                identity,
                state["repository_id"],
                state["commit_sha"],
                state["status"],
                state["answer"],
                public,
                evidence,
            )
            return {"cache_status": "miss", "cache_hit": False}
        except Exception:
            logger.warning(
                "answer_cache_write_failed request_id=%s repository_id=%s commit=%s",
                state["request_id"],
                state["repository_id"],
                state["commit_sha"][:12],
            )
            return {
                "cache_status": "write_failed",
                "cache_hit": False,
                "notices": [*state.get("notices", []), "Answer cache write failed safely."],
            }

    def finalize_rejection(state: AnalysisState) -> AnalysisState:
        return {
            "status": "rejected",
            "answer": state.get("routing_reason")
            or "This question is outside repository analysis scope.",
            "citations": [],
            "completed_specialists": [],
            "failed_specialists": [],
        }

    def insufficient_evidence(state: AnalysisState) -> AnalysisState:
        return {
            "status": "partial",
            "answer": "The ready index did not contain enough relevant evidence to answer safely.",
            "citations": [],
            "completed_specialists": [],
            "failed_specialists": state.get("selected_specialists", []),
            "notices": ["No relevant indexed chunks were retrieved."],
        }

    def ungrounded_findings(state: AnalysisState) -> AnalysisState:
        return {
            "status": "partial",
            "answer": (
                "Specialists produced findings but no retrieved sources supported them safely."
            ),
            "citations": [],
            "notices": [
                *state.get("notices", []),
                "No successful specialist supplied a valid evidence source.",
            ],
        }

    def safe_failure(state: AnalysisState) -> AnalysisState:
        return {
            "status": "failed",
            "answer": state.get("safe_error", "Repository analysis failed safely."),
            "citations": [],
            "completed_specialists": [],
            "failed_specialists": state.get("selected_specialists", []),
        }

    def append_conversation(state: AnalysisState) -> AnalysisState:
        assistant = AIMessage(content=state["answer"], id=f"{state['request_id']}-assistant")
        combined = [*state.get("messages", []), assistant]
        kept = []
        characters = 0
        for message in reversed(combined):
            length = len(str(message.content))
            if len(kept) >= settings.conversation_max_messages:
                break
            if kept and characters + length > settings.conversation_max_characters:
                break
            kept.append(message)
            characters += length
        kept_ids = {message.id for message in kept}
        removals = [
            RemoveMessage(id=message.id)
            for message in state.get("messages", [])
            if message.id and message.id not in kept_ids
        ]
        return {"messages": [*removals, assistant]}

    def finalize(state: AnalysisState) -> AnalysisState:
        return {
            "retrieved": [],
            "source_catalog": {},
            "agent_contexts": {},
            "agent_context": [],
            "specialist_results": Overwrite([]),
            "cache_record": {},
            "cache_identity": {},
            "cache_key": "",
        }

    graph = StateGraph(AnalysisState)
    for name, node in (
        ("validate_session_repository", validate_session_repository),
        ("build_cache_identity", build_cache_identity_node),
        ("lookup_cache", lookup_cache),
        ("validate_cached_citations", validate_cached_citations),
        ("coordinate_stale_miss", coordinate_stale_miss),
        ("prepare_cached_response", prepare_cached_response),
        ("guard_and_route", guard_and_route),
        ("shared_retrieval", shared_retrieval),
        ("prepare_agent_contexts", prepare_agent_contexts),
        ("run_specialist", run_specialist),
        ("merge_specialist_results", merge_specialist_results),
        ("synthesize_answer", synthesize_answer),
        ("validate_citations", validate_answer_citations),
        ("write_cache", write_cache),
        ("finalize_rejection", finalize_rejection),
        ("insufficient_evidence", insufficient_evidence),
        ("ungrounded_findings", ungrounded_findings),
        ("safe_failure", safe_failure),
        ("append_conversation", append_conversation),
        ("finalize", finalize),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "validate_session_repository")
    graph.add_conditional_edges(
        "validate_session_repository",
        after_validation,
        {"build_cache_identity": "build_cache_identity", "safe_failure": "safe_failure"},
    )
    graph.add_edge("build_cache_identity", "lookup_cache")
    graph.add_conditional_edges(
        "lookup_cache",
        after_cache_lookup,
        {
            "validate_cached_citations": "validate_cached_citations",
            "guard_and_route": "guard_and_route",
        },
    )
    graph.add_conditional_edges(
        "validate_cached_citations",
        after_cache_validation,
        {
            "prepare_cached_response": "prepare_cached_response",
            "guard_and_route": "guard_and_route",
            "coordinate_stale_miss": "coordinate_stale_miss",
        },
    )
    graph.add_conditional_edges(
        "coordinate_stale_miss",
        after_stale_coordination,
        {
            "validate_cached_citations": "validate_cached_citations",
            "guard_and_route": "guard_and_route",
        },
    )
    graph.add_edge("prepare_cached_response", "append_conversation")
    graph.add_conditional_edges(
        "guard_and_route",
        after_routing,
        {
            "shared_retrieval": "shared_retrieval",
            "finalize_rejection": "finalize_rejection",
            "safe_failure": "safe_failure",
        },
    )
    graph.add_conditional_edges(
        "shared_retrieval",
        after_retrieval,
        {
            "prepare_agent_contexts": "prepare_agent_contexts",
            "insufficient_evidence": "insufficient_evidence",
            "safe_failure": "safe_failure",
        },
    )
    graph.add_conditional_edges("prepare_agent_contexts", dispatch_specialists, ["run_specialist"])
    graph.add_edge("run_specialist", "merge_specialist_results")
    graph.add_conditional_edges(
        "merge_specialist_results",
        after_merge,
        {
            "synthesize_answer": "synthesize_answer",
            "ungrounded_findings": "ungrounded_findings",
            "safe_failure": "safe_failure",
        },
    )
    graph.add_edge("synthesize_answer", "validate_citations")
    graph.add_edge("validate_citations", "write_cache")
    graph.add_edge("write_cache", "append_conversation")
    graph.add_edge("finalize_rejection", "append_conversation")
    graph.add_edge("insufficient_evidence", "append_conversation")
    graph.add_edge("ungrounded_findings", "append_conversation")
    graph.add_edge("safe_failure", "append_conversation")
    graph.add_edge("append_conversation", "finalize")
    graph.add_edge("finalize", END)
    checkpointer = InMemorySaver()
    compiled = graph.compile(checkpointer=checkpointer)
    return AnalysisWorkflow(
        compiled, checkpointer, settings.conversation_max_sessions, services.singleflight
    )


def _failure(message: str, code: str) -> AnalysisState:
    return {"safe_error": message, "error_code": code}


def _emit(services: AnalysisServices, state: AnalysisState, event: str, **data: object) -> None:
    if services.progress is not None:
        services.progress.emit(state["request_id"], event, **data)
