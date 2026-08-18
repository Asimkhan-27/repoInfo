"""Compiled LangGraph for consistent, safe repository preparation."""

import asyncio
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from backend.graphs.preparation.state import PreparationGraphState
from backend.schemas.repositories import (
    InspectionState,
    PreparationAction,
    RepositoryPrepareRequest,
)
from backend.services.git_repositories import RepositoryGitError
from backend.services.repositories import RepositoryInspector
from backend.services.repository_locks import RepositoryOperationLocks
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage
from backend.services.sessions import SessionConflictError, SessionService

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparationServices:
    metadata: RepositoryMetadataStore
    storage: RepositoryStorage
    sessions: SessionService
    locks: RepositoryOperationLocks
    git: object
    inspector: RepositoryInspector
    indexer: object | None = None


def build_preparation_graph(services: PreparationServices):
    """Compile the bounded repository preparation workflow."""

    def validate_request(state: PreparationGraphState) -> PreparationGraphState:
        try:
            request = RepositoryPrepareRequest(
                session_id=state["session_id"], repo_url=state["repo_url"], action=state["action"]
            )
        except ValidationError:
            return {"success": False, "safe_error": "Invalid repository preparation request."}
        owner, name = request.repo_url.removeprefix("https://github.com/").split("/")
        return {
            "session_id": str(request.session_id),
            "normalized_url": request.repo_url,
            "action": request.action.value,
            "owner": owner,
            "repository_name": name,
            "storage_key": services.storage.storage_key(request.repo_url),
            "success": False,
            "lock_acquired": False,
            "lock_released": False,
            "staged_created": False,
            "promotion_succeeded": False,
            "metadata_persisted": False,
            "cleanup_completed": False,
        }

    def after_validation(state: PreparationGraphState) -> str:
        return "safe_failure" if state.get("safe_error") else "inspect_local_state"

    async def inspect_local_state(state: PreparationGraphState) -> PreparationGraphState:
        inspection, record, _ = await asyncio.to_thread(
            services.inspector.inspect, state["normalized_url"]
        )
        ready = inspection is InspectionState.READY_EXISTING
        return {
            "inspection_state": inspection.value,
            "existing_repository_id": record.id if record else None,
            "existing_commit_sha": record.commit_sha if record else None,
            "existing_default_branch": record.default_branch if record else None,
            "existing_last_refreshed_at": (
                record.last_refreshed_at.isoformat()
                if record and record.last_refreshed_at
                else None
            ),
            "existed_ready_before": ready,
        }

    def validate_session_binding(state: PreparationGraphState) -> PreparationGraphState:
        session_id = UUID(state["session_id"])
        bound_id = services.sessions.get_binding(session_id)
        if bound_id is None:
            return {}
        bound = services.metadata.get_by_id(bound_id)
        same_repository = bound is not None and bound.canonical_url == state["normalized_url"]
        if same_repository and state["action"] == PreparationAction.USE_EXISTING.value:
            return {}
        return {
            "safe_error": ("Session is already bound to a repository. Use Change repository first.")
        }

    def after_session_validation(state: PreparationGraphState) -> str:
        return "safe_failure" if state.get("safe_error") else "validate_action"

    def validate_action(state: PreparationGraphState) -> PreparationGraphState:
        action = PreparationAction(state["action"])
        inspection = InspectionState(state["inspection_state"])
        valid = action in RepositoryInspector.allowed_actions(inspection)
        return {
            "action_valid": valid,
            "safe_error": None if valid else "Action is not allowed for the current local state.",
        }

    def action_branch(state: PreparationGraphState) -> str:
        if not state["action_valid"]:
            return "safe_failure"
        if state["action"] == PreparationAction.USE_EXISTING.value:
            return "validate_existing_clone"
        return "stage_clone"

    async def validate_existing_clone(state: PreparationGraphState) -> PreparationGraphState:
        try:
            validated = await asyncio.to_thread(
                services.git.validate, services.storage.working_tree(state["storage_key"])
            )
            return {
                "commit_sha": validated.commit_sha,
                "default_branch": validated.default_branch,
                "repository_id": state["existing_repository_id"],
                "success": True,
            }
        except RepositoryGitError:
            return {"safe_error": "The existing local repository is not valid.", "success": False}

    def after_existing(state: PreparationGraphState) -> str:
        return "inspect_index" if state.get("success") else "safe_failure"

    async def stage_clone(state: PreparationGraphState) -> PreparationGraphState:
        if not services.locks.acquire(state["storage_key"]):
            return {"safe_error": "A repository operation is already in progress."}
        staging: Path | None = None
        try:
            staging = await asyncio.to_thread(
                services.storage.create_staging_directory, state["storage_key"]
            )
            await asyncio.to_thread(
                services.git.clone, state["normalized_url"], staging / "working-tree"
            )
            return {
                "staging_path": str(staging),
                "lock_acquired": True,
                "staged_created": True,
            }
        except RepositoryGitError as exc:
            return {
                "staging_path": str(staging) if staging else "",
                "lock_acquired": True,
                "staged_created": staging is not None,
                "safe_error": str(exc),
            }
        except OSError:
            return {
                "staging_path": str(staging) if staging else "",
                "lock_acquired": True,
                "staged_created": staging is not None,
                "safe_error": "Repository staging could not be created safely.",
            }

    def after_stage(state: PreparationGraphState) -> str:
        return "cleanup" if state.get("safe_error") else "validate_staged_clone"

    async def validate_staged_clone(state: PreparationGraphState) -> PreparationGraphState:
        try:
            validated = await asyncio.to_thread(
                services.git.validate, Path(state["staging_path"]) / "working-tree"
            )
            return {"commit_sha": validated.commit_sha, "default_branch": validated.default_branch}
        except RepositoryGitError as exc:
            return {"safe_error": str(exc)}

    def after_staged_validation(state: PreparationGraphState) -> str:
        return "cleanup" if state.get("safe_error") else "promote_clone"

    async def promote_clone(state: PreparationGraphState) -> PreparationGraphState:
        try:
            path = await asyncio.to_thread(
                services.storage.promote,
                Path(state["staging_path"]) / "working-tree",
                state["storage_key"],
            )
            return {"local_path": str(path), "promotion_succeeded": True}
        except (OSError, ValueError):
            return {
                "safe_error": "The validated repository could not be promoted safely.",
                "promotion_succeeded": False,
            }

    def after_promote(state: PreparationGraphState) -> str:
        return "cleanup" if state.get("safe_error") else "persist_metadata"

    def persist_metadata(state: PreparationGraphState) -> PreparationGraphState:
        try:
            record = services.metadata.upsert(
                canonical_url=state["normalized_url"],
                owner=state["owner"],
                name=state["repository_name"],
                storage_key=state["storage_key"],
                local_path=state["local_path"],
                state="ready",
                commit_sha=state["commit_sha"],
                default_branch=state.get("default_branch"),
                refreshed=True,
            )
            return {
                "repository_id": record.id,
                "success": True,
                "metadata_persisted": True,
            }
        except sqlite3.Error:
            return {
                "success": False,
                "safe_error": "Repository metadata could not be persisted safely.",
                "metadata_persisted": False,
            }

    def after_persistence(state: PreparationGraphState) -> str:
        return "inspect_index" if state.get("metadata_persisted") else "cleanup"

    async def inspect_index(state: PreparationGraphState) -> PreparationGraphState:
        if services.indexer is None:
            return {
                "index_status": "ready",
                "index_result": "reused",
                "index_chunk_count": 0,
                "index_file_count": 0,
            }
        repository = services.metadata.get_by_id(state["repository_id"])
        if repository is None or not state.get("commit_sha"):
            return {"index_status": "failed", "index_safe_error": "Repository metadata is missing."}
        record = await asyncio.to_thread(services.indexer.inspect, repository, state["commit_sha"])
        if record is None:
            return {"index_status": "missing"}
        return {
            "index_status": "ready",
            "index_result": "reused",
            "index_chunk_count": record.chunk_count,
            "index_file_count": record.indexed_file_count,
        }

    def after_index_inspection(state: PreparationGraphState) -> str:
        return "validate_ready_index" if state.get("index_status") == "ready" else "build_index"

    async def build_index(state: PreparationGraphState) -> PreparationGraphState:
        repository = services.metadata.get_by_id(state["repository_id"])
        if repository is None or services.indexer is None:
            return {"index_status": "failed", "index_safe_error": "Indexing is unavailable."}
        result = await asyncio.to_thread(
            services.indexer.build,
            repository,
            services.storage.working_tree(state["storage_key"]),
            state["normalized_url"],
        )
        return {
            "index_status": "ready" if result.status in {"built", "reused"} else "failed",
            "index_result": result.status,
            "index_chunk_count": result.chunk_count,
            "index_file_count": result.file_count,
            "index_safe_error": result.safe_error,
            "safe_error": result.safe_error
            if result.status == "failed"
            else state.get("safe_error"),
        }

    def after_index_build(state: PreparationGraphState) -> str:
        return "validate_ready_index" if state.get("index_status") == "ready" else "cleanup"

    async def validate_ready_index(state: PreparationGraphState) -> PreparationGraphState:
        if services.indexer is None:
            return {}
        repository = services.metadata.get_by_id(state["repository_id"])
        record = (
            await asyncio.to_thread(services.indexer.inspect, repository, state["commit_sha"])
            if repository is not None
            else None
        )
        if record is None:
            return {
                "index_status": "failed",
                "safe_error": "The repository index did not pass readiness validation.",
            }
        return {}

    def after_index_validation(state: PreparationGraphState) -> str:
        return "bind_session" if state.get("index_status") == "ready" else "cleanup"

    def bind_session(state: PreparationGraphState) -> PreparationGraphState:
        try:
            services.sessions.bind(UUID(state["session_id"]), state["repository_id"])
            return {"success": True}
        except SessionConflictError:
            return {
                "success": False,
                "safe_error": "Session is already bound. Use Change repository first.",
            }

    def after_bind(state: PreparationGraphState) -> str:
        return "finalize" if state.get("success") else "cleanup"

    async def cleanup(state: PreparationGraphState) -> PreparationGraphState:
        if state.get("cleanup_completed"):
            return {}
        if state.get("staged_created") and state.get("staging_path"):
            try:
                await asyncio.to_thread(
                    services.storage.cleanup_staging, Path(state["staging_path"])
                )
            except OSError:
                logger.warning("repository_staging_cleanup_deferred")
        lock_released = state.get("lock_released", False)
        if state.get("lock_acquired") and not lock_released:
            services.locks.release(state["storage_key"])
            lock_released = True

        error = state.get("safe_error", "Repository preparation failed.")[:300]
        if state.get("metadata_persisted"):
            repository_id = state.get("repository_id")
            if repository_id is not None:
                services.metadata.update_safe_error(repository_id, error)
        elif state.get("existed_ready_before"):
            repository_id = state.get("existing_repository_id")
            if repository_id is not None:
                services.metadata.update_safe_error(repository_id, error)
        elif state.get("normalized_url") and not state.get("promotion_succeeded"):
            services.metadata.upsert(
                canonical_url=state["normalized_url"],
                owner=state["owner"],
                name=state["repository_name"],
                storage_key=state["storage_key"],
                local_path=str(services.storage.working_tree(state["storage_key"])),
                state="error",
                last_error=error,
            )
        return {
            "success": False,
            "cleanup_completed": True,
            "lock_released": lock_released,
        }

    async def finalize(state: PreparationGraphState) -> PreparationGraphState:
        if state.get("cleanup_completed"):
            return {}
        updates: PreparationGraphState = {"cleanup_completed": True}
        if state.get("staged_created") and state.get("staging_path"):
            try:
                await asyncio.to_thread(
                    services.storage.cleanup_staging, Path(state["staging_path"])
                )
            except OSError:
                logger.warning("repository_staging_cleanup_deferred")
        if state.get("lock_acquired") and not state.get("lock_released"):
            services.locks.release(state["storage_key"])
            updates["lock_released"] = True
        return updates

    graph = StateGraph(PreparationGraphState)
    for name, node in (
        ("validate_request", validate_request),
        ("inspect_local_state", inspect_local_state),
        ("validate_session_binding", validate_session_binding),
        ("validate_action", validate_action),
        ("validate_existing_clone", validate_existing_clone),
        ("stage_clone", stage_clone),
        ("validate_staged_clone", validate_staged_clone),
        ("promote_clone", promote_clone),
        ("persist_metadata", persist_metadata),
        ("inspect_index", inspect_index),
        ("build_index", build_index),
        ("validate_ready_index", validate_ready_index),
        ("bind_session", bind_session),
        ("cleanup", cleanup),
        ("safe_failure", finalize),
        ("finalize", finalize),
    ):
        graph.add_node(name, node)
    graph.add_edge(START, "validate_request")
    graph.add_conditional_edges(
        "validate_request",
        after_validation,
        {"inspect_local_state": "inspect_local_state", "safe_failure": "safe_failure"},
    )
    graph.add_edge("inspect_local_state", "validate_session_binding")
    graph.add_conditional_edges(
        "validate_session_binding",
        after_session_validation,
        {"validate_action": "validate_action", "safe_failure": "safe_failure"},
    )
    graph.add_conditional_edges(
        "validate_action",
        action_branch,
        {
            "validate_existing_clone": "validate_existing_clone",
            "stage_clone": "stage_clone",
            "safe_failure": "safe_failure",
        },
    )
    graph.add_conditional_edges(
        "validate_existing_clone",
        after_existing,
        {"inspect_index": "inspect_index", "safe_failure": "safe_failure"},
    )
    graph.add_conditional_edges(
        "stage_clone",
        after_stage,
        {"validate_staged_clone": "validate_staged_clone", "cleanup": "cleanup"},
    )
    graph.add_conditional_edges(
        "validate_staged_clone",
        after_staged_validation,
        {"promote_clone": "promote_clone", "cleanup": "cleanup"},
    )
    graph.add_conditional_edges(
        "promote_clone",
        after_promote,
        {"persist_metadata": "persist_metadata", "cleanup": "cleanup"},
    )
    graph.add_conditional_edges(
        "persist_metadata",
        after_persistence,
        {"inspect_index": "inspect_index", "cleanup": "cleanup"},
    )
    graph.add_conditional_edges(
        "inspect_index",
        after_index_inspection,
        {"validate_ready_index": "validate_ready_index", "build_index": "build_index"},
    )
    graph.add_conditional_edges(
        "build_index",
        after_index_build,
        {"validate_ready_index": "validate_ready_index", "cleanup": "cleanup"},
    )
    graph.add_conditional_edges(
        "validate_ready_index",
        after_index_validation,
        {"bind_session": "bind_session", "cleanup": "cleanup"},
    )
    graph.add_conditional_edges(
        "bind_session", after_bind, {"finalize": "finalize", "cleanup": "cleanup"}
    )
    graph.add_edge("cleanup", "finalize")
    graph.add_edge("safe_failure", END)
    graph.add_edge("finalize", END)
    return graph.compile()
