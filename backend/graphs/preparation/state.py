"""Typed state for repository preparation."""

from typing import TypedDict


class PreparationGraphState(TypedDict, total=False):
    session_id: str
    repo_url: str
    action: str
    normalized_url: str
    owner: str
    repository_name: str
    storage_key: str
    inspection_state: str
    existing_repository_id: int | None
    existing_commit_sha: str | None
    existing_default_branch: str | None
    existing_last_refreshed_at: str | None
    existed_ready_before: bool
    action_valid: bool
    staging_path: str
    local_path: str
    commit_sha: str
    default_branch: str | None
    repository_id: int | None
    success: bool
    safe_error: str | None
    lock_acquired: bool
    lock_released: bool
    staged_created: bool
    promotion_succeeded: bool
    metadata_persisted: bool
    cleanup_completed: bool
    index_status: str
    index_result: str
    index_chunk_count: int
    index_file_count: int
    index_safe_error: str | None
