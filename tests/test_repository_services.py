import sqlite3
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from backend.services.repository_locks import RepositoryOperationLocks
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage
from backend.services.sessions import SessionConflictError, SessionService

URL = "https://github.com/owner/repository"


def test_storage_keys_are_deterministic_and_managed_paths_stay_under_data_dir(tmp_path) -> None:
    storage = RepositoryStorage(tmp_path / "data")
    first = storage.storage_key(URL)
    second = storage.storage_key(URL)

    assert first == second
    assert len(first) == 64
    assert storage.working_tree(first).is_relative_to(storage.data_dir)
    assert storage.create_staging_directory(first).is_relative_to(storage.data_dir)
    with pytest.raises(ValueError):
        storage.repository_root("../escape")


def test_metadata_persists_across_service_recreation_and_urls_are_unique(tmp_path) -> None:
    database = tmp_path / "metadata" / "repoinfo.sqlite3"
    store = RepositoryMetadataStore(database)
    record = store.upsert(URL, "owner", "repository", "a" * 64, "managed/path", "ready", "abc123")

    recreated = RepositoryMetadataStore(database)
    loaded = recreated.get_by_url(URL)

    assert loaded is not None
    assert loaded.id == record.id
    assert loaded.commit_sha == "abc123"
    assert recreated.get_by_id(record.id) == loaded
    assert recreated.get_by_id(999_999) is None
    with pytest.raises(sqlite3.IntegrityError):
        recreated.upsert(
            "https://github.com/other/repo",
            "other",
            "repo",
            "a" * 64,
            "other/path",
            "ready",
        )


def test_sqlite_enforces_foreign_keys_wal_busy_timeout_and_concurrent_access(tmp_path) -> None:
    database = tmp_path / "metadata" / "repoinfo.sqlite3"
    store = RepositoryMetadataStore(database)
    with store._connect() as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 10_000
        assert connection.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO repository_indexes (
                    repository_id, commit_sha, schema_version, embedding_model,
                    collection_name, index_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (999, "a" * 40, 1, "model", "collection", "managed", "ready", "2026-01-01"),
            )

    def add(number):
        local = RepositoryMetadataStore(database)
        return local.upsert(
            f"https://github.com/owner/repository-{number}",
            "owner",
            f"repository-{number}",
            f"{number:064x}",
            "managed",
            "ready",
            "a" * 40,
        ).id

    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = list(executor.map(add, range(1, 13)))
    assert len(set(ids)) == 12
    assert len(RepositoryMetadataStore(database).list_repositories()) == 12


def test_session_lifecycle_and_binding_replacement_protection() -> None:
    sessions = SessionService()
    session_id = uuid4()

    sessions.ensure(session_id)
    assert sessions.get_binding(session_id) is None
    sessions.bind(session_id, 10)
    assert sessions.get_binding(session_id) == 10
    with pytest.raises(SessionConflictError):
        sessions.bind(session_id, 11)
    sessions.clear(session_id)
    assert sessions.get_binding(session_id) is None
    sessions.bind(session_id, 11)
    assert sessions.get_binding(session_id) == 11


def test_repository_operation_lock_is_non_reentrant() -> None:
    locks = RepositoryOperationLocks()

    assert locks.acquire("key") is True
    assert locks.acquire("key") is False
    locks.release("key")
    assert locks.acquire("key") is True
    locks.release("key")
