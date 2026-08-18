"""SQLite repository metadata persistence."""

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock

from backend.services.sqlite import connect_sqlite


@dataclass(frozen=True)
class RepositoryRecord:
    id: int
    canonical_url: str
    owner: str
    name: str
    storage_key: str
    local_path: str
    commit_sha: str | None
    default_branch: str | None
    state: str
    created_at: datetime
    updated_at: datetime
    last_refreshed_at: datetime | None
    last_error: str | None


@dataclass(frozen=True)
class IndexRecord:
    id: int
    repository_id: int
    commit_sha: str
    schema_version: int
    embedding_model: str
    collection_name: str
    index_path: str
    chunk_count: int
    indexed_file_count: int
    indexed_byte_count: int
    status: str
    created_at: datetime
    completed_at: datetime | None
    safe_error: str | None


class RepositoryMetadataStore:
    """Persist local repository identity and preparation state in SQLite."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.database_path)

    def initialize(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS repositories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    canonical_url TEXT NOT NULL UNIQUE,
                    owner TEXT NOT NULL,
                    name TEXT NOT NULL,
                    storage_key TEXT NOT NULL UNIQUE,
                    local_path TEXT NOT NULL,
                    commit_sha TEXT,
                    default_branch TEXT,
                    state TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_refreshed_at TEXT,
                    last_error TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS repository_indexes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repository_id INTEGER NOT NULL,
                    commit_sha TEXT NOT NULL,
                    schema_version INTEGER NOT NULL,
                    embedding_model TEXT NOT NULL,
                    collection_name TEXT NOT NULL,
                    index_path TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    indexed_file_count INTEGER NOT NULL DEFAULT 0,
                    indexed_byte_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    safe_error TEXT,
                    FOREIGN KEY(repository_id) REFERENCES repositories(id),
                    UNIQUE(repository_id, commit_sha, schema_version, embedding_model)
                )
                """
            )

    def get_by_url(self, canonical_url: str) -> RepositoryRecord | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM repositories WHERE canonical_url = ?", (canonical_url,)
            ).fetchone()
        return self._record(row) if row else None

    def get_by_id(self, repository_id: int) -> RepositoryRecord | None:
        """Return one typed repository record using a parameterized ID lookup."""
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM repositories WHERE id = ?", (repository_id,)
            ).fetchone()
        return self._record(row) if row else None

    def list_repositories(self) -> list[RepositoryRecord]:
        with self._lock, self._connect() as connection:
            rows = connection.execute("SELECT * FROM repositories ORDER BY id").fetchall()
        return [self._record(row) for row in rows]

    def list_indexes(self) -> list[IndexRecord]:
        with self._lock, self._connect() as connection:
            rows = connection.execute("SELECT * FROM repository_indexes ORDER BY id").fetchall()
        return [self._index_record(row) for row in rows]

    def ping(self) -> bool:
        with self._lock, self._connect() as connection:
            return connection.execute("SELECT 1").fetchone()[0] == 1

    def set_repository_state(self, repository_id: int, state: str, safe_error: str) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE repositories SET state = ?, last_error = ?, updated_at = ? WHERE id = ?",
                (state, safe_error[:300], now, repository_id),
            )

    def set_index_status(self, index_id: int, status: str, safe_error: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE repository_indexes SET status = ?, safe_error = ?, "
                "completed_at = NULL WHERE id = ?",
                (status, safe_error[:300], index_id),
            )

    def update_safe_error(self, repository_id: int, safe_error: str) -> None:
        """Update only safe error metadata without changing a ready clone's identity or state."""
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE repositories SET last_error = ?, updated_at = ? WHERE id = ?",
                (safe_error[:300], now, repository_id),
            )

    def get_index(
        self, repository_id: int, commit_sha: str, schema_version: int, embedding_model: str
    ) -> IndexRecord | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM repository_indexes
                WHERE repository_id = ? AND commit_sha = ?
                  AND schema_version = ? AND embedding_model = ?
                """,
                (repository_id, commit_sha, schema_version, embedding_model),
            ).fetchone()
        return self._index_record(row) if row else None

    def upsert_index(
        self,
        repository_id: int,
        commit_sha: str,
        schema_version: int,
        embedding_model: str,
        collection_name: str,
        index_path: str,
        status: str,
        chunk_count: int = 0,
        indexed_file_count: int = 0,
        indexed_byte_count: int = 0,
        safe_error: str | None = None,
    ) -> IndexRecord:
        now = datetime.now(UTC).isoformat()
        completed = now if status == "ready" else None
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO repository_indexes (
                    repository_id, commit_sha, schema_version, embedding_model,
                    collection_name, index_path, chunk_count, indexed_file_count,
                    indexed_byte_count, status, created_at, completed_at, safe_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(repository_id, commit_sha, schema_version, embedding_model)
                DO UPDATE SET
                    collection_name=excluded.collection_name,
                    index_path=excluded.index_path,
                    chunk_count=excluded.chunk_count,
                    indexed_file_count=excluded.indexed_file_count,
                    indexed_byte_count=excluded.indexed_byte_count,
                    status=excluded.status,
                    completed_at=excluded.completed_at,
                    safe_error=excluded.safe_error
                """,
                (
                    repository_id,
                    commit_sha,
                    schema_version,
                    embedding_model,
                    collection_name,
                    index_path,
                    chunk_count,
                    indexed_file_count,
                    indexed_byte_count,
                    status,
                    now,
                    completed,
                    safe_error,
                ),
            )
        record = self.get_index(repository_id, commit_sha, schema_version, embedding_model)
        if record is None:
            raise RuntimeError("Index metadata was not persisted.")
        return record

    def upsert(
        self,
        canonical_url: str,
        owner: str,
        name: str,
        storage_key: str,
        local_path: str,
        state: str,
        commit_sha: str | None = None,
        default_branch: str | None = None,
        last_error: str | None = None,
        refreshed: bool = False,
    ) -> RepositoryRecord:
        now = datetime.now(UTC).isoformat()
        refreshed_at = now if refreshed else None
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO repositories (
                    canonical_url, owner, name, storage_key, local_path, commit_sha,
                    default_branch, state, created_at, updated_at, last_refreshed_at, last_error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_url) DO UPDATE SET
                    owner=excluded.owner, name=excluded.name, storage_key=excluded.storage_key,
                    local_path=excluded.local_path, commit_sha=excluded.commit_sha,
                    default_branch=excluded.default_branch, state=excluded.state,
                    updated_at=excluded.updated_at,
                    last_refreshed_at=COALESCE(
                        excluded.last_refreshed_at, repositories.last_refreshed_at
                    ),
                    last_error=excluded.last_error
                """,
                (
                    canonical_url,
                    owner,
                    name,
                    storage_key,
                    local_path,
                    commit_sha,
                    default_branch,
                    state,
                    now,
                    now,
                    refreshed_at,
                    last_error,
                ),
            )
        record = self.get_by_url(canonical_url)
        if record is None:
            raise RuntimeError("Repository metadata was not persisted.")
        return record

    @staticmethod
    def _record(row: sqlite3.Row) -> RepositoryRecord:
        return RepositoryRecord(
            id=row["id"],
            canonical_url=row["canonical_url"],
            owner=row["owner"],
            name=row["name"],
            storage_key=row["storage_key"],
            local_path=row["local_path"],
            commit_sha=row["commit_sha"],
            default_branch=row["default_branch"],
            state=row["state"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            last_refreshed_at=(
                datetime.fromisoformat(row["last_refreshed_at"])
                if row["last_refreshed_at"]
                else None
            ),
            last_error=row["last_error"],
        )

    @staticmethod
    def _index_record(row: sqlite3.Row) -> IndexRecord:
        return IndexRecord(
            id=row["id"],
            repository_id=row["repository_id"],
            commit_sha=row["commit_sha"],
            schema_version=row["schema_version"],
            embedding_model=row["embedding_model"],
            collection_name=row["collection_name"],
            index_path=row["index_path"],
            chunk_count=row["chunk_count"],
            indexed_file_count=row["indexed_file_count"],
            indexed_byte_count=row["indexed_byte_count"],
            status=row["status"],
            created_at=datetime.fromisoformat(row["created_at"]),
            completed_at=(
                datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None
            ),
            safe_error=row["safe_error"],
        )
