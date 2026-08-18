"""Persistent versioned answer cache and bounded async single-flight coordination."""

import asyncio
import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import RLock

from backend.core.config import Settings
from backend.services.sqlite import connect_sqlite

logger = logging.getLogger(__name__)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize_question(question: str) -> str:
    normalized = question.replace("\r\n", "\n").replace("\r", "\n").strip()
    return re.sub(r"[ \t\n]+", " ", normalized)


@dataclass(frozen=True)
class CacheIdentity:
    cache_key: str
    question_hash: str
    conversation_fingerprint: str
    configuration_fingerprint: str


def build_cache_identity(
    repository_id: int,
    commit_sha: str,
    question: str,
    conversation_context: str,
    settings: Settings,
) -> CacheIdentity:
    normalized = normalize_question(question)
    question_hash = _sha256(normalized)
    conversation_fingerprint = _sha256(conversation_context)
    configuration = {
        "ollama_model": settings.ollama_model,
        "embedding_model": settings.embedding_model_name,
        "index_schema_version": settings.index_schema_version,
        "analysis_schema_version": settings.analysis_schema_version,
        "retrieval": {
            "k": settings.retrieval_default_k,
            "fetch_k": settings.retrieval_fetch_k,
            "max_characters": settings.retrieval_max_characters,
        },
        "specialists": {
            "router_max_agents": settings.router_max_agents,
            "router_repair": settings.router_max_repair_attempts,
            "max_chunks": settings.specialist_max_chunks,
            "max_characters": settings.specialist_max_characters,
            "output_tokens": settings.specialist_output_tokens,
            "context_size": settings.ollama_context_size,
            "timeout_seconds": settings.specialist_timeout_seconds,
            "max_concurrency": settings.specialist_max_concurrency,
        },
        "synthesis": {
            "output_tokens": settings.synthesis_output_tokens,
            "temperature": settings.ollama_temperature,
            "timeout_seconds": settings.synthesis_timeout_seconds,
        },
    }
    configuration_fingerprint = _sha256(json.dumps(configuration, sort_keys=True))
    key_payload = {
        "repository_id": repository_id,
        "commit_sha": commit_sha,
        "question_hash": question_hash,
        "conversation_fingerprint": conversation_fingerprint,
        "configuration_fingerprint": configuration_fingerprint,
    }
    return CacheIdentity(
        _sha256(json.dumps(key_payload, sort_keys=True)),
        question_hash,
        conversation_fingerprint,
        configuration_fingerprint,
    )


@dataclass(frozen=True)
class AnswerCacheRecord:
    cache_key: str
    repository_id: int
    commit_sha: str
    question_hash: str
    conversation_fingerprint: str
    configuration_fingerprint: str
    answer_status: str
    answer_text: str
    public_response: dict[str, object]
    evidence_snapshot: list[dict[str, object]]
    created_at: datetime
    last_accessed_at: datetime
    hit_count: int


class AnswerCache:
    def __init__(
        self,
        database_path: Path,
        max_entries: int,
        ttl_seconds: int | None,
        cleanup_batch_size: int,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.database_path = database_path.resolve()
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.cleanup_batch_size = cleanup_batch_size
        self.clock = clock or (lambda: datetime.now(UTC))
        self._lock = RLock()
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self.database_path)

    def initialize(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS answer_cache (
                    cache_key TEXT PRIMARY KEY,
                    repository_id INTEGER NOT NULL,
                    commit_sha TEXT NOT NULL,
                    question_hash TEXT NOT NULL,
                    conversation_fingerprint TEXT NOT NULL,
                    configuration_fingerprint TEXT NOT NULL,
                    answer_status TEXT NOT NULL,
                    answer_text TEXT NOT NULL,
                    public_response_json TEXT NOT NULL,
                    evidence_snapshot_json TEXT NOT NULL,
                    selected_specialists_json TEXT NOT NULL DEFAULT '[]',
                    completed_specialists_json TEXT NOT NULL DEFAULT '[]',
                    failed_specialists_json TEXT NOT NULL DEFAULT '[]',
                    routing_source TEXT NOT NULL DEFAULT 'fallback',
                    retrieval_count INTEGER NOT NULL DEFAULT 0,
                    notices_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            existing = {
                row["name"] for row in connection.execute("PRAGMA table_info(answer_cache)")
            }
            migrations = {
                "selected_specialists_json": "TEXT NOT NULL DEFAULT '[]'",
                "completed_specialists_json": "TEXT NOT NULL DEFAULT '[]'",
                "failed_specialists_json": "TEXT NOT NULL DEFAULT '[]'",
                "routing_source": "TEXT NOT NULL DEFAULT 'fallback'",
                "retrieval_count": "INTEGER NOT NULL DEFAULT 0",
                "notices_json": "TEXT NOT NULL DEFAULT '[]'",
            }
            for column, definition in migrations.items():
                if column not in existing:
                    connection.execute(f"ALTER TABLE answer_cache ADD COLUMN {column} {definition}")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_answer_cache_access "
                "ON answer_cache(last_accessed_at, cache_key)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_answer_cache_repository "
                "ON answer_cache(repository_id, commit_sha)"
            )

    def get(self, cache_key: str) -> AnswerCacheRecord | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM answer_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row is None:
                return None
            created = datetime.fromisoformat(row["created_at"])
            if self.ttl_seconds is not None and self.clock() - created > timedelta(
                seconds=self.ttl_seconds
            ):
                connection.execute("DELETE FROM answer_cache WHERE cache_key = ?", (cache_key,))
                return None
        return self._record(row)

    def mark_hit(self, cache_key: str) -> None:
        now = self.clock().isoformat()
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE answer_cache SET last_accessed_at = ?, hit_count = hit_count + 1 "
                "WHERE cache_key = ?",
                (now, cache_key),
            )

    def put(
        self,
        identity: CacheIdentity,
        repository_id: int,
        commit_sha: str,
        status: str,
        answer: str,
        public_response: dict[str, object],
        evidence_snapshot: list[dict[str, object]],
    ) -> None:
        now = self.clock().isoformat()
        with self._lock, self._connect() as connection:
            connection.execute(
                """
                INSERT INTO answer_cache (
                    cache_key, repository_id, commit_sha, question_hash,
                    conversation_fingerprint, configuration_fingerprint,
                    answer_status, answer_text, public_response_json,
                    evidence_snapshot_json, selected_specialists_json,
                    completed_specialists_json, failed_specialists_json,
                    routing_source, retrieval_count, notices_json,
                    created_at, last_accessed_at, hit_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    answer_status=excluded.answer_status,
                    answer_text=excluded.answer_text,
                    public_response_json=excluded.public_response_json,
                    evidence_snapshot_json=excluded.evidence_snapshot_json,
                    selected_specialists_json=excluded.selected_specialists_json,
                    completed_specialists_json=excluded.completed_specialists_json,
                    failed_specialists_json=excluded.failed_specialists_json,
                    routing_source=excluded.routing_source,
                    retrieval_count=excluded.retrieval_count,
                    notices_json=excluded.notices_json,
                    last_accessed_at=excluded.last_accessed_at
                """,
                (
                    identity.cache_key,
                    repository_id,
                    commit_sha,
                    identity.question_hash,
                    identity.conversation_fingerprint,
                    identity.configuration_fingerprint,
                    status,
                    answer,
                    json.dumps(public_response, sort_keys=True),
                    json.dumps(evidence_snapshot, sort_keys=True),
                    json.dumps(public_response.get("selected_specialists", [])),
                    json.dumps(public_response.get("completed_specialists", [])),
                    json.dumps(public_response.get("failed_specialists", [])),
                    str(public_response.get("routing_source", "fallback")),
                    int(public_response.get("retrieval_count", 0)),
                    json.dumps(public_response.get("notices", [])),
                    now,
                    now,
                ),
            )
        self.cleanup()

    def delete(self, cache_key: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute("DELETE FROM answer_cache WHERE cache_key = ?", (cache_key,))

    def clear(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute("DELETE FROM answer_cache")

    def cleanup(self) -> int:
        removed = 0
        with self._lock, self._connect() as connection:
            if self.ttl_seconds is not None:
                cutoff = (self.clock() - timedelta(seconds=self.ttl_seconds)).isoformat()
                cursor = connection.execute(
                    "DELETE FROM answer_cache WHERE cache_key IN "
                    "(SELECT cache_key FROM answer_cache WHERE created_at < ? "
                    "ORDER BY created_at, cache_key LIMIT ?)",
                    (cutoff, self.cleanup_batch_size),
                )
                removed += cursor.rowcount
            count = connection.execute("SELECT COUNT(*) FROM answer_cache").fetchone()[0]
            excess = max(0, count - self.max_entries)
            while excess:
                cursor = connection.execute(
                    "DELETE FROM answer_cache WHERE cache_key IN "
                    "(SELECT cache_key FROM answer_cache ORDER BY last_accessed_at, cache_key "
                    "LIMIT ?)",
                    (min(excess, self.cleanup_batch_size),),
                )
                removed += cursor.rowcount
                if cursor.rowcount <= 0:
                    break
                excess -= cursor.rowcount
        if removed:
            logger.info("answer_cache_cleanup removed=%s", removed)
        return removed

    @staticmethod
    def _record(row: sqlite3.Row) -> AnswerCacheRecord:
        return AnswerCacheRecord(
            row["cache_key"],
            row["repository_id"],
            row["commit_sha"],
            row["question_hash"],
            row["conversation_fingerprint"],
            row["configuration_fingerprint"],
            row["answer_status"],
            row["answer_text"],
            json.loads(row["public_response_json"]),
            json.loads(row["evidence_snapshot_json"]),
            datetime.fromisoformat(row["created_at"]),
            datetime.fromisoformat(row["last_accessed_at"]),
            row["hit_count"],
        )


class CacheSingleFlight:
    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}
        self._requests: dict[str, tuple[str, asyncio.Lock]] = {}
        self._users: dict[str, int] = {}
        self._guard = RLock()

    async def acquire(self, cache_key: str, request_id: str) -> bool:
        with self._guard:
            lock = self._locks.setdefault(cache_key, asyncio.Lock())
            waited = lock.locked()
            self._users[cache_key] = self._users.get(cache_key, 0) + 1
        try:
            await lock.acquire()
        except BaseException:
            with self._guard:
                self._decrement(cache_key, lock)
            raise
        with self._guard:
            self._requests[request_id] = (cache_key, lock)
        return waited

    def release_request(self, request_id: str) -> None:
        with self._guard:
            entry = self._requests.pop(request_id, None)
            if entry is None:
                return
            cache_key, lock = entry
            if lock.locked():
                lock.release()
            self._decrement(cache_key, lock)

    def _decrement(self, cache_key: str, lock: asyncio.Lock) -> None:
        users = self._users.get(cache_key, 1) - 1
        if users > 0:
            self._users[cache_key] = users
        else:
            self._users.pop(cache_key, None)
            if not lock.locked():
                self._locks.pop(cache_key, None)

    @property
    def tracked_keys(self) -> int:
        with self._guard:
            return len(self._locks)
