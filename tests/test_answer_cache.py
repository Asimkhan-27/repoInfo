import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest

from backend.core.config import Settings
from backend.services.answer_cache import (
    AnswerCache,
    CacheSingleFlight,
    build_cache_identity,
    normalize_question,
)


def settings(**values):
    return Settings(_env_file=None, **values)


def test_cache_identity_covers_repository_commit_history_models_versions_and_settings():
    base = settings()
    identity = build_cache_identity(1, "a" * 40, "  How   does\r\nit work?  ", "", base)
    equivalent = build_cache_identity(1, "a" * 40, "How does it work?", "", base)
    assert identity == equivalent
    variants = [
        build_cache_identity(2, "a" * 40, "How does it work?", "", base),
        build_cache_identity(1, "b" * 40, "How does it work?", "", base),
        build_cache_identity(1, "a" * 40, "How does it work?", "prior", base),
        build_cache_identity(1, "a" * 40, "How does it work?", "", settings(OLLAMA_MODEL="other")),
        build_cache_identity(
            1, "a" * 40, "How does it work?", "", settings(ANALYSIS_SCHEMA_VERSION=2)
        ),
        build_cache_identity(1, "a" * 40, "How does it work?", "", settings(RETRIEVAL_DEFAULT_K=7)),
    ]
    assert all(item.cache_key != identity.cache_key for item in variants)
    assert normalize_question(" A\r\n  B ") == "A B"


def put(cache, identity, repository_id=1, commit="a" * 40):
    cache.put(
        identity,
        repository_id,
        commit,
        "answered",
        "Answer [S1]",
        {"citations": [{"source_id": "S1"}]},
        [{"source_id": "S1"}],
    )


def test_cache_hit_updates_access_and_count_and_clear(tmp_path):
    current = [datetime(2026, 1, 1, tzinfo=UTC)]
    cache = AnswerCache(tmp_path / "cache.sqlite3", 10, None, 10, lambda: current[0])
    identity = build_cache_identity(1, "a" * 40, "Question?", "", settings())
    put(cache, identity)
    before = cache.get(identity.cache_key)
    current[0] += timedelta(seconds=5)
    cache.mark_hit(identity.cache_key)
    after = cache.get(identity.cache_key)
    assert before.hit_count == 0
    assert after.hit_count == 1
    assert after.last_accessed_at > before.last_accessed_at
    cache.clear()
    assert cache.get(identity.cache_key) is None

    with sqlite3.connect(cache.database_path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(answer_cache)")}
    assert {
        "selected_specialists_json",
        "completed_specialists_json",
        "failed_specialists_json",
        "routing_source",
        "retrieval_count",
        "notices_json",
    } <= columns


def test_ttl_expiry_and_maximum_entry_cleanup(tmp_path):
    current = [datetime(2026, 1, 1, tzinfo=UTC)]
    cache = AnswerCache(tmp_path / "ttl.sqlite3", 2, 60, 10, lambda: current[0])
    identities = [
        build_cache_identity(1, "a" * 40, f"Question {number}?", "", settings())
        for number in range(3)
    ]
    for identity in identities:
        put(cache, identity)
        current[0] += timedelta(seconds=1)
    assert cache.get(identities[0].cache_key) is None
    assert cache.get(identities[1].cache_key) is not None
    current[0] += timedelta(seconds=61)
    assert cache.get(identities[1].cache_key) is None


@pytest.mark.asyncio
async def test_singleflight_cancellation_and_release_do_not_leak_key_locks():
    flight = CacheSingleFlight()
    assert await flight.acquire("key", "leader") is False
    waiter = asyncio.create_task(flight.acquire("key", "waiter"))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    flight.release_request("leader")
    assert flight.tracked_keys == 0


@pytest.mark.asyncio
async def test_singleflight_different_keys_do_not_block_and_failed_leader_releases_waiter():
    flight = CacheSingleFlight()
    assert await asyncio.gather(
        flight.acquire("first", "first-request"),
        flight.acquire("second", "second-request"),
    ) == [False, False]
    flight.release_request("first-request")
    flight.release_request("second-request")

    assert await flight.acquire("retry", "failed-leader") is False
    waiter = asyncio.create_task(flight.acquire("retry", "retrying-waiter"))
    await asyncio.sleep(0)
    flight.release_request("failed-leader")
    assert await waiter is True
    flight.release_request("retrying-waiter")
    assert flight.tracked_keys == 0


def test_current_cache_schema_migrates_without_data_loss_and_supports_concurrency(tmp_path):
    database = tmp_path / "cache.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE answer_cache (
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
                created_at TEXT NOT NULL,
                last_accessed_at TEXT NOT NULL,
                hit_count INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        timestamp = datetime(2026, 1, 1, tzinfo=UTC).isoformat()
        connection.execute(
            "INSERT INTO answer_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "legacy",
                1,
                "a" * 40,
                "question",
                "conversation",
                "configuration",
                "answered",
                "Legacy [S1]",
                '{"citations":[{"source_id":"S1"}]}',
                '[{"source_id":"S1"}]',
                timestamp,
                timestamp,
                2,
            ),
        )
    cache = AnswerCache(database, 100, None, 20)
    assert cache.get("legacy").answer_text == "Legacy [S1]"

    def write(number):
        local = AnswerCache(database, 100, None, 20)
        identity = build_cache_identity(1, "a" * 40, f"Question {number}?", "", settings())
        put(local, identity)
        return local.get(identity.cache_key) is not None

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert all(executor.map(write, range(12)))
    assert cache.get("legacy").hit_count == 2
