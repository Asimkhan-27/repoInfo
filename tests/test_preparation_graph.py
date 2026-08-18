import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from backend.graphs.preparation import PreparationServices, build_preparation_graph
from backend.indexing.models import IndexResult
from backend.services.git_repositories import CloneFailedError, ValidatedRepository
from backend.services.repositories import RepositoryInspector
from backend.services.repository_locks import RepositoryOperationLocks
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage
from backend.services.sessions import SessionService

URL = "https://github.com/owner/repository"
OTHER_URL = "https://github.com/other/repository"


class FakeGit:
    def __init__(self, fail_clone: bool = False, on_clone=None) -> None:
        self.fail_clone = fail_clone
        self.on_clone = on_clone
        self.clone_calls = 0
        self.submodule_calls = 0

    def clone(self, canonical_url: str, destination: Path) -> None:
        self.clone_calls += 1
        if self.on_clone:
            self.on_clone()
        destination.mkdir(parents=True)
        (destination / "main.py").write_text("pass", encoding="utf-8")
        if self.fail_clone:
            raise CloneFailedError("Repository cloning failed.")

    def validate(self, working_tree: Path) -> ValidatedRepository:
        if not (working_tree / "main.py").exists():
            raise CloneFailedError("Repository is invalid.")
        return ValidatedRepository("a" * 40, "main", 1, 4)


def build_services(tmp_path, git=None):
    storage = RepositoryStorage(tmp_path / "data")
    metadata = RepositoryMetadataStore(storage.metadata_root / "repoinfo.sqlite3")
    sessions = SessionService()
    fake_git = git or FakeGit()
    inspector = RepositoryInspector(metadata, storage, fake_git)
    services = PreparationServices(
        metadata,
        storage,
        sessions,
        RepositoryOperationLocks(),
        fake_git,
        inspector,
    )
    return services, fake_git


class CountingLocks(RepositoryOperationLocks):
    def __init__(self) -> None:
        super().__init__()
        self.acquire_calls = 0
        self.release_calls = 0

    def acquire(self, storage_key: str) -> bool:
        self.acquire_calls += 1
        return super().acquire(storage_key)

    def release(self, storage_key: str) -> None:
        self.release_calls += 1
        super().release(storage_key)


class FakeIndexRecord:
    chunk_count = 4
    indexed_file_count = 2


class FakeIndexer:
    def __init__(self, ready=False, fail=False) -> None:
        self.ready = ready
        self.fail = fail
        self.build_calls = 0

    def inspect(self, repository, commit_sha):
        return FakeIndexRecord() if self.ready else None

    def build(self, repository, working_tree, canonical_url):
        self.build_calls += 1
        if self.fail:
            return IndexResult("failed", 0, 0, 0, "Indexing failed safely.")
        self.ready = True
        return IndexResult("built", 4, 2, 100)


@pytest.mark.asyncio
async def test_compiled_graph_clone_success_and_use_existing(tmp_path) -> None:
    services, fake_git = build_services(tmp_path)
    graph = build_preparation_graph(services)
    first_session = uuid4()

    cloned = await graph.ainvoke(
        {"session_id": str(first_session), "repo_url": URL, "action": "clone"}
    )

    assert cloned["success"] is True
    assert services.sessions.get_binding(first_session) == cloned["repository_id"]
    assert fake_git.clone_calls == 1
    assert fake_git.submodule_calls == 0
    assert list(services.storage.staging_root.iterdir()) == []

    second_session = uuid4()
    existing = await graph.ainvoke(
        {"session_id": str(second_session), "repo_url": URL, "action": "use_existing"}
    )
    assert existing["success"] is True
    assert fake_git.clone_calls == 1
    assert services.sessions.get_binding(second_session) == cloned["repository_id"]


@pytest.mark.asyncio
async def test_invalid_action_state_combination_fails_safely(tmp_path) -> None:
    services, fake_git = build_services(tmp_path)
    result = await build_preparation_graph(services).ainvoke(
        {"session_id": str(uuid4()), "repo_url": URL, "action": "use_existing"}
    )

    assert result["success"] is False
    assert "not allowed" in result["safe_error"]
    assert fake_git.clone_calls == 0
    assert services.metadata.get_by_url(URL) is None


@pytest.mark.asyncio
async def test_invalid_action_does_not_mutate_existing_metadata(tmp_path) -> None:
    services, fake_git = build_services(tmp_path)
    graph = build_preparation_graph(services)
    await graph.ainvoke({"session_id": str(uuid4()), "repo_url": URL, "action": "clone"})
    before = services.metadata.get_by_url(URL)
    calls_before = fake_git.clone_calls

    result = await graph.ainvoke({"session_id": str(uuid4()), "repo_url": URL, "action": "clone"})

    assert result["success"] is False
    assert services.metadata.get_by_url(URL) == before
    assert fake_git.clone_calls == calls_before


@pytest.mark.asyncio
async def test_failed_reclone_preserves_existing_clone_and_cleans_staging(tmp_path) -> None:
    services, fake_git = build_services(tmp_path)
    graph = build_preparation_graph(services)
    await graph.ainvoke({"session_id": str(uuid4()), "repo_url": URL, "action": "clone"})
    key = services.storage.storage_key(URL)
    existing = services.storage.working_tree(key)
    (existing / "preserved.txt").write_text("keep", encoding="utf-8")
    old_record = services.metadata.get_by_url(URL)
    old_sha = old_record.commit_sha
    old_refreshed = old_record.last_refreshed_at
    fake_git.fail_clone = True

    result = await graph.ainvoke({"session_id": str(uuid4()), "repo_url": URL, "action": "reclone"})

    assert result["success"] is False
    assert (existing / "preserved.txt").read_text(encoding="utf-8") == "keep"
    assert list(services.storage.staging_root.iterdir()) == []
    preserved = services.metadata.get_by_url(URL)
    assert preserved.state == "ready"
    assert preserved.commit_sha == old_sha
    assert preserved.last_refreshed_at == old_refreshed


@pytest.mark.parametrize("action", ["clone", "reclone"])
@pytest.mark.asyncio
async def test_different_bound_repository_conflicts_before_any_mutation(tmp_path, action) -> None:
    services, fake_git = build_services(tmp_path)
    locks = CountingLocks()
    services = PreparationServices(
        services.metadata,
        services.storage,
        services.sessions,
        locks,
        fake_git,
        services.inspector,
    )
    graph = build_preparation_graph(services)
    session_id = uuid4()
    first = await graph.ainvoke({"session_id": str(session_id), "repo_url": URL, "action": "clone"})
    assert first["success"] is True
    calls_before = fake_git.clone_calls
    locks.acquire_calls = 0
    locks.release_calls = 0

    if action == "reclone":
        other_key = services.storage.storage_key(OTHER_URL)
        other_tree = services.storage.working_tree(other_key)
        other_tree.mkdir(parents=True)
        (other_tree / "main.py").write_text("pass", encoding="utf-8")
        other_record = services.metadata.upsert(
            OTHER_URL,
            "other",
            "repository",
            other_key,
            str(other_tree),
            "ready",
            "b" * 40,
            "main",
            refreshed=True,
        )
        before = other_record
    else:
        before = None

    result = await graph.ainvoke(
        {"session_id": str(session_id), "repo_url": OTHER_URL, "action": action}
    )

    assert result["success"] is False
    assert "Change repository" in result["safe_error"]
    assert fake_git.clone_calls == calls_before
    assert locks.acquire_calls == 0
    assert locks.release_calls == 0
    assert list(services.storage.staging_root.iterdir()) == []
    after = services.metadata.get_by_url(OTHER_URL)
    assert after == before


@pytest.mark.asyncio
async def test_late_bind_conflict_keeps_promoted_repository_ready_and_releases_once(
    tmp_path,
) -> None:
    services, _ = build_services(tmp_path)
    session_id = uuid4()
    first_key = services.storage.storage_key(URL)
    first_record = services.metadata.upsert(
        URL,
        "owner",
        "repository",
        first_key,
        str(services.storage.working_tree(first_key)),
        "ready",
        "a" * 40,
        "main",
        refreshed=True,
    )
    git = FakeGit(on_clone=lambda: services.sessions.bind(session_id, first_record.id))
    locks = CountingLocks()
    inspector = RepositoryInspector(services.metadata, services.storage, git)
    hardened = PreparationServices(
        services.metadata, services.storage, services.sessions, locks, git, inspector
    )

    result = await build_preparation_graph(hardened).ainvoke(
        {"session_id": str(session_id), "repo_url": OTHER_URL, "action": "clone"}
    )

    record = services.metadata.get_by_url(OTHER_URL)
    assert result["success"] is False
    assert record is not None
    assert record.state == "ready"
    assert record.commit_sha == "a" * 40
    assert services.storage.working_tree(record.storage_key).exists()
    assert locks.acquire_calls == 1
    assert locks.release_calls == 1
    assert result["cleanup_completed"] is True
    assert list(services.storage.staging_root.iterdir()) == []


@pytest.mark.asyncio
async def test_blocking_git_clone_runs_off_event_loop(tmp_path) -> None:
    services, fake_git = build_services(tmp_path)
    original_clone = fake_git.clone

    def slow_clone(url, destination):
        import time

        time.sleep(0.1)
        original_clone(url, destination)

    fake_git.clone = slow_clone
    graph_task = asyncio.create_task(
        build_preparation_graph(services).ainvoke(
            {"session_id": str(uuid4()), "repo_url": URL, "action": "clone"}
        )
    )
    await asyncio.sleep(0.02)

    assert graph_task.done() is False
    result = await graph_task
    assert result["success"] is True


@pytest.mark.parametrize(
    ("initially_ready", "expected_result"), [(True, "reused"), (False, "built")]
)
@pytest.mark.asyncio
async def test_use_existing_reuses_or_builds_index_before_binding(
    tmp_path, initially_ready, expected_result
) -> None:
    services, _ = build_services(tmp_path)
    await build_preparation_graph(services).ainvoke(
        {"session_id": str(uuid4()), "repo_url": URL, "action": "clone"}
    )
    indexer = FakeIndexer(ready=initially_ready)
    hardened = PreparationServices(
        services.metadata,
        services.storage,
        services.sessions,
        services.locks,
        services.git,
        services.inspector,
        indexer,
    )
    session_id = uuid4()

    result = await build_preparation_graph(hardened).ainvoke(
        {"session_id": str(session_id), "repo_url": URL, "action": "use_existing"}
    )

    assert result["success"] is True
    assert result["index_result"] == expected_result
    assert indexer.build_calls == (0 if initially_ready else 1)
    assert services.sessions.get_binding(session_id) == result["repository_id"]


@pytest.mark.asyncio
async def test_index_failure_reaches_end_without_binding_session(tmp_path) -> None:
    services, _ = build_services(tmp_path)
    indexer = FakeIndexer(fail=True)
    hardened = PreparationServices(
        services.metadata,
        services.storage,
        services.sessions,
        services.locks,
        services.git,
        services.inspector,
        indexer,
    )
    session_id = uuid4()

    result = await build_preparation_graph(hardened).ainvoke(
        {"session_id": str(session_id), "repo_url": URL, "action": "clone"}
    )

    assert result["success"] is False
    assert result["index_status"] == "failed"
    assert services.sessions.get_binding(session_id) is None
