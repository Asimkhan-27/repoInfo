import json

from backend.indexing.models import IndexIdentity
from backend.indexing.storage import IndexStorage
from backend.services.git_repositories import InvalidRepositoryError, ValidatedRepository
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage
from backend.services.startup_reconciliation import StartupReconciler

URL = "https://github.com/owner/repository"


class FakeGit:
    def validate(self, working_tree):
        if not (working_tree / "main.py").is_file():
            raise InvalidRepositoryError("invalid")
        return ValidatedRepository("a" * 40, "main", 1, 4)


class FakeIndexer:
    def __init__(self, storage):
        self.storage = storage

    def inspect(self, repository, commit_sha):
        identity = IndexIdentity(repository.id, repository.storage_key, commit_sha, 1, "model")
        root = self.storage.version_root(identity)
        return (
            object() if (root / "manifest.json").is_file() and (root / "chroma").is_dir() else None
        )


def add_repository(metadata, storage, url, state, commit):
    key = storage.storage_key(url)
    return metadata.upsert(
        url,
        "owner",
        url.rsplit("/", 1)[-1],
        key,
        str(storage.working_tree(key)),
        state,
        commit,
        "main",
    )


def test_startup_reconciliation_recovers_and_marks_interrupted_state_idempotently(tmp_path):
    data = tmp_path / "data"
    storage = RepositoryStorage(data)
    index_storage = IndexStorage(data)
    metadata = RepositoryMetadataStore(storage.metadata_root / "repoinfo.sqlite3")

    interrupted = add_repository(metadata, storage, URL, "cloning", "a" * 40)
    missing = add_repository(
        metadata, storage, "https://github.com/owner/missing", "ready", "b" * 40
    )
    recovered = add_repository(
        metadata, storage, "https://github.com/owner/recovered", "ready", "c" * 40
    )
    repository_root = storage.repository_root(recovered.storage_key)
    repository_root.mkdir(parents=True)
    repository_backup = repository_root / "working-tree.backup-test"
    repository_backup.mkdir()
    (repository_backup / "main.py").write_text("pass\n", encoding="utf-8")

    ready_commit = "c" * 40
    identity = IndexIdentity(recovered.id, recovered.storage_key, ready_commit, 1, "model")
    index_backup = (
        index_storage.indexes_root / recovered.storage_key / f"{ready_commit}.backup-test"
    )
    (index_backup / "chroma").mkdir(parents=True)
    (index_backup / "manifest.json").write_text(
        json.dumps({"commit_sha": ready_commit}), encoding="utf-8"
    )
    metadata.upsert_index(
        recovered.id,
        ready_commit,
        1,
        "model",
        identity.collection_name,
        str(index_storage.version_root(identity)),
        "ready",
    )
    metadata.upsert_index(
        recovered.id,
        "d" * 40,
        1,
        "model",
        "building",
        "managed",
        "building",
    )
    metadata.upsert_index(
        recovered.id,
        "e" * 40,
        1,
        "model",
        "missing",
        "managed",
        "ready",
    )

    (storage.staging_root / f"{'a' * 64}-abandoned").mkdir()
    (index_storage.staging_root / f"{'b' * 64}-abandoned").mkdir()
    reconciler = StartupReconciler(
        metadata, storage, index_storage, FakeGit(), FakeIndexer(index_storage)
    )

    result = reconciler.run()

    assert result.repositories_marked == 2
    assert result.indexes_marked == 2
    assert result.staging_removed == 2
    assert result.backups_recovered == 2
    assert result.failures == 0
    assert metadata.get_by_id(interrupted.id).state == "error"
    assert metadata.get_by_id(missing.id).state == "error"
    assert metadata.get_by_id(recovered.id).state == "ready"
    assert storage.working_tree(recovered.storage_key).is_dir()
    assert index_storage.version_root(identity).is_dir()
    assert {item.status for item in metadata.list_indexes()} == {"ready", "failed"}

    repeated = reconciler.run()
    assert repeated.repositories_marked == 0
    assert repeated.indexes_marked == 0
    assert repeated.staging_removed == 0
    assert repeated.backups_recovered == 0
    assert repeated.failures == 0


def test_reconciliation_leaves_unverified_staging_and_symlinks_untouched(tmp_path):
    storage = RepositoryStorage(tmp_path / "data")
    index_storage = IndexStorage(tmp_path / "data")
    metadata = RepositoryMetadataStore(storage.metadata_root / "repoinfo.sqlite3")
    unverified = storage.staging_root / "not-a-managed-staging-name"
    unverified.mkdir()

    result = StartupReconciler(
        metadata, storage, index_storage, FakeGit(), FakeIndexer(index_storage)
    ).run()

    assert unverified.is_dir()
    assert result.failures == 1


def test_reconciliation_preserves_backups_when_existing_targets_are_invalid(tmp_path):
    data = tmp_path / "data"
    storage = RepositoryStorage(data)
    index_storage = IndexStorage(data)
    metadata = RepositoryMetadataStore(storage.metadata_root / "repoinfo.sqlite3")
    repository = add_repository(metadata, storage, URL, "error", "a" * 40)

    repository_root = storage.repository_root(repository.storage_key)
    target = repository_root / "working-tree"
    backup = repository_root / "working-tree.backup-test"
    target.mkdir(parents=True)
    backup.mkdir()
    (backup / "main.py").write_text("pass\n", encoding="utf-8")

    commit_sha = "a" * 40
    index_root = index_storage.indexes_root / repository.storage_key
    index_target = index_root / commit_sha
    index_backup = index_root / f"{commit_sha}.backup-test"
    index_target.mkdir(parents=True)
    (index_backup / "chroma").mkdir(parents=True)
    (index_backup / "manifest.json").write_text(
        json.dumps({"commit_sha": commit_sha}), encoding="utf-8"
    )

    result = StartupReconciler(
        metadata, storage, index_storage, FakeGit(), FakeIndexer(index_storage)
    ).run()

    assert result.failures == 2
    assert backup.is_dir()
    assert index_backup.is_dir()
