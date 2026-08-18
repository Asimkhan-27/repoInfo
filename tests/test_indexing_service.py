import json
from pathlib import Path

from backend.indexing.chunking import CodeChunker
from backend.indexing.discovery import FileDiscoveryService
from backend.indexing.models import RetrievalResult
from backend.indexing.service import IndexingService
from backend.indexing.storage import IndexStorage
from backend.services.repository_locks import RepositoryOperationLocks
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage

URL = "https://github.com/owner/repository"


class FakeEmbedder:
    batch_size = 2

    def __init__(self) -> None:
        self.dimension = 3
        self.document_calls = []
        self.query_calls = []

    def embed_documents(self, documents):
        self.document_calls.append(list(documents))
        return [[1.0, 0.0, 0.0] for _ in documents]

    def embed_query(self, query):
        self.query_calls.append(query)
        return [1.0, 0.0, 0.0]


class FakeVectors:
    def __init__(self, fail=False, wrong_count=False) -> None:
        self.fail = fail
        self.wrong_count = wrong_count
        self.writes = []

    def write_batch(self, path, collection_name, chunks, embeddings):
        if self.fail:
            raise RuntimeError("private vector failure")
        Path(path).mkdir(parents=True)
        self.writes.append((collection_name, chunks, embeddings))
        assert all(
            isinstance(value, (str, int, float, bool))
            for chunk in chunks
            for value in chunk.chroma_metadata().values()
        )

    def count(self, path, collection_name):
        count = sum(len(chunks) for _, chunks, _ in self.writes)
        return count - 1 if self.wrong_count else count

    def retrieve(self, path, collection_name, query_embedding, k, fetch_k):
        return [
            RetrievalResult("id", "text", "main.py", "python", 1, 2, "run", "function", None, 0.1)
        ][:k]


def make_service(tmp_path, *, schema=1, model="model-a", vectors=None, max_chunks=100):
    repo_storage = RepositoryStorage(tmp_path / "data")
    metadata = RepositoryMetadataStore(repo_storage.metadata_root / "repoinfo.sqlite3")
    key = repo_storage.storage_key(URL)
    working = repo_storage.working_tree(key)
    working.mkdir(parents=True, exist_ok=True)
    (working / "main.py").write_text(
        "def one():\n    return 1\n\ndef two():\n    return 2\n", encoding="utf-8"
    )
    repository = metadata.upsert(
        URL, "owner", "repository", key, str(working), "ready", "a" * 40, "main", refreshed=True
    )
    embedder = FakeEmbedder()
    vector_store = vectors or FakeVectors()
    service = IndexingService(
        metadata,
        IndexStorage(repo_storage.data_dir),
        RepositoryOperationLocks(),
        FileDiscoveryService(1000),
        CodeChunker(20, 40, 1),
        embedder,
        vector_store,
        schema,
        model,
        max_chunks,
    )
    return service, repository, working, embedder, vector_store


def test_build_promotes_manifest_batches_embeddings_and_reuses(tmp_path) -> None:
    service, repository, working, embedder, vectors = make_service(tmp_path)

    built = service.build(repository, working, URL)
    reused = service.build(repository, working, URL)

    assert built.status == "built"
    assert reused.status == "reused"
    assert len(vectors.writes) == len(embedder.document_calls)
    assert all(len(chunks) <= 2 for _, chunks, _ in vectors.writes)
    assert all(len(batch) <= 2 for batch in embedder.document_calls)
    ready = service.inspect(repository, repository.commit_sha)
    assert ready is not None
    manifest = json.loads((Path(ready.index_path) / "manifest.json").read_text())
    assert manifest["chunk_count"] == built.chunk_count
    assert list(service.storage.staging_root.iterdir()) == []
    recreated = RepositoryMetadataStore(service.metadata.database_path)
    persisted = recreated.get_index(repository.id, repository.commit_sha, 1, "model-a")
    assert persisted is not None
    assert persisted.id == ready.id


def test_identity_changes_require_distinct_indexes_and_incomplete_manifest_is_not_ready(
    tmp_path,
) -> None:
    service, repository, working, _, _ = make_service(tmp_path)
    service.build(repository, working, URL)
    ready = service.inspect(repository, repository.commit_sha)
    manifest_path = Path(ready.index_path) / "manifest.json"
    payload = json.loads(manifest_path.read_text())
    payload.pop("embedding_model")
    manifest_path.write_text(json.dumps(payload))

    assert service.inspect(repository, repository.commit_sha) is None
    assert make_service(tmp_path, schema=2)[0].inspect(repository, repository.commit_sha) is None
    assert (
        make_service(tmp_path, model="model-b")[0].inspect(repository, repository.commit_sha)
        is None
    )
    changed = service.metadata.upsert(
        URL,
        repository.owner,
        repository.name,
        repository.storage_key,
        repository.local_path,
        "ready",
        "b" * 40,
    )
    assert service.inspect(changed, changed.commit_sha) is None


def test_failed_build_cleans_staging_and_preserves_previous_index(tmp_path) -> None:
    service, repository, working, _, _ = make_service(tmp_path)
    assert service.build(repository, working, URL).status == "built"
    old_root = service.storage.version_root(service.identity(repository, repository.commit_sha))
    changed = service.metadata.upsert(
        URL,
        repository.owner,
        repository.name,
        repository.storage_key,
        repository.local_path,
        "ready",
        "b" * 40,
    )
    service.vectors = FakeVectors(fail=True)

    failed = service.build(changed, working, URL)

    assert failed.status == "failed"
    assert old_root.exists()
    assert list(service.storage.staging_root.iterdir()) == []


def test_chunk_limit_and_count_validation_fail_safely(tmp_path) -> None:
    limited, repository, working, _, _ = make_service(tmp_path / "limited", max_chunks=1)
    wrong, repository2, working2, _, _ = make_service(
        tmp_path / "wrong", vectors=FakeVectors(wrong_count=True)
    )

    assert limited.build(repository, working, URL).status == "failed"
    assert wrong.build(repository2, working2, URL).status == "failed"


def test_retrieval_returns_typed_isolated_results_and_empty_missing_index(tmp_path) -> None:
    service, repository, working, embedder, _ = make_service(tmp_path)
    assert service.retrieve(repository, "auth", 3, 5) == []
    service.build(repository, working, URL)

    results = service.retrieve(repository, "auth", 1, 5)

    assert results[0].relative_path == "main.py"
    assert results[0].start_line == 1
    assert embedder.query_calls == ["auth"]
