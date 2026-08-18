"""Versioned index construction, reuse validation, and retrieval coordination."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from backend.indexing.models import CodeChunk, IndexIdentity, IndexResult, RetrievalResult
from backend.indexing.storage import IndexStorage
from backend.services.repository_locks import RepositoryOperationLocks
from backend.services.repository_metadata import (
    IndexRecord,
    RepositoryMetadataStore,
    RepositoryRecord,
)


class IndexingError(Exception):
    pass


class Discovery(Protocol):
    def discover(self, working_tree: Path): ...


class Chunker(Protocol):
    def chunk_file(self, file, repository_id: int, commit_sha: str) -> list[CodeChunk]: ...


class Embedder(Protocol):
    batch_size: int
    dimension: int | None

    def embed_documents(self, documents: list[str]) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...


class VectorStore(Protocol):
    def write_batch(self, path, collection_name, chunks, embeddings) -> None: ...
    def count(self, path, collection_name) -> int: ...
    def retrieve(self, path, collection_name, query_embedding, k, fetch_k): ...


class IndexingService:
    def __init__(
        self,
        metadata: RepositoryMetadataStore,
        storage: IndexStorage,
        locks: RepositoryOperationLocks,
        discovery: Discovery,
        chunker: Chunker,
        embedder: Embedder,
        vectors: VectorStore,
        schema_version: int,
        embedding_model: str,
        max_chunks: int,
    ) -> None:
        self.metadata = metadata
        self.storage = storage
        self.locks = locks
        self.discovery = discovery
        self.chunker = chunker
        self.embedder = embedder
        self.vectors = vectors
        self.schema_version = schema_version
        self.embedding_model = embedding_model
        self.max_chunks = max_chunks

    def identity(self, repository: RepositoryRecord, commit_sha: str) -> IndexIdentity:
        return IndexIdentity(
            repository.id,
            repository.storage_key,
            commit_sha,
            self.schema_version,
            self.embedding_model,
        )

    def inspect(self, repository: RepositoryRecord, commit_sha: str) -> IndexRecord | None:
        identity = self.identity(repository, commit_sha)
        record = self.metadata.get_index(
            identity.repository_id,
            identity.commit_sha,
            identity.schema_version,
            identity.embedding_model,
        )
        if record is None or record.status != "ready":
            return None
        root = self.storage.version_root(identity)
        manifest = root / "manifest.json"
        chroma = root / "chroma"
        if not manifest.is_file() or not chroma.is_dir():
            return None
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        expected = {
            "repository_id": identity.repository_id,
            "commit_sha": identity.commit_sha,
            "schema_version": identity.schema_version,
            "embedding_model": identity.embedding_model,
            "collection_name": identity.collection_name,
            "chunk_count": record.chunk_count,
        }
        return record if all(payload.get(key) == value for key, value in expected.items()) else None

    def record_for(self, repository: RepositoryRecord, commit_sha: str) -> IndexRecord | None:
        identity = self.identity(repository, commit_sha)
        return self.metadata.get_index(
            identity.repository_id,
            identity.commit_sha,
            identity.schema_version,
            identity.embedding_model,
        )

    def build(
        self, repository: RepositoryRecord, working_tree: Path, canonical_url: str
    ) -> IndexResult:
        identity = self.identity(repository, repository.commit_sha or "")
        if not services_valid_commit(identity.commit_sha):
            return IndexResult("failed", 0, 0, 0, "Repository commit is invalid for indexing.")
        if not self.locks.acquire(self._lock_key(identity)):
            return IndexResult("failed", 0, 0, 0, "Repository indexing is already in progress.")
        staging: Path | None = None
        try:
            reusable = self.inspect(repository, identity.commit_sha)
            if reusable:
                return IndexResult(
                    "reused",
                    reusable.chunk_count,
                    reusable.indexed_file_count,
                    reusable.indexed_byte_count,
                )
            staging = self.storage.create_staging(identity)
            self.metadata.upsert_index(
                repository.id,
                identity.commit_sha,
                identity.schema_version,
                identity.embedding_model,
                identity.collection_name,
                str(self.storage.version_root(identity)),
                "building",
            )
            files = self.discovery.discover(working_tree)
            chunks = [
                chunk
                for file in files
                for chunk in self.chunker.chunk_file(file, repository.id, identity.commit_sha)
            ]
            if not chunks:
                raise IndexingError("Repository produced no indexable chunks.")
            if len(chunks) > self.max_chunks:
                raise IndexingError("Repository exceeds the configured chunk limit.")
            embedding_dimension: int | None = None
            for start in range(0, len(chunks), self.embedder.batch_size):
                batch = chunks[start : start + self.embedder.batch_size]
                embeddings = self.embedder.embed_documents([chunk.text for chunk in batch])
                if len(embeddings) != len(batch):
                    raise IndexingError("Embedding count validation failed.")
                if embeddings:
                    embedding_dimension = len(embeddings[0])
                self.vectors.write_batch(
                    staging / "chroma", identity.collection_name, batch, embeddings
                )
            count = self.vectors.count(staging / "chroma", identity.collection_name)
            if count != len(chunks):
                raise IndexingError("Vector count validation failed.")
            indexed_bytes = sum(file.byte_size for file in files)
            manifest = {
                "repository_id": repository.id,
                "canonical_url": canonical_url,
                "commit_sha": identity.commit_sha,
                "schema_version": identity.schema_version,
                "embedding_model": identity.embedding_model,
                "embedding_dimension": self.embedder.dimension or embedding_dimension,
                "collection_name": identity.collection_name,
                "file_count": len(files),
                "chunk_count": len(chunks),
                "indexed_byte_count": indexed_bytes,
                "created_at": datetime.now(UTC).isoformat(),
            }
            temporary_manifest = staging / "manifest.json.tmp"
            temporary_manifest.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            temporary_manifest.replace(staging / "manifest.json")
            final_root = self.storage.promote(staging, identity)
            staging = None
            self.metadata.upsert_index(
                repository.id,
                identity.commit_sha,
                identity.schema_version,
                identity.embedding_model,
                identity.collection_name,
                str(final_root),
                "ready",
                len(chunks),
                len(files),
                indexed_bytes,
            )
            return IndexResult("built", len(chunks), len(files), indexed_bytes)
        except Exception as exc:
            safe_error = (
                str(exc) if isinstance(exc, IndexingError) else "Repository indexing failed."
            )
            self.metadata.upsert_index(
                repository.id,
                identity.commit_sha,
                identity.schema_version,
                identity.embedding_model,
                identity.collection_name,
                str(self.storage.version_root(identity)),
                "failed",
                safe_error=safe_error,
            )
            return IndexResult("failed", 0, 0, 0, safe_error)
        finally:
            self.storage.cleanup_staging(staging)
            self.locks.release(self._lock_key(identity))

    def retrieve(
        self, repository: RepositoryRecord, query: str, k: int, fetch_k: int
    ) -> list[RetrievalResult]:
        if not repository.commit_sha:
            return []
        record = self.inspect(repository, repository.commit_sha)
        if record is None:
            return []
        identity = self.identity(repository, repository.commit_sha)
        return self.vectors.retrieve(
            self.storage.version_root(identity) / "chroma",
            identity.collection_name,
            self.embedder.embed_query(query),
            k,
            fetch_k,
        )

    @staticmethod
    def _lock_key(identity: IndexIdentity) -> str:
        return (
            f"{identity.storage_key}:{identity.commit_sha}:"
            f"{identity.schema_version}:{identity.embedding_model}"
        )


def services_valid_commit(commit_sha: str) -> bool:
    return len(commit_sha) >= 7 and all(char in "0123456789abcdef" for char in commit_sha.lower())
