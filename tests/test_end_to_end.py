import json
import sqlite3
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from backend.api.routes.questions import router as questions_router
from backend.api.routes.repositories import router as repositories_router
from backend.core.config import Settings
from backend.graphs.analysis import AnalysisServices, build_analysis_workflow
from backend.graphs.preparation import PreparationServices, build_preparation_graph
from backend.graphs.routing import build_routing_graph
from backend.indexing.chunking import CodeChunker
from backend.indexing.discovery import FileDiscoveryService
from backend.indexing.models import RetrievalResult
from backend.indexing.service import IndexingService
from backend.indexing.storage import IndexStorage
from backend.services.answer_cache import AnswerCache, CacheSingleFlight
from backend.services.git_repositories import InvalidRepositoryError, ValidatedRepository
from backend.services.repositories import RepositoryInspector
from backend.services.repository_locks import RepositoryOperationLocks
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage
from backend.services.sessions import SessionService

URL = "https://github.com/owner/end-to-end"
COMMIT = "a" * 40


class FakeGit:
    def __init__(self):
        self.clone_calls = 0

    def clone(self, canonical_url, destination):
        self.clone_calls += 1
        destination.mkdir(parents=True)
        (destination / "auth.py").write_text(
            """def authenticate(api_key: str | None) -> bool:
    if not api_key:
        return False
    return api_key == "secret"
""",
            encoding="utf-8",
        )
        (destination / "README.md").write_text(
            "Authentication is implemented in auth.py.\n", encoding="utf-8"
        )

    def validate(self, working_tree):
        if not (working_tree / "auth.py").is_file():
            raise InvalidRepositoryError("invalid")
        return ValidatedRepository(COMMIT, "main", 2, 160)


class FakeEmbedder:
    batch_size = 2
    dimension = 2

    def embed_documents(self, documents):
        return [[1.0, 0.0] if "authenticate" in text else [0.0, 1.0] for text in documents]

    def embed_query(self, query):
        return [1.0, 0.0]


class InMemoryVectorStore:
    def __init__(self):
        self.chunks = []

    def write_batch(self, path, collection_name, chunks, embeddings):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.chunks.extend(chunks)

    def count(self, path, collection_name):
        return len(self.chunks)

    def retrieve(self, path, collection_name, query_embedding, k, fetch_k):
        selected = [chunk for chunk in self.chunks if chunk.relative_path == "auth.py"][:k]
        return [
            RetrievalResult(
                chunk.chunk_id,
                chunk.text,
                chunk.relative_path,
                chunk.language,
                chunk.start_line,
                chunk.end_line,
                chunk.symbol_name,
                chunk.symbol_kind,
                chunk.parent_symbol,
                0.01,
            )
            for chunk in selected
        ]


class DeterministicModel:
    def __init__(self):
        self.calls = []

    async def generate(self, prompt, **kwargs):
        self.calls.append(prompt)
        if "guard and specialist router" in prompt:
            return json.dumps(
                {
                    "accepted": True,
                    "reason": "Repository authentication question.",
                    "selected_agents": [{"id": "authentication", "confidence": 0.99}],
                }
            )
        if "repository specialist" in prompt:
            return json.dumps(
                {
                    "findings": ["Missing API keys are rejected [S1]"],
                    "source_ids": ["S1"],
                    "limitations": [],
                }
            )
        return json.dumps(
            {
                "answer": "Authentication rejects a missing API key [S1]",
                "source_ids": ["S1"],
                "limitations": [],
                "evidence_quality": "high",
            }
        )


class CountingIndexer:
    def __init__(self, inner):
        self.inner = inner
        self.retrieval_calls = 0

    def inspect(self, *args):
        return self.inner.inspect(*args)

    def record_for(self, *args):
        return self.inner.record_for(*args)

    def build(self, *args):
        return self.inner.build(*args)

    def retrieve(self, *args):
        self.retrieval_calls += 1
        return self.inner.retrieve(*args)


@pytest.mark.asyncio
async def test_offline_public_api_end_to_end_clone_index_analyze_cache_reuse_and_clear(tmp_path):
    settings = Settings(
        DATA_DIR=tmp_path / "data",
        ROUTER_MAX_AGENTS=1,
        SPECIALIST_MAX_CONCURRENCY=1,
        _env_file=None,
    )
    storage = RepositoryStorage(settings.data_dir)
    metadata = RepositoryMetadataStore(storage.metadata_root / "repoinfo.sqlite3")
    sessions = SessionService()
    git = FakeGit()
    vectors = InMemoryVectorStore()
    real_indexer = IndexingService(
        metadata,
        IndexStorage(settings.data_dir),
        RepositoryOperationLocks(),
        FileDiscoveryService(settings.repository_max_file_bytes),
        CodeChunker(
            settings.chunk_target_characters,
            settings.chunk_max_characters,
            settings.chunk_overlap_lines,
        ),
        FakeEmbedder(),
        vectors,
        settings.index_schema_version,
        settings.embedding_model_name,
        settings.index_max_chunks,
    )
    indexer = CountingIndexer(real_indexer)
    inspector = RepositoryInspector(metadata, storage, git)
    preparation = build_preparation_graph(
        PreparationServices(
            metadata,
            storage,
            sessions,
            RepositoryOperationLocks(),
            git,
            inspector,
            indexer,
        )
    )
    model = DeterministicModel()
    cache = AnswerCache(metadata.database_path, 100, None, 20)
    analysis = build_analysis_workflow(
        AnalysisServices(
            sessions,
            metadata,
            storage,
            git,
            indexer,
            build_routing_graph(model, settings),
            model,
            settings,
            cache,
            CacheSingleFlight(),
        )
    )
    app = FastAPI()
    app.state.repository_inspector = inspector
    app.state.preparation_graph = preparation
    app.state.session_service = sessions
    app.state.indexing_service = indexer
    app.state.analysis_workflow = analysis
    app.include_router(repositories_router)
    app.include_router(questions_router)

    first_session = uuid4()
    question = "What happens when the API key is missing?"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        inspected = await client.post(
            "/api/v1/repositories/inspect",
            json={"session_id": str(first_session), "repo_url": URL},
        )
        assert inspected.json()["state"] == "not_cloned"

        prepared = await client.post(
            "/api/v1/repositories/prepare",
            json={"session_id": str(first_session), "repo_url": URL, "action": "clone"},
        )
        assert prepared.status_code == 200
        assert prepared.json()["index_status"] == "ready"
        assert prepared.json()["index_result"] == "built"
        assert sessions.get_binding(first_session) == prepared.json()["repository_id"]

        first_answer = await client.post(
            "/api/v1/analysis/questions",
            json={"session_id": str(first_session), "question": question},
        )
        assert first_answer.status_code == 200
        assert first_answer.json()["status"] == "answered"
        assert first_answer.json()["cache_hit"] is False
        assert first_answer.json()["selected_specialists"] == ["authentication"]
        assert first_answer.json()["citations"][0]["relative_path"] == "auth.py"
        assert indexer.retrieval_calls == 1
        assert len(model.calls) == 3

        second_session = uuid4()
        existing = await client.post(
            "/api/v1/repositories/inspect",
            json={"session_id": str(second_session), "repo_url": URL},
        )
        assert existing.json()["state"] == "ready_existing"
        reused = await client.post(
            "/api/v1/repositories/prepare",
            json={
                "session_id": str(second_session),
                "repo_url": URL,
                "action": "use_existing",
            },
        )
        assert reused.status_code == 200
        assert reused.json()["index_result"] == "reused"
        calls_before_hit = len(model.calls)
        retrievals_before_hit = indexer.retrieval_calls

        cached = await client.post(
            "/api/v1/analysis/questions",
            json={"session_id": str(second_session), "question": question},
        )
        assert cached.status_code == 200
        assert cached.json()["cache_hit"] is True
        assert len(model.calls) == calls_before_hit
        assert indexer.retrieval_calls == retrievals_before_hit
        assert git.clone_calls == 1

        cleared = await client.delete(f"/api/v1/sessions/{second_session}/repository")
        assert cleared.status_code == 204
        assert sessions.contains(second_session) is False
        assert str(second_session) not in analysis._threads

    assert storage.working_tree(storage.storage_key(URL)).is_dir()
    assert list(IndexStorage(settings.data_dir).indexes_root.rglob("manifest.json"))
    with sqlite3.connect(metadata.database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM answer_cache").fetchone()[0] == 1
