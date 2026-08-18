"""FastAPI application entry point."""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes.health import router as health_router
from backend.api.routes.planning import router as planning_router
from backend.api.routes.questions import router as questions_router
from backend.api.routes.repositories import router as repositories_router
from backend.core.config import get_settings
from backend.core.logging import configure_logging
from backend.graphs.analysis import AnalysisServices, build_analysis_workflow
from backend.graphs.preparation import PreparationServices, build_preparation_graph
from backend.graphs.routing import build_routing_graph
from backend.indexing.chunking import CodeChunker
from backend.indexing.discovery import FileDiscoveryService
from backend.indexing.embeddings import EmbeddingService
from backend.indexing.service import IndexingService
from backend.indexing.storage import IndexStorage
from backend.indexing.vector_store import ChromaVectorIndex
from backend.services.analysis_progress import AnalysisProgressBroker
from backend.services.answer_cache import AnswerCache, CacheSingleFlight
from backend.services.git_repositories import GitRepositoryService
from backend.services.ollama import OllamaService
from backend.services.repositories import RepositoryInspector
from backend.services.repository_locks import RepositoryOperationLocks
from backend.services.repository_metadata import RepositoryMetadataStore
from backend.services.repository_storage import RepositoryStorage
from backend.services.sessions import SessionService
from backend.services.startup_reconciliation import ReconciliationResult, StartupReconciler

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Create and configure the RepoInfo API."""
    settings = get_settings()
    configure_logging(settings.log_level)

    application = FastAPI(title=settings.app_name)
    application.state.settings = settings
    ollama_service = OllamaService(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        health_timeout_seconds=settings.ollama_request_timeout_seconds,
        generation_timeout_seconds=settings.ollama_generation_timeout_seconds,
        temperature=settings.ollama_temperature,
        max_concurrency=settings.specialist_max_concurrency,
    )
    application.state.ollama_service = ollama_service
    application.state.routing_graph = build_routing_graph(ollama_service, settings)
    storage = RepositoryStorage(settings.data_dir)
    metadata = RepositoryMetadataStore(storage.metadata_root / "repoinfo.sqlite3")
    answer_cache = AnswerCache(
        metadata.database_path,
        settings.answer_cache_max_entries,
        settings.answer_cache_ttl_seconds,
        settings.answer_cache_cleanup_batch_size,
    )
    cache_singleflight = CacheSingleFlight()
    progress = AnalysisProgressBroker()
    sessions = SessionService()
    locks = RepositoryOperationLocks()
    git_service = GitRepositoryService(
        clone_timeout_seconds=settings.repository_clone_timeout_seconds,
        max_files=settings.repository_max_files,
        max_total_bytes=settings.repository_max_analyzable_bytes,
        max_file_bytes=settings.repository_max_file_bytes,
    )
    inspector = RepositoryInspector(metadata, storage, git_service)
    index_storage = IndexStorage(settings.data_dir)
    indexing_service = IndexingService(
        metadata=metadata,
        storage=index_storage,
        locks=RepositoryOperationLocks(),
        discovery=FileDiscoveryService(settings.repository_max_file_bytes),
        chunker=CodeChunker(
            settings.chunk_target_characters,
            settings.chunk_max_characters,
            settings.chunk_overlap_lines,
        ),
        embedder=EmbeddingService(
            settings.embedding_model_name,
            settings.embedding_device,
            settings.embedding_batch_size,
        ),
        vectors=ChromaVectorIndex(),
        schema_version=settings.index_schema_version,
        embedding_model=settings.embedding_model_name,
        max_chunks=settings.index_max_chunks,
    )
    try:
        reconciliation = StartupReconciler(
            metadata, storage, index_storage, git_service, indexing_service
        ).run()
    except Exception:
        logger.error("startup_reconciliation_failed")
        reconciliation = ReconciliationResult(failures=1)
    preparation_services = PreparationServices(
        metadata=metadata,
        storage=storage,
        sessions=sessions,
        locks=locks,
        git=git_service,
        inspector=inspector,
        indexer=indexing_service,
    )
    application.state.repository_inspector = inspector
    application.state.repository_metadata = metadata
    application.state.startup_reconciliation = reconciliation
    application.state.session_service = sessions
    application.state.indexing_service = indexing_service
    application.state.preparation_graph = build_preparation_graph(preparation_services)
    application.state.analysis_workflow = build_analysis_workflow(
        AnalysisServices(
            sessions=sessions,
            metadata=metadata,
            storage=storage,
            git=git_service,
            indexer=indexing_service,
            routing_graph=application.state.routing_graph,
            model=ollama_service,
            settings=settings,
            cache=answer_cache,
            singleflight=cache_singleflight,
            progress=progress,
        )
    )
    application.state.answer_cache = answer_cache
    application.state.analysis_progress = progress
    # Production deployments must replace these local development origins.
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            f"http://localhost:{settings.frontend_port}",
            f"http://127.0.0.1:{settings.frontend_port}",
        ],
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )
    application.include_router(health_router)
    application.include_router(planning_router)
    application.include_router(questions_router)
    application.include_router(repositories_router)
    return application


app = create_app()
