from pathlib import Path

from backend.core.config import PROJECT_ROOT, Settings

SUPPORTED_ENV_VARS = (
    "APP_NAME",
    "APP_ENV",
    "API_HOST",
    "API_PORT",
    "BACKEND_URL",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_REQUEST_TIMEOUT_SECONDS",
    "OLLAMA_GENERATION_TIMEOUT_SECONDS",
    "OLLAMA_TEMPERATURE",
    "ROUTER_MAX_AGENTS",
    "ROUTER_MAX_REPAIR_ATTEMPTS",
    "REPOSITORY_CLONE_TIMEOUT_SECONDS",
    "REPOSITORY_MAX_FILES",
    "REPOSITORY_MAX_ANALYZABLE_BYTES",
    "REPOSITORY_MAX_FILE_BYTES",
    "EMBEDDING_MODEL_NAME",
    "EMBEDDING_DEVICE",
    "EMBEDDING_BATCH_SIZE",
    "INDEX_SCHEMA_VERSION",
    "CHUNK_TARGET_CHARACTERS",
    "CHUNK_MAX_CHARACTERS",
    "CHUNK_OVERLAP_LINES",
    "INDEX_MAX_CHUNKS",
    "RETRIEVAL_DEFAULT_K",
    "RETRIEVAL_FETCH_K",
    "DATA_DIR",
    "LOG_LEVEL",
)


def test_configuration_defaults(monkeypatch) -> None:
    for variable in SUPPORTED_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)
    settings = Settings(_env_file=None)

    assert settings.app_name == "RepoInfo"
    assert settings.app_env == "development"
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.backend_url == "http://127.0.0.1:8000"
    assert settings.ollama_model == "qwen2.5-coder:7b"
    assert settings.ollama_generation_timeout_seconds == 90
    assert settings.ollama_temperature == 0
    assert settings.router_max_agents == 3
    assert settings.router_max_repair_attempts == 1
    assert settings.repository_clone_timeout_seconds == 120
    assert settings.repository_max_files == 20_000
    assert settings.repository_max_analyzable_bytes == 100 * 1024 * 1024
    assert settings.repository_max_file_bytes == 2 * 1024 * 1024
    assert settings.embedding_model_name == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_device == "cpu"
    assert settings.embedding_batch_size == 32
    assert settings.index_schema_version == 1
    assert settings.chunk_target_characters == 1800
    assert settings.chunk_max_characters == 3000
    assert settings.chunk_overlap_lines == 8
    assert settings.index_max_chunks == 50_000
    assert settings.retrieval_default_k == 6
    assert settings.retrieval_fetch_k == 20
    assert settings.log_level == "INFO"


def test_relative_data_dir_resolves_from_project_root() -> None:
    settings = Settings(DATA_DIR=Path("custom-data"), _env_file=None)

    assert settings.data_dir == (PROJECT_ROOT / "custom-data").resolve()
    assert settings.data_dir.is_absolute()
