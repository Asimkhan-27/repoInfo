"""Application configuration."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Settings loaded from environment variables and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="RepoInfo", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    api_host: str = Field(default="127.0.0.1", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    backend_url: str = Field(default="http://127.0.0.1:8000", alias="BACKEND_URL")
    frontend_host: str = Field(default="127.0.0.1", alias="FRONTEND_HOST")
    frontend_port: int = Field(default=8501, ge=1, le=65535, alias="FRONTEND_PORT")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen2.5-coder:7b", alias="OLLAMA_MODEL")
    ollama_request_timeout_seconds: float = Field(
        default=3.0,
        gt=0,
        alias="OLLAMA_REQUEST_TIMEOUT_SECONDS",
    )
    ollama_generation_timeout_seconds: float = Field(
        default=90.0,
        gt=0,
        alias="OLLAMA_GENERATION_TIMEOUT_SECONDS",
    )
    ollama_temperature: float = Field(default=0.0, ge=0, le=1, alias="OLLAMA_TEMPERATURE")
    router_max_agents: int = Field(default=3, ge=1, le=3, alias="ROUTER_MAX_AGENTS")
    router_max_repair_attempts: int = Field(
        default=1,
        ge=1,
        le=1,
        alias="ROUTER_MAX_REPAIR_ATTEMPTS",
    )
    repository_clone_timeout_seconds: float = Field(
        default=120.0, gt=0, alias="REPOSITORY_CLONE_TIMEOUT_SECONDS"
    )
    repository_max_files: int = Field(default=20_000, gt=0, alias="REPOSITORY_MAX_FILES")
    repository_max_analyzable_bytes: int = Field(
        default=100 * 1024 * 1024, gt=0, alias="REPOSITORY_MAX_ANALYZABLE_BYTES"
    )
    repository_max_file_bytes: int = Field(
        default=2 * 1024 * 1024, gt=0, alias="REPOSITORY_MAX_FILE_BYTES"
    )
    embedding_model_name: str = Field(
        default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL_NAME"
    )
    embedding_device: str = Field(default="cpu", alias="EMBEDDING_DEVICE")
    embedding_batch_size: int = Field(default=32, ge=1, le=256, alias="EMBEDDING_BATCH_SIZE")
    index_schema_version: int = Field(default=1, ge=1, alias="INDEX_SCHEMA_VERSION")
    chunk_target_characters: int = Field(
        default=1800, ge=200, le=20_000, alias="CHUNK_TARGET_CHARACTERS"
    )
    chunk_max_characters: int = Field(default=3000, ge=500, le=30_000, alias="CHUNK_MAX_CHARACTERS")
    chunk_overlap_lines: int = Field(default=8, ge=0, le=100, alias="CHUNK_OVERLAP_LINES")
    index_max_chunks: int = Field(default=50_000, ge=1, alias="INDEX_MAX_CHUNKS")
    retrieval_default_k: int = Field(default=6, ge=1, le=100, alias="RETRIEVAL_DEFAULT_K")
    retrieval_fetch_k: int = Field(default=20, ge=1, le=500, alias="RETRIEVAL_FETCH_K")
    retrieval_max_characters: int = Field(
        default=24_000, ge=1_000, le=200_000, alias="RETRIEVAL_MAX_CHARACTERS"
    )
    specialist_max_chunks: int = Field(default=6, ge=1, le=30, alias="SPECIALIST_MAX_CHUNKS")
    specialist_max_characters: int = Field(
        default=6_000, ge=500, le=100_000, alias="SPECIALIST_MAX_CHARACTERS"
    )
    specialist_timeout_seconds: float = Field(
        default=300.0, gt=0, alias="SPECIALIST_TIMEOUT_SECONDS"
    )
    specialist_max_concurrency: int = Field(
        default=1, ge=1, le=3, alias="SPECIALIST_MAX_CONCURRENCY"
    )
    specialist_output_tokens: int = Field(
        default=450, ge=100, le=4_000, alias="SPECIALIST_OUTPUT_TOKENS"
    )
    synthesis_timeout_seconds: float = Field(default=300.0, gt=0, alias="SYNTHESIS_TIMEOUT_SECONDS")
    synthesis_output_tokens: int = Field(
        default=600, ge=100, le=4_000, alias="SYNTHESIS_OUTPUT_TOKENS"
    )
    ollama_context_size: int = Field(default=8192, ge=2048, le=32768, alias="OLLAMA_CONTEXT_SIZE")
    conversation_max_messages: int = Field(
        default=12, ge=2, le=100, alias="CONVERSATION_MAX_MESSAGES"
    )
    conversation_max_characters: int = Field(
        default=12_000, ge=1_000, le=100_000, alias="CONVERSATION_MAX_CHARACTERS"
    )
    conversation_max_sessions: int = Field(
        default=100, ge=1, le=10_000, alias="CONVERSATION_MAX_SESSIONS"
    )
    answer_cache_enabled: bool = Field(default=True, alias="ANSWER_CACHE_ENABLED")
    answer_cache_max_entries: int = Field(
        default=1_000, ge=1, le=100_000, alias="ANSWER_CACHE_MAX_ENTRIES"
    )
    answer_cache_ttl_seconds: int | None = Field(
        default=604_800, ge=60, alias="ANSWER_CACHE_TTL_SECONDS"
    )
    answer_cache_cleanup_batch_size: int = Field(
        default=100, ge=1, le=10_000, alias="ANSWER_CACHE_CLEANUP_BATCH_SIZE"
    )
    analysis_schema_version: int = Field(default=2, ge=1, alias="ANALYSIS_SCHEMA_VERSION")
    stream_heartbeat_seconds: float = Field(
        default=10.0, gt=0, le=60, alias="STREAM_HEARTBEAT_SECONDS"
    )
    data_dir: Path = Field(default=Path("./data"), alias="DATA_DIR")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @field_validator("data_dir")
    @classmethod
    def resolve_data_dir(cls, value: Path) -> Path:
        """Resolve relative data paths from the project root."""
        path = value if value.is_absolute() else PROJECT_ROOT / value
        return path.resolve()


@lru_cache
def get_settings() -> Settings:
    """Return one cached settings instance per process."""
    return Settings()
