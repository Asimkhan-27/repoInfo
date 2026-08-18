"""Typed values shared by indexing components."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DiscoveredFile:
    relative_path: str
    language: str
    byte_size: int
    content_hash: str
    line_count: int
    text: str


@dataclass(frozen=True)
class CodeChunk:
    chunk_id: str
    repository_id: int
    commit_sha: str
    relative_path: str
    language: str
    start_line: int
    end_line: int
    symbol_name: str | None
    symbol_kind: str | None
    parent_symbol: str | None
    content_hash: str
    chunk_index: int
    parser_mode: str
    text: str

    def chroma_metadata(self) -> dict[str, str | int | float | bool]:
        return {
            "repository_id": self.repository_id,
            "commit_sha": self.commit_sha,
            "relative_path": self.relative_path,
            "language": self.language,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "symbol_name": self.symbol_name or "",
            "symbol_kind": self.symbol_kind or "",
            "parent_symbol": self.parent_symbol or "",
            "content_hash": self.content_hash,
            "chunk_index": self.chunk_index,
            "parser_mode": self.parser_mode,
        }


@dataclass(frozen=True)
class RetrievalResult:
    chunk_id: str
    text: str
    relative_path: str
    language: str
    start_line: int
    end_line: int
    symbol_name: str | None
    symbol_kind: str | None
    parent_symbol: str | None
    distance: float | None


@dataclass(frozen=True)
class IndexIdentity:
    repository_id: int
    storage_key: str
    commit_sha: str
    schema_version: int
    embedding_model: str

    @property
    def collection_name(self) -> str:
        safe_model = "".join(char if char.isalnum() else "_" for char in self.embedding_model)
        return (
            f"repo_{self.repository_id}_{self.commit_sha[:12]}_v{self.schema_version}_{safe_model}"[
                :63
            ]
        )


@dataclass(frozen=True)
class IndexResult:
    status: str
    chunk_count: int
    file_count: int
    indexed_bytes: int
    safe_error: str | None = None
