"""Deterministic tree-sitter-aware and fallback line chunking."""

import hashlib
import sys
from dataclasses import dataclass

from backend.indexing.models import CodeChunk, DiscoveredFile
from backend.languages import STRUCTURAL_LANGUAGES, SYMBOL_NODE_KINDS


@dataclass(frozen=True)
class _Unit:
    start: int
    end: int
    name: str | None = None
    kind: str | None = None
    parent: str | None = None


class CodeChunker:
    def __init__(self, target_characters: int, max_characters: int, overlap_lines: int) -> None:
        self.target_characters = target_characters
        self.max_characters = max_characters
        self.overlap_lines = overlap_lines

    def chunk_file(
        self, file: DiscoveredFile, repository_id: int, commit_sha: str
    ) -> list[CodeChunk]:
        if not file.text.strip():
            return []
        units, mode = self._structural_units(file)
        if not units:
            units = [_Unit(1, file.line_count)]
            mode = "fallback"
        chunks: list[CodeChunk] = []
        for unit in units:
            chunks.extend(
                self._split_unit(file, repository_id, commit_sha, unit, mode, len(chunks))
            )
        return [chunk for chunk in chunks if chunk.text.strip()]

    def _structural_units(self, file: DiscoveredFile) -> tuple[list[_Unit], str]:
        if file.language not in STRUCTURAL_LANGUAGES:
            return [], "fallback"
        # tree-sitter-language-pack 0.13 with tree-sitter 0.26 can terminate
        # the Windows process while releasing node wrappers for non-trivial
        # TSX trees. A process-level access violation cannot be caught, so use
        # the deterministic line chunker for TSX on Windows.
        if sys.platform == "win32" and file.language == "tsx":
            return [], "fallback"
        try:
            from tree_sitter_language_pack import get_parser

            encoded = file.text.encode("utf-8")
            tree = get_parser(file.language).parse(encoded)
            if tree.root_node.has_error:
                return [], "fallback"
            symbols = self._extract_symbols(tree.root_node, encoded)
            if not symbols:
                return [], "fallback"
            top_level = self._non_overlapping(symbols)
            units: list[_Unit] = []
            cursor = 1
            for symbol in top_level:
                if cursor < symbol.start:
                    units.append(_Unit(cursor, symbol.start - 1))
                units.append(symbol)
                cursor = symbol.end + 1
            if cursor <= file.line_count:
                units.append(_Unit(cursor, file.line_count))
            nested = [symbol for symbol in symbols if symbol not in top_level]
            return sorted(units + nested, key=lambda item: (item.start, item.end)), "tree_sitter"
        except (ImportError, LookupError, RuntimeError, ValueError):
            return [], "fallback"

    @staticmethod
    def _extract_symbols(root, encoded: bytes) -> list[_Unit]:
        """Extract symbols without recursive tree-sitter Node traversal."""
        symbols: list[_Unit] = []
        stack = [(root, None)]
        while stack:
            node, parent = stack.pop()
            kind = SYMBOL_NODE_KINDS.get(node.type)
            current_parent = parent
            if kind:
                name_node = node.child_by_field_name("name")
                name = (
                    encoded[name_node.start_byte : name_node.end_byte].decode()
                    if name_node
                    else None
                )
                symbols.append(
                    _Unit(node.start_point.row + 1, node.end_point.row + 1, name, kind, parent)
                )
                current_parent = name or parent
            stack.extend((child, current_parent) for child in reversed(node.children))
        return symbols

    @staticmethod
    def _non_overlapping(symbols: list[_Unit]) -> list[_Unit]:
        selected: list[_Unit] = []
        for unit in sorted(symbols, key=lambda item: (item.start, -(item.end - item.start))):
            if not any(
                existing.start <= unit.start and unit.end <= existing.end for existing in selected
            ):
                selected.append(unit)
        return sorted(selected, key=lambda item: item.start)

    def _split_unit(
        self,
        file: DiscoveredFile,
        repository_id: int,
        commit_sha: str,
        unit: _Unit,
        mode: str,
        starting_index: int,
    ) -> list[CodeChunk]:
        lines = file.text.splitlines()
        chunks: list[CodeChunk] = []
        start = unit.start
        while start <= unit.end:
            line_text = lines[start - 1]
            if len(line_text) > self.max_characters:
                for offset in range(0, len(line_text), self.max_characters):
                    text = line_text[offset : offset + self.max_characters]
                    index = starting_index + len(chunks)
                    chunks.append(
                        self._make_chunk(
                            file,
                            repository_id,
                            commit_sha,
                            unit,
                            mode,
                            index,
                            start,
                            start,
                            text,
                        )
                    )
                start += 1
                continue
            end = start
            characters = 0
            while end <= unit.end:
                addition = len(lines[end - 1]) + 1
                if end > start and characters + addition > self.max_characters:
                    break
                characters += addition
                end += 1
                if characters >= self.target_characters:
                    break
            inclusive_end = max(start, end - 1)
            text = "\n".join(lines[start - 1 : inclusive_end])
            index = starting_index + len(chunks)
            chunks.append(
                self._make_chunk(
                    file,
                    repository_id,
                    commit_sha,
                    unit,
                    mode,
                    index,
                    start,
                    inclusive_end,
                    text,
                )
            )
            if inclusive_end >= unit.end:
                break
            next_start = inclusive_end + 1 - self.overlap_lines
            start = max(start + 1, next_start)
        return chunks

    def _make_chunk(
        self,
        file: DiscoveredFile,
        repository_id: int,
        commit_sha: str,
        unit: _Unit,
        mode: str,
        index: int,
        start: int,
        end: int,
        text: str,
    ) -> CodeChunk:
        chunk_id = self._chunk_id(
            repository_id,
            commit_sha,
            file.relative_path,
            start,
            end,
            unit.name,
            unit.kind,
            unit.parent,
            text,
        )
        return CodeChunk(
            chunk_id,
            repository_id,
            commit_sha,
            file.relative_path,
            file.language,
            start,
            end,
            unit.name,
            unit.kind,
            unit.parent,
            hashlib.sha256(text.encode()).hexdigest(),
            index,
            mode,
            text,
        )

    @staticmethod
    def _chunk_id(*parts: object) -> str:
        identity = "\x1f".join("" if part is None else str(part) for part in parts)
        return hashlib.sha256(identity.encode()).hexdigest()
