import hashlib
import sys

import pytest

from backend.indexing.chunking import CodeChunker
from backend.indexing.models import DiscoveredFile


def source_file(text: str, language: str = "python", path: str = "source.py") -> DiscoveredFile:
    return DiscoveredFile(
        path,
        language,
        len(text.encode()),
        hashlib.sha256(text.encode()).hexdigest(),
        max(1, len(text.splitlines())),
        text,
    )


@pytest.mark.parametrize(
    ("language", "path", "text", "expected_kind"),
    [
        (
            "python",
            "source.py",
            "VALUE = 1\n\nclass A:\n    def run(self):\n        return 1\n",
            "class",
        ),
        ("javascript", "source.js", "const x = 1;\nfunction run() { return x; }\n", "function"),
    ],
)
def test_structural_chunking_extracts_symbols_and_preserves_module_code(
    language, path, text, expected_kind
) -> None:
    chunks = CodeChunker(500, 1000, 2).chunk_file(source_file(text, language, path), 1, "a" * 40)

    assert any(chunk.symbol_kind == expected_kind for chunk in chunks)
    assert any(chunk.symbol_name is None for chunk in chunks)
    assert all(chunk.parser_mode == "tree_sitter" for chunk in chunks)
    assert all(chunk.start_line >= 1 and chunk.end_line >= chunk.start_line for chunk in chunks)


def test_syntax_error_uses_fallback_without_empty_chunks() -> None:
    chunks = CodeChunker(20, 30, 2).chunk_file(source_file("def broken(:\n    pass\n"), 1, "b" * 40)

    assert chunks
    assert all(chunk.parser_mode == "fallback" for chunk in chunks)
    assert all(chunk.text.strip() for chunk in chunks)


def test_oversized_fallback_terminates_with_overlap_and_deterministic_ids() -> None:
    text = "\n".join(f"line {index} abcdef" for index in range(1, 21))
    chunker = CodeChunker(35, 45, 2)
    file = source_file(text, "markdown", "README.md")

    first = chunker.chunk_file(file, 7, "c" * 40)
    second = chunker.chunk_file(file, 7, "c" * 40)

    assert 1 < len(first) < 21
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert all(len(chunk.text) <= 45 for chunk in first)
    assert first[1].start_line <= first[0].end_line


def test_single_oversized_line_is_split_without_exceeding_maximum() -> None:
    chunks = CodeChunker(20, 30, 2).chunk_file(
        source_file("x" * 75, "text", "notes.txt"), 1, "d" * 40
    )

    assert "".join(chunk.text for chunk in chunks) == "x" * 75
    assert all(len(chunk.text) <= 30 for chunk in chunks)


def test_symbol_walk_handles_deep_trees_without_python_recursion() -> None:
    class Point:
        row = 0

    class Node:
        type = "program"
        start_point = Point()
        end_point = Point()

        def __init__(self, child=None) -> None:
            self.children = [] if child is None else [child]

        def child_by_field_name(self, _name):
            return None

    root = Node()
    for _ in range(2_000):
        root = Node(root)

    assert CodeChunker._extract_symbols(root, b"") == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-specific native parser guard")
def test_tsx_uses_safe_fallback_on_windows() -> None:
    chunks = CodeChunker(500, 1000, 2).chunk_file(
        source_file(
            "export function Page() { return <main>safe</main>; }",
            "tsx",
            "Page.tsx",
        ),
        1,
        "f" * 40,
    )

    assert chunks
    assert all(chunk.parser_mode == "fallback" for chunk in chunks)
