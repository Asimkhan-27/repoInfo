"""Filesystem-backed validation for opaque retrieved source identifiers."""

import re
from pathlib import Path

from backend.graphs.analysis.models import Evidence
from backend.schemas.analysis import Citation

SOURCE_MARKER = re.compile(r"\[([A-Za-z][A-Za-z0-9_-]*)\]")


def validate_citations(
    answer: str,
    requested_ids: list[str],
    allowed_ids: set[str],
    catalog: dict[str, Evidence],
    repository_id: int,
    commit_sha: str,
    working_tree: Path,
) -> tuple[str, list[Citation], list[str]]:
    valid: list[Citation] = []
    invalid: set[str] = set()
    root = working_tree.resolve()
    requested = set(requested_ids)
    inline_ids = SOURCE_MARKER.findall(answer)
    append_ids = [
        source_id
        for source_id in dict.fromkeys(requested_ids)
        if source_id not in inline_ids and source_id in allowed_ids and source_id in catalog
    ]
    if append_ids:
        answer = f"{answer.rstrip()} Sources: {' '.join(f'[{item}]' for item in append_ids)}"
        inline_ids = SOURCE_MARKER.findall(answer)
    ordered_ids = list(dict.fromkeys(inline_ids))
    for source_id in ordered_ids:
        item = catalog.get(source_id)
        if (
            source_id not in requested
            or source_id not in allowed_ids
            or item is None
            or item.repository_id != repository_id
            or item.commit_sha != commit_sha
        ):
            invalid.add(source_id)
            continue
        path = (root / item.relative_path).resolve()
        try:
            relative = path.relative_to(root)
            content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
            lines = content.splitlines()
            line_count = max(1, len(lines))
        except (ValueError, OSError, UnicodeError):
            invalid.add(source_id)
            continue
        if (
            relative.as_posix() != item.relative_path
            or item.start_line < 1
            or item.end_line < item.start_line
            or item.end_line > line_count
        ):
            invalid.add(source_id)
            continue
        exact_range = "\n".join(lines[item.start_line - 1 : item.end_line])
        expected = item.text.replace("\r\n", "\n").replace("\r", "\n")
        if exact_range != expected:
            invalid.add(source_id)
            continue
        valid.append(
            Citation(
                source_id=source_id,
                relative_path=item.relative_path,
                start_line=item.start_line,
                end_line=item.end_line,
                symbol_name=item.symbol_name,
                chunk_id=item.chunk_id,
            )
        )
    cleaned = SOURCE_MARKER.sub(
        lambda match: "" if match.group(1) in invalid else match.group(0), answer
    )
    cleaned = re.sub(r"[ \t]+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = re.sub(r"\s+Sources:\s*$", "", cleaned).strip()
    notices = ["One or more generated citation markers failed validation."] if invalid else []
    return " ".join(cleaned.split()), valid, notices
