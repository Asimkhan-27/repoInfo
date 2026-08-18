"""Deterministic bounded repository text-file discovery."""

import hashlib
import os
from pathlib import Path

from backend.indexing.models import DiscoveredFile
from backend.languages import EXTENSION_TO_LANGUAGE
from backend.repository_rules import ALLOWED_FILE_EXTENSIONS, IGNORED_DIRECTORY_NAMES


class FileDiscoveryService:
    """Discover readable non-binary source and documentation files without executing them."""

    def __init__(self, max_file_bytes: int) -> None:
        self.max_file_bytes = max_file_bytes

    def discover(self, working_tree: Path) -> list[DiscoveredFile]:
        root = working_tree.resolve()
        candidates: list[Path] = []
        for directory, names, filenames in os.walk(root, followlinks=False):
            names[:] = sorted(
                name
                for name in names
                if name not in IGNORED_DIRECTORY_NAMES and not (Path(directory) / name).is_symlink()
            )
            for filename in filenames:
                path = Path(directory) / filename
                if path.is_symlink() or path.suffix.lower() not in ALLOWED_FILE_EXTENSIONS:
                    continue
                try:
                    if path.stat().st_size <= self.max_file_bytes:
                        candidates.append(path)
                except OSError:
                    continue
        discovered: list[DiscoveredFile] = []
        for path in sorted(candidates, key=lambda item: item.relative_to(root).as_posix()):
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw:
                continue
            text = self._decode(raw)
            if text is None:
                continue
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            relative = path.relative_to(root).as_posix()
            discovered.append(
                DiscoveredFile(
                    relative_path=relative,
                    language=EXTENSION_TO_LANGUAGE.get(path.suffix.lower(), "text"),
                    byte_size=len(raw),
                    content_hash=hashlib.sha256(raw).hexdigest(),
                    line_count=max(1, len(text.splitlines())),
                    text=text,
                )
            )
        return discovered

    @staticmethod
    def _decode(raw: bytes) -> str | None:
        for encoding in ("utf-8-sig", "cp1252"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return None
