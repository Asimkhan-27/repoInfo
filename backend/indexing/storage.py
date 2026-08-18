"""Managed versioned index staging and promotion paths."""

from pathlib import Path
from uuid import uuid4

from backend.indexing.models import IndexIdentity
from backend.services.filesystem import remove_managed_tree


class IndexStorage:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.indexes_root = self._managed(self.data_dir / "indexes")
        self.staging_root = self._managed(self.data_dir / "index-staging")
        self.indexes_root.mkdir(parents=True, exist_ok=True)
        self.staging_root.mkdir(parents=True, exist_ok=True)

    def _managed(self, path: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.data_dir):
            raise ValueError("Index path escapes DATA_DIR.")
        return resolved

    def version_root(self, identity: IndexIdentity) -> Path:
        if len(identity.storage_key) != 64 or len(identity.commit_sha) < 7:
            raise ValueError("Invalid index identity path components.")
        return self._managed(self.indexes_root / identity.storage_key / identity.commit_sha)

    def create_staging(self, identity: IndexIdentity) -> Path:
        path = self._managed(
            self.staging_root / f"{identity.storage_key}-{identity.commit_sha}-{uuid4().hex}"
        )
        path.mkdir(parents=True, exist_ok=False)
        return path

    def cleanup_staging(self, path: Path | None) -> None:
        if path is None:
            return
        resolved = path.resolve()
        if resolved.parent != self.staging_root:
            raise ValueError("Refusing to clean unmanaged index staging.")
        if resolved.exists():
            remove_managed_tree(resolved)

    def promote(self, staging: Path, identity: IndexIdentity) -> Path:
        source = staging.resolve()
        if source.parent != self.staging_root:
            raise ValueError("Index staging path is unmanaged.")
        target = self.version_root(identity)
        target.parent.mkdir(parents=True, exist_ok=True)
        backup = self._managed(target.parent / f"{target.name}.backup-{uuid4().hex}")
        moved_existing = False
        try:
            if target.exists():
                target.replace(backup)
                moved_existing = True
            source.replace(target)
        except Exception:
            if moved_existing and backup.exists() and not target.exists():
                backup.replace(target)
            raise
        if backup.exists():
            remove_managed_tree(backup)
        return target
