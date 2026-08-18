"""Safe deterministic filesystem layout for managed repositories."""

import hashlib
import os
import shutil
from pathlib import Path
from uuid import uuid4

from backend.services.filesystem import remove_managed_tree


class RepositoryStorage:
    """Resolve and mutate paths only within the configured data directory."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.repositories_root = self._managed(self.data_dir / "repositories")
        self.metadata_root = self._managed(self.data_dir / "metadata")
        self.staging_root = self._managed(self.data_dir / "staging")
        for path in (self.repositories_root, self.metadata_root, self.staging_root):
            path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def storage_key(canonical_url: str) -> str:
        return hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()

    def _managed(self, path: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.data_dir):
            raise ValueError("Managed path escapes DATA_DIR.")
        return resolved

    def repository_root(self, storage_key: str) -> Path:
        if len(storage_key) != 64 or any(char not in "0123456789abcdef" for char in storage_key):
            raise ValueError("Invalid repository storage key.")
        return self._managed(self.repositories_root / storage_key)

    def working_tree(self, storage_key: str) -> Path:
        return self._managed(self.repository_root(storage_key) / "working-tree")

    def create_staging_directory(self, storage_key: str) -> Path:
        path = self._managed(self.staging_root / f"{storage_key}-{uuid4().hex}")
        path.mkdir(parents=True, exist_ok=False)
        return path

    def cleanup_staging(self, path: Path | None) -> None:
        if path is None:
            return
        resolved = path.resolve()
        if resolved.parent != self.staging_root or not resolved.name:
            raise ValueError("Refusing to clean an unmanaged staging path.")
        if resolved.exists():
            remove_managed_tree(resolved)

    def promote(self, staged_working_tree: Path, storage_key: str) -> Path:
        staged = staged_working_tree.resolve()
        if staged.parent.parent != self.staging_root or staged.name != "working-tree":
            raise ValueError("Staged working tree is outside managed staging.")
        target_root = self.repository_root(storage_key)
        target_root.mkdir(parents=True, exist_ok=True)
        target = self.working_tree(storage_key)
        backup = self._managed(target_root / f"working-tree.backup-{uuid4().hex}")
        if os.name == "nt":
            return self._promote_windows(staged, target, backup)
        moved_existing = False
        try:
            if target.exists():
                target.replace(backup)
                moved_existing = True
            staged.replace(target)
        except Exception:
            if moved_existing and backup.exists() and not target.exists():
                backup.replace(target)
            raise
        if backup.exists():
            remove_managed_tree(backup)
        return target

    @staticmethod
    def _promote_windows(staged: Path, target: Path, backup: Path) -> Path:
        """Copy a validated clone because Windows can lock its hidden Git directory."""
        had_existing = target.exists()
        try:
            if had_existing:
                shutil.copytree(target, backup, symlinks=True)
                remove_managed_tree(target)
            shutil.copytree(staged, target, symlinks=True)
        except Exception:
            if target.exists():
                remove_managed_tree(target)
            if had_existing and backup.exists():
                shutil.copytree(backup, target, symlinks=True)
            raise
        if backup.exists():
            remove_managed_tree(backup)
        return target
