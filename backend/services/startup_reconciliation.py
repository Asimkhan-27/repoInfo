"""Bounded startup recovery for interrupted managed repository and index operations."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from backend.services.filesystem import remove_managed_tree

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReconciliationResult:
    repositories_marked: int = 0
    indexes_marked: int = 0
    staging_removed: int = 0
    backups_recovered: int = 0
    backups_removed: int = 0
    failures: int = 0

    @property
    def healthy(self) -> bool:
        return self.failures == 0


class StartupReconciler:
    """Reconcile only validated paths inside configured managed roots."""

    def __init__(self, metadata, repository_storage, index_storage, git, indexer) -> None:
        self.metadata = metadata
        self.repository_storage = repository_storage
        self.index_storage = index_storage
        self.git = git
        self.indexer = indexer

    def run(self) -> ReconciliationResult:
        counts = {
            "repositories_marked": 0,
            "indexes_marked": 0,
            "staging_removed": 0,
            "backups_recovered": 0,
            "backups_removed": 0,
            "failures": 0,
        }
        self._cleanup_staging(self.repository_storage.staging_root, counts)
        self._cleanup_staging(self.index_storage.staging_root, counts)
        self._recover_repository_backups(counts)
        self._recover_index_backups(counts)
        self._reconcile_records(counts)
        result = ReconciliationResult(**counts)
        logger.info(
            "startup_reconciliation repositories_marked=%s indexes_marked=%s "
            "staging_removed=%s backups_recovered=%s backups_removed=%s failures=%s",
            result.repositories_marked,
            result.indexes_marked,
            result.staging_removed,
            result.backups_recovered,
            result.backups_removed,
            result.failures,
        )
        return result

    def _cleanup_staging(self, root: Path, counts: dict[str, int]) -> None:
        for candidate in self._safe_directories(root):
            if not self._has_storage_prefix(candidate.name):
                counts["failures"] += 1
                continue
            try:
                remove_managed_tree(candidate)
                counts["staging_removed"] += 1
            except OSError:
                counts["failures"] += 1

    def _recover_repository_backups(self, counts: dict[str, int]) -> None:
        root = self.repository_storage.repositories_root
        for repository_root in self._safe_directories(root):
            if not self._valid_storage_key(repository_root.name):
                counts["failures"] += 1
                continue
            target = repository_root / "working-tree"
            backups = sorted(
                item
                for item in self._safe_directories(repository_root)
                if item.name.startswith("working-tree.backup-")
            )
            if not backups:
                continue
            if target.is_symlink():
                counts["failures"] += 1
                continue
            if target.exists() and not self._valid_repository(target):
                # Preserve backups when the current target cannot be verified. A later
                # operator-assisted recovery is safer than deleting the only valid copy.
                counts["failures"] += 1
                continue
            if not target.exists():
                recovered = next((item for item in backups if self._valid_repository(item)), None)
                if recovered is not None:
                    try:
                        recovered.replace(target)
                        backups.remove(recovered)
                        counts["backups_recovered"] += 1
                    except OSError:
                        counts["failures"] += 1
            for backup in backups:
                self._remove_backup(backup, counts)

    def _recover_index_backups(self, counts: dict[str, int]) -> None:
        root = self.index_storage.indexes_root
        for repository_root in self._safe_directories(root):
            if not self._valid_storage_key(repository_root.name):
                counts["failures"] += 1
                continue
            backups = sorted(
                item for item in self._safe_directories(repository_root) if ".backup-" in item.name
            )
            for backup in backups:
                target_name = backup.name.split(".backup-", 1)[0]
                target = repository_root / target_name
                if target.is_symlink():
                    counts["failures"] += 1
                    continue
                if target.exists() and not self._valid_index_backup(target, target_name):
                    counts["failures"] += 1
                    continue
                if not target.exists() and self._valid_index_backup(backup, target_name):
                    try:
                        backup.replace(target)
                        counts["backups_recovered"] += 1
                        continue
                    except OSError:
                        counts["failures"] += 1
                self._remove_backup(backup, counts)

    def _reconcile_records(self, counts: dict[str, int]) -> None:
        repositories = {item.id: item for item in self.metadata.list_repositories()}
        for repository in repositories.values():
            if repository.state not in {"ready", "error"}:
                self.metadata.set_repository_state(
                    repository.id,
                    "error",
                    "Repository preparation was interrupted. Prepare it again.",
                )
                counts["repositories_marked"] += 1
            elif (
                repository.state == "ready"
                and not self.repository_storage.working_tree(repository.storage_key).is_dir()
            ):
                self.metadata.set_repository_state(
                    repository.id,
                    "error",
                    "The managed working tree is missing. Prepare the repository again.",
                )
                counts["repositories_marked"] += 1

        for index in self.metadata.list_indexes():
            if index.status == "building":
                self.metadata.set_index_status(
                    index.id,
                    "failed",
                    "Repository indexing was interrupted. Prepare the repository again.",
                )
                counts["indexes_marked"] += 1
                continue
            if index.status != "ready":
                continue
            repository = repositories.get(index.repository_id)
            ready = False
            if repository is not None:
                try:
                    ready = self.indexer.inspect(repository, index.commit_sha) is not None
                except (OSError, ValueError, json.JSONDecodeError):
                    ready = False
            if not ready:
                self.metadata.set_index_status(
                    index.id,
                    "failed",
                    "The managed index is incomplete. Prepare the repository again.",
                )
                counts["indexes_marked"] += 1

    def _valid_repository(self, path: Path) -> bool:
        try:
            self.git.validate(path)
            return True
        except Exception:
            return False

    @staticmethod
    def _valid_index_backup(path: Path, commit_sha: str) -> bool:
        if len(commit_sha) < 7 or any(
            character not in "0123456789abcdef" for character in commit_sha
        ):
            return False
        manifest = path / "manifest.json"
        chroma = path / "chroma"
        if not manifest.is_file() or not chroma.is_dir():
            return False
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return payload.get("commit_sha") == commit_sha

    @staticmethod
    def _safe_directories(root: Path) -> list[Path]:
        resolved_root = root.resolve()
        try:
            children = list(root.iterdir())
        except OSError:
            return []
        return [
            child
            for child in children
            if child.is_dir() and not child.is_symlink() and child.resolve().parent == resolved_root
        ]

    @staticmethod
    def _valid_storage_key(value: str) -> bool:
        return len(value) == 64 and all(character in "0123456789abcdef" for character in value)

    @classmethod
    def _has_storage_prefix(cls, value: str) -> bool:
        return len(value) > 64 and value[64] == "-" and cls._valid_storage_key(value[:64])

    @staticmethod
    def _remove_backup(path: Path, counts: dict[str, int]) -> None:
        try:
            remove_managed_tree(path)
            counts["backups_removed"] += 1
        except OSError:
            counts["failures"] += 1
