"""Repository inspection coordination over storage and metadata services."""

from backend.schemas.repositories import InspectionState, PreparationAction
from backend.services.git_repositories import DirtyRepositoryError, RepositoryGitError
from backend.services.repository_metadata import RepositoryMetadataStore, RepositoryRecord
from backend.services.repository_storage import RepositoryStorage


class RepositoryInspector:
    """Inspect persistent metadata and validate ready local clones."""

    def __init__(self, metadata, storage, git_service) -> None:
        self.metadata: RepositoryMetadataStore = metadata
        self.storage: RepositoryStorage = storage
        self.git_service = git_service

    def inspect(self, canonical_url: str) -> tuple[InspectionState, RepositoryRecord | None, bool]:
        record = self.metadata.get_by_url(canonical_url)
        if record is None:
            return InspectionState.NOT_CLONED, None, False
        working_tree = self.storage.working_tree(record.storage_key)
        if record.state == "ready" and working_tree.exists():
            try:
                self.git_service.validate(working_tree)
                return InspectionState.READY_EXISTING, record, True
            except DirtyRepositoryError as exc:
                self.metadata.update_safe_error(record.id, str(exc))
                return InspectionState.INCOMPLETE, self.metadata.get_by_id(record.id), False
            except RepositoryGitError:
                self.metadata.update_safe_error(
                    record.id, "The local repository is incomplete. Reclone or prepare it again."
                )
                return InspectionState.INCOMPLETE, self.metadata.get_by_id(record.id), False
        if record.state == "ready":
            self.metadata.update_safe_error(
                record.id, "The local repository is missing. Reclone or prepare it again."
            )
            return InspectionState.INCOMPLETE, self.metadata.get_by_id(record.id), False
        if record.state == "error":
            return InspectionState.ERROR, record, False
        return InspectionState.INCOMPLETE, record, False

    @staticmethod
    def allowed_actions(state: InspectionState) -> list[PreparationAction]:
        if state is InspectionState.NOT_CLONED:
            return [PreparationAction.CLONE]
        if state is InspectionState.READY_EXISTING:
            return [PreparationAction.USE_EXISTING, PreparationAction.RECLONE]
        return [PreparationAction.RECLONE]
