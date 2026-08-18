"""Single-process anonymous in-memory session bindings."""

from threading import RLock
from uuid import UUID


class SessionConflictError(Exception):
    """Raised when a session is already bound to another repository."""


class SessionService:
    """Maintain transient session-to-repository bindings."""

    def __init__(self) -> None:
        self._bindings: dict[UUID, int | None] = {}
        self._lock = RLock()

    def ensure(self, session_id: UUID) -> None:
        with self._lock:
            self._bindings.setdefault(session_id, None)

    def bind(self, session_id: UUID, repository_id: int) -> None:
        with self._lock:
            current = self._bindings.setdefault(session_id, None)
            if current is not None and current != repository_id:
                raise SessionConflictError("Session is already bound to another repository.")
            self._bindings[session_id] = repository_id

    def get_binding(self, session_id: UUID) -> int | None:
        with self._lock:
            return self._bindings.get(session_id)

    def contains(self, session_id: UUID) -> bool:
        with self._lock:
            return session_id in self._bindings

    def clear(self, session_id: UUID) -> None:
        with self._lock:
            self._bindings.pop(session_id, None)
