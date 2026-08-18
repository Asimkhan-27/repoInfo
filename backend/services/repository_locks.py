"""Per-repository non-blocking operation locks."""

from threading import Lock, RLock


class RepositoryOperationLocks:
    """Prevent concurrent clone/reclone operations for one storage key."""

    def __init__(self) -> None:
        self._locks: dict[str, Lock] = {}
        self._guard = RLock()

    def acquire(self, storage_key: str) -> bool:
        with self._guard:
            lock = self._locks.setdefault(storage_key, Lock())
        return lock.acquire(blocking=False)

    def release(self, storage_key: str) -> None:
        with self._guard:
            lock = self._locks.get(storage_key)
        if lock is not None and lock.locked():
            lock.release()
