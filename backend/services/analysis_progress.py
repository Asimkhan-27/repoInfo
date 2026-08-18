"""Request-scoped safe progress events for analysis streaming."""

import asyncio
from dataclasses import dataclass
from threading import RLock


@dataclass(frozen=True)
class ProgressEvent:
    event: str
    data: dict[str, object]


class AnalysisProgressBroker:
    ALLOWED = {
        "cache_check",
        "cache_hit",
        "routing",
        "retrieval",
        "specialists_started",
        "specialist_completed",
        "specialist_failed",
        "synthesis",
        "citation_validation",
    }

    def __init__(self) -> None:
        self._queues: dict[str, asyncio.Queue[ProgressEvent]] = {}
        self._lock = RLock()

    def register(self, request_id: str) -> asyncio.Queue[ProgressEvent]:
        queue: asyncio.Queue[ProgressEvent] = asyncio.Queue()
        with self._lock:
            self._queues[request_id] = queue
        return queue

    def unregister(self, request_id: str) -> None:
        with self._lock:
            self._queues.pop(request_id, None)

    def emit(self, request_id: str, event: str, **data: object) -> None:
        if event not in self.ALLOWED:
            return
        safe = {
            key: value
            for key, value in data.items()
            if key in {"agent_id", "count", "cache_status", "waited"}
            and isinstance(value, (str, int, float, bool))
        }
        with self._lock:
            queue = self._queues.get(request_id)
        if queue is not None:
            queue.put_nowait(ProgressEvent(event, safe))
