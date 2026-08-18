"""Bounded, per-session serialized lifecycle around a compiled analysis graph."""

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from uuid import UUID

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

logger = logging.getLogger(__name__)


@dataclass
class AnalysisWorkflow:
    graph: object
    checkpointer: InMemorySaver
    max_sessions: int
    singleflight: object | None = None

    def __post_init__(self) -> None:
        self._threads: OrderedDict[str, None] = OrderedDict()
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._map_lock = RLock()

    async def ainvoke(self, session_id: UUID, request_id: str, question: str):
        started = time.perf_counter()
        thread_id = str(session_id)
        session_lock = self._get_lock(thread_id)
        try:
            async with session_lock:
                evicted = self._touch_and_collect_evictions(thread_id)
                for old_thread in evicted:
                    self.checkpointer.delete_thread(old_thread)
                result = await self.graph.ainvoke(
                    {
                        "session_id": thread_id,
                        "request_id": request_id,
                        "question": question,
                        "messages": [HumanMessage(content=question, id=f"{request_id}-user")],
                        "specialist_results": [],
                        "notices": [],
                    },
                    config={"configurable": {"thread_id": thread_id}, "max_concurrency": 1},
                    durability="exit",
                )
        finally:
            if self.singleflight is not None:
                self.singleflight.release_request(request_id)
        self._prune_unlocked()
        logger.info(
            "analysis_complete request_id=%s repository_id=%s commit=%s duration_seconds=%.3f",
            request_id,
            result.get("repository_id", "unknown"),
            str(result.get("commit_sha", ""))[:12],
            time.perf_counter() - started,
        )
        return result

    async def clear(self, session_id: UUID) -> None:
        thread_id = str(session_id)
        session_lock = self._get_lock(thread_id)
        async with session_lock:
            self.checkpointer.delete_thread(thread_id)
        with self._map_lock:
            self._threads.pop(thread_id, None)
            if self._session_locks.get(thread_id) is session_lock and not session_lock.locked():
                self._session_locks.pop(thread_id, None)

    def _get_lock(self, thread_id: str) -> asyncio.Lock:
        with self._map_lock:
            return self._session_locks.setdefault(thread_id, asyncio.Lock())

    def _touch_and_collect_evictions(self, thread_id: str) -> list[str]:
        with self._map_lock:
            self._threads.pop(thread_id, None)
            self._threads[thread_id] = None
            evicted: list[str] = []
            for candidate in list(self._threads):
                if len(self._threads) <= self.max_sessions:
                    break
                lock = self._session_locks.get(candidate)
                if candidate != thread_id and (lock is None or not lock.locked()):
                    self._threads.pop(candidate, None)
                    self._session_locks.pop(candidate, None)
                    evicted.append(candidate)
            return evicted

    def _prune_unlocked(self) -> None:
        with self._map_lock:
            tracked = set(self._threads)
            for thread_id, lock in list(self._session_locks.items()):
                if thread_id not in tracked and not lock.locked():
                    self._session_locks.pop(thread_id, None)
