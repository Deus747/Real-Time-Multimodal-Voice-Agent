"""Decoupled zero-blocking asyncio event bus and named stage queues."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any


class AsyncEventBus:
    """Decoupled async event bus with bounded non-blocking queues and pub/sub topics."""

    STANDARD_TOPICS = (
        "audio_in",
        "video_in",
        "vad",
        "speaker_id",
        "turn_commit",
        "face_state",
        "keyframe",
        "inference_out",
        "audio_out",
        "control",
        "barge_in",
        "telemetry",
    )

    def __init__(self, default_maxsize: int = 128) -> None:
        self._default_maxsize = max(1, int(default_maxsize))
        self._queues: dict[str, asyncio.Queue[Any]] = {
            topic: asyncio.Queue(maxsize=self._default_maxsize)
            for topic in self.STANDARD_TOPICS
        }
        self._subscribers: dict[str, set[asyncio.Queue[Any]]] = defaultdict(set)
        self._closed = False

    # Convenience properties matching Plan.md architecture
    @property
    def audio_in_q(self) -> asyncio.Queue[Any]:
        return self.get_queue("audio_in")

    @property
    def video_in_q(self) -> asyncio.Queue[Any]:
        return self.get_queue("video_in")

    @property
    def control_q(self) -> asyncio.Queue[Any]:
        return self.get_queue("control")

    @property
    def audio_out_q(self) -> asyncio.Queue[Any]:
        return self.get_queue("audio_out")

    @property
    def telemetry_q(self) -> asyncio.Queue[Any]:
        return self.get_queue("telemetry")

    def get_queue(self, topic: str, maxsize: int | None = None) -> asyncio.Queue[Any]:
        if topic not in self._queues:
            self._queues[topic] = asyncio.Queue(maxsize=maxsize or self._default_maxsize)
        return self._queues[topic]

    def publish_nowait(self, topic: str, event: Any, *, drop_oldest: bool = True) -> bool:
        """Publish to topic queue and all subscribers without ever blocking."""
        if self._closed:
            return False

        q = self.get_queue(topic)
        delivered = self._put_nowait(q, event, drop_oldest=drop_oldest)
        for sub_q in list(self._subscribers.get(topic, ())):
            self._put_nowait(sub_q, event, drop_oldest=drop_oldest)
        return delivered

    async def publish(self, topic: str, event: Any, *, drop_oldest: bool = True) -> bool:
        """Async publish wrapper preserving zero-blocking semantics for real-time paths."""
        return self.publish_nowait(topic, event, drop_oldest=drop_oldest)

    @staticmethod
    def _put_nowait(q: asyncio.Queue[Any], item: Any, *, drop_oldest: bool) -> bool:
        if q.full():
            if not drop_oldest:
                return False
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(item)
            return True
        except asyncio.QueueFull:
            return False

    @asynccontextmanager
    async def subscribe(self, topic: str, maxsize: int | None = None) -> AsyncIterator[asyncio.Queue[Any]]:
        sub_q: asyncio.Queue[Any] = asyncio.Queue(maxsize=maxsize or self._default_maxsize)
        self._subscribers[topic].add(sub_q)
        try:
            yield sub_q
        finally:
            self._subscribers[topic].discard(sub_q)

    def drain(self, topic: str) -> int:
        """Drain all pending items from a topic queue and its subscribers."""
        drained = 0
        if topic in self._queues:
            drained += self._drain_queue(self._queues[topic])
        for sub_q in list(self._subscribers.get(topic, ())):
            drained += self._drain_queue(sub_q)
        return drained

    def purge_stale_epoch(self, active_epoch: int, topics: tuple[str, ...] = ("audio_out", "inference_out")) -> int:
        """Drop queued items whose `.epoch` differs from active_epoch."""
        dropped = 0
        for topic in topics:
            if topic in self._queues:
                dropped += self._filter_queue(self._queues[topic], active_epoch)
            for sub_q in list(self._subscribers.get(topic, ())):
                dropped += self._filter_queue(sub_q, active_epoch)
        return dropped

    @staticmethod
    def _drain_queue(q: asyncio.Queue[Any]) -> int:
        count = 0
        while True:
            try:
                q.get_nowait()
                count += 1
            except asyncio.QueueEmpty:
                break
        return count

    @staticmethod
    def _filter_queue(q: asyncio.Queue[Any], active_epoch: int) -> int:
        kept: list[Any] = []
        dropped = 0
        while True:
            try:
                item = q.get_nowait()
            except asyncio.QueueEmpty:
                break
            item_epoch = getattr(item, "epoch", None)
            if item_epoch is not None and item_epoch != active_epoch:
                dropped += 1
            else:
                kept.append(item)
        for item in kept:
            try:
                q.put_nowait(item)
            except asyncio.QueueFull:
                dropped += 1
        return dropped

    def close(self) -> None:
        self._closed = True
        for topic in list(self._queues.keys()):
            self.drain(topic)
        self._subscribers.clear()
