"""Bounded zero-blocking asyncio queues for the real-time pipeline.

Topics decouple producers (perception, barge-in) from consumers without ever awaiting on the
audio path: when a queue is full the oldest item is dropped, so a slow consumer can never add
latency or backpressure to VAD/ASR. Epoch filtering discards packets from a cancelled turn.
"""

from __future__ import annotations

import asyncio
from typing import Any


class AsyncEventBus:
    """Topic queues with drop-oldest publishing and stale-epoch purging."""

    # Topics used by the running pipeline. Any other topic is created on demand by get_queue().
    STANDARD_TOPICS = (
        "audio_out",
        "barge_in",
        "speaker_id",
    )

    def __init__(self, default_maxsize: int = 128) -> None:
        self._default_maxsize = max(1, int(default_maxsize))
        self._queues: dict[str, asyncio.Queue[Any]] = {
            topic: asyncio.Queue(maxsize=self._default_maxsize)
            for topic in self.STANDARD_TOPICS
        }
        self._closed = False

    def get_queue(self, topic: str, maxsize: int | None = None) -> asyncio.Queue[Any]:
        """Return the queue for a topic, creating it on first use."""
        if topic not in self._queues:
            self._queues[topic] = asyncio.Queue(maxsize=maxsize or self._default_maxsize)
        return self._queues[topic]

    def publish_nowait(self, topic: str, event: Any) -> bool:
        """Publish without blocking; returns False only when the bus is closed."""
        if self._closed:
            return False

        q = self.get_queue(topic)
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(event)
            return True
        except asyncio.QueueFull:
            return False

    def purge_stale_epoch(
        self, active_epoch: int, topics: tuple[str, ...] = ("audio_out",)
    ) -> int:
        """Drop queued items whose `.epoch` differs from active_epoch."""
        dropped = 0
        for topic in topics:
            if topic in self._queues:
                dropped += self._filter_queue(self._queues[topic], active_epoch)
        return dropped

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
        """Reject new publishes and drain every queue."""
        self._closed = True
        for q in self._queues.values():
            while True:
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
