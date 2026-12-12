"""Deterministic stand-ins for the GPU reply engine, used by session and server tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import numpy as np

from backend.inference.base import (
    OUTPUT_SAMPLE_RATE,
    AudioOutputChunk,
    InferenceEngine,
    InferenceRequest,
    float32_to_pcm16_bytes,
    slice_pcm_into_chunks,
)

MS_PER_WORD = 120.0


def tone_pcm24k(duration_ms: float, freq_hz: float = 220.0) -> bytes:
    """Audible sine tone as 24 kHz PCM16 (stands in for synthesized speech)."""
    t = np.arange(int(OUTPUT_SAMPLE_RATE * duration_ms / 1000.0), dtype=np.float32) / OUTPUT_SAMPLE_RATE
    return float32_to_pcm16_bytes(0.3 * np.sin(2.0 * np.pi * freq_hz * t))


class ScriptedEngine(InferenceEngine):
    """Replies "I heard you say: <transcript>. ..." as tone audio, paced like a real stream.

    `first_chunk_delay_ms` emulates generation latency and `inter_chunk_delay_ms` keeps the
    stream long enough for barge-in tests to interrupt it mid-reply.
    """

    name = "scripted"

    def __init__(self, *, first_chunk_delay_ms: float = 10.0, inter_chunk_delay_ms: float = 5.0) -> None:
        super().__init__()
        self.first_chunk_delay_ms = first_chunk_delay_ms
        self.inter_chunk_delay_ms = inter_chunk_delay_ms
        self.turn_timings: dict[int, dict[str, float]] = {}

    async def warmup(self) -> None:
        return None

    async def health(self) -> dict[str, Any]:
        return {"engine": self.name, "status": "ready"}

    async def _stream_text(self, epoch: int, text: str) -> AsyncIterator[AudioOutputChunk]:
        cancel_event = self._ensure_epoch_state(epoch)
        try:
            await asyncio.sleep(self.first_chunk_delay_ms / 1000.0)
            pcm = tone_pcm24k(MS_PER_WORD * max(1, len(text.split())))
            for chunk in slice_pcm_into_chunks(epoch, pcm, text, chunk_duration_ms=20):
                if cancel_event.is_set():
                    return
                yield chunk
                await asyncio.sleep(self.inter_chunk_delay_ms / 1000.0)
        finally:
            self._clear_epoch_state(epoch)

    def synthesize_greeting(self, text: str, epoch: int = 0) -> AsyncIterator[AudioOutputChunk]:
        return self._stream_text(epoch, text)

    def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        self.turn_timings[request.epoch] = {"first_clause_ms": self.first_chunk_delay_ms}
        reply = f"I heard you say: {request.user_transcript.strip()}. Everything is running locally."
        return self._stream_text(request.epoch, reply)
