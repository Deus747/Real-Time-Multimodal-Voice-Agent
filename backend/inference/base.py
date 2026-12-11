"""Abstract pluggable inference engine protocol and shared streaming helpers."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import wave
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.config import MODELS_DIR, ensure_local_model_env

ensure_local_model_env()

OUTPUT_SAMPLE_RATE = 24000
INPUT_SAMPLE_RATE = 16000
BYTES_PER_SAMPLE_INT16 = 2


@dataclass(slots=True)
class InferenceRequest:
    """Normalized multimodal turn input passed to any pluggable InferenceEngine."""

    epoch: int
    user_audio_pcm16: bytes = b""
    user_transcript: str = ""
    keyframes_jpeg: list[bytes] = field(default_factory=list)
    face_state_summary: str = ""
    speaker_state_summary: str = ""
    conversation_history: list[dict[str, Any]] = field(default_factory=list)
    system_prompt: str = (
        "You are a fast, helpful, real-time multimodal voice assistant. "
        "Keep responses concise, natural for spoken audio, and grounded in live visual cues."
    )
    sample_rate: int = INPUT_SAMPLE_RATE
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AudioOutputChunk:
    """Single 24kHz PCM16 audio + aligned text delta chunk emitted by an InferenceEngine."""

    epoch: int
    pcm24k_bytes: bytes = b""
    text_delta: str = ""
    start_ms: float = 0.0
    end_ms: float = 0.0
    is_final: bool = False


def pcm16_duration_ms(pcm_bytes: bytes, sample_rate: int = OUTPUT_SAMPLE_RATE) -> float:
    """Compute exact duration in milliseconds for mono Int16 PCM bytes."""
    if not pcm_bytes or sample_rate <= 0:
        return 0.0
    num_samples = len(pcm_bytes) // BYTES_PER_SAMPLE_INT16
    return (num_samples / float(sample_rate)) * 1000.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    """Convert mono float32 waveform in [-1, 1] to little-endian Int16 PCM bytes."""
    if samples.size == 0:
        return b""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def resample_linear_pcm16(
    pcm_bytes: bytes,
    src_rate: int,
    dst_rate: int = OUTPUT_SAMPLE_RATE,
) -> bytes:
    """Fast linear resampler for mono Int16 PCM bytes when endpoint rate differs from 24kHz."""
    if not pcm_bytes or src_rate <= 0 or src_rate == dst_rate:
        return pcm_bytes
    src = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32)
    if src.size <= 1:
        return pcm_bytes
    dst_len = max(1, int(round(src.size * (dst_rate / float(src_rate)))))
    x_src = np.linspace(0.0, 1.0, num=src.size, endpoint=False)
    x_dst = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    resampled = np.interp(x_dst, x_src, src)
    return np.clip(np.round(resampled), -32768, 32767).astype("<i2").tobytes()


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = INPUT_SAMPLE_RATE) -> bytes:
    """Wrap raw mono Int16 PCM bytes in a standard RIFF/WAV header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(BYTES_PER_SAMPLE_INT16)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def build_multimodal_messages(
    request: InferenceRequest,
    *,
    scene_note: str = "",
    include_images: bool = True,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal chat messages from an InferenceRequest."""
    system_parts = [request.system_prompt.strip()] if request.system_prompt else []
    if request.face_state_summary:
        system_parts.append(f"Live face/gaze state: {request.face_state_summary}")
    if request.speaker_state_summary:
        system_parts.append(f"Speaker continuity: {request.speaker_state_summary}")
    if scene_note:
        system_parts.append(f"[SCENE] {scene_note}")

    messages: list[dict[str, Any]] = []
    if system_parts:
        messages.append({"role": "system", "content": "\n".join(system_parts)})

    for turn in request.conversation_history:
        role = str(turn.get("role", "user"))
        content = turn.get("content", "")
        if content:
            messages.append({"role": role, "content": str(content)})

    user_text = request.user_transcript.strip()
    if not user_text:
        user_text = "Respond naturally to the user's spoken turn and live camera view."

    if include_images and request.keyframes_jpeg:
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for frame_jpeg in request.keyframes_jpeg:
            if not frame_jpeg:
                continue
            b64 = base64.b64encode(frame_jpeg).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        messages.append({"role": "user", "content": parts})
    else:
        messages.append({"role": "user", "content": user_text})
    return messages


def slice_pcm_into_chunks(
    epoch: int,
    pcm24k_bytes: bytes,
    text: str,
    *,
    start_offset_ms: float = 0.0,
    chunk_duration_ms: int = 40,
    mark_final: bool = True,
) -> list[AudioOutputChunk]:
    """Slice 24kHz Int16 PCM into fixed-duration chunks with aligned text deltas."""
    bytes_per_chunk = max(
        BYTES_PER_SAMPLE_INT16,
        int((OUTPUT_SAMPLE_RATE * chunk_duration_ms) / 1000) * BYTES_PER_SAMPLE_INT16,
    )
    if not pcm24k_bytes:
        return [
            AudioOutputChunk(
                epoch=epoch,
                pcm24k_bytes=b"",
                text_delta=text,
                start_ms=start_offset_ms,
                end_ms=start_offset_ms,
                is_final=mark_final,
            )
        ]

    raw_slices = [
        pcm24k_bytes[i : i + bytes_per_chunk]
        for i in range(0, len(pcm24k_bytes), bytes_per_chunk)
    ]
    n = len(raw_slices)
    words = text.split(" ") if text else []
    chunks: list[AudioOutputChunk] = []
    cursor_ms = float(start_offset_ms)

    for idx, sl in enumerate(raw_slices):
        dur_ms = pcm16_duration_ms(sl, OUTPUT_SAMPLE_RATE)
        text_delta = ""
        if words:
            lo = (idx * len(words)) // n
            hi = ((idx + 1) * len(words)) // n
            seg = " ".join(words[lo:hi])
            if seg:
                text_delta = seg + (" " if idx < n - 1 and hi < len(words) else "")
        end_ms = cursor_ms + dur_ms
        chunks.append(
            AudioOutputChunk(
                epoch=epoch,
                pcm24k_bytes=sl,
                text_delta=text_delta,
                start_ms=round(cursor_ms, 3),
                end_ms=round(end_ms, 3),
                is_final=bool(mark_final and idx == n - 1),
            )
        )
        cursor_ms = end_ms
    return chunks


class InferenceEngine(ABC):
    """Abstract base class for pluggable real-time multimodal inference engines."""

    name: str = "base"

    def __init__(self) -> None:
        ensure_local_model_env()
        self._cancelled_epochs: set[int] = set()
        self._cancel_events: dict[int, asyncio.Event] = {}
        self._active_abort_callbacks: dict[int, list[Any]] = {}

    def _ensure_epoch_state(self, epoch: int) -> asyncio.Event:
        self._cancelled_epochs.discard(epoch)
        ev = asyncio.Event()
        self._cancel_events[epoch] = ev
        self._active_abort_callbacks.setdefault(epoch, [])
        return ev

    def _register_abort(self, epoch: int, cb: Any) -> None:
        self._active_abort_callbacks.setdefault(epoch, []).append(cb)

    def _clear_epoch_state(self, epoch: int) -> None:
        self._cancel_events.pop(epoch, None)
        self._active_abort_callbacks.pop(epoch, None)

    def is_epoch_cancelled(self, epoch: int) -> bool:
        ev = self._cancel_events.get(epoch)
        return epoch in self._cancelled_epochs or (ev is not None and ev.is_set())

    @abstractmethod
    async def warmup(self) -> None:
        """Preload weights or probe local inference server before first turn."""

    @abstractmethod
    def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        """Stream 24kHz AudioOutputChunk items for the given request.

        Implementations MUST be immediately cancellable via asyncio.CancelledError
        or cancel(epoch) with <10ms teardown.
        """

    async def cancel(self, epoch: int) -> None:
        """Immediately abort any in-flight generation for the specified epoch."""
        self._cancelled_epochs.add(epoch)
        ev = self._cancel_events.get(epoch)
        if ev is not None:
            ev.set()
        for cb in self._active_abort_callbacks.pop(epoch, []):
            try:
                res = cb()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        """Return engine readiness, active endpoint, and local cache info."""

    async def close(self) -> None:
        """Release underlying HTTP/WebSocket clients."""
        for epoch in list(self._active_abort_callbacks.keys()):
            await self.cancel(epoch)

    @staticmethod
    def local_env_summary() -> dict[str, str]:
        return {
            "MODELS_DIR": os.environ.get("MODELS_DIR", str(MODELS_DIR)),
            "HF_HOME": os.environ.get("HF_HOME", str(MODELS_DIR / "hf_cache")),
        }
