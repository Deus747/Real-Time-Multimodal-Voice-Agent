"""Deterministic audio, video, and inference fixtures for benchmarks (Kokoro speech, synthetic scenes, scripted engine)."""

from __future__ import annotations

import asyncio
import io
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from backend.config import MODELS_DIR
from backend.inference.base import (
    AudioOutputChunk,
    InferenceEngine,
    InferenceRequest,
    float32_to_pcm16_bytes,
    resample_pcm16_hq,
    slice_pcm_into_chunks,
)


@dataclass(slots=True)
class SpeakerClipSet:
    """16kHz PCM16 speech clips from two distinct speakers for VAD/SpeakerID/EOU tests."""

    speaker_a_enroll: bytes
    speaker_a_test: bytes
    speaker_b_test: bytes
    silence_500ms: bytes
    source: str


def generate_silence_pcm16(duration_ms: int, sample_rate: int = 16000) -> bytes:
    """Return mono Int16 silence bytes of exact duration."""
    n = max(1, int(round(sample_rate * (duration_ms / 1000.0))))
    return np.zeros(n, dtype="<i2").tobytes()


def _synthetic_voice_16k(text: str, f0_hz: float) -> bytes:
    """Fallback deterministic harmonic speech-like 16kHz PCM16 signal."""
    dur_s = max(1.2, 0.18 * len(text.split()))
    n = int(16000 * dur_s)
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    f0 = f0_hz + 15.0 * np.sin(2.0 * np.pi * 2.1 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / 16000.0
    sig = (
        0.50 * np.sin(phase)
        + 0.28 * np.sin(2.0 * phase)
        + 0.14 * np.sin(3.0 * phase)
    ) * (0.4 + 0.6 * np.abs(np.sin(np.pi * 3.8 * t)))
    return float32_to_pcm16_bytes(0.45 * sig)


def generate_speaker_clips() -> SpeakerClipSet:
    """Generate 16kHz speech clips using local Kokoro TTS (two distinct voices) or fallback."""
    model_path = MODELS_DIR / "tts" / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "tts" / "voices-v1.0.bin"
    silence = generate_silence_pcm16(500, 16000)

    if model_path.is_file() and voices_path.is_file():
        try:
            from kokoro_onnx import Kokoro

            kokoro = Kokoro(str(model_path), str(voices_path))

            def _synth16k(text: str, voice: str) -> bytes:
                samples, sr = kokoro.create(text, voice=voice, speed=1.0, lang="en-us")
                pcm = float32_to_pcm16_bytes(np.asarray(samples, dtype=np.float32))
                return resample_pcm16_hq(pcm, int(sr), 16000)

            return SpeakerClipSet(
                speaker_a_enroll=_synth16k(
                    "Hello assistant, I am testing real-time voice continuity on my workstation right now.",
                    "af_heart",
                ),
                speaker_a_test=_synth16k(
                    "Can you tell me what object I am holding in front of the webcam right now please?",
                    "af_heart",
                ),
                speaker_b_test=_synth16k(
                    "Excuse me, someone else in the room is talking in the background right now.",
                    "am_michael",
                ),
                silence_500ms=silence,
                source="kokoro_onnx",
            )
        except Exception:
            pass

    return SpeakerClipSet(
        speaker_a_enroll=_synthetic_voice_16k("hello assistant testing continuity", f0_hz=185.0),
        speaker_a_test=_synthetic_voice_16k("what object am i holding now", f0_hz=188.0),
        speaker_b_test=_synthetic_voice_16k("someone else talking background", f0_hz=105.0),
        silence_500ms=silence,
        source="synthetic_harmonic",
    )


def generate_static_webcam_frames(
    n_frames: int = 30,
    width: int = 640,
    height: int = 480,
) -> list[np.ndarray]:
    """Generate a static webcam stream with subtle realistic sensor jitter."""
    rng = np.random.default_rng(42)
    base = np.full((height, width, 3), 42, dtype=np.uint8)
    cv2.rectangle(base, (120, 80), (520, 400), (85, 130, 190), -1)
    cv2.circle(base, (320, 220), 65, (210, 190, 165), -1)

    frames: list[np.ndarray] = []
    for _ in range(n_frames):
        noise = rng.integers(-2, 3, size=base.shape, dtype=np.int16)
        noisy = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        frames.append(noisy)
    return frames


def generate_scene_change_sequence(
    n_static_per_scene: int = 10,
    width: int = 640,
    height: int = 480,
) -> tuple[list[np.ndarray], list[int]]:
    """Generate 4 distinct visual scenes separated by static runs; returns (frames, change_indices)."""
    rng = np.random.default_rng(7)
    scenes: list[np.ndarray] = []

    # Scene 0: Blue backdrop + centered circle
    s0 = np.full((height, width, 3), (60, 35, 25), dtype=np.uint8)
    cv2.circle(s0, (320, 240), 80, (220, 180, 90), -1)
    scenes.append(s0)

    # Scene 1: Bright red card on left
    s1 = np.full((height, width, 3), (35, 35, 45), dtype=np.uint8)
    cv2.rectangle(s1, (60, 90), (300, 390), (40, 40, 235), -1)
    cv2.putText(s1, "CARD", (110, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    scenes.append(s1)

    # Scene 2: Green mug/box on right
    s2 = np.full((height, width, 3), (220, 220, 210), dtype=np.uint8)
    cv2.rectangle(s2, (360, 120), (580, 380), (50, 185, 60), -1)
    cv2.circle(s2, (160, 200), 50, (30, 30, 30), -1)
    scenes.append(s2)

    # Scene 3: Checkerboard pattern
    s3 = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(0, height, 60):
        for x in range(0, width, 60):
            if ((x // 60) + (y // 60)) % 2 == 0:
                s3[y : y + 60, x : x + 60] = (235, 235, 235)
    scenes.append(s3)

    frames: list[np.ndarray] = []
    change_indices: list[int] = []
    for scene_idx, base in enumerate(scenes):
        change_indices.append(len(frames))
        for _ in range(n_static_per_scene):
            noise = rng.integers(-1, 2, size=base.shape, dtype=np.int16)
            frames.append(np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    return frames, change_indices


def make_sample_jpeg(rgb: tuple[int, int, int] = (200, 45, 45), size: int = 384) -> bytes:
    """Create a solid-color 384x384 JPEG image for VLM latency benchmarks."""
    img = Image.new("RGB", (size, size), rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def scripted_pcm24k(duration_ms: int = 6000) -> bytes:
    """Deterministic 24 kHz PCM16 pattern: 400 ms of 440 Hz tone, 200 ms of silence, repeated."""
    n = int(24000 * (duration_ms / 1000.0))
    t = np.arange(n, dtype=np.float32) / 24000.0
    gate = ((t % 0.6) < 0.4).astype(np.float32)
    return float32_to_pcm16_bytes(0.2 * np.sin(2.0 * np.pi * 440.0 * t) * gate)


class ScriptedEngine(InferenceEngine):
    """Deterministic streaming engine for barge-in and streaming benchmarks.

    Emits fixed-duration 24 kHz PCM16 chunks from `scripted_pcm24k` with configurable
    first-chunk and inter-chunk delays. It honors `cancel(epoch)` between chunks (waking
    early from its delay) and never loads a model or runs TTS.
    """

    name = "scripted"

    def __init__(
        self,
        *,
        chunk_duration_ms: int = 20,
        first_chunk_delay_ms: float = 0.0,
        inter_chunk_delay_ms: float = 0.0,
        duration_ms: int = 6000,
        text: str = "This is a deterministic scripted benchmark reply.",
    ) -> None:
        super().__init__()
        self.chunk_duration_ms = int(chunk_duration_ms)
        self.first_chunk_delay_s = max(0.0, first_chunk_delay_ms / 1000.0)
        self.inter_chunk_delay_s = max(0.0, inter_chunk_delay_ms / 1000.0)
        self.duration_ms = int(duration_ms)
        self.text = text
        self._pcm24k = scripted_pcm24k(self.duration_ms)

    async def _delay_or_cancel(self, epoch: int, delay_s: float) -> bool:
        """Sleep for `delay_s` unless `cancel(epoch)` fires first; True means cancelled."""
        if delay_s <= 0.0:
            return self.is_epoch_cancelled(epoch)
        event = self._cancel_events.get(epoch)
        if event is None:
            await asyncio.sleep(delay_s)
        else:
            try:
                await asyncio.wait_for(event.wait(), timeout=delay_s)
            except asyncio.TimeoutError:
                pass
        return self.is_epoch_cancelled(epoch)

    async def warmup(self) -> None:
        return None

    async def health(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "ready": True,
            "chunk_duration_ms": self.chunk_duration_ms,
            "duration_ms": self.duration_ms,
        }

    async def synthesize_greeting(self, text: str, epoch: int = 0) -> AsyncIterator[AudioOutputChunk]:
        async for chunk in self.stream_response(InferenceRequest(epoch=epoch, user_transcript=text)):
            yield chunk

    async def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        self._ensure_epoch_state(request.epoch)
        try:
            if await self._delay_or_cancel(request.epoch, self.first_chunk_delay_s):
                return
            for chunk in slice_pcm_into_chunks(
                request.epoch,
                self._pcm24k,
                self.text,
                chunk_duration_ms=self.chunk_duration_ms,
            ):
                if self.is_epoch_cancelled(request.epoch):
                    return
                yield chunk
                if await self._delay_or_cancel(request.epoch, self.inter_chunk_delay_s):
                    return
        finally:
            self._clear_epoch_state(request.epoch)
