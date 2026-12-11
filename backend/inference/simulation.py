"""Deterministic offline simulation inference engine with optional local Kokoro TTS."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import resolve_repo_path
from backend.inference.base import (
    OUTPUT_SAMPLE_RATE,
    AudioOutputChunk,
    ClauseSplitter,
    InferenceEngine,
    InferenceRequest,
    KokoroONNXSynthesizer,
    PiperONNXSynthesizer,
    float32_to_pcm16_bytes,
    prepare_utterance_pcm24k,
    resample_pcm16_hq,
    slice_pcm_into_chunks,
)


async def _cancellable_sleep(seconds: float, cancel_event: asyncio.Event) -> bool:
    """Sleep up to `seconds`, waking immediately (<1ms) if `cancel_event` is set.

    Returns True if sleep completed normally, False if cancelled.
    """
    if cancel_event.is_set():
        return False
    if seconds <= 0.0:
        await asyncio.sleep(0)
        return not cancel_event.is_set()
    try:
        await asyncio.wait_for(cancel_event.wait(), timeout=seconds)
        return False
    except TimeoutError:
        return not cancel_event.is_set()


def synthesize_formant_speech_pcm24k(
    text: str,
    *,
    sample_rate: int = OUTPUT_SAMPLE_RATE,
) -> bytes:
    """Generate deterministic 24kHz Int16 PCM speech-like formant audio for `text`.

    Uses a deterministic F0 pitch contour + F1/F2 vowel formants + syllabic envelope
    so offline simulation produces real playable audio with zero external dependencies.
    """
    words = [w for w in text.strip().split() if w]
    duration_s = max(0.32, min(4.5, 0.14 * max(1, len(words))))
    num_samples = int(round(duration_s * sample_rate))
    t = np.linspace(0.0, duration_s, num=num_samples, endpoint=False, dtype=np.float32)

    digest = hashlib.sha256(text.encode("utf-8")).digest()
    base_f0 = 135.0 + (digest[0] % 45)  # 135-180 Hz natural fundamental
    f0 = base_f0 + 18.0 * np.sin(2.0 * np.pi * 1.6 * t) - 12.0 * (t / duration_s)

    phase = 2.0 * np.pi * np.cumsum(f0) / float(sample_rate)
    # Harmonics + vowel-like formant modulation
    f1_freq = 480.0 + 140.0 * np.sin(2.0 * np.pi * 2.3 * t)
    f2_freq = 1450.0 + 320.0 * np.cos(2.0 * np.pi * 1.9 * t)
    carrier = (
        0.50 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.15 * np.sin(2.0 * np.pi * f1_freq * t)
        + 0.10 * np.sin(2.0 * np.pi * f2_freq * t)
    )

    # Syllabic cadence (~4.2 syllables/sec) + soft attack/release
    syllable_hz = max(3.0, min(6.0, len(words) / duration_s * 1.4))
    syllables = 0.35 + 0.65 * np.maximum(0.0, np.sin(np.pi * syllable_hz * t)) ** 2
    fade_samples = min(num_samples // 4, int(0.025 * sample_rate))
    envelope = np.ones(num_samples, dtype=np.float32)
    if fade_samples > 1:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        envelope[:fade_samples] = ramp
        envelope[-fade_samples:] = ramp[::-1]

    waveform = 0.28 * carrier * syllables * envelope
    return float32_to_pcm16_bytes(waveform)


class SimulationEngine(InferenceEngine):
    """Deterministic zero-network inference engine with fast local Piper ONNX or Kokoro TTS."""

    name = "simulation"

    def __init__(
        self,
        *,
        simulated_ttfa_ms: float = 25.0,
        chunk_duration_ms: int = 20,
        inter_chunk_delay_ms: float = 8.0,
        tts_backend: str = "piper",
        piper_model_dir: str = "models/tts/piper/vits-piper-en_US-ryan-medium-int8",
        tts_model_path: str = "models/tts/kokoro-v1.0.onnx",
        tts_voices_path: str = "models/tts/voices-v1.0.bin",
        tts_voice: str = "am_michael",
        use_kokoro_if_available: bool = False,
    ) -> None:
        super().__init__()
        self.simulated_ttfa_ms = float(simulated_ttfa_ms)
        self.chunk_duration_ms = int(chunk_duration_ms)
        self.inter_chunk_delay_ms = float(inter_chunk_delay_ms)
        self.tts_backend = tts_backend.lower()
        self.piper = PiperONNXSynthesizer(piper_model_dir)
        self.tts_model_path: Path = resolve_repo_path(tts_model_path)
        self.tts_voices_path: Path = resolve_repo_path(tts_voices_path)
        self.tts_voice = tts_voice
        self.use_kokoro_if_available = bool(use_kokoro_if_available)
        self.kokoro = KokoroONNXSynthesizer(tts_model_path, tts_voices_path, voice=tts_voice)

        self._kokoro: Any = None
        self._warmed_up: bool = False

    async def warmup(self) -> None:
        """Load fast local Piper ONNX or GPU-accelerated Kokoro from models/tts/."""
        if self._warmed_up:
            return
        if (self.use_kokoro_if_available or self.tts_backend == "kokoro") and self.kokoro.is_available:
            if await asyncio.to_thread(self.kokoro.load):
                self._kokoro = self.kokoro._kokoro
        if self._kokoro is None and self.tts_backend in ("piper", "auto", "kokoro") and self.piper.is_available:
            await asyncio.to_thread(self.piper.load)
        self._warmed_up = True

    def build_contextual_reply(self, request: InferenceRequest) -> str:
        """Compose a deterministic response grounded in face, speaker, and keyframe cues."""
        transcript = request.user_transcript.strip()
        face = request.face_state_summary.lower()
        speaker = request.speaker_state_summary.lower()
        kf_count = len(request.keyframes_jpeg)

        visual_cues: list[str] = []
        if "user_away" in face:
            visual_cues.append("you appear stepped away from the camera")
        elif "looking_left" in face:
            visual_cues.append("you are looking to the left")
        elif "looking_right" in face:
            visual_cues.append("you are looking to the right")
        elif "looking_up" in face or "looking_down" in face:
            visual_cues.append("your gaze is angled away from the screen")
        elif "looking_at_camera" in face:
            visual_cues.append("you are looking directly at the camera")

        if "smiling" in face:
            visual_cues.append("you are smiling")

        if kf_count > 0:
            visual_cues.append(
                f"I captured {kf_count} salient visual keyframe{'s' if kf_count != 1 else ''}"
            )

        speaker_note = ""
        if "different_speaker" in speaker:
            speaker_note = "I also noticed a new speaker voice on the microphone. "

        visual_clause = f"Looking at your live feed, {', '.join(visual_cues)}. " if visual_cues else ""

        if transcript:
            lower = transcript.lower()
            if any(k in lower for k in ("see", "camera", "look", "frame", "visual", "gaze")):
                body = (
                    f"{visual_clause}{speaker_note}"
                    f"Regarding what you asked about '{transcript}', the scene buffer is active and responsive."
                )
            elif any(k in lower for k in ("interrupt", "stop", "hold on", "wait")):
                body = "Got it, I stopped immediately and I am listening to your new request."
            else:
                body = (
                    f"I heard you say: {transcript}. "
                    f"{visual_clause}{speaker_note}"
                    "Everything is running in low-latency local mode."
                )
        else:
            body = (
                f"{visual_clause}{speaker_note}"
                "I received your audio turn and I am ready whenever you want to continue."
            )
        return " ".join(body.split())

    async def _synthesize_pcm24k(self, text: str) -> bytes:
        if self.kokoro.is_loaded:
            try:
                pcm = await asyncio.to_thread(self.kokoro.synthesize_pcm24k, text, voice=self.tts_voice)
                if pcm:
                    return pcm
            except Exception:
                pass
        if self.tts_backend in ("piper", "auto", "kokoro") and self.piper.is_loaded:
            pcm = await asyncio.to_thread(self.piper.synthesize_pcm24k, text)
            if pcm:
                return pcm
        return prepare_utterance_pcm24k(
            synthesize_formant_speech_pcm24k(text, sample_rate=OUTPUT_SAMPLE_RATE)
        )

    async def synthesize_greeting(self, text: str, epoch: int = 0) -> AsyncIterator[AudioOutputChunk]:
        """Stream spoken opening greeting chunks for offline Simulation mode."""
        if not self._warmed_up:
            await self.warmup()
        cancel_event = self._ensure_epoch_state(epoch)
        try:
            pcm24k = await self._synthesize_pcm24k(text.strip())
            if cancel_event.is_set() or self.is_epoch_cancelled(epoch):
                return
            for ch in slice_pcm_into_chunks(
                epoch,
                pcm24k,
                text.strip(),
                start_offset_ms=0.0,
                chunk_duration_ms=self.chunk_duration_ms,
                mark_final=True,
            ):
                if cancel_event.is_set() or self.is_epoch_cancelled(epoch):
                    return
                yield ch
        finally:
            self._clear_epoch_state(epoch)

    async def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        if not self._warmed_up:
            await self.warmup()

        cancel_event = self._ensure_epoch_state(request.epoch)
        try:
            reply_text = self.build_contextual_reply(request)
            if not await _cancellable_sleep(self.simulated_ttfa_ms / 1000.0, cancel_event):
                return

            # Stream clause-by-clause when local ONNX TTS is active so first audio arrives fast
            if (self.piper.is_loaded or self.kokoro.is_loaded) and self.tts_backend in ("piper", "kokoro", "auto"):
                splitter = ClauseSplitter(
                    min_clause_chars=4, min_comma_chars=12, max_clause_chars=96, first_clause_words=3
                )
                clauses = splitter.push(reply_text)
                tail = splitter.flush()
                if tail:
                    clauses.append(tail)
                cursor_ms = 0.0
                for c_idx, clause in enumerate(clauses):
                    if self.is_epoch_cancelled(request.epoch):
                        return
                    synth_task = asyncio.create_task(self._synthesize_pcm24k(clause))
                    self._register_abort(request.epoch, synth_task.cancel)
                    try:
                        pcm24k = await synth_task
                    except asyncio.CancelledError:
                        return
                    if self.is_epoch_cancelled(request.epoch):
                        return
                    is_last_clause = c_idx == len(clauses) - 1
                    sub_chunks = slice_pcm_into_chunks(
                        request.epoch,
                        pcm24k,
                        clause + (" " if not is_last_clause else ""),
                        start_offset_ms=cursor_ms,
                        chunk_duration_ms=self.chunk_duration_ms,
                        mark_final=is_last_clause,
                    )
                    for s_idx, chunk in enumerate(sub_chunks):
                        if self.is_epoch_cancelled(request.epoch):
                            return
                        cursor_ms = chunk.end_ms
                        yield chunk
                        if not (is_last_clause and s_idx == len(sub_chunks) - 1):
                            if not await _cancellable_sleep(self.inter_chunk_delay_ms / 1000.0, cancel_event):
                                return
                return

            synth_task = asyncio.create_task(self._synthesize_pcm24k(reply_text))
            self._register_abort(request.epoch, synth_task.cancel)
            try:
                pcm24k = await synth_task
            except asyncio.CancelledError:
                return

            if self.is_epoch_cancelled(request.epoch):
                return

            chunks = slice_pcm_into_chunks(
                request.epoch,
                pcm24k,
                reply_text,
                start_offset_ms=0.0,
                chunk_duration_ms=self.chunk_duration_ms,
                mark_final=True,
            )

            for idx, chunk in enumerate(chunks):
                if self.is_epoch_cancelled(request.epoch):
                    return
                yield chunk
                if idx < len(chunks) - 1:
                    if not await _cancellable_sleep(self.inter_chunk_delay_ms / 1000.0, cancel_event):
                        return
        except asyncio.CancelledError:
            await self.cancel(request.epoch)
            raise
        finally:
            self._clear_epoch_state(request.epoch)

    async def health(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "status": "ready",
            "tts_backend": self.tts_backend,
            "piper_loaded": self.piper.is_loaded,
            "kokoro_loaded": self._kokoro is not None,
            "kokoro_model_exists": self.tts_model_path.is_file(),
            "simulated_ttfa_ms": self.simulated_ttfa_ms,
            **self.local_env_summary(),
        }
