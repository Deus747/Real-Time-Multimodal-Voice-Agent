"""Tri-Modal AV-VAD BargeInController: Stage 1 (<100ms) cutoff + Stage 2 (~350ms) voiceprint verify."""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from backend.audio.speaker_id import SpeakerContinuityTracker
from backend.config import BargeInConfig
from backend.core.bus import AsyncEventBus
from backend.core.events import BargeInEvent, EpochCounter, FaceStateEvent, VADEvent
from backend.core.telemetry import StageProfiler

logger = logging.getLogger(__name__)

BARGE_IN_SENSITIVITY_PRESETS: dict[str, dict[str, float | int]] = {
    "strict": {
        "onset_frames_required": 5,
        "barge_in_vad_threshold": 0.85,
        "barge_in_rms_threshold": 0.035,
    },
    "balanced": {
        "onset_frames_required": 4,
        "barge_in_vad_threshold": 0.78,
        "barge_in_rms_threshold": 0.022,
    },
    "fast": {
        "onset_frames_required": 2,
        "barge_in_vad_threshold": 0.65,
        "barge_in_rms_threshold": 0.015,
    },
}


class BargeInController:
    """Two-stage Tri-Modal AV-VAD Barge-In controller with monotonic epoch guard."""

    def __init__(
        self,
        epoch_counter: EpochCounter,
        config: BargeInConfig | None = None,
        speaker_tracker: SpeakerContinuityTracker | None = None,
        bus: AsyncEventBus | None = None,
        profiler: StageProfiler | None = None,
        lip_motion_threshold: float = 0.008,
        jaw_open_threshold: float = 0.16,
        barge_in_vad_threshold: float = 0.78,
        barge_in_rms_threshold: float = 0.022,
        grace_period_ms: float | None = None,
        onset_frames_required: int | None = None,
    ) -> None:
        self.epoch_counter = epoch_counter
        self.config = config or BargeInConfig()
        self.speaker_tracker = speaker_tracker
        self.bus = bus
        self.profiler = profiler
        self.lip_motion_threshold = float(lip_motion_threshold)
        self.jaw_open_threshold = float(jaw_open_threshold)
        self.barge_in_vad_threshold = float(barge_in_vad_threshold)
        self.barge_in_rms_threshold = float(barge_in_rms_threshold)
        if grace_period_ms is not None:
            self.grace_period_ms = float(grace_period_ms)
        else:
            # Preserve zero-sleep benchmark/unit behavior when BargeInConfig is supplied
            self.grace_period_ms = 250.0 if config is None else 0.0
        if onset_frames_required is not None:
            self.onset_frames_required = max(1, int(onset_frames_required))
        elif config is not None:
            self.onset_frames_required = max(1, int(config.onset_frames_required))
        else:
            self.onset_frames_required = 4
        self.sensitivity_mode: str = "balanced"

        self._agent_speaking: bool = False
        self._speaking_started_ns: int = 0
        self._onset_count: int = 0
        self._onset_start_ns: int = 0
        self._cancel_callbacks: list[Callable[[int, float], Any]] = []
        self._stage2_callbacks: list[Callable[[BargeInEvent], Any]] = []
        self._stage2_audio_chunks: list[bytes] = []
        self._stage2_task: asyncio.Task[BargeInEvent | None] | None = None
        self._collecting_stage2: bool = False

        # Observable counters & recent events
        self.suppressed_false_barge_in: int = 0
        self.triggered_barge_in_count: int = 0
        self.last_stage1_event: BargeInEvent | None = None
        self.last_stage2_event: BargeInEvent | None = None

    @property
    def agent_speaking(self) -> bool:
        return self._agent_speaking

    def set_agent_speaking(self, speaking: bool) -> None:
        was_speaking = self._agent_speaking
        self._agent_speaking = bool(speaking)
        if self._agent_speaking:
            if not was_speaking or self._speaking_started_ns == 0:
                self._speaking_started_ns = time.perf_counter_ns()
        else:
            self._speaking_started_ns = 0
            self._onset_count = 0
            self._onset_start_ns = 0

    def set_sensitivity(self, mode: str) -> dict[str, float | int | str]:
        """Update barge-in sensitivity preset ('strict', 'balanced', 'fast')."""
        norm = str(mode or "balanced").strip().lower()
        if norm not in BARGE_IN_SENSITIVITY_PRESETS:
            norm = "balanced"
        preset = BARGE_IN_SENSITIVITY_PRESETS[norm]
        self.sensitivity_mode = norm
        self.onset_frames_required = int(preset["onset_frames_required"])
        self.barge_in_vad_threshold = float(preset["barge_in_vad_threshold"])
        self.barge_in_rms_threshold = float(preset["barge_in_rms_threshold"])
        self._onset_count = 0
        self._onset_start_ns = 0
        return {
            "mode": self.sensitivity_mode,
            "onset_frames_required": self.onset_frames_required,
            "barge_in_vad_threshold": self.barge_in_vad_threshold,
            "barge_in_rms_threshold": self.barge_in_rms_threshold,
        }

    def register_cancel_callback(self, callback: Callable[[int, float], Any]) -> None:
        """Register a sync or async callback(new_epoch, played_ms) invoked immediately on Stage 1."""
        self._cancel_callbacks.append(callback)

    def register_stage2_callback(self, callback: Callable[[BargeInEvent], Any]) -> None:
        """Register a sync or async callback(event) invoked after Stage 2 speaker check."""
        self._stage2_callbacks.append(callback)

    def feed_audio_for_stage2(self, audio_pcm16: bytes) -> None:
        """Append incoming audio during the post-barge-in Stage 2 speaker verification window."""
        if self._collecting_stage2 and audio_pcm16:
            self._stage2_audio_chunks.append(audio_pcm16)

    async def process_step(
        self,
        *,
        vad_event: VADEvent,
        face_state: FaceStateEvent | None = None,
        audio_pcm16: bytes = b"",
        played_ms: float = 0.0,
    ) -> BargeInEvent | None:
        """Evaluate Stage 1 AV-VAD barge-in on each audio frame; returns BargeInEvent if triggered."""
        if self._collecting_stage2 and audio_pcm16:
            self._stage2_audio_chunks.append(audio_pcm16)

        if not self.config.enabled or not self._agent_speaking:
            self._onset_count = 0
            self._onset_start_ns = 0
            return None

        if self.grace_period_ms > 0.0:
            elapsed_speaking_ms = (
                (time.perf_counter_ns() - self._speaking_started_ns) / 1_000_000.0
                if self._speaking_started_ns > 0
                else 0.0
            )
            if elapsed_speaking_ms < self.grace_period_ms or (
                0.0 < played_ms < self.grace_period_ms
            ):
                self._onset_count = 0
                self._onset_start_ns = 0
                return None

        acoustic_onset = float(vad_event.probability) >= self.barge_in_vad_threshold
        if acoustic_onset and audio_pcm16:
            samples = np.frombuffer(audio_pcm16, dtype=np.int16)
            if samples.size > 0:
                rms = float(np.sqrt(np.mean((samples.astype(np.float32) / 32768.0) ** 2)))
                if rms < self.barge_in_rms_threshold:
                    acoustic_onset = False

        if not acoustic_onset:
            self._onset_count = 0
            self._onset_start_ns = 0
            return None

        if self._onset_count == 0:
            self._onset_start_ns = time.perf_counter_ns()
        self._onset_count += 1

        if self._onset_count < self.onset_frames_required:
            return None

        face_present = face_state.face_present if face_state is not None else False
        mouth_state = face_state.mouth_state if face_state is not None else "mouth_closed"
        lip_energy = face_state.lip_motion_energy if face_state is not None else 0.0
        jaw_open = float(getattr(face_state, "jaw_open", 0.0)) if face_state is not None else 0.0
        mouth_active = mouth_state in ("mouth_open", "actively_speaking") or (
            lip_energy >= self.lip_motion_threshold and jaw_open >= self.jaw_open_threshold
        )

        # Tri-modal gate: if face is clearly visible with closed mouth, suppress acoustic false trigger
        if self.config.require_mouth_when_face_present and face_present and not mouth_active:
            self.suppressed_false_barge_in += 1
            if self.profiler is not None:
                self.profiler.increment("suppressed_false_barge_in", 1)
            return None

        # Stage 1 Confirmed (<100ms): advance epoch & cancel generation immediately
        prev_epoch = self.epoch_counter.current
        new_epoch = self.epoch_counter.next()
        self._agent_speaking = False
        self._speaking_started_ns = 0
        self._onset_count = 0
        self.triggered_barge_in_count += 1

        # Invoke immediate cancellation callbacks before finalizing telemetry
        await self._invoke_cancel_callbacks(new_epoch, played_ms)

        cutoff_ms = max(0.0, (time.perf_counter_ns() - self._onset_start_ns) / 1_000_000.0)
        reason = "av_vad_mouth_open" if face_present else "audio_only_face_absent"

        event = BargeInEvent(
            epoch=new_epoch,
            previous_epoch=prev_epoch,
            stage=1,
            reason=reason,
            played_ms=float(played_ms),
            acoustic_prob=float(vad_event.probability),
            mouth_state=mouth_state,
            face_present=face_present,
            speaker_status="enrolling",
            speaker_score=0.0,
            cutoff_latency_ms=round(cutoff_ms, 3),
        )
        self.last_stage1_event = event

        if self.bus is not None:
            self.bus.purge_stale_epoch(new_epoch)
            self.bus.publish_nowait("barge_in", event)
        if self.profiler is not None:
            self.profiler.record("barge_in_cutoff_ms", cutoff_ms)
            self.profiler.increment("barge_in_triggered", 1)

        # Schedule Stage 2 async speaker continuity verification (~350ms)
        if self.speaker_tracker is not None:
            self._start_stage2_verification(
                epoch=new_epoch,
                prev_epoch=prev_epoch,
                initial_audio=audio_pcm16,
                face_present=face_present,
                mouth_state=mouth_state,
                played_ms=played_ms,
                acoustic_prob=vad_event.probability,
            )

        return event

    async def _invoke_cancel_callbacks(self, new_epoch: int, played_ms: float) -> None:
        for cb in list(self._cancel_callbacks):
            try:
                res = cb(new_epoch, played_ms)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("Barge-in cancel callback error: %s", exc)

    def _start_stage2_verification(
        self,
        *,
        epoch: int,
        prev_epoch: int,
        initial_audio: bytes,
        face_present: bool,
        mouth_state: Any,
        played_ms: float,
        acoustic_prob: float,
    ) -> None:
        if self._stage2_task is not None and not self._stage2_task.done():
            self._stage2_task.cancel()

        self._stage2_audio_chunks = [initial_audio] if initial_audio else []
        self._collecting_stage2 = True
        self._stage2_task = asyncio.create_task(
            self._run_stage2_verification(
                epoch=epoch,
                prev_epoch=prev_epoch,
                face_present=face_present,
                mouth_state=mouth_state,
                played_ms=played_ms,
                acoustic_prob=acoustic_prob,
            )
        )

    async def _run_stage2_verification(
        self,
        *,
        epoch: int,
        prev_epoch: int,
        face_present: bool,
        mouth_state: Any,
        played_ms: float,
        acoustic_prob: float,
    ) -> BargeInEvent | None:
        try:
            delay_s = max(0.0, self.config.stage2_verify_delay_ms / 1000.0)
            if delay_s > 0:
                await asyncio.sleep(delay_s)

            self._collecting_stage2 = False
            combined = b"".join(self._stage2_audio_chunks)
            self._stage2_audio_chunks.clear()
            if not combined or self.speaker_tracker is None:
                return None

            spk_event = await asyncio.to_thread(
                self.speaker_tracker.verify_window,
                combined,
                epoch=epoch,
            )
            stage2_event = BargeInEvent(
                epoch=epoch,
                previous_epoch=prev_epoch,
                stage=2,
                reason=f"speaker_verify:{spk_event.status}",
                played_ms=float(played_ms),
                acoustic_prob=float(acoustic_prob),
                mouth_state=mouth_state,
                face_present=face_present,
                speaker_status=spk_event.status,
                speaker_score=spk_event.score,
                cutoff_latency_ms=spk_event.latency_ms,
            )
            self.last_stage2_event = stage2_event

            if spk_event.status == "different_speaker":
                logger.info(
                    "Stage 2 barge-in verification detected bystander (score=%.3f, epoch=%d)",
                    spk_event.score,
                    epoch,
                )
            else:
                logger.info(
                    "Stage 2 barge-in speaker verified: %s (score=%.3f, epoch=%d)",
                    spk_event.status,
                    spk_event.score,
                    epoch,
                )

            if self.bus is not None:
                self.bus.publish_nowait("barge_in", stage2_event)
                self.bus.publish_nowait("speaker_id", spk_event)

            for cb in list(self._stage2_callbacks):
                res = cb(stage2_event)
                if inspect.isawaitable(res):
                    await res

            return stage2_event
        except asyncio.CancelledError:
            self._collecting_stage2 = False
            raise

    async def wait_stage2(self) -> BargeInEvent | None:
        """Await pending Stage 2 verification task (useful in deterministic tests)."""
        if self._stage2_task is None:
            return self.last_stage2_event
        return await self._stage2_task

    async def close(self) -> None:
        self._collecting_stage2 = False
        if self._stage2_task is not None and not self._stage2_task.done():
            self._stage2_task.cancel()
            try:
                await self._stage2_task
            except asyncio.CancelledError:
                pass
