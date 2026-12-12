"""Two-stage barge-in: Stage 1 cancels reply audio in <100 ms, Stage 2 verifies the speaker.

Stage 1 combines the acoustic VAD onset with the visual mouth cue and a short consecutive-frame
requirement, then advances the epoch so every queued/generated reply packet becomes stale.
Stage 2 runs asynchronously after ~350 ms of captured speech and compares the voiceprint with the
enrolled candidate, so a bystander can be reported without delaying the cutoff.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np

from backend.audio.speaker_id import SpeakerContinuityTracker
from backend.config import BargeInConfig
from backend.core.bus import AsyncEventBus
from backend.core.events import BargeInEvent, EpochCounter, FaceStateEvent, VADEvent
from backend.core.telemetry import StageProfiler

logger = logging.getLogger(__name__)

# Blind echo floor (used only when the caller has no render reference, e.g. a bare VAD-only
# client): mic RMS tracked while the agent speaks. It rises slowly (time constant ~1.6 s at
# 32 ms frames) so sustained echo raises it but a short burst of the user's own voice barely
# does. It falls slowly too (~3 s): a syllabic pause in the agent's own speech is not a quiet
# room, and letting the floor collapse during those dips made the next loud syllable look like
# an interruption on loud speakers. An interruption must be this many times louder.
ECHO_FLOOR_RISE = 0.02
ECHO_FLOOR_FALL = 0.01
ECHO_FLOOR_FACTOR = 3.0
# A candidate onset (VAD-qualified, clearly above the echo floor) is judged against the floor
# as it was when the candidate began: the user's own loud onset would otherwise be learned into
# the floor within ~8 frames and push the requirement above their normal syllable level. The
# tracker itself keeps adapting (so echo still raises it); only the threshold holds.
ECHO_FLOOR_HOLD_FRAMES = 6
# Onset gate: N qualifying frames within the last M, not N strictly consecutive frames, so a
# single syllabic dip inside natural speech does not discard the whole onset.
ONSET_WINDOW_EXTRA = 2
# 3-of-5 at the balanced preset: fast enough to cut a reply in ~96-130 ms, still long enough
# that a two-frame transient never reaches the gate.
# A VAD dip inside a sentence (probability often 0.4-0.7) keeps the window; true silence this
# far below the VAD threshold starts a fresh onset instead of letting old hits linger.
ONSET_RESET_VAD = 0.35

# Reference-based echo suppression (Geigel-style double-talk detector). The session knows the
# reply it is playing and when, so it hands every mic frame the loudest reply level of the last
# 0-300 ms (`reference_rms`). Frames where that reference is active learn the acoustic echo
# coupling (mic RMS / reference RMS) as a running ratio. The prior is deliberately high
# (`REFERENCE_COUPLING_PRIOR`): overestimating the echo can only delay a real interruption,
# underestimating it lets the agent interrupt itself. Once the tracker has aligned the reply
# envelope to the mic, the ratio is the room gain and a symmetric EMA tracks its mean; candidate
# frames are never learned from, and the onset gate stops learning while an onset is in
# progress, so a user's own voice cannot teach the gate to ignore them.
#
# A frame is a candidate only when the mic is clearly louder than the predicted echo
# (`REFERENCE_MARGIN` x coupling x reference). With no reference (a gap between sentences or
# words longer than the horizon) the requirement drops to the absolute RMS threshold, so an
# interruption in a silence gap is caught immediately.
REFERENCE_COUPLING_PRIOR = 0.5
REFERENCE_COUPLING_RISE = 0.02
REFERENCE_COUPLING_FALL = 0.02
REFERENCE_COUPLING_MAX = 1.0
# 2x the mean predicted echo (+6 dB). The reference is the reply envelope at the estimated
# speaker -> mic delay, so the instantaneous echo cannot exceed it by much; 2x leaves room for
# room-reverb peaks while a native-level user clearing the echo by >=6 dB is still heard. A
# 12-minute echo-only stress run at -6/-12 dB produced no false trigger at this margin; 2.5x
# removed native-level detections at -6 dB.
REFERENCE_MARGIN = 2.0
# Below this the reply is effectively silent: no echo to gate, the absolute threshold decides.
REFERENCE_MIN_LEVEL = 0.001
# Frames quieter than this are room noise, not an echo sample worth learning from.
REFERENCE_MIN_LEARN_LEVEL = 0.0012


class EchoReferenceTracker:
    """Turns the known reply envelope into a per-frame echo reference for the barge-in gate.

    The client starts playing a reply as soon as its first bytes arrive, but the acoustic path
    from the speaker to the microphone adds an unknown output + capture latency (measured
    anywhere from 60 to 250 ms). The server's envelope of the reply is timestamped with its
    estimated play time; correlating that envelope with the mic RMS over the last second
    recovers the delay, after which the loudest reply level in a small window around the
    estimate predicts the echo in the current frame. While no delay is trusted yet (the first
    second of a session, or a room where the echo is too weak to correlate), it falls back to
    the loudest reply level of the last `horizon_s`, which can only over-estimate the echo.

    Times are seconds on a monotonic clock shared by both envelopes. In the session they are
    `time.perf_counter()`; in the offline evaluator they are the simulated frame times.
    """

    def __init__(
        self,
        *,
        horizon_s: float = 0.300,
        jitter_s: float = 0.040,
        search_min_s: float = 0.020,
        search_max_s: float = 0.350,
        search_step_s: float = 0.010,
        window_s: float = 1.5,
        update_s: float = 0.25,
        min_correlation: float = 0.45,
        settle_s: float = 0.300,
        default_delay_s: float = 0.120,
    ) -> None:
        self.horizon_s = float(horizon_s)
        self.jitter_s = float(jitter_s)
        self.search_min_s = float(search_min_s)
        self.search_max_s = float(search_max_s)
        self.search_step_s = float(search_step_s)
        self.window_s = float(window_s)
        self.update_s = float(update_s)
        self.min_correlation = float(min_correlation)
        self.settle_s = float(settle_s)
        self.delay_s = float(default_delay_s)
        self.confident = False
        # The reply is streamed much faster than it plays, so its envelope is stamped up to
        # many seconds ahead of the mic clock. Do not evict by insertion count (that would drop
        # the audio the mic is currently hearing); prune by timestamp in `reference_for_mic`.
        self._reply: deque[tuple[float, float]] = deque(maxlen=20000)
        self._mic: deque[tuple[float, float]] = deque(maxlen=200)
        self._start_s: float | None = None
        self._last_estimate_s = float("-inf")

    def reset(self) -> None:
        """Forget the reply and mic history (new epoch / playback flush).

        The delay estimate and its confidence survive: the speaker/mic geometry does not change
        between turns, so the next reply is gated against the known delay from its first frame.
        """
        self._reply.clear()
        self._mic.clear()
        self._start_s = None
        self._last_estimate_s = float("-inf")

    def push_reply(self, t_s: float, level: float) -> None:
        """Record one 10 ms reply envelope window, stamped with its estimated play time."""
        self._reply.append((float(t_s), float(level)))

    def reference_for_mic(self, t_s: float, rms: float) -> float:
        """Feed one mic frame; returns the reply level that could explain its echo.

        `+inf` during the first `settle_s` of speech playback (no echo can be in the mic yet),
        so the controller neither learns nor triggers; a finite level after that, 0.0 when the
        reply was silent in the lookback window.
        """
        if self._start_s is None:
            self._start_s = float(t_s)
        self._mic.append((float(t_s), float(rms)))
        cutoff = float(t_s) - self.window_s - 0.1
        while self._mic and self._mic[0][0] < cutoff:
            self._mic.popleft()
        reply_cutoff = float(t_s) - self.window_s - self.horizon_s - 0.2
        while self._reply and self._reply[0][0] < reply_cutoff:
            self._reply.popleft()

        if float(t_s) - self._start_s < self.settle_s:
            return math.inf
        if (
            not self.confident
            and float(t_s) - self._last_estimate_s >= self.update_s
        ):
            self._estimate_delay(float(t_s))

        if not self.confident:
            lo, hi = float(t_s) - self.horizon_s, float(t_s)
        else:
            center = float(t_s) - self.delay_s
            lo, hi = center - self.jitter_s, center + self.jitter_s
        best = 0.0
        for stamp, level in self._reply:
            if lo <= stamp <= hi and level > best:
                best = level
        return best

    def _estimate_delay(self, now_s: float) -> None:
        self._last_estimate_s = now_s
        if len(self._mic) < 8 or len(self._reply) < 8:
            return
        mic = np.asarray(self._mic, dtype=np.float64)
        window_start = now_s - self.window_s
        mic = mic[mic[:, 0] >= window_start]
        if mic.shape[0] < 8:
            return
        reply_t = np.asarray([t for t, _ in self._reply], dtype=np.float64)
        reply_v = np.asarray([v for _, v in self._reply], dtype=np.float64)
        if reply_t.size < 8:
            return

        mic_v = mic[:, 1]
        mic_v = mic_v - mic_v.mean()
        mic_norm = float(np.sqrt(np.sum(mic_v * mic_v)))
        if mic_norm <= 1e-9:
            return

        lags = np.arange(
            self.search_min_s, self.search_max_s + 1e-9, self.search_step_s
        )
        best_corr = -1.0
        best_lag = self.delay_s
        for lag in lags:
            sampled = np.interp(
                mic[:, 0] - lag, reply_t, reply_v, left=0.0, right=0.0
            )
            centered = sampled - sampled.mean()
            denom = mic_norm * float(np.sqrt(np.sum(centered * centered)))
            if denom <= 1e-9:
                continue
            corr = float(np.dot(mic_v, centered) / denom)
            if corr > best_corr:
                best_corr = corr
                best_lag = float(lag)
        if best_corr >= self.min_correlation:
            self.delay_s = best_lag
            self.confident = True


BARGE_IN_SENSITIVITY_PRESETS: dict[str, dict[str, float | int]] = {
    "strict": {
        "onset_frames_required": 5,
        "barge_in_vad_threshold": 0.85,
        "barge_in_rms_threshold": 0.035,
    },
    # The balanced preset takes its onset count from BargeInConfig (the single source of
    # truth); strict/fast need a different one and override it.
    "balanced": {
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
    """Two-stage AV-VAD barge-in controller with a monotonic epoch guard."""

    def __init__(
        self,
        epoch_counter: EpochCounter,
        config: BargeInConfig | None = None,
        speaker_tracker: SpeakerContinuityTracker | None = None,
        bus: AsyncEventBus | None = None,
        profiler: StageProfiler | None = None,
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
        self.barge_in_vad_threshold = float(barge_in_vad_threshold)
        self.barge_in_rms_threshold = float(barge_in_rms_threshold)
        self.grace_period_ms = float(grace_period_ms or 0.0)
        self.onset_frames_required = max(
            1,
            int(
                onset_frames_required
                if onset_frames_required is not None
                else self.config.onset_frames_required
            ),
        )
        self.sensitivity_mode: str = "balanced"

        self._agent_speaking: bool = False
        self._speaking_started_ns: int = 0
        self._onset_count: int = 0
        self._onset_start_ns: int = 0
        # Recent onset-gate hits (True = frame qualified) and the floor/threshold hold window.
        self._onset_hits: deque[bool] = deque(maxlen=self.onset_frames_required + ONSET_WINDOW_EXTRA)
        self._held_floor: float = 0.0
        self._floor_hold_frames: int = 0
        # Running mic level while the agent speaks (echo residue); persists across turns
        self._echo_rms: float = 0.0
        # Adaptive echo coupling to the render reference (mic RMS / reference RMS); persists
        # across turns because the speaker/mic geometry does not change mid-session.
        self._echo_coupling: float = REFERENCE_COUPLING_PRIOR
        self._cancel_callbacks: list[Callable[[int, float], Any]] = []
        self._stage2_callbacks: list[Callable[[BargeInEvent], Any]] = []
        self._stage2_audio_chunks: list[bytes] = []
        self._stage2_task: asyncio.Task[BargeInEvent | None] | None = None
        self._collecting_stage2: bool = False

        # Observable counters & recent events
        self.suppressed_false_barge_in: int = 0
        self.last_stage2_event: BargeInEvent | None = None

    @property
    def agent_speaking(self) -> bool:
        """Whether reply audio is playing and barge-in is armed."""
        return self._agent_speaking

    @property
    def echo_coupling(self) -> float:
        """Learned mic/reference echo ratio (prior until reply echo has been observed)."""
        return self._echo_coupling

    def set_agent_speaking(self, speaking: bool) -> None:
        """Arm or disarm the onset gate when playback starts or ends."""
        was_speaking = self._agent_speaking
        self._agent_speaking = bool(speaking)
        if self._agent_speaking:
            if not was_speaking or self._speaking_started_ns == 0:
                self._speaking_started_ns = time.perf_counter_ns()
        else:
            self._speaking_started_ns = 0
            self._reset_onset_gate()

    def set_sensitivity(self, mode: str) -> dict[str, float | int | str]:
        """Update barge-in sensitivity preset ('strict', 'balanced', 'fast')."""
        norm = str(mode or "balanced").strip().lower()
        if norm not in BARGE_IN_SENSITIVITY_PRESETS:
            norm = "balanced"
        preset = BARGE_IN_SENSITIVITY_PRESETS[norm]
        self.sensitivity_mode = norm
        self.onset_frames_required = max(
            1, int(preset.get("onset_frames_required", self.config.onset_frames_required))
        )
        self.barge_in_vad_threshold = float(preset["barge_in_vad_threshold"])
        self.barge_in_rms_threshold = float(preset["barge_in_rms_threshold"])
        self._reset_onset_gate()
        self._onset_hits = deque(
            maxlen=self.onset_frames_required + ONSET_WINDOW_EXTRA
        )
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
        """Append post-barge-in speech while Stage 2 gathers its verification window."""
        if self._collecting_stage2 and audio_pcm16:
            self._stage2_audio_chunks.append(audio_pcm16)

    async def process_step(
        self,
        *,
        vad_event: VADEvent,
        face_state: FaceStateEvent | None = None,
        audio_pcm16: bytes = b"",
        played_ms: float = 0.0,
        reference_rms: float | None = None,
    ) -> BargeInEvent | None:
        """Evaluate Stage 1 AV-VAD barge-in on each audio frame; returns BargeInEvent if triggered.

        `reference_rms` is the reply level the server believes explains this frame's echo (from
        `EchoReferenceTracker`): a finite level when the reply is playing, 0.0 in a reply gap,
        `+inf` while the render is active but its echo cannot be in the mic yet. When it is
        supplied the controller gates candidates against the predicted echo; omit it to fall
        back to the blind echo floor.
        """
        if self._collecting_stage2 and audio_pcm16:
            self._stage2_audio_chunks.append(audio_pcm16)

        if not self.config.enabled or not self._agent_speaking:
            self._reset_onset_gate()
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
                self._reset_onset_gate()
                return None

        acoustic_onset = float(vad_event.probability) >= self.barge_in_vad_threshold
        samples = np.frombuffer(audio_pcm16, dtype=np.int16) if audio_pcm16 else None
        if samples is not None and samples.size > 0:
            rms = float(np.sqrt(np.mean((samples.astype(np.float32) / 32768.0) ** 2)))
            if reference_rms is not None:
                acoustic_onset = self._apply_reference_gate(
                    rms, float(reference_rms), acoustic_onset
                )
            else:
                # Without headphones the agent's own voice leaks back through the speakers;
                # browser echo cancellation removes most but not all of it, and the residue is
                # speech-like. A real interruption must be clearly louder than that echo floor
                # (the user's direct voice is far louder than the echo residue).
                floor = self._echo_rms
                if self._floor_hold_frames > 0:
                    # Judge an ongoing candidate against the floor from before it started.
                    floor = min(floor, self._held_floor)
                required_rms = max(self.barge_in_rms_threshold, ECHO_FLOOR_FACTOR * floor)
                rate = ECHO_FLOOR_RISE if rms > self._echo_rms else ECHO_FLOOR_FALL
                self._echo_rms += rate * (rms - self._echo_rms)
                if rms >= required_rms and acoustic_onset:
                    if self._floor_hold_frames <= 0:
                        self._held_floor = floor
                        self._floor_hold_frames = ECHO_FLOOR_HOLD_FRAMES
                else:
                    acoustic_onset = False
        if self._floor_hold_frames > 0:
            self._floor_hold_frames -= 1

        if not acoustic_onset:
            if float(vad_event.probability) < ONSET_RESET_VAD:
                self._reset_onset_gate()
                return None
            self._onset_hits.append(False)
            self._onset_count = sum(self._onset_hits)
            if self._onset_count == 0:
                self._onset_start_ns = 0
            return None

        if self._onset_count == 0:
            self._onset_start_ns = time.perf_counter_ns()
        self._onset_hits.append(True)
        self._onset_count = sum(self._onset_hits)

        if self._onset_count < self.onset_frames_required:
            return None

        face_present = face_state.face_present if face_state is not None else False
        mouth_state = face_state.mouth_state if face_state is not None else "mouth_closed"
        mouth_active = mouth_state in ("mouth_open", "actively_speaking")

        # Tri-modal gate: if face is clearly visible with closed mouth, suppress acoustic false trigger
        if self.config.require_mouth_when_face_present and face_present and not mouth_active:
            self.suppressed_false_barge_in += 1
            if self.profiler is not None:
                self.profiler.increment("suppressed_false_barge_in", 1)
            # A closed mouth explains the acoustic energy; a later open mouth must build a
            # fresh onset instead of inheriting the suppressed frames' hits.
            self._reset_onset_gate()
            return None

        # Stage 1 Confirmed (<100ms): advance epoch & cancel generation immediately
        prev_epoch = self.epoch_counter.current
        onset_start_ns = self._onset_start_ns
        new_epoch = self.epoch_counter.next()
        self._agent_speaking = False
        self._speaking_started_ns = 0
        self._reset_onset_gate()

        # Invoke immediate cancellation callbacks before finalizing telemetry
        await self._invoke_cancel_callbacks(new_epoch, played_ms)

        cutoff_ms = (
            max(0.0, (time.perf_counter_ns() - onset_start_ns) / 1_000_000.0)
            if onset_start_ns > 0
            else 0.0
        )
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

    def _apply_reference_gate(
        self, rms: float, reference_rms: float, acoustic_onset: bool
    ) -> bool:
        """Gate one mic frame against the known render level; returns whether it is a candidate.

        `reference_rms` is `+inf` while the render is active but its echo cannot physically be
        in the mic yet (the session blocks the first 300 ms of every reply); a finite value is
        the loudest reply level of the last ~0-300 ms, and 0 means the reply is silent.

        The coupling is learned only from frames that are not candidates and never while an
        onset is in progress, so the user's own loud speech cannot teach the echo model.
        """
        if not math.isfinite(reference_rms):
            return False
        if reference_rms < REFERENCE_MIN_LEVEL:
            # A gap in the reply: nothing explains the energy, the absolute threshold decides.
            return rms >= self.barge_in_rms_threshold

        required_rms = max(
            self.barge_in_rms_threshold,
            REFERENCE_MARGIN * self._echo_coupling * reference_rms,
        )
        candidate = rms >= required_rms
        if (
            not candidate
            and self._onset_count == 0
            and rms >= REFERENCE_MIN_LEARN_LEVEL
        ):
            self._learn_coupling(rms, reference_rms)
        return candidate

    def _learn_coupling(self, rms: float, reference_rms: float) -> None:
        ratio = min(REFERENCE_COUPLING_MAX, rms / reference_rms)
        rate = REFERENCE_COUPLING_RISE if ratio > self._echo_coupling else REFERENCE_COUPLING_FALL
        self._echo_coupling += rate * (ratio - self._echo_coupling)

    def _reset_onset_gate(self) -> None:
        self._onset_count = 0
        self._onset_start_ns = 0
        self._onset_hits.clear()
        self._floor_hold_frames = 0
        self._held_floor = 0.0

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
        except Exception as exc:
            # The session never awaits this task, so a GPU/embedding failure must be logged
            # here instead of surfacing as an unhandled task exception.
            self._collecting_stage2 = False
            logger.warning("Stage 2 barge-in verification failed: %s", exc)
            return None

    async def wait_stage2(self) -> BargeInEvent | None:
        """Await the pending Stage 2 verification task, if any."""
        if self._stage2_task is None:
            return self.last_stage2_event
        return await self._stage2_task

    async def close(self) -> None:
        """Cancel a pending Stage 2 verification task."""
        self._collecting_stage2 = False
        if self._stage2_task is not None and not self._stage2_task.done():
            self._stage2_task.cancel()
            try:
                await self._stage2_task
            except asyncio.CancelledError:
                pass
