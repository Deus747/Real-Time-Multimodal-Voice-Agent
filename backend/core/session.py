"""Per-client session: wires perception, turn-taking, speculation, barge-in and inference.

Audio frames flow VAD -> Smart Turn (end of utterance) -> Parakeet ASR -> LFM3-VL -> Kokoro.
The reply is pre-generated from the first ~64 ms of silence and released only when the turn
commits; verified user speech during playback cancels it (barge-in).
"""

from __future__ import annotations

import asyncio
import base64
import logging
import struct
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from backend.audio.speaker_id import SpeakerContinuityTracker
from backend.audio.turn_detector import TurnDetector
from backend.audio.vad import VoiceActivityDetector
from backend.barge_in.controller import BargeInController, EchoReferenceTracker
from backend.config import AppConfig, get_config
from backend.core.bus import AsyncEventBus
from backend.core.capture import capture_from_env
from backend.core.context import INTERRUPTION_MARKER, ConversationContextManager
from backend.core.events import (
    BargeInEvent,
    EpochCounter,
    FaceStateEvent,
    KeyframeEvent,
    SpeakerIDEvent,
    TurnCommitEvent,
    VADEvent,
)
from backend.core.presence import PresenceEvent, PresenceTracker
from backend.core.telemetry import StageProfiler
from backend.inference import create_engine
from backend.inference.base import InferenceEngine, InferenceRequest, is_explicit_visual_query
from backend.vision.face_features import FaceFeatureExtractor
from backend.vision.frame_filter import DynamicVisualBuffer

logger = logging.getLogger(__name__)

MSG_AUDIO_IN = 0x01
MSG_VIDEO_IN = 0x02
MSG_AUDIO_OUT = 0x11

# A frame that waited behind a slow frame is skipped: a late overlay is worse than none, and
# skipping stops the single-slot queue from compounding under load.
VIDEO_STALE_QUEUE_MS = 400.0

# An interruption before this much reply audio was played means the user never heard the
# agent: the committed utterance was only a mid-sentence pause.
UNHEARD_REPLY_MS = 200.0

# Replies are generated and sent much faster than real time, so the client is still playing
# long after the last chunk is sent. The agent counts as speaking (barge-in armed, turn
# detection paused) until the estimated end of client playback plus this tail, which covers
# the playback worklet's 24 ms jitter buffer and the audio output latency.
PLAYBACK_TAIL_S = 0.15
OUT_BYTES_PER_S = 24000 * 2  # 24 kHz PCM16 mono
OUT_SR = 24000
# Barge-in reference: the known reply level reaching the speaker, as a 10 ms envelope stamped
# with its estimated play time. EchoReferenceTracker correlates it with the mic to recover the
# speaker -> mic delay and predicts the echo in each frame.
REFERENCE_WINDOW_SAMPLES = OUT_SR // 100  # 10 ms

# The speculative transcript normally lands ~100 ms after the pause; the EOU task must not
# depend on the GPU forever, so it gives up and commits the best available text instead.
SPEC_TRANSCRIPT_TIMEOUT_S = 2.0
ASR_FINALIZE_TIMEOUT_S = 1.0

JsonSender = Callable[[dict[str, Any]], Awaitable[None]]
BinarySender = Callable[[bytes], Awaitable[None]]


async def _noop_json(_payload: dict[str, Any]) -> None:
    return None


async def _noop_binary(_payload: bytes) -> None:
    return None


def _build_asr_engine(config: AppConfig) -> Any:
    from backend.audio.asr import StreamingASREngine

    return StreamingASREngine(
        config.asr.model_dir,
        sample_rate=config.audio.input_sample_rate,
        bucket_s=config.asr.bucket_s,
        max_segment_s=config.asr.max_segment_s,
    )


def _heard_text(history_text: str | None) -> str:
    """The part of an interrupted reply the user heard, without the LLM-facing marker."""
    return (history_text or "").replace(INTERRUPTION_MARKER, "").strip()


@dataclass(slots=True, eq=False)
class _Speculation:
    """A reply pre-generated during the end-of-turn pause, held until the turn commits."""

    epoch: int
    started_ns: int = 0
    transcript_ns: int = 0
    transcript: str = ""
    request: InferenceRequest | None = None
    transcript_ready: asyncio.Event = field(default_factory=asyncio.Event)
    # Set on cancel; a queued speculative ASR decode checks it and skips the GPU work
    cancelled: bool = False
    extent: int = 0  # ASR samples covered by `transcript`
    queue: asyncio.Queue[Any] = field(default_factory=asyncio.Queue)
    task: asyncio.Task[Any] | None = None


class SessionOrchestrator:
    """Decoupled async session orchestrator linking perception, barge-in, context, and inference."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        engine: InferenceEngine | None = None,
        send_json: JsonSender | None = None,
        send_binary: BinarySender | None = None,
    ) -> None:
        self.config = config or get_config()
        self._send_json: JsonSender = send_json or _noop_json
        self._send_binary: BinarySender = send_binary or _noop_binary

        self.epoch_counter = EpochCounter(initial=0)
        self.bus = AsyncEventBus(default_maxsize=256)
        self.profiler = StageProfiler(history_size=self.config.telemetry.history_size)
        self.presence = PresenceTracker(config=self.config.presence)
        self.context = ConversationContextManager(
            system_prompt=self.config.context.llm_system_prompt,
            max_turns=self.config.context.max_turns,
            max_context_chars=self.config.context.max_context_chars,
            presence=self.presence if self.config.presence.enabled else None,
        )

        # Perception & Barge-In modules
        self.vad = VoiceActivityDetector(
            config=self.config.vad,
            sample_rate=self.config.audio.input_sample_rate,
            frame_samples=self.config.audio.frame_samples,
        )
        self.speaker_tracker = SpeakerContinuityTracker(
            config=self.config.speaker_id,
            sample_rate=self.config.audio.input_sample_rate,
        )
        self.turn_detector = TurnDetector(
            config=self.config.turn_detector,
            sample_rate=self.config.audio.input_sample_rate,
        )
        self.visual_buffer = DynamicVisualBuffer(config=self.config.vision)
        self.face_extractor = FaceFeatureExtractor(config=self.config.vision)
        # Vision never shares the default executor with ASR/turn-detection `to_thread` work, so a
        # busy speech turn cannot delay the camera overlay.
        self._vision_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision")
        self.barge_in = BargeInController(
            epoch_counter=self.epoch_counter,
            config=self.config.barge_in,
            speaker_tracker=self.speaker_tracker,
            bus=self.bus,
            profiler=self.profiler,
            barge_in_vad_threshold=0.78,
            barge_in_rms_threshold=0.022,
            grace_period_ms=250.0,
        )
        self.barge_in.register_cancel_callback(self._on_server_barge_in_cancel)
        self.barge_in.register_stage2_callback(self._on_stage2_verified)

        # Streaming ASR (GPU-only; construction raises when Parakeet weights are missing)
        self.asr: Any = _build_asr_engine(self.config)
        self.engine: InferenceEngine = engine or create_engine(self.config)

        # Runtime turn state
        self._latest_face: FaceStateEvent | None = None
        self._pre_roll_pcm: deque[bytes] = deque(maxlen=8)
        self._speech_chunks: list[bytes] = []
        self._speech_frames_count: int = 0
        # 32 s of 32 ms frames: the turn buffer rolls past this, and the ASR turn is committed
        # here even without a pause so a continuous monologue is still answered.
        self._max_turn_chunks: int = 1000
        self._last_partial_transcript: str = ""
        self._partial_task: asyncio.Task[Any] | None = None
        self._segment_task: asyncio.Task[Any] | None = None
        self._partial_at_ms: float = 0.0
        self._utterance_id: int = 0
        self._silence_onset_ns: int = 0
        self._last_speech_ns: int = 0
        self._spec: _Speculation | None = None
        self._spec_epoch: int = 0
        self._last_turn_audio: tuple[int, bytes] = (-1, b"")
        self._continuation_audio: bytes = b""
        self._last_eou_eval_ns: int = 0
        self._eou_task: asyncio.Task[Any] | None = None
        self._utterance_visual_primed: int = -1
        self._speaker_pending_pcm: list[bytes] = []
        self._speaker_task: asyncio.Task[Any] | None = None
        self._played_ms_by_epoch: dict[int, float] = {}
        self._audio_start_ns_by_epoch: dict[int, int] = {}
        # Estimated wall-clock end of client playback per epoch (see PLAYBACK_TAIL_S)
        self._playback_end_ns_by_epoch: dict[int, int] = {}
        # Reply envelope + mic RMS correlation: recovers the speaker -> mic delay and predicts
        # the echo in every mic frame (see EchoReferenceTracker).
        self._echo_reference = EchoReferenceTracker()
        self._inference_task: asyncio.Task[None] | None = None
        self._active_inference_epoch: int | None = None
        self._pending_video: tuple[bytes | np.ndarray, int, bool, float | None, int] | None = None
        self._video_event = asyncio.Event()
        self._video_worker_task: asyncio.Task[None] | None = None
        # Freshest camera frame for the VLM. The keyframe ring can be seconds old (the filter
        # drops static frames), so a turn attaches the frame received last instead.
        self._latest_frame_jpeg: bytes | None = None
        self._latest_frame_array: np.ndarray | None = None
        self._latest_frame_ts_ms: float = 0.0
        # The camera overlay only needs the landmark geometry while the camera card is visible.
        self._overlay_geometry: bool = True
        self._last_vad_state: str = "IDLE"
        self._vad_silent_skip: int = 0
        # Per-turn image gate (see _scene_changed_since_last_image)
        self._last_sent_keyframe_id: int = -1
        self._latest_keyframe_id: int = 0
        self._latest_keyframe_emb: np.ndarray | None = None
        self._sent_keyframe_emb: np.ndarray | None = None
        self._sent_keyframe_ns: int = 0
        # Identity of each frame the engine primed into its prompt cache, keyed by the token
        # prime_visual returned: a primed frame can be older than the latest keyframe, and a
        # speculative request may consume it before the turn commits. Keep a few tokens.
        self._primed_frames: dict[int, tuple[int, np.ndarray | None, int]] = {}
        self._turn_index: int = 0
        self._speaker_safe_mode: bool = False
        self._base_barge_in_mode: str = self.barge_in.sensitivity_mode
        # Reasoning level for the LLM ("off" | a key of llm.thinking_budgets), set from the UI.
        self._thinking_level: str = config.llm.thinking_level
        # Proactive presence turns: one absence prompt per absence, then one welcome-back.
        self._presence_hud_state: str = ""
        self._presence_watch_task: asyncio.Task[None] | None = None
        self._welcome_task: asyncio.Task[None] | None = None
        self._absence_prompted: bool = False
        self._away_prompted: bool = False
        self._last_away_prompt_ns: int = 0
        self._multi_face_prompted: bool = False
        self._last_multi_face_prompt_ns: int = 0
        self._interview_started: bool = False
        # Optional raw packet capture for replay benchmarking (no-op unless the env var is set)
        self._capture = capture_from_env()
        self._closed = False
        self._warmed_up = False

    @staticmethod
    def _consume_task_exception(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        try:
            exc = task.exception()
            if exc is not None:
                logger.debug("Background session task finished with exception: %s", exc)
        except asyncio.CancelledError:
            pass

    def _spawn_task(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        task.add_done_callback(self._consume_task_exception)
        return task

    def set_senders(self, send_json: JsonSender, send_binary: BinarySender) -> None:
        """Install the transport's JSON and binary senders."""
        self._send_json = send_json
        self._send_binary = send_binary

    async def start(self) -> None:
        """Warm the engine, start the workers, and announce the initial state."""
        if not self._warmed_up:
            await self.engine.warmup()
            self._warmed_up = True
        if self._video_worker_task is None or self._video_worker_task.done():
            self._video_worker_task = self._spawn_task(self._video_worker_loop())
        if self.config.presence.enabled and (
            self._presence_watch_task is None or self._presence_watch_task.done()
        ):
            self._presence_watch_task = self._spawn_task(self._presence_watch_loop())
        await self._send_json({"type": "epoch_sync", "epoch": self.epoch_counter.current})
        await self._send_json({"type": "agent_state", "state": "IDLE"})

    async def handle_binary_packet(self, data: bytes) -> None:
        """Dispatch one inbound binary WebSocket/DataChannel packet."""
        self._capture.record(data)
        if len(data) < 5:
            return
        msg_type = data[0]
        if msg_type == MSG_VIDEO_IN:
            # <BId: type, epoch, client capture timestamp (ms), then JPEG
            if len(data) < 13:
                return
            pkt_epoch, capture_ts_ms = struct.unpack("<Id", data[1:13])
            await self.handle_video_frame(
                data[13:], epoch=pkt_epoch, capture_ts_ms=capture_ts_ms
            )
            return
        (pkt_epoch,) = struct.unpack("<I", data[1:5])
        if msg_type == MSG_AUDIO_IN:
            await self.handle_audio_frame(data[5:], epoch=pkt_epoch)

    async def handle_json_message(self, msg: dict[str, Any]) -> None:
        """Dispatch one inbound JSON control message."""
        msg_type = msg.get("type")
        if msg_type == "barge_in":
            epoch = int(msg.get("epoch", self.epoch_counter.current))
            played_ms = float(msg.get("played_ms", self._played_ms(epoch)))
            new_epoch = msg.get("new_epoch")
            await self.handle_client_barge_in(
                epoch=epoch,
                played_ms=played_ms,
                requested_new_epoch=int(new_epoch) if new_epoch is not None else None,
            )
        elif msg_type == "playback_ack":
            epoch = int(msg.get("epoch", self.epoch_counter.current))
            played_ms = float(msg.get("played_ms", 0.0))
            self._played_ms_by_epoch[epoch] = played_ms
        elif msg_type == "text_turn":
            text = str(msg.get("text", "")).strip()
            if text:
                await self.handle_text_turn(text)
        elif msg_type == "set_overlay":
            # The camera overlay is hidden (tab in the background): stop sending landmark geometry.
            self._overlay_geometry = bool(msg.get("geometry", True))
        elif msg_type == "set_barge_in_sensitivity":
            mode = str(msg.get("mode", "balanced"))
            self._base_barge_in_mode = mode.strip().lower() or "balanced"
            effective = "strict" if self._speaker_safe_mode else self._base_barge_in_mode
            applied = self.barge_in.set_sensitivity(effective)
            await self._send_json(
                {
                    "type": "barge_in_sensitivity",
                    **applied,
                    "speaker_safe": self._speaker_safe_mode,
                }
            )
        elif msg_type == "set_speaker_safe":
            self._speaker_safe_mode = bool(msg.get("enabled", False))
            effective = "strict" if self._speaker_safe_mode else self._base_barge_in_mode
            applied = self.barge_in.set_sensitivity(effective)
            await self._send_json(
                {
                    "type": "speaker_safe",
                    "enabled": self._speaker_safe_mode,
                    "barge_in": applied,
                }
            )
        elif msg_type == "set_thinking_level":
            level = str(msg.get("level", "off")).strip().lower()
            if level in self.config.llm.thinking_budgets:
                self._thinking_level = level
            await self._send_json(
                {
                    "type": "thinking_level",
                    "level": self._thinking_level,
                    "budget_tokens": self.config.llm.thinking_budgets.get(self._thinking_level, 0),
                }
            )
        elif msg_type == "start_interview":
            await self.handle_start_interview()

    def _feed_asr(self, pcm16_bytes: bytes, *, schedule_partial: bool = True) -> None:
        """Buffer audio for ASR and schedule off-loop decodes for captions and long tails.

        A continuous talker can go tens of seconds between real pauses, so once the
        uncommitted tail reaches `asr.max_segment_s` a background task decodes and freezes its
        oldest part. Every other decode (partial, speculative, final) then starts from that
        prefix instead of decoding the whole monologue, and stays inside the warmed buckets.
        """
        if not pcm16_bytes:
            return
        self.asr.accept_pcm16(pcm16_bytes)
        if (
            self.asr.uncommitted_ms >= self.config.asr.max_segment_s * 1000.0
            and (self._segment_task is None or self._segment_task.done())
        ):
            self._segment_task = self._spawn_task(self._freeze_asr_segment(self._utterance_id))
        buffered_ms = self.asr.buffered_ms
        if (
            schedule_partial
            and buffered_ms - self._partial_at_ms >= self.config.asr.partial_interval_ms
            and (self._partial_task is None or self._partial_task.done())
        ):
            self._partial_at_ms = buffered_ms
            self._partial_task = self._spawn_task(self._run_partial(self._utterance_id))

    async def _freeze_asr_segment(self, utterance_id: int) -> None:
        """Decode a bounded prefix of a long tail off-loop (see asr.max_segment_s)."""
        await asyncio.to_thread(
            self.asr.freeze_long_tail, lambda: utterance_id != self._utterance_id
        )

    async def _run_partial(self, utterance_id: int) -> None:
        partial = await asyncio.to_thread(self.asr.transcribe, lambda: utterance_id != self._utterance_id)
        if (
            self._closed
            or utterance_id != self._utterance_id
            or not partial
            or partial == self._last_partial_transcript
        ):
            return
        self._last_partial_transcript = partial
        await self._send_json(
            {
                "type": "user_transcript",
                "text": partial,
                "is_final": False,
                "epoch": self.epoch_counter.current,
            }
        )
        # An explicit visual question surfaced in the live partial: prefill the current camera
        # frame into the engine's prompt cache now, while the user finishes the sentence.
        if self._utterance_visual_primed != utterance_id and is_explicit_visual_query(partial):
            freshest = self._freshest_frame_jpeg()
            if freshest is not None:
                self._utterance_visual_primed = utterance_id
                try:
                    token = await self.engine.prime_visual(freshest)
                except Exception as exc:
                    logger.debug("early prime_visual failed: %s", exc)
                    token = None
                if token is not None:
                    self._primed_frames[token] = (
                        self._latest_keyframe_id,
                        self._latest_keyframe_emb,
                        time.perf_counter_ns(),
                    )
                    while len(self._primed_frames) > 8:
                        self._primed_frames.pop(next(iter(self._primed_frames)))

    def _invalidate_asr_utterance(self) -> None:
        """Invalidate in-flight decodes of an utterance whose audio a finalize already took."""
        self._utterance_id += 1
        self._partial_at_ms = 0.0
        self._last_partial_transcript = ""

    def _reset_asr_utterance(self) -> None:
        """Drop the buffered utterance and invalidate in-flight partial decodes."""
        self.asr.reset()
        self._invalidate_asr_utterance()

    def _start_speculation(self) -> None:
        """Start ASR -> LLM -> TTS for the utterance so far; audio is held until commit."""
        self._spec_epoch = max(self._spec_epoch, self.epoch_counter.current) + 1
        spec = _Speculation(epoch=self._spec_epoch, started_ns=time.perf_counter_ns())
        self._spec = spec
        spec.task = self._spawn_task(self._run_speculation(spec))

    async def _run_speculation(self, spec: _Speculation) -> None:
        try:
            # Skipped if the user resumed speaking (or a newer pause took over) while queued
            transcript, spec.extent = await asyncio.to_thread(self.asr.transcribe_extent, lambda: spec.cancelled)
            if transcript:
                spec.request = self._build_turn_request(
                    epoch=spec.epoch,
                    user_transcript=transcript,
                )
            spec.transcript = transcript
        finally:
            spec.transcript_ns = time.perf_counter_ns()
            spec.transcript_ready.set()
        try:
            if spec.request is not None:
                async for chunk in self.engine.stream_response(spec.request):
                    spec.queue.put_nowait(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            spec.queue.put_nowait(exc)
        finally:
            spec.queue.put_nowait(None)

    def _cancel_speculation(self) -> asyncio.Task[Any] | None:
        """Cancel the held speculative reply and return its task so callers can await teardown."""
        spec = self._spec
        self._spec = None
        if spec is not None:
            spec.cancelled = True
        if spec is not None and spec.task is not None and not spec.task.done():
            spec.task.cancel()
            return spec.task
        return None

    @staticmethod
    async def _drain_speculation(spec: _Speculation) -> AsyncIterator[Any]:
        while True:
            item = await spec.queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def _flush_pre_roll_into_turn(self) -> None:
        if not self._pre_roll_pcm:
            return
        for pre in self._pre_roll_pcm:
            if len(self._speech_chunks) < self._max_turn_chunks:
                self._speech_chunks.append(pre)
            self._feed_asr(pre)
        self._pre_roll_pcm.clear()

    async def handle_audio_frame(self, pcm16_bytes: bytes, *, epoch: int = 0) -> None:
        """Run one 32 ms mic frame through VAD, barge-in, turn buffering, and ASR."""
        if self._closed or not pcm16_bytes:
            return

        vad_event: VADEvent = self.vad.process_frame(pcm16_bytes, epoch=self.epoch_counter.current)
        self.profiler.record("vad_ms", vad_event.latency_ms)
        state_changed = vad_event.state != self._last_vad_state
        self._last_vad_state = vad_event.state
        if vad_event.is_speech or state_changed or (self._vad_silent_skip % 3 == 0):
            await self._send_json(
                {
                    "type": "vad",
                    "is_speech": vad_event.is_speech,
                    "probability": vad_event.probability,
                    "state": vad_event.state,
                }
            )
        self._vad_silent_skip = 0 if vad_event.is_speech else (self._vad_silent_skip + 1)

        # Stage 2 speaker verification keeps collecting after Stage 1 silenced the agent.
        if vad_event.is_speech and not self.barge_in.agent_speaking:
            self.barge_in.feed_audio_for_stage2(pcm16_bytes)

        # Evaluate Tri-Modal Barge-In whenever agent is speaking
        if self.barge_in.agent_speaking:
            # In Speaker-Safe Mode, suppress acoustic-only triggers when face is absent
            if self._speaker_safe_mode and (
                self._latest_face is None or not self._latest_face.face_present
            ):
                if not self._speech_chunks:
                    self._pre_roll_pcm.append(pcm16_bytes)
                return
            cur_epoch = self.epoch_counter.current
            played_ms = self._played_ms(cur_epoch)
            samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            frame_rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
            reference_rms = self._echo_reference.reference_for_mic(
                time.perf_counter(), frame_rms
            )
            barge_event = await self.barge_in.process_step(
                vad_event=vad_event,
                face_state=self._latest_face,
                audio_pcm16=pcm16_bytes,
                played_ms=played_ms,
                reference_rms=reference_rms,
            )
            if barge_event is not None:
                self._cancel_speculation()
                self._reset_asr_utterance()
                self._silence_onset_ns = 0
                self._last_speech_ns = time.perf_counter_ns()
                self._speech_chunks.clear()
                self._seed_continuation()
                self._flush_pre_roll_into_turn()
                self.presence.begin_utterance()
                self._speech_chunks.append(pcm16_bytes)
                self._speech_frames_count = 1
                self._feed_asr(pcm16_bytes)
                await self._emit_barge_in_event(barge_event)
                return
            if not self._speech_chunks:
                self._pre_roll_pcm.append(pcm16_bytes)
            return

        if vad_event.is_speech:
            # User kept talking: any reply pre-generated for the pause is now stale, but its
            # transcript of everything before a real pause stays valid; freeze it so the
            # end-of-turn decode only covers the speech after this pause.
            spec = self._spec
            if (
                spec is not None
                and spec.transcript
                and spec.transcript_ready.is_set()
                and self._silence_onset_ns
                and (time.perf_counter_ns() - self._silence_onset_ns) / 1e6 >= self.config.asr.segment_pause_ms
            ):
                self.asr.commit_prefix(spec.transcript, spec.extent)
            self._cancel_speculation()
            self._silence_onset_ns = 0
            self._last_speech_ns = time.perf_counter_ns()
            if not self._speech_chunks:
                self.presence.begin_utterance()
                self._flush_pre_roll_into_turn()
            if len(self._speech_chunks) >= self._max_turn_chunks:
                # Roll the turn buffer instead of freezing it on the first 32 s: Smart Turn
                # always sees the latest audio, while ASR keeps the whole utterance.
                del self._speech_chunks[0]
            self._speech_chunks.append(pcm16_bytes)
            self._speech_frames_count += 1
            # Only schedule a new live partial decode on confident speech: during low-confidence
            # hysteresis-release frames right before silence the decode lock must stay free for
            # the speculative transcript that starts shortly after.
            self._feed_asr(
                pcm16_bytes,
                schedule_partial=vad_event.probability >= self.config.vad.threshold,
            )
            self._speaker_pending_pcm.append(pcm16_bytes)
            if self._speaker_task is None or self._speaker_task.done():
                batch = b"".join(self._speaker_pending_pcm)
                self._speaker_pending_pcm.clear()
                self._speaker_task = self._spawn_task(
                    self._run_speaker_step(batch, self.epoch_counter.current)
                )
            if (
                self.asr.buffered_ms >= self._max_turn_chunks * 32.0
                and (self._eou_task is None or self._eou_task.done())
            ):
                # A monologue that never pauses must still be answered: 32 s of buffered turn
                # audio is a turn here even if Smart Turn stays unsure at every short pause.
                # The ASR buffer survives aborted pause commits, so this cap cannot be reset
                # by a pause that the user then talked over.
                self._last_eou_eval_ns = time.perf_counter_ns()
                self._eou_task = self._spawn_task(
                    self._evaluate_and_commit_eou(
                        audio_snapshot=b"".join(self._speech_chunks),
                        silence_duration_ms=0.0,
                        speech_duration_ms=float(self.asr.buffered_ms),
                        vad_ms=vad_event.latency_ms,
                        epoch=self.epoch_counter.current,
                        force=True,
                    )
                )
        elif self._speech_chunks:
            # Keep continuous natural audio (including inter-word pauses) flowing to ASR & turn buffer
            if len(self._speech_chunks) >= self._max_turn_chunks:
                del self._speech_chunks[0]
            self._speech_chunks.append(pcm16_bytes)
            # No live-caption decode during pauses: the GPU goes to the speculative transcript
            self._feed_asr(pcm16_bytes, schedule_partial=False)

            now_ns = time.perf_counter_ns()
            if self._silence_onset_ns == 0:
                self._silence_onset_ns = now_ns
            if (
                self._spec is None
                and self.config.speculation.enabled
                and vad_event.silence_duration_ms >= self.config.speculation.start_silence_ms
            ):
                self._start_speculation()
            if vad_event.silence_duration_ms < self.config.turn_detector.fast_commit_silence_ms:
                return
            if (now_ns - self._last_eou_eval_ns) < 64_000_000:
                return
            if self._eou_task is not None and not self._eou_task.done():
                return

            self._last_eou_eval_ns = now_ns
            audio_snapshot = b"".join(self._speech_chunks)
            speech_dur = (
                vad_event.speech_duration_ms
                if vad_event.speech_duration_ms > 0.0
                else 32.0 * self._speech_frames_count
            )
            self._eou_task = self._spawn_task(
                self._evaluate_and_commit_eou(
                    audio_snapshot=audio_snapshot,
                    silence_duration_ms=vad_event.silence_duration_ms,
                    speech_duration_ms=speech_dur,
                    vad_ms=vad_event.latency_ms,
                    epoch=self.epoch_counter.current,
                )
            )
        else:
            self._pre_roll_pcm.append(pcm16_bytes)

    async def _run_speaker_step(self, pcm_batch: bytes, epoch: int) -> None:
        if self._closed or not pcm_batch:
            return
        try:
            def _eval() -> SpeakerIDEvent | None:
                frame_bytes = self.config.audio.frame_samples * 2
                last_ev: SpeakerIDEvent | None = None
                for off in range(0, len(pcm_batch), frame_bytes):
                    chunk = pcm_batch[off : off + frame_bytes]
                    if chunk:
                        ev = self.speaker_tracker.push_speech_frame(
                            chunk, epoch=epoch, is_speech=True
                        )
                        if ev is not None:
                            last_ev = ev
                return last_ev

            spk_ev = await asyncio.to_thread(_eval)
            if spk_ev is not None and not self._closed:
                self.context.update_speaker_state(spk_ev)
                await self._send_json(
                    {
                        "type": "speaker_id",
                        "status": spk_ev.status,
                        "score": spk_ev.score,
                        "enrolled": spk_ev.speaker_enrolled,
                    }
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Background speaker step error: %s", exc)

    async def _evaluate_and_commit_eou(
        self,
        *,
        audio_snapshot: bytes,
        silence_duration_ms: float,
        speech_duration_ms: float,
        vad_ms: float,
        epoch: int,
        force: bool = False,
    ) -> None:
        if self._closed or (self._silence_onset_ns == 0 and not force):
            return
        try:
            if force:
                # The monologue cap: no pause decided this, so skip Smart Turn (its input is a
                # rolling window by now) and end the turn with everything transcribed so far.
                turn_ev = TurnCommitEvent(
                    epoch=epoch,
                    is_turn_complete=True,
                    probability=1.0,
                    eou_reason="max_turn_speech",
                    audio_pcm16=audio_snapshot,
                    transcript_hint="",
                    mouth_closed=False,
                    latency_ms=0.0,
                )
                if self._closed or not self.epoch_counter.is_valid(epoch) or not self._speech_chunks:
                    return
            else:
                t_eou0 = time.perf_counter_ns()
                turn_ev = await asyncio.to_thread(
                    self.turn_detector.evaluate,
                    audio_snapshot,
                    silence_duration_ms=silence_duration_ms,
                    speech_duration_ms=speech_duration_ms,
                    face_state=self._latest_face,
                    epoch=epoch,
                )
                self.profiler.record("smart_turn_ms", (time.perf_counter_ns() - t_eou0) / 1_000_000.0)

                # Abort if user resumed speaking or session closed while EOU evaluated off-loop
                if not turn_ev.is_turn_complete or self._closed or self._silence_onset_ns == 0 or not self._speech_chunks:
                    return

            commit_ns = time.perf_counter_ns()
            speech_end_ns = self._last_speech_ns or self._silence_onset_ns
            # End-of-utterance latency: last speech frame -> turn committed
            eou_ms = (commit_ns - speech_end_ns) / 1_000_000.0
            self._speech_chunks.clear()
            self._speech_frames_count = 0
            self._pre_roll_pcm.clear()
            self._silence_onset_ns = 0
            self.vad.reset_states()

            # Adopt the reply pre-generated during this pause; its transcript covers every
            # speech frame of the turn because any later speech frame would have cancelled it.
            spec = self._spec
            self._spec = None
            final_transcript = ""
            if spec is not None:
                try:
                    await asyncio.wait_for(
                        spec.transcript_ready.wait(), timeout=SPEC_TRANSCRIPT_TIMEOUT_S
                    )
                except TimeoutError:
                    logger.warning(
                        "Speculative transcript did not finish within %.1fs; using final ASR pass",
                        SPEC_TRANSCRIPT_TIMEOUT_S,
                    )
                    spec.cancelled = True
                    if spec.task is not None:
                        spec.task.cancel()
                    spec = None
                if spec is not None:
                    # The speculative ASR decode runs off-loop; if the user resumed speaking or
                    # a barge-in advanced the epoch, this pause was not the turn end.
                    if (
                        self._closed
                        or not self.epoch_counter.is_valid(epoch)
                        or self._speech_chunks
                        or self._silence_onset_ns != 0
                    ):
                        if spec.task is not None:
                            spec.task.cancel()
                        return
                    final_transcript = spec.transcript
                    if final_transcript:
                        self._reset_asr_utterance()
                    else:
                        if spec.task is not None:
                            spec.task.cancel()
                        spec = None
            if spec is None:
                if not force and (
                    self._closed
                    or not self.epoch_counter.is_valid(epoch)
                    or self._speech_chunks
                    or self._silence_onset_ns != 0
                ):
                    return
                # Detach on the event loop (fast) so audio fed while the decode runs belongs to
                # the next utterance; the decode itself must never be an unbounded wait: a
                # slow GPU commits the best available partial instead of wedging this task,
                # which would also block every later end-of-turn check.
                detached = self.asr.detach(self.asr.generation)
                if detached is None:
                    final_transcript = self._last_partial_transcript
                else:
                    try:
                        final_transcript = await asyncio.wait_for(
                            asyncio.to_thread(self.asr.decode_detached, detached),
                            timeout=ASR_FINALIZE_TIMEOUT_S,
                        ) or self._last_partial_transcript
                    except TimeoutError:
                        logger.warning(
                            "Final ASR pass did not finish within %.1fs; committing the live partial",
                            ASR_FINALIZE_TIMEOUT_S,
                        )
                        final_transcript = self._last_partial_transcript
                if self._speech_chunks:
                    # Speech arrived during the decode: it is already in the fresh engine
                    # buffer, so invalidate the old utterance without clearing it. The words
                    # just decoded belong to the continuing turn; keep them as a prefix so the
                    # abandoned commit does not drop them from the final transcript.
                    if not force:
                        self.asr.seed_prefix(final_transcript)
                    self._invalidate_asr_utterance()
                else:
                    self._reset_asr_utterance()
            asr_ms = (time.perf_counter_ns() - commit_ns) / 1_000_000.0

            # The ASR pass runs off-loop; a barge-in or new speech during it invalidates the
            # commit. A forced monologue commit owns the turn it snapshotted, so later speech
            # is the next turn instead of a reason to drop this transcript.
            if self._closed or not self.epoch_counter.is_valid(epoch):
                return
            if not force and self._speech_chunks:
                return
            transcript_text = final_transcript.strip() or turn_ev.transcript_hint
            if speech_duration_ms < 220.0 and not transcript_text:
                logger.debug(
                    "Ignoring stray noise burst (speech=%.1fms, empty transcript)",
                    speech_duration_ms,
                )
                return
            if transcript_text:
                await self._send_json(
                    {
                        "type": "user_transcript",
                        "text": transcript_text,
                        "is_final": True,
                        "epoch": self.epoch_counter.current,
                    }
                )
            if self._closed or not self.epoch_counter.is_valid(epoch):
                return
            if not force and self._speech_chunks:
                return
            self.presence.end_utterance(speech_end_ns)
            await self._launch_turn_inference(
                user_audio_pcm16=turn_ev.audio_pcm16,
                user_transcript=transcript_text,
                vad_ms=vad_ms,
                eou_ms=eou_ms,
                asr_ms=asr_ms,
                speech_end_ns=speech_end_ns,
                speculation=spec,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Background EOU evaluation error: %s", exc)

    async def handle_video_frame(
        self,
        frame_data: bytes | np.ndarray,
        *,
        epoch: int = 0,
        is_rgb: bool = False,
        capture_ts_ms: float | None = None,
    ) -> None:
        """Queue the freshest camera frame for the vision worker (latest frame wins)."""
        if self._closed:
            return
        received_ns = time.perf_counter_ns()
        wall_ms = time.time() * 1000.0
        if capture_ts_ms is not None:
            # Camera encode + network transit, measured before any server work starts.
            self.profiler.record("vision_transport_ms", max(0.0, wall_ms - capture_ts_ms))
        # Keep the newest frame for the VLM; a raw WebRTC frame is encoded lazily on a turn.
        if isinstance(frame_data, (bytes, bytearray, memoryview)):
            self._latest_frame_jpeg = bytes(frame_data)
            self._latest_frame_array = None
        else:
            self._latest_frame_array = frame_data
            self._latest_frame_jpeg = None
        # Only a client capture timestamp is meaningful here; raw WebRTC frames carry none.
        self._latest_frame_ts_ms = float(capture_ts_ms) if capture_ts_ms is not None else 0.0

        # Latest-frame-wins (drop-oldest): a frame still waiting when a newer one arrives is
        # discarded, so vision never creates audio/VAD backpressure and never draws an old pose.
        if self._pending_video is not None:
            self.profiler.increment("vision_frames_superseded")
        self._pending_video = (
            frame_data,
            self.epoch_counter.current,
            is_rgb,
            capture_ts_ms,
            received_ns,
        )
        self._video_event.set()
        if self._video_worker_task is None or self._video_worker_task.done():
            await self._process_one_video_frame()

    async def _video_worker_loop(self) -> None:
        try:
            while not self._closed:
                await self._video_event.wait()
                self._video_event.clear()
                await self._process_one_video_frame()
        except asyncio.CancelledError:
            raise

    async def _process_one_video_frame(self) -> None:
        item = self._pending_video
        if item is None or self._closed:
            return
        self._pending_video = None
        frame_data, frame_epoch, is_rgb, capture_ts_ms, received_ns = item

        queue_ms = (time.perf_counter_ns() - received_ns) / 1e6
        if queue_ms > VIDEO_STALE_QUEUE_MS:
            # Vision fell behind: skip this frame rather than spend CPU on an already stale pose.
            self.profiler.increment("vision_frames_skipped")
            self.profiler.record("vision_skipped_queue_ms", queue_ms)
            return
        self.profiler.record("vision_queue_ms", queue_ms)

        loop = asyncio.get_running_loop()
        bgr, frame_is_rgb, face_ev, timings = await loop.run_in_executor(
            self._vision_executor,
            self._decode_and_extract_face_sync,
            frame_data,
            frame_epoch,
            is_rgb,
        )
        for name, value in timings.items():
            self.profiler.record(f"vision_{name}_ms", value)

        if face_ev is not None:
            self._latest_face = face_ev
            self.context.update_face_state(face_ev)
            # Pose first: presence bookkeeping can take the JSON send lock (HUD messages) and,
            # on an event, launch a proactive turn; both would delay the payload the camera
            # overlay is waiting for.
            await self._send_face_state(face_ev, capture_ts_ms)
            if capture_ts_ms is not None:
                # Camera age once the overlay payload has been handed to the transport; the
                # keyframe filter below may run for a while longer on this same frame.
                self.profiler.record(
                    "vision_lag_ms", max(0.0, time.time() * 1000.0 - capture_ts_ms)
                )
            await self._on_face_presence(face_ev)

        keyframe: KeyframeEvent | None = None
        if bgr is not None:
            # The keyframe filter can afford to trail the pose by its own runtime: only the
            # turn/VLM path consumes it, while the overlay waits on the landmarks above.
            keyframe, timings = await loop.run_in_executor(
                self._vision_executor,
                self._filter_frame_sync,
                bgr,
                frame_epoch,
                frame_is_rgb,
            )
            for name, value in timings.items():
                self.profiler.record(f"vision_{name}_ms", value)

        if keyframe is not None:
            self._latest_keyframe_id = int(keyframe.frame_id)
            self._latest_keyframe_emb = keyframe.embedding
            keyframes = self.visual_buffer.get_keyframes()
            self.context.update_keyframes(keyframes)
            self.profiler.record("visual_frame_drop_pct", keyframe.drop_rate_pct)
            self.profiler.record("token_savings_pct", keyframe.token_savings_pct)
            await self._send_keyframe(keyframe, capture_ts_ms)
            if self._scene_changed_since_last_image():
                token = await self.engine.prime_visual(keyframe.jpeg_bytes)
                if token is not None:
                    # The engine holds this exact frame for the next prompt; retain its
                    # identity so the gate compares later keyframes against it, not the newest.
                    self._primed_frames[token] = (
                        int(keyframe.frame_id),
                        keyframe.embedding,
                        time.perf_counter_ns(),
                    )
                    while len(self._primed_frames) > 8:
                        self._primed_frames.pop(next(iter(self._primed_frames)))

    async def _send_face_state(
        self, face_ev: FaceStateEvent, capture_ts_ms: float | None
    ) -> None:
        started_ns = time.perf_counter_ns()
        payload: dict[str, Any] = {
            "type": "face_state",
            "frame_ts_ms": capture_ts_ms,
            "face_present": face_ev.face_present,
            "face_count": face_ev.face_count,
            "gaze_direction": face_ev.gaze_direction,
            "yaw": face_ev.yaw,
            "pitch": face_ev.pitch,
            "roll": face_ev.roll,
            "mouth_state": face_ev.mouth_state,
            "jaw_open": face_ev.jaw_open,
            "mar": face_ev.mar,
            "lip_motion_energy": face_ev.lip_motion_energy,
            "context_tag": face_ev.context_tag,
        }
        if self._overlay_geometry:
            # Landmark geometry is the bulk of this payload and only the camera overlay uses it.
            payload.update(
                {
                    "bbox": face_ev.bbox,
                    "left_eye": face_ev.left_eye,
                    "right_eye": face_ev.right_eye,
                    "left_iris": face_ev.left_iris,
                    "right_iris": face_ev.right_iris,
                    "nose_tip": face_ev.nose_tip,
                    "mouth_box": face_ev.mouth_box,
                    "mouth_points": face_ev.mouth_points,
                    "landmarks_subset": face_ev.landmarks_subset,
                }
            )
        await self._send_json(payload)
        self.profiler.record(
            "vision_face_send_ms", (time.perf_counter_ns() - started_ns) / 1e6
        )

    async def _send_keyframe(self, keyframe: KeyframeEvent, capture_ts_ms: float | None) -> None:
        started_ns = time.perf_counter_ns()
        payload = {
            "type": "keyframe",
            "frame_ts_ms": capture_ts_ms,
            "frame_id": keyframe.frame_id,
            "jpeg_b64": base64.b64encode(keyframe.jpeg_bytes).decode("ascii"),
            "dhash_distance": keyframe.dhash_distance,
            "ssim_score": keyframe.ssim_score,
            "drop_rate_pct": keyframe.drop_rate_pct,
            "token_savings_pct": keyframe.token_savings_pct,
            "frames_kept": self.visual_buffer.frames_kept,
            "frames_received": self.visual_buffer.frames_received,
        }
        await self._send_json(payload)
        self.profiler.record(
            "vision_keyframe_send_ms", (time.perf_counter_ns() - started_ns) / 1e6
        )

    def _decode_and_extract_face_sync(
        self,
        frame_data: bytes | np.ndarray,
        epoch: int,
        is_rgb: bool,
    ) -> tuple[np.ndarray | None, bool, FaceStateEvent | None, dict[str, float]]:
        """Decode the JPEG once and run MediaPipe landmarks on the decoded frame.

        The decoded frame is reused by the keyframe filter, which runs afterwards so the pose
        the camera overlay draws is not held back by keyframe selection.
        """
        timings: dict[str, float] = {"decode": 0.0, "face": 0.0}
        bgr = frame_data
        frame_is_rgb = is_rgb
        if isinstance(frame_data, (bytes, bytearray, memoryview)):
            start_ns = time.perf_counter_ns()
            buf = np.frombuffer(frame_data, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            timings["decode"] = (time.perf_counter_ns() - start_ns) / 1e6
            frame_is_rgb = False
            if bgr is None:
                return None, frame_is_rgb, None, timings

        start_ns = time.perf_counter_ns()
        face_ev = self.face_extractor.process_frame(bgr, epoch=epoch, is_rgb=frame_is_rgb)
        timings["face"] = (time.perf_counter_ns() - start_ns) / 1e6
        return bgr, frame_is_rgb, face_ev, timings

    def _filter_frame_sync(
        self, bgr: np.ndarray, epoch: int, is_rgb: bool
    ) -> tuple[KeyframeEvent | None, dict[str, float]]:
        """Run keyframe selection on a frame decoded by `_decode_and_extract_face_sync`."""
        timings: dict[str, float] = {"filter": 0.0}
        start_ns = time.perf_counter_ns()
        keyframe = self.visual_buffer.process_frame(bgr, epoch=epoch, is_rgb=is_rgb)
        timings["filter"] = (time.perf_counter_ns() - start_ns) / 1e6
        for name, value in self.visual_buffer.last_timings_ms.items():
            timings[f"filter_{name}"] = value
        return keyframe, timings

    def _freshest_frame_jpeg(self) -> bytes | None:
        """Latest camera frame as JPEG (raw WebRTC frames are encoded on first use)."""
        if self._latest_frame_jpeg is None and self._latest_frame_array is not None:
            ok, enc = cv2.imencode(
                ".jpg",
                self._latest_frame_array,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.vision.jpeg_quality)],
            )
            self._latest_frame_array = None
            if ok:
                self._latest_frame_jpeg = enc.tobytes()
        return self._latest_frame_jpeg

    async def _on_face_presence(self, face_ev: FaceStateEvent) -> None:
        """Debounce this frame into presence events, HUD updates, and welcome-back turns."""
        if not self.config.presence.enabled:
            return
        await self._handle_presence_events(self.presence.observe(face_ev))

    async def _handle_presence_events(self, events: list[PresenceEvent]) -> None:
        snapshot = self.presence.snapshot()
        if not snapshot.present:
            state = "absent"
        elif snapshot.multiple_faces:
            state = "multiple_faces"
        elif snapshot.looking_at_camera:
            state = "looking"
        else:
            state = "looking_away"
        if events or state != self._presence_hud_state:
            self._presence_hud_state = state
            await self._send_json(
                {
                    "type": "presence",
                    "state": state,
                    "event": events[-1].kind if events else None,
                    "present": snapshot.present,
                    "looking_at_camera": snapshot.looking_at_camera,
                    "absent_for_s": round(snapshot.absent_for_s, 1),
                    "away_for_s": round(snapshot.away_for_s, 1),
                    "face_count": snapshot.face_count,
                    "multiple_faces": snapshot.multiple_faces,
                    "multiple_faces_for_s": round(snapshot.multiple_faces_for_s, 1),
                    "away_direction": snapshot.away_direction,
                }
            )
        for event in events:
            self.profiler.increment(f"presence_{event.kind}")
            if event.kind in ("looked_back", "left_view"):
                self._away_prompted = False
            if event.kind in ("multiple_faces_cleared", "left_view"):
                self._multi_face_prompted = False
            if event.kind == "returned" and self._absence_prompted:
                self._absence_prompted = False
                if self.config.presence.proactive and (
                    self._welcome_task is None or self._welcome_task.done()
                ):
                    self._welcome_task = self._spawn_task(self._welcome_back_after_return(event))

    async def _presence_watch_loop(self) -> None:
        """Tick presence timeouts while frames stall and ask once after a long absence."""
        try:
            while not self._closed:
                await asyncio.sleep(0.5)
                if self._closed:
                    return
                events = self.presence.poll()
                if events:
                    await self._handle_presence_events(events)
                if not await self._maybe_prompt_absence():
                    if not await self._maybe_prompt_multiple_faces():
                        await self._maybe_prompt_looking_away()
        except asyncio.CancelledError:
            raise

    async def _maybe_prompt_absence(self) -> bool:
        """Speak once when the candidate has been out of view long enough and everyone is idle."""
        if not self.config.presence.proactive or self._absence_prompted or self._closed:
            return False
        if not self._interview_started or not self.presence.ever_seen:
            return False
        snapshot = self.presence.snapshot()
        if snapshot.present or snapshot.absent_for_s < self.config.presence.prompt_absent_after_s:
            return False
        if not self._agent_idle():
            return False
        self._absence_prompted = True
        seconds = max(1, int(round(snapshot.absent_for_s)))
        await self._launch_proactive_turn(
            f"[Event: the candidate left the camera view {seconds} s ago and has not spoken]"
        )
        return True

    async def _maybe_prompt_multiple_faces(self) -> bool:
        """Check in once when more than one face stays visible on camera while everyone is idle."""
        if not self.config.presence.proactive or self._multi_face_prompted or self._closed:
            return False
        if not self._interview_started or not self.presence.ever_seen:
            return False
        snapshot = self.presence.snapshot()
        if (
            not snapshot.present
            or not snapshot.multiple_faces
            or snapshot.multiple_faces_for_s < self.config.presence.prompt_multi_face_after_s
        ):
            return False
        now_ns = time.perf_counter_ns()
        if (
            self._last_multi_face_prompt_ns
            and (now_ns - self._last_multi_face_prompt_ns)
            < int(self.config.presence.multi_face_prompt_cooldown_s * 1e9)
        ):
            return False
        if not self._agent_idle():
            return False
        self._multi_face_prompted = True
        self._last_multi_face_prompt_ns = now_ns
        self.profiler.increment("presence_proactive_multi_face")
        seconds = max(1, int(round(snapshot.multiple_faces_for_s)))
        people = max(2, int(snapshot.face_count))
        await self._launch_proactive_turn(
            f"[Event: {people} people have been visible on camera for {seconds} s]"
        )
        return True

    async def _maybe_prompt_looking_away(self) -> bool:
        """Check in once when the candidate has looked away from the screen for a while."""
        if not self.config.presence.proactive or self._away_prompted or self._closed:
            return False
        if not self._interview_started or not self.presence.ever_seen:
            return False
        snapshot = self.presence.snapshot()
        if (
            not snapshot.present
            or snapshot.looking_at_camera
            or snapshot.away_for_s < self.config.presence.prompt_away_after_s
        ):
            return False
        now_ns = time.perf_counter_ns()
        if (
            self._last_away_prompt_ns
            and (now_ns - self._last_away_prompt_ns)
            < int(self.config.presence.away_prompt_cooldown_s * 1e9)
        ):
            return False
        if not self._agent_idle():
            return False
        self._away_prompted = True
        self._last_away_prompt_ns = now_ns
        self.profiler.increment("presence_proactive_away")
        seconds = max(1, int(round(snapshot.away_for_s)))
        if snapshot.away_direction in ("looking_left", "looking_right"):
            event_text = (
                f"[Event: the candidate has been looking off to the side for {seconds} s]"
            )
        else:
            event_text = (
                f"[Event: the candidate has been looking away from the screen for {seconds} s]"
            )
        await self._launch_proactive_turn(event_text)
        return True

    async def _welcome_back_after_return(self, event: PresenceEvent) -> None:
        """Welcome the candidate back once, unless they start talking or a reply is in progress."""
        turn_index_at_return = self._turn_index
        try:
            await asyncio.sleep(self.config.presence.welcome_back_delay_s)
            if self._closed or not self._agent_idle():
                return
            if self._last_speech_ns >= event.at_ns or self._turn_index != turn_index_at_return:
                return
            if not self.presence.snapshot().present:
                return
            seconds = max(1, int(round(event.duration_s)))
            await self._launch_proactive_turn(
                f"[Event: the candidate just came back into view after {seconds} s away]"
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Welcome-back turn error: %s", exc)

    async def _launch_proactive_turn(self, event_text: str) -> int:
        return await self._launch_turn_inference(
            user_audio_pcm16=b"",
            user_transcript=event_text,
            vad_ms=0.0,
            eou_ms=0.0,
            proactive=True,
        )

    def _agent_idle(self) -> bool:
        """True only when no reply, user speech, end-of-turn evaluation, or speculation is active."""
        task = self._inference_task
        if task is not None and not task.done():
            return False
        if self.barge_in.agent_speaking:
            return False
        if self._speech_chunks or self._last_vad_state == "USER_SPEAKING":
            return False
        if self._eou_task is not None and not self._eou_task.done():
            return False
        return self._spec is None

    async def handle_text_turn(self, text: str) -> int:
        """Start an inference turn from an explicit text prompt (useful for HUD/tests)."""
        generating = self._inference_task is not None and not self._inference_task.done()
        if generating or self.barge_in.agent_speaking:
            cur = self.epoch_counter.current
            await self.handle_client_barge_in(
                epoch=cur,
                played_ms=self._played_ms(cur),
            )
        return await self._launch_turn_inference(
            user_audio_pcm16=b"",
            user_transcript=text,
            vad_ms=0.0,
            eou_ms=0.0,
        )

    async def handle_client_barge_in(
        self,
        *,
        epoch: int,
        played_ms: float,
        requested_new_epoch: int | None = None,
    ) -> BargeInEvent:
        """Immediate <15ms barge-in handler triggered by client or text turn interruption."""
        t0 = time.perf_counter_ns()
        target_epoch = self._active_inference_epoch if self._active_inference_epoch is not None else epoch

        new_epoch = self.epoch_counter.next()
        if requested_new_epoch is not None and requested_new_epoch > new_epoch:
            self.epoch_counter.reset(requested_new_epoch)
            new_epoch = requested_new_epoch

        self.barge_in.set_agent_speaking(False)
        self._reset_reference()
        self.vad.mark_interrupted()
        self._cancel_speculation()
        self._reset_asr_utterance()
        self._speech_chunks.clear()
        self._speech_frames_count = 0
        self._pre_roll_pcm.clear()
        self._silence_onset_ns = 0
        self._last_speech_ns = time.perf_counter_ns()

        await self._cancel_active_inference(target_epoch=target_epoch)
        self.bus.purge_stale_epoch(new_epoch)

        truncated_text = self._reconcile_interruption(target_epoch, played_ms)
        self._seed_continuation()
        cutoff_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        self.profiler.record("barge_in_cutoff_ms", cutoff_ms)
        self.profiler.increment("barge_in_triggered", 1)

        event = BargeInEvent(
            epoch=new_epoch,
            previous_epoch=target_epoch,
            stage=1,
            reason="client_barge_in",
            played_ms=float(played_ms),
            mouth_state=self._latest_face.mouth_state if self._latest_face else "mouth_closed",
            face_present=self._latest_face.face_present if self._latest_face else False,
            cutoff_latency_ms=round(cutoff_ms, 3),
        )
        await self._emit_barge_in_event(event, truncated_text=truncated_text)
        return event

    async def _on_server_barge_in_cancel(self, new_epoch: int, played_ms: float) -> None:
        target_epoch = self._active_inference_epoch if self._active_inference_epoch is not None else (new_epoch - 1)
        # The client flushes its playback buffer on this barge-in: the reply reference is stale.
        self._reset_reference()
        await self._cancel_active_inference(target_epoch=target_epoch)
        self.vad.mark_interrupted()
        truncated_text = self._reconcile_interruption(target_epoch, played_ms)
        await self._send_json(
            {
                "type": "transcript",
                "role": "assistant",
                "epoch": target_epoch,
                "text": _heard_text(truncated_text),
                "is_delta": False,
                "interrupted": True,
            }
        )

    def _played_ms(self, epoch: int) -> float:
        """Reply audio played so far: sent/acknowledged ms, capped by wall-clock playback time.

        Speculative replies are sent in a burst, so the sent position can run far ahead of the
        speaker; playback can never exceed the time elapsed since the first audio byte.
        """
        start_ns = self._audio_start_ns_by_epoch.get(epoch)
        if start_ns is None:
            return 0.0
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return min(self._played_ms_by_epoch.get(epoch, 0.0), elapsed_ms)

    def _reconcile_interruption(self, epoch: int, played_ms: float) -> str:
        """Truncate the interrupted reply to what was heard and return the heard text.

        If nothing was heard, the committed utterance was a mid-sentence pause: retract the
        exchange from history and keep its audio so the continuation is transcribed and
        answered together with it as one turn.
        """
        turn_epoch, turn_audio = self._last_turn_audio
        if played_ms < UNHEARD_REPLY_MS and turn_epoch == epoch and turn_audio:
            self.context.retract_exchange(epoch)
            self._continuation_audio = turn_audio
            return ""
        return self.context.truncate_at_played_ms(epoch, played_ms)

    def _seed_continuation(self) -> None:
        """Prepend a retracted utterance's audio to the new turn's buffers (ASR + Smart Turn)."""
        audio = self._continuation_audio
        self._continuation_audio = b""
        if audio:
            self._speech_chunks.append(audio)
            self._feed_asr(audio, schedule_partial=False)

    async def _on_stage2_verified(self, event: BargeInEvent) -> None:
        await self._send_json(
            {
                "type": "barge_in",
                "stage": 2,
                "epoch": event.epoch,
                "previous_epoch": event.previous_epoch,
                "speaker_status": event.speaker_status,
                "speaker_score": event.speaker_score,
                "reason": event.reason,
            }
        )

    async def _emit_barge_in_event(
        self,
        event: BargeInEvent,
        *,
        truncated_text: str | None = None,
    ) -> None:
        await self._send_json({"type": "epoch_sync", "epoch": event.epoch})
        if truncated_text is not None:
            await self._send_json(
                {
                    "type": "transcript",
                    "role": "assistant",
                    "epoch": event.previous_epoch,
                    "text": _heard_text(truncated_text),
                    "is_delta": False,
                    "interrupted": True,
                }
            )
        await self._send_json(
            {
                "type": "barge_in",
                "stage": event.stage,
                "epoch": event.epoch,
                "previous_epoch": event.previous_epoch,
                "played_ms": event.played_ms,
                "reason": event.reason,
                "cutoff_latency_ms": event.cutoff_latency_ms,
                "suppressed_false_barge_in": self.barge_in.suppressed_false_barge_in,
            }
        )
        await self._send_json({"type": "telemetry", "summary": self.profiler.summary()})

    async def _launch_turn_inference(
        self,
        *,
        user_audio_pcm16: bytes,
        user_transcript: str,
        vad_ms: float,
        eou_ms: float,
        asr_ms: float = 0.0,
        speech_end_ns: int = 0,
        speculation: _Speculation | None = None,
        proactive: bool = False,
    ) -> int:
        await self._cancel_active_inference()
        if proactive and not self._agent_idle():
            # The candidate started talking while the proactive turn was being prepared.
            return 0

        spec = speculation
        if spec is not None and spec.request is not None and spec.epoch > self.epoch_counter.current:
            epoch = self.epoch_counter.reset(spec.epoch)
            request = spec.request
        else:
            if spec is not None and spec.task is not None:
                spec.task.cancel()
            spec = None
            self._cancel_speculation()
            epoch = self.epoch_counter.next()
            request = self._build_turn_request(
                epoch=epoch,
                user_transcript=user_transcript,
            )
        request.metadata["proactive"] = proactive
        if not proactive:
            self._interview_started = True
        self._active_inference_epoch = epoch
        self._played_ms_by_epoch[epoch] = 0.0
        self._reset_reference()
        self._last_turn_audio = (epoch, user_audio_pcm16)

        # The image gate commits once the engine has built the prompt, because only then is
        # it known whether a primed frame or the request's newest frame was attached.
        self._turn_index += 1

        display_user = user_transcript or "[spoken audio turn]"
        self.context.add_user_turn(display_user, epoch=epoch)
        await self._send_json({"type": "epoch_sync", "epoch": epoch})
        await self._send_json(
            {
                "type": "transcript",
                "role": "user",
                "epoch": epoch,
                "text": display_user,
                "is_delta": False,
                "interrupted": False,
                "proactive": proactive,
            }
        )
        await self._send_json({"type": "agent_state", "state": "AGENT_SPEAKING"})

        self.barge_in.set_agent_speaking(True)
        self.vad.set_agent_speaking(True)

        self._inference_task = self._spawn_task(
            self._run_inference(
                request,
                vad_ms=vad_ms,
                eou_ms=eou_ms,
                asr_ms=asr_ms,
                speech_end_ns=speech_end_ns,
                speculation=spec,
            )
        )
        return epoch

    def _build_turn_request(
        self,
        *,
        epoch: int,
        user_transcript: str,
    ) -> InferenceRequest:
        """Snapshot context into a request without mutating turn state (safe for speculation).

        History excludes the new user turn (the builder appends it with live perception), and
        the system prompt carries no per-turn data, so the prompt prefix stays cache-stable.
        """
        turn_index = self._turn_index
        visual_changed = turn_index == 0 or self._scene_changed_since_last_image()
        history = self.context.get_messages_for_llm(include_live_metadata=False)
        # The keyframe ring is the last *kept* frame, which can be seconds old on a static
        # scene; the engine attaches [-1], so make that the frame received most recently.
        keyframes = self.visual_buffer.get_keyframe_jpegs()
        freshest = self._freshest_frame_jpeg()
        if freshest is not None:
            keyframes = (keyframes + [freshest])[-self.config.vision.max_keyframes :]
        return InferenceRequest(
            epoch=epoch,
            user_transcript=user_transcript,
            keyframes_jpeg=keyframes,
            face_state_summary=self.context.get_face_state_summary(),
            speaker_state_summary=self.context.get_speaker_state_summary(),
            conversation_history=history[1:],
            system_prompt=history[0]["content"],
            metadata={
                "visual_changed": visual_changed,
                "turn_index": turn_index,
                "keyframe_id": self._latest_keyframe_id,
                # Gate identity of the keyframe behind keyframes_jpeg[-1] at request-build time.
                "keyframe_emb": self._latest_keyframe_emb,
                "keyframe_ns": time.perf_counter_ns(),
                # Client capture time of the image in keyframes_jpeg[-1] (None without a stamp).
                "frame_ts_ms": self._latest_frame_ts_ms or None,
                "thinking_level": self._thinking_level,
            },
        )

    def _commit_turn_image(self, request: InferenceRequest) -> None:
        """Record the frame the LLM actually saw for the per-turn image gate.

        The engine sets `image_attached` (and `image_primed_token` for a primed frame) once it
        has built the turn's prompt, so a primed frame's older identity is used instead of the
        newer keyframe the request carries. Turns cancelled before that, or engines without
        the metadata, fall back to the request's build-time snapshot.
        """
        attached = request.metadata.get("image_attached")
        known = attached is not None
        if attached is None:
            attached = self._request_attaches_image(request)
        if not attached:
            return
        primed_token = request.metadata.get("image_primed_token")
        if primed_token is None and not known:
            # The engine has not picked yet; it will use its pending primed frame if it has one.
            primed_token = getattr(self.engine, "pending_visual_token", None)
        if primed_token is None:
            primed = None
        elif known:
            primed = self._primed_frames.pop(primed_token, None)
        else:
            # A turn cancelled before the prompt exists may not consume the frame after all;
            # keep its identity for the next turn instead of guessing it away.
            primed = self._primed_frames.get(primed_token)
        if primed is not None:
            self._last_sent_keyframe_id, self._sent_keyframe_emb, self._sent_keyframe_ns = primed
        elif int(request.metadata.get("keyframe_id", 0)) > 0:
            self._last_sent_keyframe_id = int(request.metadata["keyframe_id"])
            # Snapshot taken when the request was built: a speculative request can commit after
            # the latest keyframe has moved on.
            self._sent_keyframe_emb = request.metadata.get("keyframe_emb")
            self._sent_keyframe_ns = int(request.metadata.get("keyframe_ns") or time.perf_counter_ns())

    def _request_attaches_image(self, request: InferenceRequest) -> bool:
        """Whether this turn's LLM prompt will include a camera frame.

        The engine owns the policy (explicit visual questions attach a frame even when the
        scene is unchanged); engines without the hook fall back to the scene-change flag.
        """
        hook = getattr(self.engine, "will_attach_image", None)
        if callable(hook):
            return bool(hook(request))
        return bool(request.metadata.get("visual_changed"))

    def _scene_changed_since_last_image(self) -> bool:
        """True when the camera shows something the LLM has not seen yet.

        New keyframes arrive whenever the frame filter sees motion (a talking head produces
        one every few seconds), which is too often to re-encode an image every turn. A turn
        attaches a fresh image only if the latest keyframe is semantically different from the
        last image actually sent (MobileCLIP cosine below `scene_change_similarity`), or that
        image is older than `image_refresh_s`. Explicit visual questions always attach one
        (decided by the engine).
        """
        if self._latest_keyframe_id <= self._last_sent_keyframe_id:
            return False
        latest, sent = self._latest_keyframe_emb, self._sent_keyframe_emb
        if latest is None or sent is None:
            return True
        age_s = (time.perf_counter_ns() - self._sent_keyframe_ns) / 1e9
        if age_s >= self.config.vision.image_refresh_s:
            return True
        return float(np.dot(latest, sent)) < self.config.vision.scene_change_similarity

    async def handle_start_interview(self) -> int:
        """Speak Alex's opening greeting using the active engine's TTS.

        It opens with small talk instead of a formal request for an introduction, so the
        conversation can find its own way into the candidate's background.
        """
        greeting = "Hi, I'm Alex. Thanks for joining me today! How's your day going so far?"
        self._interview_started = True
        self._cancel_speculation()
        await self._cancel_active_inference()
        # Starting the greeting discards any partially captured user utterance.
        self._reset_asr_utterance()
        self._speech_chunks.clear()
        self._speech_frames_count = 0
        self._pre_roll_pcm.clear()
        self._speaker_pending_pcm.clear()
        self._silence_onset_ns = 0
        self._continuation_audio = b""
        epoch = self.epoch_counter.next()
        self._active_inference_epoch = epoch
        self._played_ms_by_epoch[epoch] = 0.0
        self._reset_reference()

        await self._send_json({"type": "epoch_sync", "epoch": epoch})
        await self._send_json({"type": "agent_state", "state": "AGENT_SPEAKING"})
        self.barge_in.set_agent_speaking(True)
        self.vad.set_agent_speaking(True)

        self._inference_task = self._spawn_task(
            self._run_greeting(epoch=epoch, text=greeting)
        )
        return epoch

    async def _run_greeting(self, *, epoch: int, text: str) -> None:
        try:
            async for chunk in self.engine.synthesize_greeting(text, epoch=epoch):
                if self._closed or not self.epoch_counter.is_valid(epoch):
                    break
                self.context.record_assistant_chunk(
                    epoch, chunk.text_delta, chunk.start_ms, chunk.end_ms
                )
                self._played_ms_by_epoch[epoch] = max(
                    self._played_ms_by_epoch.get(epoch, 0.0), chunk.start_ms
                )
                if chunk.pcm24k_bytes:
                    self._audio_start_ns_by_epoch.setdefault(epoch, time.perf_counter_ns())
                    self._track_playback(epoch, chunk.pcm24k_bytes)
                    header = struct.pack(
                        "<BIff",
                        MSG_AUDIO_OUT,
                        chunk.epoch,
                        float(chunk.start_ms),
                        float(chunk.end_ms),
                    )
                    await self._send_binary(header + chunk.pcm24k_bytes)
                if self._closed or not self.epoch_counter.is_valid(epoch):
                    break
                if chunk.text_delta:
                    await self._send_json(
                        {
                            "type": "transcript",
                            "role": "assistant",
                            "epoch": chunk.epoch,
                            "text": chunk.text_delta,
                            "is_delta": True,
                            "interrupted": False,
                        }
                    )
        except asyncio.CancelledError:
            await self.engine.cancel(epoch)
            raise
        except Exception as exc:
            if not self._closed and self.epoch_counter.is_valid(epoch):
                logger.warning("Greeting turn %d error: %s", epoch, exc)
        finally:
            if self.epoch_counter.is_valid(epoch):
                await self._send_json({"type": "stream_end", "epoch": epoch})
                self._spawn_task(self._finish_after_playback(epoch))

    def _track_playback(self, epoch: int, pcm24k: bytes) -> None:
        """Advance the estimated client playback end and record the reply's level envelope.

        Chunks queue behind each other, and a chunk that arrives after the queue ran dry starts
        playing on arrival. Each 10 ms of reply audio is stamped with its estimated play time so
        the per-frame barge-in reference knows how loud the reply was just before the mic frame.
        """
        if not pcm24k:
            return
        now_ns = time.perf_counter_ns()
        start_ns = max(self._playback_end_ns_by_epoch.get(epoch, 0), now_ns)
        duration_ns = int(len(pcm24k) / OUT_BYTES_PER_S * 1e9)
        self._playback_end_ns_by_epoch[epoch] = start_ns + duration_ns
        samples = np.frombuffer(pcm24k, dtype="<i2").astype(np.float32) / 32768.0
        n_windows = samples.size // REFERENCE_WINDOW_SAMPLES
        if n_windows == 0:
            self._echo_reference.push_reply(
                (start_ns + duration_ns) / 1e9, float(np.sqrt(np.mean(samples * samples)))
            )
            return
        frames = samples[: n_windows * REFERENCE_WINDOW_SAMPLES].reshape(
            n_windows, REFERENCE_WINDOW_SAMPLES
        )
        levels = np.sqrt(np.mean(frames * frames, axis=1))
        step_ns = duration_ns / n_windows
        for i, level in enumerate(levels):
            self._echo_reference.push_reply(
                (start_ns + (i + 1) * step_ns) / 1e9, float(level)
            )

    def _reset_reference(self) -> None:
        """Drop the reply envelope: a flush or barge-in means it is no longer being played."""
        self._echo_reference.reset()

    async def _finish_after_playback(self, epoch: int) -> None:
        """Disarm barge-in and report IDLE when the client has played the reply, not when the
        last chunk was sent; a barge-in or a newer turn in the meantime invalidates the epoch."""
        end_ns = self._playback_end_ns_by_epoch.pop(epoch, 0)
        remaining_s = (end_ns - time.perf_counter_ns()) / 1e9 + PLAYBACK_TAIL_S if end_ns else 0.0
        if remaining_s > 0:
            await asyncio.sleep(remaining_s)
        if self._closed or not self.epoch_counter.is_valid(epoch):
            return
        self.barge_in.set_agent_speaking(False)
        self.vad.set_agent_speaking(False)
        await self._send_json({"type": "agent_state", "state": "IDLE"})

    async def _run_inference(
        self,
        request: InferenceRequest,
        *,
        vad_ms: float,
        eou_ms: float,
        asr_ms: float = 0.0,
        speech_end_ns: int = 0,
        speculation: _Speculation | None = None,
    ) -> None:
        epoch = request.epoch
        t_start_ns = time.perf_counter_ns()
        first_audio = True
        first_audio_ns = 0
        latency_reported = False
        image_committed = False
        stream: AsyncIterator[Any] = (
            self._drain_speculation(speculation)
            if speculation is not None
            else self.engine.stream_response(request)
        )
        try:
            async for chunk in stream:
                if self._closed or not self.epoch_counter.is_valid(epoch):
                    break

                if not image_committed and "image_attached" in request.metadata:
                    self._commit_turn_image(request)
                    image_committed = True
                if first_audio and "sent_user_text" in request.metadata:
                    self.context.set_user_turn_content(epoch, request.metadata["sent_user_text"])
                self.context.record_assistant_chunk(
                    epoch, chunk.text_delta, chunk.start_ms, chunk.end_ms
                )
                self._played_ms_by_epoch[epoch] = max(
                    self._played_ms_by_epoch.get(epoch, 0.0), chunk.start_ms
                )

                if chunk.pcm24k_bytes:
                    audio_ns = self._audio_start_ns_by_epoch.setdefault(epoch, time.perf_counter_ns())
                    self._track_playback(epoch, chunk.pcm24k_bytes)
                    if first_audio:
                        first_audio = False
                        first_audio_ns = audio_ns
                    header = struct.pack(
                        "<BIff",
                        MSG_AUDIO_OUT,
                        chunk.epoch,
                        float(chunk.start_ms),
                        float(chunk.end_ms),
                    )
                    await self._send_binary(header + chunk.pcm24k_bytes)

                if self._closed or not self.epoch_counter.is_valid(epoch):
                    break
                # The pre-rolled opener audio arrives before the model's first generated clause,
                # so report only once that clause has been timed; the finally block below covers
                # turns that never generate text (recovery lines).
                timings = getattr(self.engine, "turn_timings", {}).get(epoch) or {}
                if first_audio_ns and not latency_reported and "llm_text_first_clause_ms" in timings:
                    latency_reported = True
                    await self._report_turn_latency(
                        epoch,
                        t_start_ns=t_start_ns,
                        speech_end_ns=speech_end_ns,
                        vad_ms=vad_ms,
                        eou_ms=eou_ms,
                        asr_ms=asr_ms,
                        speculation=speculation,
                        image_attached=bool(request.metadata.get("image_attached")),
                        proactive=bool(request.metadata.get("proactive")),
                        thinking=self._thinking_turn(request),
                        first_audio_ns=first_audio_ns,
                    )

                if chunk.text_delta:
                    await self._send_json(
                        {
                            "type": "transcript",
                            "role": "assistant",
                            "epoch": chunk.epoch,
                            "text": chunk.text_delta,
                            "is_delta": True,
                            "interrupted": False,
                        }
                    )
        except asyncio.CancelledError:
            await self.engine.cancel(epoch)
            raise
        except Exception as exc:
            if self._closed or not self.epoch_counter.is_valid(epoch):
                logger.debug("Inference turn %d aborted cleanly: %s", epoch, exc)
            else:
                logger.warning("Inference turn %d error: %s", epoch, exc)
        finally:
            if speculation is not None and speculation.task is not None and not speculation.task.done():
                speculation.task.cancel()
            if not image_committed:
                image_committed = True
                self._commit_turn_image(request)
            if first_audio_ns and not latency_reported:
                latency_reported = True
                await self._report_turn_latency(
                    epoch,
                    t_start_ns=t_start_ns,
                    speech_end_ns=speech_end_ns,
                    vad_ms=vad_ms,
                    eou_ms=eou_ms,
                    asr_ms=asr_ms,
                    speculation=speculation,
                    image_attached=bool(request.metadata.get("image_attached")),
                    proactive=bool(request.metadata.get("proactive")),
                    thinking=self._thinking_turn(request),
                    first_audio_ns=first_audio_ns,
                )
            if self.epoch_counter.is_valid(epoch):
                await self._send_json({"type": "stream_end", "epoch": epoch})
                self._spawn_task(self._finish_after_playback(epoch))

    def _thinking_turn(self, request: InferenceRequest) -> bool:
        """True when the turn's request carried a non-zero reasoning budget."""
        level = request.metadata.get("thinking_level", "off")
        return self.config.llm.thinking_budgets.get(level, 0) > 0

    async def _report_turn_latency(
        self,
        epoch: int,
        *,
        t_start_ns: int,
        speech_end_ns: int,
        vad_ms: float,
        eou_ms: float,
        asr_ms: float,
        speculation: _Speculation | None,
        image_attached: bool = False,
        proactive: bool = False,
        thinking: bool = False,
        first_audio_ns: int | None = None,
    ) -> None:
        """Record TTFAB = last user speech frame -> first agent audio byte sent.

        Turns that sent a camera image to the LLM are also tracked separately
        (`ttfab_image_ms` / `ttfab_text_ms`): image encoding adds a fixed cost that a single
        mixed percentile would hide. Proactive (agent-initiated) turns have no user speech
        end, so they are reported with `proactive: true` and excluded from TTFAB. Turns with
        thinking enabled spend a user-chosen reasoning budget before speaking, so they go to
        `ttfab_thinking_ms` instead of the pipeline's TTFAB percentiles.

        `vlm_ttft_ms` is the model's own first generated clause (`llm_text_first_clause_ms`);
        the pre-rolled opener's audio latency is reported separately as `opener_ms`, so the
        HUD cannot imply the LLM answered in the time it took to play a cached clip.
        """
        # TTFAB is measured at the first audio byte, even though this report can run later
        # (it waits for the model's first clause so `vlm_ttft_ms` is not the opener).
        audio_ns = first_audio_ns if first_audio_ns is not None else time.perf_counter_ns()
        speculative = speculation is not None
        spec_fields: dict[str, float] = {}
        if speculation is not None and speech_end_ns > 0:
            spec_fields = {
                "spec_start_ms": round((speculation.started_ns - speech_end_ns) / 1_000_000.0, 2),
                "spec_asr_ms": round((speculation.transcript_ns - speculation.started_ns) / 1_000_000.0, 2),
            }
        launch_to_audio_ms = (audio_ns - t_start_ns) / 1_000_000.0
        ttfab_ms = (
            (audio_ns - speech_end_ns) / 1_000_000.0
            if speech_end_ns > 0
            else vad_ms + eou_ms + asr_ms + launch_to_audio_ms
        )
        timings = getattr(self.engine, "turn_timings", {}).pop(epoch, {})
        vlm_ms = float(timings.get("llm_text_first_clause_ms", 0.0))
        opener_ms = float(timings.get("opener_ms", 0.0))
        tts_ms = float(timings.get("tts_first_ms", 0.0))
        if opener_ms > 0:
            self.profiler.record("opener_ms", opener_ms)
        if proactive:
            # Agent-initiated turns have no user speech end, so they are excluded from TTFAB.
            self.profiler.record("vlm_ttft_ms", vlm_ms)
            self.profiler.record("tts_ttfa_ms", tts_ms)
            self.profiler.record("launch_to_audio_ms", launch_to_audio_ms)
            self.profiler.increment("proactive_turns")
            logger.info(
                "[TURN] proactive=True launch_to_audio=%.1fms llm_first_clause=%.1fms "
                "opener=%.1fms tts_first=%.1fms",
                launch_to_audio_ms,
                vlm_ms,
                opener_ms,
                tts_ms,
            )
            await self._send_json(
                {
                    "type": "telemetry",
                    "epoch": epoch,
                    "proactive": True,
                    "vlm_ttft_ms": round(vlm_ms, 2),
                    "opener_ms": round(opener_ms, 2),
                    "llm_first_token_ms": round(float(timings.get("llm_first_token_ms", 0.0)), 2),
                    "tts_ttfa_ms": round(tts_ms, 2),
                    "launch_to_audio_ms": round(launch_to_audio_ms, 2),
                    "summary": self.profiler.summary(),
                }
            )
            return
        logger.info(
            "[TURN] ttfab=%.1fms eou=%.1fms asr=%.1fms llm_first_clause=%.1fms "
            "opener=%.1fms tts_first=%.1fms launch_to_audio=%.1fms speculative=%s image=%s "
            "thinking=%s spec=%s",
            ttfab_ms,
            eou_ms,
            asr_ms,
            vlm_ms,
            opener_ms,
            tts_ms,
            launch_to_audio_ms,
            speculative,
            image_attached,
            thinking,
            spec_fields,
        )
        self.profiler.record("asr_ms", asr_ms)
        if thinking:
            self.profiler.record("ttfab_thinking_ms", ttfab_ms)
        else:
            self.profiler.record("ttfab_image_ms" if image_attached else "ttfab_text_ms", ttfab_ms)
            self.profiler.record("launch_to_audio_ms", launch_to_audio_ms)
            self.profiler.record_turn_waterfall(
                epoch=epoch,
                vad_ms=vad_ms,
                eou_ms=eou_ms,
                vlm_ttft_ms=vlm_ms,
                tts_ttfa_ms=tts_ms,
                ttfab_ms=ttfab_ms,
            )
        await self._send_json(
            {
                "type": "telemetry",
                "vad_ms": round(vad_ms, 2),
                "eou_ms": round(eou_ms, 2),
                "asr_ms": round(asr_ms, 2),
                "vlm_ttft_ms": round(vlm_ms, 2),
                "opener_ms": round(opener_ms, 2),
                "llm_first_token_ms": round(float(timings.get("llm_first_token_ms", 0.0)), 2),
                "tts_ttfa_ms": round(tts_ms, 2),
                "launch_to_audio_ms": round(launch_to_audio_ms, 2),
                "ttfab_ms": round(ttfab_ms, 2),
                "speculative": speculative,
                "image_attached": image_attached,
                "thinking": thinking,
                "proactive": proactive,
                **spec_fields,
                "summary": self.profiler.summary(),
            }
        )

    async def _cancel_active_inference(self, target_epoch: int | None = None) -> None:
        epoch_to_cancel = target_epoch if target_epoch is not None else self._active_inference_epoch
        if epoch_to_cancel is not None:
            await self.engine.cancel(epoch_to_cancel)
        task = self._inference_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except (ConnectionError, OSError) as exc:
                logger.debug("Active inference socket closed on cancel: %s", exc)
            except Exception as exc:
                logger.debug("Active inference task ended on cancel: %s", exc)
        self._inference_task = None
        self._active_inference_epoch = None

    async def close(self) -> None:
        """Cancel every background task and release the capture and engine resources."""
        self._closed = True
        self._video_event.set()
        spec_task = self._cancel_speculation()
        for bg in (
            self._video_worker_task,
            self._speaker_task,
            self._eou_task,
            self._partial_task,
            self._segment_task,
            self._presence_watch_task,
            self._welcome_task,
        ):
            if bg is not None and not bg.done():
                bg.cancel()
                try:
                    await bg
                except asyncio.CancelledError:
                    pass
                except Exception:
                    pass
        if spec_task is not None:
            try:
                await spec_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        await self._cancel_active_inference()
        await self.barge_in.close()
        self._speech_chunks.clear()
        self._speech_frames_count = 0
        self._pre_roll_pcm.clear()
        self._last_sent_keyframe_id = -1
        self._primed_frames.clear()
        await self._capture.aclose()
        await self.engine.close()
        self.face_extractor.close()
        # A job already running on the vision thread finishes on its own; queued ones are dropped.
        self._vision_executor.shutdown(wait=False, cancel_futures=True)
        self.bus.close()
