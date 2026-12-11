"""Per-client real-time multimodal SessionOrchestrator wiring perception, barge-in, context, and inference."""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import struct
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np

from backend.audio.speaker_id import SpeakerContinuityTracker
from backend.audio.turn_detector import TurnDetector
from backend.audio.vad import VoiceActivityDetector
from backend.barge_in.controller import BargeInController
from backend.config import AppConfig, get_config
from backend.core.bus import AsyncEventBus
from backend.core.context import ConversationContextManager
from backend.core.events import (
    BargeInEvent,
    EpochCounter,
    FaceStateEvent,
    KeyframeEvent,
    SpeakerIDEvent,
    VADEvent,
)
from backend.core.telemetry import StageProfiler
from backend.inference import create_engine
from backend.inference.base import InferenceEngine, InferenceRequest
from backend.vision.face_features import FaceFeatureExtractor
from backend.vision.frame_filter import DynamicVisualBuffer

logger = logging.getLogger(__name__)

MSG_AUDIO_IN = 0x01
MSG_VIDEO_IN = 0x02
MSG_AUDIO_OUT = 0x11

JsonSender = Callable[[dict[str, Any]], Awaitable[None]]
BinarySender = Callable[[bytes], Awaitable[None]]


async def _noop_json(_payload: dict[str, Any]) -> None:
    return None


async def _noop_binary(_payload: bytes) -> None:
    return None


def _build_asr_engine() -> Any:
    try:
        from backend.audio.asr import StreamingASREngine

        return StreamingASREngine()
    except Exception:
        return None


class SessionOrchestrator:
    """Decoupled async session orchestrator linking perception, barge-in, context, and inference."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        profile: str | None = None,
        engine: InferenceEngine | None = None,
        cloud_config: dict[str, Any] | None = None,
        send_json: JsonSender | None = None,
        send_binary: BinarySender | None = None,
    ) -> None:
        self.config = config or get_config()
        self.active_profile = profile or self.config.active_profile
        self._cloud_config: dict[str, Any] = dict(cloud_config or {})
        self._send_json: JsonSender = send_json or _noop_json
        self._send_binary: BinarySender = send_binary or _noop_binary

        self.epoch_counter = EpochCounter(initial=0)
        self.bus = AsyncEventBus(default_maxsize=256)
        self.profiler = StageProfiler(history_size=self.config.telemetry.history_size)
        self.context = ConversationContextManager(
            system_prompt=self.config.context.system_prompt,
            max_turns=self.config.context.max_turns,
            max_context_chars=self.config.context.max_context_chars,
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
        self.barge_in = BargeInController(
            epoch_counter=self.epoch_counter,
            config=self.config.barge_in,
            speaker_tracker=self.speaker_tracker,
            bus=self.bus,
            profiler=self.profiler,
            lip_motion_threshold=max(0.008, float(self.config.vision.lip_motion_var_threshold)),
            jaw_open_threshold=0.16,
            barge_in_vad_threshold=0.78,
            barge_in_rms_threshold=0.022,
            grace_period_ms=250.0,
            onset_frames_required=4,
        )
        self.barge_in.register_cancel_callback(self._on_server_barge_in_cancel)
        self.barge_in.register_stage2_callback(self._on_stage2_verified)

        # Pluggable inference engine & optional streaming local ASR
        self.asr: Any = _build_asr_engine()
        self.engine: InferenceEngine = engine or create_engine(self.active_profile, self.config)
        self._apply_cloud_config(self.engine)

        # Runtime turn state
        self._latest_face: FaceStateEvent | None = None
        self._latest_speaker: SpeakerIDEvent | None = None
        self._pre_roll_pcm: deque[bytes] = deque(maxlen=8)
        self._speech_chunks: list[bytes] = []
        self._speech_frames_count: int = 0
        self._max_turn_chunks: int = 1000
        self._last_partial_transcript: str = ""
        self._last_partial_change_ns: int = 0
        self._silence_onset_ns: int = 0
        self._last_eou_eval_ns: int = 0
        self._eou_task: asyncio.Task[Any] | None = None
        self._speaker_pending_pcm: list[bytes] = []
        self._speaker_task: asyncio.Task[Any] | None = None
        self._played_ms_by_epoch: dict[int, float] = {}
        self._inference_task: asyncio.Task[None] | None = None
        self._active_inference_epoch: int | None = None
        self._pending_video: tuple[bytes | np.ndarray, int, bool] | None = None
        self._video_event = asyncio.Event()
        self._video_worker_task: asyncio.Task[None] | None = None
        self._vision_caption_task: asyncio.Task[Any] | None = None
        self._last_vad_state: str = "IDLE"
        self._vad_silent_skip: int = 0
        self._last_sent_keyframe_id: int = -1
        self._latest_keyframe_id: int = 0
        self._turn_index: int = 0
        self._speaker_safe_mode: bool = False
        self._base_barge_in_mode: str = self.barge_in.sensitivity_mode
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

    def _apply_cloud_config(self, engine: InferenceEngine) -> None:
        if self._cloud_config and hasattr(engine, "configure"):
            try:
                kwargs: dict[str, Any] = {
                    "base_url": self._cloud_config.get("base_url"),
                    "model": self._cloud_config.get("model"),
                    "vision_enabled": self._cloud_config.get("vision_enabled"),
                }
                if str(self._cloud_config.get("api_key", "")).strip():
                    kwargs["api_key"] = self._cloud_config.get("api_key")
                for key in ("reasoning_effort", "tts_backend", "tts_voice"):
                    if key in self._cloud_config and self._cloud_config.get(key) is not None:
                        kwargs[key] = self._cloud_config.get(key)
                for _ in range(4):
                    try:
                        engine.configure(**kwargs)
                        break
                    except TypeError as exc:
                        removed = False
                        for opt in ("tts_backend", "tts_voice", "reasoning_effort"):
                            if opt in str(exc) and opt in kwargs:
                                kwargs.pop(opt, None)
                                removed = True
                        if not removed:
                            for opt in ("tts_backend", "tts_voice", "reasoning_effort"):
                                kwargs.pop(opt, None)
                            engine.configure(**kwargs)
                            break
            except Exception as exc:
                logger.warning("Failed to apply cloud_config to engine: %s", exc)

    def configure_cloud(self, cloud_config: dict[str, Any]) -> None:
        self._cloud_config = dict(cloud_config)
        self._apply_cloud_config(self.engine)

    def set_senders(self, send_json: JsonSender, send_binary: BinarySender) -> None:
        self._send_json = send_json
        self._send_binary = send_binary

    async def start(self) -> None:
        if not self._warmed_up:
            await self.engine.warmup()
            self._warmed_up = True
        if self._video_worker_task is None or self._video_worker_task.done():
            self._video_worker_task = self._spawn_task(self._video_worker_loop())
        await self._send_json({"type": "epoch_sync", "epoch": self.epoch_counter.current})
        await self._send_json({"type": "agent_state", "state": "IDLE"})

    async def switch_engine(self, profile_name: str) -> dict[str, Any]:
        if profile_name not in self.config.profiles:
            logger.warning("Ignoring unknown engine profile switch request: %s", profile_name)
            return {"status": "error", "error": f"Unknown profile '{profile_name}'"}
        await self._cancel_active_inference()
        self.barge_in.set_agent_speaking(False)
        self.vad.set_agent_speaking(False)
        self._speech_chunks.clear()
        self._speech_frames_count = 0
        self._pre_roll_pcm.clear()
        self._last_sent_keyframe_id = -1
        await self.engine.close()
        self.active_profile = profile_name
        self.engine = create_engine(profile_name, self.config)
        self._apply_cloud_config(self.engine)
        await self.engine.warmup()
        self._warmed_up = True
        health = await self.engine.health()
        await self._send_json({"type": "agent_state", "state": "IDLE"})
        await self._send_json({"type": "engine_switched", "profile": profile_name, "health": health})
        return health

    async def handle_binary_packet(self, data: bytes) -> None:
        if len(data) < 5:
            return
        msg_type = data[0]
        (pkt_epoch,) = struct.unpack("<I", data[1:5])
        payload = data[5:]
        if msg_type == MSG_AUDIO_IN:
            await self.handle_audio_frame(payload, epoch=pkt_epoch)
        elif msg_type == MSG_VIDEO_IN:
            await self.handle_video_frame(payload, epoch=pkt_epoch)

    async def handle_json_message(self, msg: dict[str, Any]) -> None:
        msg_type = msg.get("type")
        if msg_type == "barge_in":
            epoch = int(msg.get("epoch", self.epoch_counter.current))
            played_ms = float(msg.get("played_ms", self._played_ms_by_epoch.get(epoch, 0.0)))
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
        elif msg_type == "set_engine":
            profile = str(msg.get("profile", "simulation"))
            await self.switch_engine(profile)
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
        elif msg_type == "start_interview":
            await self.handle_start_interview()

    async def _accept_asr_and_emit_partial(self, pcm16_bytes: bytes) -> None:
        if self.asr is None or not pcm16_bytes:
            return
        partial = self.asr.accept_pcm16(pcm16_bytes)
        if partial and partial != self._last_partial_transcript:
            self._last_partial_transcript = partial
            self._last_partial_change_ns = time.perf_counter_ns()
            await self._send_json(
                {
                    "type": "user_transcript",
                    "text": partial,
                    "is_final": False,
                    "epoch": self.epoch_counter.current,
                }
            )

    def _flush_pre_roll_into_turn(self) -> None:
        if not self._pre_roll_pcm:
            return
        for pre in self._pre_roll_pcm:
            if len(self._speech_chunks) < self._max_turn_chunks:
                self._speech_chunks.append(pre)
            if self.asr is not None:
                self.asr.accept_pcm16(pre)
        self._pre_roll_pcm.clear()

    async def handle_audio_frame(self, pcm16_bytes: bytes, *, epoch: int = 0) -> None:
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
            played_ms = self._played_ms_by_epoch.get(cur_epoch, 0.0)
            barge_event = await self.barge_in.process_step(
                vad_event=vad_event,
                face_state=self._latest_face,
                audio_pcm16=pcm16_bytes,
                played_ms=played_ms,
            )
            if barge_event is not None:
                if self.asr is not None:
                    self.asr.reset()
                    self._last_partial_transcript = ""
                    self._last_partial_change_ns = 0
                self._silence_onset_ns = 0
                self._speech_chunks.clear()
                self._flush_pre_roll_into_turn()
                self._speech_chunks.append(pcm16_bytes)
                self._speech_frames_count = 1
                await self._accept_asr_and_emit_partial(pcm16_bytes)
                await self._emit_barge_in_event(barge_event)
                return
            if not self._speech_chunks:
                self._pre_roll_pcm.append(pcm16_bytes)
            return

        if vad_event.is_speech:
            self._silence_onset_ns = 0
            if not self._speech_chunks:
                self._flush_pre_roll_into_turn()
            if len(self._speech_chunks) < self._max_turn_chunks:
                self._speech_chunks.append(pcm16_bytes)
            self._speech_frames_count += 1
            await self._accept_asr_and_emit_partial(pcm16_bytes)
            self._speaker_pending_pcm.append(pcm16_bytes)
            if self._speaker_task is None or self._speaker_task.done():
                batch = b"".join(self._speaker_pending_pcm)
                self._speaker_pending_pcm.clear()
                self._speaker_task = self._spawn_task(
                    self._run_speaker_step(batch, self.epoch_counter.current)
                )
        elif self._speech_chunks:
            # Keep continuous natural audio (including inter-word pauses) flowing to ASR & turn buffer
            if len(self._speech_chunks) < self._max_turn_chunks:
                self._speech_chunks.append(pcm16_bytes)
            await self._accept_asr_and_emit_partial(pcm16_bytes)

            now_ns = time.perf_counter_ns()
            if self._silence_onset_ns == 0:
                self._silence_onset_ns = now_ns
            if vad_event.silence_duration_ms < 80.0:
                return
            if (now_ns - self._last_eou_eval_ns) < 100_000_000:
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
                self._latest_speaker = spk_ev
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
    ) -> None:
        if self._closed or self._silence_onset_ns == 0:
            return
        try:
            t_eou0 = time.perf_counter_ns()
            turn_ev = await asyncio.to_thread(
                self.turn_detector.evaluate,
                audio_snapshot,
                silence_duration_ms=silence_duration_ms,
                speech_duration_ms=speech_duration_ms,
                face_state=self._latest_face,
                epoch=epoch,
            )
            eou_ms = (time.perf_counter_ns() - t_eou0) / 1_000_000.0
            self.profiler.record("eou_ms", eou_ms)

            # Abort if user resumed speaking or session closed while EOU evaluated off-loop
            if not turn_ev.is_turn_complete or self._closed or self._silence_onset_ns == 0 or not self._speech_chunks:
                return

            silence_onset_ns = self._silence_onset_ns
            self._speech_chunks.clear()
            self._speech_frames_count = 0
            self._pre_roll_pcm.clear()
            self._silence_onset_ns = 0
            self.vad.reset_states()

            t_asr0 = time.perf_counter_ns()
            final_transcript = ""
            if self.asr is not None:
                final_transcript = (
                    await asyncio.to_thread(self.asr.finalize)
                ) or self._last_partial_transcript
                self._last_partial_transcript = ""
                self._last_partial_change_ns = 0
            asr_ms = (time.perf_counter_ns() - t_asr0) / 1_000_000.0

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
            await self._launch_turn_inference(
                user_audio_pcm16=turn_ev.audio_pcm16,
                user_transcript=transcript_text,
                vad_ms=vad_ms,
                eou_ms=eou_ms,
                asr_ms=asr_ms,
                silence_onset_ns=silence_onset_ns,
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
    ) -> None:
        if self._closed:
            return
        # Latest-frame-wins (drop-oldest) so vision never creates audio/VAD backpressure
        self._pending_video = (frame_data, self.epoch_counter.current, is_rgb)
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
        frame_data, frame_epoch, is_rgb = item

        keyframe, face_ev = await asyncio.to_thread(
            self._process_vision_sync,
            frame_data,
            frame_epoch,
            is_rgb,
        )

        if face_ev is not None:
            self._latest_face = face_ev
            self.context.update_face_state(face_ev)
            await self._send_json(
                {
                    "type": "face_state",
                    "face_present": face_ev.face_present,
                    "gaze_direction": face_ev.gaze_direction,
                    "yaw": face_ev.yaw,
                    "pitch": face_ev.pitch,
                    "roll": face_ev.roll,
                    "mouth_state": face_ev.mouth_state,
                    "jaw_open": face_ev.jaw_open,
                    "mar": face_ev.mar,
                    "lip_motion_energy": face_ev.lip_motion_energy,
                    "context_tag": face_ev.context_tag,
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

        if keyframe is not None:
            self._latest_keyframe_id = int(keyframe.frame_id)
            keyframes = self.visual_buffer.get_keyframes()
            self.context.update_keyframes(keyframes)
            self.profiler.record("visual_frame_drop_pct", keyframe.drop_rate_pct)
            self.profiler.record("token_savings_pct", keyframe.token_savings_pct)
            if (
                not self._closed
                and hasattr(self.engine, "update_visual_context")
                and (self._vision_caption_task is None or self._vision_caption_task.done())
            ):
                jpegs = self.visual_buffer.get_keyframe_jpegs()
                if jpegs:
                    self._vision_caption_task = self._spawn_task(
                        self._safe_update_visual_context(jpegs)
                    )
            await self._send_json(
                {
                    "type": "keyframe",
                    "frame_id": keyframe.frame_id,
                    "jpeg_b64": base64.b64encode(keyframe.jpeg_bytes).decode("ascii"),
                    "dhash_distance": keyframe.dhash_distance,
                    "ssim_score": keyframe.ssim_score,
                    "drop_rate_pct": keyframe.drop_rate_pct,
                    "token_savings_pct": keyframe.token_savings_pct,
                    "frames_kept": self.visual_buffer.frames_kept,
                    "frames_received": self.visual_buffer.frames_received,
                }
            )

    def _process_vision_sync(
        self,
        frame_data: bytes | np.ndarray,
        epoch: int,
        is_rgb: bool,
    ) -> tuple[KeyframeEvent | None, FaceStateEvent | None]:
        keyframe = self.visual_buffer.process_frame(frame_data, epoch=epoch, is_rgb=is_rgb)
        face_ev = self.face_extractor.process_frame(frame_data, epoch=epoch, is_rgb=is_rgb)
        return keyframe, face_ev

    async def _safe_update_visual_context(self, keyframes_jpeg: list[bytes]) -> None:
        try:
            await self.engine.update_visual_context(keyframes_jpeg)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Background visual context update skipped: %s", exc)

    async def handle_text_turn(self, text: str) -> int:
        """Start an inference turn from an explicit text prompt (useful for HUD/tests)."""
        if self._inference_task is not None and not self._inference_task.done():
            cur = self.epoch_counter.current
            await self.handle_client_barge_in(
                epoch=cur,
                played_ms=self._played_ms_by_epoch.get(cur, 0.0),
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
        self.vad.mark_interrupted()
        if self.asr is not None:
            self.asr.reset()
        self._speech_chunks.clear()
        self._speech_frames_count = 0
        self._pre_roll_pcm.clear()
        self._last_partial_transcript = ""

        await self._cancel_active_inference(target_epoch=target_epoch)
        self.bus.purge_stale_epoch(new_epoch)

        truncated_text = self.context.truncate_at_played_ms(target_epoch, played_ms)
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
        await self._cancel_active_inference(target_epoch=target_epoch)
        self.vad.mark_interrupted()
        truncated_text = self.context.truncate_at_played_ms(target_epoch, played_ms)
        await self._send_json(
            {
                "type": "transcript",
                "role": "assistant",
                "epoch": target_epoch,
                "text": truncated_text,
                "is_delta": False,
                "interrupted": True,
            }
        )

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
                    "text": truncated_text,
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
        silence_onset_ns: int = 0,
    ) -> int:
        await self._cancel_active_inference()

        epoch = self.epoch_counter.next()
        self._active_inference_epoch = epoch
        self._played_ms_by_epoch[epoch] = 0.0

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
            }
        )
        await self._send_json({"type": "agent_state", "state": "AGENT_SPEAKING"})

        self.barge_in.set_agent_speaking(True)
        self.vad.set_agent_speaking(True)

        turn_index = self._turn_index
        self._turn_index += 1
        visual_changed = (turn_index == 0) or (
            self._latest_keyframe_id > self._last_sent_keyframe_id
        )
        if visual_changed and self._latest_keyframe_id > 0:
            self._last_sent_keyframe_id = self._latest_keyframe_id

        history = self.context.get_messages_for_llm(include_live_metadata=True)
        request = InferenceRequest(
            epoch=epoch,
            user_audio_pcm16=user_audio_pcm16,
            user_transcript=user_transcript,
            keyframes_jpeg=self.visual_buffer.get_keyframe_jpegs(),
            face_state_summary=self.context.get_face_state_summary(),
            speaker_state_summary=self.context.get_speaker_state_summary(),
            conversation_history=history[1:],  # exclude system prompt duplicated by builder
            system_prompt=history[0]["content"],
            sample_rate=self.config.audio.input_sample_rate,
            metadata={"visual_changed": visual_changed, "turn_index": turn_index},
        )

        self._inference_task = self._spawn_task(
            self._run_inference(
                request,
                vad_ms=vad_ms,
                eou_ms=eou_ms,
                asr_ms=asr_ms,
                silence_onset_ns=silence_onset_ns,
            )
        )
        return epoch

    async def handle_start_interview(self) -> int:
        """Speak Alex's warm opening interviewer greeting using the active engine's TTS."""
        greeting = (
            "Hi there! I'm Alex, thanks for joining me today. "
            "To kick things off, could you introduce yourself and tell me a bit about "
            "what you've been working on lately?"
        )
        await self._cancel_active_inference()
        epoch = self.epoch_counter.next()
        self._active_inference_epoch = epoch
        self._played_ms_by_epoch[epoch] = 0.0

        await self._send_json({"type": "epoch_sync", "epoch": epoch})
        await self._send_json({"type": "agent_state", "state": "AGENT_SPEAKING"})
        self.barge_in.set_agent_speaking(True)
        self.vad.set_agent_speaking(True)

        self._inference_task = self._spawn_task(
            self._run_greeting(epoch=epoch, text=greeting)
        )
        return epoch

    async def _run_greeting(self, *, epoch: int, text: str) -> None:
        from backend.inference.base import AudioOutputChunk

        try:
            chunks_iter: Any = None
            if hasattr(self.engine, "synthesize_greeting"):
                res = self.engine.synthesize_greeting(text, epoch=epoch)
                if hasattr(res, "__aiter__"):
                    chunks_iter = res
                else:
                    chunks = await res
                    async def _wrap_list(items: list[Any]) -> Any:
                        for item in items:
                            yield item
                    chunks_iter = _wrap_list(chunks or [])
            else:
                # Fallback for engines without synthesize_greeting
                pcm_bytes = b""
                if hasattr(self.engine, "_tts") and self.engine._tts is not None:
                    pcm_bytes = await asyncio.to_thread(
                        self.engine._tts.synthesize_pcm24k, text
                    )
                if not pcm_bytes:
                    pcm_bytes = np.zeros(int(24000 * 0.6), dtype=np.int16).tobytes()
                chunk_bytes = 960  # 20ms @ 24kHz Int16
                async def _wrap_pcm() -> Any:
                    total = len(pcm_bytes)
                    offset = 0
                    idx = 0
                    while offset < total:
                        part = pcm_bytes[offset : offset + chunk_bytes]
                        s_ms = idx * 20.0
                        e_ms = s_ms + (len(part) / 48.0)
                        yield AudioOutputChunk(
                            epoch=epoch,
                            text_delta=text if idx == 0 else "",
                            pcm24k_bytes=part,
                            start_ms=s_ms,
                            end_ms=e_ms,
                            is_final=(offset + chunk_bytes >= total),
                        )
                        offset += chunk_bytes
                        idx += 1
                        await asyncio.sleep(0.015)
                chunks_iter = _wrap_pcm()

            async for chunk in chunks_iter:
                if self._closed or not self.epoch_counter.is_valid(epoch):
                    break
                self.context.record_assistant_chunk(
                    epoch, chunk.text_delta, chunk.start_ms, chunk.end_ms
                )
                self._played_ms_by_epoch[epoch] = max(
                    self._played_ms_by_epoch.get(epoch, 0.0), chunk.start_ms
                )
                if chunk.pcm24k_bytes:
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
                self.barge_in.set_agent_speaking(False)
                self.vad.set_agent_speaking(False)
                await self._send_json({"type": "stream_end", "epoch": epoch})
                await self._send_json({"type": "agent_state", "state": "IDLE"})

    async def _run_inference(
        self,
        request: InferenceRequest,
        *,
        vad_ms: float,
        eou_ms: float,
        asr_ms: float = 0.0,
        silence_onset_ns: int = 0,
    ) -> None:
        epoch = request.epoch
        t_start_ns = time.perf_counter_ns()
        first_chunk = True
        try:
            async for chunk in self.engine.stream_response(request):
                if self._closed or not self.epoch_counter.is_valid(epoch):
                    break

                if first_chunk:
                    first_chunk = False
                    now_ns = time.perf_counter_ns()
                    ttfa_ms = (now_ns - t_start_ns) / 1_000_000.0
                    ttfab_ms = vad_ms + eou_ms + asr_ms + ttfa_ms
                    total_from_silence_ms = (
                        (now_ns - silence_onset_ns) / 1_000_000.0
                        if silence_onset_ns > 0
                        else ttfab_ms
                    )
                    logger.info(
                        "[TURN] profile=%s eou=%.1fms asr=%.1fms ttfab=%.1fms total_from_silence=%.1fms",
                        self.active_profile,
                        eou_ms,
                        asr_ms,
                        ttfab_ms,
                        total_from_silence_ms,
                    )
                    self.profiler.record_turn_waterfall(
                        epoch=epoch,
                        vad_ms=vad_ms,
                        eou_ms=eou_ms,
                        vlm_ttft_ms=ttfa_ms * 0.55,
                        tts_ttfa_ms=ttfa_ms * 0.45,
                        ttfab_ms=ttfab_ms,
                    )
                    await self._send_json(
                        {
                            "type": "telemetry",
                            "vad_ms": round(vad_ms, 2),
                            "eou_ms": round(eou_ms, 2),
                            "asr_ms": round(asr_ms, 2),
                            "vlm_ttft_ms": round(ttfa_ms * 0.55, 2),
                            "tts_ttfa_ms": round(ttfa_ms * 0.45, 2),
                            "ttfab_ms": round(ttfab_ms, 2),
                            "total_from_silence_ms": round(total_from_silence_ms, 2),
                            "summary": self.profiler.summary(),
                        }
                    )

                self.context.record_assistant_chunk(
                    epoch, chunk.text_delta, chunk.start_ms, chunk.end_ms
                )
                self._played_ms_by_epoch[epoch] = max(
                    self._played_ms_by_epoch.get(epoch, 0.0), chunk.start_ms
                )

                if chunk.pcm24k_bytes:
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
            if self._closed or not self.epoch_counter.is_valid(epoch):
                logger.debug("Inference turn %d aborted cleanly: %s", epoch, exc)
            else:
                logger.warning("Inference turn %d error: %s", epoch, exc)
        finally:
            if self.epoch_counter.is_valid(epoch):
                self.barge_in.set_agent_speaking(False)
                self.vad.set_agent_speaking(False)
                await self._send_json({"type": "stream_end", "epoch": epoch})
                await self._send_json({"type": "agent_state", "state": "IDLE"})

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
        self._closed = True
        self._video_event.set()
        for bg in (
            self._video_worker_task,
            self._vision_caption_task,
            self._speaker_task,
            self._eou_task,
        ):
            if bg is not None and not bg.done():
                bg.cancel()
                try:
                    await bg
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
        await self.engine.close()
        self.face_extractor.close()
        self.bus.close()
