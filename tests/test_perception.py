"""Comprehensive unit tests for Wave 1 perception, context, telemetry, and barge-in modules."""

from __future__ import annotations

import asyncio
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.audio.speaker_id import SpeakerContinuityTracker
from backend.audio.turn_detector import TurnDetector
from backend.audio.vad import VoiceActivityDetector
from backend.barge_in.controller import BargeInController
from backend.config import (
    MODELS_DIR,
    REPO_ROOT,
    BargeInConfig,
    SpeakerIDConfig,
    VADConfig,
    VisionConfig,
    load_config,
)
from backend.core.bus import AsyncEventBus
from backend.core.context import ConversationContextManager
from backend.core.events import (
    EpochCounter,
    FaceStateEvent,
    InferenceChunkEvent,
    VADEvent,
)
from backend.core.telemetry import StageProfiler
from backend.vision.face_features import FaceFeatureExtractor
from backend.vision.frame_filter import DynamicVisualBuffer


def _synth_voice_pcm16(
    f0_hz: float,
    duration_s: float = 0.6,
    sample_rate: int = 16000,
    amplitude: float = 0.4,
    formant_f1: float = 550.0,
    formant_f2: float = 1350.0,
    seed: int = 7,
) -> bytes:
    """Synthesize realistic formant-filtered, pitch-modulated speech-like PCM16 waveform."""
    rng = np.random.default_rng(seed)
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / sample_rate
    f0 = f0_hz * (1.0 + 0.08 * np.sin(2.0 * np.pi * 3.5 * t))
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate
    sig = np.zeros(n, dtype=np.float32)
    for k in range(1, 22):
        freq = k * f0_hz
        amp = (
            math.exp(-((freq - formant_f1) / 180.0) ** 2)
            + 0.7 * math.exp(-((freq - formant_f2) / 260.0) ** 2)
        )
        sig += amp * np.sin(k * phase)
    # Syllabic envelope + subtle aspiration noise
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 4.2 * t)
    sig = sig * env + 0.04 * rng.standard_normal(n).astype(np.float32)
    peak = float(np.max(np.abs(sig))) + 1e-9
    pcm = np.clip((sig / peak) * amplitude * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


def _make_scene_frame(seed: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Create a distinct high-contrast synthetic scene image."""
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    bg = rng.integers(20, 230, size=(3,), dtype=np.uint8)
    img[:, :] = bg
    # Draw distinct geometric blocks so dHash + SSIM clearly separate scenes
    for _ in range(10):
        x1 = int(rng.integers(0, width - 80))
        y1 = int(rng.integers(0, height - 80))
        x2 = int(rng.integers(x1 + 40, min(width, x1 + 240)))
        y2 = int(rng.integers(y1 + 40, min(height, y1 + 240)))
        color = tuple(int(c) for c in rng.integers(0, 255, size=3))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    cv2.putText(
        img,
        f"SCENE-{seed}",
        (40 + (seed % 5) * 40, 120 + (seed % 4) * 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (255, 255, 255),
        4,
    )
    return img


# ---------------------------------------------------------------------------
# 1. Config & Local Cache Isolation
# ---------------------------------------------------------------------------
def test_config_forces_models_dir_and_profiles() -> None:
    cfg = load_config(profile_override="deepseek_v4")
    assert cfg.active_profile == "deepseek_v4"
    assert Path(os.environ["MODELS_DIR"]).resolve() == MODELS_DIR.resolve()
    assert str(MODELS_DIR.resolve()) in str(Path(os.environ["HF_HOME"]).resolve())
    assert str(MODELS_DIR.resolve()) in str(Path(os.environ["TORCH_HOME"]).resolve())
    assert str(MODELS_DIR.resolve()) in str(Path(os.environ["XDG_CACHE_HOME"]).resolve())

    for profile_name in ("deepseek_v4", "simulation"):
        assert profile_name in cfg.profiles

    resolved_vad = cfg.resolve_path(cfg.vad.silero_model)
    assert str(resolved_vad).startswith(str(REPO_ROOT))


# ---------------------------------------------------------------------------
# 2. Epoch Counter & Zombie Packet Rejection
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_epoch_counter_and_zombie_rejection() -> None:
    counter = EpochCounter(initial=1)
    bus = AsyncEventBus(default_maxsize=16)

    assert counter.is_valid(1)
    stale_chunk = InferenceChunkEvent(epoch=1, text_delta="stale", start_ms=0, end_ms=100)
    bus.publish_nowait("audio_out", stale_chunk)

    new_epoch = counter.next()
    assert new_epoch == 2
    assert not counter.is_valid(1)
    assert counter.is_valid(2)

    fresh_chunk = InferenceChunkEvent(epoch=2, text_delta="fresh", start_ms=0, end_ms=100)
    bus.publish_nowait("audio_out", fresh_chunk)

    dropped = bus.purge_stale_epoch(active_epoch=new_epoch)
    assert dropped == 1
    assert bus.audio_out_q.qsize() == 1
    kept = bus.audio_out_q.get_nowait()
    assert kept.epoch == 2
    assert kept.text_delta == "fresh"
    bus.close()


# ---------------------------------------------------------------------------
# 3. Context Truncation & Bounded History
# ---------------------------------------------------------------------------
def test_context_truncation_exact_match_to_played_ms() -> None:
    ctx = ConversationContextManager(max_turns=6, max_context_chars=1000)
    ctx.add_user_turn("What am I holding?", epoch=1)

    ctx.record_assistant_chunk(epoch=1, text_delta="You are holding ", start_ms=0.0, end_ms=400.0)
    ctx.record_assistant_chunk(epoch=1, text_delta="a blue coffee mug ", start_ms=400.0, end_ms=800.0)
    ctx.record_assistant_chunk(epoch=1, text_delta="in your right hand.", start_ms=800.0, end_ms=1300.0)

    # Exact boundary truncation at 800ms drops the third segment completely
    truncated = ctx.truncate_at_played_ms(epoch=1, played_ms=800.0)
    assert truncated == "You are holding a blue coffee mug [interrupted by user]"
    assert "right hand" not in truncated

    # Partial segment interpolation at 200ms (halfway through first 3-word segment)
    ctx2 = ConversationContextManager()
    ctx2.record_assistant_chunk(epoch=2, text_delta="Hello there friend", start_ms=0.0, end_ms=600.0)
    partial = ctx2.truncate_at_played_ms(epoch=2, played_ms=200.0)
    assert partial == "Hello [interrupted by user]"

    # Zero played_ms yields marker only
    ctx3 = ConversationContextManager()
    ctx3.record_assistant_chunk(epoch=3, text_delta="Never heard", start_ms=0.0, end_ms=300.0)
    assert ctx3.truncate_at_played_ms(epoch=3, played_ms=0.0) == "[interrupted by user]"


def test_context_bounded_window_and_multimodal_tags() -> None:
    ctx = ConversationContextManager(max_turns=4, max_context_chars=500)
    ctx.update_face_state(
        FaceStateEvent(
            epoch=1,
            face_present=True,
            gaze_direction="looking_at_camera",
            mouth_state="mouth_open",
        )
    )
    for i in range(6):
        ctx.add_user_turn(f"Turn {i}", epoch=i + 1)
    assert len(ctx.turns) == 4
    msgs = ctx.get_messages_for_llm()
    assert msgs[0]["role"] == "system"
    assert "looking_at_camera" in msgs[0]["content"]
    assert "mouth_open" in msgs[0]["content"]


# ---------------------------------------------------------------------------
# 4. Telemetry Profiler P50 / P95 / P99
# ---------------------------------------------------------------------------
def test_telemetry_p50_p95_p99() -> None:
    profiler = StageProfiler(history_size=200)
    for val in range(1, 101):
        profiler.record("ttfab_ms", float(val))

    stats = profiler.stats("ttfab_ms")
    assert stats.count == 100
    assert stats.min == 1.0
    assert stats.max == 100.0
    assert abs(stats.p50 - 50.5) < 0.01
    assert abs(stats.p95 - 95.05) < 0.01
    assert abs(stats.p99 - 99.01) < 0.01

    profiler.start_span("vad")
    time.sleep(0.002)
    elapsed = profiler.end_span("vad", metric_name="vad_ms")
    assert elapsed >= 1.0
    summary = profiler.summary()
    assert "ttfab_ms" in summary["metrics"]
    assert "vad_ms" in summary["metrics"]


# ---------------------------------------------------------------------------
# 5. Acoustic VAD (<1ms per 32ms frame)
# ---------------------------------------------------------------------------
def test_vad_speech_vs_silence_and_latency() -> None:
    vad = VoiceActivityDetector()
    silence_frame = np.zeros(512, dtype=np.int16).tobytes()
    speech_pcm = _synth_voice_pcm16(140.0, duration_s=0.45, amplitude=0.5)

    # Silence frames stay IDLE
    for _ in range(5):
        ev = vad.process_frame(silence_frame, epoch=1)
        assert not ev.is_speech
        assert ev.state == "IDLE"

    # Active speech transitions to USER_SPEAKING within <1ms per frame
    latencies: list[float] = []
    speech_events: list[VADEvent] = []
    for i in range(0, len(speech_pcm), 1024):
        chunk = speech_pcm[i : i + 1024]
        if len(chunk) < 1024:
            break
        ev = vad.process_frame(chunk, epoch=1)
        latencies.append(ev.latency_ms)
        speech_events.append(ev)

    assert any(ev.is_speech for ev in speech_events)
    assert any(ev.state == "USER_SPEAKING" for ev in speech_events)
    # Discard first warmup frame if ONNX JIT ran on frame 0; steady-state median must be <1ms
    steady_latencies = sorted(latencies[1:] if len(latencies) > 2 else latencies)
    median_ms = steady_latencies[len(steady_latencies) // 2]
    assert median_ms < 1.0

    # Verify energy fallback path as well
    vad_energy = VoiceActivityDetector(VADConfig(backend="energy"))
    assert vad_energy.backend == "energy"
    for i in range(0, len(speech_pcm), 1024):
        chunk = speech_pcm[i : i + 1024]
        if len(chunk) == 1024:
            ev = vad_energy.process_frame(chunk, epoch=1)
    assert vad_energy.state == "USER_SPEAKING"


# ---------------------------------------------------------------------------
# 6. Speaker Continuity (Same vs Different Voice)
# ---------------------------------------------------------------------------
def test_speaker_continuity_same_vs_different_voice() -> None:
    for cfg in (
        SpeakerIDConfig(
            enroll_min_ms=400,
            same_speaker_threshold=0.55,
            different_speaker_threshold=0.45,
        ),
        SpeakerIDConfig(
            model_path="models/speaker/nonexistent_fallback.onnx",
            enroll_min_ms=400,
            same_speaker_threshold=0.55,
            different_speaker_threshold=0.45,
        ),
    ):
        tracker = SpeakerContinuityTracker(cfg)
        primary_enroll = _synth_voice_pcm16(
            110.0, duration_s=0.6, amplitude=0.4, formant_f1=500.0, formant_f2=1100.0, seed=1
        )
        primary_same = _synth_voice_pcm16(
            112.0, duration_s=0.5, amplitude=0.28, formant_f1=510.0, formant_f2=1120.0, seed=2
        )
        bystander = _synth_voice_pcm16(
            265.0, duration_s=0.5, amplitude=0.4, formant_f1=850.0, formant_f2=2400.0, seed=3
        )

        ev_enroll = tracker.verify_window(primary_enroll, epoch=1)
        assert tracker.is_enrolled
        assert ev_enroll.speaker_enrolled

        ev_same = tracker.verify_window(primary_same, epoch=1)
        assert ev_same.status == "same_speaker"
        assert ev_same.score >= 0.55

        ev_diff = tracker.verify_window(bystander, epoch=1)
        assert ev_diff.status == "different_speaker"
        assert ev_diff.score < 0.45


# ---------------------------------------------------------------------------
# 7. Turn Detector (Smart Turn / AV Mouth-Closed Fusion)
# ---------------------------------------------------------------------------
def test_turn_detector_av_mouth_fusion() -> None:
    detector = TurnDetector()
    audio = _synth_voice_pcm16(140.0, duration_s=0.5)

    face_closed = FaceStateEvent(epoch=1, face_present=True, mouth_state="mouth_closed")
    face_open = FaceStateEvent(epoch=1, face_present=True, mouth_state="mouth_open")

    # 150ms pause: mouth closed commits turn, mouth open holds turn
    ev_closed = detector.evaluate(
        audio,
        silence_duration_ms=150.0,
        speech_duration_ms=500.0,
        face_state=face_closed,
        epoch=1,
    )
    ev_open = detector.evaluate(
        audio,
        silence_duration_ms=150.0,
        speech_duration_ms=500.0,
        face_state=face_open,
        epoch=1,
    )
    assert ev_closed.is_turn_complete is True
    assert ev_open.is_turn_complete is False

    # Short-circuit <80ms silence in <1ms without running ONNX
    ev_short = detector.evaluate(
        audio,
        silence_duration_ms=40.0,
        speech_duration_ms=500.0,
        face_state=face_closed,
        epoch=1,
    )
    assert ev_short.is_turn_complete is False
    assert ev_short.eou_reason == "silence_below_min"
    assert ev_short.latency_ms < 1.0

    # Deterministic upper-bound commit in <1ms
    ev_upper = detector.evaluate(
        audio,
        silence_duration_ms=350.0,
        speech_duration_ms=500.0,
        face_state=face_closed,
        epoch=1,
    )
    assert ev_upper.is_turn_complete is True
    assert ev_upper.eou_reason == "silence_upper_bound"
    assert ev_upper.latency_ms < 1.0


# ---------------------------------------------------------------------------
# 8. Dynamic Visual Buffer (>85% Static Drop + 100% Scene Change Capture)
# ---------------------------------------------------------------------------
def test_visual_buffer_static_drop_and_scene_change_capture() -> None:
    buf = DynamicVisualBuffer(VisionConfig(max_keyframes=3))
    base = _make_scene_frame(seed=1)

    # Feed 30 static frames (with 1-LSB camera noise) -> >85% dropped
    rng = np.random.default_rng(42)
    kept_static = 0
    for i in range(30):
        noisy = np.clip(base.astype(np.int16) + rng.integers(-1, 2, size=base.shape), 0, 255).astype(np.uint8)
        kf = buf.process_frame(noisy, epoch=1)
        if kf is not None:
            kept_static += 1

    assert kept_static == 1
    assert buf.drop_rate_pct > 85.0
    assert buf.token_savings_pct > 85.0

    # Feed 5 distinct scene changes -> 100% captured, ring buffer bounded at 3
    buf.reset()
    captured = 0
    for s in range(10, 15):
        kf = buf.process_frame(_make_scene_frame(seed=s), epoch=2)
        if kf is not None:
            assert kf.width == 384
            assert kf.height == 384
            assert len(kf.jpeg_bytes) > 0
            captured += 1

    assert captured == 5
    assert len(buf.get_keyframes()) == 3


def test_visual_buffer_semantic_hook() -> None:
    # Semantic encoder returns identical vector -> suppresses borderline change
    buf = DynamicVisualBuffer(
        VisionConfig(dhash_threshold=4, mobileclip_similarity_threshold=0.90),
        semantic_encoder=lambda _img: np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    f1 = _make_scene_frame(seed=100)
    f2 = f1.copy()
    # Small corner patch alters dhash slightly without major scene change
    cv2.rectangle(f2, (0, 0), (140, 140), (240, 240, 240), -1)
    assert buf.process_frame(f1) is not None
    assert buf.process_frame(f2) is None


# ---------------------------------------------------------------------------
# 9. Face Features Extraction & Fallback
# ---------------------------------------------------------------------------
def test_face_features_extraction_and_fallback() -> None:
    extractor = FaceFeatureExtractor()
    # Graceful fallback on blank/absent face frame
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    absent_ev = extractor.process_frame(blank, epoch=1)
    assert absent_ev.face_present is False
    assert absent_ev.gaze_direction == "user_away"
    assert absent_ev.mouth_state == "mouth_closed"

    # Euler extraction from identity 4x4 matrix -> (0, 0, 0)
    yaw, pitch, roll = extractor.extract_euler_from_matrix(np.eye(4, dtype=np.float64))
    assert abs(yaw) < 1e-4 and abs(pitch) < 1e-4 and abs(roll) < 1e-4

    # Gaze & mouth state classification + 150ms motion variance -> actively_speaking
    base_ns = time.perf_counter_ns()
    ev1 = extractor.build_state_from_features(
        epoch=1,
        face_present=True,
        blendshapes={"jawOpen": 0.02, "mouthSmileLeft": 0.6, "mouthSmileRight": 0.6},
        mar=0.05,
        yaw=2.0,
        pitch=1.0,
        timestamp_ns=base_ns,
    )
    assert ev1.gaze_direction == "looking_at_camera"
    assert ev1.mouth_state == "mouth_closed"
    assert ev1.smiling is True

    ev2 = extractor.build_state_from_features(
        epoch=1,
        face_present=True,
        blendshapes={"jawOpen": 0.35},
        mar=0.40,
        yaw=0.0,
        pitch=0.0,
        timestamp_ns=base_ns + 40_000_000,
    )
    assert ev2.mouth_state == "actively_speaking"

    # Looking away head pose
    ev_away = extractor.build_state_from_features(
        epoch=1,
        face_present=True,
        blendshapes={"jawOpen": 0.0},
        yaw=45.0,
        pitch=0.0,
    )
    assert ev_away.gaze_direction == "user_away"

    # Normalized tracking geometry extraction from 478 landmarks
    class _Lm:
        def __init__(self, x: float, y: float) -> None:
            self.x = x
            self.y = y

    mock_lms = [_Lm(0.3 + 0.4 * ((i % 17) / 16.0), 0.25 + 0.5 * ((i // 17) / 28.0)) for i in range(478)]
    geom = FaceFeatureExtractor.extract_tracking_geometry(mock_lms)
    assert geom["bbox"] is not None and len(geom["bbox"]) == 4
    assert geom["left_eye"] is not None and geom["right_eye"] is not None
    assert geom["left_iris"] is not None and geom["right_iris"] is not None
    assert geom["nose_tip"] is not None
    assert geom["mouth_box"] is not None and len(geom["mouth_box"]) == 4
    assert len(geom["mouth_points"]) == 12
    assert len(geom["landmarks_subset"]) == 20

    ev_geom = extractor.build_state_from_features(
        epoch=1,
        face_present=True,
        blendshapes={"jawOpen": 0.0},
        geometry=geom,
    )
    assert ev_geom.bbox == geom["bbox"]
    assert ev_geom.mouth_box == geom["mouth_box"]
    assert len(ev_geom.mouth_points) == 12
    extractor.close()


# ---------------------------------------------------------------------------
# 10. Tri-Modal Barge-In Controller
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_barge_in_closed_mouth_suppressed_and_open_mouth_triggers() -> None:
    epoch_counter = EpochCounter(initial=1)
    bus = AsyncEventBus()
    profiler = StageProfiler()
    tracker = SpeakerContinuityTracker(SpeakerIDConfig(enroll_min_ms=300))
    primary_voice = _synth_voice_pcm16(
        115.0, duration_s=0.5, formant_f1=500.0, formant_f2=1100.0, seed=11
    )
    tracker.enroll(primary_voice)

    controller = BargeInController(
        epoch_counter=epoch_counter,
        config=BargeInConfig(onset_frames_required=2, stage2_verify_delay_ms=20),
        speaker_tracker=tracker,
        bus=bus,
        profiler=profiler,
    )

    cancelled_epochs: list[tuple[int, float]] = []
    controller.register_cancel_callback(lambda ep, ms: cancelled_epochs.append((ep, ms)))

    # Agent starts speaking in epoch 1
    controller.set_agent_speaking(True)
    bus.publish_nowait("audio_out", InferenceChunkEvent(epoch=1, text_delta="old"))

    speech_vad = VADEvent(epoch=1, is_speech=True, probability=0.92, state="USER_SPEAKING")
    closed_face = FaceStateEvent(epoch=1, face_present=True, mouth_state="mouth_closed", lip_motion_energy=0.0)

    # 1) Closed mouth + loud acoustic onset -> SUPPRESSED!
    for _ in range(3):
        ev = await controller.process_step(
            vad_event=speech_vad,
            face_state=closed_face,
            audio_pcm16=primary_voice[:1024],
            played_ms=420.0,
        )
        assert ev is None

    assert controller.suppressed_false_barge_in >= 1
    assert epoch_counter.current == 1
    assert len(cancelled_epochs) == 0

    # Reset onset by passing one silence frame, then open-mouth speech onset -> TRIGGERS <150ms!
    await controller.process_step(
        vad_event=VADEvent(epoch=1, is_speech=False, probability=0.05, state="AGENT_SPEAKING"),
        face_state=closed_face,
    )
    open_face = FaceStateEvent(epoch=1, face_present=True, mouth_state="actively_speaking", lip_motion_energy=0.01)

    t0 = time.perf_counter_ns()
    ev1 = await controller.process_step(
        vad_event=speech_vad,
        face_state=open_face,
        audio_pcm16=primary_voice[:1024],
        played_ms=480.0,
    )
    assert ev1 is None  # 1st frame of 2-frame onset
    ev2 = await controller.process_step(
        vad_event=speech_vad,
        face_state=open_face,
        audio_pcm16=primary_voice[1024:],
        played_ms=512.0,
    )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    assert ev2 is not None
    assert ev2.stage == 1
    assert ev2.epoch == 2
    assert ev2.previous_epoch == 1
    assert elapsed_ms < 150.0
    assert epoch_counter.current == 2
    assert cancelled_epochs == [(2, 512.0)]
    # Zombie packet from epoch 1 was purged from audio_out queue
    assert bus.audio_out_q.qsize() == 0

    # Stage 2 async speaker verification completes cleanly
    stage2 = await controller.wait_stage2()
    assert stage2 is not None
    assert stage2.stage == 2
    assert stage2.speaker_status == "same_speaker"

    await controller.close()
    bus.close()


@pytest.mark.asyncio
async def test_barge_in_audio_only_fallback_when_face_absent() -> None:
    epoch_counter = EpochCounter(initial=5)
    controller = BargeInController(
        epoch_counter=epoch_counter,
        config=BargeInConfig(onset_frames_required=2),
    )
    controller.set_agent_speaking(True)

    vad = VADEvent(epoch=5, is_speech=True, probability=0.9, state="USER_SPEAKING")
    absent_face = FaceStateEvent(epoch=5, face_present=False, mouth_state="mouth_closed")

    assert await controller.process_step(vad_event=vad, face_state=absent_face, played_ms=100.0) is None
    ev = await controller.process_step(vad_event=vad, face_state=absent_face, played_ms=132.0)
    assert ev is not None
    assert ev.epoch == 6
    assert ev.reason == "audio_only_face_absent"
    await controller.close()


@pytest.mark.asyncio
async def test_barge_in_balanced_sensitivity_rejects_echo_and_transients() -> None:
    epoch_counter = EpochCounter(initial=1)
    controller = BargeInController(epoch_counter=epoch_counter, grace_period_ms=0.0)
    assert controller.onset_frames_required == 4
    assert controller.barge_in_vad_threshold == pytest.approx(0.78)
    assert controller.barge_in_rms_threshold == pytest.approx(0.022)

    loud_voice = _synth_voice_pcm16(130.0, duration_s=0.3, amplitude=0.30, seed=21)
    quiet_echo = _synth_voice_pcm16(130.0, duration_s=0.3, amplitude=0.005, seed=22)
    open_face = FaceStateEvent(
        epoch=1, face_present=True, mouth_state="actively_speaking", lip_motion_energy=0.012, jaw_open=0.30
    )
    micro_face = FaceStateEvent(
        epoch=1, face_present=True, mouth_state="mouth_closed", lip_motion_energy=0.005, jaw_open=0.10
    )

    controller.set_agent_speaking(True)

    # 1) Low-RMS residual speaker echo rejected even if VAD probability is high
    high_vad = VADEvent(epoch=1, is_speech=True, probability=0.90, state="USER_SPEAKING")
    for _ in range(6):
        assert (
            await controller.process_step(
                vad_event=high_vad, face_state=open_face, audio_pcm16=quiet_echo[:1024], played_ms=400.0
            )
            is None
        )

    # 2) Moderate VAD probability (<0.78) rejected even when is_speech=True
    mid_vad = VADEvent(epoch=1, is_speech=True, probability=0.60, state="USER_SPEAKING")
    for _ in range(6):
        assert (
            await controller.process_step(
                vad_event=mid_vad, face_state=open_face, audio_pcm16=loud_voice[:1024], played_ms=420.0
            )
            is None
        )

    # 3) 2-frame transient rejected under balanced 4-frame onset requirement
    for _ in range(2):
        assert (
            await controller.process_step(
                vad_event=high_vad, face_state=open_face, audio_pcm16=loud_voice[:1024], played_ms=440.0
            )
            is None
        )
    silence_vad = VADEvent(epoch=1, is_speech=False, probability=0.05, state="SILENT")
    await controller.process_step(vad_event=silence_vad, face_state=open_face)

    # 4) Closed-mouth micro-expression suppressed
    for _ in range(4):
        assert (
            await controller.process_step(
                vad_event=high_vad, face_state=micro_face, audio_pcm16=loud_voice[:1024], played_ms=460.0
            )
            is None
        )
    assert controller.suppressed_false_barge_in >= 1
    await controller.process_step(vad_event=silence_vad, face_state=micro_face)

    # 5) 4 consecutive loud open-mouth frames trigger in <150ms
    t0 = time.perf_counter_ns()
    triggered = None
    for idx in range(4):
        chunk = loud_voice[idx * 1024 : (idx + 1) * 1024]
        triggered = await controller.process_step(
            vad_event=high_vad, face_state=open_face, audio_pcm16=chunk, played_ms=500.0 + idx * 32.0
        )
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    assert triggered is not None
    assert elapsed_ms < 150.0

    # 6) AEC grace window + sensitivity preset updates
    grace_ctrl = BargeInController(epoch_counter=EpochCounter(1), grace_period_ms=250.0)
    grace_ctrl.set_agent_speaking(True)
    for _ in range(5):
        assert (
            await grace_ctrl.process_step(
                vad_event=high_vad, face_state=open_face, audio_pcm16=loud_voice[:1024], played_ms=120.0
            )
            is None
        )
    strict_cfg = grace_ctrl.set_sensitivity("strict")
    assert strict_cfg["onset_frames_required"] == 5
    assert strict_cfg["barge_in_vad_threshold"] == pytest.approx(0.85)
    assert strict_cfg["barge_in_rms_threshold"] == pytest.approx(0.035)
    fast_cfg = grace_ctrl.set_sensitivity("fast")
    assert fast_cfg["onset_frames_required"] == 2
    assert fast_cfg["barge_in_vad_threshold"] == pytest.approx(0.65)
    assert fast_cfg["barge_in_rms_threshold"] == pytest.approx(0.015)

    await controller.close()
    await grace_ctrl.close()


@pytest.mark.asyncio
async def test_session_handle_audio_frame_nonblocking() -> None:
    from backend.config import load_config
    from backend.core.session import SessionOrchestrator

    cfg = load_config()
    cfg.profiles["simulation"]["use_kokoro_if_available"] = False
    sent: list[dict] = []

    async def _send_json(msg: dict) -> None:
        sent.append(msg)

    async def _send_binary(_buf: bytes) -> None:
        return None

    session = SessionOrchestrator(
        config=cfg,
        profile="simulation",
        send_json=_send_json,
        send_binary=_send_binary,
    )
    orig_push = session.speaker_tracker.push_speech_frame

    def _slow_push(pcm16: bytes, *, epoch: int = 0) -> None:
        time.sleep(0.03)
        orig_push(pcm16, epoch=epoch)

    session.speaker_tracker.push_speech_frame = _slow_push  # type: ignore[method-assign]

    speech_chunk = _synth_voice_pcm16(150.0, duration_s=0.32, amplitude=0.35, seed=31)[:1024]
    silence_chunk = bytes(1024)

    max_call_ms = 0.0
    for frame in [speech_chunk] * 8 + [silence_chunk] * 4:
        t0 = time.perf_counter_ns()
        await session.handle_audio_frame(frame, epoch=1)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        max_call_ms = max(max_call_ms, elapsed_ms)

    # Even with a 30ms synchronous speaker encoder, handle_audio_frame stays non-blocking
    assert max_call_ms < 20.0
    await session.close()


@pytest.mark.asyncio
async def test_session_preroll_pause_continuity_and_finalize_always_runs() -> None:
    from backend.config import load_config
    from backend.core.events import VADEvent
    from backend.core.session import SessionOrchestrator

    cfg = load_config()
    cfg.profiles["simulation"]["use_kokoro_if_available"] = False
    cfg.turn_detector.silence_ms_default = 200.0
    cfg.turn_detector.silence_ms_mouth_closed = 200.0

    class _FakeASR:
        def __init__(self) -> None:
            self.accepted: list[bytes] = []
            self.finalize_calls: int = 0
            self.reset_calls: int = 0

        def accept_pcm16(self, pcm: bytes) -> str:
            self.accepted.append(pcm)
            return "hello world"

        def finalize(self) -> str:
            self.finalize_calls += 1
            return "hello world today"

        def reset(self) -> None:
            self.reset_calls += 1

    sent: list[dict] = []

    async def _send_json(msg: dict) -> None:
        sent.append(msg)

    async def _send_binary(_buf: bytes) -> None:
        return None

    session = SessionOrchestrator(
        config=cfg,
        profile="simulation",
        send_json=_send_json,
        send_binary=_send_binary,
    )
    fake_asr = _FakeASR()
    session.asr = fake_asr

    # 1) Feed 4 distinct idle frames (128ms pre-roll), then 8 speech frames, then 2 pause frames
    pre_frames = [bytes([10 + i]) * 1024 for i in range(4)]
    speech_frames = [bytes([30 + i]) * 1024 for i in range(8)]
    pause_frames = [bytes([50 + i]) * 1024 for i in range(2)]
    resume_frames = [bytes([60 + i]) * 1024 for i in range(2)]
    tail_frames = [bytes([70 + i]) * 1024 for i in range(11)]

    # Deterministic mock VAD sequence so pre-roll, pause continuity, and EOU trigger predictably
    vad_script: list[tuple[bool, float, float]] = (
        [(False, 0.0, 0.0)] * len(pre_frames)
        + [(True, 32.0 * (i + 1), 0.0) for i in range(len(speech_frames))]
        + [(False, 256.0, 32.0 * (i + 1)) for i in range(len(pause_frames))]
        + [(True, 256.0 + 32.0 * (i + 1), 0.0) for i in range(len(resume_frames))]
        + [(False, 320.0, 32.0 * (i + 1)) for i in range(len(tail_frames))]
    )
    vad_idx = 0

    def _mock_vad(_pcm: bytes, epoch: int = 0) -> VADEvent:
        nonlocal vad_idx
        is_sp, sp_ms, sil_ms = vad_script[min(vad_idx, len(vad_script) - 1)]
        vad_idx += 1
        return VADEvent(
            epoch=epoch,
            is_speech=is_sp,
            probability=0.92 if is_sp else 0.05,
            state="USER_SPEAKING" if is_sp else "SILENT",
            speech_duration_ms=sp_ms,
            silence_duration_ms=sil_ms,
        )

    session.vad.process_frame = _mock_vad  # type: ignore[method-assign]

    for f in pre_frames:
        await session.handle_audio_frame(f, epoch=1)
    assert len(fake_asr.accepted) == 0  # Nothing fed while idle

    for f in speech_frames:
        await session.handle_audio_frame(f, epoch=1)
    # Pre-roll frames were flushed BEFORE the first active speech frame
    assert fake_asr.accepted[:4] == pre_frames
    assert fake_asr.accepted[4:12] == speech_frames

    # Mid-sentence pause frames MUST continue flowing to ASR seamlessly
    for f in pause_frames:
        await session.handle_audio_frame(f, epoch=1)
    assert fake_asr.accepted[12:14] == pause_frames

    # Resume speech briefly then trail into silence past 320ms upper bound; make partial old (>100ms)
    for f in resume_frames:
        await session.handle_audio_frame(f, epoch=1)
    session._last_partial_change_ns = time.perf_counter_ns() - 250_000_000

    for f in tail_frames:
        session._last_eou_eval_ns = 0
        await session.handle_audio_frame(f, epoch=1)
        if session._eou_task is not None:
            await session._eou_task
            if any(m.get("type") == "user_transcript" and m.get("is_final") for m in sent):
                break

    # finalize() must ALWAYS run (never skipped), delivering trailing word "today"
    assert fake_asr.finalize_calls == 1
    finals = [m for m in sent if m.get("type") == "user_transcript" and m.get("is_final")]
    assert len(finals) == 1
    assert finals[0]["text"] == "hello world today"

    # 2) Stray 1-frame noise burst (<220ms speech + empty transcript) is ignored cleanly
    launched_before = session.epoch_counter.current
    session.asr = None
    session._speech_chunks = [bytes(1024)]
    session._speech_frames_count = 1
    session._silence_onset_ns = time.perf_counter_ns()
    await session._evaluate_and_commit_eou(
        audio_snapshot=bytes(1024),
        silence_duration_ms=350.0,
        speech_duration_ms=64.0,
        vad_ms=0.5,
        epoch=session.epoch_counter.current,
    )
    assert session.epoch_counter.current == launched_before
    await session.close()


@pytest.mark.asyncio
async def test_session_visual_change_gating_and_start_interview() -> None:
    from backend.config import load_config
    from backend.core.session import SessionOrchestrator

    cfg = load_config()
    cfg.profiles["simulation"]["use_kokoro_if_available"] = False
    sent: list[dict] = []
    sent_bin: list[bytes] = []

    async def _send_json(msg: dict) -> None:
        sent.append(msg)

    async def _send_binary(buf: bytes) -> None:
        sent_bin.append(buf)

    session = SessionOrchestrator(
        config=cfg,
        profile="simulation",
        send_json=_send_json,
        send_binary=_send_binary,
    )

    captured_requests = []
    orig_stream = session.engine.stream_response

    async def _spy_stream(req):
        captured_requests.append(req)
        async for chunk in orig_stream(req):
            yield chunk

    session.engine.stream_response = _spy_stream  # type: ignore[method-assign]

    # Start interview emits greeting transcript + audio
    await session.handle_start_interview()
    if session._inference_task is not None:
        await session._inference_task
    assert len(sent_bin) > 0
    assert any(
        m.get("type") == "transcript" and m.get("role") == "assistant" and "Alex" in m.get("text", "")
        for m in sent
    )

    # Frame 1 -> Turn 0 sends visual_changed=True; Turn 1 without new keyframe sends visual_changed=False
    await session.handle_video_frame(_make_scene_frame(seed=7), epoch=1)
    await session.handle_text_turn("First answer")
    if session._inference_task is not None:
        await session._inference_task
    assert captured_requests[-1].metadata["visual_changed"] is True
    assert len(captured_requests[-1].keyframes_jpeg) >= 1

    await session.handle_text_turn("Second answer with static scene")
    if session._inference_task is not None:
        await session._inference_task
    assert captured_requests[-1].metadata["visual_changed"] is False

    # Distinct new scene -> keyframe captured -> visual_changed=True again
    await session.handle_video_frame(_make_scene_frame(seed=99), epoch=1)
    await session.handle_text_turn("Third answer after scene change")
    if session._inference_task is not None:
        await session._inference_task
    assert captured_requests[-1].metadata["visual_changed"] is True
    assert len(captured_requests[-1].keyframes_jpeg) >= 1

    await session.close()
