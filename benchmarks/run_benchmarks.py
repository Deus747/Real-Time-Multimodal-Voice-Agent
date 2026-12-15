"""Automated multi-run benchmark harness for audio ingestion, vision, streaming inference, and barge-in."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from backend.inference import InferenceEngine
    from benchmarks.fixtures import SpeakerClipSet

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

RESULTS_DIR = _REPO_ROOT / "benchmarks" / "results"
# External speech clips provide real human utterances; synthetic tones are correctly rejected by
# Smart Turn and cannot measure EOU accuracy.
EXTERNAL_CLIP_UTTERANCES = 10
TURN_PAUSE_MS = 300.0
TURN_OPEN_MOUTH_PAUSE_MS = 160.0
TURN_TRUNCATION_RATIO = 0.60
E2E_TTFAB_FILES = {
    "audio_only": ("e2e_ttfab_audio_only.json", "Audio-only"),
    "with_video": ("e2e_ttfab.json", "With video"),
}


def compute_stats(values: list[float]) -> dict[str, float]:
    """Compute summary statistics (count, mean, p50, p95, p99, min, max)."""
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 3),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def query_gpu_info() -> dict[str, Any]:
    """Capture GPU model, total VRAM, and current VRAM usage via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "available": True,
            "name": parts[0],
            "vram_used_mib": int(parts[1]),
            "vram_total_mib": int(parts[2]),
            "driver_version": parts[3],
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def load_real_speech_utterances() -> list[tuple[str, np.ndarray]]:
    """Complete human utterances at 16 kHz from an optional external video clip."""
    utterances: list[tuple[str, np.ndarray]] = []
    try:
        from benchmarks.e2e_ttfab import load_youtube_audio, youtube_utterances

        segments = youtube_utterances(load_youtube_audio(), EXTERNAL_CLIP_UTTERANCES)
        utterances.extend((f"clip_{idx}", seg) for idx, seg in enumerate(segments))
    except Exception as exc:
        print(f"[BENCH] External speech clip unavailable ({exc}); skipping it for EOU")
    return utterances


def midword_cut_index(pcm: np.ndarray, ratio: float = TURN_TRUNCATION_RATIO) -> int:
    """Sample index at ~`ratio` of the clip, snapped inside the nearest loud 10 ms window."""
    win = 160
    n_frames = len(pcm) // win
    if n_frames == 0:
        return max(1, int(len(pcm) * ratio))
    frames = pcm[: n_frames * win].astype(np.float32).reshape(n_frames, win) / 32768.0
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9)
    loud = np.nonzero(rms_db > -45.0)[0]
    target = int(round(n_frames * ratio))
    window = int(loud[np.argmin(np.abs(loud - target))]) if loud.size else target
    return min(len(pcm) - 1, window * win + win // 2)


def clear_kokoro_clip_cache() -> None:
    """Drop Kokoro's deterministic per-text clip cache so timed turns measure real GPU synthesis."""
    from backend.inference import base as inference_base

    inference_base._KOKORO_CLIP_CACHE.clear()


def load_e2e_ttfab_summary() -> dict[str, Any]:
    """Load the stored end-to-end TTFAB benchmark results, when present."""
    loaded: dict[str, Any] = {}
    for key, (filename, label) in E2E_TTFAB_FILES.items():
        path = RESULTS_DIR / filename
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[BENCH] Failed to load {path}: {exc}")
            continue
        data.pop("turn_log", None)
        data["label"] = label
        data["file"] = filename
        loaded[key] = data
    return loaded


def benchmark_phase1(
    clips: SpeakerClipSet,
    real_speech: list[tuple[str, np.ndarray]],
) -> dict[str, Any]:
    """Benchmark Silero VAD, ERes2NetV2 Speaker Continuity, and Smart Turn v3 EOU."""
    from backend.audio.speaker_id import SpeakerContinuityTracker
    from backend.audio.turn_detector import TurnDetector
    from backend.audio.vad import VoiceActivityDetector
    from backend.config import load_config
    from backend.core.events import FaceStateEvent

    cfg = load_config()
    vad = VoiceActivityDetector(cfg.vad, sample_rate=16000, frame_samples=512)
    vad_latencies_ms: list[float] = []
    speech_frames = 0
    total_frames = 0

    pcm_bytes = clips.speaker_a_test
    frame_bytes = 512 * 2
    for offset in range(0, len(pcm_bytes) - frame_bytes + 1, frame_bytes):
        ev = vad.process_frame(pcm_bytes[offset : offset + frame_bytes], epoch=1)
        vad_latencies_ms.append(ev.latency_ms)
        total_frames += 1
        if ev.is_speech:
            speech_frames += 1

    # Speaker Continuity: enroll speaker A on active speech, then compare speaker A vs speaker B
    spk = SpeakerContinuityTracker(cfg.speaker_id, sample_rate=16000)
    vad_spk = VoiceActivityDetector(cfg.vad, sample_rate=16000, frame_samples=512)
    enroll_pcm = clips.speaker_a_enroll
    for offset in range(0, len(enroll_pcm) - frame_bytes + 1, frame_bytes):
        chunk = enroll_pcm[offset : offset + frame_bytes]
        v_ev = vad_spk.process_frame(chunk, epoch=1)
        spk.push_speech_frame(chunk, epoch=1, is_speech=v_ev.is_speech)

    # Reset buffer (preserving enrolled embedding) before testing speaker A vs speaker B
    spk._audio_buffer.clear()
    spk._buffered_samples = 0
    spk._samples_since_eval = 0
    vad_spk.reset_states()

    same_scores: list[float] = []
    same_hits = 0
    for offset in range(0, len(clips.speaker_a_test) - frame_bytes + 1, frame_bytes):
        chunk = clips.speaker_a_test[offset : offset + frame_bytes]
        v_ev = vad_spk.process_frame(chunk, epoch=1)
        ev = spk.push_speech_frame(chunk, epoch=1, is_speech=v_ev.is_speech)
        if ev is not None:
            same_scores.append(ev.score)
            if ev.status == "same_speaker":
                same_hits += 1

    spk._audio_buffer.clear()
    spk._buffered_samples = 0
    spk._samples_since_eval = 0
    vad_spk.reset_states()

    diff_scores: list[float] = []
    diff_hits = 0
    for offset in range(0, len(clips.speaker_b_test) - frame_bytes + 1, frame_bytes):
        chunk = clips.speaker_b_test[offset : offset + frame_bytes]
        v_ev = vad_spk.process_frame(chunk, epoch=1)
        ev = spk.push_speech_frame(chunk, epoch=1, is_speech=v_ev.is_speech)
        if ev is not None:
            diff_scores.append(ev.score)
            if ev.status in ("different_speaker", "uncertain"):
                diff_hits += 1

    # Smart Turn v3 EOU on real human speech. The orchestrator feeds it the speech-only
    # utterance snapshot plus the observed end-of-speech pause, so the same snapshot is used
    # here: complete utterance at a 300 ms pause vs. the same utterance cut mid-word at 60 %.
    turn_det = TurnDetector(cfg.turn_detector, sample_rate=16000)
    turn_latencies_ms: list[float] = []
    utterances = real_speech or [
        ("synthetic_fallback", np.frombuffer(clips.speaker_a_test, dtype="<i2").copy())
    ]
    complete_probs: list[float] = []
    complete_commits = 0
    incomplete_probs: list[float] = []
    incomplete_holds = 0
    open_holds = 0
    face_closed = FaceStateEvent(epoch=1, face_present=True, mouth_state="mouth_closed")
    face_open = FaceStateEvent(epoch=1, face_present=True, mouth_state="mouth_open")

    for _name, utterance in utterances:
        if utterance.size < 16000 * 0.5:
            continue
        cut = utterance[: midword_cut_index(utterance)]
        speech_ms = utterance.size * 1000.0 / 16000.0
        cut_ms = cut.size * 1000.0 / 16000.0

        ev_complete = turn_det.evaluate(
            utterance,
            silence_duration_ms=TURN_PAUSE_MS,
            speech_duration_ms=speech_ms,
            face_state=face_closed,
            epoch=1,
        )
        turn_latencies_ms.append(ev_complete.latency_ms)
        complete_probs.append(ev_complete.probability)
        if ev_complete.is_turn_complete:
            complete_commits += 1

        ev_incomplete = turn_det.evaluate(
            cut,
            silence_duration_ms=TURN_PAUSE_MS,
            speech_duration_ms=cut_ms,
            face_state=face_closed,
            epoch=1,
        )
        turn_latencies_ms.append(ev_incomplete.latency_ms)
        incomplete_probs.append(ev_incomplete.probability)
        if not ev_incomplete.is_turn_complete:
            incomplete_holds += 1

        ev_open = turn_det.evaluate(
            cut,
            silence_duration_ms=TURN_OPEN_MOUTH_PAUSE_MS,
            speech_duration_ms=cut_ms,
            face_state=face_open,
            epoch=1,
        )
        turn_latencies_ms.append(ev_open.latency_ms)
        if not ev_open.is_turn_complete:
            open_holds += 1

    utterance_count = max(1, len(complete_probs))
    real_speech_used = any(name != "synthetic_fallback" for name, _ in utterances)

    return {
        "clip_source": clips.source,
        "vad": {
            "backend": vad.backend,
            "frames_tested": total_frames,
            "speech_detection_rate_pct": round((speech_frames / max(1, total_frames)) * 100.0, 2),
            "latency_ms": compute_stats(vad_latencies_ms),
        },
        "speaker_id": {
            "backend": spk.backend,
            "same_speaker_windows": len(same_scores),
            "same_speaker_mean_score": round(float(np.mean(same_scores)) if same_scores else 0.0, 4),
            "same_speaker_accuracy_pct": round((same_hits / max(1, len(same_scores))) * 100.0, 2),
            "diff_speaker_windows": len(diff_scores),
            "diff_speaker_mean_score": round(float(np.mean(diff_scores)) if diff_scores else 0.0, 4),
            "diff_speaker_separation_pct": round((diff_hits / max(1, len(diff_scores))) * 100.0, 2),
        },
        "turn_detector": {
            "backend": turn_det.backend,
            "latency_ms": compute_stats(turn_latencies_ms),
            "speech": "real_speech" if real_speech_used else "synthetic_fallback",
            "utterances": len(complete_probs),
            "pause_ms": TURN_PAUSE_MS,
            "truncation_pct": round(TURN_TRUNCATION_RATIO * 100.0, 1),
            "mean_complete_probability": (
                round(float(np.mean(complete_probs)), 3) if complete_probs else 0.0
            ),
            "mean_incomplete_probability": (
                round(float(np.mean(incomplete_probs)), 3) if incomplete_probs else 0.0
            ),
            "mouth_closed_eou_rate_pct": round((complete_commits / utterance_count) * 100.0, 2),
            "incomplete_hold_rate_pct": round((incomplete_holds / utterance_count) * 100.0, 2),
            "mouth_open_hold_rate_pct": round((open_holds / utterance_count) * 100.0, 2),
        },
    }


def benchmark_phase2() -> dict[str, Any]:
    """Benchmark DynamicVisualBuffer compression/recall and MediaPipe FaceLandmarker CPU time."""
    from backend.config import load_config
    from backend.vision.face_features import FaceFeatureExtractor
    from backend.vision.frame_filter import DynamicVisualBuffer
    from benchmarks.fixtures import generate_scene_change_sequence, generate_static_webcam_frames

    cfg = load_config()
    buf_static = DynamicVisualBuffer(cfg.vision)
    for frame in generate_static_webcam_frames(n_frames=30):
        buf_static.process_frame(frame, epoch=1)
    static_stats = buf_static.stats()

    buf_dyn = DynamicVisualBuffer(cfg.vision)
    dyn_frames, change_indices = generate_scene_change_sequence(n_static_per_scene=10)
    kept_indices: list[int] = []
    filter_latencies_ms: list[float] = []
    for idx, frame in enumerate(dyn_frames):
        t0 = time.perf_counter_ns()
        kf = buf_dyn.process_frame(frame, epoch=1)
        filter_latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        if kf is not None:
            kept_indices.append(idx)

    scene_hits = sum(1 for c in change_indices if c in kept_indices)
    dyn_stats = buf_dyn.stats()

    face_ext = FaceFeatureExtractor(cfg.vision)
    face_latencies_ms: list[float] = []
    for frame in dyn_frames[:20]:
        ev = face_ext.process_frame(frame, epoch=1)
        face_latencies_ms.append(ev.latency_ms)

    return {
        "visual_filter_static": static_stats,
        "visual_filter_dynamic": {
            **dyn_stats,
            "scene_changes_expected": len(change_indices),
            "scene_changes_captured": scene_hits,
            "scene_change_recall_pct": round((scene_hits / max(1, len(change_indices))) * 100.0, 2),
            "latency_ms": compute_stats(filter_latencies_ms),
        },
        "face_landmarker": {
            "backend": face_ext.backend,
            "latency_ms": compute_stats(face_latencies_ms),
        },
    }


async def benchmark_inference_engine(
    engine: InferenceEngine,
    *,
    label: str,
    runs: int,
    include_image: bool,
    warmup_turns: int = 1,
) -> dict[str, Any]:
    """Run N inference turns and compute TTFAB + total response latency statistics."""
    from backend.inference import InferenceRequest
    from benchmarks.fixtures import make_sample_jpeg

    await engine.warmup()
    jpeg = make_sample_jpeg((45, 175, 70), size=384)
    prompts = [
        "State the main color or status in one short sentence.",
        "Confirm you can respond clearly in under eight words.",
        "Give a brief spoken status update now.",
    ]

    # Warmup turns (compiles shaders/pipelines on first GPU run without polluting P50/P95)
    for w in range(warmup_turns):
        w_req = InferenceRequest(
            epoch=100 + w,
            user_transcript="Warmup check.",
            keyframes_jpeg=[jpeg] if include_image else [],
            face_state_summary="[User: looking_at_camera, mouth_closed]",
            speaker_state_summary="same_speaker (0.88)",
            metadata={"max_tokens": 24},
        )
        async for _ in engine.stream_response(w_req):
            pass

    ttfab_ms_list: list[float] = []
    total_ms_list: list[float] = []
    audio_bytes_list: list[int] = []

    for idx in range(runs):
        # Kokoro deterministically caches audio per text, and the openers of scripted/LLM
        # replies repeat; drop the cache so TTFAB measures real GPU synthesis, not a dict hit.
        clear_kokoro_clip_cache()
        req = InferenceRequest(
            epoch=200 + idx,
            user_transcript=prompts[idx % len(prompts)],
            keyframes_jpeg=[jpeg] if include_image else [],
            face_state_summary="[User: looking_at_camera, mouth_closed]",
            speaker_state_summary="same_speaker (0.88)",
            metadata={"max_tokens": 28},
        )
        t0 = time.perf_counter_ns()
        first_audio_ms: float | None = None
        total_pcm = 0
        async for ch in engine.stream_response(req):
            if ch.pcm24k_bytes:
                if first_audio_ms is None:
                    first_audio_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                total_pcm += len(ch.pcm24k_bytes)
        total_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if first_audio_ms is not None:
            ttfab_ms_list.append(first_audio_ms)
        total_ms_list.append(total_ms)
        audio_bytes_list.append(total_pcm)

    return {
        "label": label,
        "engine": engine.name,
        "include_image": include_image,
        "runs": runs,
        "warmup_turns_excluded": warmup_turns,
        "tts_cache_cleared_before_run": True,
        "ttfab_ms": compute_stats(ttfab_ms_list),
        "total_turn_ms": compute_stats(total_ms_list),
        "mean_audio_bytes": int(round(float(np.mean(audio_bytes_list)))) if audio_bytes_list else 0,
    }


def benchmark_asr(clip_pcm16: bytes, clip_source: str) -> dict[str, Any]:
    """Time Parakeet TDT `finalize()` on a real utterance after warming the matching GPU shape."""
    from backend.audio.asr import StreamingASREngine

    asr = StreamingASREngine()
    clip_seconds = len(clip_pcm16) / 2 / 16000.0
    asr.warmup(float(math.ceil(clip_seconds)))
    finalize_ms: list[float] = []
    transcript = ""
    for _ in range(3):
        asr.accept_pcm16(clip_pcm16)
        t0 = time.perf_counter()
        transcript = asr.finalize()
        finalize_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = compute_stats(finalize_ms)
    return {
        "backend": asr.backend,
        "clip_source": clip_source,
        "clip_seconds": round(clip_seconds, 3),
        "runs": len(finalize_ms),
        "finalize_ms": stats["p50"],
        "finalize_stats": stats,
        "transcript": transcript,
    }


async def benchmark_phase4(clips: SpeakerClipSet, runs: int) -> dict[str, Any]:
    """Benchmark Tri-Modal AV-VAD Barge-In cutoff latency, suppression, and played_ms truncation."""
    from backend.audio.speaker_id import SpeakerContinuityTracker
    from backend.barge_in.controller import BargeInController
    from backend.config import load_config
    from backend.core.context import INTERRUPTION_MARKER, ConversationContextManager
    from backend.core.events import EpochCounter, FaceStateEvent, VADEvent
    from backend.core.telemetry import StageProfiler
    from backend.inference import InferenceRequest
    from benchmarks.fixtures import ScriptedEngine

    cfg = load_config()
    epoch_counter = EpochCounter(1)
    spk = SpeakerContinuityTracker(cfg.speaker_id, sample_rate=16000)

    # Enroll primary speaker A
    frame_bytes = 512 * 2
    for offset in range(0, len(clips.speaker_a_enroll) - frame_bytes + 1, frame_bytes):
        spk.push_speech_frame(clips.speaker_a_enroll[offset : offset + frame_bytes], epoch=1)

    ctrl = BargeInController(
        epoch_counter=epoch_counter,
        config=cfg.barge_in,
        speaker_tracker=spk,
        profiler=StageProfiler(),
        grace_period_ms=0.0,
    )

    # 1. Closed-mouth false barge-in suppression
    closed_suppressed = 0
    face_closed = FaceStateEvent(
        epoch=1, face_present=True, mouth_state="mouth_closed", lip_motion_energy=0.0
    )
    for _ in range(runs):
        ctrl.set_agent_speaking(True)
        for _step in range(cfg.barge_in.onset_frames_required):
            vad_ev = VADEvent(epoch=epoch_counter.current, is_speech=True, probability=0.92, state="USER_SPEAKING")
            ev = await ctrl.process_step(vad_event=vad_ev, face_state=face_closed, played_ms=120.0)
            assert ev is None
        closed_suppressed += 1

    # 2. Open-mouth barge-in + real streaming task cancellation cutoff latency
    sim = ScriptedEngine(chunk_duration_ms=20, first_chunk_delay_ms=5.0, inter_chunk_delay_ms=12.0)
    await sim.warmup()
    cutoff_ms_list: list[float] = []
    face_open = FaceStateEvent(
        epoch=1, face_present=True, mouth_state="actively_speaking", lip_motion_energy=0.015, jaw_open=0.25
    )

    for i in range(runs):
        cur_epoch = epoch_counter.current
        req = InferenceRequest(epoch=cur_epoch, user_transcript="Tell me a detailed explanation of quantum optics.")
        received: list[Any] = []

        async def _stream() -> None:
            async for ch in sim.stream_response(req):
                received.append(ch)

        stream_task = asyncio.create_task(_stream())
        while len(received) < 2:
            await asyncio.sleep(0.002)

        ctrl.set_agent_speaking(True)
        t_start_ns = time.perf_counter_ns()
        cancelled_epoch = False

        async def _on_cancel(new_epoch: int, _played: float) -> None:
            nonlocal cancelled_epoch
            await sim.cancel(cur_epoch)
            stream_task.cancel()
            cancelled_epoch = True

        ctrl._cancel_callbacks = [_on_cancel]
        voiced_frame = (np.sin(np.linspace(0, 20 * np.pi, 512)) * 9000).astype("<i2").tobytes()
        for _step in range(cfg.barge_in.onset_frames_required):
            vad_ev = VADEvent(epoch=cur_epoch, is_speech=True, probability=0.95, state="USER_SPEAKING")
            await ctrl.process_step(
                vad_event=vad_ev,
                face_state=face_open,
                audio_pcm16=voiced_frame,
                played_ms=80.0,
            )
        try:
            await stream_task
        except asyncio.CancelledError:
            pass
        cutoff_ms = (time.perf_counter_ns() - t_start_ns) / 1_000_000.0
        assert cancelled_epoch
        cutoff_ms_list.append(cutoff_ms)

    await sim.close()

    # 3. Context Truncation Accuracy (% exact match to played_ms)
    exact_matches = 0
    for i in range(runs):
        ctx = ConversationContextManager()
        ep = i + 1
        ctx.record_assistant_chunk(ep, "Alpha ", 0.0, 100.0)
        ctx.record_assistant_chunk(ep, "Beta ", 100.0, 200.0)
        ctx.record_assistant_chunk(ep, "Gamma ", 200.0, 300.0)
        ctx.record_assistant_chunk(ep, "Delta", 300.0, 400.0)
        cutoff = 200.0 if (i % 2 == 0) else 100.0
        expected = f"Alpha Beta {INTERRUPTION_MARKER}" if cutoff == 200.0 else f"Alpha {INTERRUPTION_MARKER}"
        actual = ctx.truncate_at_played_ms(ep, cutoff)
        if actual == expected:
            exact_matches += 1

    await ctrl.close()
    return {
        "barge_in_cutoff_ms": compute_stats(cutoff_ms_list),
        "closed_mouth_false_barge_in_rejection_pct": round((closed_suppressed / max(1, runs)) * 100.0, 2),
        "context_truncation_exact_match_pct": round((exact_matches / max(1, runs)) * 100.0, 2),
    }


def _render_e2e_section(e2e: dict[str, Any]) -> list[str]:
    """Render the stored end-to-end TTFAB results as a Markdown section."""
    rows: list[str] = []
    for key in ("audio_only", "with_video"):
        item = e2e.get(key)
        if not item:
            continue
        tt = item.get("ttfab_ms") or {}
        eou = item.get("eou_ms") or {}
        asr = item.get("asr_ms") or {}
        llm = item.get("llm_first_clause_ms") or {}
        tts = item.get("tts_first_clause_ms") or {}
        rows.append(
            f"| {item.get('label', key)} | {tt.get('count', item.get('turns', 'N/A'))} | "
            f"{item.get('answered', 0)}/{item.get('turns', 0)} | "
            f"{tt.get('p50', 'N/A')} ms | {tt.get('p90', 'N/A')} ms | {tt.get('p95', 'N/A')} ms | "
            f"{tt.get('max', 'N/A')} ms | {item.get('under_500ms_pct', 'N/A')}% | "
            f"{item.get('false_endpoints', 'N/A')} | {eou.get('p50', 'N/A')} ms | "
            f"{asr.get('p50', 'N/A')} ms | {llm.get('p50', 'N/A')} ms | {tts.get('p50', 'N/A')} ms |"
        )
    if not rows:
        return []

    return [
        "## End-to-end TTFAB (user speech end -> first agent audio byte)",
        "",
        "| Run | n (timed turns) | Turns answered | P50 | P90 | P95 | Max | <500 ms % | False endpoints | "
        "EOU commit P50 | ASR P50 | LLM first clause P50 | TTS first clause P50 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *rows,
        "",
        "`n` is the number of timed turns in the run. One-time model warmup runs before the timed "
        "turns and is excluded from these statistics. "
        "Measured by `benchmarks/e2e_ttfab.py` with real-time pacing: 16 kHz PCM16 audio in 32 ms "
        "frames, one frame per 32 ms of wall clock (webcam frames in the with-video row), so values "
        "include capture framing, VAD/EOU, ASR, LLM and TTS. TTFAB = last speech sample of the user's "
        "utterance -> first agent audio byte at the server.",
        "",
        "Regenerate with:",
        "",
        "```bash",
        ".venv\\Scripts\\python.exe -m benchmarks.e2e_ttfab --rounds 5 --no-video",
        ".venv\\Scripts\\python.exe -m benchmarks.e2e_ttfab --rounds 5",
        "```",
        "",
    ]


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Format benchmark_summary.json into a clean Markdown report table."""
    lines: list[str] = [
        "# Benchmark Report: Real-Time Multimodal Voice Agent",
        "",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Runs per engine and barge-in metric:** `{summary['runs']}`",
        f"- **GPU:** `{summary['gpu'].get('name', 'N/A')}` "
        f"(VRAM free: `{summary['gpu'].get('vram_total_mib', 'N/A')} MiB` total)",
        f"- **Kokoro ONNX Provider:** `{summary.get('kokoro_provider', 'N/A')}`",
        "",
        "## Audio ingestion: VAD, ASR, speaker continuity, end-of-turn",
        "",
        "| Module | Backend | Key Metric | Result |",
        "| :--- | :--- | :--- | :--- |",
    ]
    p1 = summary["phase1"]
    lines.append(
        f"| Acoustic VAD | `{p1['vad']['backend']}` | Per-32ms frame P50 / P95 | "
        f"{p1['vad']['latency_ms']['p50']} ms / {p1['vad']['latency_ms']['p95']} ms "
        f"(speech detect {p1['vad']['speech_detection_rate_pct']}%) |"
    )
    asr = p1.get("asr") or {}
    if "finalize_ms" in asr:
        lines.append(
            f"| Local Punctuated ASR | `{asr['backend']}` | "
            f"Utterance finalize P50 ({asr.get('runs', 0)} runs, "
            f"{asr.get('clip_seconds', 0.0)} s clip) | "
            f"{asr['finalize_ms']} ms |"
        )
    lines.append(
        f"| Speaker Continuity | `{p1['speaker_id']['backend']}` | Same vs Diff cosine mean | "
        f"{p1['speaker_id']['same_speaker_mean_score']} vs {p1['speaker_id']['diff_speaker_mean_score']} "
        f"(same acc {p1['speaker_id']['same_speaker_accuracy_pct']}%, diff sep {p1['speaker_id']['diff_speaker_separation_pct']}%) |"
    )
    td = p1["turn_detector"]
    lines.append(
        f"| End-of-Turn (EOU) | `{td['backend']}` | Latency P50 / P95 | "
        f"{td['latency_ms']['p50']} ms / {td['latency_ms']['p95']} ms "
        f"({td.get('utterances', 0)} real speech utterances "
        f"at a {td.get('pause_ms', 0):.0f} ms pause: "
        f"P(complete) {td.get('mean_complete_probability', 'N/A')}, "
        f"complete EOU {td['mouth_closed_eou_rate_pct']}%, "
        f"mid-word hold {td['incomplete_hold_rate_pct']}%, "
        f"open-mouth hold {td['mouth_open_hold_rate_pct']}%) |"
    )

    p2 = summary["phase2"]
    lines.extend(
        [
            "",
            "## Visual frame filtering and face features",
            "",
            "| Stage | Frame Drop % | Token Savings % | Scene-Change Recall | P50 / P95 Latency |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| Static Webcam (30f) | {p2['visual_filter_static']['drop_rate_pct']}% | "
            f"{p2['visual_filter_static']['token_savings_pct']}% | N/A | <2 ms |",
            f"| Dynamic Scenes (40f, 4 scenes) | {p2['visual_filter_dynamic']['drop_rate_pct']}% | "
            f"{p2['visual_filter_dynamic']['token_savings_pct']}% | "
            f"{p2['visual_filter_dynamic']['scene_change_recall_pct']}% | "
            f"{p2['visual_filter_dynamic']['latency_ms']['p50']} / {p2['visual_filter_dynamic']['latency_ms']['p95']} ms |",
            f"| MediaPipe FaceLandmarker | N/A | ~0 visual tokens | N/A | "
            f"{p2['face_landmarker']['latency_ms']['p50']} / {p2['face_landmarker']['latency_ms']['p95']} ms |",
            "",
            "## Streaming reply latency (engine level)",
            "",
            "Request -> first synthesized audio byte, timed from the moment the request reaches the "
            "engine. Microphone capture, VAD/EOU endpointing, and ASR are excluded; the end-to-end "
            "table below covers that full path.",
            "",
            "| Engine | Modality | Mean first byte | P50 | P95 | P99 | Mean full turn |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    engine_rows = [
        f"| `{item['label']}` | "
        f"{'Vision + Text -> Speech' if item['include_image'] else 'Audio/Text -> Speech'} | "
        f"{item['ttfab_ms']['mean']} ms | {item['ttfab_ms']['p50']} ms | "
        f"{item['ttfab_ms']['p95']} ms | {item['ttfab_ms']['p99']} ms | "
        f"{item['total_turn_ms']['mean']} ms |"
        for item in summary.get("phase3", [])
        if item.get("engine") != "scripted"
    ]
    lines.extend(
        engine_rows
        or ["| _No engine-level timings recorded in this summary; rerun with `--mode full`._ | | | | | | |"]
    )
    lines.extend(
        [
            "",
            "Warmup turns (labelled `warmup_turns_excluded` in `benchmark_summary.json`) run before "
            "the timed turns and are excluded. Kokoro's deterministic per-text clip cache is cleared "
            "before every timed turn, so TTFAB measures real GPU synthesis rather than a cache hit.",
        ]
    )

    p4 = summary["phase4"]
    bi = p4["barge_in_cutoff_ms"]
    lines.extend(
        [
            "",
            "## Barge-in cancellation and context reconciliation",
            "",
            "| Metric | Result | Target |",
            "| :--- | :---: | :---: |",
            f"| Barge-In Cutoff P50 / P95 / Max | {bi['p50']} ms / {bi['p95']} ms / {bi['max']} ms | < 150 ms |",
            f"| Closed-Mouth False Barge-In Rejection | {p4['closed_mouth_false_barge_in_rejection_pct']}% | 100% |",
            f"| `played_ms` Context Truncation Accuracy | {p4['context_truncation_exact_match_pct']}% | 100% |",
            "",
        ]
    )
    e2e = load_e2e_ttfab_summary() or summary.get("e2e_ttfab") or {}
    lines.extend(_render_e2e_section(e2e))
    return "\n".join(lines)


def rewrite_markdown_report() -> int:
    """Re-render benchmark_report.md from the stored summary and e2e JSON, without loading models."""
    summary_path = RESULTS_DIR / "benchmark_summary.json"
    if not summary_path.is_file():
        print(f"[BENCH] Missing {summary_path}; run the benchmarks first.", file=sys.stderr)
        return 1
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[BENCH] Failed to load {summary_path}: {exc}", file=sys.stderr)
        return 1
    e2e = load_e2e_ttfab_summary()
    if e2e:
        summary["e2e_ttfab"] = e2e
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path = RESULTS_DIR / "benchmark_report.md"
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    print(f"Wrote {md_path} (from {summary_path.name} and the e2e result files)")
    return 0


async def run_all(mode: str, runs: int) -> dict[str, Any]:
    from backend.config import load_config
    from backend.inference import KokoroONNXSynthesizer, create_engine
    from benchmarks.fixtures import ScriptedEngine, generate_speaker_clips

    cfg = load_config()
    clips = generate_speaker_clips()
    real_speech = load_real_speech_utterances()
    gpu_baseline = query_gpu_info()
    phase1 = benchmark_phase1(clips, real_speech)
    phase2 = benchmark_phase2()
    phase4 = await benchmark_phase4(clips, runs=max(10, runs))

    phase3: list[dict[str, Any]] = []
    # 1. Deterministic scripted stream: isolates harness/transport overhead from model latency
    scripted = ScriptedEngine(chunk_duration_ms=20, first_chunk_delay_ms=5.0, inter_chunk_delay_ms=2.0)
    try:
        phase3.append(
            await benchmark_inference_engine(
                scripted, label="scripted_20ms_chunks", runs=runs, include_image=True, warmup_turns=1
            )
        )
    finally:
        await scripted.close()

    # 2. GPU Kokoro ONNX provider used by the LFM3-VL engine
    kokoro_provider = "unloaded"
    kokoro = KokoroONNXSynthesizer(voice=cfg.tts.voice)
    if kokoro.is_available and await asyncio.to_thread(kokoro.load):
        kokoro_provider = kokoro.active_provider

    # 3. Local LFM3-VL-2B on llama-server (auto-started) with native vision + GPU Kokoro
    if mode == "full":
        lfm3_engine = create_engine(cfg)
        try:
            res_lfm3 = await benchmark_inference_engine(
                lfm3_engine, label="lfm3_vl_2b_vision_kokoro", runs=runs, include_image=True, warmup_turns=2
            )
        finally:
            await lfm3_engine.close()
        print(
            f"[BENCH] lfm3_vl_2b_vision_kokoro P50={res_lfm3['ttfab_ms']['p50']}ms "
            f"P95={res_lfm3['ttfab_ms']['p95']}ms",
            flush=True,
        )
        phase3.append(res_lfm3)

    # Parakeet TDT: 3 finalize() runs on the first real utterance, with the matching shape warmed
    if real_speech:
        asr_clip_name, asr_samples = real_speech[0]
        asr_pcm = asr_samples.astype("<i2", copy=False).tobytes()
    else:
        asr_clip_name = "kokoro_speaker_a_enroll"
        asr_pcm = clips.speaker_a_enroll
    phase1["asr"] = benchmark_asr(asr_pcm, asr_clip_name)

    summary: dict[str, Any] = {
        "mode": mode,
        "runs": runs,
        "kokoro_provider": kokoro_provider,
        "gpu": gpu_baseline,
        "phase1": phase1,
        "phase2": phase2,
        "phase3": phase3,
        "phase4": phase4,
    }
    e2e_ttfab = load_e2e_ttfab_summary()
    if e2e_ttfab:
        summary["e2e_ttfab"] = e2e_ttfab

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = RESULTS_DIR / "benchmark_summary.json"
    md_path = RESULTS_DIR / "benchmark_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-run benchmarks for audio ingestion, vision, streaming reply latency, "
            "and barge-in cancellation."
        )
    )
    parser.add_argument("--mode", choices=("offline", "full"), default="offline")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Re-render benchmark_report.md from the stored JSON results without loading models.",
    )
    args = parser.parse_args(argv)
    if args.report_only:
        return rewrite_markdown_report()
    asyncio.run(run_all(mode=args.mode, runs=max(3, args.runs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
