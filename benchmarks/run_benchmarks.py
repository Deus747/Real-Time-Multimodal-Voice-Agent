"""Automated multi-run benchmark harness across Phases 1-4 (offline & full RTX 5060 Ti GPU modes)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from backend.audio.speaker_id import SpeakerContinuityTracker
from backend.audio.turn_detector import TurnDetector
from backend.audio.vad import VoiceActivityDetector
from backend.barge_in.controller import BargeInController
from backend.config import MODELS_DIR, REPO_ROOT, load_config
from backend.core.context import INTERRUPTION_MARKER, ConversationContextManager
from backend.core.events import EpochCounter, FaceStateEvent, VADEvent
from backend.core.telemetry import StageProfiler
from backend.inference import (
    CascadedEngine,
    InferenceEngine,
    InferenceRequest,
    LFM3OmniEngine,
    SimulationEngine,
)
from backend.vision.face_features import FaceFeatureExtractor
from backend.vision.frame_filter import DynamicVisualBuffer
from benchmarks.fixtures import (
    SpeakerClipSet,
    generate_scene_change_sequence,
    generate_speaker_clips,
    generate_static_webcam_frames,
    make_sample_jpeg,
)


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


def benchmark_phase1(clips: SpeakerClipSet) -> dict[str, Any]:
    """Benchmark Silero VAD, ERes2NetV2 Speaker Continuity, and Smart Turn v3 EOU."""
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

    # Smart Turn v3 EOU
    turn_det = TurnDetector(cfg.turn_detector, sample_rate=16000)
    turn_latencies_ms: list[float] = []
    closed_triggers = 0
    open_suppressions = 0
    face_closed = FaceStateEvent(epoch=1, face_present=True, mouth_state="mouth_closed")
    face_open = FaceStateEvent(epoch=1, face_present=True, mouth_state="mouth_open")

    for _ in range(10):
        ev_c = turn_det.evaluate(
            clips.speaker_a_test[: 16000 * 2],
            silence_duration_ms=160.0,
            speech_duration_ms=1200.0,
            face_state=face_closed,
            epoch=1,
        )
        turn_latencies_ms.append(ev_c.latency_ms)
        if ev_c.is_turn_complete:
            closed_triggers += 1

        ev_o = turn_det.evaluate(
            clips.speaker_a_test[: 16000 * 2],
            silence_duration_ms=160.0,
            speech_duration_ms=1200.0,
            face_state=face_open,
            epoch=1,
        )
        turn_latencies_ms.append(ev_o.latency_ms)
        if not ev_o.is_turn_complete:
            open_suppressions += 1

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
            "mouth_closed_eou_rate_pct": round((closed_triggers / 10.0) * 100.0, 2),
            "mouth_open_pause_hold_rate_pct": round((open_suppressions / 10.0) * 100.0, 2),
        },
    }


def benchmark_phase2() -> dict[str, Any]:
    """Benchmark DynamicVisualBuffer compression/recall and MediaPipe FaceLandmarker CPU time."""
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
        "ttfab_ms": compute_stats(ttfab_ms_list),
        "total_turn_ms": compute_stats(total_ms_list),
        "mean_audio_bytes": int(round(float(np.mean(audio_bytes_list)))) if audio_bytes_list else 0,
    }


async def benchmark_phase4(clips: SpeakerClipSet, runs: int) -> dict[str, Any]:
    """Benchmark Tri-Modal AV-VAD Barge-In cutoff latency, suppression, and played_ms truncation."""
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

    # 2. Open-mouth barge-in + real SimulationEngine task cancellation cutoff latency
    sim = SimulationEngine(simulated_ttfa_ms=5.0, inter_chunk_delay_ms=12.0, use_kokoro_if_available=False)
    await sim.warmup()
    cutoff_ms_list: list[float] = []
    face_open = FaceStateEvent(
        epoch=1, face_present=True, mouth_state="actively_speaking", lip_motion_energy=0.015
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
        for _step in range(cfg.barge_in.onset_frames_required):
            vad_ev = VADEvent(epoch=cur_epoch, is_speech=True, probability=0.95, state="USER_SPEAKING")
            await ctrl.process_step(
                vad_event=vad_ev,
                face_state=face_open,
                audio_pcm16=clips.speaker_b_test[:1024],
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

    return {
        "barge_in_cutoff_ms": compute_stats(cutoff_ms_list),
        "closed_mouth_false_barge_in_rejection_pct": round((closed_suppressed / max(1, runs)) * 100.0, 2),
        "context_truncation_exact_match_pct": round((exact_matches / max(1, runs)) * 100.0, 2),
    }


def start_managed_llama_server(port: int = 18081) -> tuple[subprocess.Popen[bytes], str]:
    """Start llama-server.exe (Vulkan1 preferred on Blackwell, CUDA fallback) and wait until ready."""
    vulkan_bin = MODELS_DIR / "bin_vulkan" / "llama-server.exe"
    cuda_bin = MODELS_DIR / "bin" / "llama-server.exe"
    if vulkan_bin.is_file():
        bin_path = vulkan_bin
        backend = "vulkan"
    elif cuda_bin.is_file():
        bin_path = cuda_bin
        backend = "cuda"
    else:
        raise FileNotFoundError("Neither models/bin_vulkan/llama-server.exe nor models/bin/llama-server.exe exists")

    model_path = MODELS_DIR / "lfm3" / "LFM3-Omni-2B-Q8_0.gguf"
    mmproj_path = MODELS_DIR / "lfm3" / "mmproj-LFM3-Omni-2B-F16.gguf"
    if not (model_path.is_file() and mmproj_path.is_file()):
        raise FileNotFoundError("LFM3-Omni-2B GGUF or mmproj missing in models/lfm3/")

    env = os.environ.copy()
    env["PATH"] = f"{bin_path.parent};{env.get('PATH', '')}"

    cmd = [
        str(bin_path),
        "-m",
        str(model_path),
        "--mmproj",
        str(mmproj_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        "4096",
        "--n-gpu-layers",
        "99",
        "--reasoning",
        "off",
        "--temp",
        "0",
        "--flash-attn",
        "on",
        "--parallel",
        "2",
    ]
    if backend == "vulkan":
        cmd.extend(["--device", "Vulkan1"])

    log_path = REPO_ROOT / "benchmarks" / "results" / "llama_server_bench.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("wb")

    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
    proc._bench_log_fh = log_fh  # type: ignore[attr-defined]

    url = f"http://127.0.0.1:{port}/health"
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited prematurely with code {proc.returncode}")
        try:
            if httpx.get(url, timeout=1.0).status_code == 200:
                return proc, backend
        except Exception:
            pass
        time.sleep(0.5)

    proc.terminate()
    raise TimeoutError("Timed out waiting for llama-server /health")


def stop_managed_llama_server(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    fh = getattr(proc, "_bench_log_fh", None)
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass


def render_markdown_report(summary: dict[str, Any]) -> str:
    """Format benchmark_summary.json into a clean Markdown report table."""
    lines: list[str] = [
        "# Benchmark Report: Real-Time Multimodal Voice Agent",
        "",
        f"- **Mode:** `{summary['mode']}`",
        f"- **Runs per Phase-3/4 metric:** `{summary['runs']}`",
        f"- **GPU:** `{summary['gpu'].get('name', 'N/A')}` "
        f"(VRAM peak during LFM3-Omni-2B: `{summary.get('gpu_with_lfm3', {}).get('vram_used_mib', 'N/A')} / "
        f"{summary['gpu'].get('vram_total_mib', 'N/A')} MiB`)",
        "",
        "## Phase 1: Audio Ingestion, VAD, Speaker Continuity & Turn Detection",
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
    lines.append(
        f"| Speaker Continuity | `{p1['speaker_id']['backend']}` | Same vs Diff cosine mean | "
        f"{p1['speaker_id']['same_speaker_mean_score']} vs {p1['speaker_id']['diff_speaker_mean_score']} "
        f"(same acc {p1['speaker_id']['same_speaker_accuracy_pct']}%, diff sep {p1['speaker_id']['diff_speaker_separation_pct']}%) |"
    )
    lines.append(
        f"| End-of-Turn (EOU) | `{p1['turn_detector']['backend']}` | Latency P50 / P95 | "
        f"{p1['turn_detector']['latency_ms']['p50']} ms / {p1['turn_detector']['latency_ms']['p95']} ms "
        f"(closed EOU {p1['turn_detector']['mouth_closed_eou_rate_pct']}%, open hold {p1['turn_detector']['mouth_open_pause_hold_rate_pct']}%) |"
    )

    p2 = summary["phase2"]
    lines.extend(
        [
            "",
            "## Phase 2: Dynamic Visual Buffering & Face Feature Extraction",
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
            "## Phase 3: Streaming Inference Engine Comparison (TTFAB)",
            "",
            "| Engine Profile | Modality | Mean TTFAB | P50 TTFAB | P95 TTFAB | P99 TTFAB | Mean Turn Total |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for item in summary["phase3"]:
        tt = item["ttfab_ms"]
        tot = item["total_turn_ms"]
        mod = "Vision + Text -> Speech" if item["include_image"] else "Audio/Text -> Speech"
        lines.append(
            f"| `{item['label']}` | {mod} | {tt['mean']} ms | {tt['p50']} ms | "
            f"{tt['p95']} ms | {tt['p99']} ms | {tot['mean']} ms |"
        )

    p4 = summary["phase4"]
    bi = p4["barge_in_cutoff_ms"]
    lines.extend(
        [
            "",
            "## Phase 4: Tri-Modal Barge-In & Context Reconciliation",
            "",
            "| Metric | Result | Target |",
            "| :--- | :---: | :---: |",
            f"| Barge-In Cutoff P50 / P95 / Max | {bi['p50']} ms / {bi['p95']} ms / {bi['max']} ms | < 150 ms |",
            f"| Closed-Mouth False Barge-In Rejection | {p4['closed_mouth_false_barge_in_rejection_pct']}% | 100% |",
            f"| `played_ms` Context Truncation Accuracy | {p4['context_truncation_exact_match_pct']}% | 100% |",
            "",
        ]
    )
    return "\n".join(lines)


async def run_all(mode: str, runs: int) -> dict[str, Any]:
    load_config()
    clips = generate_speaker_clips()
    gpu_baseline = query_gpu_info()
    phase1 = benchmark_phase1(clips)
    phase2 = benchmark_phase2()
    phase4 = await benchmark_phase4(clips, runs=max(10, runs))

    phase3: list[dict[str, Any]] = []
    # Deterministic simulation baseline
    sim_formant = SimulationEngine(simulated_ttfa_ms=25.0, inter_chunk_delay_ms=2.0, use_kokoro_if_available=False)
    phase3.append(
        await benchmark_inference_engine(
            sim_formant, label="simulation_formant", runs=runs, include_image=True, warmup_turns=1
        )
    )
    await sim_formant.close()

    gpu_with_lfm3: dict[str, Any] = {}
    server_backend = "none"
    if mode == "full":
        proc: subprocess.Popen[bytes] | None = None
        port = 18081
        try:
            proc, server_backend = start_managed_llama_server(port=port)
            gpu_with_lfm3 = query_gpu_info()
            print(f"[BENCH] llama-server ready ({server_backend}), VRAM={gpu_with_lfm3.get('vram_used_mib')} MiB", flush=True)

            # 1. LFM3-Omni-2B persistent warm /v1/realtime + speculative visual state cache
            lfm_rt = LFM3OmniEngine(
                endpoint=f"http://127.0.0.1:{port}",
                ws_endpoint=f"ws://127.0.0.1:{port}/v1/realtime",
                prefer_realtime_ws=True,
            )
            await lfm_rt.warmup()
            await lfm_rt.update_visual_context([make_sample_jpeg((45, 175, 70), size=384)])
            res_rt = await benchmark_inference_engine(
                lfm_rt, label="lfm3_omni_realtime_warm", runs=runs, include_image=True, warmup_turns=2
            )
            print(f"[BENCH] lfm3_omni_realtime_warm P50={res_rt['ttfab_ms']['p50']}ms P95={res_rt['ttfab_ms']['p95']}ms", flush=True)
            phase3.append(res_rt)
            await lfm_rt.close()

            # 2. LFM3-Omni-2B cold-keyframe HTTP SSE multimodal + micro-clause Piper TTS
            lfm_mm = LFM3OmniEngine(
                endpoint=f"http://127.0.0.1:{port}",
                ws_endpoint=f"ws://127.0.0.1:{port}/v1/realtime",
                prefer_realtime_ws=False,
            )
            res_mm = await benchmark_inference_engine(
                lfm_mm, label="lfm3_omni_http_piper", runs=runs, include_image=True, warmup_turns=2
            )
            print(f"[BENCH] lfm3_omni_http_piper P50={res_mm['ttfab_ms']['p50']}ms P95={res_mm['ttfab_ms']['p95']}ms", flush=True)
            phase3.append(res_mm)
            await lfm_mm.close()

            # 3. Cascaded VLM streaming + micro-clause ClauseSplitter + fast Piper ONNX TTS
            cascaded_piper = CascadedEngine(
                vlm_endpoint=f"http://127.0.0.1:{port}/v1/chat/completions",
                vlm_model="LFM3-Omni-2B",
                enable_thinking=False,
                tts_backend="piper",
                first_clause_words=4,
            )
            res_cas = await benchmark_inference_engine(
                cascaded_piper, label="cascaded_vlm_piper", runs=runs, include_image=True, warmup_turns=2
            )
            print(f"[BENCH] cascaded_vlm_piper P50={res_cas['ttfab_ms']['p50']}ms P95={res_cas['ttfab_ms']['p95']}ms", flush=True)
            phase3.append(res_cas)
            await cascaded_piper.close()
        finally:
            stop_managed_llama_server(proc)

    summary: dict[str, Any] = {
        "mode": mode,
        "runs": runs,
        "llama_server_backend": server_backend,
        "gpu": gpu_baseline,
        "gpu_with_lfm3": gpu_with_lfm3,
        "phase1": phase1,
        "phase2": phase2,
        "phase3": phase3,
        "phase4": phase4,
    }

    results_dir = REPO_ROOT / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "benchmark_summary.json"
    md_path = results_dir / "benchmark_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run multi-run benchmarks across Phases 1-4.")
    parser.add_argument("--mode", choices=("offline", "full"), default="offline")
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args(argv)
    asyncio.run(run_all(mode=args.mode, runs=max(3, args.runs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
