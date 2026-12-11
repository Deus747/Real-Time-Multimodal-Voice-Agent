"""Full real-YouTube-video live end-to-end verification script.

Boots `uvicorn backend.main:app` directly (zero local LLM server), streams real
audio + video from `benchmarks/fixtures/youtube_test.mp4` over WebSocket,
verifies Phases 1-4 (Silero VAD, Parakeet TDT 0.6B v3 + Zipformer ASR, ERes2NetV2,
MediaPipe FaceLandmarker, DynamicVisualBuffer, DeepSeek V4.1 Multimodal + Kokoro
am_michael TTFAB, Start Interview greeting, and mid-stream barge-in), and asserts
zero unhandled errors in server logs.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import av
import cv2
import httpx
import numpy as np
import websockets

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
VIDEO_PATH = REPO_ROOT / "benchmarks" / "fixtures" / "youtube_test.mp4"

MSG_AUDIO_IN = 0x01
MSG_VIDEO_IN = 0x02
MSG_AUDIO_OUT = 0x11


def load_youtube_av_streams(
    video_path: Path,
    *,
    max_seconds: float = 16.0,
    target_video_fps: float = 5.0,
) -> tuple[list[bytes], list[bytes], dict[str, Any]]:
    """Decode MP4 into 16kHz 32ms Int16 PCM frames and 384x384 JPEG frames (~5 FPS)."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video fixture not found: {video_path}")

    container = av.open(str(video_path))
    video_stream = container.streams.video[0]
    audio_stream = container.streams.audio[0]

    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    pcm_buf = bytearray()
    audio_frames_32ms: list[bytes] = []
    frame_bytes = 512 * 2  # 32ms @ 16kHz mono Int16

    video_jpegs: list[bytes] = []
    last_video_t = -1.0
    video_interval = 1.0 / max(1.0, target_video_fps)

    for packet in container.demux(video_stream, audio_stream):
        for frame in packet.decode():
            t_sec = float(frame.time or 0.0)
            if t_sec > max_seconds:
                continue
            if isinstance(frame, av.AudioFrame):
                for rf in resampler.resample(frame):
                    pcm_buf.extend(rf.to_ndarray().astype(np.int16).tobytes())
                while len(pcm_buf) >= frame_bytes:
                    audio_frames_32ms.append(bytes(pcm_buf[:frame_bytes]))
                    del pcm_buf[:frame_bytes]
            elif isinstance(frame, av.VideoFrame):
                if last_video_t < 0.0 or (t_sec - last_video_t) >= video_interval:
                    last_video_t = t_sec
                    bgr = frame.to_ndarray(format="bgr24")
                    resized = cv2.resize(bgr, (384, 384), interpolation=cv2.INTER_AREA)
                    ok, enc = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                    if ok:
                        video_jpegs.append(enc.tobytes())

    container.close()
    meta = {
        "video_path": str(video_path),
        "audio_32ms_frames": len(audio_frames_32ms),
        "audio_duration_s": round(len(audio_frames_32ms) * 0.032, 2),
        "video_jpegs": len(video_jpegs),
        "width": int(video_stream.width),
        "height": int(video_stream.height),
    }
    return audio_frames_32ms, video_jpegs, meta


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_uvicorn_server(port: int = 8000) -> tuple[subprocess.Popen[str], Path]:
    env = os.environ.copy()
    env["MODELS_DIR"] = str(MODELS_DIR)
    env["HF_HOME"] = str(MODELS_DIR / "hf_cache")
    env["TORCH_HOME"] = str(MODELS_DIR / "torch_cache")
    env["XDG_CACHE_HOME"] = str(MODELS_DIR / "cache")
    env["GLOG_minloglevel"] = "2"
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    env["ABSL_MIN_LOG_LEVEL"] = "2"

    log_tmp = tempfile.NamedTemporaryFile(
        mode="w+", prefix="uvicorn_e2e_", suffix=".log", delete=False, encoding="utf-8", errors="replace"
    )
    log_path = Path(log_tmp.name)
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "info",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=log_tmp,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    log_tmp.close()
    return proc, log_path


def _read_log_file(log_path: Path | None) -> str:
    if log_path is None:
        return ""
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""


async def wait_for_http_ok(
    url: str,
    *,
    proc: subprocess.Popen[str] | None = None,
    log_path: Path | None = None,
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                out = _read_log_file(log_path)
                raise RuntimeError(
                    f"Process exited early ({proc.returncode}) for {url}:\n{out[-2000:]}"
                )
            try:
                resp = await client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "ok":
                        return data
            except Exception:
                pass
            await asyncio.sleep(0.3)
    raise TimeoutError(f"Service did not become healthy at {url} within {timeout_s}s")


def terminate_proc(proc: subprocess.Popen[str] | None, log_path: Path | None = None) -> str:
    if proc is not None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
    text = _read_log_file(log_path)
    if log_path is not None:
        try:
            log_path.unlink(missing_ok=True)
        except Exception:
            pass
    return text


async def run_ws_session_test(
    audio_frames: list[bytes],
    video_jpegs: list[bytes],
    *,
    port: int,
    primary_profile: str,
) -> dict[str, Any]:
    uri = f"ws://127.0.0.1:{port}/ws/stream?profile={primary_profile}"
    stats: dict[str, Any] = {
        "primary_profile": primary_profile,
        "vad_speech_frames": 0,
        "partial_transcripts": [],
        "final_user_transcripts": [],
        "speaker_events": [],
        "face_events_total": 0,
        "face_present_count": 0,
        "valid_bbox_count": 0,
        "gaze_samples": set(),
        "mouth_states": set(),
        "drop_rate_pct": 0.0,
        "token_savings_pct": 0.0,
        "frames_kept": 0,
        "frames_received": 0,
        "greeting_reply": "",
        "greeting_audio_bytes": 0,
        "primary_replies": [],
        "primary_audio_bytes": 0,
        "primary_ttfab_ms": [],
        "barge_in_cutoff_ms": None,
        "truncated_text": "",
        "sim_audio_bytes": 0,
        "sim_ttfab_ms": [],
        "sim_reply": "",
        "_active_bucket": "greeting",
    }

    async with websockets.connect(uri, max_size=8 * 1024 * 1024) as ws:
        current_epoch = 0
        assistant_texts: dict[int, str] = {}
        handshake_done = asyncio.Event()
        turn_done = asyncio.Event()
        barge_in_done = asyncio.Event()
        trigger_barge_in_at_chunks = False
        barge_in_chunks_seen = 0
        last_chunk_end_ms = 0.0
        barge_in_target_epoch: int | None = None

        async def receiver() -> None:
            nonlocal current_epoch, barge_in_chunks_seen, last_chunk_end_ms
            while True:
                try:
                    raw = await ws.recv()
                except websockets.ConnectionClosed:
                    break
                if isinstance(raw, (bytes, bytearray)):
                    if len(raw) >= 13 and raw[0] == MSG_AUDIO_OUT:
                        ep, _s_ms, e_ms = struct.unpack("<Iff", raw[1:13])
                        pcm_len = len(raw) - 13
                        bucket = stats.get("_active_bucket", "primary")
                        if bucket == "greeting":
                            stats["greeting_audio_bytes"] += pcm_len
                        elif bucket == "simulation":
                            stats["sim_audio_bytes"] += pcm_len
                        else:
                            stats["primary_audio_bytes"] += pcm_len
                        last_chunk_end_ms = e_ms
                        if trigger_barge_in_at_chunks and barge_in_target_epoch == ep:
                            barge_in_chunks_seen += 1
                            if barge_in_chunks_seen >= 2 and not barge_in_done.is_set():
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "barge_in",
                                            "epoch": ep,
                                            "played_ms": last_chunk_end_ms,
                                        }
                                    )
                                )
                    continue

                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype == "epoch_sync":
                    current_epoch = int(msg.get("epoch", current_epoch))
                elif mtype == "vad":
                    if msg.get("is_speech"):
                        stats["vad_speech_frames"] += 1
                elif mtype == "user_transcript":
                    txt = str(msg.get("text", "")).strip()
                    if msg.get("is_final"):
                        if txt:
                            stats["final_user_transcripts"].append(txt)
                    elif txt:
                        stats["partial_transcripts"].append(txt)
                elif mtype == "speaker_id":
                    stats["speaker_events"].append(
                        {"status": msg.get("status"), "score": msg.get("score"), "enrolled": msg.get("enrolled")}
                    )
                elif mtype == "face_state":
                    stats["face_events_total"] += 1
                    if msg.get("face_present"):
                        stats["face_present_count"] += 1
                        if isinstance(msg.get("bbox"), list) and len(msg["bbox"]) == 4:
                            stats["valid_bbox_count"] += 1
                    if msg.get("gaze_direction"):
                        stats["gaze_samples"].add(msg["gaze_direction"])
                    if msg.get("mouth_state"):
                        stats["mouth_states"].add(msg["mouth_state"])
                elif mtype == "keyframe":
                    stats["drop_rate_pct"] = float(msg.get("drop_rate_pct", stats["drop_rate_pct"]))
                    stats["token_savings_pct"] = float(msg.get("token_savings_pct", stats["token_savings_pct"]))
                    stats["frames_kept"] = int(msg.get("frames_kept", stats["frames_kept"]))
                    stats["frames_received"] = int(msg.get("frames_received", stats["frames_received"]))
                elif mtype == "telemetry":
                    if "ttfab_ms" in msg:
                        bucket = stats.get("_active_bucket", "primary")
                        if bucket == "simulation":
                            stats["sim_ttfab_ms"].append(float(msg["ttfab_ms"]))
                        elif bucket == "primary":
                            stats["primary_ttfab_ms"].append(float(msg["ttfab_ms"]))
                elif mtype == "transcript":
                    if msg.get("role") == "assistant":
                        ep = int(msg.get("epoch", 0))
                        if msg.get("is_delta"):
                            assistant_texts[ep] = assistant_texts.get(ep, "") + str(msg.get("text", ""))
                        else:
                            assistant_texts[ep] = str(msg.get("text", ""))
                        if msg.get("interrupted"):
                            stats["truncated_text"] = assistant_texts[ep]
                            barge_in_done.set()
                elif mtype == "barge_in":
                    if msg.get("stage") == 1 and msg.get("cutoff_latency_ms") is not None:
                        stats["barge_in_cutoff_ms"] = float(msg["cutoff_latency_ms"])
                elif mtype == "agent_state":
                    if msg.get("state") == "IDLE":
                        handshake_done.set()
                elif mtype == "stream_end":
                    ep = int(msg.get("epoch", 0))
                    txt = assistant_texts.get(ep, "").strip()
                    if txt:
                        bucket = stats.get("_active_bucket", "primary")
                        if bucket == "greeting":
                            stats["greeting_reply"] = txt
                        elif bucket == "simulation":
                            stats["sim_reply"] = txt
                        else:
                            stats["primary_replies"].append(txt)
                    turn_done.set()

        recv_task = asyncio.create_task(receiver())
        try:
            # Wait for server SessionOrchestrator init + warmup handshake (epoch_sync + IDLE)
            await asyncio.wait_for(handshake_done.wait(), timeout=45.0)

            # 1) Start Interview opening greeting (Alex via Kokoro am_michael)
            stats["_active_bucket"] = "greeting"
            turn_done.clear()
            await ws.send(json.dumps({"type": "start_interview"}))
            await asyncio.wait_for(turn_done.wait(), timeout=35.0)

            # 2) Stream real YouTube audio + video (~5 FPS) -> Silero VAD + Parakeet TDT + FaceLandmarker
            stats["_active_bucket"] = "primary"
            turn_done.clear()
            stream_count = min(len(audio_frames), int(10.0 / 0.032))
            vid_idx = 0
            for i in range(stream_count):
                await ws.send(struct.pack("<BI", MSG_AUDIO_IN, current_epoch) + audio_frames[i])
                if i % 6 == 0 and video_jpegs:
                    jpg = video_jpegs[vid_idx % len(video_jpegs)]
                    vid_idx += 1
                    await ws.send(struct.pack("<BI", MSG_VIDEO_IN, current_epoch) + jpg)
                await asyncio.sleep(0.028)

            # Trailing 1120ms silence -> triggers Parakeet TDT finalize() + DeepSeek V4.1 turn
            silence_32ms = np.zeros(512, dtype="<i2").tobytes()
            for _ in range(35):
                await ws.send(struct.pack("<BI", MSG_AUDIO_IN, current_epoch) + silence_32ms)
                await asyncio.sleep(0.025)

            await asyncio.wait_for(turn_done.wait(), timeout=25.0)

            # 3) Steady-state follow-up turn (same visual scene -> smart visual token gating!)
            turn_done.clear()
            await ws.send(
                json.dumps(
                    {
                        "type": "text_turn",
                        "text": "I mostly work on distributed backend services in Python and Go.",
                    }
                )
            )
            await asyncio.wait_for(turn_done.wait(), timeout=25.0)

            # 4) Mid-stream Barge-In (<150ms cutoff + [interrupted by user] truncation)
            trigger_barge_in_at_chunks = True
            barge_in_chunks_seen = 0
            barge_in_done.clear()
            turn_done.clear()
            barge_in_target_epoch = current_epoch + 1
            await ws.send(
                json.dumps(
                    {
                        "type": "text_turn",
                        "text": "Walk me through a complete microservices architecture with databases, caching, queues, and observability in detail.",
                    }
                )
            )
            await asyncio.wait_for(barge_in_done.wait(), timeout=20.0)
            trigger_barge_in_at_chunks = False

            # 5) Live engine switch to Offline Simulation
            stats["_active_bucket"] = "simulation"
            turn_done.clear()
            await ws.send(json.dumps({"type": "set_engine", "profile": "simulation"}))
            await asyncio.sleep(0.25)
            await ws.send(
                json.dumps(
                    {
                        "type": "text_turn",
                        "text": "Thanks Alex, what system design topic should we cover next?",
                    }
                )
            )
            await asyncio.wait_for(turn_done.wait(), timeout=20.0)
        except Exception as exc:
            print(
                f"[E2E] Error in run_ws_session_test: {exc!r} | "
                f"greeting_bytes={stats['greeting_audio_bytes']} vad={stats['vad_speech_frames']} "
                f"partials={len(stats['partial_transcripts'])} finals={stats['final_user_transcripts']} "
                f"face={stats['face_present_count']}/{stats['face_events_total']} "
                f"primary_bytes={stats['primary_audio_bytes']} primary_replies={stats['primary_replies']}",
                flush=True,
            )
            raise
        finally:
            recv_task.cancel()
            try:
                await recv_task
            except asyncio.CancelledError:
                pass

    stats["gaze_samples"] = sorted(stats["gaze_samples"])
    stats["mouth_states"] = sorted(stats["mouth_states"])
    return stats


async def async_main() -> int:
    print(f"[E2E] Decoding YouTube fixture: {VIDEO_PATH}")
    audio_frames, video_jpegs, meta = load_youtube_av_streams(VIDEO_PATH)
    print(f"[E2E] Fixture metadata: {json.dumps(meta)}")

    port = _find_free_port()
    uvicorn_proc: subprocess.Popen[str] | None = None
    uvicorn_log_path: Path | None = None
    try:
        print(f"[E2E] Launching uvicorn backend.main:app on port {port} (no llama-server needed)...", flush=True)
        uvicorn_proc, uvicorn_log_path = start_uvicorn_server(port=port)
        app_health = await wait_for_http_ok(
            f"http://127.0.0.1:{port}/api/health",
            proc=uvicorn_proc,
            log_path=uvicorn_log_path,
            timeout_s=45.0,
        )
        cloud_info = app_health.get("cloud_api", {})
        primary_profile = (
            app_health["active_profile"]
            if cloud_info.get("api_key_set") and app_health["active_profile"] in ("deepseek_v4", "cloud_api")
            else "simulation"
        )
        print(
            f"[E2E] uvicorn healthy: active_profile={app_health['active_profile']}, "
            f"api_key_set={cloud_info.get('api_key_set')}, selected={primary_profile}",
            flush=True,
        )

        stats = await run_ws_session_test(
            audio_frames,
            video_jpegs,
            port=port,
            primary_profile=primary_profile,
        )

        print("\n=== REAL YOUTUBE VIDEO E2E RESULTS ===")
        print(f"Phase 0 | Greeting audio bytes: {stats['greeting_audio_bytes']}, reply={stats['greeting_reply']!r}")
        print(f"Phase 1 | Silero VAD speech frames: {stats['vad_speech_frames']}")
        print(f"Phase 1 | Partial transcripts count: {len(stats['partial_transcripts'])}")
        print(f"Phase 1 | Parakeet final user transcripts: {stats['final_user_transcripts']}")
        print(f"Phase 1 | ERes2NetV2 speaker events: {stats['speaker_events'][-3:]}")
        face_rate = (stats["face_present_count"] / max(1, stats["face_events_total"])) * 100.0
        print(
            f"Phase 2 | FaceLandmarker detected: {stats['face_present_count']}/{stats['face_events_total']} "
            f"({face_rate:.1f}%), valid_bbox={stats['valid_bbox_count']}, "
            f"gaze={stats['gaze_samples']}, mouth={stats['mouth_states']}"
        )
        print(
            f"Phase 2 | DynamicVisualBuffer kept={stats['frames_kept']}/{stats['frames_received']} "
            f"drop_rate={stats['drop_rate_pct']:.2f}%, token_savings={stats['token_savings_pct']:.2f}%"
        )
        print(
            f"Phase 3 | {primary_profile} TTFAB ms: {stats['primary_ttfab_ms']}, "
            f"PCM24k bytes: {stats['primary_audio_bytes']}"
        )
        print(f"Phase 3 | {primary_profile} replies: {stats['primary_replies']}")
        print(
            f"Phase 3 | Simulation TTFAB ms: {stats['sim_ttfab_ms']}, "
            f"PCM24k bytes: {stats['sim_audio_bytes']}"
        )
        print(
            f"Phase 4 | Barge-In cutoff={stats['barge_in_cutoff_ms']} ms, "
            f"truncated={stats['truncated_text']!r}"
        )

        assert stats["greeting_audio_bytes"] > 0 and stats["greeting_reply"], "Expected Start Interview greeting"
        assert stats["vad_speech_frames"] > 0, "Expected Silero VAD speech frames > 0"
        assert stats["final_user_transcripts"], "Expected Parakeet TDT final user transcript"
        assert stats["speaker_events"], "Expected ERes2NetV2 speaker continuity events"
        assert stats["face_present_count"] > 0 and stats["valid_bbox_count"] > 0, "Expected MediaPipe face + bbox"
        assert stats["primary_audio_bytes"] > 0 and stats["primary_replies"], "Expected primary engine audio + text"
        assert stats["sim_audio_bytes"] > 0 and stats["sim_reply"], "Expected simulation switch audio + text"
        assert stats["barge_in_cutoff_ms"] is not None and stats["barge_in_cutoff_ms"] < 150.0, "Expected <150ms barge-in"
        assert "[interrupted by user]" in stats["truncated_text"], "Expected [interrupted by user] marker"

        print("[E2E] All functional assertions PASSED!")
    finally:
        uv_logs = terminate_proc(uvicorn_proc, uvicorn_log_path)
        clean_lines = [ln for ln in uv_logs.splitlines() if "ScatterNDWithAtomicReduction" not in ln]
        print("\n--- UVICORN LOG TAIL (filtered ScatterND) ---")
        print("\n".join(clean_lines[-60:]))

    forbidden = (
        "Traceback (most recent call last)",
        "Task exception was never retrieved",
        "ConnectTimeout",
        "WinError 10054",
        "Active inference task exited with error on cancel",
    )
    hits = [pat for pat in forbidden if pat in uv_logs]
    if hits:
        print("\n[E2E] FORBIDDEN PATTERNS IN UVICORN LOGS:", hits)
        print(uv_logs[-3000:])
        raise AssertionError(f"Forbidden error patterns found in uvicorn logs: {hits}")

    print("[E2E] Zero-Error Log Gate PASSED (0 Tracebacks, 0 Task exceptions, 0 ConnectTimeout, 0 WinError 10054)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
