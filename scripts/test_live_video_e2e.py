"""Full real-YouTube-video live end-to-end verification script.

Boots real `llama-server.exe` (LFM3-Omni-2B on RTX 5060 Ti) and `uvicorn backend.main:app`,
streams audio + video from `benchmarks/fixtures/youtube_test.mp4` over WebSocket,
verifies Phases 1-4 (Silero VAD, Zipformer ASR, ERes2NetV2, MediaPipe FaceLandmarker,
DynamicVisualBuffer, LFM3-Omni-2B + Cascaded TTFAB, and mid-stream barge-in),
and asserts zero unhandled errors in server logs.
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import subprocess
import sys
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


def _detect_nvidia_vulkan_device(exe: Path, env: dict[str, str]) -> str:
    try:
        out = subprocess.check_output(
            [str(exe), "--list-devices"],
            env=env,
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        )
        for line in out.splitlines():
            upper = line.upper()
            if "VULKAN" in upper and any(tag in upper for tag in ("NVIDIA", "GEFORCE", "RTX")):
                return line.strip().split(":", 1)[0].strip()
    except Exception:
        pass
    return "Vulkan0"


def start_llama_server(port: int = 8081) -> subprocess.Popen[str]:
    vulkan_dir = MODELS_DIR / "bin_vulkan"
    exe = vulkan_dir / "llama-server.exe"
    model = MODELS_DIR / "lfm3" / "LFM3-Omni-2B-Q8_0.gguf"
    mmproj = MODELS_DIR / "lfm3" / "mmproj-LFM3-Omni-2B-F16.gguf"
    if not exe.is_file() or not model.is_file() or not mmproj.is_file():
        raise FileNotFoundError(f"Missing LFM3 Vulkan artifacts: {exe}, {model}, {mmproj}")

    env = os.environ.copy()
    env["PATH"] = f"{vulkan_dir};{env.get('PATH', '')}"
    env["MODELS_DIR"] = str(MODELS_DIR)
    env["HF_HOME"] = str(MODELS_DIR / "hf_cache")
    env["TORCH_HOME"] = str(MODELS_DIR / "torch_cache")
    env["XDG_CACHE_HOME"] = str(MODELS_DIR / "cache")

    vulkan_dev = _detect_nvidia_vulkan_device(exe, env)
    print(f"[E2E] Selected Vulkan device for llama-server: {vulkan_dev}")

    cmd = [
        str(exe),
        "--device",
        vulkan_dev,
        "-m",
        str(model),
        "--mmproj",
        str(mmproj),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--ctx-size",
        "8192",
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
    return subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def start_uvicorn_server(port: int = 8000) -> subprocess.Popen[str]:
    env = os.environ.copy()
    env["MODELS_DIR"] = str(MODELS_DIR)
    env["HF_HOME"] = str(MODELS_DIR / "hf_cache")
    env["TORCH_HOME"] = str(MODELS_DIR / "torch_cache")
    env["XDG_CACHE_HOME"] = str(MODELS_DIR / "cache")
    env["GLOG_minloglevel"] = "2"
    env["TF_CPP_MIN_LOG_LEVEL"] = "2"
    env["ABSL_MIN_LOG_LEVEL"] = "2"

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
    return subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


async def wait_for_http_ok(
    url: str,
    *,
    proc: subprocess.Popen[str] | None = None,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=2.0) as client:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                out, _ = proc.communicate()
                raise RuntimeError(f"Process exited early ({proc.returncode}) for {url}:\n{(out or '')[-2000:]}")
            try:
                resp = await client.get(url)
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("status") == "ok":
                        return data
            except Exception:
                pass
            await asyncio.sleep(0.4)
    raise TimeoutError(f"Service did not become healthy at {url} within {timeout_s}s")


def terminate_proc(proc: subprocess.Popen[str] | None, name: str) -> str:
    if proc is None:
        return ""
    if proc.poll() is None:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=8)
            return out or ""
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate(timeout=5)
            return out or ""
    out, _ = proc.communicate()
    return out or ""


async def run_ws_session_test(
    audio_frames: list[bytes],
    video_jpegs: list[bytes],
) -> dict[str, Any]:
    uri = "ws://127.0.0.1:8000/ws/stream?profile=lfm3_omni"
    stats: dict[str, Any] = {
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
        "lfm3_replies": [],
        "lfm3_audio_bytes": 0,
        "lfm3_ttfab_ms": [],
        "barge_in_cutoff_ms": None,
        "truncated_text": "",
        "cascaded_audio_bytes": 0,
        "cascaded_ttfab_ms": [],
        "cascaded_reply": "",
        "cloud_audio_bytes": 0,
        "cloud_ttfab_ms": [],
        "cloud_reply": "",
        "_active_bucket": "lfm3",
    }

    async with websockets.connect(uri, max_size=8 * 1024 * 1024) as ws:
        current_epoch = 0
        assistant_texts: dict[int, str] = {}
        active_audio_epochs: set[int] = set()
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
                        bucket = stats.get("_active_bucket", "lfm3")
                        if bucket == "cascaded":
                            stats["cascaded_audio_bytes"] += pcm_len
                        elif bucket == "cloud":
                            stats["cloud_audio_bytes"] += pcm_len
                        else:
                            stats["lfm3_audio_bytes"] += pcm_len
                        active_audio_epochs.add(ep)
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
                        bucket = stats.get("_active_bucket", "lfm3")
                        if bucket == "cascaded":
                            stats["cascaded_ttfab_ms"].append(float(msg["ttfab_ms"]))
                        elif bucket == "cloud":
                            stats["cloud_ttfab_ms"].append(float(msg["ttfab_ms"]))
                        else:
                            stats["lfm3_ttfab_ms"].append(float(msg["ttfab_ms"]))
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
                elif mtype == "stream_end":
                    ep = int(msg.get("epoch", 0))
                    txt = assistant_texts.get(ep, "").strip()
                    if txt:
                        bucket = stats.get("_active_bucket", "lfm3")
                        if bucket == "cascaded":
                            stats["cascaded_reply"] = txt
                        elif bucket == "cloud":
                            stats["cloud_reply"] = txt
                        else:
                            stats["lfm3_replies"].append(txt)
                    turn_done.set()

        recv_task = asyncio.create_task(receiver())
        try:
            # Drain initial handshake
            await asyncio.sleep(0.3)

            # Stream up to 10s of real YouTube audio + video (~5fps) concurrently
            stream_count = min(len(audio_frames), int(10.0 / 0.032))
            vid_idx = 0
            for i in range(stream_count):
                await ws.send(struct.pack("<BI", MSG_AUDIO_IN, current_epoch) + audio_frames[i])
                if i % 6 == 0 and video_jpegs:
                    jpg = video_jpegs[vid_idx % len(video_jpegs)]
                    vid_idx += 1
                    await ws.send(struct.pack("<BI", MSG_VIDEO_IN, current_epoch) + jpg)
                await asyncio.sleep(0.028)

            # Feed 600ms silence to trigger clean EOU if user speech was still active
            silence_32ms = np.zeros(512, dtype="<i2").tobytes()
            for _ in range(20):
                await ws.send(struct.pack("<BI", MSG_AUDIO_IN, current_epoch) + silence_32ms)
                await asyncio.sleep(0.025)

            # Wait for LFM3-Omni reply to complete (or trigger one explicit turn if YouTube clip had no pause)
            try:
                await asyncio.wait_for(turn_done.wait(), timeout=12.0)
            except TimeoutError:
                pass

            # Send a steady-state follow-up turn to measure warm steady-state LFM3 TTFAB
            turn_done.clear()
            await ws.send(
                json.dumps(
                    {
                        "type": "text_turn",
                        "text": "Briefly summarize what the speaker is talking about and their visual posture.",
                    }
                )
            )
            await asyncio.wait_for(turn_done.wait(), timeout=20.0)

            # Phase 4: Trigger a mid-speech barge-in turn and verify <150ms cutoff + truncation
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
            await asyncio.wait_for(barge_in_done.wait(), timeout=15.0)
            trigger_barge_in_at_chunks = False

            # Phase 3b: Switch to cascaded profile and run a turn from the same YouTube video
            stats["_active_bucket"] = "cascaded"
            turn_done.clear()
            await ws.send(json.dumps({"type": "set_engine", "profile": "cascaded"}))
            await asyncio.sleep(0.4)
            prompt_txt = (
                stats["partial_transcripts"][-1]
                if stats["partial_transcripts"]
                else "What do you see and hear in this interview clip?"
            )
            await ws.send(json.dumps({"type": "text_turn", "text": prompt_txt}))
            await asyncio.wait_for(turn_done.wait(), timeout=20.0)

            # Phase 3c: Switch to cloud_api (DeepSeek V4.1 deepseek-flash + reasoning_effort=low)
            stats["_active_bucket"] = "cloud"
            turn_done.clear()
            await ws.send(json.dumps({"type": "set_engine", "profile": "cloud_api"}))
            await asyncio.sleep(0.4)
            await ws.send(
                json.dumps(
                    {
                        "type": "text_turn",
                        "text": f"The candidate said: '{prompt_txt}'. Ask one concise follow-up technical interview question.",
                    }
                )
            )
            await asyncio.wait_for(turn_done.wait(), timeout=25.0)
        except Exception as exc:
            print(f"[E2E] Error during run_ws_session_test: {exc!r}", flush=True)
            print(f"[E2E] Partial stats: vad={stats['vad_speech_frames']}, partials={len(stats['partial_transcripts'])}, finals={stats['final_user_transcripts']}, face={stats['face_present_count']}/{stats['face_events_total']}, lfm3_bytes={stats['lfm3_audio_bytes']}, lfm3_replies={stats['lfm3_replies']}, ttfab={stats['lfm3_ttfab_ms']}", flush=True)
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

    llama_proc: subprocess.Popen[str] | None = None
    uvicorn_proc: subprocess.Popen[str] | None = None
    try:
        print("[E2E] Launching llama-server.exe (RTX 5060 Ti Vulkan) on port 8081...", flush=True)
        llama_proc = start_llama_server(port=8081)
        llama_health = await wait_for_http_ok("http://127.0.0.1:8081/health", proc=llama_proc, timeout_s=90.0)
        print(f"[E2E] llama-server healthy: {llama_health}", flush=True)

        print("[E2E] Launching uvicorn backend.main:app on port 8000...", flush=True)
        uvicorn_proc = start_uvicorn_server(port=8000)
        app_health = await wait_for_http_ok("http://127.0.0.1:8000/api/health", proc=uvicorn_proc, timeout_s=45.0)
        print(f"[E2E] uvicorn healthy: active_profile={app_health['active_profile']}", flush=True)

        stats = await run_ws_session_test(audio_frames, video_jpegs)

        print("\n=== REAL YOUTUBE VIDEO E2E RESULTS ===")
        print(f"Phase 1 | Silero VAD speech frames: {stats['vad_speech_frames']}")
        print(f"Phase 1 | Zipformer partial transcripts count: {len(stats['partial_transcripts'])}")
        if stats["partial_transcripts"]:
            print(f"Phase 1 | Zipformer last partial transcript: {stats['partial_transcripts'][-1]!r}")
        print(f"Phase 1 | Zipformer final user transcripts: {stats['final_user_transcripts']}")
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
        print(f"Phase 3 | LFM3-Omni-2B TTFAB ms: {stats['lfm3_ttfab_ms']}, PCM24k bytes: {stats['lfm3_audio_bytes']}")
        print(f"Phase 3 | LFM3-Omni-2B replies: {stats['lfm3_replies']}")
        print(f"Phase 3 | Cascaded TTFAB ms: {stats['cascaded_ttfab_ms']}, PCM24k bytes: {stats['cascaded_audio_bytes']}")
        print(f"Phase 3 | Cascaded reply: {stats['cascaded_reply']}")
        print(f"Phase 3 | Cloud API (deepseek-flash, effort=low) TTFAB ms: {stats['cloud_ttfab_ms']}, PCM24k bytes: {stats['cloud_audio_bytes']}")
        print(f"Phase 3 | Cloud API reply: {stats['cloud_reply']}")
        print(
            f"Phase 4 | Barge-In cutoff={stats['barge_in_cutoff_ms']} ms, "
            f"truncated={stats['truncated_text']!r}"
        )

        # Assertions
        assert stats["vad_speech_frames"] > 0, "Expected Silero VAD speech frames > 0"
        assert stats["final_user_transcripts"] or stats["partial_transcripts"], "Expected real ASR transcript"
        assert stats["speaker_events"], "Expected ERes2NetV2 speaker continuity events"
        assert stats["face_present_count"] > 0 and stats["valid_bbox_count"] > 0, "Expected MediaPipe face + bbox"
        assert stats["lfm3_audio_bytes"] > 0 and stats["lfm3_replies"], "Expected LFM3-Omni audio + text"
        assert stats["cascaded_audio_bytes"] > 0 and stats["cascaded_reply"], "Expected Cascaded audio + text"
        assert stats["cloud_audio_bytes"] > 0 and stats["cloud_reply"], "Expected Cloud API (DeepSeek) audio + text"
        assert stats["barge_in_cutoff_ms"] is not None and stats["barge_in_cutoff_ms"] < 150.0, "Expected <150ms barge-in"
        assert "[interrupted by user]" in stats["truncated_text"], "Expected [interrupted by user] marker"

        print("[E2E] All functional assertions PASSED!")
    finally:
        uv_logs = terminate_proc(uvicorn_proc, "uvicorn")
        llama_logs = terminate_proc(llama_proc, "llama-server")
        print("\n--- UVICORN LOG TAIL ---")
        print(uv_logs[-2500:])
        print("\n--- LLAMA LOG TAIL ---")
        print(llama_logs[-1500:])

    # Zero-Error Log Gate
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
