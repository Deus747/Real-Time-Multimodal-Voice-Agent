"""End-to-end TTFAB benchmark: user finishes speaking -> first agent audio byte leaves the server.

Drives the real SessionOrchestrator in-process (Silero VAD, Smart Turn v3, Parakeet TDT GPU ASR,
speculative turn pipeline, the configured VLM engine and TTS) with microphone audio and webcam
frames paced in real time, exactly as the WebSocket transport delivers them:

- audio: 16 kHz PCM16 in 32 ms frames, one frame every 32 ms of wall-clock time
- video: frames from an external video clip (--video) at ~5 fps, falling back to synthetic frames

Ground-truth speech end is the last sample of each utterance clip above -35 dBFS (10 ms windows),
mapped onto the wall clock of the paced stream. TTFAB therefore includes up to one 32 ms frame of
capture framing, VAD/end-of-turn detection, ASR, LLM and TTS; it excludes only network transit to
the browser and the playback worklet's 24 ms pre-buffer.

Usage:
    .venv\\Scripts\\python.exe -m benchmarks.e2e_ttfab --rounds 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import av
import numpy as np

import backend.gpu  # noqa: F401  (preloads CUDA/cuDNN DLLs before any ORT session)
from backend.config import REPO_ROOT, load_config
from backend.core.session import MSG_AUDIO_OUT, SessionOrchestrator
from backend.inference import warm_pipeline
from backend.inference.base import KokoroONNXSynthesizer, resample_pcm16_hq

SR = 16000
FRAME = 512
FRAME_S = FRAME / SR
YT_CLIP = REPO_ROOT / "benchmarks" / "fixtures" / "youtube_test.mp4"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"

# Candidate answers spoken by a different (female) Kokoro voice than the agent's. Phrased
# without commas: Kokoro renders a comma as a 400-570 ms pause with sentence-final intonation
# (measured), far longer than real mid-utterance pauses (150-250 ms in external speech clips) and
# longer than any endpointer can wait while keeping TTFAB under 500 ms.
SYNTH_UTTERANCES = [
    "I'm a backend engineer and lately I've been building a streaming voice agent in Python.",
    "The hardest part was getting the latency down so we moved speech recognition onto the GPU.",
    "We use Redis for the session state and Kafka to fan events out to the workers.",
    "Honestly I would shard by tenant first and add read replicas once the hot keys show up.",
    "Can you see what I'm holding up to the camera right now?",
    "I think that covers everything so do you have any questions for me?",
]


def compute_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "min": round(float(arr.min()), 1),
        "max": round(float(arr.max()), 1),
    }


def speech_end_sample(pcm: np.ndarray, db_floor: float = -35.0) -> int:
    """Index just past the last 10 ms window louder than db_floor dBFS."""
    win = SR // 100
    n = len(pcm) // win
    if n == 0:
        return len(pcm)
    frames = pcm[: n * win].astype(np.float32).reshape(n, win) / 32768.0
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9)
    loud = np.nonzero(rms_db > db_floor)[0]
    return int((loud[-1] + 1) * win) if loud.size else len(pcm)


def load_youtube_audio(clip_path: Path | None = None) -> np.ndarray:
    """Decode mono 16 kHz PCM16 audio from an external video clip."""
    path = clip_path or YT_CLIP
    container = av.open(str(path))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    parts = [rf.to_ndarray().reshape(-1) for f in container.decode(audio=0) for rf in resampler.resample(f)]
    container.close()
    return np.concatenate(parts).astype(np.int16)


def youtube_utterances(audio: np.ndarray, count: int) -> list[np.ndarray]:
    """Cut real conversational speech at >=300 ms pauses into 1.5-8 s utterances."""
    win = SR // 100
    n = len(audio) // win
    frames = audio[: n * win].astype(np.float32).reshape(n, win) / 32768.0
    loud = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9) > -38.0
    segments: list[np.ndarray] = []
    start = None
    quiet = 0
    for i, is_loud in enumerate(loud):
        if is_loud:
            if start is None:
                start = i
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet >= 30:
                end = i - quiet + 1
                dur_s = (end - start) / 100.0
                if 1.5 <= dur_s <= 8.0:
                    segments.append(audio[max(0, (start - 10) * win) : end * win].copy())
                start = None
                quiet = 0
        if len(segments) >= count:
            break
    return segments


MAX_INTERNAL_PAUSE_MS = 250  # longest mid-utterance pause in the external speech clips


def max_internal_pause_ms(pcm: np.ndarray, db_floor: float = -35.0) -> int:
    win = SR // 100
    n = len(pcm) // win
    frames = pcm[: n * win].astype(np.float32).reshape(n, win) / 32768.0
    loud = np.nonzero(20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9) > db_floor)[0]
    return int((np.diff(loud) - 1).max() * 10) if loud.size > 1 else 0


def synth_utterances() -> list[np.ndarray]:
    """Kokoro-spoken candidate answers, minus any with an unnaturally long internal pause.

    Kokoro sometimes inserts 400-570 ms pauses inside a sentence with sentence-final
    intonation; real speakers pause 150-250 ms mid-utterance. Such clips would measure the
    synthetic voice, not the endpointer, so they are excluded (and reported).
    """
    kokoro = KokoroONNXSynthesizer(voice="af_heart", speed=1.0)
    if not kokoro.load():
        return []
    out = []
    for text in SYNTH_UTTERANCES:
        pcm24 = kokoro.synthesize_pcm24k(text, voice="af_heart")
        pcm = np.frombuffer(resample_pcm16_hq(pcm24, 24000, SR), dtype="<i2").copy()
        pause = max_internal_pause_ms(pcm[: speech_end_sample(pcm)])
        if pause > MAX_INTERNAL_PAUSE_MS:
            print(f"[E2E] excluded synthetic clip ({pause} ms internal pause): {text!r}")
            continue
        out.append(pcm)
    return out


def load_video_frames(max_frames: int = 300, clip_path: Path | None = None) -> list[np.ndarray]:
    path = clip_path or YT_CLIP
    if not path.is_file():
        from benchmarks.fixtures import generate_scene_change_sequence

        print(f"[E2E] external video clip not found ({path}); using synthetic camera frames")
        return generate_scene_change_sequence(frames_per_scene=15, num_scenes=4)
    container = av.open(str(path))
    frames = []
    for idx, frame in enumerate(container.decode(video=0)):
        if idx % 6 == 0:
            frames.append(frame.to_ndarray(format="bgr24"))
        if len(frames) >= max_frames:
            break
    container.close()
    return frames


class Harness:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.first_audio_t: float | None = None
        self.stream_ended = asyncio.Event()
        self.turn_telemetry: list[dict[str, Any]] = []
        self.assistant_text: list[str] = []
        self.user_final: str = ""
        self.session = SessionOrchestrator(
            config=self.cfg,
            send_json=self._on_json,
            send_binary=self._on_binary,
        )

    async def _on_json(self, msg: dict[str, Any]) -> None:
        kind = msg.get("type")
        if kind == "stream_end":
            self.stream_ended.set()
        elif kind == "telemetry" and "ttfab_ms" in msg:
            self.turn_telemetry.append(msg)
        elif kind == "transcript" and msg.get("role") == "assistant" and msg.get("is_delta"):
            self.assistant_text.append(str(msg.get("text", "")))
        elif kind == "user_transcript" and msg.get("is_final"):
            self.user_final = str(msg.get("text", ""))

    async def _on_binary(self, payload: bytes) -> None:
        if payload and payload[0] == MSG_AUDIO_OUT and self.first_audio_t is None:
            self.first_audio_t = time.perf_counter()


async def pace_frames(
    harness: Harness,
    pcm: np.ndarray,
    t0: float,
    video: list[np.ndarray],
    video_state: dict[str, int],
    stop_when_audio: bool = False,
) -> None:
    """Deliver pcm in 32 ms frames on the wall clock starting at t0, with video at ~5 fps."""
    session = harness.session
    n_frames = len(pcm) // FRAME
    for k in range(n_frames):
        due = t0 + (k + 1) * FRAME_S
        delay = due - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        await session.handle_audio_frame(pcm[k * FRAME : (k + 1) * FRAME].tobytes())
        if video and k % 6 == 0:
            await session.handle_video_frame(
                video[video_state["idx"] % len(video)],
                capture_ts_ms=time.time() * 1000.0,
            )
            video_state["idx"] += 1
        if stop_when_audio and harness.first_audio_t is not None:
            return


async def run_turn(
    harness: Harness,
    utterance: np.ndarray,
    video: list[np.ndarray],
    video_state: dict[str, int],
    max_wait_s: float = 4.0,
) -> dict[str, Any]:
    harness.first_audio_t = None
    harness.stream_ended.clear()
    harness.assistant_text = []
    harness.user_final = ""
    n_tele = len(harness.turn_telemetry)

    lead = np.zeros(int(0.3 * SR), dtype=np.int16)
    speech = np.concatenate([lead, utterance.astype(np.int16)])
    speech = np.concatenate([speech, np.zeros((-len(speech)) % FRAME, dtype=np.int16)])
    end_idx = len(lead) + speech_end_sample(utterance)

    t0 = time.perf_counter()
    speech_end_wall = t0 + end_idx / SR
    await pace_frames(harness, speech, t0, video, video_state)
    tail = np.zeros(int(max_wait_s * SR), dtype=np.int16)
    t_tail = t0 + len(speech) / SR
    await pace_frames(harness, tail, t_tail, video, video_state, stop_when_audio=True)

    result: dict[str, Any] = {"user": harness.user_final, "ttfab_ms": None, "false_endpoint": False}
    if harness.first_audio_t is not None and harness.first_audio_t < speech_end_wall:
        # Agent spoke before the user finished: a false end-of-turn, not a latency sample
        result["false_endpoint"] = True
    elif harness.first_audio_t is not None:
        result["ttfab_ms"] = round((harness.first_audio_t - speech_end_wall) * 1000.0, 1)
    if harness.first_audio_t is not None:
        try:
            await asyncio.wait_for(harness.stream_ended.wait(), 20.0)
        except asyncio.TimeoutError:
            pass
        result["reply"] = "".join(harness.assistant_text).strip()
        if len(harness.turn_telemetry) > n_tele:
            tele = harness.turn_telemetry[-1]
            for key in (
                "eou_ms",
                "asr_ms",
                "vlm_ttft_ms",
                "tts_ttfa_ms",
                "launch_to_audio_ms",
                "speculative",
                "spec_start_ms",
                "spec_asr_ms",
                "image_attached",
            ):
                result[key] = tele.get(key)
    # Silence gap before the next user turn (agent audio is assumed to have finished playing)
    await pace_frames(harness, np.zeros(int(0.5 * SR), dtype=np.int16), time.perf_counter(), video, video_state)
    return result


async def main_async(
    rounds: int, clip_utterances_count: int, with_video: bool, clip_path: Path | None = None
) -> dict[str, Any]:
    harness = Harness()
    cfg = harness.cfg
    print(f"[E2E] model={cfg.llm.model} asr={getattr(harness.session.asr, 'backend', None)}")

    # The same one-time warmup the server runs before it accepts sessions
    t = time.perf_counter()
    await warm_pipeline(cfg)
    await harness.session.start()
    print(f"[E2E] warmup {time.perf_counter() - t:.1f}s")

    clip = clip_path or YT_CLIP
    utterances: list[tuple[str, np.ndarray]] = []
    if clip_utterances_count > 0 and clip.is_file():
        utterances.extend(
            ("external_clip", u)
            for u in youtube_utterances(load_youtube_audio(clip), clip_utterances_count)
        )
    elif clip_utterances_count > 0:
        print(f"[E2E] external video clip not found ({clip}); running synthetic candidate utterances only")
    utterances += [("kokoro_af_heart", u) for u in synth_utterances()]
    video = load_video_frames(clip_path=clip) if with_video else []
    video_state = {"idx": 0}

    turns: list[dict[str, Any]] = []
    for rnd in range(rounds):
        for source, utt in utterances:
            res = await run_turn(harness, utt, video, video_state)
            res.update({"round": rnd, "source": source, "utterance_s": round(len(utt) / SR, 2)})
            turns.append(res)
            print(
                f"[E2E] r{rnd} {source:16s} ttfab={res['ttfab_ms']} ms eou={res.get('eou_ms')} "
                f"spec_start={res.get('spec_start_ms')} spec_asr={res.get('spec_asr_ms')} "
                f"llm_clause={res.get('vlm_ttft_ms')} tts={res.get('tts_ttfa_ms')} "
                f"| user={res['user'][:50]!r} | reply={res.get('reply', '')[:60]!r}"
            )
    await harness.session.close()

    ttfabs = [t["ttfab_ms"] for t in turns if t["ttfab_ms"] is not None]
    summary = {
        "model": cfg.llm.model,
        "rounds": rounds,
        "video": with_video,
        # One-time session.start()/ASR/Kokoro-opener warmup runs before the timed turns below.
        "warmup": "one-time model warmup before timed turns; excluded from statistics",
        "turns": len(turns),
        "answered": len(ttfabs),
        "ttfab_ms": compute_stats(ttfabs),
        # Image-attached turns pay the keyframe encode; reported apart so neither series hides the other
        "ttfab_text_ms": compute_stats(
            [t["ttfab_ms"] for t in turns if t["ttfab_ms"] is not None and not t.get("image_attached")]
        ),
        "ttfab_image_ms": compute_stats(
            [t["ttfab_ms"] for t in turns if t["ttfab_ms"] is not None and t.get("image_attached")]
        ),
        "under_500ms_pct": round(100.0 * sum(v < 500.0 for v in ttfabs) / max(1, len(ttfabs)), 1),
        "false_endpoints": sum(bool(t.get("false_endpoint")) for t in turns),
        "eou_ms": compute_stats([t["eou_ms"] for t in turns if t.get("eou_ms") is not None]),
        "asr_ms": compute_stats([t["asr_ms"] for t in turns if t.get("asr_ms") is not None]),
        "llm_first_clause_ms": compute_stats([t["vlm_ttft_ms"] for t in turns if t.get("vlm_ttft_ms")]),
        "tts_first_clause_ms": compute_stats([t["tts_ttfa_ms"] for t in turns if t.get("tts_ttfa_ms")]),
        "speculative_pct": round(
            100.0
            * sum(bool(t.get("speculative")) for t in turns if t["ttfab_ms"] is not None)
            / max(1, len(ttfabs)),
            1,
        ),
        "turn_log": turns,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--clip-utterances",
        "--youtube-utterances",
        dest="clip_utterances",
        type=int,
        default=6,
        help="number of real speech segments to extract from --video when present",
    )
    parser.add_argument("--video", type=Path, default=None, help="optional external video clip (.mp4)")
    parser.add_argument("--no-video", action="store_true", help="audio only (no webcam frames)")
    args = parser.parse_args(argv)
    summary = asyncio.run(main_async(args.rounds, args.clip_utterances, not args.no_video, args.video))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / ("e2e_ttfab.json" if not args.no_video else "e2e_ttfab_audio_only.json")
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    stats = summary["ttfab_ms"]
    print(
        f"\n[E2E] TTFAB (speech end -> first audio byte) over {summary['answered']}/{summary['turns']} turns: "
        f"p50={stats.get('p50')} p90={stats.get('p90')} p95={stats.get('p95')} max={stats.get('max')} ms, "
        f"<500ms={summary['under_500ms_pct']}%, speculative={summary['speculative_pct']}%, "
        f"false_endpoints={summary['false_endpoints']}"
    )
    for label, key in (("no image", "ttfab_text_ms"), ("image attached", "ttfab_image_ms")):
        s = summary[key]
        if s["count"]:
            print(f"[E2E]   {label:14s} n={s['count']} p50={s['p50']} p90={s['p90']} p95={s['p95']} ms")
    print(f"[E2E] saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
