"""Replay benchmark: continuous real speech and camera frames through the live session pipeline.

Feeds packets into `SessionOrchestrator.handle_binary_packet` exactly as the browser does: audio
is 16 kHz PCM16 mono in 32 ms frames paced on the wall clock, camera JPEGs are 384x384 at
~4.5 fps with the binary video header from the wire contract. Two sources are supported:

- a local video file (e.g. a YouTube download): audio and video are decoded with PyAV, the video
  is sampled at 4.5 fps and resized to 384x384
- a capture directory written by `backend/core/capture.py` (`VOICE_AGENT_CAPTURE_DIR`): the
  recorded packets are replayed on their recorded timeline

Turn-taking modes:

- `polite` (default): when the agent starts sending audio, the source pauses (silence is fed,
  the camera freezes on the last frame) and resumes where it stopped 300 ms after `stream_end`,
  like a real user waiting for the agent.
- `overlap`: the source keeps talking over the agent, exercising barge-in.

Per turn the harness records the server's TTFAB/EOU/ASR/LLM-first-clause/TTS telemetry, the
committed transcript, the reply text, a false-endpoint flag and barge-ins. A false endpoint is an
end-of-turn commit made while the source was still mid-sentence, measured from the source's own
10 ms RMS VAD at the estimated commit instant: the source is speaking or resumes within 300 ms,
and the committed transcript does not read as a completed thought. Model warmup runs once before
the timed turns and is excluded from the statistics.

Usage:
    .venv\\Scripts\\python.exe -m benchmarks.replay --source benchmarks/fixtures/youtube/<id>.mp4 --max-seconds 180
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import av
import cv2
import numpy as np

import backend.gpu  # noqa: F401  (preloads CUDA/cuDNN DLLs before any ORT session)
from backend.config import load_config
from backend.core.session import MSG_AUDIO_IN, MSG_AUDIO_OUT, MSG_VIDEO_IN, SessionOrchestrator
from backend.inference import warm_pipeline

SR = 16000
FRAME_SAMPLES = 512
FRAME_S = FRAME_SAMPLES / SR
VIDEO_FPS = 4.5
VIDEO_EVERY = max(1, round(1.0 / (VIDEO_FPS * FRAME_S)))
FRAME_W = FRAME_H = 384
JPEG_QUALITY = 70  # the browser encodes at quality 0.68
PAUSE_TAIL_S = 0.3
MAX_REPLY_WAIT_S = 30.0
RESULTS_DIR = _REPO_ROOT / "benchmarks" / "results"

# Source VAD used for the false-endpoint definition: 10 ms RMS windows above -35 dBFS are
# speech. A commit counts as a false endpoint when the source is speaking at the estimated
# commit instant or resumes within MID_SENTENCE_RESUME_MS of it (a mid-sentence pause, not a
# sentence break) and the committed transcript did not finish a thought. The audio start alone
# is not used: polite replay keeps the monologue playing while the reply is generated, so a
# legitimate sentence-boundary commit would otherwise look like an overlap.
SPEECH_DBFS = -35.0
MID_SENTENCE_RESUME_MS = 300
# A committed transcript that ends in terminal punctuation reads as a finished thought; one that
# stops on a comma or a connective/determiner/filler was cut mid-clause even if ASR punctuation
# is sparse. Kept short: it only decides whether a short source pause was a sentence boundary.
_SENTENCE_END = (".", "?", "!")
_TRAILING_CLAUSE_PUNCT = (",", ";", ":", "-", "\u2014")
_DANGLING_TAIL_WORDS = frozenset(
    "and but or nor so because since if then than as though although while whereas that which who "
    "whom whose where when why how the a an of to in on at for with from by about into over after "
    "before between during without within um uh er ah like well also just very really is are was "
    "were be been being am do does did have has had can could would should will shall may might "
    "must my your his her its our their".split()
)

_SILENCE_FRAME = bytes(FRAME_SAMPLES * 2)
_AUDIO_HEADER = struct.Struct("<BI")


def _video_header() -> tuple[struct.Struct, bool]:
    """The video wire header the running session parses (`<BId` once VisionLag lands it)."""
    try:
        params = inspect.signature(SessionOrchestrator.handle_video_frame).parameters
    except (TypeError, ValueError):
        return struct.Struct("<BI"), False
    if "capture_ts_ms" in params:
        return struct.Struct("<BId"), True
    return struct.Struct("<BI"), False


_VIDEO_HEADER, _VIDEO_HAS_TIMESTAMP = _video_header()


def audio_packet(pcm16: bytes, epoch: int) -> bytes:
    return _AUDIO_HEADER.pack(MSG_AUDIO_IN, epoch) + pcm16


def video_packet(jpeg: bytes, epoch: int) -> bytes:
    if _VIDEO_HAS_TIMESTAMP:
        return _VIDEO_HEADER.pack(MSG_VIDEO_IN, epoch, time.time() * 1000.0) + jpeg
    return _VIDEO_HEADER.pack(MSG_VIDEO_IN, epoch) + jpeg


@dataclass(slots=True)
class MediaSource:
    label: str
    kind: str
    pcm: np.ndarray
    frames: list[tuple[float, bytes]]

    @property
    def duration_s(self) -> float:
        return len(self.pcm) / SR


def compute_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 1),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "max": round(float(arr.max()), 1),
    }


def _frame_to_jpeg(frame: av.VideoFrame) -> bytes:
    rgb = frame.reformat(width=FRAME_W, height=FRAME_H, format="rgb24").to_ndarray()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def _resampled(resampler: av.AudioResampler, frame: av.AudioFrame | None) -> list[av.AudioFrame]:
    out = resampler.resample(frame)
    if out is None:
        return []
    if isinstance(out, av.AudioFrame):
        return [out]
    return list(out)


def load_video_source(path: Path, max_seconds: float | None) -> MediaSource:
    """Decode audio to 16 kHz mono PCM16 and sample the video at 4.5 fps, 384x384 JPEG."""
    container = av.open(str(path))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    audio_parts: list[np.ndarray] = []
    frames: list[tuple[float, bytes]] = []
    next_frame_t = 0.0
    try:
        astream = container.streams.audio[0]
        vstream = container.streams.video[0]
        for packet in container.demux(astream, vstream):
            for frame in packet.decode():
                if isinstance(frame, av.AudioFrame):
                    for reframed in _resampled(resampler, frame):
                        audio_parts.append(reframed.to_ndarray().reshape(-1))
                elif isinstance(frame, av.VideoFrame):
                    ts = frame.time
                    if ts is None and frame.pts is not None:
                        ts = float(frame.pts) * float(vstream.time_base)
                    if ts is None:
                        continue
                    if max_seconds is not None and ts > max_seconds:
                        continue
                    if ts >= next_frame_t:
                        frames.append((float(ts), _frame_to_jpeg(frame)))
                        next_frame_t = float(ts) + 1.0 / VIDEO_FPS
        for reframed in _resampled(resampler, None):
            audio_parts.append(reframed.to_ndarray().reshape(-1))
    finally:
        container.close()
    pcm = np.concatenate(audio_parts).astype(np.int16) if audio_parts else np.zeros(0, np.int16)
    if max_seconds is not None:
        pcm = pcm[: int(max_seconds * SR)]
    return MediaSource(label=str(path), kind="video", pcm=pcm, frames=frames)


def load_capture_source(directory: Path, max_seconds: float | None) -> MediaSource:
    """Rebuild the recorded audio and frame timeline from a SessionCapture directory.

    Capture timestamps start at session construction, so the timeline is rebased on the first
    recorded packet; audio before its first packet (normally the warmup gap) is padded with
    silence. Audio gaps between packets are reconstructed from the recorded byte offsets, so a
    dropped packet cannot shift the rest of the replay.
    """
    raw = (directory / "audio.pcm").read_bytes()
    events: list[dict[str, Any]] = []
    for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    if not events:
        return MediaSource(label=str(directory), kind="capture", pcm=np.zeros(0, np.int16), frames=[])
    origin_ms = min(float(event["t_ms"]) for event in events)
    pcm_parts: list[np.ndarray] = []
    written = 0
    for event in events:
        if event.get("type") != "audio_in":
            continue
        offset, size = int(event["offset"]), int(event["size"])
        if offset > written:
            pcm_parts.append(np.zeros((offset - written) // 2, dtype=np.int16))
        elif offset < written:
            continue
        pcm_parts.append(np.frombuffer(raw[offset: offset + size], dtype="<i2"))
        written = offset + size
    frames: list[tuple[float, bytes]] = []
    for event in events:
        if event.get("type") != "video_in":
            continue
        ts = (float(event["t_ms"]) - origin_ms) / 1000.0
        if max_seconds is not None and ts > max_seconds:
            continue
        frames.append((ts, (directory / event["frame"]).read_bytes()))
    pcm = np.concatenate(pcm_parts) if pcm_parts else np.zeros(0, dtype=np.int16)
    lead_s = (float(next(e["t_ms"] for e in events if e.get("type") == "audio_in")) - origin_ms) / 1000.0 if any(e.get("type") == "audio_in" for e in events) else 0.0
    if lead_s > 0:
        pcm = np.concatenate([np.zeros(int(lead_s * SR), dtype=np.int16), pcm])
    if max_seconds is not None:
        pcm = pcm[: int(max_seconds * SR)]
    return MediaSource(label=str(directory), kind="capture", pcm=pcm, frames=frames)


def source_speech_mask(pcm: np.ndarray) -> np.ndarray:
    win = SR // 100
    n = len(pcm) // win
    if n == 0:
        return np.zeros(0, dtype=bool)
    frames = pcm[: n * win].astype(np.float32).reshape(n, win) / 32768.0
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9)
    return rms_db > SPEECH_DBFS


def is_mid_sentence(mask: np.ndarray, t_s: float) -> bool:
    """True when the source is speaking at `t_s` or resumes within 300 ms of it."""
    if mask.size == 0:
        return False
    idx = min(max(int(t_s * 100.0), 0), mask.size - 1)
    if mask[idx]:
        return True
    # Speech must have preceded the pause within 1.5 s, so leading/trailing silence is not
    # mistaken for a mid-sentence pause.
    if not mask[max(0, idx - 150): idx + 1].any():
        return False
    resume = int(MID_SENTENCE_RESUME_MS / 10)
    return bool(mask[idx: idx + resume].any())


def source_pause_ms(mask: np.ndarray, t_s: float) -> float:
    """Length of the source silence run containing `t_s` in 10 ms RMS windows (0 if speaking)."""
    if mask.size == 0:
        return 0.0
    idx = min(max(int(t_s * 100.0), 0), mask.size - 1)
    if mask[idx]:
        return 0.0
    lo = idx
    while lo > 0 and not mask[lo - 1]:
        lo -= 1
    hi = idx
    while hi + 1 < mask.size and not mask[hi + 1]:
        hi += 1
    return float((hi - lo + 1) * 10)


def transcript_is_complete(text: str) -> bool:
    """True when the committed transcript reads as the end of a thought, not a cut-off clause."""
    stripped = text.strip().rstrip("\"'\u201d\u2019)]")
    if not stripped:
        return False
    if stripped.endswith(_SENTENCE_END):
        return True
    if stripped.endswith(_TRAILING_CLAUSE_PUNCT):
        return False
    words = re.findall(r"[A-Za-z']+", stripped)
    return bool(words) and words[-1].lower() not in _DANGLING_TAIL_WORDS


def is_false_endpoint(mask: np.ndarray, commit_s: float, transcript: str) -> bool:
    """Mid-sentence pause at the commit instant and a transcript that did not finish a thought."""
    return is_mid_sentence(mask, commit_s) and not transcript_is_complete(transcript)


@dataclass(slots=True)
class Turn:
    epoch: int
    agent_start_source_s: float
    user: str = ""
    reply_parts: list[str] = field(default_factory=list)
    telemetry: dict[str, Any] = field(default_factory=dict)
    ttfab_ms: float | None = None
    barge_in: bool = False
    proactive: bool = False

    @property
    def reply(self) -> str:
        return "".join(self.reply_parts).strip()


class TurnRecorder:
    """Session callbacks -> per-turn records; also drives the polite-mode pause gate."""

    def __init__(self, mode: str, source: MediaSource) -> None:
        self.mode = mode
        self.turns: list[Turn] = []
        self._by_epoch: dict[int, Turn] = {}
        self.pending_user = ""
        self.current_epoch: int | None = None
        self.audio_started_seq = 0
        self.stream_end_at: float | None = None
        self.agent_active = False
        self.last_message_at = 0.0
        self.barge_ins = 0
        self.speech_mask = source_speech_mask(source.pcm)
        # Updated by the producer before every source frame; read when a reply starts.
        self.source_pos = 0.0

    async def on_json(self, msg: dict[str, Any]) -> None:
        self.last_message_at = time.perf_counter()
        kind = msg.get("type")
        if kind == "user_transcript" and msg.get("is_final"):
            text = str(msg.get("text", "")).strip()
            if text:
                self.pending_user = text
        elif kind == "transcript":
            if msg.get("role") == "assistant" and msg.get("is_delta"):
                turn = self._by_epoch.get(int(msg.get("epoch", -1)))
                if turn is not None:
                    turn.reply_parts.append(str(msg.get("text", "")))
        elif kind == "telemetry":
            epoch = msg.get("epoch", self.current_epoch)
            turn = self._by_epoch.get(int(epoch)) if epoch is not None else None
            if turn is not None and msg.get("proactive"):
                # Agent-initiated reply: no user speech end to measure TTFAB from.
                turn.proactive = True
            elif turn is not None and "ttfab_ms" in msg:
                turn.telemetry = msg
                turn.ttfab_ms = float(msg["ttfab_ms"])
        elif kind == "barge_in" and int(msg.get("stage", 1)) == 1:
            self.barge_ins += 1
            previous = msg.get("previous_epoch")
            if previous is not None:
                turn = self._by_epoch.get(int(previous))
                if turn is not None:
                    turn.barge_in = True
            self.stream_end_at = time.perf_counter()
            self.agent_active = False
        elif kind == "stream_end":
            self.stream_end_at = time.perf_counter()
            self.agent_active = False
        elif kind == "agent_state":
            state = msg.get("state")
            if state == "AGENT_SPEAKING":
                self.agent_active = True
            elif state == "IDLE":
                # Fallback for replies cancelled before their stream_end (barge-in).
                self.agent_active = False
                if self.stream_end_at is None:
                    self.stream_end_at = time.perf_counter()

    async def on_binary(self, payload: bytes) -> None:
        if not payload or payload[0] != MSG_AUDIO_OUT or len(payload) < 13:
            return
        self.last_message_at = time.perf_counter()
        _type, epoch, _start_ms, _end_ms = struct.unpack("<BIff", payload[:13])
        self.stream_end_at = None
        if epoch in self._by_epoch:
            return
        turn = Turn(epoch=epoch, agent_start_source_s=self.source_pos, user=self.pending_user)
        self.pending_user = ""
        self._by_epoch[epoch] = turn
        self.turns.append(turn)
        self.current_epoch = epoch
        self.audio_started_seq += 1


def _turn_dict(turn: Turn, speech_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Per-turn record; `speech_mask` enables the polite-mode false-endpoint measurement."""
    telemetry = turn.telemetry
    ttfab_ms = turn.ttfab_ms
    eou_ms = telemetry.get("eou_ms")
    # The source keeps playing until the agent's first audio byte, so the last source speech
    # frame sits one TTFAB before the audio start and the commit one EOU after it.
    if ttfab_ms is not None and eou_ms is not None:
        commit_source_s = turn.agent_start_source_s + (float(eou_ms) - float(ttfab_ms)) / 1000.0
    else:
        # No telemetry (cancelled turn): the audio start is the only observable instant.
        commit_source_s = turn.agent_start_source_s
    measured = speech_mask is not None and not turn.proactive
    return {
        "epoch": turn.epoch,
        "ttfab_ms": turn.ttfab_ms,
        "eou_ms": telemetry.get("eou_ms"),
        "asr_ms": telemetry.get("asr_ms"),
        "llm_first_clause_ms": telemetry.get("vlm_ttft_ms"),
        "tts_ttfa_ms": telemetry.get("tts_ttfa_ms"),
        "spec_start_ms": telemetry.get("spec_start_ms"),
        "spec_asr_ms": telemetry.get("spec_asr_ms"),
        "speculative": bool(telemetry.get("speculative")),
        "image_attached": bool(telemetry.get("image_attached")),
        "agent_start_source_s": round(turn.agent_start_source_s, 2),
        "commit_source_s": round(commit_source_s, 2),
        "source_pause_ms": round(source_pause_ms(speech_mask, commit_source_s), 0)
        if measured and speech_mask is not None
        else None,
        "transcript_complete": transcript_is_complete(turn.user),
        "false_endpoint": bool(measured and is_false_endpoint(speech_mask, commit_source_s, turn.user)),
        "barge_in": turn.barge_in,
        "proactive": turn.proactive,
        "user": turn.user,
        "reply": turn.reply,
    }


class Replay:
    def __init__(self, source: MediaSource, mode: str, config: Any) -> None:
        self.source = source
        self.mode = mode
        self.recorder = TurnRecorder(mode, source)
        self.session = SessionOrchestrator(
            config=config,
            send_json=self.recorder.on_json,
            send_binary=self.recorder.on_binary,
        )

    async def _send_video(self, jpeg: bytes) -> None:
        packet = video_packet(jpeg, self.session.epoch_counter.current)
        await self.session.handle_binary_packet(packet)

    async def _send_audio(self, pcm16: bytes) -> None:
        packet = audio_packet(pcm16, self.session.epoch_counter.current)
        await self.session.handle_binary_packet(packet)

    async def run(self) -> None:
        source = self.source
        recorder = self.recorder
        pcm = source.pcm
        frames = source.frames
        n_source_frames = len(pcm) // FRAME_SAMPLES

        source_frame = 0
        video_idx = 0
        last_jpeg: bytes | None = None
        tick = 0
        paused = False
        pause_seq = -1
        pause_started = 0.0
        t_next = time.perf_counter()

        while source_frame < n_source_frames:
            delay = t_next - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            t_next += FRAME_S
            tick += 1

            if self.mode == "polite":
                if not paused and recorder.audio_started_seq > 0 and recorder.audio_started_seq != pause_seq:
                    paused = True
                    pause_seq = recorder.audio_started_seq
                    pause_started = time.perf_counter()
                elif paused:
                    if recorder.audio_started_seq != pause_seq:
                        # A barge-in/next reply took over while paused: wait for that reply too.
                        pause_seq = recorder.audio_started_seq
                        pause_started = time.perf_counter()
                    ended = recorder.stream_end_at
                    if ended is not None and time.perf_counter() >= ended + PAUSE_TAIL_S:
                        paused = False
                    elif time.perf_counter() - pause_started >= MAX_REPLY_WAIT_S:
                        paused = False

            if paused:
                if last_jpeg is not None and tick % VIDEO_EVERY == 0:
                    await self._send_video(last_jpeg)
                await self._send_audio(_SILENCE_FRAME)
                continue

            recorder.source_pos = source_frame * FRAME_S
            while video_idx < len(frames) and frames[video_idx][0] <= recorder.source_pos + 1e-6:
                last_jpeg = frames[video_idx][1]
                video_idx += 1
                await self._send_video(last_jpeg)
            await self._send_audio(pcm[source_frame * FRAME_SAMPLES: (source_frame + 1) * FRAME_SAMPLES].tobytes())
            source_frame += 1

        await self._wait_for_reply()

    async def _wait_for_reply(self) -> None:
        """Let a reply already in flight finish before the session is closed."""
        deadline = time.perf_counter() + MAX_REPLY_WAIT_S
        while time.perf_counter() < deadline:
            now = time.perf_counter()
            ended = self.recorder.stream_end_at
            quiet = now - self.recorder.last_message_at
            if (
                not self.recorder.agent_active
                and ended is not None
                and now >= ended + PAUSE_TAIL_S
                and quiet >= 0.5
            ):
                return
            await asyncio.sleep(0.05)


def summarize(
    source: MediaSource,
    mode: str,
    name: str,
    max_seconds: float | None,
    played_s: float,
    wall_s: float,
    warmup_s: float,
    turns: list[Turn],
    barge_ins: int,
) -> dict[str, Any]:
    # The source VAD only matters for the polite-mode false-endpoint estimate.
    speech_mask = source_speech_mask(source.pcm) if mode == "polite" else None
    turn_dicts = [_turn_dict(turn, speech_mask) for turn in turns]
    user_turns = [t for t in turn_dicts if not t["proactive"]]
    answered = [t for t in user_turns if t["ttfab_ms"] is not None]
    ttfabs = [float(t["ttfab_ms"]) for t in answered]
    text = [float(t["ttfab_ms"]) for t in answered if not t["image_attached"]]
    image = [float(t["ttfab_ms"]) for t in answered if t["image_attached"]]

    def pct_below(values: list[float], limit: float) -> float:
        return round(100.0 * sum(v < limit for v in values) / max(1, len(values)), 1)

    def series(key: str) -> dict[str, Any]:
        return compute_stats([float(t[key]) for t in answered if t.get(key) is not None])

    return {
        "source": source.label,
        "source_kind": source.kind,
        "source_duration_s": round(source.duration_s, 2),
        "mode": mode,
        "name": name,
        "max_seconds": max_seconds,
        # The server runs this one-time warmup before it accepts sessions; it is not measured.
        "warmup_s": round(warmup_s, 1),
        "warmup": "one-time model warmup before the timed replay; excluded from statistics",
        "source_played_s": round(played_s, 1),
        "wall_s": round(wall_s, 1),
        "video_frames": len(source.frames),
        "n": len(user_turns),
        "n_with_ttfab": len(answered),
        "proactive_turns": len(turn_dicts) - len(user_turns),
        "ttfab_ms": compute_stats(ttfabs),
        "under_500ms_pct": pct_below(ttfabs, 500.0),
        "under_400ms_pct": pct_below(ttfabs, 400.0),
        "ttfab_no_image_ms": compute_stats(text),
        "ttfab_image_ms": compute_stats(image),
        "under_500ms_no_image_pct": pct_below(text, 500.0),
        "under_400ms_no_image_pct": pct_below(text, 400.0),
        "under_500ms_image_pct": pct_below(image, 500.0),
        "under_400ms_image_pct": pct_below(image, 400.0),
        "eou_ms": series("eou_ms"),
        "asr_ms": series("asr_ms"),
        "llm_first_clause_ms": series("llm_first_clause_ms"),
        "tts_first_clause_ms": series("tts_ttfa_ms"),
        "speculative_pct": round(
            100.0 * sum(bool(t["speculative"]) for t in answered) / max(1, len(answered)), 1
        ),
        "image_attached_pct": round(
            100.0 * sum(bool(t["image_attached"]) for t in answered) / max(1, len(answered)), 1
        ),
        "false_endpoints": sum(bool(t["false_endpoint"]) for t in user_turns),
        "false_endpoint_definition": (
            "polite mode only: at the estimated end-of-turn commit instant (audio start shifted "
            f"back by TTFAB-EOU) the source was speaking or resumed within {MID_SENTENCE_RESUME_MS} ms "
            f"({SPEECH_DBFS} dBFS, 10 ms RMS windows) and the committed transcript did not end a "
            "thought (no terminal punctuation, or a trailing connective/filler)"
            if mode == "polite"
            else "not measured in overlap mode"
        ),
        "barge_ins": barge_ins,
        "turns": turn_dicts,
    }


async def main_async(source_path: Path, mode: str, max_seconds: float | None, name: str) -> dict[str, Any]:
    source = (
        load_capture_source(source_path, max_seconds)
        if source_path.is_dir()
        else load_video_source(source_path, max_seconds)
    )
    print(
        f"[REPLAY] source={source_path} kind={source.kind} audio={source.duration_s:.1f}s "
        f"frames={len(source.frames)} mode={mode} video_header={_VIDEO_HEADER.format!r}"
    )

    config = load_config()
    replay = Replay(source, mode, config)
    t_warm = time.perf_counter()
    # The same one-time warmup the server runs before it accepts sessions
    await warm_pipeline(config)
    await replay.session.start()
    warmup_s = time.perf_counter() - t_warm
    print(f"[REPLAY] warmup {warmup_s:.1f}s (excluded from statistics)")

    t0 = time.perf_counter()
    await replay.run()
    wall_s = time.perf_counter() - t0
    played_s = len(source.pcm) / SR
    await replay.session.close()

    turns = replay.recorder.turns
    speech_mask = replay.recorder.speech_mask if mode == "polite" else None
    for turn in turns:
        row = _turn_dict(turn, speech_mask)
        print(
            f"[REPLAY] epoch={row['epoch']:3d} ttfab={row['ttfab_ms']} ms eou={row['eou_ms']} "
            f"asr={row['asr_ms']} llm={row['llm_first_clause_ms']} tts={row['tts_ttfa_ms']} "
            f"spec={int(row['speculative'])} image={int(row['image_attached'])} "
            f"false_end={int(row['false_endpoint'])} barge={int(row['barge_in'])} "
            f"proactive={int(row['proactive'])} "
            f"| user={row['user'][:60]!r} | reply={row['reply'][:70]!r}"
        )
    return summarize(
        source,
        mode,
        name,
        max_seconds,
        played_s,
        wall_s,
        warmup_s,
        turns,
        replay.recorder.barge_ins,
    )


def _default_name(source_path: Path, mode: str) -> str:
    stem = source_path.name if source_path.is_dir() else source_path.stem
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in stem)
    return f"{safe}_{mode}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", required=True, help="video file or SessionCapture directory")
    parser.add_argument("--mode", choices=("polite", "overlap"), default="polite")
    parser.add_argument(
        "--max-seconds", type=float, default=180.0, help="replay at most this much source (0 = all)"
    )
    parser.add_argument("--name", default=None, help="results file suffix (default: <source>_<mode>)")
    args = parser.parse_args(argv)

    source_path = Path(args.source)
    if not source_path.exists():
        parser.error(f"source not found: {source_path}")
    max_seconds = args.max_seconds if args.max_seconds > 0 else None
    name = args.name or _default_name(source_path, args.mode)
    summary = asyncio.run(main_async(source_path, args.mode, max_seconds, name))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"replay_{name}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    stats = summary["ttfab_ms"]
    print(
        f"\n[REPLAY] TTFAB (last source speech -> first agent audio) n={summary['n_with_ttfab']}/"
        f"{summary['n']} p50={stats.get('p50')} p90={stats.get('p90')} "
        f"p95={stats.get('p95')} max={stats.get('max')} ms, "
        f"<500ms={summary['under_500ms_pct']}%, <400ms={summary['under_400ms_pct']}%, "
        f"speculative={summary['speculative_pct']}%, false_endpoints={summary['false_endpoints']}, "
        f"barge_ins={summary['barge_ins']}, proactive={summary['proactive_turns']}, "
        f"wall={summary['wall_s']}s"
    )
    for label, key, pct500, pct400 in (
        ("no image", "ttfab_no_image_ms", "under_500ms_no_image_pct", "under_400ms_no_image_pct"),
        ("image", "ttfab_image_ms", "under_500ms_image_pct", "under_400ms_image_pct"),
    ):
        split = summary[key]
        if split["count"]:
            print(
                f"[REPLAY]   {label:8s} n={split['count']} p50={split['p50']} "
                f"p90={split['p90']} p95={split['p95']} max={split['max']} ms "
                f"<500ms={summary[pct500]}% <400ms={summary[pct400]}%"
            )
    for key in ("eou_ms", "asr_ms", "llm_first_clause_ms", "tts_first_clause_ms"):
        split = summary[key]
        if split["count"]:
            print(
                f"[REPLAY]   {key:22s} n={split['count']} p50={split['p50']} "
                f"p90={split['p90']} p95={split['p95']} max={split['max']} ms"
            )
    print(f"[REPLAY] saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
