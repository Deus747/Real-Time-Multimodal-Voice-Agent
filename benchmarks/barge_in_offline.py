"""Offline, deterministic stage-1 barge-in evaluator (no LLM, no session, GPU only).

Synthesizes long Kokoro replies once (cached), decodes interruption onsets from the talking-head
fixtures, mixes a synthetic mic signal (echo path + room noise + user speech), then runs the real
Silero VAD and `BargeInController.process_step` frame by frame exactly like the live session's
audio path. Reports per-echo/per-user false triggers and detection latency.

Usage (wrap GPU runs in the shared lock when other jobs use the eGPU):

    flock .scratch/gpu.lock .venv/Scripts/python.exe -m benchmarks.barge_in_offline

The JSON goes to benchmarks/results/barge_in_offline.json (override with --out).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

import backend.gpu  # noqa: F401  (preloads CUDA/cuDNN DLLs before any ORT session)
from backend.audio.vad import VoiceActivityDetector
from backend.barge_in.controller import BargeInController, EchoReferenceTracker
from backend.core.events import EpochCounter, FaceStateEvent, VADEvent
from backend.inference.base import KokoroONNXSynthesizer, resample_pcm16_hq

SR = 16000
FRAME_SAMPLES = 512
FRAME_MS = FRAME_SAMPLES / SR * 1000.0
SPEECH_DBFS = -35.0

RESULTS_DIR = _REPO_ROOT / "benchmarks" / "results"
CACHE_DIR = _REPO_ROOT / ".scratch" / "barge_in_offline"
CLIP_SEARCH_DIRS = (
    _REPO_ROOT / "benchmarks" / "fixtures" / "clips",
    _REPO_ROOT / "benchmarks" / "fixtures" / "youtube",
)
DEFAULT_OUT = RESULTS_DIR / "barge_in_offline.json"

# Mic model: browser AEC leaves a quiet-but-speech-like residue; weak/loud speakers much more.
# -6 dB is no AEC at all (loud laptop speakers); headphones are no longer a target.
ECHO_LEVELS: dict[str, float] = {"-30dB": -30.0, "-20dB": -20.0, "-12dB": -12.0, "-6dB": -6.0}
USER_LEVELS: dict[str, float] = {"native": 0.0, "soft(-6dB)": -6.0}

CONTROL_SECONDS = 90.0
CLIP_LEAD_S = 0.25
CLIP_SPEECH_S = 2.4
MIN_PAUSE_S = 0.4
PRE_ROLL_S = 1.0  # agent speech before the user clip: warms the echo model like a real reply
WARMUP_S = 2.0  # unmeasured mid-reply audio: trials start with the echo model already adapted
# Speaker -> mic path: the reply is delayed 60-250 ms (output + capture latency), low-passed and
# given a ~150 ms exponential room tail, then scaled to the echo level. 120 ms is the default;
# --echo-delay-ms pins one value, --echo-delay-range covers the spread.
ECHO_DELAY_RANGE_S = (0.060, 0.250)
ECHO_DELAY_DEFAULT_MS = 120.0
ROOM_TAIL_S = 0.150
ROOM_REVERB_ENERGY = 0.25  # tail energy relative to the direct path
ROOM_LOWPASS_POLE = 0.21  # one-pole coefficient at 16 kHz (~4 kHz cutoff)
NOISE_RMS = 0.001  # ~-60 dBFS room noise
# --baseline reproduces the pre-change stage-1 gate (no render reference, blind echo floor).
USE_REFERENCE = True
MAX_LATENCY_MS = CLIP_SPEECH_S * 1000.0
CLIPS_PER_VIDEO = 5

# ~500 words of multi-sentence replies; Kokoro reads this in roughly 3-4 minutes.
AGENT_PARAGRAPHS = [
    "Sure, let me walk you through that in detail. A hash map stores entries in an array of "
    "buckets, and a hash function turns each key into an index into that array. When two keys "
    "land in the same bucket we have a collision, and the two common fixes are separate "
    "chaining, where each bucket holds a small list, or open addressing, where we probe other "
    "slots until we find a free one.",
    "Resizing matters just as much as collision handling. As the map fills up, the load factor "
    "grows, chains get longer, and lookups slow down. Once the load factor crosses a threshold, "
    "usually around zero point seven five, the map allocates a larger array and rehashes every "
    "entry. That rehash is linear in the number of entries, but it happens rarely enough that "
    "the amortized cost of an insert stays constant.",
    "Now, if you want to design a URL shortener, the first decision is how to generate the "
    "short code. You can hash the long URL and encode the digest in base sixty two, or you can "
    "keep a counter and encode that instead. Hashing gives you the same code for the same URL "
    "automatically, while a counter gives you shorter, denser codes but needs a unique index "
    "and a collision check for custom aliases.",
    "The read path should be a cache hit almost every time. Put a key value store in front of "
    "the relational database, keep the hot mappings in memory, and let misses fall through to "
    "disk. For redirects you can answer with a permanent redirect so browsers cache the "
    "mapping, but then analytics get noisy, so most products prefer a temporary redirect and "
    "count the hit on the server.",
    "TCP congestion control is easiest to understand as a feedback loop. The sender keeps a "
    "congestion window that limits how much unacknowledged data can be in flight. Slow start "
    "doubles that window every round trip until it reaches a threshold, and then congestion "
    "avoidance grows it by roughly one segment per round trip so the connection probes for "
    "more capacity gently instead of overwhelming the path.",
    "When a loss or a delay signal appears, the sender backs off. Classic Reno halves the "
    "window on a loss, while modern algorithms such as CUBIC use a cubic function of time "
    "since the last reduction, which recovers quickly on short paths and stays conservative "
    "on long fat ones. BBR takes a different route entirely and models the bottleneck "
    "bandwidth and round trip time directly instead of treating loss as the only signal.",
    "Garbage collection in a modern runtime is really a family of strategies. The generational "
    "hypothesis says most objects die young, so the collector allocates into a nursery and "
    "copies survivors into an older generation. Minor collections are cheap because they only "
    "scan the nursery and follow roots, while major collections are rare and much more "
    "expensive because they have to trace the whole heap.",
    "Concurrent collectors do most of their marking while the application keeps running, using "
    "write barriers and read barriers to keep the snapshot consistent. The trade off is "
    "throughput against pause time: a fully concurrent collector can keep pauses under a few "
    "milliseconds, but it burns more CPU and needs more memory headroom. That is why latency "
    "sensitive services often choose a different collector than batch jobs do.",
    "Scaling a chat application to millions of users comes down to separating the stateful "
    "parts from the stateless ones. The gateway layer that terminates web sockets is easy to "
    "scale horizontally if presence and routing live somewhere else, so put the connection "
    "registry in a shared store with a short time to live and let any gateway deliver a "
    "message by looking up the recipient's current node.",
    "Message delivery itself should be fan out on write for small groups and fan out on read "
    "for very large channels. Persist each message once with a monotonic sequence number per "
    "conversation, then let clients resume from the last sequence they saw after a reconnect. "
    "That gives you at least once delivery with de-duplication on the client, and it keeps the "
    "storage layer append only and easy to partition by conversation id.",
    "Processes and threads differ mainly in what they share. A process owns its own address "
    "space, file descriptors, and signal handlers, so a crash in one process cannot corrupt "
    "another. A thread lives inside a process and shares its heap, which makes communication "
    "cheap but makes synchronization the programmer's problem, and a bad pointer in one thread "
    "can take down the entire process.",
    "In practice the choice is driven by the failure and scaling model. Use processes when you "
    "want isolation or when the runtime cannot give you real parallelism because of a global "
    "interpreter lock. Use threads when the work is mostly waiting on input or output and the "
    "shared state is small and well protected. Many production systems combine both: a pool of "
    "worker processes, each running a small event loop with a handful of threads.",
]


@dataclass(slots=True)
class Clip:
    video: str
    pcm: np.ndarray  # int16 at 16 kHz, starts CLIP_LEAD_S before the ground-truth onset
    onset_s: float  # sustained speech onset inside `pcm`
    source_s: float


def speech_mask(pcm: np.ndarray) -> np.ndarray:
    """10 ms windows above -35 dBFS (same rule as the replay benchmark)."""
    win = SR // 100
    n = len(pcm) // win
    if n == 0:
        return np.zeros(0, dtype=bool)
    frames = pcm[: n * win].astype(np.float32).reshape(n, win) / 32768.0
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9)
    return rms_db > SPEECH_DBFS


def sustained_onset_s(pcm: np.ndarray) -> float | None:
    """First 10 ms window starting >=200 ms of mostly (>=80%) speech above -35 dBFS."""
    mask = speech_mask(pcm)
    window = 20  # 200 ms
    for i in range(max(0, mask.size - window + 1)):
        if float(mask[i : i + window].mean()) >= 0.8:
            return i / 100.0
    return None


def decode_audio_16k(path: Path, max_seconds: float | None = None) -> np.ndarray:
    """Decode the first audio stream to mono 16 kHz int16 (same resampler as replay)."""
    import av

    container = av.open(str(path))
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    parts: list[np.ndarray] = []

    def _drain(frames: Any) -> None:
        if frames is None:
            return
        if isinstance(frames, av.AudioFrame):
            frames = [frames]
        for frame in frames:
            parts.append(frame.to_ndarray().reshape(-1))

    try:
        astream = container.streams.audio[0]
        for packet in container.demux(astream):
            for frame in packet.decode():
                _drain(resampler.resample(frame))
        _drain(resampler.resample(None))
    finally:
        container.close()
    pcm = np.concatenate(parts).astype(np.int16) if parts else np.zeros(0, np.int16)
    if max_seconds is not None:
        pcm = pcm[: int(max_seconds * SR)]
    return pcm


def find_clips(
    path: Path, count: int, rng: random.Random, max_seconds: float | None = None
) -> list[Clip]:
    """Speech onsets after >=0.4 s pause followed by 2.4 s of mostly continuous speech."""
    pcm = decode_audio_16k(path, max_seconds=max_seconds)
    mask = speech_mask(pcm)
    pause = int(MIN_PAUSE_S * 100)
    speech = int(CLIP_SPEECH_S * 100)
    lead = int(CLIP_LEAD_S * 100)
    onsets: list[int] = []
    i = max(pause, lead)
    while i < mask.size - speech:
        if mask[i] and not mask[i - pause : i].any() and mask[i : i + speech].mean() >= 0.7:
            onsets.append(i)
            i += speech + pause
        else:
            i += 1
    rng.shuffle(onsets)
    clips: list[Clip] = []
    for k in range(min(count, len(onsets))):
        onset_i = onsets[k]
        start = onset_i - lead
        end = onset_i + speech
        clip_pcm = pcm[start * (SR // 100) : end * (SR // 100)].copy()
        onset_s = sustained_onset_s(clip_pcm)
        # Keep only clips whose sustained (80% of 200 ms) onset is right at the end of the
        # lead-in. Otherwise the speaker is already talking before the measured onset, and a
        # perfectly good early trigger would be miscounted as an echo false positive.
        if onset_s is None or not (CLIP_LEAD_S - 0.06 <= onset_s <= CLIP_LEAD_S + 0.12):
            continue
        clips.append(
            Clip(video=path.stem, pcm=clip_pcm, onset_s=onset_s, source_s=onset_i / 100.0)
        )
    return clips


def synthesize_agent_pcm(force: bool = False) -> np.ndarray:
    """Kokoro-render the reply paragraphs once; cache 16 kHz int16 under .scratch."""
    key = hashlib.sha1("\n".join(AGENT_PARAGRAPHS).encode("utf-8")).hexdigest()[:16]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npy = CACHE_DIR / f"agent_{key}_16k.npy"
    meta = CACHE_DIR / f"agent_{key}.json"
    if npy.is_file() and meta.is_file() and not force:
        return np.load(npy)
    tts = KokoroONNXSynthesizer()
    if not tts.load():
        raise RuntimeError("Kokoro TTS weights unavailable; run scripts/download_models.py")
    parts: list[np.ndarray] = []
    t0 = time.perf_counter()
    for idx, paragraph in enumerate(AGENT_PARAGRAPHS):
        pcm24 = tts.synthesize_pcm24k(paragraph)
        if not pcm24:
            raise RuntimeError(f"Kokoro produced no audio for paragraph {idx}")
        pcm16 = np.frombuffer(resample_pcm16_hq(pcm24, 24000, SR), dtype="<i2")
        parts.append(pcm16)
        parts.append(np.zeros(int(0.30 * SR), dtype=np.int16))
    pcm = np.concatenate(parts).astype(np.int16)
    np.save(npy, pcm)
    meta.write_text(
        json.dumps(
            {
                "audio_s": round(len(pcm) / SR, 2),
                "paragraphs": len(AGENT_PARAGRAPHS),
                "synth_s": round(time.perf_counter() - t0, 2),
            }
        ),
        encoding="utf-8",
    )
    return pcm


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "p50_ms": None, "p90_ms": None, "max_ms": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p50_ms": round(float(np.percentile(arr, 50)), 1),
        "p90_ms": round(float(np.percentile(arr, 90)), 1),
        "max_ms": round(float(arr.max()), 1),
    }


def _float_from_int16(pcm: np.ndarray) -> np.ndarray:
    return np.asarray(pcm, dtype=np.float32) / 32768.0


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)


def room_kernel(sr: int = SR, seed: int = 1234) -> np.ndarray:
    """Unit-energy speaker -> mic response: low-passed direct path plus a ~150 ms tail."""
    rng = np.random.default_rng(seed)
    n_tail = int(ROOM_TAIL_S * sr)
    t = np.arange(n_tail, dtype=np.float64) / sr
    h = np.zeros(n_tail + 1, dtype=np.float64)
    h[0] = 1.0
    tail = rng.standard_normal(n_tail) * np.exp(-6.9 * t / ROOM_TAIL_S)
    tail *= np.sqrt(ROOM_REVERB_ENERGY / np.sum(tail * tail))
    h[1:] += tail
    # One-pole low-pass folded into the FIR: h *= (1-a) * [1, a, a^2, ...].
    a = ROOM_LOWPASS_POLE
    n_lp = int(np.log(1e-4) / np.log(a)) + 1
    lp = (1.0 - a) * a ** np.arange(n_lp, dtype=np.float64)
    h = np.convolve(h, lp)
    h /= np.sqrt(np.sum(h * h))
    return h.astype(np.float32)


def fir_filter(x: np.ndarray, h: np.ndarray, block: int = 1 << 14) -> np.ndarray:
    """Overlap-save FIR: fast for a 5-minute signal and a 2.5k-tap room response."""
    if x.size == 0:
        return x
    n_fft = 1 << int(np.ceil(np.log2(block + h.size - 1)))
    H = np.fft.rfft(h.astype(np.float64), n=n_fft)
    out = np.zeros_like(x, dtype=np.float32)
    history = np.zeros(h.size - 1, dtype=np.float64)
    for start in range(0, x.size, block):
        seg = x[start : start + block].astype(np.float64)
        ext = np.concatenate([history, seg])
        y = np.fft.irfft(np.fft.rfft(ext, n=n_fft) * H, n=n_fft)
        out[start : start + seg.size] = y[h.size - 1 : h.size - 1 + seg.size]
        history = ext[-(h.size - 1) :]
    return out


def reference_envelope(seg: np.ndarray) -> np.ndarray:
    """10 ms RMS of the reply stream (what the session sends to the speaker)."""
    win = SR // 100
    n = seg.size // win
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    frames = seg[: n * win].reshape(n, win)
    return np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float32)


def reference_sequence(seg: np.ndarray, mic: np.ndarray, n_frames: int) -> np.ndarray:
    """Per-mic-frame reference produced by the same tracker the session uses.

    The tracker correlates the reply envelope with the mic RMS to recover the speaker -> mic
    delay, then returns the reply level around `arrival - delay`. Before the delay is trusted
    it returns the loudest reply level of the last 300 ms, and `inf` during the first 300 ms of
    playback.
    """
    tracker = EchoReferenceTracker()
    env = reference_envelope(seg)
    next_window = 0
    ref = np.zeros(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        t_s = idx * FRAME_SAMPLES / SR
        # The session records each envelope window when it is estimated to play, a chunk ahead
        # of the mic frame; allow the same 100 ms lead here.
        while next_window < env.size and (next_window + 1) * 0.01 <= t_s + 0.1:
            tracker.push_reply((next_window + 1) * 0.01, float(env[next_window]))
            next_window += 1
        frame = mic[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES]
        rms = float(np.sqrt(np.mean(frame * frame))) if frame.size else 0.0
        ref[idx] = tracker.reference_for_mic(t_s, rms)
    return ref


class Evaluator:
    def __init__(self, agent_pcm: np.ndarray, clips: list[Clip], control_seconds: float) -> None:
        self.agent = _float_from_int16(agent_pcm)
        # The room path is linear and time-invariant, so reverberate the whole reply once.
        self.agent_room = fir_filter(self.agent, room_kernel())
        self.clips = clips
        self.control_seconds = float(control_seconds)
        self.vad = VoiceActivityDetector()
        self.frames = 0
        # One long-lived loop: process_step is async for the live cancel-callback path, but the
        # offline evaluator registers no callbacks, so it never actually suspends.
        self.loop = asyncio.new_event_loop()

    # -- simulation -----------------------------------------------------------------
    def _echo_shift(self, seg: np.ndarray, delay_s: float) -> np.ndarray:
        delay = int(round(delay_s * SR))
        if delay <= 0 or seg.size == 0:
            return seg
        out = np.zeros(seg.size, dtype=np.float32)
        out[delay:] = seg[: seg.size - delay]
        return out

    def _mix(
        self,
        *,
        agent_seg: np.ndarray,
        room_seg: np.ndarray,
        delay_s: float,
        echo_gain: float | None,
        user_seg: np.ndarray | None,
        user_gain_db: float,
        user_offset: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the synthetic mic signal and the per-frame render reference."""
        n = agent_seg.size + int(0.25 * SR)
        noise = rng.standard_normal(n).astype(np.float32) * NOISE_RMS
        mic = noise
        if echo_gain is not None:
            delayed = self._echo_shift(room_seg, delay_s)
            echo = np.zeros(n, dtype=np.float32)
            echo[: delayed.size] = delayed
            mic = mic + echo * (10.0 ** (echo_gain / 20.0))
        if user_seg is not None:
            scaled = _float_from_int16(user_seg) * (10.0 ** (user_gain_db / 20.0))
            mic[user_offset : user_offset + scaled.size] += scaled
        n_frames = int(np.ceil(n / FRAME_SAMPLES))
        mic = np.clip(mic, -1.0, 1.0)
        return mic, reference_sequence(agent_seg, mic, n_frames)

    def _run_frames(
        self,
        controller: BargeInController,
        mic: np.ndarray,
        *,
        face_mode: str | None,
        user_onset_sample: int | None,
        epoch: int,
        reference: np.ndarray | None = None,
        measure_from_sample: int = 0,
    ) -> tuple[dict[str, Any], list[int]]:
        """Feed frames; returns (trial result, triggered frame indices relative to onset)."""
        self.vad.reset_states()
        self.vad.set_agent_speaking(True)
        controller.set_agent_speaking(True)
        face_active = FaceStateEvent(
            epoch=epoch,
            face_present=True,
            mouth_state="actively_speaking",
            lip_motion_energy=0.012,
            jaw_open=0.3,
        )
        face_closed = FaceStateEvent(
            epoch=epoch,
            face_present=True,
            mouth_state="mouth_closed",
            lip_motion_energy=0.0,
        )
        int16 = _to_int16(mic)
        n_frames = int16.size // FRAME_SAMPLES
        triggers: list[int] = []
        first_trigger: int | None = None
        for idx in range(n_frames):
            frame = int16[idx * FRAME_SAMPLES : (idx + 1) * FRAME_SAMPLES].tobytes()
            vad_event: VADEvent = self.vad.process_frame(frame, epoch=epoch)
            if user_onset_sample is not None and face_mode is not None:
                speaking = idx * FRAME_SAMPLES >= user_onset_sample
                face = face_active if speaking else face_closed
            else:
                face = face_active if face_mode == "active" else None
            reference_rms = None if reference is None else float(reference[idx])
            event = self._run_step(
                controller, vad_event, face, frame, idx * FRAME_MS, reference_rms
            )
            self.frames += 1
            if event is not None:
                if user_onset_sample is None:
                    # Echo-only control: a trigger is a false barge-in; re-arm and keep going.
                    controller.set_agent_speaking(True)
                    if idx * FRAME_SAMPLES >= measure_from_sample:
                        triggers.append(idx)
                        if first_trigger is None:
                            first_trigger = idx
                elif idx * FRAME_SAMPLES >= measure_from_sample:
                    # A trigger inside the unmeasured warm-up is a cold-start artefact; the
                    # echo-only controls report that rate separately.
                    triggers.append(idx)
                    if first_trigger is None:
                        first_trigger = idx
                    break
                else:
                    controller.set_agent_speaking(True)
        return {
            "first_trigger_frame": first_trigger,
            "triggers": triggers,
            "n_frames": n_frames,
        }, triggers

    def _run_step(
        self,
        controller: BargeInController,
        vad_event: VADEvent,
        face: FaceStateEvent | None,
        frame: bytes,
        played_ms: float,
        reference_rms: float | None,
    ) -> Any:
        return self.loop.run_until_complete(
            controller.process_step(
                vad_event=vad_event,
                face_state=face,
                audio_pcm16=frame,
                played_ms=played_ms,
                reference_rms=reference_rms,
            )
        )

    # -- controls -------------------------------------------------------------------
    def echo_controls(self, rng: random.Random) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        frames_total = int(self.control_seconds * SR)
        warmup = int(WARMUP_S * SR)
        for name, db in ECHO_LEVELS.items():
            rng_np = np.random.default_rng(rng.randrange(1 << 30))
            start = rng.randrange(0, max(1, self.agent.size - frames_total - warmup - SR))
            seg = self.agent[start : start + warmup + frames_total]
            room_seg = self.agent_room[start : start + warmup + frames_total]
            delay_s = rng.uniform(*ECHO_DELAY_RANGE_S)
            mic, reference = self._mix(
                agent_seg=seg,
                room_seg=room_seg,
                delay_s=delay_s,
                echo_gain=db,
                user_seg=None,
                user_gain_db=0.0,
                user_offset=0,
                rng=rng_np,
            )
            controller = BargeInController(
                epoch_counter=EpochCounter(initial=1),
                grace_period_ms=0.0,
            )
            result, triggers = self._run_frames(
                controller,
                mic,
                face_mode=None,
                user_onset_sample=None,
                epoch=1,
                reference=reference if USE_REFERENCE else None,
                measure_from_sample=warmup,
            )
            minutes = frames_total / SR / 60.0
            out[name] = {
                "echo_db": db,
                "control_seconds": round(seg.size / SR, 1),
                "false_triggers": len(triggers),
                "false_triggers_per_min": round(len(triggers) / minutes, 2) if minutes > 0 else 0.0,
                "trigger_frames": triggers,
            }
        return out

    # -- interruption trials --------------------------------------------------------
    def trials(self, rng: random.Random, face_mode: str | None) -> dict[str, dict[str, dict[str, Any]]]:
        results: dict[str, dict[str, dict[str, Any]]] = {}
        for echo_name, echo_db in ECHO_LEVELS.items():
            per_user: dict[str, dict[str, Any]] = {}
            for user_name, user_db in USER_LEVELS.items():
                latencies: list[float] = []
                misses = 0
                pre_onset = 0
                beyond = 0
                for clip in self.clips:
                    rng_np = np.random.default_rng(rng.randrange(1 << 30))
                    warmup = int(WARMUP_S * SR)
                    needed = int((WARMUP_S + PRE_ROLL_S + clip.pcm.size / SR + 0.3) * SR)
                    start = self._pick_agent_start(rng, needed)
                    seg = self.agent[start : start + needed]
                    room_seg = self.agent_room[start : start + needed]
                    delay_s = rng.uniform(*ECHO_DELAY_RANGE_S)
                    user_offset = int((WARMUP_S + PRE_ROLL_S) * SR)
                    mic, reference = self._mix(
                        agent_seg=seg,
                        room_seg=room_seg,
                        delay_s=delay_s,
                        echo_gain=echo_db,
                        user_seg=clip.pcm,
                        user_gain_db=user_db,
                        user_offset=user_offset,
                        rng=rng_np,
                    )
                    controller = BargeInController(
                        epoch_counter=EpochCounter(initial=1),
                        grace_period_ms=0.0,
                    )
                    onset_sample = user_offset + int(round(clip.onset_s * SR))
                    result, _ = self._run_frames(
                        controller,
                        mic,
                        face_mode=face_mode,
                        user_onset_sample=onset_sample,
                        epoch=1,
                        reference=reference if USE_REFERENCE else None,
                        measure_from_sample=warmup,
                    )
                    trigger = result["first_trigger_frame"]
                    if trigger is None:
                        misses += 1
                        continue
                    trigger_frame = int(trigger)
                    trigger_ms = (trigger_frame + 1) * FRAME_MS
                    onset_ms = onset_sample / SR * 1000.0
                    latency = trigger_ms - onset_ms
                    if latency < 0:
                        pre_onset += 1
                        continue
                    if latency > MAX_LATENCY_MS:
                        beyond += 1
                        continue
                    latencies.append(round(latency, 1))
                stats = _stats(latencies)
                per_user[user_name] = {
                    "detected": len(latencies),
                    "misses": misses,
                    "false_trigger_before_onset": pre_onset,
                    "detected_after_2_4s": beyond,
                    "total": len(self.clips),
                    **stats,
                }
            results[echo_name] = per_user
        return results

    def _pick_agent_start(self, rng: random.Random, needed: int) -> int:
        if needed >= self.agent.size:
            return 0
        for _ in range(200):
            start = rng.randrange(0, self.agent.size - needed)
            head = self.agent[start : start + min(needed, SR)]
            if float(np.sqrt(np.mean(head * head))) > 0.01:
                return start
        return rng.randrange(0, self.agent.size - needed)

    def run(self, seed: int, face_modes: tuple[str, ...] = ("absent", "active")) -> dict[str, Any]:
        rng = random.Random(seed)
        controls = self.echo_controls(rng)
        measured: dict[str, Any] = {}
        for mode in face_modes:
            measured[mode] = self.trials(rng, None if mode == "absent" else "active")
        return {"echo_controls": controls, "trials": measured, "frames": self.frames}


def print_table(results: dict[str, Any]) -> None:
    controls = results["echo_controls"]
    print("\nEcho-only false triggers")
    print(f"{'echo':<12}{'triggers':>10}{'per min':>10}")
    for echo_name, c in controls.items():
        print(f"{echo_name:<12}{c['false_triggers']:>10}{c['false_triggers_per_min']:>10.2f}")
    for mode, per_echo in results["trials"].items():
        print(f"\nInterruption trials (face={mode}; latency = trigger frame end - sustained onset)")
        print(
            f"{'echo':<12}{'user':<12}{'det':>5}{'miss':>6}{'pre':>5}{'late':>6}"
            f"{'p50':>9}{'p90':>9}{'max':>9}"
        )
        for echo_name, per_user in per_echo.items():
            for user_name, s in per_user.items():
                def _fmt(key: str) -> str:
                    v = s.get(key)
                    return "   -" if v is None else f"{v:7.0f}"

                print(
                    f"{echo_name:<12}{user_name:<12}{s['detected']:>5}{s['misses']:>6}"
                    f"{s['false_trigger_before_onset']:>5}{s['detected_after_2_4s']:>6}"
                    f"{_fmt('p50_ms')}{_fmt('p90_ms')}{_fmt('max_ms')}"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--label", default="current")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--control-seconds", type=float, default=CONTROL_SECONDS)
    parser.add_argument("--force-tts", action="store_true")
    parser.add_argument("--face-modes", nargs="+", choices=("absent", "active"), default=["absent", "active"])
    parser.add_argument("--quick", action="store_true", help="2 clips per video, 30 s controls")
    parser.add_argument(
        "--echo-delay-ms",
        type=float,
        default=ECHO_DELAY_DEFAULT_MS,
        help="fixed speaker echo delay in ms (default 120)",
    )
    parser.add_argument(
        "--echo-delay-range",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN_MS", "MAX_MS"),
        help="draw the echo delay per trial from this range instead of --echo-delay-ms "
        "(e.g. 60 250)",
    )
    parser.add_argument(
        "--reference-margin",
        type=float,
        default=None,
        help="override REFERENCE_MARGIN for tuning (default from the controller)",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="before/after baseline: the pre-change stage-1 gate, i.e. no render reference "
        "(blind echo floor, current onset window)",
    )
    args = parser.parse_args(argv)
    global ECHO_DELAY_RANGE_S, USE_REFERENCE
    if args.echo_delay_range is not None:
        lo, hi = sorted(args.echo_delay_range)
        ECHO_DELAY_RANGE_S = (lo / 1000.0, hi / 1000.0)
    else:
        ECHO_DELAY_RANGE_S = (args.echo_delay_ms / 1000.0, args.echo_delay_ms / 1000.0)
    USE_REFERENCE = not args.baseline
    if args.reference_margin is not None:
        import backend.barge_in.controller as _ctl

        _ctl.REFERENCE_MARGIN = args.reference_margin

    t0 = time.perf_counter()
    agent_pcm = synthesize_agent_pcm(force=args.force_tts)
    print(f"agent audio: {len(agent_pcm) / SR:.1f} s")
    videos: list[Path] = []
    for directory in CLIP_SEARCH_DIRS:
        if directory.is_dir():
            videos.extend(sorted(directory.glob("*.mp4")))
    if not videos:
        raise RuntimeError(
            "No external talking-head .mp4 clips found under benchmarks/fixtures/clips/ "
            "(external evaluation clips are not bundled in the repository)."
        )
    rng = random.Random(args.seed)
    per_video = 2 if args.quick else CLIPS_PER_VIDEO
    max_seconds = 60.0 if args.quick else None
    clips = [clip for path in videos for clip in find_clips(path, per_video, rng, max_seconds)]
    if not clips:
        raise RuntimeError("no usable interruption onsets found")
    print(f"clips: {len(clips)} from {len(videos)} videos")
    for clip in clips:
        print(f"  {clip.video} @ {clip.source_s:.2f}s onset {clip.onset_s:.2f}s")

    evaluator = Evaluator(agent_pcm, clips, args.control_seconds if not args.quick else 30.0)
    payload = evaluator.run(args.seed, tuple(args.face_modes))
    payload.update(
        {
            "label": args.label,
            "seed": args.seed,
            "agent_audio_s": round(len(agent_pcm) / SR, 1),
            "clips": [
                {"video": c.video, "source_s": round(c.source_s, 2), "onset_s": round(c.onset_s, 2)}
                for c in clips
            ],
            "echo_levels": ECHO_LEVELS,
            "user_levels": USER_LEVELS,
            "notes": [
                "Face features are not run from video; the 'active' mode uses a synthetic "
                "mouth_state='actively_speaking' FaceStateEvent while the user speaks and "
                "'mouth_closed' before onset. 'absent' is the audio-only path.",
                "Each control/trial is preceded by 2 s of unmeasured mid-reply audio so the "
                "echo floor is warm, as it is when a user interrupts an ongoing answer. The "
                "controller runs with grace_period_ms=0 so the 250 ms reply-start grace "
                "(session) does not mask detector latency.",
                "Echo is the reply as the client plays it: delayed "
                f"{ECHO_DELAY_RANGE_S[0] * 1000:.0f}-{ECHO_DELAY_RANGE_S[1] * 1000:.0f} ms, "
                "low-passed (~4 kHz), with a ~150 ms exponential room tail, scaled to the echo "
                "level; room noise is ~-60 dBFS Gaussian. User speech is added at native level "
                "or -6 dB.",
                "The controller is fed the same render reference the session sends: the "
                "EchoReferenceTracker correlates the reply's 10 ms envelope with the mic RMS to "
                "recover the speaker -> mic delay (search 20-350 ms), then reports the loudest "
                "reply level within +/-40 ms of `arrival - delay`; until the delay is trusted "
                "it falls back to the loudest level of the last 300 ms. The first 300 ms of "
                "playback are blocked while no echo can be in the mic.",
                "Baseline runs pass no reference and reproduce the pre-change blind echo-floor "
                "gate on the same audio.",
            ],
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_table(payload)
    print(f"\nwrote {args.out} ({payload['elapsed_s']} s, {payload['frames']} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
