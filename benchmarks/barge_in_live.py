"""Live barge-in benchmark: interrupt long LFM3-VL replies with real speech and face video.

Runs the real session pipeline in-process (VAD, Smart Turn, Parakeet, LFM3-VL, Kokoro, face
features, barge-in controller) and plays the browser's part:

- Playback: the 24 kHz reply is played in real time from a growing buffer like
  `frontend/worklets/playback-processor.js`, and `playback_ack` messages report the played
  position the way the worklet does. A stage-1 `barge_in` message flushes the buffer, as
  `handleServerBargeIn` does.
- Microphone: 16 kHz PCM16 in 32 ms frames on the wall clock. With `--echo-db` the reply that is
  currently playing leaks back into the mic through a speaker -> room -> mic path: delayed
  `--echo-delay-ms` (default 120 ms), low-passed (~4 kHz), with a ~150 ms exponential room tail,
  and scaled to that level, plus ~-60 dBFS room noise. Without `--echo-db` the mic only hears the
  candidate (headphones, not a target but kept as a control).
- Camera: a talking-head clip at ~4.5 fps, 384x384, frozen while the candidate listens and
  advancing with the interrupting speech, so the mouth gate sees real lip motion.

The test widens the reply-length limits (it appends a long-answer instruction to whatever system
prompt is configured and raises `max_tokens`) so every answer is a long, multi-sentence
explanation; everything else is the shipped configuration. Each trial asks
a question as a text turn, waits until a random point 1.5-15 s into playback (most of that
range is after the server has finished sending the reply), and then plays a real interruption
(2.4 s of speech cut from the clip after a pause). Control trials let the full reply play to
measure false barge-ins from echo alone.

Per interruption:
- `stop_ms`: sustained speech onset (first 10 ms window that starts >=200 ms of mostly
  speech above -35 dBFS) sent -> stage-1 `barge_in` received. The client flushes playback on
  that message (2.5 ms ramp), so this is speech onset -> agent silent.
- `after_send`: the interruption landed after the server had sent the whole reply (only the
  client was still playing it).
- `server_cutoff_ms`: the server's own onset -> cancellation time.
- `leaked_ms`: interrupted-epoch audio received after the barge-in (must be 0).
- `heard_ms` and the truncated reply text the agent keeps in its history.
- The follow-up: the transcript of the interruption and the agent's TTFAB answering it.

Usage:
    .venv\\Scripts\\python.exe -m benchmarks.barge_in_live --trials 6 --controls 3
    .venv\\Scripts\\python.exe -m benchmarks.barge_in_live --echo-db -12 --trials 6 --controls 3
    .venv\\Scripts\\python.exe -m benchmarks.barge_in_live --echo-db -20 --echo-delay-ms 120
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np

import backend.gpu  # noqa: F401  (preloads CUDA/cuDNN DLLs before any ORT session)
from backend.config import load_config
from backend.core.session import MSG_AUDIO_OUT, SessionOrchestrator
from backend.inference import warm_pipeline
from benchmarks.barge_in_offline import room_kernel
from benchmarks.replay import (
    FRAME_S,
    FRAME_SAMPLES,
    SR,
    VIDEO_EVERY,
    MediaSource,
    audio_packet,
    compute_stats,
    load_video_source,
    source_speech_mask,
    video_packet,
)

RESULTS_DIR = _REPO_ROOT / "benchmarks" / "results"
CLIP_SEARCH_DIRS = (
    _REPO_ROOT / "benchmarks" / "fixtures" / "clips",
    _REPO_ROOT / "benchmarks" / "fixtures" / "youtube",
)


def _default_clip() -> Path | None:
    for directory in CLIP_SEARCH_DIRS:
        if directory.is_dir():
            matches = sorted(directory.glob("*.mp4"))
            if matches:
                return matches[0]
    return None

OUT_SR = 24000
OUT_PER_TICK = int(OUT_SR * FRAME_S)

INTERRUPT_LEAD_S = 0.25  # clip starts this long before the speech onset
INTERRUPT_SPEECH_S = 2.4
INTERRUPT_MIN_PAUSE_S = 0.4
INTERRUPT_MAX_AT_S = 15.0
TRIAL_TIMEOUT_S = 90.0

LONG_REPLY_INSTRUCTION = (
    "For this conversation, answer every question in six to eight full spoken sentences, "
    "without lists or markdown."
)
LONG_MAX_TOKENS = 320

PROMPTS = [
    "Before we start, can you explain in detail how a hash map handles collisions and resizing?",
    "Walk me through, step by step, how you would design a URL shortener.",
    "Explain thoroughly how TCP congestion control works.",
    "Tell me in detail how garbage collection works in modern language runtimes.",
    "Describe in depth how you would scale a chat application to millions of users.",
    "Explain the difference between processes and threads in depth.",
    "How does a database index work internally? Please be thorough.",
    "Explain step by step how HTTPS sets up a secure connection.",
    "Explain in detail how a load balancer decides where to send traffic.",
    "Walk me through how a CPU cache works and why it matters for performance.",
]


@dataclass(slots=True)
class InterruptClip:
    pcm: np.ndarray  # int16 at 16 kHz
    onset_sample: int  # first speech sample inside `pcm`
    frames: list[tuple[float, bytes]]  # (seconds from clip start, JPEG)
    still: bytes  # listening frame shown before the interruption
    source_s: float


def find_interrupt_clips(source: MediaSource, count: int, rng: random.Random) -> list[InterruptClip]:
    """Sustained speech onsets after a pause of at least 0.4 s, followed by mostly speech.

    The onset is the first 10 ms window that starts >=200 ms of >=80% speech, so a click or
    breath before the first word is not counted as the start of the interruption.
    """
    mask = source_speech_mask(source.pcm)  # 10 ms windows
    pause = int(INTERRUPT_MIN_PAUSE_S * 100)
    speech = int(INTERRUPT_SPEECH_S * 100)
    onsets: list[int] = []
    i = pause
    while i < mask.size - speech:
        if (
            mask[i]
            and not mask[i - pause: i].any()
            and mask[i: i + 20].mean() >= 0.8
            and mask[i: i + speech].mean() >= 0.7
        ):
            onsets.append(i)
            i += speech + pause
        else:
            i += 1
    if not onsets:
        raise RuntimeError("no usable speech onsets in the interrupt clip source")
    rng.shuffle(onsets)
    clips: list[InterruptClip] = []
    for k in range(count):
        onset_s = onsets[k % len(onsets)] / 100.0
        start_s = max(0.0, onset_s - INTERRUPT_LEAD_S)
        end_s = onset_s + INTERRUPT_SPEECH_S
        pcm = source.pcm[int(start_s * SR): int(end_s * SR)].copy()
        frames = [(t - start_s, jpeg) for t, jpeg in source.frames if start_s <= t < end_s]
        before = [jpeg for t, jpeg in source.frames if t < start_s]
        still = before[-1] if before else (frames[0][1] if frames else source.frames[0][1])
        clips.append(
            InterruptClip(
                pcm=pcm,
                onset_sample=int((onset_s - start_s) * SR),
                frames=frames,
                still=still,
                source_s=onset_s,
            )
        )
    return clips


class StreamResampler:
    """Linear 24 kHz -> 16 kHz resampler that carries its phase across ticks."""

    def __init__(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._pos = 0.0

    def process(self, pcm24: np.ndarray) -> np.ndarray:
        if pcm24.size:
            self._buf = np.concatenate([self._buf, pcm24.astype(np.float32)])
        out: list[float] = []
        limit = self._buf.size - 1
        while self._pos <= limit:
            i = int(self._pos)
            frac = self._pos - i
            out.append(float(self._buf[i] * (1.0 - frac) + self._buf[i + 1] * frac))
            self._pos += 1.5
        drop = int(self._pos)
        if drop:
            self._buf = self._buf[drop:]
            self._pos -= drop
        return np.asarray(out, dtype=np.float32)


class SpeakerEchoPath:
    """What the loudspeaker sends back into the mic: the client's actual played samples.

    Same low-passed, ~150 ms room response as the offline evaluator, scaled to the requested
    echo level, so an offline number and a live run mean the same thing.
    """

    def __init__(self, gain_db: float, delay_ms: float, seed: int = 1234) -> None:
        self.gain = 10.0 ** (gain_db / 20.0)
        self.kernel = room_kernel(SR, seed)
        self.delay = max(0, int(round(delay_ms / 1000.0 * SR)))
        self._delay_buf = np.zeros(self.delay, dtype=np.float32)
        self._fir_state = np.zeros(self.kernel.size - 1, dtype=np.float32)
        self._resampler = StreamResampler()

    def process(self, played24: np.ndarray) -> np.ndarray:
        x = self._resampler.process(played24)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        if self.delay:
            x = np.concatenate([self._delay_buf, x])
            self._delay_buf = x[-self.delay :].copy()
        ext = np.concatenate([self._fir_state, x])
        y = np.convolve(ext, self.kernel)
        y = y[self.kernel.size - 1 : self.kernel.size - 1 + x.size]
        self._fir_state = ext[-(self.kernel.size - 1) :].copy()
        return self.gain * y


class ClientSim:
    """Browser playback + transcript state driven by the session's send callbacks."""

    def __init__(self) -> None:
        self.active_epoch = 0
        self.ring = np.zeros(0, dtype=np.float32)  # unplayed 24 kHz samples (float)
        self.played_samples = 0  # of the active epoch
        self.stream_ended = False
        self.agent_state = "IDLE"
        self.events: list[tuple[float, dict[str, Any]]] = []
        self.audio_epochs_started: dict[int, float] = {}
        self.audio_after_barge: dict[int, float] = {}  # interrupted epoch -> ms received late
        self.barged_epochs: set[int] = set()
        self.ttfab_by_epoch: dict[int, float] = {}
        self.user_final_by_epoch: dict[int, str] = {}
        self.reply_by_epoch: dict[int, str] = {}
        self.interrupted_text: dict[int, str] = {}
        self.received_ms_by_epoch: dict[int, float] = {}

    # Session callbacks -------------------------------------------------------------------
    async def on_json(self, msg: dict[str, Any]) -> None:
        now = time.perf_counter()
        kind = msg.get("type")
        if kind in ("barge_in", "epoch_sync", "stream_end", "agent_state", "telemetry", "transcript"):
            self.events.append((now, msg))
        if kind == "epoch_sync":
            self._adopt(int(msg["epoch"]))
        elif kind == "barge_in" and int(msg.get("stage", 1)) == 1:
            previous = msg.get("previous_epoch")
            if previous is not None:
                self.barged_epochs.add(int(previous))
            # handleServerBargeIn: adopt the new epoch and flush buffered playback
            self.active_epoch = int(msg["epoch"])
            self._flush()
        elif kind == "stream_end":
            if int(msg.get("epoch", -1)) == self.active_epoch:
                self.stream_ended = True
        elif kind == "agent_state":
            self.agent_state = str(msg.get("state", "IDLE"))
        elif kind == "telemetry" and "ttfab_ms" in msg:
            # Turn telemetry follows the turn's epoch_sync, so it belongs to the active epoch.
            self.ttfab_by_epoch[int(msg.get("epoch", self.active_epoch))] = float(msg["ttfab_ms"])
        elif kind == "transcript":
            epoch = int(msg.get("epoch", -1))
            if msg.get("role") == "user":
                self.user_final_by_epoch[epoch] = str(msg.get("text", ""))
            elif msg.get("role") == "assistant":
                if msg.get("interrupted"):
                    self.interrupted_text[epoch] = str(msg.get("text", ""))
                elif msg.get("is_delta"):
                    self.reply_by_epoch[epoch] = self.reply_by_epoch.get(epoch, "") + str(msg.get("text", ""))

    async def on_binary(self, payload: bytes) -> None:
        if not payload or payload[0] != MSG_AUDIO_OUT or len(payload) < 13:
            return
        epoch = int.from_bytes(payload[1:5], "little")
        pcm = np.frombuffer(payload[13:], dtype="<i2").astype(np.float32) / 32768.0
        dur_ms = pcm.size / OUT_SR * 1000.0
        self.received_ms_by_epoch[epoch] = self.received_ms_by_epoch.get(epoch, 0.0) + dur_ms
        if epoch in self.barged_epochs:
            self.audio_after_barge[epoch] = self.audio_after_barge.get(epoch, 0.0) + dur_ms
        if epoch != self.active_epoch:
            return  # the worklet drops zombie chunks
        self.audio_epochs_started.setdefault(epoch, time.perf_counter())
        self.ring = np.concatenate([self.ring, pcm])

    # Playback --------------------------------------------------------------------------
    def _adopt(self, epoch: int) -> None:
        if epoch != self.active_epoch:
            self.active_epoch = epoch
            self._flush()

    def _flush(self) -> None:
        self.ring = np.zeros(0, dtype=np.float32)
        self.played_samples = 0
        self.stream_ended = False

    def play_tick(self) -> np.ndarray:
        """Play one 32 ms frame; returns the 24 kHz samples that reached the speaker."""
        n = min(OUT_PER_TICK, self.ring.size)
        out = self.ring[:n]
        self.ring = self.ring[n:]
        self.played_samples += n
        return out

    @property
    def played_ms(self) -> float:
        return self.played_samples / OUT_SR * 1000.0

    @property
    def playing(self) -> bool:
        return self.ring.size > 0

    def first_event_after(self, t0: float, kind: str, **match: Any) -> tuple[float, dict[str, Any]] | None:
        for t, msg in self.events:
            if t >= t0 and msg.get("type") == kind and all(msg.get(k) == v for k, v in match.items()):
                return t, msg
        return None


@dataclass(slots=True)
class Trial:
    index: int
    kind: str  # "interrupt" | "control"
    prompt: str
    epoch: int | None = None
    target_ms: float | None = None
    reply_audio_ms: float | None = None
    played_at_interrupt_ms: float | None = None
    stop_ms: float | None = None
    server_cutoff_ms: float | None = None
    barge_played_ms: float | None = None
    leaked_ms: float = 0.0
    false_barge_ins: int = 0
    missed: bool = False
    after_send: bool | None = None
    heard_text: str = ""
    full_reply: str = ""
    followup_user: str = ""
    followup_reply: str = ""
    followup_ttfab_ms: float | None = None
    clip_source_s: float | None = None
    notes: list[str] = field(default_factory=list)


class Harness:
    def __init__(
        self,
        config: Any,
        clips: list[InterruptClip],
        echo_db: float | None,
        echo_delay_ms: float,
        rng: random.Random,
    ) -> None:
        self.client = ClientSim()
        self.session = SessionOrchestrator(
            config=config, send_json=self.client.on_json, send_binary=self.client.on_binary
        )
        self.echo = SpeakerEchoPath(echo_db, echo_delay_ms) if echo_db is not None else None
        self.noise_rng = np.random.default_rng(1000 + rng.randrange(1 << 20))
        self.rng = rng
        self.still: bytes = clips[0].still
        self.clip: InterruptClip | None = None
        self.clip_pos = 0
        self.onset_sent_at: float | None = None
        self.stop = False
        self.tick = 0

    async def pump(self) -> None:
        """Mic, camera and playback clock: one 32 ms frame per tick on the wall clock."""
        t_next = time.perf_counter()
        session = self.session
        client = self.client
        while not self.stop:
            delay = t_next - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            t_next += FRAME_S
            self.tick += 1

            mic = self.noise_rng.standard_normal(FRAME_SAMPLES).astype(np.float32) * 0.001
            played = client.play_tick()
            if self.echo is not None and played.size:
                echo = self.echo.process(played)
                mic[: min(echo.size, FRAME_SAMPLES)] += echo[:FRAME_SAMPLES]
            if client.played_samples:
                await session.handle_json_message(
                    {"type": "playback_ack", "epoch": client.active_epoch, "played_ms": client.played_ms}
                )

            frame_jpeg = self.still
            clip = self.clip
            if clip is not None:
                start = self.clip_pos
                chunk = clip.pcm[start: start + FRAME_SAMPLES].astype(np.float32) / 32768.0
                mic[: chunk.size] += chunk
                if self.onset_sent_at is None and start + FRAME_SAMPLES > clip.onset_sample:
                    self.onset_sent_at = time.perf_counter()
                clip_t = start / SR
                current = [jpeg for t, jpeg in clip.frames if t <= clip_t]
                if current:
                    frame_jpeg = current[-1]
                self.clip_pos += FRAME_SAMPLES
                if self.clip_pos >= clip.pcm.size:
                    self.still = frame_jpeg
                    self.clip = None

            if self.tick % VIDEO_EVERY == 0:
                await session.handle_binary_packet(video_packet(frame_jpeg, session.epoch_counter.current))
            pcm16 = (np.clip(mic, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            await session.handle_binary_packet(audio_packet(pcm16, session.epoch_counter.current))

    async def _wait(self, predicate, timeout: float) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            if predicate():
                return True
            await asyncio.sleep(0.01)
        return False

    async def wait_quiet(self) -> None:
        """Agent idle and nothing left to play (the real end of the agent's speech)."""
        client = self.client
        await self._wait(
            lambda: client.agent_state == "IDLE" and not client.playing and self.clip is None,
            TRIAL_TIMEOUT_S,
        )
        await asyncio.sleep(0.8)

    def _barge_ins_between(self, t0: float, t1: float) -> list[tuple[float, dict[str, Any]]]:
        return [
            (t, m)
            for t, m in self.client.events
            if t0 <= t <= t1 and m.get("type") == "barge_in" and int(m.get("stage", 1)) == 1
        ]

    async def run_trial(self, trial: Trial, clip: InterruptClip | None) -> None:
        client = self.client
        await self.wait_quiet()
        t_ask = time.perf_counter()
        epoch = await self.session.handle_text_turn(trial.prompt)
        trial.epoch = epoch
        if not await self._wait(lambda: client.played_samples > 0 and client.active_epoch == epoch, 20.0):
            trial.notes.append("reply audio never started")
            return

        if clip is None:
            await self._wait(
                lambda: client.agent_state == "IDLE" and not client.playing and client.active_epoch == epoch,
                TRIAL_TIMEOUT_S,
            )
            t_end = time.perf_counter()
            trial.reply_audio_ms = round(client.received_ms_by_epoch.get(epoch, 0.0), 0)
            trial.false_barge_ins = len(self._barge_ins_between(t_ask, t_end))
            trial.full_reply = client.reply_by_epoch.get(epoch, "").strip()
            return

        trial.target_ms = round(self.rng.uniform(1500.0, INTERRUPT_MAX_AT_S * 1000.0), 0)
        reached = await self._wait(
            lambda: client.active_epoch != epoch
            or client.played_ms >= trial.target_ms
            or (client.stream_ended and not client.playing),
            TRIAL_TIMEOUT_S,
        )
        if client.active_epoch != epoch:
            trial.false_barge_ins = len(self._barge_ins_between(t_ask, time.perf_counter()))
            trial.notes.append("reply interrupted before the planned interruption")
            return
        if not reached or not client.playing:
            trial.notes.append(f"reply ended before {trial.target_ms:.0f} ms of playback")
        trial.played_at_interrupt_ms = round(client.played_ms, 0)
        trial.false_barge_ins = len(self._barge_ins_between(t_ask, time.perf_counter()))
        trial.clip_source_s = round(clip.source_s, 2)

        self.onset_sent_at = None
        self.clip_pos = 0
        self.clip = clip
        await self._wait(lambda: self.onset_sent_at is not None, 5.0)
        onset = self.onset_sent_at or time.perf_counter()
        got = await self._wait(lambda: epoch in client.barged_epochs, INTERRUPT_SPEECH_S + 3.0)
        if not got:
            trial.missed = True
            trial.notes.append("no barge-in while the candidate spoke over the reply")
        else:
            hit = client.first_event_after(t_ask, "barge_in", previous_epoch=epoch, stage=1)
            if hit is not None:
                t_barge, msg = hit
                trial.stop_ms = round((t_barge - onset) * 1000.0, 1)
                trial.server_cutoff_ms = msg.get("cutoff_latency_ms")
                trial.barge_played_ms = msg.get("played_ms")
                trial.after_send = client.first_event_after(t_ask, "stream_end", epoch=epoch) is not None
        trial.reply_audio_ms = round(client.received_ms_by_epoch.get(epoch, 0.0), 0)
        trial.full_reply = client.reply_by_epoch.get(epoch, "").strip()

        # Follow-up: the interruption is transcribed and answered as the next turn.
        await self._wait(lambda: self.clip is None, 10.0)
        follow_epoch: list[int] = []

        def follow_started() -> bool:
            later = [e for e in client.audio_epochs_started if e > epoch]
            if later:
                follow_epoch.append(min(later))
                return True
            return False

        if await self._wait(follow_started, 20.0):
            fe = follow_epoch[0]
            await self._wait(lambda: fe in client.ttfab_by_epoch, 10.0)
            trial.followup_ttfab_ms = client.ttfab_by_epoch.get(fe)
            trial.followup_user = client.user_final_by_epoch.get(fe, "")
            await self._wait(
                lambda: client.agent_state == "IDLE" and not client.playing, TRIAL_TIMEOUT_S
            )
            trial.followup_reply = client.reply_by_epoch.get(fe, "").strip()
        else:
            trial.notes.append("no follow-up reply to the interruption")
        trial.leaked_ms = round(client.audio_after_barge.get(epoch, 0.0), 1)
        trial.heard_text = client.interrupted_text.get(epoch, "")


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    config = load_config()
    # Append instead of replacing: the wording of the configured system prompt belongs to
    # another change, this benchmark only needs long answers.
    config.context.system_prompt = (
        f"{config.context.system_prompt.rstrip()} {LONG_REPLY_INSTRUCTION}"
    )
    config.llm.max_tokens = LONG_MAX_TOKENS

    source = load_video_source(Path(args.clip), args.clip_seconds)
    clips = find_interrupt_clips(source, args.trials, rng)
    echo_label = (
        "off"
        if args.echo_db is None
        else f"{args.echo_db} dB @ {args.echo_delay_ms:.0f} ms"
    )
    print(
        f"[BARGE] clip={args.clip} onsets={len(clips)} echo={echo_label} "
        f"trials={args.trials} controls={args.controls}"
    )

    t_warm = time.perf_counter()
    await warm_pipeline(config)
    harness = Harness(config, clips, args.echo_db, args.echo_delay_ms, rng)
    await harness.session.start()
    pump = asyncio.create_task(harness.pump())
    # The session opens with a greeting; let it play out like a candidate would.
    await harness.wait_quiet()
    print(f"[BARGE] warmup + greeting {time.perf_counter() - t_warm:.1f}s (excluded)")

    kinds = ["interrupt"] * args.trials + ["control"] * args.controls
    rng.shuffle(kinds)
    trials: list[Trial] = []
    clip_iter = iter(clips)
    try:
        for i, kind in enumerate(kinds):
            trial = Trial(index=i, kind=kind, prompt=PROMPTS[i % len(PROMPTS)])
            clip = next(clip_iter) if kind == "interrupt" else None
            await harness.run_trial(trial, clip)
            trials.append(trial)
            print(
                f"[BARGE] #{i} {kind:9s} epoch={trial.epoch} reply={trial.reply_audio_ms} ms "
                f"at={trial.played_at_interrupt_ms} stop={trial.stop_ms} server={trial.server_cutoff_ms} "
                f"leak={trial.leaked_ms} false={trial.false_barge_ins} after_send={trial.after_send} "
                f"missed={int(trial.missed)} follow_ttfab={trial.followup_ttfab_ms} {trial.notes}\n"
                f"         heard={trial.heard_text[-90:]!r}\n"
                f"         follow_user={trial.followup_user[:90]!r} -> {trial.followup_reply[:90]!r}"
            )
    finally:
        harness.stop = True
        await pump
        await harness.session.close()

    inter = [t for t in trials if t.kind == "interrupt"]
    stops = [t.stop_ms for t in inter if t.stop_ms is not None]
    server = [float(t.server_cutoff_ms) for t in inter if t.server_cutoff_ms is not None]
    follow = [t.followup_ttfab_ms for t in inter if t.followup_ttfab_ms is not None]
    controls = [t for t in trials if t.kind == "control"]
    return {
        "name": args.name,
        "clip": str(args.clip),
        "echo_db": args.echo_db,
        "reply_limits": {"max_tokens": LONG_MAX_TOKENS, "prompt_suffix": LONG_REPLY_INSTRUCTION},
        "echo_delay_ms": args.echo_delay_ms if args.echo_db is not None else None,
        "interruptions": len(inter),
        "detected": len(stops),
        "missed": sum(t.missed for t in inter),
        "stop_ms": compute_stats(stops),
        "stop_under_150ms_pct": round(100.0 * sum(s < 150.0 for s in stops) / max(1, len(stops)), 1),
        "server_cutoff_ms": compute_stats(server),
        "leaked_audio_ms_total": round(sum(t.leaked_ms for t in inter), 1),
        "false_barge_ins": sum(t.false_barge_ins for t in trials),
        "control_trials": len(controls),
        "control_reply_audio_ms": compute_stats([t.reply_audio_ms for t in controls if t.reply_audio_ms]),
        "after_send": sum(bool(t.after_send) for t in inter),
        "followup_ttfab_ms": compute_stats(follow),
        "definitions": {
            "stop_ms": "first interrupting speech frame sent -> stage-1 barge_in received; the client "
            "flushes playback on that message",
            "server_cutoff_ms": "server-reported acoustic onset -> reply cancelled",
            "leaked_ms": "interrupted-epoch audio received after its barge-in",
            "after_send": "interruptions that landed after the server had sent the whole reply",
        },
        "trials": [asdict(t) for t in trials],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default_clip = _default_clip()
    parser.add_argument(
        "--clip",
        default=str(default_clip) if default_clip is not None else "",
        help="path to an external talking-head video clip (.mp4) used for interruptions",
    )
    parser.add_argument("--clip-seconds", type=float, default=240.0)
    parser.add_argument("--trials", type=int, default=6, help="interrupted replies")
    parser.add_argument("--controls", type=int, default=2, help="replies played to the end")
    parser.add_argument("--echo-db", type=float, default=None, help="speaker echo level in the mic (dB)")
    parser.add_argument(
        "--echo-delay-ms",
        type=float,
        default=120.0,
        help="speaker -> mic delay of the played reply (default 120 ms)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--name", default=None)
    args = parser.parse_args(argv)
    if not args.clip or not Path(args.clip).is_file():
        print(
            "[BARGE] No external talking-head video clip found. Pass --clip <path/to/video.mp4> "
            "(external clips are not bundled in the repository).",
            file=sys.stderr,
        )
        return 1
    args.name = args.name or ("headphones" if args.echo_db is None else f"echo{int(args.echo_db)}db")

    summary = asyncio.run(main_async(args))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"barge_in_live_{args.name}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    s = summary["stop_ms"]
    print(
        f"\n[BARGE] detected {summary['detected']}/{summary['interruptions']} "
        f"stop p50={s.get('p50')} p90={s.get('p90')} max={s.get('max')} ms "
        f"<150ms={summary['stop_under_150ms_pct']}% server_cutoff p50={summary['server_cutoff_ms'].get('p50')} ms "
        f"leaked={summary['leaked_audio_ms_total']} ms false={summary['false_barge_ins']} "
        f"after_send={summary['after_send']} follow-up ttfab p50={summary['followup_ttfab_ms'].get('p50')} ms"
    )
    print(f"[BARGE] saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
