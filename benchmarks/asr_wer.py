"""Word-error-rate and commit-latency evaluation of the live ASR path.

Test items come from external talking-head video clips with English WebVTT subtitles
(placed under `benchmarks/fixtures/clips/`, `benchmarks/fixtures/asr/`, or
`benchmarks/fixtures/youtube/`; external media is not bundled in the repository). Each item is cut
at Silero VAD pauses so the reference words and the audio match exactly, and the cut mirrors a real
turn boundary: the live session only ever finalises after a pause. `--save-test-set`/`--test-set`
keep the item list fixed while comparing checkpoints.

Every item is then replayed through the production `StreamingASREngine` in 32 ms frames with
the same state machine `SessionOrchestrator.handle_audio_frame` uses:

- speech frames are buffered for ASR;
- at 64 ms of silence the session starts a speculative decode (`transcribe_extent`);
- when speech resumes after `asr.segment_pause_ms` of silence and that decode has finished,
  its transcript is frozen with `commit_prefix`, so the end-of-turn decode only covers the
  tail (`asr.py` module docstring).

The decode that produces the final transcript is timed. That is the decode whose result the
session awaits at commit, after starting it `speculation.start_silence_ms` (64 ms) before the
earliest commit; it must comfortably beat the 224 ms fast-commit silence.

Partial live-caption decodes are not simulated: they never change the final transcript, they
only add GPU work that the session already serialises behind `_decode_lock`.

Usage (the GPU is shared, so always hold the lock):

    flock .scratch/gpu.lock .venv/Scripts/python.exe -m benchmarks.asr_wer
    flock .scratch/gpu.lock .venv/Scripts/python.exe -m benchmarks.asr_wer \
        --models v3 --configs seg160,noseg,seg160+overlap600 --json benchmarks/results/asr_wer.json

`--concat N` replaces each item with N consecutive items joined into one 30-45 s utterance, the
long-monologue check for the bounded-prefix decode (`asr.max_segment_s`); compare it against
the same command on the previous engine.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import backend.gpu  # noqa: F401  (preloads CUDA/cuDNN DLLs before any ORT session)
from backend.audio.asr import StreamingASREngine
from backend.audio.vad import VoiceActivityDetector
from backend.config import REPO_ROOT, VADConfig

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
FRAME_MS = FRAME_SAMPLES * 1000.0 / SAMPLE_RATE
START_SILENCE_MS = 64.0
TAIL_SILENCE_S = 0.32  # enough trailing silence for the 224 ms fast-commit path to run

FIXTURE_DIRS = ("benchmarks/fixtures/clips", "benchmarks/fixtures/youtube", "benchmarks/fixtures/asr")
CACHE_DIR = REPO_ROOT / ".scratch" / "asr_vad_cache"

# checkpoint key -> local onnx-asr directory (same layout as scripts/download_models.py)
MODELS = {
    "v3": "models/asr/parakeet-tdt-0.6b-v3-onnx",
    "v2": "models/asr/parakeet-tdt-0.6b-v2-onnx",
    "canary": "models/asr/canary-1b-v2-onnx",
}

# name -> (segment_pause_ms, overlap_s); None disables mid-utterance prefix commits
CONFIGS = {
    "seg160": (160.0, 0.0),
    "seg320": (320.0, 0.0),
    "seg480": (480.0, 0.0),
    "noseg": (None, 0.0),
    "seg160+overlap600": (160.0, 0.6),
}

DEFAULT_MODELS = "v2,v3"  # v2 is the shipped default; v3 is the previous checkpoint

_CUE = re.compile(r"(\d\d):(\d\d):(\d\d)\.(\d\d\d) --> (\d\d):(\d\d):(\d\d)\.(\d\d\d)")
_TOKEN = re.compile(r"<(\d\d:\d\d:\d\d\.\d\d\d)>|<[^>]*>|([^\s<]+)")
_INLINE_TS = re.compile(r"<\d\d:\d\d:\d\d\.\d\d\d>")
_BRACKETED = re.compile(r"[\[\]{}]")
_ANNOTATION = re.compile(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}")
_NON_WORD = re.compile(r"[^a-z0-9]+")


# --------------------------------------------------------------------------- subtitles


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float
    end: float


def _seconds(stamp: str) -> float:
    hours, minutes, seconds = stamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def subtitle_path(clip: Path) -> Path | None:
    """The VTT next to a media file (yt-dlp writes `<id>.en.vtt` or `<id>.vtt`)."""
    for candidate in (clip.with_suffix(".en.vtt"), clip.with_suffix(".vtt")):
        if candidate.is_file():
            return candidate
    return None


def parse_subtitles(path: Path) -> list[Word]:
    """Flatten a VTT into timed words.

    Word-timed auto-captions carry one timestamp per word inside each cue; every cue repeats the
    previous display line as plain text, so only lines with an inline timestamp are new words.
    Manual captions have no word timing, so their words are spread evenly over the cue.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    word_timed = any(_INLINE_TS.search(line) for line in text.splitlines())

    cues: list[tuple[float, float, list[str]]] = []
    current: tuple[float, float, list[str]] | None = None
    for line in text.splitlines():
        match = _CUE.search(line)
        if match:
            if current is not None:
                cues.append(current)
            g = match.groups()
            start = int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2]) + int(g[3]) / 1000.0
            end = int(g[4]) * 3600 + int(g[5]) * 60 + int(g[6]) + int(g[7]) / 1000.0
            current = (start, end, [])
            continue
        if current is None:
            continue
        if line == "":
            cues.append(current)
            current = None
            continue
        current[2].append(line)
    if current is not None:
        cues.append(current)

    words: list[Word] = []
    for start, end, lines in cues:
        timed: list[tuple[str, float]] = []
        for line in lines:
            if word_timed and not _INLINE_TS.search(line):
                continue
            stamp = start
            for token in _TOKEN.finditer(line):
                if token.group(1):
                    stamp = _seconds(token.group(1))
                elif token.group(2):
                    word = html.unescape(token.group(2))
                    if re.search(r"[A-Za-z0-9]", word):
                        timed.append((word, stamp))
        if not timed:
            continue
        count = len(timed)
        if word_timed:
            starts = [stamp for _, stamp in timed]
        else:
            starts = [start + (end - start) * index / count for index in range(count)]
        for index, (word, _) in enumerate(timed):
            word_end = starts[index + 1] if index + 1 < count else max(end, starts[index])
            words.append(Word(word, starts[index], word_end))
    return words


# --------------------------------------------------------------------------- audio


def load_audio(path: Path) -> np.ndarray:
    """Decode any ffmpeg-readable file to mono float32 at 16 kHz."""
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)


def _speech_flags(vad: VoiceActivityDetector, clip: Path, audio: np.ndarray) -> np.ndarray:
    """Silero speech flags per 32 ms frame, cached by source file identity."""
    stat = clip.stat()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{clip.stem}-{stat.st_mtime_ns}-{stat.st_size}.npy"
    if cache.is_file():
        return np.load(cache)
    frames = len(audio) // FRAME_SAMPLES
    flags = np.zeros(frames, dtype=bool)
    vad.reset_states()
    for index in range(frames):
        frame = audio[index * FRAME_SAMPLES : (index + 1) * FRAME_SAMPLES]
        flags[index] = vad.process_frame(frame).is_speech
    np.save(cache, flags)
    return flags


# --------------------------------------------------------------------------- test set


@dataclass(frozen=True, slots=True)
class Utterance:
    uid: str
    source: str
    start: float
    end: float
    text: str

    @property
    def seconds(self) -> float:
        return self.end - self.start


@dataclass(slots=True)
class _Phrase:
    start: float
    end: float
    words: list[Word]


def _pause_points(flags: np.ndarray, min_pause_s: float) -> list[float]:
    """Midpoints of non-speech runs that separate two speech regions."""
    points: list[float] = []
    run_start: int | None = None
    for index, is_speech in enumerate(flags):
        if not is_speech and run_start is None:
            run_start = index
        elif is_speech and run_start is not None:
            if (index - run_start) * FRAME_MS / 1000.0 >= min_pause_s and run_start > 0:
                points.append((run_start + index) / 2.0 * FRAME_MS / 1000.0)
            run_start = None
    return points


def _phrases(words: list[Word], cuts: list[float], duration: float) -> list[_Phrase]:
    bounds = [0.0, *cuts, duration]
    phrases: list[_Phrase] = []
    for index in range(len(bounds) - 1):
        start, end = bounds[index], bounds[index + 1]
        inside = [word for word in words if start <= word.start < end]
        if inside:
            phrases.append(_Phrase(start, end, inside))
    return phrases


def _group(phrases: list[_Phrase], *, min_s: float, max_s: float, target_s: float) -> tuple[float, float, str] | None:
    """Join consecutive pause-delimited phrases until an utterance reaches `target_s`."""
    group: list[_Phrase] = []
    for phrase in phrases:
        if group and phrase.end - group[0].start > max_s:
            break
        group.append(phrase)
        if group[-1].end - group[0].start >= target_s:
            break
    if not group:
        return None
    first, last = group[0], group[-1]
    start = max(first.start, first.words[0].start - 0.25)
    end = min(last.end, max(word.end for word in last.words) + 0.25)
    if not (min_s <= end - start <= max_s + 0.1):
        return None
    words = [word for phrase in group for word in phrase.words]
    if len(words) < 6 or len(words) / (end - start) < 1.0:
        return None
    if any(_BRACKETED.search(word.text) for word in words):
        return None
    return start, end, " ".join(word.text for word in words)


def build_test_set(
    clips: list[Path],
    vad: VoiceActivityDetector,
    *,
    per_clip: int,
    min_s: float = 3.0,
    max_s: float = 15.0,
) -> list[Utterance]:
    """Cut each clip at VAD pauses and keep evenly spread 3-15 s phrase groups."""
    items: list[Utterance] = []
    for clip in clips:
        subtitles = subtitle_path(clip)
        words = parse_subtitles(subtitles) if subtitles else []
        if not words:
            print(f"[skip] {clip.name}: no usable subtitles")
            continue
        audio = load_audio(clip)
        duration = len(audio) / SAMPLE_RATE
        flags = _speech_flags(vad, clip, audio)
        phrases = _phrases(words, _pause_points(flags, 0.20), duration)
        candidates: list[Utterance] = []
        for index in range(len(phrases)):
            span = _group(phrases[index:], min_s=min_s, max_s=max_s, target_s=7.0)
            if span is not None:
                start, end, text = span
                candidates.append(Utterance(f"{clip.stem}:{len(candidates)}", clip.name, start, end, text))
        # Prefer non-overlapping candidates spread over the whole clip.
        chosen: list[Utterance] = []
        last_end = -1.0
        for item in candidates:
            if item.start >= last_end + 0.2:
                chosen.append(item)
                last_end = item.end
        if len(chosen) > per_clip:
            step = (len(chosen) - 1) / (per_clip - 1)
            chosen = [chosen[round(index * step)] for index in range(per_clip)]
        print(f"[test set] {clip.name}: {len(chosen)} utterances from {len(candidates)} candidates")
        items.extend(chosen)
    return items


# --------------------------------------------------------------------------- replay


@dataclass(slots=True)
class _Spec:
    text: str
    extent: int
    ready_s: float
    ms: float


@dataclass(frozen=True, slots=True)
class TurnResult:
    text: str
    decode_ms: float
    total_decode_ms: float
    decodes: int
    commits: int


def replay_turn(
    engine: StreamingASREngine,
    vad: VoiceActivityDetector,
    audio: np.ndarray,
    *,
    segment_pause_ms: float | None,
) -> TurnResult:
    """Drive one utterance through the session's ASR state machine and time the final decode."""
    engine.reset()
    vad.reset_states()
    threshold = float("inf") if segment_pause_ms is None else segment_pause_ms
    pre_roll: deque[np.ndarray] = deque(maxlen=8)
    started = False
    silence_ms = 0.0
    silence_onset_s: float | None = None
    spec: _Spec | None = None
    last_spec: _Spec | None = None
    last_speech_samples = 0
    fed_samples = 0
    decodes: list[float] = []
    commits = 0

    frames = len(audio) // FRAME_SAMPLES
    for index in range(frames):
        frame = audio[index * FRAME_SAMPLES : (index + 1) * FRAME_SAMPLES]
        event = vad.process_frame(frame)
        now_s = index * FRAME_MS / 1000.0
        if event.is_speech:
            if not started:
                started = True
                for pre in pre_roll:
                    engine.accept_pcm16(pre)
                    fed_samples += pre.size
                pre_roll.clear()
            engine.accept_pcm16(frame)
            fed_samples += frame.size
            last_speech_samples = fed_samples
            # The session times pauses with its own clock from the first non-speech frame;
            # the VAD's counter resets on unconfirmed active frames mid-pause.
            pause_ms = (now_s - silence_onset_s) * 1000.0 if silence_onset_s is not None else 0.0
            if spec is not None and pause_ms >= threshold and spec.ready_s <= now_s:
                engine.commit_prefix(spec.text, spec.extent)
                commits += 1
            spec = None
            silence_onset_s = None
            silence_ms = 0.0
        else:
            if not started:
                pre_roll.append(frame)
                continue
            engine.accept_pcm16(frame)
            fed_samples += frame.size
            if silence_onset_s is None:
                silence_onset_s = now_s
            silence_ms = event.silence_duration_ms
            if spec is None and silence_ms >= START_SILENCE_MS:
                started_ns = time.perf_counter()
                text, extent = engine.transcribe_extent()
                elapsed_ms = (time.perf_counter() - started_ns) * 1000.0
                decodes.append(elapsed_ms)
                spec = _Spec(text, extent, now_s + elapsed_ms / 1000.0, elapsed_ms)
                last_spec = spec

    if last_spec is not None and last_spec.extent >= last_speech_samples:
        text, decode_ms = last_spec.text, last_spec.ms
    else:
        started_ns = time.perf_counter()
        text = engine.finalize()
        decode_ms = (time.perf_counter() - started_ns) * 1000.0
        decodes.append(decode_ms)
    engine.reset()
    return TurnResult(text, decode_ms, sum(decodes), len(decodes), commits)


def _stitch_overlap(prefix: str, tail: str) -> str:
    """Drop the words a re-decoded overlap repeats from the end of `prefix`."""
    prefix_words, tail_words = prefix.split(), tail.split()
    for count in range(min(len(prefix_words), len(tail_words)), 0, -1):
        if prefix_words[-count:] == tail_words[:count]:
            return " ".join(prefix_words + tail_words[count:])
    return f"{prefix} {tail}".strip()


def replay_turn_overlap(
    engine: StreamingASREngine,
    vad: VoiceActivityDetector,
    audio: np.ndarray,
    *,
    segment_pause_ms: float,
    overlap_s: float,
) -> TurnResult:
    """Segmentation variant that re-decodes `overlap_s` before the committed point.

    Kept in the benchmark only: the overlap window starts mid-word, and Parakeet TDT answers
    a mid-word start with repeated/hallucinated words, so this costs far more WER than it
    saves (v2/seg320: 3.9% -> 11.3% on the 49-item set).
    """
    vad.reset_states()
    overlap_samples = int(overlap_s * SAMPLE_RATE)
    pre_roll: deque[np.ndarray] = deque(maxlen=8)
    started = False
    buffer_start = 0
    fed_end = 0
    last_speech_end = 0
    committed = 0
    prefix = ""
    silence_ms = 0.0
    silence_onset_s: float | None = None
    spec: _Spec | None = None
    last_spec: _Spec | None = None
    decodes: list[float] = []
    commits = 0

    def decode(end: int) -> tuple[str, float]:
        window_start = max(buffer_start, committed - overlap_samples) if prefix else buffer_start
        started_ns = time.perf_counter()
        text = engine._decode(audio[window_start:end])
        elapsed_ms = (time.perf_counter() - started_ns) * 1000.0
        return (_stitch_overlap(prefix, text) if prefix else text), elapsed_ms

    frames = len(audio) // FRAME_SAMPLES
    for index in range(frames):
        frame = audio[index * FRAME_SAMPLES : (index + 1) * FRAME_SAMPLES]
        event = vad.process_frame(frame)
        now_s = index * FRAME_MS / 1000.0
        if event.is_speech:
            if not started:
                started = True
                buffer_start = max(0, index - len(pre_roll)) * FRAME_SAMPLES
                pre_roll.clear()
            fed_end = (index + 1) * FRAME_SAMPLES
            last_speech_end = fed_end
            pause_ms = (now_s - silence_onset_s) * 1000.0 if silence_onset_s is not None else 0.0
            if spec is not None and pause_ms >= segment_pause_ms and spec.ready_s <= now_s:
                committed, prefix = spec.extent, spec.text
                commits += 1
            spec = None
            silence_onset_s = None
            silence_ms = 0.0
        else:
            if not started:
                pre_roll.append(frame)
                continue
            fed_end = (index + 1) * FRAME_SAMPLES
            if silence_onset_s is None:
                silence_onset_s = now_s
            silence_ms = event.silence_duration_ms
            if spec is None and silence_ms >= START_SILENCE_MS:
                text, elapsed_ms = decode(fed_end)
                decodes.append(elapsed_ms)
                spec = _Spec(text, fed_end, now_s + elapsed_ms / 1000.0, elapsed_ms)
                last_spec = spec

    if last_spec is not None and last_spec.extent >= last_speech_end:
        text, decode_ms = last_spec.text, last_spec.ms
    else:
        text, decode_ms = decode(len(audio))
        decodes.append(decode_ms)
    return TurnResult(text, decode_ms, sum(decodes), len(decodes), commits)


def utterance_audio(audio: np.ndarray, item: Utterance) -> np.ndarray:
    """Slice an item and pad the tail with silence like the frames after the last speech."""
    start = int(round(item.start * SAMPLE_RATE))
    end = int(round(item.end * SAMPLE_RATE))
    tail = np.zeros(int(TAIL_SILENCE_S * SAMPLE_RATE), dtype=np.float32)
    return np.concatenate((audio[start:end], tail))


def long_utterances(
    items: list[Utterance],
    audio_by_source: dict[str, np.ndarray],
    count: int,
) -> tuple[list[Utterance], dict[str, np.ndarray]]:
    """Join `count` consecutive items into one long utterance, like an unbroken monologue.

    The real test set stops at 15 s because the live session commits at natural pauses, but a
    continuous talker can hold the floor for 30 s or more. Each item's audio is concatenated
    with the next one (the natural inter-item pause is not included), so a long item exercises
    the bounded-prefix decode path without minutes of silence between phrases.
    """
    by_source: dict[str, list[Utterance]] = {}
    for item in items:
        by_source.setdefault(item.source, []).append(item)
    long_items: list[Utterance] = []
    long_audio: dict[str, np.ndarray] = {}
    for source, group in by_source.items():
        group.sort(key=lambda item: item.start)
        for first in range(0, len(group) - count + 1, count):
            chunk = group[first : first + count]
            if any(b.start < a.end for a, b in zip(chunk, chunk[1:])):
                continue
            pieces = [
                audio_by_source[source][
                    int(round(item.start * SAMPLE_RATE)) : int(round(item.end * SAMPLE_RATE))
                ]
                for item in chunk
            ]
            key = f"{source}#concat{count}:{first // count}"
            audio = np.concatenate(pieces)
            long_audio[key] = audio
            long_items.append(
                Utterance(
                    uid=f"{chunk[0].uid}+{count - 1}",
                    source=key,
                    start=0.0,
                    end=len(audio) / SAMPLE_RATE,
                    text=" ".join(item.text for item in chunk),
                )
            )
    return long_items, long_audio


# --------------------------------------------------------------------------- scoring


def normalize(text: str) -> list[str]:
    """Lowercase, drop punctuation and non-speech tags, keep numbers as written."""
    text = html.unescape(text).lower().replace("'", "").replace("\u2019", "")
    text = _ANNOTATION.sub(" ", text)
    return _NON_WORD.sub(" ", text).split()


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Word-level Levenshtein distance with two rolling rows."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for row, ref_word in enumerate(reference, start=1):
        current = [row]
        for column, hyp_word in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (ref_word != hyp_word),
                )
            )
        previous = current
    return previous[-1]


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


# --------------------------------------------------------------------------- main


@dataclass(slots=True)
class RunResult:
    model: str
    config: str
    utterances: list[dict[str, object]]
    wer: float
    p50_ms: float
    p90_ms: float
    commits_per_turn: float
    total_p50_ms: float


def evaluate(
    engine: StreamingASREngine,
    vad: VoiceActivityDetector,
    model_key: str,
    config_name: str,
    items: list[Utterance],
    audio_by_source: dict[str, np.ndarray],
    *,
    dump_text: bool,
) -> RunResult:
    segment_pause_ms, overlap_s = CONFIGS[config_name]
    records: list[dict[str, object]] = []
    errors = 0
    ref_words = 0
    for item in items:
        audio = utterance_audio(audio_by_source[item.source], item)
        if segment_pause_ms is None:
            result = replay_turn(engine, vad, audio, segment_pause_ms=None)
        elif overlap_s > 0:
            result = replay_turn_overlap(
                engine, vad, audio, segment_pause_ms=segment_pause_ms, overlap_s=overlap_s
            )
        else:
            result = replay_turn(engine, vad, audio, segment_pause_ms=segment_pause_ms)
        reference = normalize(item.text)
        hypothesis = normalize(result.text)
        distance = edit_distance(reference, hypothesis)
        errors += distance
        ref_words += len(reference)
        records.append(
            {
                "uid": item.uid,
                "seconds": round(item.seconds, 2),
                "reference": item.text,
                "hypothesis": result.text,
                "errors": distance,
                "ref_words": len(reference),
                "decode_ms": round(result.decode_ms, 1),
                "total_decode_ms": round(result.total_decode_ms, 1),
                "decodes": result.decodes,
                "commits": result.commits,
            }
        )
        if dump_text:
            print(f"  ref: {item.text}")
            print(f"  hyp: {result.text}")
            print(f"  wer: {distance}/{len(reference)}  decode {result.decode_ms:.0f} ms\n")
    decode_times = [float(record["decode_ms"]) for record in records]
    total_times = [float(record["total_decode_ms"]) for record in records]
    commits = [int(record["commits"]) for record in records]
    return RunResult(
        model=model_key,
        config=config_name,
        utterances=records,
        wer=(errors / ref_words) if ref_words else 0.0,
        p50_ms=percentile(decode_times, 0.50),
        p90_ms=percentile(decode_times, 0.90),
        commits_per_turn=(sum(commits) / len(commits)) if commits else 0.0,
        total_p50_ms=percentile(total_times, 0.50),
    )


def _length_buckets(records: list[dict[str, object]]) -> str:
    buckets = ((0.0, 5.0), (5.0, 8.0), (8.0, 15.1), (15.1, 30.0), (30.0, 90.0))
    parts: list[str] = []
    for low, high in buckets:
        selected = [float(r["decode_ms"]) for r in records if low <= float(r["seconds"]) < high]
        if selected:
            parts.append(f"{low:g}-{high:g}s {percentile(selected, 0.5):.0f}/{percentile(selected, 0.9):.0f}")
    return "  ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default=DEFAULT_MODELS, help=f"comma-separated of {', '.join(MODELS)}")
    parser.add_argument("--configs", default="seg160,seg320,noseg,seg160+overlap600")
    parser.add_argument("--sources", nargs="*", help="clip files or directories (default: fixture dirs)")
    parser.add_argument("--per-clip", type=int, default=10)
    parser.add_argument("--limit", type=int, default=0, help="cap the number of utterances")
    parser.add_argument("--warmup-s", type=float, default=16.0)
    parser.add_argument("--dump-text", action="store_true")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--test-set", type=Path, help="reuse a test set written by --save-test-set")
    parser.add_argument("--save-test-set", type=Path, help="write the built test set for later runs")
    parser.add_argument(
        "--concat",
        type=int,
        default=0,
        metavar="N",
        help="also evaluate N consecutive items joined into long (>15 s) utterances",
    )
    args = parser.parse_args(argv)

    if args.sources:
        paths: list[Path] = []
        for source in args.sources:
            path = Path(source)
            paths.extend(sorted(path.iterdir()) if path.is_dir() else [path])
    else:
        paths = []
        for directory in FIXTURE_DIRS:
            path = REPO_ROOT / directory
            if path.is_dir():
                paths.extend(
                    sorted(
                        p
                        for p in path.iterdir()
                        if p.suffix.lower() in {".mp4", ".m4a", ".webm", ".wav"} and p.is_file()
                    )
                )
    vad = VoiceActivityDetector(VADConfig())
    if args.test_set:
        payload = json.loads(args.test_set.read_text(encoding="utf-8"))
        items = [Utterance(**record) for record in payload["test_set"]]
        by_name = {path.name: path for path in paths if path.is_file()}
        missing = sorted({item.source for item in items} - set(by_name))
        if missing:
            print(f"Test-set sources not found (skipping their items): {', '.join(missing)}", file=sys.stderr)
            items = [item for item in items if item.source in by_name]
        clips = [by_name[name] for name in sorted({item.source for item in items})]
    else:
        clips = [p for p in paths if p.is_file()]
        if not clips:
            print("No source clips found; pass --sources or download the fixtures", file=sys.stderr)
            return 2
        items = build_test_set(clips, vad, per_clip=args.per_clip)
    if args.limit:
        items = items[: args.limit]
    if not items:
        print("Test set is empty", file=sys.stderr)
        return 2
    if args.save_test_set:
        args.save_test_set.parent.mkdir(parents=True, exist_ok=True)
        args.save_test_set.write_text(
            json.dumps(
                {
                    "test_set": [
                        {
                            "uid": item.uid,
                            "source": item.source,
                            "start": round(item.start, 3),
                            "end": round(item.end, 3),
                            "text": item.text,
                        }
                        for item in items
                    ]
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"Test set: {len(items)} utterances, {sum(item.seconds for item in items) / 60:.1f} min audio\n")

    audio_by_source = {clip.name: load_audio(clip) for clip in clips}
    if args.concat > 1:
        long_items, long_audio = long_utterances(items, audio_by_source, args.concat)
        if not long_items:
            print("Not enough consecutive items to concatenate", file=sys.stderr)
            return 2
        items = long_items
        audio_by_source.update(long_audio)
        print(
            f"Long test set: {len(items)} utterances of {args.concat} joined items, "
            f"{sum(item.seconds for item in items) / 60:.1f} min audio\n"
        )
    results: list[RunResult] = []
    for model_key in args.models.split(","):
        model_dir = MODELS[model_key.strip()]
        if not (REPO_ROOT / model_dir).is_dir():
            print(f"[skip] {model_key}: missing {model_dir}")
            continue
        for config_name in args.configs.split(","):
            config_name = config_name.strip()
            segment_pause_ms, overlap_s = CONFIGS[config_name]
            engine = StreamingASREngine(model_dir, bucket_s=1.0)
            if args.warmup_s > 0:
                engine.warmup(args.warmup_s)
            if args.dump_text:
                print(f"=== {model_key} / {config_name}")
            result = evaluate(
                engine,
                vad,
                model_key,
                config_name,
                items,
                audio_by_source,
                dump_text=args.dump_text,
            )
            results.append(result)
            print(
                f"{model_key:7s} {config_name:18s} WER {result.wer * 100:5.1f}%  "
                f"P50 {result.p50_ms:5.0f} ms  P90 {result.p90_ms:5.0f} ms  "
                f"commits/turn {result.commits_per_turn:.2f}  n={len(result.utterances)}"
            )
            print(f"        per length (P50/P90 ms): {_length_buckets(result.utterances)}\n")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "test_set": [
                        {
                            "uid": item.uid,
                            "source": item.source,
                            "start": round(item.start, 3),
                            "end": round(item.end, 3),
                            "seconds": round(item.seconds, 2),
                            "text": item.text,
                        }
                        for item in items
                    ],
                    "runs": [
                        {
                            "model": result.model,
                            "config": result.config,
                            "wer": result.wer,
                            "decode_p50_ms": result.p50_ms,
                            "decode_p90_ms": result.p90_ms,
                            "total_decode_p50_ms": result.total_p50_ms,
                            "commits_per_turn": result.commits_per_turn,
                            "utterances": result.utterances,
                        }
                        for result in results
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
