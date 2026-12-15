"""Inference engine interface, Kokoro GPU TTS, and streaming text/audio helpers."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import ensure_local_model_env, resolve_repo_path
from backend.gpu import create_gpu_session

ensure_local_model_env()

OUTPUT_SAMPLE_RATE = 24000
BYTES_PER_SAMPLE_INT16 = 2


@dataclass(slots=True)
class InferenceRequest:
    """Normalized multimodal turn input passed to any pluggable InferenceEngine."""

    epoch: int
    user_transcript: str = ""
    keyframes_jpeg: list[bytes] = field(default_factory=list)
    face_state_summary: str = ""
    speaker_state_summary: str = ""
    conversation_history: list[dict[str, Any]] = field(default_factory=list)
    system_prompt: str = (
        "You are a fast, helpful, real-time multimodal voice assistant. "
        "Keep responses concise, natural for spoken audio, and grounded in live visual cues."
    )
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AudioOutputChunk:
    """Single 24kHz PCM16 audio + aligned text delta chunk emitted by an InferenceEngine."""

    epoch: int
    pcm24k_bytes: bytes = b""
    text_delta: str = ""
    start_ms: float = 0.0
    end_ms: float = 0.0
    is_final: bool = False


def pcm16_duration_ms(pcm_bytes: bytes, sample_rate: int = OUTPUT_SAMPLE_RATE) -> float:
    """Compute exact duration in milliseconds for mono Int16 PCM bytes."""
    if not pcm_bytes or sample_rate <= 0:
        return 0.0
    num_samples = len(pcm_bytes) // BYTES_PER_SAMPLE_INT16
    return (num_samples / float(sample_rate)) * 1000.0


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    """Convert mono float32 waveform in [-1, 1] to little-endian Int16 PCM bytes."""
    if samples.size == 0:
        return b""
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def resample_pcm16_hq(
    pcm_bytes: bytes,
    src_rate: int,
    dst_rate: int = OUTPUT_SAMPLE_RATE,
) -> bytes:
    """High-quality windowed-sinc resampler for mono Int16 PCM bytes (zero metallic aliasing)."""
    if not pcm_bytes or src_rate <= 0 or src_rate == dst_rate:
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        return pcm_bytes[:usable] if usable != len(pcm_bytes) else pcm_bytes

    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return b""
    src = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32)
    if src.size <= 2:
        return pcm_bytes[:usable]

    ratio = float(dst_rate) / float(src_rate)
    dst_len = max(1, int(round(src.size * ratio)))

    # Kaiser-windowed sinc interpolation (half-width=8 taps, cutoff=0.90*min(1, ratio))
    half_width = 8
    cutoff = min(1.0, ratio) * 0.92
    pos = np.arange(dst_len, dtype=np.float64) / ratio
    center = np.floor(pos).astype(np.int64)
    offsets = np.arange(-half_width + 1, half_width + 1, dtype=np.int64)
    idx = center[:, None] + offsets[None, :]
    delta = pos[:, None] - idx.astype(np.float64)

    # Windowed sinc weights (Kaiser approximation via Hann/Blackman-style cosine window)
    norm_u = delta / float(half_width)
    window = np.where(np.abs(norm_u) < 1.0, 0.5 * (1.0 + np.cos(np.pi * norm_u)), 0.0)
    sinc_arg = cutoff * delta
    sinc_val = np.sinc(sinc_arg) * cutoff
    weights = (sinc_val * window).astype(np.float32)
    w_sum = np.sum(weights, axis=1, keepdims=True)
    weights = np.where(w_sum > 1e-6, weights / w_sum, weights)

    idx_clamped = np.clip(idx, 0, src.size - 1)
    resampled = np.sum(src[idx_clamped] * weights, axis=1)
    return np.clip(np.round(resampled), -32768, 32767).astype("<i2").tobytes()


def prepare_utterance_pcm24k(
    pcm24k_bytes: bytes,
    *,
    peak_limit: float = 0.88,
    fade_ms: float = 3.0,
    sample_rate: int = OUTPUT_SAMPLE_RATE,
) -> bytes:
    """Enforce even Int16 byte alignment, gentle peak limiting, and soft 3ms edge fades."""
    usable = len(pcm24k_bytes) - (len(pcm24k_bytes) % BYTES_PER_SAMPLE_INT16)
    if usable <= 0:
        return b""
    samples = np.frombuffer(pcm24k_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(samples)))
    if peak > peak_limit and peak > 1e-6:
        samples = samples * (peak_limit / peak)

    fade_samples = min(samples.size // 3, int(round((fade_ms / 1000.0) * sample_rate)))
    if fade_samples > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)))
        samples[:fade_samples] *= ramp
        samples[-fade_samples:] *= ramp[::-1]

    return float32_to_pcm16_bytes(samples)


def speaker_context_note(summary: str) -> str:
    """Compact speaker-identity note for the live-context suffix (no raw scores).

    The common same-speaker case is omitted: it costs tokens on every turn and changes
    nothing about the reply.
    """
    text = (summary or "").lower()
    if "different" in text or "new_speaker" in text or "changed" in text:
        return "a different speaker than before"
    return ""


def build_visual_message(jpeg_bytes: bytes, *, caption: str = "Live camera view:") -> dict[str, Any] | None:
    """One user message holding the camera frame as its own chat turn.

    Keeping the image in a dedicated message before the spoken text means the prompt prefix
    through the image can be pre-filled by `prime_visual` and reused by the next turn, and the
    image never sits between the text and the reply inside a single message.
    """
    if not jpeg_bytes:
        return None
    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": caption},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ],
    }


def build_multimodal_messages(
    request: InferenceRequest,
    *,
    scene_note: str = "",
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible chat messages from an InferenceRequest.

    The system prompt and history stay byte-identical across turns so llama-server's prefix
    cache (`cache_prompt`) hits. Per-turn live perception is appended after the transcript in
    the final user message only, so the next turn's history (which stores the exact text sent
    this turn) shares the prefix up to that point. Camera images are added by the engine in a
    separate message (see `build_visual_message`).
    """
    messages: list[dict[str, Any]] = []
    if request.system_prompt:
        messages.append({"role": "system", "content": request.system_prompt.strip()})

    for turn in request.conversation_history:
        role = str(turn.get("role", "user"))
        content = turn.get("content", "")
        if content:
            messages.append({"role": role, "content": str(content)})

    user_text = request.user_transcript.strip()
    if not user_text:
        user_text = "Respond naturally to the candidate's spoken turn and live camera view."
    live_parts: list[str] = []
    if request.face_state_summary:
        # PresenceEvents returns one natural sentence, e.g. "The candidate is in view but
        # looking away." Never echo raw yaw/pitch/score numbers into the prompt.
        live_parts.append(f"presence: {request.face_state_summary.strip()}")
    speaker_note = speaker_context_note(request.speaker_state_summary)
    if speaker_note:
        live_parts.append(f"speaker: {speaker_note}")
    if scene_note:
        live_parts.append(f"scene: {scene_note}")
    if live_parts:
        user_text = f"{user_text}\n[Live: {' | '.join(live_parts)}]"

    messages.append({"role": "user", "content": user_text})
    return messages


def slice_pcm_into_chunks(
    epoch: int,
    pcm24k_bytes: bytes,
    text: str,
    *,
    start_offset_ms: float = 0.0,
    chunk_duration_ms: int = 40,
    mark_final: bool = True,
) -> list[AudioOutputChunk]:
    """Slice 24kHz Int16 PCM into fixed-duration chunks with aligned text deltas."""
    usable = len(pcm24k_bytes) - (len(pcm24k_bytes) % BYTES_PER_SAMPLE_INT16)
    pcm24k_bytes = pcm24k_bytes[:usable]
    bytes_per_chunk = max(
        BYTES_PER_SAMPLE_INT16,
        int((OUTPUT_SAMPLE_RATE * chunk_duration_ms) / 1000) * BYTES_PER_SAMPLE_INT16,
    )
    if not pcm24k_bytes:
        return [
            AudioOutputChunk(
                epoch=epoch,
                pcm24k_bytes=b"",
                text_delta=text,
                start_ms=start_offset_ms,
                end_ms=start_offset_ms,
                is_final=mark_final,
            )
        ]

    raw_slices = [
        pcm24k_bytes[i : i + bytes_per_chunk]
        for i in range(0, len(pcm24k_bytes), bytes_per_chunk)
    ]
    n = len(raw_slices)
    words = text.split(" ") if text else []
    chunks: list[AudioOutputChunk] = []
    cursor_ms = float(start_offset_ms)

    for idx, sl in enumerate(raw_slices):
        dur_ms = pcm16_duration_ms(sl, OUTPUT_SAMPLE_RATE)
        text_delta = ""
        if words:
            lo = (idx * len(words)) // n
            hi = ((idx + 1) * len(words)) // n
            seg = " ".join(words[lo:hi])
            if seg:
                text_delta = seg + (" " if idx < n - 1 and hi < len(words) else "")
        end_ms = cursor_ms + dur_ms
        chunks.append(
            AudioOutputChunk(
                epoch=epoch,
                pcm24k_bytes=sl,
                text_delta=text_delta,
                start_ms=round(cursor_ms, 3),
                end_ms=round(end_ms, 3),
                is_final=bool(mark_final and idx == n - 1),
            )
        )
        cursor_ms = end_ms
    return chunks


class StreamingBracketFilter:
    """Drops short bracketed meta text from the token stream so it is never spoken.

    Small models sometimes echo context markers such as "[interrupted by user]" or the
    ~150-character "[Live: ...]" tag, add stage directions such as "(Waiting for the user's
    response)", or leak chat-template tags such as "</think>". Spoken replies never need
    any of these, and a reply that keeps them in history teaches the model to repeat them.

    A span left open for longer than its limit is not meta text, so it is released
    unchanged. Held text delays speech, so the limits stay short for openers that also occur
    in normal prose ("(" and "<").
    """

    def __init__(self, max_span: int = 240, paren_span: int = 100, tag_span: int = 24) -> None:
        self._closers = {"[": ("]", int(max_span)), "(": (")", int(paren_span)), "<": (">", int(tag_span))}
        self._held: list[str] = []
        self._close = ""
        self._limit = 0

    def push(self, delta: str) -> str:
        """Feed one token delta; return the text safe to speak now."""
        out: list[str] = []
        for ch in delta:
            if self._close:
                self._held.append(ch)
                if ch == self._close:
                    self._held.clear()
                    self._close = ""
                elif len(self._held) > self._limit:
                    out.extend(self._held)
                    self._held.clear()
                    self._close = ""
            elif ch in self._closers:
                self._close, self._limit = self._closers[ch]
                self._held.append(ch)
            else:
                out.append(ch)
        return "".join(out)

    def flush(self) -> str:
        """Release any held span at end-of-stream."""
        rem = "".join(self._held)
        self._held.clear()
        self._close = ""
        return rem


class ClauseSplitter:
    """Incremental text buffer that flushes speakable clauses on punctuation or micro-clause boundaries."""

    HARD_DELIMITERS = frozenset({".", "!", "?", ";", ":", "\n"})
    SOFT_DELIMITERS = frozenset({","})

    def __init__(
        self,
        *,
        min_clause_chars: int = 8,
        min_comma_chars: int = 24,
        max_clause_chars: int = 120,
        first_clause_words: int = 0,
    ) -> None:
        self.min_clause_chars = int(min_clause_chars)
        self.min_comma_chars = int(min_comma_chars)
        self.max_clause_chars = int(max_clause_chars)
        self.first_clause_words = max(0, int(first_clause_words))
        self._buf: str = ""
        self._clauses_emitted: int = 0
        # A delimiter right after a digit may be inside a number ("2.5", "5:30", "1,000");
        # the split is decided on the next character.
        self._held_delimiter = False

    def push(self, token: str) -> list[str]:
        """Push a streaming VLM token delta and return zero or more completed clauses."""
        if not token:
            return []
        out: list[str] = []
        for ch in token:
            if self._held_delimiter:
                self._held_delimiter = False
                if not ch.isdigit():
                    # The delimiter ended a clause ("... at 5.") rather than continuing a number.
                    self._emit(out)
            self._buf += ch
            stripped = self._buf.strip()
            if not stripped:
                continue

            if (ch in self.HARD_DELIMITERS and len(stripped) >= self.min_clause_chars) or (
                ch in self.SOFT_DELIMITERS and len(stripped) >= self.min_comma_chars
            ):
                if ch != "\n" and len(stripped) >= 2 and stripped[-2].isdigit():
                    self._held_delimiter = True
                else:
                    self._emit(out)
            elif (
                self._clauses_emitted == 0
                and self.first_clause_words > 0
                and ch.isspace()
                and len(stripped.split()) >= self.first_clause_words
            ) or (len(stripped) >= self.max_clause_chars and ch.isspace()):
                self._emit(out)
        return out

    def _emit(self, out: list[str]) -> None:
        stripped = self._buf.strip()
        if stripped:
            out.append(stripped)
            self._clauses_emitted += 1
        self._buf = ""

    def flush(self) -> str | None:
        """Flush any remaining buffered text at end-of-stream."""
        rem = self._buf.strip()
        self._buf = ""
        self._held_delimiter = False
        return rem or None


_LEADING_LIST_RE = re.compile(
    r"^\s*(?:[-*+•–—]+\s+|\d{1,2}[.)]\s+|#{1,6}\s+|[A-Za-z][.)]\s+)"
)


def clean_spoken_text(text: str) -> str:
    """Strip markdown and list markers from a clause before it reaches TTS.

    Small models occasionally answer with "1. ..." or markdown even when told not to; reading
    those markers aloud sounds broken, and a list item is never a useful spoken clause.
    """
    if not text:
        return ""
    lines: list[str] = []
    for raw in text.replace("\r", "").split("\n"):
        line = raw.replace("**", "").replace("__", "").replace("~~", "").replace("`", "")
        line = _LEADING_LIST_RE.sub("", line)
        # "Great. - Use Redis." -> "Great. Use Redis.": a list marker can follow a sentence
        # inside one clause when the model ignores the no-list instruction.
        line = re.sub(r"(?<=[.!?])\s+(?:[-*+•–—]+|\d{1,2}[.)])\s+", " ", line).strip()
        if line:
            lines.append(line)
    cleaned = " ".join(lines).strip()
    # Kokoro's phonemizer raises on punctuation-only fragments (e.g. a stray "]" or "...").
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return ""
    return cleaned


_VISUAL_KEYWORDS_RE = re.compile(
    r"\b(see|seeing|look|looking|watch|watching|holding|hold|wear|wearing|"
    r"shirt|color|colors|background|behind|frame|camera|describe|show|showing|"
    r"desk|room|object|face|glasses|clothes|"
    r"finger|fingers|hand|hands|thumb|thumbs|wave|waving|nod|nodding|"
    r"gesture|gestures|cup|mug|bottle|phone|book|paper|notebook|pen|card|sign|"
    r"written|writing|smile|smiling|expression|hair|hat|jacket|hoodie|wall|screen)\b",
    re.IGNORECASE,
)
_VISUAL_PHRASES_RE = re.compile(
    r"(?:\bwhat(?:'s| is)\s+(?:this|that)\b|"
    r"\bread\s+(?:this|that)\b|"
    r"\bhow\s+many\s+(?:fingers|hands|objects|items|things)\b|"
    r"\bcount\s+(?:my|the|these)\b|"
    r"\bon\s+my\s+(?:desk|shirt|face|head|wall|screen)\b|"
    r"\bin\s+my\s+hand\b)",
    re.IGNORECASE,
)


def is_explicit_visual_query(text: str) -> bool:
    """Return True when the user explicitly asks to inspect the live camera frame."""
    if not text:
        return False
    return bool(_VISUAL_KEYWORDS_RE.search(text) or _VISUAL_PHRASES_RE.search(text))


def downscale_keyframe_jpeg(jpeg_bytes: bytes, *, max_dim: int = 320, quality: int = 78) -> bytes:
    """Downscale a JPEG keyframe so its longest edge is <= max_dim."""
    if not jpeg_bytes:
        return b""
    try:
        import cv2

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return jpeg_bytes
        h, w = img.shape[:2]
        if max(h, w) <= max_dim:
            return jpeg_bytes
        scale = float(max_dim) / float(max(h, w))
        resized = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            return buf.tobytes()
    except Exception:
        pass
    return jpeg_bytes


_KOKORO_SHARED_LOCK = threading.Lock()
# The shared Kokoro object owns one tokenizer and one ONNX session process-wide; serialize
# synthesis so concurrent sessions cannot race the front end or interleave GPU work.
_KOKORO_INFER_LOCK = threading.Lock()
_KOKORO_SHARED: dict[tuple[str, str], tuple[Any, str]] = {}
_KOKORO_WARMED: dict[tuple[str, str], set[int]] = {}
# Kokoro is deterministic for (model, voice, speed, text): replies open with recurring clauses
# ("Got it.", "That makes sense."), whose audio is reused instead of re-synthesized.
_KOKORO_CLIP_CACHE: OrderedDict[tuple[str, str, float, str], bytes] = OrderedDict()
_KOKORO_CLIP_CACHE_MAX = 512


class KokoroONNXSynthesizer:
    """Self-contained GPU-accelerated Kokoro v1.0 ONNX TTS synthesizer (am_michael default).

    The ONNX session is shared process-wide, so per-session engines reuse one GPU copy and
    one set of warmed cuDNN shapes.
    """

    def __init__(
        self,
        model_path: str | Path = "models/tts/kokoro-v1.0.onnx",
        voices_path: str | Path = "models/tts/voices-v1.0.bin",
        *,
        voice: str = "am_michael",
        speed: float = 1.05,
        lang: str = "en-us",
    ) -> None:
        self.model_path: Path = resolve_repo_path(model_path)
        self.voices_path: Path = resolve_repo_path(voices_path)
        self.voice: str = voice
        self.speed: float = float(speed)
        self.lang: str = lang
        self._lock = threading.Lock()
        self._kokoro: Any = None
        self.active_provider: str = "unloaded"
        # Why the last load failed (missing files or a GPU error), for the startup report.
        self.load_error: str = ""

    @property
    def is_available(self) -> bool:
        """Whether both Kokoro weight files exist on disk."""
        return self.model_path.is_file() and self.voices_path.is_file()

    @property
    def is_loaded(self) -> bool:
        """Whether the shared ONNX session has been initialized."""
        return self._kokoro is not None

    @property
    def _shared_key(self) -> tuple[str, str]:
        return (str(self.model_path), str(self.voices_path))

    def load(self) -> bool:
        """Load the shared Kokoro session on CUDA (idempotent)."""
        with self._lock:
            if self.is_loaded:
                return True
            if not self.is_available:
                self.load_error = (
                    f"weights not found ({self.model_path}, {self.voices_path}); "
                    "re-run setup.bat to download them"
                )
                return False
            with _KOKORO_SHARED_LOCK:
                cached = _KOKORO_SHARED.get(self._shared_key)
                if cached is not None:
                    self._kokoro, self.active_provider = cached
                    return True
                loaded = self._load_session()
                if loaded:
                    _KOKORO_SHARED[self._shared_key] = (self._kokoro, self.active_provider)
                    _KOKORO_WARMED.setdefault(self._shared_key, set())
                return loaded

    def warmup_token_lengths(self, max_tokens: int = 64) -> int:
        """Run the model once per phoneme-token length 1..max_tokens (once per process).

        cuDNN builds convolution plans per input shape, so the first synthesis at a new shape
        costs an extra ~100 ms on the GPU. Short opening clauses fall inside this range.
        Returns the number of lengths warmed by this call.
        """
        if not self.is_loaded:
            return 0
        voice_style = self._kokoro.get_voice_style(self.voice)
        warmed = 0
        for length in range(1, int(max_tokens) + 1):
            with _KOKORO_SHARED_LOCK:
                done = length in _KOKORO_WARMED[self._shared_key]
            if done:
                continue
            with _KOKORO_INFER_LOCK:
                self._kokoro._infer(
                    [50] * length, self._kokoro._style_for(voice_style, length), self.speed
                )
            with _KOKORO_SHARED_LOCK:
                _KOKORO_WARMED[self._shared_key].add(length)
            warmed += 1
        return warmed

    def _load_session(self) -> bool:
        """Load Kokoro on CUDA only (NHWC convolutions: ~30% faster on this decoder)."""
        try:
            from kokoro_onnx import Kokoro

            sess = create_gpu_session(self.model_path, prefer_nhwc="1")
            kokoro = Kokoro.from_session(sess, str(self.voices_path))
            kokoro.create("Ready.", voice=self.voice, speed=self.speed, lang=self.lang)
        except Exception as exc:
            self.load_error = str(exc)
            logging.getLogger(__name__).error("Kokoro TTS could not load on the GPU: %s", exc)
            self._kokoro = None
            self.active_provider = "unavailable"
            return False
        self._kokoro = kokoro
        self.active_provider = "CUDAExecutionProvider"
        return True

    def synthesize_pcm24k(self, text: str, *, voice: str | None = None) -> bytes:
        """Synthesize text as prepared 24 kHz PCM16, reusing the clip cache."""
        if not self.is_loaded or not text.strip():
            return b""
        chosen_voice = (voice or self.voice or "am_michael").strip()
        key = (str(self.model_path), chosen_voice, self.speed, " ".join(text.split()))
        with _KOKORO_SHARED_LOCK:
            hit = _KOKORO_CLIP_CACHE.get(key)
            if hit is not None:
                _KOKORO_CLIP_CACHE.move_to_end(key)
                return hit
        pcm = self._synthesize_uncached(text, chosen_voice)
        if pcm:
            with _KOKORO_SHARED_LOCK:
                _KOKORO_CLIP_CACHE[key] = pcm
                while len(_KOKORO_CLIP_CACHE) > _KOKORO_CLIP_CACHE_MAX:
                    _KOKORO_CLIP_CACHE.popitem(last=False)
        return pcm

    def _synthesize_uncached(self, text: str, chosen_voice: str) -> bytes:
        with _KOKORO_INFER_LOCK:
            samples, sr = self._kokoro.create(
                text,
                voice=chosen_voice,
                speed=self.speed,
                lang=self.lang,
            )
        arr = np.atleast_1d(np.asarray(samples, dtype=np.float32).squeeze()).reshape(-1)
        if arr.size == 0:
            return b""
        pcm = float32_to_pcm16_bytes(arr)
        if int(sr) != OUTPUT_SAMPLE_RATE:
            pcm = resample_pcm16_hq(pcm, int(sr), OUTPUT_SAMPLE_RATE)
        return prepare_utterance_pcm24k(pcm, peak_limit=0.88, fade_ms=3.0, sample_rate=OUTPUT_SAMPLE_RATE)


class InferenceEngine(ABC):
    """Abstract base class for pluggable real-time multimodal inference engines."""

    name: str = "base"

    def __init__(self) -> None:
        self._cancelled_epochs: set[int] = set()
        self._cancel_events: dict[int, asyncio.Event] = {}
        self._active_abort_callbacks: dict[int, list[Any]] = {}

    def _ensure_epoch_state(self, epoch: int) -> asyncio.Event:
        ev = asyncio.Event()
        # `cancel(epoch)` may land before the engine task/generator first runs; start that
        # stream already cancelled instead of dropping the cancellation on the floor.
        if epoch in self._cancelled_epochs:
            ev.set()
            self._cancelled_epochs.discard(epoch)
        self._cancel_events[epoch] = ev
        self._active_abort_callbacks.setdefault(epoch, [])
        return ev

    def _register_abort(self, epoch: int, cb: Any) -> None:
        self._active_abort_callbacks.setdefault(epoch, []).append(cb)

    def _clear_epoch_state(self, epoch: int) -> None:
        self._cancel_events.pop(epoch, None)
        self._active_abort_callbacks.pop(epoch, None)

    def is_epoch_cancelled(self, epoch: int) -> bool:
        """Whether `cancel(epoch)` has landed, including before the stream started."""
        ev = self._cancel_events.get(epoch)
        return epoch in self._cancelled_epochs or (ev is not None and ev.is_set())

    @abstractmethod
    async def warmup(self) -> None:
        """Preload weights or probe local inference server before first turn."""

    @abstractmethod
    def synthesize_greeting(self, text: str, epoch: int = 0) -> AsyncIterator[AudioOutputChunk]:
        """Stream a fixed text (the opening greeting) as audio chunks for the given epoch."""

    @abstractmethod
    def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        """Stream 24kHz AudioOutputChunk items for the given request.

        Implementations MUST be immediately cancellable via asyncio.CancelledError
        or cancel(epoch) with <10ms teardown.
        """

    async def cancel(self, epoch: int) -> None:
        """Immediately abort any in-flight generation for the specified epoch."""
        self._cancelled_epochs.add(epoch)
        ev = self._cancel_events.get(epoch)
        if ev is not None:
            ev.set()
        for cb in self._active_abort_callbacks.pop(epoch, []):
            try:
                res = cb()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                pass

    async def prime_visual(self, jpeg: bytes) -> None:
        """Pre-fill a camera frame into the engine's prompt cache while the user is still talking.

        Engines that cache prompt prefixes override this; the base implementation is a no-op.
        Implementations must return promptly (schedule the HTTP work in the background) and must
        never raise into the vision pipeline.
        """
        return None

    async def close(self) -> None:
        """Cancel every in-flight epoch; subclasses also release their HTTP clients."""
        # Greeting streams have no abort callback, so include every live epoch event too.
        for epoch in set(self._cancel_events) | set(self._active_abort_callbacks):
            await self.cancel(epoch)
