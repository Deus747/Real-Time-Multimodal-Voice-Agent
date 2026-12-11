"""Abstract pluggable inference engine protocol and shared streaming helpers."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import re
import threading
import wave
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import MODELS_DIR, ensure_local_model_env, resolve_repo_path

ensure_local_model_env()


def preload_cuda_onnx_dlls() -> None:
    """Preload site-packages CUDA/cuDNN DLLs before any ORT InferenceSession initializes."""
    try:
        import onnxruntime as _ort

        if hasattr(_ort, "preload_dlls"):
            _ort.preload_dlls()
    except Exception:
        pass


preload_cuda_onnx_dlls()

OUTPUT_SAMPLE_RATE = 24000
INPUT_SAMPLE_RATE = 16000
BYTES_PER_SAMPLE_INT16 = 2


@dataclass(slots=True)
class InferenceRequest:
    """Normalized multimodal turn input passed to any pluggable InferenceEngine."""

    epoch: int
    user_audio_pcm16: bytes = b""
    user_transcript: str = ""
    keyframes_jpeg: list[bytes] = field(default_factory=list)
    face_state_summary: str = ""
    speaker_state_summary: str = ""
    conversation_history: list[dict[str, Any]] = field(default_factory=list)
    system_prompt: str = (
        "You are a fast, helpful, real-time multimodal voice assistant. "
        "Keep responses concise, natural for spoken audio, and grounded in live visual cues."
    )
    sample_rate: int = INPUT_SAMPLE_RATE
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


def resample_linear_pcm16(
    pcm_bytes: bytes,
    src_rate: int,
    dst_rate: int = OUTPUT_SAMPLE_RATE,
) -> bytes:
    """Resample mono Int16 PCM bytes to dst_rate using windowed-sinc resampling."""
    return resample_pcm16_hq(pcm_bytes, src_rate, dst_rate)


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


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = INPUT_SAMPLE_RATE) -> bytes:
    """Wrap raw mono Int16 PCM bytes in a standard RIFF/WAV header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(BYTES_PER_SAMPLE_INT16)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def build_multimodal_messages(
    request: InferenceRequest,
    *,
    scene_note: str = "",
    include_images: bool = True,
) -> list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal chat messages from an InferenceRequest."""
    system_parts = [request.system_prompt.strip()] if request.system_prompt else []
    if request.face_state_summary:
        system_parts.append(f"Live face/gaze state: {request.face_state_summary}")
    if request.speaker_state_summary:
        system_parts.append(f"Speaker continuity: {request.speaker_state_summary}")
    if scene_note:
        system_parts.append(f"[SCENE] {scene_note}")

    messages: list[dict[str, Any]] = []
    if system_parts:
        messages.append({"role": "system", "content": "\n".join(system_parts)})

    for turn in request.conversation_history:
        role = str(turn.get("role", "user"))
        content = turn.get("content", "")
        if content:
            messages.append({"role": role, "content": str(content)})

    user_text = request.user_transcript.strip()
    if not user_text:
        user_text = "Respond naturally to the user's spoken turn and live camera view."

    if include_images and request.keyframes_jpeg:
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for frame_jpeg in request.keyframes_jpeg:
            if not frame_jpeg:
                continue
            b64 = base64.b64encode(frame_jpeg).decode("ascii")
            parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                }
            )
        messages.append({"role": "user", "content": parts})
    else:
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


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)


def strip_thinking_tags(text: str) -> str:
    """Remove any <think>...</think> blocks or unclosed <think> traces."""
    if "<think" not in text.lower():
        return text
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


class StreamingThinkFilter:
    """Incremental token-stream filter that strips <think>...</think> tags with zero lag."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._buf: str = ""
        self._in_think: bool = False

    def push(self, delta: str) -> str:
        if not delta:
            return ""
        self._buf += delta
        out: list[str] = []

        while self._buf:
            lower = self._buf.lower()
            if self._in_think:
                idx = lower.find(self._CLOSE)
                if idx != -1:
                    self._buf = self._buf[idx + len(self._CLOSE) :]
                    self._in_think = False
                    continue
                # Retain trailing partial </think> prefix only
                keep = self._partial_suffix_len(lower, self._CLOSE)
                self._buf = self._buf[-keep:] if keep else ""
                break

            idx = lower.find(self._OPEN)
            if idx != -1:
                if idx > 0:
                    out.append(self._buf[:idx])
                self._buf = self._buf[idx + len(self._OPEN) :]
                self._in_think = True
                continue

            keep = self._partial_suffix_len(lower, self._OPEN)
            if keep:
                if len(self._buf) > keep:
                    out.append(self._buf[:-keep])
                    self._buf = self._buf[-keep:]
                break

            out.append(self._buf)
            self._buf = ""
            break

        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem

    @staticmethod
    def _partial_suffix_len(text: str, tag: str) -> int:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if text.endswith(tag[:k]):
                return k
        return 0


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

    def push(self, token: str) -> list[str]:
        """Push a streaming VLM token delta and return zero or more completed clauses."""
        if not token:
            return []
        out: list[str] = []
        for ch in token:
            self._buf += ch
            stripped = self._buf.strip()
            if not stripped:
                continue

            if ch in self.HARD_DELIMITERS and len(stripped) >= self.min_clause_chars:
                out.append(stripped)
                self._buf = ""
                self._clauses_emitted += 1
            elif ch in self.SOFT_DELIMITERS and len(stripped) >= self.min_comma_chars:
                out.append(stripped)
                self._buf = ""
                self._clauses_emitted += 1
            elif (
                self._clauses_emitted == 0
                and self.first_clause_words > 0
                and ch.isspace()
                and len(stripped.split()) >= self.first_clause_words
            ):
                out.append(stripped)
                self._buf = ""
                self._clauses_emitted += 1
            elif len(stripped) >= self.max_clause_chars and ch.isspace():
                out.append(stripped)
                self._buf = ""
                self._clauses_emitted += 1
        return out

    def flush(self) -> str | None:
        """Flush any remaining buffered text at end-of-stream."""
        rem = self._buf.strip()
        self._buf = ""
        return rem or None


class PiperONNXSynthesizer:
    """Fast local CPU Piper VITS INT8 ONNX synthesizer (~85-120ms per short clause)."""

    _FALLBACK_DIR = "models/tts/piper/vits-piper-en_US-lessac-medium-int8"

    def __init__(
        self,
        model_dir: str | Path = "models/tts/piper/vits-piper-en_US-ryan-medium-int8",
        *,
        num_threads: int = 4,
        speed: float = 1.02,
    ) -> None:
        resolved = resolve_repo_path(model_dir)
        if not self._find_model_pair(resolved)[0]:
            fallback = resolve_repo_path(self._FALLBACK_DIR)
            if self._find_model_pair(fallback)[0]:
                resolved = fallback
        self.model_dir: Path = resolved
        onnx_file, meta_file = self._find_model_pair(self.model_dir)
        self.onnx_path: Path = onnx_file if onnx_file else (self.model_dir / "en_US-ryan-medium.onnx")
        self.meta_path: Path = meta_file if meta_file else (self.model_dir / "en_US-ryan-medium.onnx.json")
        self.num_threads = int(num_threads)
        self.speed = float(speed)

        self._session: Any = None
        self._phoneme_map: dict[str, list[int]] = {}
        self._sample_rate: int = 22050
        self._espeak: Any = None
        self._has_sid: bool = False

    @staticmethod
    def _find_model_pair(directory: Path) -> tuple[Path | None, Path | None]:
        if not directory.is_dir():
            return None, None
        for onnx_p in sorted(directory.glob("*.onnx")):
            meta_p = Path(f"{onnx_p}.json")
            if meta_p.is_file():
                return onnx_p, meta_p
        return None, None

    @property
    def is_available(self) -> bool:
        return self.onnx_path.is_file() and self.meta_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._espeak is not None

    def load(self) -> bool:
        if self.is_loaded:
            return True
        if not self.is_available:
            return False
        try:
            import espeakng_loader
            import onnxruntime as ort
            from phonemizer.backend import EspeakBackend
            from phonemizer.backend.espeak.wrapper import EspeakWrapper

            EspeakWrapper.set_library(espeakng_loader.get_library_path())
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
            self._espeak = EspeakBackend("en-us", preserve_punctuation=True, with_stress=True)

            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            self._phoneme_map = dict(meta.get("phoneme_id_map", {}))
            self._sample_rate = int((meta.get("audio") or {}).get("sample_rate", 22050))

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.num_threads
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._has_sid = any(inp.name == "sid" for inp in self._session.get_inputs())
            self.synthesize_pcm24k("Ready.")
            return True
        except Exception:
            self._session = None
            self._espeak = None
            return False

    def synthesize_pcm24k(self, text: str) -> bytes:
        if not self.is_loaded or not text.strip():
            return b""
        phonemized = self._espeak.phonemize([text], strip=True)
        phonemes = phonemized[0] if phonemized else ""
        if not phonemes:
            return b""
        pmap = self._phoneme_map
        ids: list[int] = list(pmap.get("^", [1]))
        pad = pmap.get("_", [0])
        for ch in phonemes:
            mapped = pmap.get(ch)
            if mapped:
                ids.extend(mapped)
                ids.extend(pad)
        ids.extend(pmap.get("$", [2]))
        if len(ids) <= 2:
            return b""

        x = np.array([ids], dtype=np.int64)
        xl = np.array([len(ids)], dtype=np.int64)
        length_scale = 1.0 / max(0.5, min(2.0, self.speed))
        scales = np.array([0.667, length_scale, 0.8], dtype=np.float32)
        feeds: dict[str, Any] = {"input": x, "input_lengths": xl, "scales": scales}
        if self._has_sid:
            feeds["sid"] = np.array([0], dtype=np.int64)

        raw_out = self._session.run(None, feeds)[0]
        audio = np.atleast_1d(np.asarray(raw_out, dtype=np.float32).squeeze()).reshape(-1)
        if audio.size == 0:
            return b""
        pcm = float32_to_pcm16_bytes(audio)
        if self._sample_rate != OUTPUT_SAMPLE_RATE:
            pcm = resample_pcm16_hq(pcm, self._sample_rate, OUTPUT_SAMPLE_RATE)
        return prepare_utterance_pcm24k(pcm, peak_limit=0.88, fade_ms=3.0, sample_rate=OUTPUT_SAMPLE_RATE)


def is_explicit_visual_query(text: str) -> bool:
    """Return True when the user explicitly asks to inspect the live camera frame."""
    if not text:
        return False
    return bool(
        re.search(
            r"\b(see|seeing|look|looking|watch|watching|holding|hold|wear|wearing|"
            r"shirt|color|colors|background|behind|frame|camera|describe|show|showing|"
            r"desk|room|object|face|glasses|clothes)\b",
            text,
            re.IGNORECASE,
        )
    )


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


class KokoroONNXSynthesizer:
    """Self-contained GPU-accelerated Kokoro v1.0 ONNX TTS synthesizer (am_michael default)."""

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

    @property
    def is_available(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    @property
    def is_loaded(self) -> bool:
        return self._kokoro is not None

    def load(self) -> bool:
        with self._lock:
            if self.is_loaded:
                return True
            if not self.is_available:
                return False
            try:
                import onnxruntime as ort
                from kokoro_onnx import Kokoro

                if hasattr(ort, "preload_dlls"):
                    try:
                        ort.preload_dlls()
                    except Exception:
                        pass

                avail = ort.get_available_providers()
                candidate_chains: list[list[Any]] = []
                if "CUDAExecutionProvider" in avail:
                    candidate_chains.append(
                        [
                            (
                                "CUDAExecutionProvider",
                                {
                                    "cudnn_conv_algo_search": "HEURISTIC",
                                    "do_copy_in_default_stream": True,
                                },
                            ),
                            "CPUExecutionProvider",
                        ]
                    )
                if "DmlExecutionProvider" in avail:
                    candidate_chains.append(["DmlExecutionProvider", "CPUExecutionProvider"])
                candidate_chains.append(["CPUExecutionProvider"])

                opts = ort.SessionOptions()
                opts.log_severity_level = 3

                for providers in candidate_chains:
                    try:
                        sess = ort.InferenceSession(
                            str(self.model_path),
                            sess_options=opts,
                            providers=providers,
                        )
                        kokoro = Kokoro.from_session(sess, str(self.voices_path))
                        # Smoke-test 1 clause to verify selected execution provider executes cleanly
                        kokoro.create("Ready.", voice=self.voice, speed=self.speed, lang=self.lang)
                        self._kokoro = kokoro
                        loaded_providers = sess.get_providers()
                        self.active_provider = str(loaded_providers[0]) if loaded_providers else "CPUExecutionProvider"
                        return True
                    except Exception:
                        self._kokoro = None
                        continue
            except Exception:
                self._kokoro = None
                self.active_provider = "unavailable"
            return False

    def synthesize_pcm24k(self, text: str, *, voice: str | None = None) -> bytes:
        if not self.is_loaded or not text.strip():
            return b""
        chosen_voice = (voice or self.voice or "am_michael").strip()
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
        ensure_local_model_env()
        self._cancelled_epochs: set[int] = set()
        self._cancel_events: dict[int, asyncio.Event] = {}
        self._active_abort_callbacks: dict[int, list[Any]] = {}

    def _ensure_epoch_state(self, epoch: int) -> asyncio.Event:
        self._cancelled_epochs.discard(epoch)
        ev = asyncio.Event()
        self._cancel_events[epoch] = ev
        self._active_abort_callbacks.setdefault(epoch, [])
        return ev

    def _register_abort(self, epoch: int, cb: Any) -> None:
        self._active_abort_callbacks.setdefault(epoch, []).append(cb)

    def _clear_epoch_state(self, epoch: int) -> None:
        self._cancel_events.pop(epoch, None)
        self._active_abort_callbacks.pop(epoch, None)

    def is_epoch_cancelled(self, epoch: int) -> bool:
        ev = self._cancel_events.get(epoch)
        return epoch in self._cancelled_epochs or (ev is not None and ev.is_set())

    @abstractmethod
    async def warmup(self) -> None:
        """Preload weights or probe local inference server before first turn."""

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

    @abstractmethod
    async def health(self) -> dict[str, Any]:
        """Return engine readiness, active endpoint, and local cache info."""

    async def close(self) -> None:
        """Release underlying HTTP/WebSocket clients."""
        for epoch in list(self._active_abort_callbacks.keys()):
            await self.cancel(epoch)

    @staticmethod
    def local_env_summary() -> dict[str, str]:
        return {
            "MODELS_DIR": os.environ.get("MODELS_DIR", str(MODELS_DIR)),
            "HF_HOME": os.environ.get("HF_HOME", str(MODELS_DIR / "hf_cache")),
        }
