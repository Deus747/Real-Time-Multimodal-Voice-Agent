"""Primary-speaker continuity via 3D-Speaker ERes2NetV2 embeddings on CUDA.

`kaldi_fbank` reproduces the Kaldi 80-dim log-mel front end the model was trained with.
After a barge-in, the tracker compares the normalized embedding of the recent speech window
against an EMA-updated enrollment; the cosine score tells the session whether the same
candidate kept talking or a bystander did. Extraction is dispatched off the audio event loop.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from backend.config import SpeakerIDConfig, resolve_repo_path
from backend.core.events import SpeakerIDEvent, SpeakerStatus
from backend.gpu import create_gpu_session, require_model_file

_FBANK_WIN = 400
_FBANK_HOP = 160
_FBANK_NFFT = 512
_FBANK_BINS = 80


def _kaldi_mel_banks(sample_rate: int) -> np.ndarray:
    """(n_fft/2, 80) Kaldi triangular mel banks (20 Hz .. Nyquist, 1127*ln(1+f/700))."""
    def mel(f: np.ndarray | float) -> np.ndarray:
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    mel_low, mel_high = float(mel(20.0)), float(mel(sample_rate / 2.0))
    delta = (mel_high - mel_low) / (_FBANK_BINS + 1)
    left = mel_low + delta * np.arange(_FBANK_BINS)
    center, right = left + delta, left + 2.0 * delta
    fft_mel = mel(np.arange(_FBANK_NFFT // 2) * (sample_rate / _FBANK_NFFT))[:, None]
    up = (fft_mel - left) / (center - left)
    down = (right - fft_mel) / (right - center)
    weights = np.where(fft_mel <= center, up, down)
    weights[(fft_mel <= left) | (fft_mel >= right)] = 0.0
    return weights.astype(np.float32)


_POVEY_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(_FBANK_WIN) / (_FBANK_WIN - 1))) ** 0.85


def kaldi_fbank(audio_f32: np.ndarray, mel_banks: np.ndarray) -> np.ndarray:
    """80-dim Kaldi log fbank matching `torchaudio.compliance.kaldi.fbank` defaults (dither 0,
    snip_edges, povey window, DC removal, 0.97 pre-emphasis, 20 Hz..Nyquist), the front end
    3D-Speaker trained ERes2NetV2 with. Verified against kaldi-native-fbank to <1e-4."""
    if audio_f32.size < _FBANK_WIN:
        return np.zeros((0, _FBANK_BINS), dtype=np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(audio_f32.astype(np.float32), _FBANK_WIN)[::_FBANK_HOP]
    frames = frames - frames.mean(axis=1, keepdims=True)
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = (frames - 0.97 * prev) * _POVEY_WINDOW
    power = np.abs(np.fft.rfft(frames, n=_FBANK_NFFT, axis=1)[:, : _FBANK_NFFT // 2]) ** 2
    return np.log(np.maximum(power @ mel_banks, np.finfo(np.float32).eps)).astype(np.float32)


_SESSION_LOCK = threading.Lock()
_SESSIONS: dict[str, Any] = {}


def _shared_session(model_path: str) -> Any:
    with _SESSION_LOCK:
        if model_path not in _SESSIONS:
            _SESSIONS[model_path] = create_gpu_session(model_path)
        return _SESSIONS[model_path]


class SpeakerContinuityTracker:
    """Tracks primary speaker voiceprint via EMA auto-enrollment and sliding-window similarity."""

    def __init__(
        self,
        config: SpeakerIDConfig | None = None,
        sample_rate: int = 16000,
    ) -> None:
        self.config = config or SpeakerIDConfig()
        self.sample_rate = int(sample_rate)
        self._session: Any = None
        self._fbank_mel = _kaldi_mel_banks(self.sample_rate)
        self._backend: str = "disabled"

        self._enrolled_embedding: np.ndarray | None = None
        self._enrolled_ms: float = 0.0
        self._audio_buffer: list[np.ndarray] = []
        self._buffered_samples: int = 0
        self._samples_since_eval: int = 0
        self._window_samples: int = max(
            int(self.sample_rate * 0.25),
            int(self.sample_rate * (self.config.window_ms / 1000.0)),
        )
        # ERes2NetV2 needs >=1.2 s of active speech context for a stable cosine score
        self._eval_window_samples: int = max(self._window_samples, int(self.sample_rate * 1.2))
        self._load_gpu_backend()

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_enrolled(self) -> bool:
        return self._enrolled_embedding is not None and self._enrolled_ms >= self.config.enroll_min_ms

    def _load_gpu_backend(self) -> None:
        if not self.config.enabled:
            return
        model_path = require_model_file(
            resolve_repo_path(self.config.model_path), "3D-Speaker ERes2NetV2 speaker embedding"
        )
        self._session = _shared_session(str(model_path))
        self._backend = "eres2netv2_cuda"

    def extract_embedding(self, audio_pcm16: bytes | np.ndarray) -> np.ndarray | None:
        """Compute the L2-normalized ERes2NetV2 embedding for a speech window."""
        if self._session is None:
            return None
        audio_f32 = self._to_float32(audio_pcm16)
        if audio_f32.size < int(self.sample_rate * 0.12):
            return None
        feats = kaldi_fbank(audio_f32, self._fbank_mel)
        if feats.shape[0] == 0:
            return None
        feats -= feats.mean(axis=0, keepdims=True)  # model metadata: global mean
        emb = self._session.run(None, {"x": feats[None, :, :]})[0][0]
        return self._l2_normalize(np.asarray(emb, dtype=np.float32))

    def push_speech_frame(
        self,
        pcm16: bytes | np.ndarray,
        *,
        epoch: int = 0,
        is_speech: bool = True,
    ) -> SpeakerIDEvent | None:
        """Accumulate verified speech frames and evaluate on a rolling >=1.2s speech window."""
        if not is_speech or self._session is None:
            return None
        arr = self._to_float32(pcm16)
        if arr.size == 0 or float(np.sqrt(np.mean(arr * arr))) < 0.005:
            return None

        self._audio_buffer.append(arr)
        self._buffered_samples += arr.size
        self._samples_since_eval += arr.size

        # Trim rolling buffer to at most _eval_window_samples
        if self._buffered_samples > self._eval_window_samples:
            combined = np.concatenate(self._audio_buffer)[-self._eval_window_samples :]
            self._audio_buffer = [combined]
            self._buffered_samples = combined.size

        enroll_samples = max(
            self._window_samples,
            int(self.sample_rate * max(1.0, self.config.enroll_min_ms / 1000.0)),
        )
        min_required = (
            enroll_samples
            if not self.is_enrolled
            else min(self._eval_window_samples, int(self.sample_rate * 1.0))
        )
        if self._buffered_samples < min_required or self._samples_since_eval < self._window_samples:
            return None

        window = np.concatenate(self._audio_buffer)
        self._samples_since_eval = 0
        return self.verify_window(window, epoch=epoch)

    def enroll(self, audio_pcm16: bytes | np.ndarray, duration_ms: float | None = None) -> bool:
        """Explicitly enroll or EMA-update the primary speaker voiceprint."""
        arr = self._to_float32(audio_pcm16)
        emb = self.extract_embedding(arr)
        if emb is None:
            return False
        dur = duration_ms if duration_ms is not None else (arr.size / self.sample_rate) * 1000.0
        self._update_enrollment(emb, dur)
        return self.is_enrolled

    def verify_window(self, audio_pcm16: bytes | np.ndarray, epoch: int = 0) -> SpeakerIDEvent:
        """Evaluate cosine similarity against enrolled voiceprint or auto-enroll."""
        t0 = time.perf_counter_ns()
        arr = self._to_float32(audio_pcm16)
        dur_ms = (arr.size / self.sample_rate) * 1000.0
        emb = self.extract_embedding(arr)

        if emb is None:
            latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return SpeakerIDEvent(
                epoch=epoch,
                status="enrolling" if not self.is_enrolled else "uncertain",
                score=0.0,
                speaker_enrolled=self.is_enrolled,
                backend=self.backend,
                latency_ms=latency_ms,
            )

        if not self.is_enrolled:
            self._update_enrollment(emb, dur_ms)
            score = float(np.dot(emb, self._enrolled_embedding)) if self._enrolled_embedding is not None else 1.0
            status: SpeakerStatus = "same_speaker" if self.is_enrolled else "enrolling"
            latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return SpeakerIDEvent(
                epoch=epoch,
                status=status,
                score=round(score, 4),
                speaker_enrolled=self.is_enrolled,
                backend=self.backend,
                latency_ms=latency_ms,
            )

        assert self._enrolled_embedding is not None
        score = float(np.dot(emb, self._enrolled_embedding))
        if score >= self.config.same_speaker_threshold:
            status = "same_speaker"
            # Gently adapt enrolled voiceprint via EMA when clearly same speaker
            self._update_enrollment(emb, 0.0)
        elif score < self.config.different_speaker_threshold:
            status = "different_speaker"
        else:
            status = "uncertain"

        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return SpeakerIDEvent(
            epoch=epoch,
            status=status,
            score=round(score, 4),
            speaker_enrolled=True,
            backend=self.backend,
            latency_ms=latency_ms,
        )

    def _update_enrollment(self, emb: np.ndarray, duration_ms: float) -> None:
        if self._enrolled_embedding is None:
            self._enrolled_embedding = emb.copy()
        else:
            alpha = self.config.ema_alpha
            blended = (1.0 - alpha) * self._enrolled_embedding + alpha * emb
            self._enrolled_embedding = self._l2_normalize(blended)
        self._enrolled_ms += max(0.0, duration_ms)

    @staticmethod
    def _to_float32(pcm16: bytes | np.ndarray) -> np.ndarray:
        if isinstance(pcm16, (bytes, bytearray, memoryview)):
            return np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        arr = np.asarray(pcm16)
        if arr.dtype == np.int16:
            return arr.astype(np.float32) / 32768.0
        arr = arr.astype(np.float32, copy=False)
        if np.max(np.abs(arr), initial=0.0) > 1.5:
            return arr / 32768.0
        return arr

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-9:
            return vec.astype(np.float32)
        return (vec / norm).astype(np.float32)
