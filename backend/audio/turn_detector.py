"""Semantic End-of-Turn (EOU) detection: Smart Turn v3 on CUDA fused with the mouth-closure cue.

The model scores how likely the user's last 8 s of speech is a completed turn. The session calls
`evaluate()` from a worker thread only while the user is pausing, so its per-pause cost never
blocks audio; a high semantic probability can commit early (fast-commit threshold), while a
lip-visible open mouth biases the score down so mid-sentence pauses are not answered. A
deterministic silence upper bound guarantees a commit even if the model stays unsure.

The log-mel front end replicates `transformers.WhisperFeatureExtractor(chunk_length=8)` as
vendored by Pipecat (`pipecat/audio/turn/smart_turn/_whisper_features.py`, BSD-2-Clause, derived
from Hugging Face Transformers, Apache-2.0): last 8 s left-zero-padded, zero-mean/unit-variance
over the padded window, centered reflect-padded STFT with a periodic Hann window, Slaney mels.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from backend.config import TurnDetectorConfig, resolve_repo_path
from backend.core.events import FaceStateEvent, TurnCommitEvent
from backend.gpu import create_gpu_session, require_model_file

_N_FFT = 400
_HOP = 160
_N_MELS = 80
_WINDOW_S = 8


def _hz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    freq = np.atleast_1d(np.asarray(freq, dtype=np.float64))
    mels = 3.0 * freq / 200.0
    log_region = freq >= 1000.0
    mels[log_region] = 15.0 + np.log(freq[log_region] / 1000.0) * (27.0 / np.log(6.4))
    return mels


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    mels = np.atleast_1d(np.asarray(mels, dtype=np.float64))
    freq = 200.0 * mels / 3.0
    log_region = mels >= 15.0
    freq[log_region] = 1000.0 * np.exp((np.log(6.4) / 27.0) * (mels[log_region] - 15.0))
    return freq


def _slaney_mel_filterbank(sample_rate: int) -> np.ndarray:
    """(n_fft//2+1, n_mels) Slaney-normalized triangular filterbank (librosa/Whisper)."""
    n_bins = _N_FFT // 2 + 1
    mel_pts = np.linspace(_hz_to_mel_slaney(0.0)[0], _hz_to_mel_slaney(sample_rate / 2.0)[0], _N_MELS + 2)
    filter_freqs = _mel_to_hz_slaney(mel_pts)
    fft_freqs = np.linspace(0, sample_rate // 2, n_bins)
    filter_diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / filter_diff[:-1]
    up = slopes[:, 2:] / filter_diff[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    filters *= (2.0 / (filter_freqs[2 : _N_MELS + 2] - filter_freqs[:_N_MELS]))[None, :]
    return filters


class TurnDetector:
    """Detects completed user turns using Smart Turn v3 ONNX fused with visual mouth closure."""

    def __init__(
        self,
        config: TurnDetectorConfig | None = None,
        sample_rate: int = 16000,
    ) -> None:
        self.config = config or TurnDetectorConfig()
        self.sample_rate = int(sample_rate)
        self._session: Any = None
        self._input_name: str | None = None
        self._mel_fb = _slaney_mel_filterbank(self.sample_rate).astype(np.float32)
        self._hann_win = np.hanning(_N_FFT + 1)[:-1].astype(
            np.float32
        )  # periodic Hann (torch.hann_window)
        self._load_model()

    @property
    def backend(self) -> str:
        return "smart_turn_v3"

    def _load_model(self) -> None:
        if not self.config.enabled:
            raise RuntimeError(
                "TurnDetector is disabled in config; this pipeline requires Smart Turn v3 for "
                "end-of-turn detection. Set turn_detector.enabled: true."
            )
        model_path = require_model_file(
            resolve_repo_path(self.config.model_path), "Smart Turn v3"
        )
        self._session = create_gpu_session(model_path)
        inputs = self._session.get_inputs()
        if not inputs:
            raise RuntimeError(f"Smart Turn ONNX model has no inputs: {model_path}")
        self._input_name = inputs[0].name
        # Fixed (1, 80, 800) input: one warm run initializes every CUDA kernel it uses
        self._infer_onnx(np.zeros(self.sample_rate, dtype=np.float32))

    def evaluate(
        self,
        audio_pcm16: bytes | np.ndarray,
        *,
        silence_duration_ms: float,
        speech_duration_ms: float = 0.0,
        face_state: FaceStateEvent | None = None,
        epoch: int = 0,
        transcript_hint: str = "",
    ) -> TurnCommitEvent:
        """Decide whether the user has finished speaking or is only pausing mid-thought."""
        t0 = time.perf_counter_ns()
        face_present = bool(face_state.face_present) if face_state else False
        mouth_closed = (face_state.mouth_state == "mouth_closed") if face_state else True
        actively_speaking = (
            face_state.mouth_state == "actively_speaking" if face_present and face_state else False
        )

        # Fast short-circuit (<0.05 ms, no ONNX) before minimum pause duration
        if silence_duration_ms < 80.0:
            latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return TurnCommitEvent(
                epoch=epoch,
                is_turn_complete=False,
                probability=0.0,
                eou_reason="silence_below_min",
                audio_pcm16=b"",
                transcript_hint=transcript_hint,
                mouth_closed=mouth_closed,
                latency_ms=latency_ms,
            )

        pcm_bytes = (
            bytes(audio_pcm16)
            if isinstance(audio_pcm16, (bytes, bytearray, memoryview))
            else np.asarray(audio_pcm16, dtype=np.int16).tobytes()
        )

        if face_present:
            silence_threshold_ms = (
                self.config.silence_ms_mouth_closed
                if mouth_closed
                else self.config.silence_ms_mouth_open
            )
        else:
            silence_threshold_ms = self.config.silence_ms_default

        # Deterministic upper bound: commit immediately without letting ONNX stall the user
        silence_upper_ms = max(float(silence_threshold_ms) * 1.5, 320.0)
        if speech_duration_ms > 0.0 and silence_duration_ms >= silence_upper_ms:
            latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            return TurnCommitEvent(
                epoch=epoch,
                is_turn_complete=True,
                probability=0.95,
                eou_reason="silence_upper_bound",
                audio_pcm16=pcm_bytes,
                transcript_hint=transcript_hint,
                mouth_closed=mouth_closed,
                latency_ms=latency_ms,
            )

        audio_f32 = self._to_float32(audio_pcm16)
        onnx_prob = self._infer_onnx(audio_f32)

        # Fuse the semantic score with the visual cue: a closed mouth on camera is weak evidence
        # the user finished; actively moving lips are strong evidence they are still mid-thought,
        # while a still open mouth is a weaker "not finished" cue.
        if face_present and mouth_closed:
            visual_bias = 0.10
        elif actively_speaking:
            visual_bias = -0.16
        elif face_present:
            visual_bias = -0.10
        else:
            visual_bias = 0.0
        prob = max(0.0, min(1.0, onnx_prob + visual_bias))
        reason = "smart_turn_v3+av" if face_present else "smart_turn_v3"

        is_complete = bool(
            speech_duration_ms > 0.0
            and (
                (silence_duration_ms >= silence_threshold_ms and prob >= self.config.eou_threshold)
                or (
                    prob >= self.config.fast_commit_threshold
                    and silence_duration_ms >= self.config.fast_commit_silence_ms
                )
            )
        )

        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return TurnCommitEvent(
            epoch=epoch,
            is_turn_complete=is_complete,
            probability=round(float(prob), 4),
            eou_reason=reason,
            audio_pcm16=pcm_bytes if is_complete else b"",
            transcript_hint=transcript_hint,
            mouth_closed=mouth_closed,
            latency_ms=latency_ms,
        )

    def _infer_onnx(self, audio_f32: np.ndarray) -> float:
        if self._session is None or self._input_name is None:
            raise RuntimeError("Smart Turn model is not loaded")
        shape = self._session.get_inputs()[0].shape
        if len(shape) == 3 and shape[1] == _N_MELS:
            feats = self._extract_whisper_log_mel(audio_f32)
            outputs = self._session.run(None, {self._input_name: feats})
        elif len(shape) == 2 and (
            shape[1] is None or isinstance(shape[1], str) or shape[1] > 1000
        ):
            target_len = (
                shape[1] if isinstance(shape[1], int) else min(audio_f32.size, self.sample_rate * 8)
            )
            buf = np.zeros((1, target_len), dtype=np.float32)
            tail = audio_f32[-target_len:]
            buf[0, -tail.size :] = tail
            outputs = self._session.run(None, {self._input_name: buf})
        else:
            raise RuntimeError(f"Unexpected Smart Turn input shape: {shape}")

        # Smart Turn v3.x exports already apply the sigmoid even though the output tensor is
        # named "logits"; only squash values that are genuinely outside [0, 1].
        raw_val = float(np.asarray(outputs[0]).reshape(-1)[0])
        if raw_val < 0.0 or raw_val > 1.0:
            raw_val = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, raw_val))))
        return raw_val

    def _extract_whisper_log_mel(self, audio_f32: np.ndarray) -> np.ndarray:
        """(1, 80, 800) Whisper log-mel of the last 8 s, matching Smart Turn's training front end."""
        n_samples = self.sample_rate * _WINDOW_S
        x = np.zeros(n_samples, dtype=np.float32)
        tail = audio_f32[-n_samples:]
        x[n_samples - tail.size :] = tail
        x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)

        pad = _N_FFT // 2
        padded = np.pad(x, (pad, pad), mode="reflect")
        frames = sliding_window_view(padded, _N_FFT)[::_HOP]
        power = np.abs(np.fft.rfft(frames * self._hann_win, axis=-1)) ** 2
        log_spec = np.log10(
            np.maximum(np.float32(1e-10), power.astype(np.float32) @ self._mel_fb)
        ).T[:, :-1]
        log_spec = np.maximum(log_spec, log_spec.max() - np.float32(8.0))
        log_spec = (log_spec + np.float32(4.0)) / np.float32(4.0)
        return log_spec[None, :, :].astype(np.float32, copy=False)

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
