"""Speaker continuity verification via 3D-Speaker ERes2NetV2 (sherpa-onnx) + spectral fallback."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from backend.config import SpeakerIDConfig, resolve_repo_path
from backend.core.events import SpeakerIDEvent, SpeakerStatus


class SpeakerContinuityTracker:
    """Tracks primary speaker voiceprint via EMA auto-enrollment and sliding-window similarity."""

    def __init__(
        self,
        config: SpeakerIDConfig | None = None,
        sample_rate: int = 16000,
    ) -> None:
        self.config = config or SpeakerIDConfig()
        self.sample_rate = int(sample_rate)
        self._extractor: Any = None
        self._backend: str = "mfcc_fallback"

        self._enrolled_embedding: np.ndarray | None = None
        self._enrolled_ms: float = 0.0
        self._audio_buffer: list[np.ndarray] = []
        self._buffered_samples: int = 0
        self._samples_since_eval: int = 0
        self._window_samples: int = max(
            int(self.sample_rate * 0.25),
            int(self.sample_rate * (self.config.window_ms / 1000.0)),
        )
        self._eval_window_samples: int = self._window_samples

        # Precompute 24-band mel filterbank for fast zero-dependency fallback
        self._n_fft = 512
        self._hop = 160
        self._mel_fb = self._build_mel_filterbank(
            sample_rate=self.sample_rate, n_fft=self._n_fft, n_mels=24
        )
        self._load_sherpa_backend()
        if self._extractor is not None:
            # ERes2NetV2 needs >=1.0-1.2s of active speech context for stable cosine >0.70
            self._eval_window_samples = max(self._window_samples, int(self.sample_rate * 1.2))

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_enrolled(self) -> bool:
        return self._enrolled_embedding is not None and self._enrolled_ms >= self.config.enroll_min_ms

    def _load_sherpa_backend(self) -> None:
        if not self.config.enabled:
            return
        model_path = resolve_repo_path(self.config.model_path)
        if not model_path.is_file():
            return
        try:
            import sherpa_onnx

            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(model_path),
                num_threads=self.config.num_threads,
                debug=False,
                provider="cpu",
            )
            extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            self._extractor = extractor
            self._backend = "sherpa_eres2netv2"
        except Exception:
            self._extractor = None
            self._backend = "mfcc_fallback"

    def reset(self) -> None:
        self._enrolled_embedding = None
        self._enrolled_ms = 0.0
        self._audio_buffer.clear()
        self._buffered_samples = 0
        self._samples_since_eval = 0

    def extract_embedding(self, audio_pcm16: bytes | np.ndarray) -> np.ndarray | None:
        """Compute L2-normalized speaker embedding for a speech window."""
        audio_f32 = self._to_float32(audio_pcm16)
        if audio_f32.size < int(self.sample_rate * 0.12):
            return None

        if self._extractor is not None:
            try:
                stream = self._extractor.create_stream()
                stream.accept_waveform(sample_rate=self.sample_rate, waveform=audio_f32)
                stream.input_finished()
                if self._extractor.is_ready(stream):
                    emb = np.asarray(self._extractor.compute(stream), dtype=np.float32)
                    return self._l2_normalize(emb)
            except Exception:
                self._extractor = None
                self._backend = "mfcc_fallback"

        return self._compute_fallback_embedding(audio_f32)

    def push_speech_frame(
        self,
        pcm16: bytes | np.ndarray,
        *,
        epoch: int = 0,
        is_speech: bool = True,
    ) -> SpeakerIDEvent | None:
        """Accumulate verified speech frames and evaluate on a rolling >=1.2s speech window."""
        if not is_speech:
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

        enroll_samples = (
            max(self._window_samples, int(self.sample_rate * max(1.0, self.config.enroll_min_ms / 1000.0)))
            if self._extractor is not None
            else max(self._window_samples, int(self.sample_rate * (self.config.enroll_min_ms / 1000.0)))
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
                backend=self._backend,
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
                backend=self._backend,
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
            backend=self._backend,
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

    def _compute_fallback_embedding(self, audio_f32: np.ndarray) -> np.ndarray:
        """Fast spectral + pitch-profile embedding for offline/no-weights execution."""
        rms = float(np.sqrt(np.mean(audio_f32 * audio_f32) + 1e-12))
        norm_audio = audio_f32 / max(rms, 1e-4)

        if norm_audio.size < self._n_fft:
            norm_audio = np.pad(norm_audio, (0, self._n_fft - norm_audio.size))

        # Frame audio into overlapping 512-sample windows
        num_frames = 1 + (norm_audio.size - self._n_fft) // self._hop
        strides = (norm_audio.strides[0] * self._hop, norm_audio.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            norm_audio, shape=(num_frames, self._n_fft), strides=strides
        )
        window = np.hanning(self._n_fft).astype(np.float32)
        power = (np.abs(np.fft.rfft(frames * window, axis=1)) ** 2).astype(np.float32)

        mel_spec = np.log1p(power @ self._mel_fb.T)
        mel_mean = np.mean(mel_spec, axis=0)
        mel_mean = mel_mean - np.mean(mel_mean)

        # Coarse pitch/periodicity histogram (lags corresponding to ~75Hz..450Hz)
        min_lag = max(16, int(self.sample_rate / 450))
        max_lag = min(norm_audio.size // 2, int(self.sample_rate / 75))
        pitch_bins = np.zeros(16, dtype=np.float32)
        if max_lag > min_lag + 16:
            seg = norm_audio[: min(norm_audio.size, 3200)]
            ac = np.correlate(seg, seg, mode="full")[seg.size - 1 :]
            ac0 = float(ac[0]) + 1e-9
            lags = ac[min_lag:max_lag] / ac0
            # Pool into 16 pitch bins
            chunks = np.array_split(lags, 16)
            pitch_bins = np.array([float(np.max(c)) if c.size else 0.0 for c in chunks], dtype=np.float32)
            pitch_bins = pitch_bins - np.mean(pitch_bins)

        emb = np.concatenate([mel_mean, pitch_bins * 2.0]).astype(np.float32)
        return self._l2_normalize(emb)

    @staticmethod
    def _build_mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> np.ndarray:
        def hz_to_mel(hz: float) -> float:
            return 2595.0 * np.log10(1.0 + hz / 700.0)

        def mel_to_hz(mel: float) -> float:
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        low_mel = hz_to_mel(80.0)
        high_mel = hz_to_mel(min(7600.0, sample_rate / 2.0))
        mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
        hz_points = np.array([mel_to_hz(float(m)) for m in mel_points])
        bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

        fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
        for m in range(1, n_mels + 1):
            f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
            if f_center > f_left:
                for k in range(f_left, f_center):
                    fb[m - 1, k] = (k - f_left) / (f_center - f_left)
            if f_right > f_center:
                for k in range(f_center, f_right):
                    fb[m - 1, k] = (f_right - k) / (f_right - f_center)
        return fb

    @staticmethod
    def _to_float32(pcm16: bytes | np.ndarray) -> np.ndarray:
        if isinstance(pcm16, (bytes, bytearray, memoryview)):
            return np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        arr = np.asarray(pcm16, dtype=np.float32)
        if arr.dtype == np.int16 or np.max(np.abs(arr), initial=0.0) > 1.5:
            return arr / 32768.0
        return arr

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-9:
            return vec.astype(np.float32)
        return (vec / norm).astype(np.float32)
