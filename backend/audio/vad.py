"""Acoustic VAD (TEN VAD / Silero VAD v6 ONNX with fast calibrated energy fallback)."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import VADConfig, resolve_repo_path
from backend.core.events import VADEvent, VADState


class VoiceActivityDetector:
    """Sub-millisecond 32ms-frame Voice Activity Detector with ONNX + energy fallback."""

    def __init__(
        self,
        config: VADConfig | None = None,
        sample_rate: int = 16000,
        frame_samples: int = 512,
    ) -> None:
        self.config = config or VADConfig()
        self.sample_rate = int(sample_rate)
        self.frame_samples = int(frame_samples)
        self.frame_duration_ms = (self.frame_samples / self.sample_rate) * 1000.0

        self._backend: str = "energy"
        self._session: Any = None
        self._input_names: list[str] = []
        self._state: np.ndarray | None = None
        self._context: np.ndarray | None = None
        self._context_size: int = 64 if self.sample_rate == 16000 else 32
        self._h: np.ndarray | None = None
        self._c: np.ndarray | None = None

        # Speech state machine
        self.state: VADState = "IDLE"
        self._agent_speaking: bool = False
        self._consecutive_speech_frames: int = 0
        self._speech_start_ms: float = 0.0
        self._speech_duration_ms: float = 0.0
        self._silence_duration_ms: float = 0.0
        self._elapsed_ms: float = 0.0

        # Calibrated spectral/RMS energy fallback state
        self._noise_floor_rms: float = 0.005
        self._speech_band_mask: np.ndarray | None = None
        self._hann_window = np.hanning(self.frame_samples).astype(np.float32)
        self._init_spectral_mask()
        self._load_onnx_backend()

    @property
    def backend(self) -> str:
        return self._backend

    def _init_spectral_mask(self) -> None:
        freqs = np.fft.rfftfreq(self.frame_samples, d=1.0 / self.sample_rate)
        self._speech_band_mask = (freqs >= 250.0) & (freqs <= 3600.0)

    def _load_onnx_backend(self) -> None:
        preferred = self.config.backend.lower()
        if preferred == "energy":
            return

        try:
            import onnxruntime as ort
        except Exception:
            return

        candidates: list[tuple[str, Path]] = []
        if preferred in ("auto", "ten_vad"):
            candidates.append(("ten_vad", resolve_repo_path(self.config.ten_vad_model)))
        if preferred in ("auto", "silero_v6", "silero"):
            candidates.append(("silero_v6", resolve_repo_path(self.config.silero_model)))

        for name, model_path in candidates:
            if not model_path.is_file():
                continue
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.log_severity_level = 3
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._session = session
                self._input_names = [inp.name for inp in session.get_inputs()]
                self._backend = name
                self.reset_states()
                return
            except Exception:
                self._session = None
                self._input_names = []

    def reset_states(self) -> None:
        self.state = "AGENT_SPEAKING" if self._agent_speaking else "IDLE"
        self._consecutive_speech_frames = 0
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0
        self._noise_floor_rms = 0.005
        if self._session is not None:
            if "state" in self._input_names:
                self._state = np.zeros((2, 1, 128), dtype=np.float32)
                self._context = np.zeros((1, self._context_size), dtype=np.float32)
            if "h" in self._input_names and "c" in self._input_names:
                self._h = np.zeros((2, 1, 64), dtype=np.float32)
                self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def set_agent_speaking(self, speaking: bool) -> None:
        self._agent_speaking = bool(speaking)
        if speaking and self.state == "IDLE":
            self.state = "AGENT_SPEAKING"
        elif not speaking and self.state == "AGENT_SPEAKING":
            self.state = "IDLE"

    def mark_interrupted(self) -> None:
        self._agent_speaking = False
        self.state = "INTERRUPTED"

    def process_frame(self, pcm16: bytes | np.ndarray, epoch: int = 0) -> VADEvent:
        """Score a single 32ms (512-sample @ 16kHz) PCM16 frame in <1ms."""
        t0 = time.perf_counter_ns()
        audio_f32 = self._to_float32(pcm16)

        if self._session is not None:
            prob = self._infer_onnx(audio_f32)
        else:
            prob = self._infer_energy(audio_f32)

        is_speech = self._update_state_machine(prob)
        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        return VADEvent(
            epoch=epoch,
            is_speech=is_speech,
            probability=round(float(prob), 4),
            state=self.state,
            speech_start_ms=self._speech_start_ms,
            speech_duration_ms=self._speech_duration_ms,
            silence_duration_ms=self._silence_duration_ms,
            backend=self._backend,
            latency_ms=latency_ms,
        )

    def _to_float32(self, pcm16: bytes | np.ndarray) -> np.ndarray:
        if isinstance(pcm16, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            arr = np.asarray(pcm16, dtype=np.float32)
            if arr.dtype == np.int16 or np.max(np.abs(arr), initial=0.0) > 1.5:
                arr = arr / 32768.0

        if arr.size < self.frame_samples:
            padded = np.zeros(self.frame_samples, dtype=np.float32)
            padded[: arr.size] = arr
            return padded
        if arr.size > self.frame_samples:
            return arr[: self.frame_samples]
        return arr

    def _infer_onnx(self, audio_f32: np.ndarray) -> float:
        try:
            x = audio_f32.reshape(1, -1)
            # Silero VAD v5/v6 expects 64-sample context (at 16kHz) prepended to 512-sample frame
            if "state" in self._input_names:
                if self._context is None:
                    self._context = np.zeros((1, self._context_size), dtype=np.float32)
                x_with_ctx = np.concatenate([self._context, x], axis=1)
                self._context = x_with_ctx[:, -self._context_size :]
                model_input = x_with_ctx
            else:
                model_input = x

            feeds: dict[str, Any] = {}
            for name in self._input_names:
                if name in ("input", "x", "audio"):
                    feeds[name] = model_input
                elif name == "sr":
                    feeds[name] = np.array(self.sample_rate, dtype=np.int64)
                elif name == "state":
                    if self._state is None:
                        self._state = np.zeros((2, 1, 128), dtype=np.float32)
                    feeds[name] = self._state
                elif name == "h":
                    if self._h is None:
                        self._h = np.zeros((2, 1, 64), dtype=np.float32)
                    feeds[name] = self._h
                elif name == "c":
                    if self._c is None:
                        self._c = np.zeros((2, 1, 64), dtype=np.float32)
                    feeds[name] = self._c

            outputs = self._session.run(None, feeds)
            prob = float(np.asarray(outputs[0]).reshape(-1)[0])
            if len(outputs) >= 2 and "state" in self._input_names:
                self._state = outputs[1]
            elif len(outputs) >= 3 and "h" in self._input_names:
                self._h, self._c = outputs[1], outputs[2]
            return max(0.0, min(1.0, prob))
        except Exception:
            self._session = None
            self._backend = "energy"
            return self._infer_energy(audio_f32)

    def _infer_energy(self, audio_f32: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(audio_f32 * audio_f32) + 1e-12))
        db = 20.0 * math.log10(max(rms, 1e-8))

        # Speech-band energy ratio via fast rfft
        windowed = audio_f32 * self._hann_window
        spec = np.abs(np.fft.rfft(windowed)) ** 2
        total_energy = float(np.sum(spec)) + 1e-12
        speech_energy = float(np.sum(spec[self._speech_band_mask]))
        band_ratio = speech_energy / total_energy

        # Adaptive noise floor only tracks quiet segments
        if rms < self._noise_floor_rms * 2.0:
            self._noise_floor_rms = 0.96 * self._noise_floor_rms + 0.04 * max(rms, 0.001)

        snr_ratio = rms / max(self._noise_floor_rms, 0.002)
        above_db = db > self.config.energy_threshold_db

        if not above_db and snr_ratio < 2.0:
            return max(0.0, min(0.30, snr_ratio * 0.1))

        # Smooth logistic score combining SNR, dB margin, and speech-band concentration
        db_margin = (db - self.config.energy_threshold_db) / 12.0
        band_boost = max(0.0, (band_ratio - 0.25) * 1.4)
        logit = db_margin + 0.45 * math.log1p(max(0.0, snr_ratio - 1.0)) + band_boost - 0.5
        prob = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, logit))))
        return float(prob)

    def _update_state_machine(self, prob: float) -> bool:
        self._elapsed_ms += self.frame_duration_ms
        is_active = prob >= self.config.threshold
        is_continuing = prob >= self.config.neg_threshold

        if is_active or (self.state in ("USER_SPEAKING", "PAUSE_EVAL") and is_continuing):
            self._consecutive_speech_frames += 1
            self._silence_duration_ms = 0.0
            if self.state in ("IDLE", "AGENT_SPEAKING", "INTERRUPTED"):
                if self._consecutive_speech_frames >= self.config.min_speech_frames:
                    self.state = "USER_SPEAKING"
                    self._speech_start_ms = self._elapsed_ms - (
                        self._consecutive_speech_frames * self.frame_duration_ms
                    )
                    self._speech_duration_ms = self._consecutive_speech_frames * self.frame_duration_ms
                    return True
                return False
            self.state = "USER_SPEAKING"
            self._speech_duration_ms += self.frame_duration_ms
            return True

        # Non-speech frame
        self._consecutive_speech_frames = 0
        if self.state in ("USER_SPEAKING", "PAUSE_EVAL"):
            self._silence_duration_ms += self.frame_duration_ms
            if self._silence_duration_ms >= self.config.min_silence_ms:
                self.state = "AGENT_SPEAKING" if self._agent_speaking else "IDLE"
                self._speech_duration_ms = 0.0
            else:
                self.state = "PAUSE_EVAL"
        elif self.state == "INTERRUPTED":
            self._silence_duration_ms += self.frame_duration_ms
            if self._silence_duration_ms >= self.config.min_silence_ms:
                self.state = "IDLE"
        else:
            self._silence_duration_ms += self.frame_duration_ms
            self.state = "AGENT_SPEAKING" if self._agent_speaking else "IDLE"

        return False
