"""Silero VAD v6 on CUDA, scoring one 32 ms (512-sample @ 16 kHz) frame per call.

The detector runs on the audio path ahead of everything else: its hysteresis state machine
starts/stops the barge-in onset gate and the end-of-turn silence clock. Steady-state scoring
costs a few milliseconds per 32 ms frame, including the GPU dispatch.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from backend.config import VADConfig, resolve_repo_path
from backend.core.events import VADEvent, VADState
from backend.gpu import create_gpu_session, require_model_file


class VoiceActivityDetector:
    """Silero VAD v6 speech/non-speech classifier with a thresholded hysteresis state machine."""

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

        self._session: Any = None
        self._state: np.ndarray | None = None
        self._context: np.ndarray | None = None
        # Silero v5/v6 conditions each 512-sample frame on the previous 64 samples (32 at 8 kHz)
        self._context_size: int = 64 if self.sample_rate == 16000 else 32
        self._sr_tensor: np.ndarray = np.array(self.sample_rate, dtype=np.int64)
        self._input_buf: np.ndarray = np.zeros(
            (1, self._context_size + self.frame_samples), dtype=np.float32
        )

        # Speech state machine
        self.state: VADState = "IDLE"
        self._agent_speaking: bool = False
        self._consecutive_speech_frames: int = 0
        self._speech_duration_ms: float = 0.0
        self._silence_duration_ms: float = 0.0

        self._load_model()

    @property
    def backend(self) -> str:
        return "silero_v6"

    def _load_model(self) -> None:
        model_path = require_model_file(
            resolve_repo_path(self.config.silero_model), "Silero VAD"
        )
        self._session = create_gpu_session(model_path)
        self.reset_states()
        # The first CUDA runs initialize kernels (~0.4 s) and ramp GPU clocks; keep that off live audio
        warmup_frame = np.zeros(self.frame_samples, dtype=np.float32)
        for _ in range(3):
            self._infer_onnx(warmup_frame)
        self.reset_states()

    def reset_states(self) -> None:
        """Reset the hysteresis state and Silero's recurrent state."""
        self.state = "AGENT_SPEAKING" if self._agent_speaking else "IDLE"
        self._consecutive_speech_frames = 0
        self._speech_duration_ms = 0.0
        self._silence_duration_ms = 0.0
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def set_agent_speaking(self, speaking: bool) -> None:
        """Tell the detector whether reply audio is playing."""
        self._agent_speaking = bool(speaking)
        if speaking and self.state == "IDLE":
            self.state = "AGENT_SPEAKING"
        elif not speaking and self.state == "AGENT_SPEAKING":
            self.state = "IDLE"

    def mark_interrupted(self) -> None:
        """Mark a barge-in: the agent is no longer speaking."""
        self._agent_speaking = False
        self.state = "INTERRUPTED"

    def process_frame(self, pcm16: bytes | np.ndarray, epoch: int = 0) -> VADEvent:
        """Score one 32 ms PCM16 frame and advance the speech state machine."""
        t0 = time.perf_counter_ns()
        audio_f32 = self._to_float32(pcm16)
        prob = self._infer_onnx(audio_f32)
        is_speech = self._update_state_machine(prob)
        latency_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        return VADEvent(
            epoch=epoch,
            is_speech=is_speech,
            probability=round(float(prob), 4),
            state=self.state,
            speech_duration_ms=self._speech_duration_ms,
            silence_duration_ms=self._silence_duration_ms,
            latency_ms=latency_ms,
        )

    def _to_float32(self, pcm16: bytes | np.ndarray) -> np.ndarray:
        if isinstance(pcm16, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            arr = np.asarray(pcm16)
            if arr.dtype == np.int16:
                arr = arr.astype(np.float32) / 32768.0
            else:
                arr = arr.astype(np.float32, copy=False)
                if np.max(np.abs(arr), initial=0.0) > 1.5:
                    arr = arr / 32768.0

        if arr.size < self.frame_samples:
            padded = np.zeros(self.frame_samples, dtype=np.float32)
            padded[: arr.size] = arr
            return padded
        if arr.size > self.frame_samples:
            return arr[: self.frame_samples]
        return arr

    def _infer_onnx(self, audio_f32: np.ndarray) -> float:
        assert self._context is not None and self._state is not None
        n = audio_f32.size
        if n == self.frame_samples:
            self._input_buf[0, : self._context_size] = self._context[0]
            self._input_buf[0, self._context_size :] = audio_f32
            x_with_ctx = self._input_buf
            self._context[0] = self._input_buf[0, -self._context_size :]
        else:
            x = audio_f32.reshape(1, -1)
            x_with_ctx = np.concatenate([self._context, x], axis=1)
            self._context = x_with_ctx[:, -self._context_size :].copy()
        outputs = self._session.run(
            None,
            {
                "input": x_with_ctx,
                "state": self._state,
                "sr": self._sr_tensor,
            },
        )
        self._state = outputs[1]
        prob = float(np.asarray(outputs[0]).reshape(-1)[0])
        return max(0.0, min(1.0, prob))

    def _update_state_machine(self, prob: float) -> bool:
        is_active = prob >= self.config.threshold
        # A lower release threshold bridges the low-confidence dips inside natural speech, so
        # the utterance does not fragment into alternating speech/silence frames.
        is_continuing = prob >= self.config.neg_threshold

        if is_active or (self.state in ("USER_SPEAKING", "PAUSE_EVAL") and is_continuing):
            self._consecutive_speech_frames += 1
            self._silence_duration_ms = 0.0
            if self.state in ("IDLE", "AGENT_SPEAKING", "INTERRUPTED"):
                # Require a couple of consecutive active frames to reject single-frame transients
                if self._consecutive_speech_frames >= self.config.min_speech_frames:
                    self.state = "USER_SPEAKING"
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
