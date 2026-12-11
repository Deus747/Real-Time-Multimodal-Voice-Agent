"""Semantic End-of-Turn (EOU) detection: Smart Turn v3 ONNX + MediaPipe mouth_closed fusion."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from backend.config import TurnDetectorConfig, resolve_repo_path
from backend.core.events import FaceStateEvent, TurnCommitEvent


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
        self._output_name: str | None = None
        self._backend: str = "adaptive_av_silence"
        self._mel_fb = self._build_whisper_mel_fb(sample_rate=self.sample_rate, n_fft=400, n_mels=80)
        self._hann_win = np.hanning(400).astype(np.float32)
        self._load_onnx_backend()

    @property
    def backend(self) -> str:
        return self._backend

    def _load_onnx_backend(self) -> None:
        if not self.config.enabled:
            return
        model_path = resolve_repo_path(self.config.model_path)
        if not model_path.is_file():
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.log_severity_level = 3
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            inputs = sess.get_inputs()
            outputs = sess.get_outputs()
            if inputs:
                self._session = sess
                self._input_name = inputs[0].name
                self._output_name = outputs[0].name if outputs else None
                self._backend = "smart_turn_v3"
        except Exception:
            self._session = None
            self._backend = "adaptive_av_silence"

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
        silence_upper_ms = max(float(silence_threshold_ms) * 1.5, 200.0)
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

        onnx_prob: float | None = None
        if self._session is not None and audio_f32.size >= int(self.sample_rate * 0.25):
            onnx_prob = self._infer_onnx(audio_f32)

        silence_ratio = silence_duration_ms / max(1.0, float(silence_threshold_ms))
        heuristic_prob = max(0.0, min(1.0, 0.5 * silence_ratio))
        if face_present and mouth_closed and silence_duration_ms >= self.config.silence_ms_mouth_closed * 0.7:
            heuristic_prob = min(1.0, heuristic_prob + 0.25)
        elif face_present and not mouth_closed:
            # User still has mouth open mid-thought: require stronger silence
            heuristic_prob = max(0.0, heuristic_prob - 0.20)

        if onnx_prob is not None:
            # Fuse Smart Turn semantic probability with visual mouth closure cue
            visual_bias = 0.10 if (face_present and mouth_closed) else (-0.12 if face_present else 0.0)
            prob = max(0.0, min(1.0, onnx_prob + visual_bias))
            reason = "smart_turn_v3+av"
        else:
            prob = heuristic_prob
            reason = "av_mouth_closed_silence" if (face_present and mouth_closed) else "adaptive_silence"

        is_complete = bool(
            speech_duration_ms > 0.0
            and (
                (silence_duration_ms >= silence_threshold_ms and prob >= self.config.eou_threshold)
                or (onnx_prob is not None and prob >= 0.78 and silence_duration_ms >= 80.0)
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

    def _infer_onnx(self, audio_f32: np.ndarray) -> float | None:
        if self._session is None or self._input_name is None:
            return None
        try:
            inp_meta = self._session.get_inputs()[0]
            shape = inp_meta.shape
            if len(shape) == 3 and shape[1] == 80:
                n_frames = int(shape[2]) if isinstance(shape[2], int) else 800
                feats = self._extract_whisper_log_mel(audio_f32, n_frames=n_frames)
                outputs = self._session.run(None, {self._input_name: feats})
            elif len(shape) == 2 and (shape[1] is None or isinstance(shape[1], str) or shape[1] > 1000):
                target_len = shape[1] if isinstance(shape[1], int) else min(audio_f32.size, self.sample_rate * 8)
                buf = np.zeros((1, target_len), dtype=np.float32)
                tail = audio_f32[-target_len:]
                buf[0, -tail.size :] = tail
                outputs = self._session.run(None, {self._input_name: buf})
            else:
                return None

            raw_val = float(np.asarray(outputs[0]).reshape(-1)[0])
            if (self._output_name and "logit" in self._output_name.lower()) or raw_val < 0.0 or raw_val > 1.0:
                val = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, raw_val))))
            else:
                val = raw_val
            return max(0.0, min(1.0, val))
        except Exception:
            self._session = None
            self._backend = "adaptive_av_silence"
        return None

    def _extract_whisper_log_mel(self, audio_f32: np.ndarray, n_frames: int = 800) -> np.ndarray:
        hop = 160
        n_fft = 400
        target_samples = n_frames * hop
        buf = np.zeros(target_samples + n_fft, dtype=np.float32)
        tail = audio_f32[-target_samples:]
        buf[target_samples - tail.size : target_samples] = tail

        frames = np.lib.stride_tricks.as_strided(
            buf,
            shape=(n_frames, n_fft),
            strides=(buf.strides[0] * hop, buf.strides[0]),
        )
        mag = np.abs(np.fft.rfft(frames * self._hann_win, axis=1)) ** 2
        mel = self._mel_fb @ mag.T
        log_spec = np.log10(np.maximum(mel, 1e-10))
        log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec[None, :, :].astype(np.float32)

    @staticmethod
    def _build_whisper_mel_fb(sample_rate: int = 16000, n_fft: int = 400, n_mels: int = 80) -> np.ndarray:
        def hz_to_mel(hz: float) -> float:
            return 2595.0 * math.log10(1.0 + hz / 700.0)

        def mel_to_hz(mel: float) -> float:
            return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

        mel_pts = np.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2.0), n_mels + 2)
        hz_pts = np.array([mel_to_hz(float(m)) for m in mel_pts])
        bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
        fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
        for m in range(1, n_mels + 1):
            left, center, right = bins[m - 1], bins[m], bins[m + 1]
            if center > left:
                fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
            if right > center:
                fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
        return fb

    @staticmethod
    def _to_float32(pcm16: bytes | np.ndarray) -> np.ndarray:
        if isinstance(pcm16, (bytes, bytearray, memoryview)):
            return np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        arr = np.asarray(pcm16, dtype=np.float32)
        if arr.dtype == np.int16 or np.max(np.abs(arr), initial=0.0) > 1.5:
            return arr / 32768.0
        return arr
