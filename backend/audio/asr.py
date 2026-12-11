"""Self-contained streaming local ASR using sherpa-onnx Zipformer English INT8."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import resolve_repo_path


class StreamingASREngine:
    """Incremental 16kHz PCM16 streaming ASR powered by sherpa-onnx Zipformer-EN-20M."""

    def __init__(
        self,
        model_dir: str | Path = "models/asr/sherpa-onnx-streaming-zipformer-en-2023-06-26",
        *,
        sample_rate: int = 16000,
        num_threads: int = 2,
        decoding_method: str = "modified_beam_search",
        max_active_paths: int = 4,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.num_threads = int(num_threads)
        self.decoding_method = str(decoding_method)
        self.max_active_paths = int(max_active_paths)
        self.model_dir: Path = self._resolve_asr_dir(resolve_repo_path(model_dir))
        self._lock = threading.Lock()
        self._recognizer: Any = None
        self._stream: Any = None
        self._backend: str = "unavailable"
        self._last_text: str = ""
        self._load_recognizer()

    @staticmethod
    def _resolve_asr_dir(base: Path) -> Path:
        if (base / "tokens.txt").is_file():
            return base
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / "tokens.txt").is_file():
                    return child
        fallback = base.parent / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
        if (fallback / "tokens.txt").is_file():
            return fallback
        return base

    def _pick_onnx(self, prefix: str, prefer_int8: bool = True) -> Path | None:
        if not self.model_dir.is_dir():
            return None
        matches = sorted(self.model_dir.glob(f"{prefix}*.onnx"))
        if not matches:
            return None
        if prefer_int8:
            for p in matches:
                if ".int8." in p.name:
                    return p
        for p in matches:
            if ".int8." not in p.name:
                return p
        return matches[0]

    def _load_recognizer(self) -> None:
        tokens = self.model_dir / "tokens.txt"
        encoder = self._pick_onnx("encoder-", prefer_int8=True)
        decoder = self._pick_onnx("decoder-", prefer_int8=False)
        joiner = self._pick_onnx("joiner-", prefer_int8=True)
        if not (tokens.is_file() and encoder and decoder and joiner):
            return
        try:
            import sherpa_onnx

            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                num_threads=self.num_threads,
                sample_rate=self.sample_rate,
                feature_dim=80,
                decoding_method=self.decoding_method,
                max_active_paths=self.max_active_paths,
                provider="cpu",
            )
            self._stream = self._recognizer.create_stream()
            self._backend = "sherpa_streaming_zipformer"
        except Exception:
            self._recognizer = None
            self._stream = None
            self._backend = "unavailable"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def is_ready(self) -> bool:
        return self._recognizer is not None and self._stream is not None

    @staticmethod
    def _to_float32(pcm16_bytes: bytes | np.ndarray) -> np.ndarray:
        if isinstance(pcm16_bytes, (bytes, bytearray, memoryview)):
            if not pcm16_bytes:
                return np.zeros(0, dtype=np.float32)
            usable = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
            if usable <= 0:
                return np.zeros(0, dtype=np.float32)
            return np.frombuffer(pcm16_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
        arr = np.asarray(pcm16_bytes, dtype=np.float32)
        if arr.dtype == np.int16 or np.max(np.abs(arr), initial=0.0) > 1.5:
            return arr / 32768.0
        return arr

    @staticmethod
    def _format_transcript(raw: str) -> str:
        text = " ".join(raw.strip().split())
        if not text:
            return ""
        if text.isupper():
            text = text.lower().capitalize()
            text = text.replace(" i ", " I ").replace(" i'", " I'")
        return text

    def accept_pcm16(self, pcm16_bytes: bytes | np.ndarray) -> str:
        """Feed 16kHz PCM16 audio incrementally and return the latest partial transcript."""
        arr = self._to_float32(pcm16_bytes)
        if arr.size == 0:
            return self._last_text
        with self._lock:
            if not self.is_ready:
                return self._last_text
            self._stream.accept_waveform(self.sample_rate, arr)
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
            self._last_text = self._format_transcript(str(self._recognizer.get_result(self._stream)))
            return self._last_text

    def finalize(self) -> str:
        """Flush tail padding, return final transcript, and reset stream for the next turn."""
        with self._lock:
            if not self.is_ready:
                text = self._last_text
                self._last_text = ""
                return text
            tail_zeros = np.zeros(int(self.sample_rate * 0.40), dtype=np.float32)
            self._stream.accept_waveform(self.sample_rate, tail_zeros)
            self._stream.input_finished()
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)
            final_text = self._format_transcript(str(self._recognizer.get_result(self._stream)))
            self._stream = self._recognizer.create_stream()
            self._last_text = ""
            return final_text

    def reset(self) -> None:
        """Immediately reset active ASR stream (e.g., on barge-in)."""
        with self._lock:
            self._last_text = ""
            if self._recognizer is not None:
                self._stream = self._recognizer.create_stream()
