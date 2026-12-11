"""Self-contained local ASR using NVIDIA Parakeet TDT 0.6B v3 INT8 + optional Zipformer live partials."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import resolve_repo_path

DEFAULT_PARAKEET_DIR = "models/asr/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
DEFAULT_ZIPFORMER_DIR = "models/asr/sherpa-onnx-streaming-zipformer-en-2023-06-26"


class StreamingASREngine:
    """Hybrid local ASR: Zipformer live partials during speech + Parakeet TDT 0.6B v3 final accuracy."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_PARAKEET_DIR,
        *,
        partial_model_dir: str | Path = DEFAULT_ZIPFORMER_DIR,
        sample_rate: int = 16000,
        num_threads: int = 4,
        decoding_method: str = "modified_beam_search",
        max_active_paths: int = 4,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.num_threads = int(num_threads)
        self.decoding_method = str(decoding_method)
        self.max_active_paths = int(max_active_paths)

        resolved_main = self._resolve_asr_dir(resolve_repo_path(model_dir))
        resolved_partial = self._resolve_asr_dir(resolve_repo_path(partial_model_dir))

        self.parakeet_dir: Path | None = resolved_main if self._is_parakeet_dir(resolved_main) else None
        if self.parakeet_dir is None:
            default_pk = self._resolve_asr_dir(resolve_repo_path(DEFAULT_PARAKEET_DIR))
            if self._is_parakeet_dir(default_pk):
                self.parakeet_dir = default_pk

        self.model_dir: Path = self.parakeet_dir or resolved_main
        self.partial_model_dir: Path = resolved_partial

        self._lock = threading.Lock()
        self._parakeet: Any = None
        self._recognizer: Any = None
        self._stream: Any = None
        self._utterance_chunks: list[np.ndarray] = []
        self._backend: str = "unavailable"
        self._last_text: str = ""
        self._load_recognizers()

    @staticmethod
    def _is_parakeet_dir(directory: Path) -> bool:
        return (
            directory.is_dir()
            and (directory / "tokens.txt").is_file()
            and ("parakeet" in directory.name.lower() or (directory / "encoder.int8.onnx").is_file())
        )

    @staticmethod
    def _resolve_asr_dir(base: Path) -> Path:
        if (base / "tokens.txt").is_file():
            return base
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / "tokens.txt").is_file():
                    return child
        return base

    @staticmethod
    def _pick_onnx(directory: Path, prefix: str, prefer_int8: bool = True) -> Path | None:
        if not directory.is_dir():
            return None
        matches = sorted(directory.glob(f"{prefix}*.onnx"))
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

    def _load_recognizers(self) -> None:
        try:
            import sherpa_onnx
        except Exception:
            self._backend = "unavailable"
            return

        # 1. Primary high-accuracy punctuated ASR: NVIDIA Parakeet TDT 0.6B v3 INT8
        if self.parakeet_dir is not None and self.parakeet_dir.is_dir():
            tokens = self.parakeet_dir / "tokens.txt"
            encoder = self._pick_onnx(self.parakeet_dir, "encoder", prefer_int8=True)
            decoder = self._pick_onnx(self.parakeet_dir, "decoder", prefer_int8=True)
            joiner = self._pick_onnx(self.parakeet_dir, "joiner", prefer_int8=True)
            if tokens.is_file() and encoder and decoder and joiner:
                try:
                    self._parakeet = sherpa_onnx.OfflineRecognizer.from_transducer(
                        encoder=str(encoder),
                        decoder=str(decoder),
                        joiner=str(joiner),
                        tokens=str(tokens),
                        num_threads=self.num_threads,
                        sample_rate=self.sample_rate,
                        feature_dim=80,
                        decoding_method="greedy_search",
                        model_type="nemo_transducer",
                        provider="cpu",
                    )
                except Exception:
                    self._parakeet = None

        # 2. Optional streaming Zipformer for live partial captions while speaking
        partial_dir = self.partial_model_dir
        if not (partial_dir / "tokens.txt").is_file() and not self._is_parakeet_dir(self.model_dir):
            partial_dir = self.model_dir
        if (partial_dir / "tokens.txt").is_file() and not self._is_parakeet_dir(partial_dir):
            tokens = partial_dir / "tokens.txt"
            encoder = self._pick_onnx(partial_dir, "encoder-", prefer_int8=True)
            decoder = self._pick_onnx(partial_dir, "decoder-", prefer_int8=False)
            joiner = self._pick_onnx(partial_dir, "joiner-", prefer_int8=True)
            if tokens.is_file() and encoder and decoder and joiner:
                try:
                    self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                        tokens=str(tokens),
                        encoder=str(encoder),
                        decoder=str(decoder),
                        joiner=str(joiner),
                        num_threads=min(2, self.num_threads),
                        sample_rate=self.sample_rate,
                        feature_dim=80,
                        decoding_method=self.decoding_method,
                        max_active_paths=self.max_active_paths,
                        provider="cpu",
                    )
                    self._stream = self._recognizer.create_stream()
                except Exception:
                    self._recognizer = None
                    self._stream = None

        if self._parakeet is not None and self._recognizer is not None:
            self._backend = "parakeet_tdt_0.6b_v3+zipformer_partials"
        elif self._parakeet is not None:
            self._backend = "parakeet_tdt_0.6b_v3"
        elif self._recognizer is not None:
            self._backend = "sherpa_streaming_zipformer"
        else:
            self._backend = "unavailable"

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def parakeet_ready(self) -> bool:
        return self._parakeet is not None

    @property
    def is_ready(self) -> bool:
        return self._parakeet is not None or (self._recognizer is not None and self._stream is not None)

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
            if self._parakeet is not None:
                self._utterance_chunks.append(arr)
            if self._recognizer is not None and self._stream is not None:
                self._stream.accept_waveform(self.sample_rate, arr)
                while self._recognizer.is_ready(self._stream):
                    self._recognizer.decode_stream(self._stream)
                self._last_text = self._format_transcript(str(self._recognizer.get_result(self._stream)))
            return self._last_text

    def finalize(self) -> str:
        """Run Parakeet TDT 0.6B v3 over full utterance (with Zipformer fallback) and reset state."""
        with self._lock:
            if not self.is_ready:
                text = self._last_text
                self._last_text = ""
                self._utterance_chunks.clear()
                return text

            parakeet_text = ""
            if self._parakeet is not None and self._utterance_chunks:
                audio = np.concatenate(self._utterance_chunks)
                # Append 200ms silence padding so final consonant/word decodes cleanly
                pad = np.zeros(int(self.sample_rate * 0.20), dtype=np.float32)
                full_audio = np.concatenate([audio, pad])
                stream = self._parakeet.create_stream()
                stream.accept_waveform(self.sample_rate, full_audio)
                self._parakeet.decode_stream(stream)
                parakeet_text = self._format_transcript(str(stream.result.text))

            zipformer_text = ""
            if self._recognizer is not None and self._stream is not None:
                tail_zeros = np.zeros(int(self.sample_rate * 0.40), dtype=np.float32)
                self._stream.accept_waveform(self.sample_rate, tail_zeros)
                self._stream.input_finished()
                while self._recognizer.is_ready(self._stream):
                    self._recognizer.decode_stream(self._stream)
                zipformer_text = self._format_transcript(str(self._recognizer.get_result(self._stream)))
                self._stream = self._recognizer.create_stream()

            self._utterance_chunks.clear()
            self._last_text = ""
            return parakeet_text or zipformer_text

    def reset(self) -> None:
        """Immediately reset active ASR state (e.g., on barge-in)."""
        with self._lock:
            self._utterance_chunks.clear()
            self._last_text = ""
            if self._recognizer is not None:
                self._stream = self._recognizer.create_stream()
