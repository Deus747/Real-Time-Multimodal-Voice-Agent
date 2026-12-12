"""Local GPU ASR through onnx-asr (default: NVIDIA Parakeet TDT 0.6B v2 English).

One ASR model serves both live partial captions and the final punctuated transcript. The ONNX
session is shared process-wide (one ~2.4 GB fp32 encoder on the GPU for Parakeet); every
StreamingASREngine instance only owns its per-session utterance buffer. The model is selected
by the directory's `config.json` (onnx-asr infers the layout), so the benchmark can swap
checkpoints without touching this module.

cuDNN picks kernels per input shape, so the first decode of a new length costs ~250-400 ms
on top of the ~60-150 ms steady-state decode. Audio is therefore zero-padded up to whole
`bucket_s` buckets and every bucket is pre-warmed once at startup.

Decode cost grows with utterance length (the TDT decoder steps once per emitted token), so a
long answer would make the end-of-turn decode the slowest stage. When the user pauses
mid-utterance and then continues, the session commits the transcript of the audio before that
pause as a fixed prefix (`commit_prefix`); later decodes only cover the audio after it.
`asr.segment_pause_ms` is kept above the fast-commit silence so only longer pauses split:
WER measurements on the YouTube fixtures showed that splitting at every 160 ms inter-word
pause costs ~0.8 points (boundary words get cut), while 320 ms stays within 0.2 points of a
single full-utterance decode and keeps the commit decode near 100 ms.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import resolve_repo_path
from backend.gpu import DOWNLOAD_HINT, cuda_provider, gpu_session_options, require_cuda

DEFAULT_PARAKEET_DIR = "models/asr/parakeet-tdt-0.6b-v2-onnx"
# The onnx-asr directory must be complete: encoder graph + external weights, decoder-joint,
# NeMo preprocessor, vocabulary and config.
_TRANSDUCER_FILES = (
    "config.json",
    "vocab.txt",
    "nemo128.onnx",
    "decoder_joint-model.onnx",
    "encoder-model.onnx",
    "encoder-model.onnx.data",
)
# Files each onnx-asr layout needs in its local directory, keyed by config.json model_type.
# Unknown layouts are left to onnx-asr's own loading error.
_MODEL_FILES = {
    "nemo-conformer-tdt": _TRANSDUCER_FILES,
    "nemo-conformer-aed": (
        "config.json",
        "vocab.txt",
        "decoder-model.onnx",
        "encoder-model.onnx",
        "encoder-model.onnx.data",
    ),
}
TAIL_PAD_S = 0.2

_shared_lock = threading.Lock()
_shared_models: dict[str, Any] = {}
_warmed_buckets: dict[str, set[int]] = {}


def _load_shared_model(model_dir: Path) -> Any:
    """Load (once per process) the onnx-asr model on CUDA, failing loudly if it cannot load."""
    key = str(model_dir)
    with _shared_lock:
        if key in _shared_models:
            return _shared_models[key]
        config_path = model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"ASR model is incomplete at {model_dir}: missing config.json; {DOWNLOAD_HINT}"
            )
        model_type = json.loads(config_path.read_text(encoding="utf-8")).get("model_type")
        missing = [name for name in _MODEL_FILES.get(model_type, ()) if not (model_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"ASR model ({model_type}) is incomplete at {model_dir}: "
                f"missing {', '.join(missing)}; {DOWNLOAD_HINT}"
            )
        try:
            import onnx_asr

            require_cuda()
            # No registry name: onnx-asr reads config.json and resolves the local layout.
            model = onnx_asr.load_model(
                None,
                str(model_dir),
                sess_options=gpu_session_options(host_threads=2),
                # Without pad_to_nc1d the Conformer depthwise Conv1d takes a ~2.8 s/run cuDNN
                # path on Blackwell; with it the encoder runs in ~60 ms.
                providers=[cuda_provider(cudnn_conv1d_pad_to_nc1d="1")],
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to load ASR model from {model_dir} on CUDA: {exc}") from exc
        _shared_models[key] = model
        _warmed_buckets.setdefault(key, set())
        return model


def _join(prefix: str, tail: str) -> str:
    return f"{prefix} {tail}".strip() if prefix else tail


class StreamingASREngine:
    """Per-session utterance buffer over the shared onnx-asr GPU model.

    - `accept_pcm16()` only buffers audio (safe to call on the event loop).
    - `transcribe()` decodes the current buffer without clearing it (live partials,
      speculative transcripts); call it off-loop.
    - `finalize()` decodes and clears the buffer.
    """

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_PARAKEET_DIR,
        *,
        sample_rate: int = 16000,
        bucket_s: float = 1.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.bucket_samples = max(1, int(round(bucket_s * self.sample_rate)))
        self.model_dir: Path = resolve_repo_path(model_dir)
        self._model = _load_shared_model(self.model_dir)
        self._lock = threading.Lock()  # guards the audio buffer
        self._decode_lock = threading.Lock()  # one GPU decode at a time (see transcribe)
        self._chunks: list[np.ndarray] = []
        self._num_samples = 0
        # Transcript of the audio before the last committed mid-utterance pause
        self._prefix_text = ""
        self._prefix_samples = 0

    @property
    def backend(self) -> str:
        return f"{self.model_dir.name.removesuffix('-onnx').replace('-', '_')}_cuda"

    @property
    def buffered_ms(self) -> float:
        return self._num_samples * 1000.0 / self.sample_rate

    @staticmethod
    def _to_float32(pcm16: bytes | np.ndarray) -> np.ndarray:
        if isinstance(pcm16, (bytes, bytearray, memoryview)):
            usable = len(pcm16) - (len(pcm16) % 2)
            if usable <= 0:
                return np.zeros(0, dtype=np.float32)
            return np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
        arr = np.asarray(pcm16)
        if arr.dtype == np.int16:
            return arr.astype(np.float32) / 32768.0
        return arr.astype(np.float32, copy=False)

    def accept_pcm16(self, pcm16: bytes | np.ndarray) -> None:
        """Append 16 kHz PCM16 audio to the current utterance buffer."""
        arr = self._to_float32(pcm16)
        if arr.size == 0:
            return
        with self._lock:
            self._chunks.append(arr)
            self._num_samples += arr.size

    def _snapshot(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.zeros(0, dtype=np.float32)
            if len(self._chunks) > 1:
                self._chunks = [np.concatenate(self._chunks)]
            return self._chunks[0]

    def _bucketed(self, audio: np.ndarray) -> np.ndarray:
        needed = audio.size + int(TAIL_PAD_S * self.sample_rate)
        target = math.ceil(needed / self.bucket_samples) * self.bucket_samples
        out = np.zeros(target, dtype=np.float32)
        out[: audio.size] = audio
        return out

    def _decode(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        text = self._model.recognize(self._bucketed(audio), sample_rate=self.sample_rate)
        return " ".join(str(text).split())

    def transcribe(self, is_stale: Callable[[], bool] | None = None) -> str:
        """Decode the buffered utterance so far without clearing it."""
        return self.transcribe_extent(is_stale)[0]

    def transcribe_extent(self, is_stale: Callable[[], bool] | None = None) -> tuple[str, int]:
        """Decode the utterance so far; returns (text, samples covered) for `commit_prefix`.

        Decodes are single-flight: live speech has many short pauses, and each one may start a
        speculative decode while a live-caption decode is still running. Running them
        concurrently on one GPU slowed every decode several-fold, so callers queue here
        instead, and a caller whose result is no longer wanted by the time its turn comes
        (`is_stale()` true: the user kept talking, or the utterance was reset) skips the
        decode entirely and gets ("", 0).
        """
        with self._decode_lock:
            if is_stale is not None and is_stale():
                return "", 0
            audio = self._snapshot()
            with self._lock:
                prefix_text, start = self._prefix_text, self._prefix_samples
            return _join(prefix_text, self._decode(audio[start:])), int(audio.size)

    def commit_prefix(self, text: str, extent: int) -> None:
        """Freeze `text` as the transcript of the first `extent` buffered samples.

        Called when the user resumes after a real pause whose transcript is already known, so
        that audio is never decoded again.
        """
        with self._lock:
            if self._prefix_samples < extent <= self._num_samples:
                self._prefix_text, self._prefix_samples = text, extent

    def finalize(self) -> str:
        """Decode the full buffered utterance, then clear the buffer."""
        with self._decode_lock:
            audio = self._snapshot()
            with self._lock:
                prefix_text, start = self._prefix_text, self._prefix_samples
            self.reset()
            return _join(prefix_text, self._decode(audio[start:]))

    def reset(self) -> None:
        with self._lock:
            self._chunks = []
            self._num_samples = 0
            self._prefix_text = ""
            self._prefix_samples = 0

    def warmup(self, max_seconds: float = 20.0) -> int:
        """Decode silence at every bucket length up to max_seconds (once per process).

        Returns the number of buckets warmed by this call.
        """
        key = str(self.model_dir)
        warmed = 0
        n_buckets = max(1, int(math.ceil(max_seconds * self.sample_rate / self.bucket_samples)))
        for idx in range(1, n_buckets + 1):
            with _shared_lock:
                done = idx in _warmed_buckets[key]
            if done:
                continue
            self._model.recognize(
                np.zeros(idx * self.bucket_samples, dtype=np.float32),
                sample_rate=self.sample_rate,
            )
            with _shared_lock:
                _warmed_buckets[key].add(idx)
            warmed += 1
        return warmed
