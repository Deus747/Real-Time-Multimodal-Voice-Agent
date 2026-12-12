"""GPU-only ONNX Runtime sessions: every model in the voice pipeline runs on CUDAExecutionProvider.

There is deliberately no CPU execution-provider fallback: a missing CUDA runtime fails loudly at
load time instead of silently degrading latency. (ONNX Runtime still places the few ops the CUDA
EP lacks, e.g. shape arithmetic, on the host; that is graph glue, not model compute.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

DOWNLOAD_HINT = "run `python scripts/download_models.py` to fetch the required models"


def preload_cuda_onnx_dlls() -> None:
    """Preload site-packages CUDA/cuDNN DLLs before any ORT InferenceSession initializes."""
    try:
        import onnxruntime as _ort

        if hasattr(_ort, "preload_dlls"):
            _ort.preload_dlls()
    except Exception:
        pass


preload_cuda_onnx_dlls()


def cuda_provider(**options: str) -> tuple[str, dict[str, str]]:
    """CUDA EP entry with HEURISTIC cuDNN conv search unless overridden."""
    # HEURISTIC picks a kernel from cuDNN's rule table instead of timing every candidate, which
    # keeps first-run latency (including startup warmup) short and deterministic.
    return ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", **options})


def gpu_session_options(*, host_threads: int = 1) -> Any:
    """Session options for a GPU-bound model: a small, non-spinning host thread pool."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = int(host_threads)
    opts.inter_op_num_threads = 1
    # Busy-waiting host threads would steal cycles from the audio/VAD event loop between the
    # short GPU calls, so the few host ops sleep instead of spinning.
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return opts


def require_cuda() -> None:
    """Raise when onnxruntime cannot provide the CUDA execution provider."""
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            "CUDAExecutionProvider is unavailable; this pipeline runs GPU-only. "
            "Install onnxruntime-gpu[cuda,cudnn] and check scripts/check_gpu.py."
        )


def require_model_file(path: str | Path, label: str) -> Path:
    """Fail at load time with the missing model path instead of degrading silently at runtime."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"{label} weights not found: {model_path}; {DOWNLOAD_HINT}")
    return model_path


def create_gpu_session(model: str | Path | bytes, *, host_threads: int = 1, **cuda_options: str) -> Any:
    """InferenceSession pinned to CUDAExecutionProvider (raises if CUDA is unavailable)."""
    import onnxruntime as ort

    require_cuda()
    source = model if isinstance(model, bytes) else str(model)
    return ort.InferenceSession(
        source,
        sess_options=gpu_session_options(host_threads=host_threads),
        providers=[cuda_provider(**cuda_options)],
    )
