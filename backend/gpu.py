"""GPU-only ONNX Runtime sessions: every model in the voice pipeline runs on CUDAExecutionProvider.

There is deliberately no CPU execution-provider fallback: a missing CUDA runtime fails loudly at
load time instead of silently degrading latency. (ONNX Runtime still places the few ops the CUDA
EP lacks, e.g. shape arithmetic, on the host; that is graph glue, not model compute.)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

DOWNLOAD_HINT = "run setup.bat (or `python scripts/download_models.py`) to fetch the required models"

# Hardware floor of the CUDA 13 builds this pipeline ships with (onnxruntime-gpu CUDA 13 wheels and
# the llama.cpp CUDA 13.5 binaries): CUDA 13 needs an R580+ driver and dropped Maxwell, Pascal and
# Volta, so the oldest supported GPUs are Turing (RTX 20 / GTX 16 series, compute capability 7.5).
MIN_DRIVER_MAJOR = 580
MIN_COMPUTE_CAPABILITY = (7, 5)
# GPU memory used by the prewarmed pipeline plus one live session, measured on the RTX 5060 Ti
# (9.5 GB above an idle desktop): LFM3-VL Q8_0 with a 16k context, Parakeet fp32, Kokoro and the
# small perception models.
PIPELINE_VRAM_MIB = 9600

# Known CUDA/ONNX Runtime/llama.cpp failure messages -> the cause and the fix, in plain words.
# Ordered from most to least specific; matched case-insensitively against the error or log text.
_FAILURE_HINTS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("driver version is insufficient", "insufficient driver", "cudaerrorinsufficientdriver", "cuda error 35"),
        f"the NVIDIA driver is too old for CUDA 13; update the NVIDIA driver to version {MIN_DRIVER_MAJOR} or newer",
    ),
    (
        ("no kernel image", "cudaerrornokernelimagefordevice", "cuda error 209", "unsupported gpu architecture"),
        "this GPU generation is not supported by the CUDA 13 builds; an RTX 20 / GTX 16 series "
        "(compute capability 7.5) or newer NVIDIA GPU is required",
    ),
    (
        ("out of memory", "cudaerrormemoryallocation", "cuda error 2:", "failed to allocate", "unable to allocate"),
        f"the GPU ran out of memory; the pipeline needs about {PIPELINE_VRAM_MIB / 1024:.1f} GB of free VRAM, "
        "so close other GPU-heavy applications or use a GPU with 12 GB or more",
    ),
    (
        ("error loading model", "failed to load model", "invalid magic", "protobuf parsing failed"),
        "the model file is damaged or incomplete; delete it from models/ and re-run setup.bat to download it again",
    ),
    (
        ("no cuda-capable device", "cudaerrornodevice", "cuda error 100", "ggml_cuda_init: failed"),
        "CUDA cannot see an NVIDIA GPU; check that the GPU is connected and `nvidia-smi` lists it",
    ),
    (
        ("loadlibrary failed", "error 126", "could not locate", "cannot open shared object"),
        "the CUDA/cuDNN libraries could not be loaded; re-run setup.bat to reinstall "
        "onnxruntime-gpu[cuda,cudnn] and install the Microsoft Visual C++ 2015-2022 x64 Redistributable",
    ),
)

# Windows NTSTATUS exit codes of a process that could not start.
_EXIT_CODE_HINTS = {
    0xC0000135: "a DLL it needs is missing; install the Microsoft Visual C++ 2015-2022 x64 "
    "Redistributable and re-run setup.bat to restore the CUDA runtime DLLs in models/bin",
    0xC000007B: "a DLL it loaded is for the wrong architecture; re-run setup.bat to restore models/bin",
    0xC000001D: "this CPU lacks the instruction set (AVX2) the llama.cpp build requires",
}


def explain_gpu_failure(text: str = "", exit_code: int | None = None) -> str | None:
    """Plain-language cause and fix for a known GPU start-up failure, or None if unrecognized."""
    if exit_code is not None:
        hint = _EXIT_CODE_HINTS.get(exit_code & 0xFFFFFFFF)
        if hint:
            return hint
    lowered = text.lower()
    for needles, hint in _FAILURE_HINTS:
        if any(needle in lowered for needle in needles):
            return hint
    return None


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
            "ONNX Runtime has no CUDA provider, and this pipeline runs GPU-only: the CPU-only "
            "`onnxruntime` package is installed instead of (or on top of) onnxruntime-gpu. "
            "Fix: re-run setup.bat, which installs onnxruntime-gpu[cuda,cudnn] into .venv."
        )


def require_model_file(path: str | Path, label: str) -> Path:
    """Fail at load time with the missing model path instead of degrading silently at runtime."""
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"{label} weights not found: {model_path}; {DOWNLOAD_HINT}")
    return model_path


def create_gpu_session(model: str | Path | bytes, *, host_threads: int = 1, **cuda_options: str) -> Any:
    """InferenceSession pinned to CUDAExecutionProvider.

    Raises with the cause and the fix when CUDA is unavailable, including the case where ONNX
    Runtime would otherwise fall back to the CPU because the CUDA provider failed to initialize.
    """
    import onnxruntime as ort

    require_cuda()
    label = "in-memory model" if isinstance(model, bytes) else Path(model).name
    source = model if isinstance(model, bytes) else str(model)
    try:
        session = ort.InferenceSession(
            source,
            sess_options=gpu_session_options(host_threads=host_threads),
            providers=[cuda_provider(**cuda_options)],
        )
    except Exception as exc:
        reason = explain_gpu_failure(str(exc)) or "ONNX Runtime could not create the CUDA session"
        raise RuntimeError(f"Loading {label} on the GPU failed: {reason}. Details: {exc}") from exc
    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(
            f"Loading {label} on the GPU failed: the CUDA provider could not initialize and ONNX "
            f"Runtime fell back to the CPU. Usual causes: an NVIDIA driver older than "
            f"{MIN_DRIVER_MAJOR}, a GPU older than the RTX 20 / GTX 16 series, or missing CUDA/cuDNN "
            "DLLs. Run scripts/check_gpu.py for the exact problem."
        )
    return session
