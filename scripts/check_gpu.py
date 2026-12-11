"""GPU, runtime provider, and self-contained local model cache diagnostic script."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def _enforce_local_env() -> dict[str, str]:
    env_map = {
        "MODELS_DIR": str(MODELS_DIR),
        "HF_HOME": str(MODELS_DIR / "hf_cache"),
        "HUGGINGFACE_HUB_CACHE": str(MODELS_DIR / "hf_cache" / "hub"),
        "TRANSFORMERS_CACHE": str(MODELS_DIR / "hf_cache" / "transformers"),
        "TORCH_HOME": str(MODELS_DIR / "torch_cache"),
        "XDG_CACHE_HOME": str(MODELS_DIR / "cache"),
    }
    for k, v in env_map.items():
        os.environ[k] = v
    return env_map


def check_nvidia_smi() -> dict[str, Any]:
    """Query nvidia-smi for GPU name, VRAM, driver, and CUDA version."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"available": False, "error": "nvidia-smi not found in PATH"}
    try:
        proc = subprocess.run(
            [
                nvsmi,
                "--query-gpu=name,memory.total,memory.free,memory.used,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        gpus: list[dict[str, Any]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append(
                    {
                        "name": parts[0],
                        "vram_total_mib": int(parts[1]),
                        "vram_free_mib": int(parts[2]),
                        "vram_used_mib": int(parts[3]),
                        "temperature_c": int(parts[4]),
                        "driver_version": parts[5],
                    }
                )
        return {"available": bool(gpus), "gpus": gpus}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def check_runtime_packages() -> dict[str, Any]:
    """Check core Python packages and ONNX Runtime execution providers."""
    info: dict[str, Any] = {"python": sys.version.split()[0]}
    try:
        import onnxruntime as ort

        info["onnxruntime"] = {
            "version": ort.__version__,
            "providers": ort.get_available_providers(),
        }
    except Exception as exc:
        info["onnxruntime"] = {"error": str(exc)}

    for pkg in ("mediapipe", "sherpa_onnx", "kokoro_onnx", "aiortc", "fastapi", "httpx", "soundfile"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            info[pkg] = f"missing ({exc})"
    return info


def check_models_inventory() -> dict[str, Any]:
    """Summarize files currently provisioned inside D:\\projects\\Wipro\\models\\."""
    expected = {
        "vad": MODELS_DIR / "vad" / "silero_vad.onnx",
        "face_landmarker": MODELS_DIR / "vision" / "face_landmarker.task",
        "speaker_eres2netv2": MODELS_DIR / "speaker" / "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
        "smart_turn_v3": MODELS_DIR / "turn" / "smart_turn_v3.onnx",
        "kokoro_onnx": MODELS_DIR / "tts" / "kokoro-v1.0.onnx",
        "kokoro_voices": MODELS_DIR / "tts" / "voices-v1.0.bin",
        "piper_ryan": MODELS_DIR / "tts" / "piper" / "vits-piper-en_US-ryan-medium-int8" / "en_US-ryan-medium.onnx",
        "parakeet_tdt": MODELS_DIR / "asr" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8" / "encoder.int8.onnx",
        "zipformer_partials": MODELS_DIR / "asr" / "sherpa-onnx-streaming-zipformer-en-2023-06-26" / "tokens.txt",
    }
    inventory: dict[str, Any] = {}
    for key, path in expected.items():
        inventory[key] = {
            "path": str(path.relative_to(REPO_ROOT)),
            "exists": path.is_file(),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.is_file() else 0.0,
        }
    return inventory


def main() -> int:
    env_map = _enforce_local_env()
    report = {
        "repo_root": str(REPO_ROOT),
        "local_env": env_map,
        "gpu": check_nvidia_smi(),
        "packages": check_runtime_packages(),
        "models": check_models_inventory(),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["gpu"].get("available") else 1


if __name__ == "__main__":
    raise SystemExit(main())
