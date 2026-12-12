"""Setup-time diagnosis of the GPU, CUDA runtime, llama-server and model files.

Prints one line per check and, for every problem, what failed, why, and how to fix it. The full
machine-readable report is written to models/cache/check_gpu.json. Exits 1 when the voice agent
cannot run on this machine.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MODELS_DIR = REPO_ROOT / "models"

PARAKEET_DIR = MODELS_DIR / "asr" / "parakeet-tdt-0.6b-v2-onnx"
MIN_LLAMA_BUILD = 13171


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
    """Query nvidia-smi for GPU name, VRAM, driver version and compute capability."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return {"available": False, "error": "nvidia-smi not found in PATH"}
    fields = ["name", "memory.total", "memory.free", "driver_version", "compute_cap"]
    try:
        proc = subprocess.run(
            [nvsmi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if proc.returncode != 0:
            # Drivers older than ~R510 do not know the compute_cap field.
            fields.pop()
            proc = subprocess.run(
                [nvsmi, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=False,
            )
        if proc.returncode != 0:
            return {"available": False, "error": (proc.stdout + proc.stderr).strip() or f"exit {proc.returncode}"}
        gpus: list[dict[str, Any]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < len(fields):
                continue
            gpu: dict[str, Any] = {
                "name": parts[0],
                "vram_total_mib": int(parts[1]),
                "vram_free_mib": int(parts[2]),
                "driver_version": parts[3],
            }
            if len(fields) == 5 and re.fullmatch(r"\d+\.\d+", parts[4]):
                gpu["compute_cap"] = parts[4]
            gpus.append(gpu)
        return {"available": bool(gpus), "gpus": gpus}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def check_cuda_session() -> dict[str, Any]:
    """Create a real CUDA session on the smallest model (Silero VAD), as the server will."""
    model = MODELS_DIR / "vad" / "silero_vad.onnx"
    if not model.is_file():
        return {"ok": False, "skipped": True, "error": f"{model.relative_to(REPO_ROOT)} is not downloaded yet"}
    try:
        from backend.gpu import create_gpu_session

        session = create_gpu_session(model)
        return {"ok": True, "providers": session.get_providers()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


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

    for pkg in ("mediapipe", "onnx_asr", "kokoro_onnx", "aiortc", "fastapi", "httpx", "av"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            info[pkg] = f"missing ({exc})"
    return info


def check_models_inventory() -> dict[str, Any]:
    """Summarize files currently provisioned inside <repo_root>/models/."""
    expected = {
        "silero_vad": MODELS_DIR / "vad" / "silero_vad.onnx",
        "face_landmarker": MODELS_DIR / "vision" / "face_landmarker.task",
        "mobileclip2_s0": MODELS_DIR / "vision" / "mobileclip2_s0.onnx",
        "speaker_eres2netv2": MODELS_DIR / "speaker" / "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
        "smart_turn_v3_gpu": MODELS_DIR / "turn" / "smart_turn_v3_gpu.onnx",
        "kokoro_onnx": MODELS_DIR / "tts" / "kokoro-v1.0.onnx",
        "kokoro_voices": MODELS_DIR / "tts" / "voices-v1.0.bin",
        "parakeet_config": PARAKEET_DIR / "config.json",
        "parakeet_vocab": PARAKEET_DIR / "vocab.txt",
        "parakeet_nemo128": PARAKEET_DIR / "nemo128.onnx",
        "parakeet_decoder_joint": PARAKEET_DIR / "decoder_joint-model.onnx",
        "parakeet_encoder": PARAKEET_DIR / "encoder-model.onnx",
        "parakeet_encoder_data": PARAKEET_DIR / "encoder-model.onnx.data",
        "lfm3_gguf_q8_0": MODELS_DIR / "lfm3" / "LFM3-VL-2B-Q8_0.gguf",
        "lfm3_mmproj_f16": MODELS_DIR / "lfm3" / "mmproj-LFM3-VL-2B-F16.gguf",
    }
    inventory: dict[str, Any] = {}
    for key, path in expected.items():
        inventory[key] = {
            "path": str(path.relative_to(REPO_ROOT)),
            "exists": path.is_file(),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.is_file() else 0.0,
        }
    return inventory


def check_llama_server() -> dict[str, Any]:
    """Resolve config.llm.llama_server_bin (or LLAMA_SERVER_BIN) and report its build."""
    info: dict[str, Any] = {
        "configured": None,
        "env_LLAMA_SERVER_BIN": os.environ.get("LLAMA_SERVER_BIN", "").strip() or None,
        "on_path": shutil.which("llama-server"),
        "resolved": None,
        "exists": False,
        "build": None,
        "min_build": MIN_LLAMA_BUILD,
        "ok": False,
    }
    try:
        from backend.config import get_config
        from backend.inference.llama_server import resolve_llama_server_bin

        config = get_config()
        configured = str(config.llm.llama_server_bin or "")
        info["configured"] = configured or None

        resolved = resolve_llama_server_bin(configured)
        if resolved is None:
            return info
        info["resolved"] = str(resolved)
        info["exists"] = resolved.is_file()
        if not info["exists"]:
            return info

        proc = subprocess.run(
            [str(resolved), "--version"], capture_output=True, text=True, timeout=30, check=False
        )
        output = f"{proc.stdout}\n{proc.stderr}".strip()
        info["version_output"] = output
        info["exit_code"] = proc.returncode
        match = re.search(r"build\s+(\d+)", output)
        if match:
            info["build"] = int(match.group(1))
        if proc.returncode == 0:
            # The CUDA backend must actually see the GPU, not just load.
            devices = subprocess.run(
                [str(resolved), "--list-devices"], capture_output=True, text=True, timeout=60, check=False
            )
            listing = f"{devices.stdout}\n{devices.stderr}".strip()
            info["devices_output"] = listing
            info["cuda_device"] = bool(re.search(r"^\s*CUDA\d+:", listing, re.MULTILINE))
        info["ok"] = (
            proc.returncode == 0
            and info["build"] is not None
            and info["build"] >= MIN_LLAMA_BUILD
            and bool(info.get("cuda_device"))
        )
    except Exception as exc:
        info["error"] = str(exc)
    return info


def diagnose(report: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Turn the raw report into (problems, warnings): what failed, why, and the fix."""
    from backend.gpu import MIN_COMPUTE_CAPABILITY, MIN_DRIVER_MAJOR, PIPELINE_VRAM_MIB, explain_gpu_failure

    problems: list[str] = []
    warnings: list[str] = []
    need_gb = PIPELINE_VRAM_MIB / 1024

    gpu = report["gpu"]
    if not gpu.get("available"):
        problems.append(
            f"No NVIDIA GPU detected ({gpu.get('error', 'nvidia-smi returned no GPU')}). This agent runs "
            f"only on an NVIDIA GPU. Fix: install the NVIDIA driver {MIN_DRIVER_MAJOR} or newer and check "
            "that `nvidia-smi` lists the GPU."
        )
    else:
        first = gpu["gpus"][0]
        name = first["name"]
        major = int(re.match(r"\d+", first["driver_version"]).group(0))
        if major < MIN_DRIVER_MAJOR:
            problems.append(
                f"NVIDIA driver {first['driver_version']} is too old: the bundled CUDA 13 libraries and "
                f"llama-server need driver {MIN_DRIVER_MAJOR} or newer. Fix: update the NVIDIA driver."
            )
        cap = first.get("compute_cap")
        if cap and tuple(int(x) for x in cap.split(".")) < MIN_COMPUTE_CAPABILITY:
            problems.append(
                f"{name} (compute capability {cap}) is not supported by CUDA 13, which dropped Maxwell, "
                "Pascal and Volta GPUs. Fix: use an RTX 20 / GTX 16 series or newer NVIDIA GPU."
            )
        total_gb = first["vram_total_mib"] / 1024
        free_gb = first["vram_free_mib"] / 1024
        if first["vram_total_mib"] < PIPELINE_VRAM_MIB:
            problems.append(
                f"{name} has {total_gb:.1f} GB of VRAM; the pipeline needs about {need_gb:.1f} GB (all models "
                "stay on the GPU). Fix: use a GPU with 12 GB or more."
            )
        elif first["vram_free_mib"] < PIPELINE_VRAM_MIB:
            warnings.append(
                f"Only {free_gb:.1f} GB of {total_gb:.1f} GB VRAM is free right now; the pipeline needs about "
                f"{need_gb:.1f} GB. Close GPU-heavy applications before starting the agent."
            )

    ort_info = report["packages"].get("onnxruntime", {})
    if "error" in ort_info:
        problems.append(f"onnxruntime-gpu is not installed ({ort_info['error']}). Fix: re-run setup.bat.")
    elif "CUDAExecutionProvider" not in ort_info.get("providers", []):
        problems.append(
            "ONNX Runtime has no CUDA provider: the CPU-only `onnxruntime` package is installed instead of "
            "onnxruntime-gpu. Fix: delete .venv and re-run setup.bat."
        )
    missing_pkgs = [k for k, v in report["packages"].items() if isinstance(v, str) and v.startswith("missing")]
    if missing_pkgs:
        problems.append(f"Python packages missing: {', '.join(missing_pkgs)}. Fix: re-run setup.bat.")

    cuda = report["cuda_session"]
    if not cuda.get("ok") and not cuda.get("skipped"):
        problems.append(f"A test model could not run on the GPU. {cuda['error']}")

    llama = report["llama_server"]
    if not llama.get("exists"):
        problems.append(
            "llama-server.exe (the LFM3-VL language model server) is missing. Fix: re-run setup.bat to "
            "download it into models/bin."
        )
    elif not llama.get("ok"):
        exit_code = llama.get("exit_code")
        output = f"{llama.get('version_output', '')}\n{llama.get('devices_output', '')}"
        reason = explain_gpu_failure(output, exit_code)
        if exit_code not in (None, 0):
            problems.append(
                f"llama-server.exe could not start (exit code {exit_code}): "
                f"{reason or llama.get('version_output') or 'no output'}."
            )
        elif llama.get("build") is None or llama["build"] < MIN_LLAMA_BUILD:
            problems.append(
                f"llama-server build {llama.get('build')} is older than the required b{MIN_LLAMA_BUILD}. "
                "Fix: delete models/bin and re-run setup.bat."
            )
        else:
            problems.append(
                "llama-server starts but its CUDA backend sees no GPU: "
                f"{reason or 'no CUDA device listed by --list-devices'}."
            )

    missing_models = [v["path"] for v in report["models"].values() if not v["exists"]]
    if missing_models:
        problems.append(f"Model files missing: {', '.join(missing_models)}. Fix: re-run setup.bat.")
    return problems, warnings


def main() -> int:
    env_map = _enforce_local_env()
    report: dict[str, Any] = {
        "repo_root": str(REPO_ROOT),
        "local_env": env_map,
        "gpu": check_nvidia_smi(),
        "packages": check_runtime_packages(),
        "llama_server": check_llama_server(),
        "models": check_models_inventory(),
    }
    report["cuda_session"] = check_cuda_session() if report["gpu"].get("available") else {"ok": False, "skipped": True}
    problems, warnings = diagnose(report)
    report["problems"], report["warnings"] = problems, warnings

    out = MODELS_DIR / "cache" / "check_gpu.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if report["gpu"].get("available"):
        g = report["gpu"]["gpus"][0]
        print(
            f"  GPU          {g['name']}, {g['vram_total_mib'] / 1024:.1f} GB VRAM "
            f"({g['vram_free_mib'] / 1024:.1f} GB free), compute capability {g.get('compute_cap', 'unknown')}"
        )
        print(f"  Driver       {g['driver_version']}")
    print(f"  Python       {report['packages']['python']}")
    print(f"  CUDA session {'ok' if report['cuda_session'].get('ok') else 'FAILED'}")
    llama = report["llama_server"]
    print(f"  llama-server {'build ' + str(llama['build']) if llama.get('build') else 'not usable'}"
          f"{', CUDA device found' if llama.get('cuda_device') else ''}")
    present = sum(1 for v in report["models"].values() if v["exists"])
    print(f"  Models       {present}/{len(report['models'])} present")
    print(f"  Full report  {out.relative_to(REPO_ROOT)}")
    for w in warnings:
        print(f"\n[WARNING] {w}")
    for p in problems:
        print(f"\n[PROBLEM] {p}")
    if not problems:
        print("\nAll checks passed.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
