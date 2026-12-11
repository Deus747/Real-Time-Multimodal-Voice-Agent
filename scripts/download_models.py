"""Self-contained model provisioning script.

Downloads and verifies all local edge models, TTS weights, GGUF omni weights,
and llama.cpp Windows CUDA binaries strictly inside <repo_root>/models/.
Never writes to user-home HuggingFace/Torch/XDG caches.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"


def enforce_local_cache_env() -> None:
    """Pin every ML cache directory inside <repo_root>/models/."""
    env_vars = {
        "MODELS_DIR": str(MODELS_DIR),
        "HF_HOME": str(MODELS_DIR / "hf_cache"),
        "HUGGINGFACE_HUB_CACHE": str(MODELS_DIR / "hf_cache" / "hub"),
        "TRANSFORMERS_CACHE": str(MODELS_DIR / "hf_cache" / "transformers"),
        "TORCH_HOME": str(MODELS_DIR / "torch_cache"),
        "XDG_CACHE_HOME": str(MODELS_DIR / "cache"),
    }
    for key, value in env_vars.items():
        os.environ[key] = value
        if key != "MODELS_DIR":
            Path(value).mkdir(parents=True, exist_ok=True)


enforce_local_cache_env()

import httpx  # noqa: E402


@dataclass(frozen=True)
class ModelSpec:
    name: str
    tier: str  # "edge" | "lfm3" | "bin"
    rel_path: str
    url: str
    min_bytes: int
    description: str
    required: bool = True
    verifier: str = "nonempty"


LLAMA_CPP_TAG = "b13146"

MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        name="silero_vad",
        tier="edge",
        rel_path="vad/silero_vad.onnx",
        url="https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
        min_bytes=1_000_000,
        description="Silero VAD ONNX (16kHz 512-sample frame acoustic VAD)",
        verifier="onnx",
    ),
    ModelSpec(
        name="face_landmarker",
        tier="edge",
        rel_path="vision/face_landmarker.task",
        url="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        min_bytes=2_500_000,
        description="MediaPipe FaceLandmarker FP16 (478 landmarks + 52 blendshapes + pose)",
        verifier="zip_or_task",
    ),
    ModelSpec(
        name="speaker_eres2netv2",
        tier="edge",
        rel_path="speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx",
        min_bytes=50_000_000,
        description="3D-Speaker ERes2NetV2 ONNX for sherpa-onnx speaker continuity",
        verifier="sherpa_speaker",
    ),
    ModelSpec(
        name="smart_turn_v3",
        tier="edge",
        rel_path="turn/smart_turn_v3.onnx",
        url="https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
        min_bytes=5_000_000,
        description="Pipecat Smart Turn v3.2 CPU INT8 ONNX semantic EOU model",
        required=False,
        verifier="onnx",
    ),
    ModelSpec(
        name="kokoro_onnx",
        tier="edge",
        rel_path="tts/kokoro-v1.0.onnx",
        url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx",
        min_bytes=250_000_000,
        description="Kokoro-82M v1.0 ONNX neural TTS model",
        verifier="onnx",
    ),
    ModelSpec(
        name="kokoro_voices",
        tier="edge",
        rel_path="tts/voices-v1.0.bin",
        url="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin",
        min_bytes=20_000_000,
        description="Kokoro v1.0 multi-speaker voice embeddings",
        verifier="nonempty",
    ),
    ModelSpec(
        name="piper_lessac_int8",
        tier="edge",
        rel_path="tts/piper/vits-piper-en_US-lessac-medium-int8.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-lessac-medium-int8.tar.bz2",
        min_bytes=18_000_000,
        description="Piper VITS en_US-lessac-medium INT8 ONNX (~85-120ms CPU fallback TTS)",
        required=False,
        verifier="piper_tar",
    ),
    ModelSpec(
        name="piper_ryan_int8",
        tier="edge",
        rel_path="tts/piper/vits-piper-en_US-ryan-medium-int8.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-ryan-medium-int8.tar.bz2",
        min_bytes=18_000_000,
        description="Piper VITS en_US-ryan-medium INT8 ONNX (male interviewer voice)",
        required=True,
        verifier="piper_tar",
    ),
    ModelSpec(
        name="zipformer_en_2023_06_26",
        tier="edge",
        rel_path="asr/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        min_bytes=250_000_000,
        description="sherpa-onnx Streaming Zipformer English (2023-06-26, high-accuracy INT8+beam)",
        required=True,
        verifier="asr_tar",
    ),
    ModelSpec(
        name="zipformer_en_20m",
        tier="edge",
        rel_path="asr/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2",
        min_bytes=100_000_000,
        description="sherpa-onnx Streaming Zipformer English 20M ASR (lightweight fallback)",
        required=False,
        verifier="asr_tar",
    ),
    ModelSpec(
        name="lfm3_omni_q8",
        tier="lfm3",
        rel_path="lfm3/LFM3-Omni-2B-Q8_0.gguf",
        url="https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/LFM3-Omni-2B-Q8_0.gguf",
        min_bytes=1_500_000_000,
        description="LiquidAI LFM3-Omni-2B Q8_0 GGUF (~1.85 GB)",
        required=False,
        verifier="gguf",
    ),
    ModelSpec(
        name="lfm3_mmproj_f16",
        tier="lfm3",
        rel_path="lfm3/mmproj-LFM3-Omni-2B-F16.gguf",
        url="https://huggingface.co/LiquidAI/LFM3-Omni-2B-GGUF/resolve/main/mmproj-LFM3-Omni-2B-F16.gguf",
        min_bytes=800_000_000,
        description="LiquidAI LFM3-Omni-2B multimodal projector F16 GGUF (~950 MB)",
        required=False,
        verifier="gguf",
    ),
    ModelSpec(
        name="llama_cpp_win_vulkan",
        tier="bin",
        rel_path=f"bin_vulkan/llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip",
        url=f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-vulkan-x64.zip",
        min_bytes=25_000_000,
        description=f"llama.cpp {LLAMA_CPP_TAG} Windows Vulkan x64 binaries (zero-JIT Blackwell support)",
        required=False,
        verifier="zip",
    ),
    ModelSpec(
        name="llama_cpp_win_cuda",
        tier="bin",
        rel_path=f"bin/llama-{LLAMA_CPP_TAG}-bin-win-cuda-12.4-x64.zip",
        url=f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/llama-{LLAMA_CPP_TAG}-bin-win-cuda-12.4-x64.zip",
        min_bytes=300_000_000,
        description=f"llama.cpp {LLAMA_CPP_TAG} Windows CUDA 12.4 x64 binaries",
        required=False,
        verifier="zip",
    ),
    ModelSpec(
        name="llama_cpp_cudart",
        tier="bin",
        rel_path=f"bin/cudart-llama-bin-win-cuda-12.4-x64.zip",
        url=f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_TAG}/cudart-llama-bin-win-cuda-12.4-x64.zip",
        min_bytes=300_000_000,
        description=f"llama.cpp {LLAMA_CPP_TAG} CUDA 12.4 runtime DLLs",
        required=False,
        verifier="zip",
    ),
]


def verify_artifact(spec: ModelSpec, path: Path) -> tuple[bool, str]:
    """Verify a downloaded artifact exists, meets size checks, and loads cleanly."""
    if not path.is_file():
        return False, "file missing"
    size = path.stat().st_size
    if size < spec.min_bytes:
        return False, f"file too small ({size} bytes < {spec.min_bytes})"

    try:
        if spec.verifier == "onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.log_severity_level = 3
            sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
            inputs = [i.name for i in sess.get_inputs()]
            return True, f"onnx ok (inputs={inputs})"

        if spec.verifier == "sherpa_speaker":
            import sherpa_onnx

            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(path),
                num_threads=1,
                debug=False,
                provider="cpu",
            )
            ext = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            return True, f"sherpa-onnx ok (dim={ext.dim})"

        if spec.verifier == "zip_or_task":
            if not zipfile.is_zipfile(path):
                return False, "invalid MediaPipe .task archive"
            with zipfile.ZipFile(path, "r") as zf:
                names = zf.namelist()
            return True, f"mediapipe .task ok ({len(names)} embedded files)"

        if spec.verifier == "gguf":
            with path.open("rb") as fh:
                magic = fh.read(4)
            if magic != b"GGUF":
                return False, f"invalid GGUF header: {magic!r}"
            return True, f"GGUF ok ({size / (1024**3):.2f} GiB)"

        if spec.verifier == "zip":
            if not zipfile.is_zipfile(path):
                return False, "invalid zip archive"
            return True, f"zip ok ({size / (1024**2):.1f} MiB)"

        if spec.verifier == "piper_tar":
            stem = path.name.replace(".tar.bz2", "")
            sub_dir = path.parent / stem
            onnx_files = list(sub_dir.glob("*.onnx")) if sub_dir.is_dir() else []
            if not onnx_files:
                return False, f"extracted Piper ONNX missing in {sub_dir}"
            onnx_file = onnx_files[0]
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.log_severity_level = 3
            ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
            return True, f"piper int8 onnx ok ({onnx_file.name}, {onnx_file.stat().st_size / (1024**2):.1f} MiB)"

        if spec.verifier == "asr_tar":
            stem = path.name.replace(".tar.bz2", "")
            sub_dir = path.parent / stem
            tokens = sub_dir / "tokens.txt"
            encoders = list(sub_dir.glob("encoder-*.onnx")) if sub_dir.is_dir() else []
            if not (tokens.is_file() and encoders):
                return False, f"extracted ASR files missing in {sub_dir}"
            return True, f"streaming zipformer ok ({len(list(sub_dir.glob('*.onnx')))} onnx files)"

        return True, f"ok ({size / (1024**2):.1f} MiB)"
    except Exception as exc:
        return False, f"verification error: {exc}"


def verify_kokoro_pair() -> tuple[bool, str]:
    """Verify Kokoro ONNX model + voices bundle initialize together."""
    model_path = MODELS_DIR / "tts" / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "tts" / "voices-v1.0.bin"
    if not model_path.is_file() or not voices_path.is_file():
        return False, "kokoro files missing"
    try:
        from kokoro_onnx import Kokoro

        kokoro = Kokoro(str(model_path), str(voices_path))
        voices = list(kokoro.get_voices()) if hasattr(kokoro, "get_voices") else []
        return True, f"Kokoro initialized ({len(voices)} voices)"
    except Exception as exc:
        return False, f"Kokoro init failed: {exc}"


def extract_zip_flat(zip_path: Path, target_dir: Path) -> list[str]:
    """Extract binaries/DLLs from a llama.cpp release archive into models/bin/."""
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            filename = Path(member.filename).name
            if not filename:
                continue
            dest = target_dir / filename
            with zf.open(member, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(filename)
    return extracted


def download_file(spec: ModelSpec, force: bool = False) -> bool:
    """Stream a file directly into <repo_root>/models/ using an atomic .part file."""
    dest = MODELS_DIR / spec.rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.is_file() and not force:
        ok, msg = verify_artifact(spec, dest)
        if ok:
            print(f"[SKIP] {spec.name}: already verified at {dest.relative_to(REPO_ROOT)} ({msg})")
            return True
        print(f"[REDO] {spec.name}: existing file failed verification ({msg}); re-downloading...")

    part = dest.with_suffix(dest.suffix + ".part")
    print(f"[GET ] {spec.name} -> {dest.relative_to(REPO_ROOT)}")
    print(f"       URL: {spec.url}")

    t0 = time.perf_counter()
    try:
        timeout = httpx.Timeout(connect=20.0, read=120.0, write=20.0, pool=20.0)
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            with client.stream("GET", spec.url) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                written = 0
                last_pct = -10
                with part.open("wb") as out:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        out.write(chunk)
                        written += len(chunk)
                        if total > 0:
                            pct = int((written * 100) / total)
                            if pct >= last_pct + 20:
                                last_pct = pct
                                print(
                                    f"       ... {pct:3d}% ({written / (1024**2):.1f} / {total / (1024**2):.1f} MiB)",
                                    flush=True,
                                )
        part.replace(dest)
        if spec.verifier in ("piper_tar", "asr_tar"):
            import tarfile

            with tarfile.open(dest, "r:bz2") as tf:
                tf.extractall(dest.parent)
            print(f"[EXTR] {spec.name}: extracted into {dest.parent.relative_to(REPO_ROOT)}/")
        dt = time.perf_counter() - t0
        ok, msg = verify_artifact(spec, dest)
        if not ok:
            print(f"[FAIL] {spec.name}: downloaded in {dt:.1f}s but verification failed: {msg}")
            return False
        print(f"[OK  ] {spec.name}: {msg} ({dt:.1f}s)")
        return True
    except Exception as exc:
        if part.exists():
            part.unlink(missing_ok=True)
        level = "FAIL" if spec.required else "WARN"
        print(f"[{level}] {spec.name}: download error: {exc}")
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify self-contained models in models/.")
    parser.add_argument(
        "--tier",
        choices=("edge", "lfm3", "bin", "all"),
        default="edge",
        help="Which model tier to fetch: edge (VAD/Face/Speaker/Turn/Kokoro), lfm3 (GGUF), bin (llama.cpp CUDA), or all.",
    )
    parser.add_argument("--include-lfm3", action="store_true", help="Also download LFM3-Omni-2B GGUF weights.")
    parser.add_argument("--include-bin", action="store_true", help="Also download & extract llama.cpp Windows CUDA binaries.")
    parser.add_argument("--force", action="store_true", help="Re-download even if verified locally.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing local artifacts.")
    args = parser.parse_args(argv)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    gitkeep = MODELS_DIR / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.write_text("", encoding="utf-8")

    selected_tiers = {"edge"} if args.tier == "edge" else ({args.tier} if args.tier != "all" else {"edge", "lfm3", "bin"})
    if args.include_lfm3:
        selected_tiers.add("lfm3")
    if args.include_bin:
        selected_tiers.add("bin")

    specs = [s for s in MODEL_SPECS if s.tier in selected_tiers]
    failures = 0

    for spec in specs:
        dest = MODELS_DIR / spec.rel_path
        if args.verify_only:
            ok, msg = verify_artifact(spec, dest)
            status = "OK  " if ok else ("FAIL" if spec.required else "MISS")
            print(f"[{status}] {spec.name} ({dest.relative_to(REPO_ROOT)}): {msg}")
            if not ok and spec.required:
                failures += 1
            continue

        ok = download_file(spec, force=args.force)
        if not ok and spec.required:
            failures += 1
        elif ok and spec.tier == "bin" and dest.suffix == ".zip":
            extract_dir = dest.parent
            extracted = extract_zip_flat(dest, extract_dir)
            print(f"[EXTR] {spec.name}: extracted {len(extracted)} files into {extract_dir.relative_to(REPO_ROOT)}/")

    if "edge" in selected_tiers:
        k_ok, k_msg = verify_kokoro_pair()
        print(f"[{'OK  ' if k_ok else 'FAIL'}] kokoro_pair: {k_msg}")
        if not k_ok:
            failures += 1

    print(f"HF_HOME={os.environ.get('HF_HOME')}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
