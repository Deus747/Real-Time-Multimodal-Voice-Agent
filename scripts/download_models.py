"""Self-contained model provisioning script.

Downloads and verifies every local model the GPU-only voice pipeline needs:
Silero VAD v6, MediaPipe face landmarks, MobileCLIP2-S0 image embeddings,
ERes2NetV2 speaker embedding, Smart Turn v3.2 GPU, Parakeet TDT 0.6B v3
(onnx-asr), Kokoro TTS, the LFM3-VL-2B llama.cpp GGUF pair, and the repo-local
llama.cpp b13171 Windows CUDA binaries (models/bin/). Everything stays inside
<repo_root>/models/; user-home HuggingFace/Torch/XDG caches are never written.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
MODELS_DIR = REPO_ROOT / "models"

PARAKEET_DIR = "asr/parakeet-tdt-0.6b-v3-onnx"
PARAKEET_FILES = (
    "config.json",
    "vocab.txt",
    "nemo128.onnx",
    "decoder_joint-model.onnx",
    "encoder-model.onnx",
    "encoder-model.onnx.data",
)

LLAMA_BUILD = 13171
MIN_LLAMA_BUILD = 13171
LLAMA_SERVER_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/b{LLAMA_BUILD}/"
    f"llama-b{LLAMA_BUILD}-bin-win-cuda-13.5-x64.zip"
)
LLAMA_SERVER_ARCHIVE = f"bin/llama-b{LLAMA_BUILD}-bin-win-cuda-13.5-x64.zip"
LLAMA_CUDART_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/b{LLAMA_BUILD}/"
    "cudart-llama-bin-win-cuda-13.5-x64.zip"
)
LLAMA_CUDART_ARCHIVE = "bin/cudart-llama-bin-win-cuda-13.5-x64.zip"
LLAMA_CUDART_DLLS = ("cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll")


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
    tier: str  # "edge" (runtime pipeline) or "lfm3" (llama.cpp LLM weights)
    rel_path: str
    url: str
    min_bytes: int
    description: str
    required: bool = True
    verifier: str = "nonempty"
    archive_rel_path: str = ""  # when set, `url` is an archive extracted into rel_path's directory
    windows_only: bool = False


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        name="llama_server_cuda_b13171",
        tier="edge",
        rel_path="bin/llama-server.exe",
        archive_rel_path=LLAMA_SERVER_ARCHIVE,
        url=LLAMA_SERVER_URL,
        min_bytes=0,
        description="llama.cpp b13171 Windows CUDA 13.5 server + CUDA backend (repo-local llama-server.exe)",
        verifier="llama_server",
        windows_only=True,
    ),
    ModelSpec(
        name="llama_cudart_cuda_13_5",
        tier="edge",
        rel_path="bin/cudart64_13.dll",
        archive_rel_path=LLAMA_CUDART_ARCHIVE,
        url=LLAMA_CUDART_URL,
        min_bytes=0,
        description="CUDA 13.5 cuBLAS/cuDART runtime DLLs for the repo-local llama-server",
        verifier="llama_cudart",
        windows_only=True,
    ),
    ModelSpec(
        name="lfm3_vl_gguf_q8_0",
        tier="lfm3",
        rel_path="lfm3/LFM3-VL-2B-Q8_0.gguf",
        url="https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/LFM3-VL-2B-Q8_0.gguf",
        min_bytes=1_800_000_000,
        description="LFM3-VL-2B Q8_0 GGUF main weights for llama.cpp llama-server",
        verifier="gguf",
    ),
    ModelSpec(
        name="lfm3_vl_mmproj_f16",
        tier="lfm3",
        rel_path="lfm3/mmproj-LFM3-VL-2B-F16.gguf",
        url="https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/main/mmproj-LFM3-VL-2B-F16.gguf",
        min_bytes=350_000_000,
        description="LFM3-VL-2B F16 multimodal projector GGUF (vision tower bridge)",
        verifier="gguf",
    ),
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
        description="3D-Speaker ERes2NetV2 ONNX (192-D embedding, CUDAExecutionProvider)",
        verifier="gpu_speaker",
    ),
    ModelSpec(
        name="mobileclip2_s0",
        tier="edge",
        rel_path="vision/mobileclip2_s0.onnx",
        url="https://huggingface.co/felixhrdyn/mobileclip2-s0-onnx/resolve/main/vision_model.onnx",
        min_bytes=40_000_000,
        description="MobileCLIP2-S0 vision encoder ONNX (256x256 -> 512-D semantic keyframe embedding)",
        verifier="gpu_clip",
    ),
    ModelSpec(
        name="smart_turn_v3_gpu",
        tier="edge",
        rel_path="turn/smart_turn_v3_gpu.onnx",
        url="https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-gpu.onnx",
        min_bytes=30_000_000,
        description="Pipecat Smart Turn v3.2 FP32 ONNX semantic EOU model (CUDA)",
        verifier="gpu_smart_turn",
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
        name="parakeet_config",
        tier="edge",
        rel_path=f"{PARAKEET_DIR}/config.json",
        url="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/config.json",
        min_bytes=50,
        description="onnx-asr Parakeet TDT 0.6B v3 model config",
        verifier="json",
    ),
    ModelSpec(
        name="parakeet_vocab",
        tier="edge",
        rel_path=f"{PARAKEET_DIR}/vocab.txt",
        url="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/vocab.txt",
        min_bytes=80_000,
        description="Parakeet TDT 0.6B v3 sentencepiece vocabulary",
        verifier="nonempty",
    ),
    ModelSpec(
        name="parakeet_nemo128",
        tier="edge",
        rel_path=f"{PARAKEET_DIR}/nemo128.onnx",
        url="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/nemo128.onnx",
        min_bytes=100_000,
        description="Parakeet frontend 128-bin mel filterbank ONNX",
        verifier="onnx",
    ),
    ModelSpec(
        name="parakeet_decoder_joint",
        tier="edge",
        rel_path=f"{PARAKEET_DIR}/decoder_joint-model.onnx",
        url="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/decoder_joint-model.onnx",
        min_bytes=60_000_000,
        description="Parakeet TDT decoder + joint network ONNX",
        verifier="onnx",
    ),
    ModelSpec(
        name="parakeet_encoder_data",
        tier="edge",
        rel_path=f"{PARAKEET_DIR}/encoder-model.onnx.data",
        url="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.onnx.data",
        min_bytes=2_000_000_000,
        description="Parakeet encoder external FP32 weights (~2.4 GiB)",
        verifier="nonempty",
    ),
    ModelSpec(
        name="parakeet_encoder",
        tier="edge",
        rel_path=f"{PARAKEET_DIR}/encoder-model.onnx",
        url="https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main/encoder-model.onnx",
        min_bytes=35_000_000,
        description="Parakeet encoder graph (weights in encoder-model.onnx.data)",
        verifier="onnx_external",
    ),
]


def verify_llama_server() -> tuple[bool, str]:
    """Run models/bin/llama-server.exe --version and require the b13171 build or newer."""
    bin_dir = MODELS_DIR / "bin"
    exe = bin_dir / "llama-server.exe"
    cuda_backend = bin_dir / "ggml-cuda.dll"
    missing = [p.name for p in (exe, cuda_backend) if not p.is_file()]
    if missing:
        return False, f"missing in models/bin: {', '.join(missing)}"
    try:
        proc = subprocess.run(
            [str(exe), "--version"], capture_output=True, text=True, timeout=30, check=False
        )
    except Exception as exc:
        return False, f"llama-server --version failed: {exc}"
    output = f"{proc.stdout}\n{proc.stderr}".strip()
    if proc.returncode != 0:
        first = output.splitlines()[0] if output else ""
        return False, f"llama-server --version exited {proc.returncode}: {first}"
    match = re.search(r"build\s+(\d+)", output)
    if not match:
        return False, f"could not parse build number from: {output!r}"
    build = int(match.group(1))
    if build < MIN_LLAMA_BUILD:
        return False, f"llama.cpp build {build} < required {MIN_LLAMA_BUILD}"
    return True, f"llama.cpp build {build} (>= {MIN_LLAMA_BUILD}), CUDA backend present"


def verify_llama_cudart() -> tuple[bool, str]:
    """Check the CUDA 13.5 runtime DLL set extracted next to llama-server.exe."""
    bin_dir = MODELS_DIR / "bin"
    missing = [name for name in LLAMA_CUDART_DLLS if not (bin_dir / name).is_file()]
    if missing:
        return False, f"missing CUDA runtime DLLs in models/bin: {', '.join(missing)}"
    return True, "CUDA 13.5 runtime DLLs present (cudart64_13, cublas64_13, cublasLt64_13)"


def verify_artifact(spec: ModelSpec, path: Path) -> tuple[bool, str]:
    """Verify a downloaded artifact exists, meets size checks, and loads cleanly."""
    if spec.verifier == "llama_server":
        return verify_llama_server()

    if spec.verifier == "llama_cudart":
        return verify_llama_cudart()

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

        if spec.verifier == "onnx_external":
            data_path = Path(str(path) + ".data")
            if not data_path.is_file():
                return False, f"external weights missing: {data_path.name}"
            return True, f"onnx + external weights ok ({data_path.stat().st_size / (1024**3):.2f} GiB)"

        if spec.verifier == "gpu_speaker":
            import numpy as np

            from backend.gpu import create_gpu_session

            sess = create_gpu_session(path)
            embedding = sess.run(None, {"x": np.zeros((1, 200, 80), dtype=np.float32)})[0]
            if embedding.shape != (1, 192):
                return False, f"unexpected embedding shape {embedding.shape}"
            return True, f"CUDA ok (x=(1,200,80) -> embedding={tuple(embedding.shape)})"

        if spec.verifier == "gpu_smart_turn":
            import numpy as np

            from backend.gpu import create_gpu_session

            sess = create_gpu_session(path)
            prob = sess.run(None, {"input_features": np.zeros((1, 80, 800), dtype=np.float32)})[0]
            value = float(prob.reshape(-1)[0])
            if not 0.0 <= value <= 1.0:
                return False, f"output is not a probability: {value}"
            return True, f"CUDA ok (input_features=(1,80,800) -> p(turn_complete)={value:.3f})"

        if spec.verifier == "gpu_clip":
            import numpy as np

            from backend.gpu import create_gpu_session

            sess = create_gpu_session(path)
            input_name = sess.get_inputs()[0].name
            emb = sess.run(None, {input_name: np.zeros((1, 3, 256, 256), dtype=np.float32)})[0]
            if tuple(emb.shape) != (1, 512):
                return False, f"unexpected embedding shape {emb.shape}"
            return True, f"CUDA ok (pixel_values=(1,3,256,256) -> image_embeds={tuple(emb.shape)})"

        if spec.verifier == "json":
            json.loads(path.read_text(encoding="utf-8"))
            return True, "json ok"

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

        return True, f"ok ({size / (1024**2):.1f} MiB)"
    except Exception as exc:
        return False, f"verification error: {exc}"


def verify_kokoro_pair() -> tuple[bool, str]:
    """Verify Kokoro ONNX model + voices bundle initialize together on CUDA."""
    model_path = MODELS_DIR / "tts" / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "tts" / "voices-v1.0.bin"
    if not model_path.is_file() or not voices_path.is_file():
        return False, "kokoro files missing"
    try:
        from kokoro_onnx import Kokoro

        from backend.gpu import create_gpu_session

        sess = create_gpu_session(model_path)
        kokoro = Kokoro.from_session(sess, str(voices_path))
        voices = list(kokoro.get_voices()) if hasattr(kokoro, "get_voices") else []
        ep = sess.get_providers()[0] if sess.get_providers() else "unknown"
        return True, f"Kokoro initialized ({len(voices)} voices, provider={ep})"
    except Exception as exc:
        return False, f"Kokoro init failed: {exc}"


def verify_parakeet_engine() -> tuple[bool, str]:
    """Verify the Parakeet directory loads through the live onnx-asr GPU engine."""
    model_dir = MODELS_DIR / PARAKEET_DIR
    missing = [name for name in PARAKEET_FILES if not (model_dir / name).is_file()]
    if missing:
        return False, f"missing Parakeet files: {', '.join(missing)}"
    try:
        from backend.audio.asr import StreamingASREngine

        engine = StreamingASREngine(model_dir)
        return True, f"StreamingASREngine ready (backend={engine.backend})"
    except Exception as exc:
        return False, f"Parakeet engine load failed: {exc}"


def extract_zip_flat(zip_path: Path, target_dir: Path) -> list[str]:
    """Extract an archive's files (flattened by basename) into target_dir."""
    extracted: list[str] = []
    target_dir.mkdir(parents=True, exist_ok=True)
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
    """Stream a spec's file/archive into <repo_root>/models/ using an atomic .part file."""
    install_path = MODELS_DIR / spec.rel_path
    archive_path = MODELS_DIR / (spec.archive_rel_path or spec.rel_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    if not force:
        ok, msg = verify_artifact(spec, install_path)
        if ok:
            print(f"[SKIP] {spec.name}: already verified at {install_path.relative_to(REPO_ROOT)} ({msg})")
            return True
        if archive_path.is_file():
            print(f"[REDO] {spec.name}: existing artifact failed verification ({msg}); re-downloading...")

    part = archive_path.with_suffix(archive_path.suffix + ".part")
    print(f"[GET ] {spec.name} -> {archive_path.relative_to(REPO_ROOT)}")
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
        part.replace(archive_path)
        if spec.archive_rel_path:
            extracted = extract_zip_flat(archive_path, install_path.parent)
            print(
                f"[EXTR] {spec.name}: extracted {len(extracted)} files into "
                f"{install_path.parent.relative_to(REPO_ROOT)}/"
            )
        dt = time.perf_counter() - t0
        ok, msg = verify_artifact(spec, install_path)
        if not ok:
            print(f"[FAIL] {spec.name}: downloaded in {dt:.1f}s but verification failed: {msg}")
            return False
        if spec.archive_rel_path:
            archive_path.unlink(missing_ok=True)
        print(f"[OK  ] {spec.name}: {msg} ({dt:.1f}s)")
        return True
    except Exception as exc:
        if part.exists():
            part.unlink(missing_ok=True)
        level = "FAIL" if spec.required else "WARN"
        print(f"[{level}] {spec.name}: download error: {exc}")
        return False


def quiet_onnxruntime_logs() -> None:
    """Keep benign ONNX Runtime graph warnings off the provisioning output."""
    try:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify self-contained models in models/.")
    parser.add_argument(
        "--tier",
        choices=("edge", "lfm3", "all"),
        default="edge",
        help=(
            "edge (default): the full voice pipeline (VAD/ASR/turn/speaker/vision/TTS, LFM3-VL GGUF weights, "
            "and the b13171 llama.cpp Windows CUDA binaries); lfm3: LFM3-VL GGUF weights only; "
            "all: everything."
        ),
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if verified locally.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing local artifacts.")
    args = parser.parse_args(argv)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    gitkeep = MODELS_DIR / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.write_text("", encoding="utf-8")

    selected_tiers = {"lfm3"} if args.tier == "lfm3" else {"edge", "lfm3"}
    quiet_onnxruntime_logs()
    specs = [s for s in MODEL_SPECS if s.tier in selected_tiers]
    failures = 0

    for spec in specs:
        dest = MODELS_DIR / spec.rel_path
        if spec.windows_only and os.name != "nt":
            print(f"[SKIP] {spec.name}: Windows-only artifact (current platform: {sys.platform})")
            continue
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

    if "edge" in selected_tiers:
        for label, verifier in (("kokoro_pair", verify_kokoro_pair), ("parakeet_engine", verify_parakeet_engine)):
            ok, msg = verifier()
            print(f"[{'OK  ' if ok else 'FAIL'}] {label}: {msg}")
            if not ok:
                failures += 1

    print(f"HF_HOME={os.environ.get('HF_HOME')}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
