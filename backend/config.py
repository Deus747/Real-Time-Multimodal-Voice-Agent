"""Typed application configuration (config/default.yaml) and repo-local model cache setup."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = REPO_ROOT / "models"
DEFAULT_CONFIG_PATH: Path = REPO_ROOT / "config" / "default.yaml"
# Optional overlay file merged over default.yaml (e.g. config/docker.yaml in docker-compose)
CONFIG_ENV_VAR = "VOICE_AGENT_CONFIG"


def ensure_local_model_env() -> dict[str, str]:
    """Force all model and ML library caches to stay strictly inside <repo_root>/models/."""
    env_map = {
        "MODELS_DIR": str(MODELS_DIR),
        "HF_HOME": str(MODELS_DIR / "hf_cache"),
        "HUGGINGFACE_HUB_CACHE": str(MODELS_DIR / "hf_cache" / "hub"),
        "TRANSFORMERS_CACHE": str(MODELS_DIR / "hf_cache" / "transformers"),
        "TORCH_HOME": str(MODELS_DIR / "torch_cache"),
        "XDG_CACHE_HOME": str(MODELS_DIR / "cache"),
    }
    for key, value in env_map.items():
        os.environ[key] = value
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    return env_map


def resolve_repo_path(path_str: str | Path) -> Path:
    """Resolve a repo-relative path against REPO_ROOT; absolute paths pass through."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


class AudioConfig(BaseModel):
    input_sample_rate: int = 16000
    frame_samples: int = 512


class VADConfig(BaseModel):
    silero_model: str = "models/vad/silero_vad.onnx"
    threshold: float = 0.50
    neg_threshold: float = 0.35
    min_speech_frames: int = 2
    min_silence_ms: int = 140


class SpeakerIDConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"
    enroll_min_ms: int = 600
    ema_alpha: float = 0.25
    window_ms: int = 320
    same_speaker_threshold: float = 0.55
    different_speaker_threshold: float = 0.45


class TurnDetectorConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/turn/smart_turn_v3_gpu.onnx"
    eou_threshold: float = 0.50
    silence_ms_mouth_closed: int = 120
    silence_ms_mouth_open: int = 450
    silence_ms_default: int = 220
    # Commit as soon as Smart Turn is this confident after this much silence (Pipecat-style)
    fast_commit_threshold: float = 0.80
    fast_commit_silence_ms: int = 224


class ASRConfig(BaseModel):
    model_dir: str = "models/asr/parakeet-tdt-0.6b-v3-onnx"
    bucket_s: float = 1.0
    warmup_max_s: float = 20.0
    partial_interval_ms: int = 320
    # A mid-utterance pause at least this long freezes the transcript before it (see asr.py)
    segment_pause_ms: float = 160.0


class SpeculationConfig(BaseModel):
    """Pre-generate the reply during the end-of-turn pause; release audio only on commit."""

    enabled: bool = True
    start_silence_ms: int = 64


class VisionConfig(BaseModel):
    frame_width: int = 384
    frame_height: int = 384
    dhash_threshold: int = 6
    ssim_threshold: float = 0.90
    motion_threshold: float = 0.035
    max_keyframes: int = 3
    raw_tokens_per_frame: int = 1024
    kept_tokens_per_frame: int = 256
    jpeg_quality: int = 82
    mobileclip_model: str = "models/vision/mobileclip2_s0.onnx"
    mobileclip_similarity_threshold: float = 0.92
    # Per-turn image gate: re-send the camera image only on a real scene change or when stale
    scene_change_similarity: float = 0.85
    image_refresh_s: float = 30.0
    face_landmarker_model: str = "models/vision/face_landmarker.task"
    jaw_open_threshold: float = 0.14
    mar_open_threshold: float = 0.22
    lip_motion_var_threshold: float = 0.0025


class BargeInConfig(BaseModel):
    enabled: bool = True
    onset_frames_required: int = 2
    stage2_verify_delay_ms: int = 350
    require_mouth_when_face_present: bool = True


class ContextConfig(BaseModel):
    max_turns: int = 48
    max_context_chars: int = 16000
    system_prompt: str = (
        "You are a fast, helpful, real-time multimodal voice assistant. "
        "Keep responses concise, natural for spoken audio, and grounded in live visual cues."
    )
    # Short acknowledgments the LLM is asked to open replies with. Their TTS audio is synthesized
    # at startup, so an opening clause from this list is spoken without waiting on the GPU TTS.
    reply_openers: list[str] = Field(default_factory=list)

    @property
    def llm_system_prompt(self) -> str:
        """System prompt sent to the LLM (base prompt + reply-opener instruction)."""
        if not self.reply_openers:
            return self.system_prompt
        options = ", ".join(f'"{o}"' for o in self.reply_openers)
        return (
            f"{self.system_prompt.rstrip()}\n"
            f"Open every reply with one short acknowledgment such as {options}, then continue naturally."
        )


class LLMConfig(BaseModel):
    """LFM3-VL-2B served by a local llama.cpp `llama-server` (all layers on the GPU)."""

    base_url: str = "http://127.0.0.1:8081/v1"
    model: str = "lfm3-vl-2b"
    model_path: str = "models/lfm3/LFM3-VL-2B-Q8_0.gguf"
    mmproj_path: str = "models/lfm3/mmproj-LFM3-VL-2B-F16.gguf"
    # LLAMA_SERVER_BIN (environment) overrides this path
    llama_server_bin: str = "models/bin/llama-server.exe"
    # Spawn llama-server from the backend; false = connect to an already running server
    autostart: bool = True
    ctx_size: int = 16384
    # Two slots: a cancelled speculative request never blocks the next one
    parallel: int = 2
    n_gpu_layers: int = 99
    max_tokens: int = 120
    temperature: float = 0.5
    vision_enabled: bool = True
    # Longest edge of the camera keyframe sent to the model
    image_max_dim: int = 224


class TTSConfig(BaseModel):
    """Kokoro v1.0 (82M) ONNX text-to-speech on CUDA."""

    model_path: str = "models/tts/kokoro-v1.0.onnx"
    voices_path: str = "models/tts/voices-v1.0.bin"
    voice: str = "am_michael"
    # Size of the 24 kHz PCM chunks streamed to the client
    chunk_duration_ms: int = 20


class TelemetryConfig(BaseModel):
    history_size: int = 500


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class AppConfig(BaseModel):
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    speaker_id: SpeakerIDConfig = Field(default_factory=SpeakerIDConfig)
    turn_detector: TurnDetectorConfig = Field(default_factory=TurnDetectorConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    speculation: SpeculationConfig = Field(default_factory=SpeculationConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    barge_in: BargeInConfig = Field(default_factory=BargeInConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def resolve_path(self, relative_path: str | Path) -> Path:
        return resolve_repo_path(relative_path)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    return loaded if isinstance(loaded, dict) else {}


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load config/default.yaml (or `config_path`), then merge the $VOICE_AGENT_CONFIG overlay."""
    ensure_local_model_env()
    raw = _read_yaml(resolve_repo_path(config_path or DEFAULT_CONFIG_PATH))
    overlay = os.environ.get(CONFIG_ENV_VAR)
    if overlay:
        raw = _deep_merge(raw, _read_yaml(resolve_repo_path(overlay)))
    return AppConfig(**raw)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Return cached default application configuration."""
    return load_config()
