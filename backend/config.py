"""Self-contained configuration and local model environment management."""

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
    """Resolve a relative path against REPO_ROOT without escaping the repository."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


class PathsConfig(BaseModel):
    models_dir: str = "models"
    hf_cache_dir: str = "models/hf_cache"
    torch_cache_dir: str = "models/torch_cache"
    xdg_cache_dir: str = "models/cache"


class AudioConfig(BaseModel):
    input_sample_rate: int = 16000
    output_sample_rate: int = 24000
    frame_duration_ms: int = 32
    frame_samples: int = 512
    channels: int = 1


class VADConfig(BaseModel):
    backend: str = "auto"
    ten_vad_model: str = "models/vad/ten_vad.onnx"
    silero_model: str = "models/vad/silero_vad.onnx"
    threshold: float = 0.50
    neg_threshold: float = 0.35
    min_speech_frames: int = 2
    min_silence_ms: int = 140
    energy_threshold_db: float = -40.0


class SpeakerIDConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"
    num_threads: int = 2
    enroll_min_ms: int = 600
    ema_alpha: float = 0.25
    window_ms: int = 320
    same_speaker_threshold: float = 0.55
    different_speaker_threshold: float = 0.45


class TurnDetectorConfig(BaseModel):
    enabled: bool = True
    model_path: str = "models/turn/smart_turn_v3.onnx"
    eou_threshold: float = 0.50
    silence_ms_mouth_closed: int = 120
    silence_ms_mouth_open: int = 450
    silence_ms_default: int = 220


class VisionConfig(BaseModel):
    frame_width: int = 384
    frame_height: int = 384
    dhash_threshold: int = 6
    ssim_threshold: float = 0.90
    motion_threshold: float = 0.035
    max_keyframes: int = 3
    min_keyframe_interval_ms: int = 250
    raw_tokens_per_frame: int = 1024
    kept_tokens_per_frame: int = 256
    jpeg_quality: int = 82
    mobileclip_model: str = "models/vision/mobileclip2_s0.onnx"
    mobileclip_similarity_threshold: float = 0.92
    face_landmarker_model: str = "models/vision/face_landmarker.task"
    jaw_open_threshold: float = 0.14
    mar_open_threshold: float = 0.22
    lip_motion_var_threshold: float = 0.0025


class BargeInConfig(BaseModel):
    enabled: bool = True
    onset_frames_required: int = 2
    stage2_verify_delay_ms: int = 350
    require_mouth_when_face_present: bool = True
    suppress_bystander_after_verify: bool = False


class ContextConfig(BaseModel):
    max_turns: int = 16
    max_context_chars: int = 12000
    system_prompt: str = (
        "You are a fast, helpful, real-time multimodal voice assistant. "
        "Keep responses concise, natural for spoken audio, and grounded in live visual cues."
    )


class TelemetryConfig(BaseModel):
    history_size: int = 500


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class AppConfig(BaseModel):
    active_profile: str = "simulation"
    paths: PathsConfig = Field(default_factory=PathsConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    speaker_id: SpeakerIDConfig = Field(default_factory=SpeakerIDConfig)
    turn_detector: TurnDetectorConfig = Field(default_factory=TurnDetectorConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    barge_in: BargeInConfig = Field(default_factory=BargeInConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def active_profile_config(self) -> dict[str, Any]:
        return dict(self.profiles.get(self.active_profile, {}))

    def resolve_path(self, relative_path: str | Path) -> Path:
        return resolve_repo_path(relative_path)


def load_config(
    config_path: str | Path | None = None,
    profile_override: str | None = None,
) -> AppConfig:
    """Load YAML configuration and enforce self-contained local model env vars."""
    ensure_local_model_env()
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
            if isinstance(loaded, dict):
                raw = loaded
    if profile_override:
        raw["active_profile"] = profile_override
    return AppConfig(**raw)


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """Return cached default application configuration."""
    return load_config()
