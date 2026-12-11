"""Pluggable real-time multimodal inference engines."""

from __future__ import annotations

from backend.config import AppConfig
from backend.inference.base import (
    AudioOutputChunk,
    ClauseSplitter,
    InferenceEngine,
    InferenceRequest,
    KokoroONNXSynthesizer,
    PiperONNXSynthesizer,
)
from backend.inference.cloud_api import CloudAPIEngine, DeepSeekV4Engine
from backend.inference.simulation import SimulationEngine

DEFAULT_MALE_PIPER_DIR = "models/tts/piper/vits-piper-en_US-ryan-medium-int8"

__all__ = [
    "AudioOutputChunk",
    "ClauseSplitter",
    "CloudAPIEngine",
    "DeepSeekV4Engine",
    "InferenceEngine",
    "InferenceRequest",
    "KokoroONNXSynthesizer",
    "PiperONNXSynthesizer",
    "SimulationEngine",
    "create_engine",
]


def create_engine(profile_name: str | None = None, config: AppConfig | None = None) -> InferenceEngine:
    """Instantiate the configured InferenceEngine (DeepSeek V4.1 Multimodal or Simulation)."""
    cfg = config or AppConfig()
    requested = (profile_name or cfg.active_profile or "deepseek_v4").lower()
    if requested == "cloud_api" and "cloud_api" not in cfg.profiles and "deepseek_v4" in cfg.profiles:
        requested = "deepseek_v4"
    prof = dict(cfg.profiles.get(requested, {}))
    engine_type = str(prof.get("engine", requested)).lower()

    if engine_type in ("deepseek_v4", "cloud_api"):
        return DeepSeekV4Engine(
            base_url=DeepSeekV4Engine._resolve_setting("CLOUD_API_BASE_URL")
            or str(prof.get("base_url", "https://api.deepseek.com/v1")),
            model=DeepSeekV4Engine._resolve_setting("CLOUD_API_MODEL")
            or str(prof.get("model", "deepseek-flash")),
            reasoning_effort=DeepSeekV4Engine._resolve_setting("CLOUD_API_REASONING_EFFORT")
            or str(prof.get("reasoning_effort", "none")),
            api_key_env=str(prof.get("api_key_env", "DEEPSEEK_API_KEY")),
            vision_enabled=bool(prof.get("vision_enabled", True)),
            max_tokens=int(prof.get("max_tokens", 120)),
            temperature=float(prof.get("temperature", 0.5)),
            tts_backend=str(prof.get("tts_backend", "kokoro")),
            tts_voice=str(prof.get("tts_voice", "am_michael")),
            kokoro_model_path=str(prof.get("kokoro_model_path", "models/tts/kokoro-v1.0.onnx")),
            kokoro_voices_path=str(prof.get("kokoro_voices_path", "models/tts/voices-v1.0.bin")),
            piper_model_dir=str(prof.get("piper_model_dir", DEFAULT_MALE_PIPER_DIR)),
            chunk_duration_ms=int(prof.get("chunk_duration_ms", 20)),
        )

    return SimulationEngine(
        simulated_ttfa_ms=float(prof.get("simulated_ttfa_ms", 25.0)),
        chunk_duration_ms=int(prof.get("chunk_duration_ms", 20)),
        tts_backend=str(prof.get("tts_backend", "piper")),
        piper_model_dir=str(prof.get("piper_model_dir", DEFAULT_MALE_PIPER_DIR)),
        tts_model_path=str(prof.get("tts_model_path", "models/tts/kokoro-v1.0.onnx")),
        tts_voices_path=str(prof.get("tts_voices_path", "models/tts/voices-v1.0.bin")),
        tts_voice=str(prof.get("tts_voice", "am_michael")),
        use_kokoro_if_available=bool(prof.get("use_kokoro_if_available", False)),
    )
