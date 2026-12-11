"""Pluggable real-time multimodal inference engines."""

from __future__ import annotations

from backend.config import AppConfig
from backend.inference.amphion_duplex import AmphionDuplexEngine
from backend.inference.base import AudioOutputChunk, InferenceEngine, InferenceRequest
from backend.inference.cascaded import CascadedEngine, ClauseSplitter, StreamingASRAdapter
from backend.inference.cloud_api import CloudAPIEngine
from backend.inference.lfm3_omni import LFM3OmniEngine
from backend.inference.simulation import SimulationEngine

DEFAULT_MALE_PIPER_DIR = "models/tts/piper/vits-piper-en_US-ryan-medium-int8"

__all__ = [
    "AmphionDuplexEngine",
    "AudioOutputChunk",
    "CascadedEngine",
    "ClauseSplitter",
    "CloudAPIEngine",
    "InferenceEngine",
    "InferenceRequest",
    "LFM3OmniEngine",
    "SimulationEngine",
    "StreamingASRAdapter",
    "create_engine",
]


def create_engine(profile_name: str | None = None, config: AppConfig | None = None) -> InferenceEngine:
    """Instantiate the configured pluggable InferenceEngine for the active profile."""
    cfg = config or AppConfig()
    name = (profile_name or cfg.active_profile or "simulation").lower()
    prof = dict(cfg.profiles.get(name, {}))
    engine_type = str(prof.get("engine", name)).lower()

    if engine_type == "lfm3_omni":
        return LFM3OmniEngine(
            endpoint=str(prof.get("endpoint", "http://127.0.0.1:8081")),
            ws_endpoint=str(prof.get("ws_endpoint", "ws://127.0.0.1:8081/v1/realtime")),
            model_path=str(prof.get("model_path", "models/lfm3/LFM3-Omni-2B-Q8_0.gguf")),
            mmproj_path=str(prof.get("mmproj_path", "models/lfm3/mmproj-LFM3-Omni-2B-F16.gguf")),
            llama_server_bin=str(prof.get("llama_server_bin", "models/bin_vulkan/llama-server.exe")),
            reasoning=bool(prof.get("reasoning", False)),
            max_tokens=int(prof.get("max_tokens", 96)),
            tts_backend=str(prof.get("tts_backend", "piper")),
            consistent_voice=bool(prof.get("consistent_voice", True)),
            piper_model_dir=str(prof.get("piper_model_dir", DEFAULT_MALE_PIPER_DIR)),
        )

    if engine_type == "amphion_duplex":
        return AmphionDuplexEngine(
            duplex_ws_endpoint=str(prof.get("duplex_ws_endpoint", "ws://127.0.0.1:8082/ws/duplex")),
            vision_endpoint=str(prof.get("vision_endpoint", "http://127.0.0.1:8081/v1/chat/completions")),
            duplex_model_dir=str(prof.get("duplex_model_dir", "models/amphion/AmphionLive-1.0-0.6B")),
            vision_model_path=str(prof.get("vision_model_path", "models/lfm3/LFM3-VL-2B-Q8_0.gguf")),
            duplex_clock_ms=int(prof.get("duplex_clock_ms", 80)),
        )

    if engine_type == "cascaded":
        return CascadedEngine(
            vlm_endpoint=str(prof.get("vlm_endpoint", "http://127.0.0.1:8081/v1/chat/completions")),
            vlm_model=str(prof.get("vlm_model", "local-vlm")),
            enable_thinking=bool(prof.get("enable_thinking", False)),
            max_tokens=int(prof.get("max_tokens", 96)),
            asr_model_dir=str(prof.get("asr_model_dir", "models/asr")),
            tts_backend=str(prof.get("tts_backend", "piper")),
            piper_model_dir=str(prof.get("piper_model_dir", DEFAULT_MALE_PIPER_DIR)),
            tts_model_path=str(prof.get("tts_model_path", "models/tts/kokoro-v1.0.onnx")),
            tts_voices_path=str(prof.get("tts_voices_path", "models/tts/voices-v1.0.bin")),
            tts_voice=str(prof.get("tts_voice", "af_heart")),
            magpie_endpoint=str(prof.get("magpie_endpoint", "http://127.0.0.1:8083/v1/audio/speech")),
        )

    if engine_type == "cloud_api":
        return CloudAPIEngine(
            base_url=CloudAPIEngine._resolve_setting("CLOUD_API_BASE_URL")
            or str(prof.get("base_url", "https://api.deepseek.com/v1")),
            model=CloudAPIEngine._resolve_setting("CLOUD_API_MODEL")
            or str(prof.get("model", "deepseek-flash")),
            reasoning_effort=CloudAPIEngine._resolve_setting("CLOUD_API_REASONING_EFFORT")
            or str(prof.get("reasoning_effort", "low")),
            api_key_env=str(prof.get("api_key_env", "DEEPSEEK_API_KEY")),
            vision_enabled=bool(prof.get("vision_enabled", False)),
            max_tokens=int(prof.get("max_tokens", 96)),
            temperature=float(prof.get("temperature", 0.4)),
            tts_backend=str(prof.get("tts_backend", "piper")),
            piper_model_dir=str(prof.get("piper_model_dir", DEFAULT_MALE_PIPER_DIR)),
        )

    return SimulationEngine(
        simulated_ttfa_ms=float(prof.get("simulated_ttfa_ms", 25.0)),
        chunk_duration_ms=int(prof.get("chunk_duration_ms", 40)),
        tts_backend=str(prof.get("tts_backend", "piper")),
        piper_model_dir=str(prof.get("piper_model_dir", DEFAULT_MALE_PIPER_DIR)),
        tts_model_path=str(prof.get("tts_model_path", "models/tts/kokoro-v1.0.onnx")),
        tts_voices_path=str(prof.get("tts_voices_path", "models/tts/voices-v1.0.bin")),
        use_kokoro_if_available=bool(prof.get("use_kokoro_if_available", False)),
    )
