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
    """Input audio format."""

    input_sample_rate: int = 16000
    frame_samples: int = 512


class VADConfig(BaseModel):
    """Silero VAD thresholds and hysteresis."""

    silero_model: str = "models/vad/silero_vad.onnx"
    threshold: float = 0.50
    neg_threshold: float = 0.35
    min_speech_frames: int = 2
    min_silence_ms: int = 140


class SpeakerIDConfig(BaseModel):
    """Voiceprint continuity model and thresholds."""

    enabled: bool = True
    model_path: str = "models/speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"
    enroll_min_ms: int = 600
    ema_alpha: float = 0.25
    window_ms: int = 320
    same_speaker_threshold: float = 0.55
    different_speaker_threshold: float = 0.45


class TurnDetectorConfig(BaseModel):
    """Smart Turn end-of-turn model and visual silence thresholds."""

    enabled: bool = True
    model_path: str = "models/turn/smart_turn_v3_gpu.onnx"
    eou_threshold: float = 0.50
    # Pause needed for a semantic commit: a closed mouth on camera is weak evidence the user
    # finished, no face is the default, and a visibly open mouth holds the longest. `evaluate`
    # also forces a commit at 1.5x these values; keep them aligned with config/default.yaml.
    silence_ms_mouth_closed: int = 240
    silence_ms_mouth_open: int = 550
    silence_ms_default: int = 320
    # Commit as soon as Smart Turn is this confident after this much silence (Pipecat-style)
    fast_commit_threshold: float = 0.80
    fast_commit_silence_ms: int = 224


class ASRConfig(BaseModel):
    """Parakeet streaming ASR and bounded-decode settings."""

    model_dir: str = "models/asr/parakeet-tdt-0.6b-v2-onnx"
    bucket_s: float = 1.0
    warmup_max_s: float = 20.0
    partial_interval_ms: int = 320
    # A mid-utterance pause at least this long freezes the transcript before it (see asr.py).
    # Kept above turn_detector.fast_commit_silence_ms so only pauses that can end the turn split.
    segment_pause_ms: float = 320.0
    # No decode may cover more audio than this: a longer uncommitted tail is decoded in
    # bounded prefix segments at energy pauses (or hard splits), keeping every decode in the
    # pre-warmed cuDNN buckets. Keep it <= warmup_max_s.
    max_segment_s: float = 10.0


class SpeculationConfig(BaseModel):
    """Pre-generate the reply during the end-of-turn pause; release audio only on commit."""

    enabled: bool = True
    start_silence_ms: int = 64


class VisionConfig(BaseModel):
    """Camera keyframe filtering and face-feature thresholds."""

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
    # Number of faces MediaPipe FaceLandmarker can detect simultaneously.
    max_faces: int = 3


class BargeInConfig(BaseModel):
    """Two-stage barge-in onset gate."""

    enabled: bool = True
    # Balanced-preset onset gate: 3 qualifying frames within the last 5. Strict/fast presets
    # override it at runtime; this is the only configured default.
    onset_frames_required: int = 3
    stage2_verify_delay_ms: int = 350
    require_mouth_when_face_present: bool = True


class PresenceConfig(BaseModel):
    """Debounced camera presence, proactive absence prompts, and welcome-back replies."""

    enabled: bool = True
    # A missing face / centered gaze is only committed after it persists this long, so one
    # dropped detection frame never counts as leaving or looking away.
    absent_after_s: float = 1.5
    away_after_s: float = 1.0
    # The agent asks once whether the candidate is still there after this much absence.
    proactive: bool = True
    prompt_absent_after_s: float = 8.0
    # Wait this long after the candidate returns before welcoming them back, so a candidate
    # who starts talking immediately is answered by the normal turn path instead.
    welcome_back_delay_s: float = 1.5
    # Fraction of the last utterance spent looking away for "looked away for most of their answer".
    away_ratio_threshold: float = 0.5
    # Proactive check-in after looking to the side / away this long while idle.
    prompt_away_after_s: float = 6.0
    # Minimum seconds between proactive look-away prompts.
    away_prompt_cooldown_s: float = 20.0
    # Debounce before committing multiple_faces / multiple_faces_cleared.
    multi_face_after_s: float = 1.0
    multi_face_clear_after_s: float = 1.5
    # Proactive check-in after more than one face stays visible this long while idle.
    prompt_multi_face_after_s: float = 3.0
    # Minimum seconds between proactive multi-face prompts.
    multi_face_prompt_cooldown_s: float = 20.0


class ContextConfig(BaseModel):
    """Conversation history bounds and the agent persona."""

    max_turns: int = 48
    max_context_chars: int = 16000
    # A persona and a direction, not a script (see config/default.yaml, which overrides this).
    system_prompt: str = (
        "You are Alex, a friendly, curious technical interviewer talking with a candidate on a live "
        "video call. Speak directly to them as \"you\". You already greeted them and introduced "
        "yourself, so don't restate your name or role.\n"
        "Keep it a natural conversation: respond to what they just said, then follow up or move "
        "things forward. Get to know them, explore their work and how they think, and bring in a "
        "technical or design question when it fits. If they make small talk, joke, ask about you, "
        "or start a role-play, play along before easing back.\n"
        "Vary your reactions and questions instead of reusing earlier phrasing; if they ask you to "
        "repeat something, repeat it.\n"
        "You are speaking out loud: one or two short sentences of plain conversational English, "
        "with no lists, markdown, labels, or stage directions.\n"
        "Their message ends with a [Live: ...] note on whether they are in view and looking at the "
        "screen. Mention it only when a person would, such as when they have stepped away or seem "
        "distracted for a while. A message starting with [Event: ...] tells you something that "
        "just happened; respond briefly. Never mention cameras, tracking, or sensors."
    )
    # Short acknowledgments the grammar forces as the reply opener. Their TTS audio is
    # synthesized at startup and spoken immediately (llm.pre_roll_openers).
    reply_openers: list[str] = Field(default_factory=list)
    # Openers preferred when the user asked a question (still cached TTS audio).
    question_openers: list[str] = Field(default_factory=lambda: ["Let's see.", "Sure.", "Okay."])

    @property
    def llm_system_prompt(self) -> str:
        """System prompt sent to the LLM.

        The reply openers are enforced by the engine's GBNF grammar (and their audio is
        pre-synthesized), so the prompt does not need to list or describe them.
        """
        return self.system_prompt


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
    # One pinned slot per session: a cancelled speculative request never lands on the other
    # session's cold slot, and the prefix cache survives barge-in.
    parallel: int = 2
    n_gpu_layers: int = 99
    # Spoken replies are 1-2 short sentences; the cap is a safety net against lists and loops.
    max_tokens: int = 96
    temperature: float = 0.5
    # 1.12 keeps "I think ... I think" and list loops from running for the whole cap; the
    # default 1.1 at 64 tokens was not enough for list-style drift.
    repeat_penalty: float = 1.12
    repeat_last_n: int = 128
    # DRY sampler (llama.cpp): penalizes extending any token sequence that already occurred in
    # the context, so the model does not copy whole sentences from its earlier replies
    # ("I'm here to help with your questions today") or loop inside one ("Take care! Take
    # care!"). 0 disables it. penalty_last_n covers a whole 8k slot (this llama-server build
    # rejects the documented -1).
    dry_multiplier: float = 0.8
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = 8192
    # Cut generation as soon as a list/paragraph break appears; the text is spoken, so a
    # new list item is never useful. Markdown markers are also stripped before TTS.
    stop_sequences: list[str] = Field(
        default_factory=lambda: ["\n1.", "\n2.", "\n3.", "\n- ", "\n* ", "\n\n"]
    )
    vision_enabled: bool = True
    # Longest edge of the camera keyframe sent to the model
    image_max_dim: int = 224
    # Play the pre-synthesized opener audio immediately instead of waiting for the model to
    # generate the same words; the grammar still forces that opener so the transcript matches.
    pre_roll_openers: bool = True
    # Optional reasoning before the spoken reply. Each level is a per-request token budget for
    # the model's <think> block (0 = off); the UI can switch levels live. Thinking happens
    # before the first spoken word, so a budget of N tokens adds up to ~N x 10 ms to TTFAB.
    thinking_level: str = "off"
    thinking_budgets: dict[str, int] = Field(
        default_factory=lambda: {"off": 0, "low": 64, "medium": 192, "high": 512}
    )
    # Per-request robustness: whole-request deadline, first token, then the maximum gap
    # between tokens.
    request_timeout_s: float = 30.0
    first_token_timeout_s: float = 4.0
    stall_timeout_s: float = 6.0
    prime_timeout_s: float = 12.0
    # Health probe period; a dead or stalled server is restarted automatically.
    watchdog_interval_s: float = 5.0
    recovery_line: str = "Sorry, I lost my train of thought for a second. Could you say that again?"
    # Spoken when the model returns only bracketed meta text (e.g. "[Event: ...]"), which the
    # bracket filter removes, so the turn is never silent.
    empty_reply_line: str = "Could you tell me a bit more about that?"


class TTSConfig(BaseModel):
    """Kokoro v1.0 (82M) ONNX text-to-speech on CUDA."""

    model_path: str = "models/tts/kokoro-v1.0.onnx"
    voices_path: str = "models/tts/voices-v1.0.bin"
    voice: str = "am_michael"
    # Size of the 24 kHz PCM chunks streamed to the client
    chunk_duration_ms: int = 20


class TelemetryConfig(BaseModel):
    """In-app latency history size."""

    history_size: int = 500


class ServerConfig(BaseModel):
    """CORS policy for the FastAPI app."""

    cors_origins: list[str] = Field(default_factory=lambda: ["*"])


class AppConfig(BaseModel):
    """Root configuration loaded from config/default.yaml."""

    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    speaker_id: SpeakerIDConfig = Field(default_factory=SpeakerIDConfig)
    turn_detector: TurnDetectorConfig = Field(default_factory=TurnDetectorConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    speculation: SpeculationConfig = Field(default_factory=SpeculationConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    barge_in: BargeInConfig = Field(default_factory=BargeInConfig)
    presence: PresenceConfig = Field(default_factory=PresenceConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)

    def resolve_path(self, relative_path: str | Path) -> Path:
        """Resolve a repo-relative path against REPO_ROOT."""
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
