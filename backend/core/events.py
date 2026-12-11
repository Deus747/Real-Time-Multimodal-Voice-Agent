"""Typed real-time event schemas and monotonic epoch counter."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

VADState = Literal["IDLE", "USER_SPEAKING", "PAUSE_EVAL", "AGENT_SPEAKING", "INTERRUPTED"]
SpeakerStatus = Literal["same_speaker", "uncertain", "different_speaker", "enrolling"]
GazeDirection = Literal[
    "looking_at_camera",
    "looking_left",
    "looking_right",
    "looking_up",
    "looking_down",
    "user_away",
]
MouthState = Literal["mouth_closed", "mouth_open", "actively_speaking"]


class EpochCounter:
    """Thread-safe monotonic epoch counter used to reject stale zombie packets."""

    def __init__(self, initial: int = 0) -> None:
        self._value = int(initial)
        self._lock = threading.Lock()

    @property
    def current(self) -> int:
        with self._lock:
            return self._value

    def next(self) -> int:
        with self._lock:
            self._value += 1
            return self._value

    def is_valid(self, epoch: int) -> bool:
        with self._lock:
            return epoch == self._value

    def reset(self, value: int = 0) -> int:
        with self._lock:
            self._value = int(value)
            return self._value


@dataclass(slots=True)
class BaseEvent:
    epoch: int
    timestamp_ns: int = field(default_factory=time.perf_counter_ns)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AudioChunkEvent(BaseEvent):
    pcm16_bytes: bytes = b""
    sample_rate: int = 16000
    num_samples: int = 0
    sequence_id: int = 0


@dataclass(slots=True)
class VideoFrameEvent(BaseEvent):
    frame_data: Any = None  # numpy ndarray (H, W, 3) BGR/RGB or raw encoded bytes
    width: int = 0
    height: int = 0
    pixel_format: str = "bgr24"
    sequence_id: int = 0


@dataclass(slots=True)
class VADEvent(BaseEvent):
    is_speech: bool = False
    probability: float = 0.0
    state: VADState = "IDLE"
    speech_start_ms: float = 0.0
    speech_duration_ms: float = 0.0
    silence_duration_ms: float = 0.0
    backend: str = "energy"
    latency_ms: float = 0.0


@dataclass(slots=True)
class SpeakerIDEvent(BaseEvent):
    status: SpeakerStatus = "enrolling"
    score: float = 0.0
    speaker_enrolled: bool = False
    backend: str = "mfcc_fallback"
    latency_ms: float = 0.0


@dataclass(slots=True)
class TurnCommitEvent(BaseEvent):
    is_turn_complete: bool = False
    probability: float = 0.0
    eou_reason: str = "silence"
    audio_pcm16: bytes = b""
    transcript_hint: str = ""
    mouth_closed: bool = True
    latency_ms: float = 0.0


@dataclass(slots=True)
class FaceStateEvent(BaseEvent):
    face_present: bool = False
    gaze_direction: GazeDirection = "user_away"
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    mouth_state: MouthState = "mouth_closed"
    jaw_open: float = 0.0
    mar: float = 0.0
    lip_motion_energy: float = 0.0
    eyes_closed: bool = False
    smiling: bool = False
    brow_furrowed: bool = False
    context_tag: str = "[User: user_away, mouth_closed]"
    latency_ms: float = 0.0
    # Normalized [0..1] tracking geometry for HUD overlay
    bbox: list[float] | None = None
    left_eye: list[float] | None = None
    right_eye: list[float] | None = None
    left_iris: list[float] | None = None
    right_iris: list[float] | None = None
    nose_tip: list[float] | None = None
    mouth_box: list[float] | None = None
    mouth_points: list[list[float]] = field(default_factory=list)
    landmarks_subset: list[list[float]] = field(default_factory=list)


@dataclass(slots=True)
class KeyframeEvent(BaseEvent):
    frame_id: int = 0
    jpeg_bytes: bytes = b""
    width: int = 384
    height: int = 384
    dhash_hex: str = ""
    dhash_distance: int = 0
    ssim_score: float = 1.0
    motion_energy: float = 0.0
    semantic_similarity: float | None = None
    estimated_tokens: int = 256
    drop_rate_pct: float = 0.0
    token_savings_pct: float = 0.0


@dataclass(slots=True)
class InferenceChunkEvent(BaseEvent):
    pcm24k_bytes: bytes = b""
    text_delta: str = ""
    start_ms: float = 0.0
    end_ms: float = 0.0
    is_final: bool = False
    engine_name: str = ""


@dataclass(slots=True)
class BargeInEvent(BaseEvent):
    previous_epoch: int = 0
    stage: int = 1
    reason: str = "av_vad_onset"
    played_ms: float = 0.0
    acoustic_prob: float = 0.0
    mouth_state: MouthState = "mouth_closed"
    face_present: bool = False
    speaker_status: SpeakerStatus = "enrolling"
    speaker_score: float = 0.0
    cutoff_latency_ms: float = 0.0


@dataclass(slots=True)
class TelemetryEvent(BaseEvent):
    metric_name: str = ""
    value_ms: float = 0.0
    stage: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
