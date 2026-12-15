"""Typed real-time events and the monotonic epoch counter used to reject stale work.

Every payload carries the epoch of the turn that produced it. Barge-in advances the epoch, so
packets and tasks from the cancelled reply can be recognized and dropped instead of being mixed
into the next turn.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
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
        """Return the current epoch."""
        with self._lock:
            return self._value

    def next(self) -> int:
        """Advance the epoch and return the new value."""
        with self._lock:
            self._value += 1
            return self._value

    def is_valid(self, epoch: int) -> bool:
        """Whether `epoch` is still the current one."""
        with self._lock:
            return epoch == self._value

    def reset(self, value: int = 0) -> int:
        """Set the epoch to an explicit value (used to adopt a client epoch)."""
        with self._lock:
            self._value = int(value)
            return self._value


@dataclass(slots=True)
class BaseEvent:
    epoch: int
    timestamp_ns: int = field(default_factory=time.perf_counter_ns)


@dataclass(slots=True)
class VADEvent(BaseEvent):
    """One frame's VAD verdict and hysteresis state."""

    is_speech: bool = False
    probability: float = 0.0
    state: VADState = "IDLE"
    speech_duration_ms: float = 0.0
    silence_duration_ms: float = 0.0
    latency_ms: float = 0.0


@dataclass(slots=True)
class SpeakerIDEvent(BaseEvent):
    """Speaker-continuity verdict for one speech window."""

    status: SpeakerStatus = "enrolling"
    score: float = 0.0
    speaker_enrolled: bool = False
    backend: str = "eres2netv2_cuda"
    latency_ms: float = 0.0


@dataclass(slots=True)
class TurnCommitEvent(BaseEvent):
    """End-of-turn decision from Smart Turn plus the visual mouth cue."""

    is_turn_complete: bool = False
    probability: float = 0.0
    eou_reason: str = "silence"
    audio_pcm16: bytes = b""
    transcript_hint: str = ""
    mouth_closed: bool = True
    latency_ms: float = 0.0


@dataclass(slots=True)
class FaceStateEvent(BaseEvent):
    """Gaze, head pose, mouth state, and overlay geometry for one video frame."""

    face_present: bool = False
    face_count: int = 0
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
    # Normalized [0..1] tracking geometry for the HUD overlay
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
    """A salient camera frame kept by the keyframe filter."""

    frame_id: int = 0
    jpeg_bytes: bytes = b""
    width: int = 384
    height: int = 384
    dhash_distance: int = 0
    ssim_score: float = 1.0
    # Unit MobileCLIP embedding of this keyframe (None without the MobileCLIP weights)
    embedding: Any = None
    drop_rate_pct: float = 0.0
    token_savings_pct: float = 0.0


@dataclass(slots=True)
class BargeInEvent(BaseEvent):
    """Stage 1 or Stage 2 barge-in result."""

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
