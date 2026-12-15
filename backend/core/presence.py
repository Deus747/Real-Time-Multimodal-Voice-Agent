"""Debounced camera presence: in view / looking at the camera, with events and per-utterance stats.

The vision pipeline emits one FaceStateEvent per processed webcam frame (~4.5 fps), so a single
missed detection, a blink, or head jitter must never flip the state. Presence and gaze transitions
are therefore committed only after they persist for `absent_after_s` / `away_after_s`; the
timestamps count from the last confirmed observation, so "left 6 s ago" matches when the user
actually left the frame rather than when the debounce expired.

Present and looking intervals are kept for a short window so a turn can report what fraction
of the user's last utterance they spent looking away. `PresenceEvent`s (left_view, returned,
looked_away, looked_back) drive the proactive absent-prompt and the HUD.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

from backend.config import PresenceConfig
from backend.core.events import FaceStateEvent

PresenceEventKind = Literal[
    "left_view",
    "returned",
    "looked_away",
    "looked_back",
    "multiple_faces",
    "multiple_faces_cleared",
]

# Intervals older than this are dropped; utterance windows are seconds, not minutes.
_INTERVAL_RETENTION_S = 60.0


@dataclass(slots=True)
class PresenceEvent:
    """A debounced presence or gaze transition."""

    kind: PresenceEventKind
    at_ns: int
    duration_s: float = 0.0  # returned: time spent away; looked_back: time spent away


@dataclass(slots=True)
class UtteranceAttention:
    """Share of the user's last utterance spent looking away."""

    duration_s: float
    away_ratio: float
    finished_ns: int


@dataclass(slots=True)
class PresenceSnapshot:
    """Current debounced presence, gaze, and last-utterance attention."""

    present: bool
    looking_at_camera: bool
    ever_seen: bool
    absent_for_s: float
    away_for_s: float
    last_event_kind: PresenceEventKind | None = None
    last_event_age_s: float = 0.0
    last_event_duration_s: float = 0.0
    utterance: UtteranceAttention | None = None
    utterance_age_s: float = 0.0
    face_count: int = 0
    multiple_faces: bool = False
    multiple_faces_for_s: float = 0.0
    away_direction: str = ""


class PresenceTracker:
    """Turns per-frame face state into debounced presence, gaze, events, and attention stats."""

    def __init__(self, config: PresenceConfig | None = None) -> None:
        self.config = config or PresenceConfig()
        self._absent_after_ns = max(1, int(self.config.absent_after_s * 1e9))
        self._away_after_ns = max(1, int(self.config.away_after_s * 1e9))
        self._multi_face_after_ns = max(1, int(self.config.multi_face_after_s * 1e9))
        self._multi_face_clear_after_ns = max(
            1, int(self.config.multi_face_clear_after_s * 1e9)
        )

        now = time.perf_counter_ns()
        self._last_observe_ns = now
        self._ever_seen = False
        self._present = False
        self._present_since_ns = 0
        self._face_seen_ns = 0
        self._absent_since_ns = now  # time since the tracker started counts as absence
        self._looking = False
        self._looking_start_ns = 0
        self._last_centered_ns = 0
        self._away_observed_since_ns = 0
        self._away_since_ns = 0
        self._face_count = 0
        self._multiple_faces = False
        self._multi_face_observed_since_ns = 0
        self._multi_face_clear_since_ns = 0
        self._multiple_faces_since_ns = 0
        self._away_direction = ""

        self._present_intervals: deque[tuple[int, int]] = deque(maxlen=256)
        self._looking_intervals: deque[tuple[int, int]] = deque(maxlen=256)
        self._events: deque[PresenceEvent] = deque(maxlen=64)

        self._utterance_start_ns = 0
        self._last_utterance: UtteranceAttention | None = None

    @property
    def ever_seen(self) -> bool:
        return self._ever_seen

    def observe(self, face_event: FaceStateEvent, *, now_ns: int | None = None) -> list[PresenceEvent]:
        """Consume one FaceStateEvent; return the debounced transitions it caused."""
        now = self._clock(face_event.timestamp_ns if now_ns is None else now_ns)
        events: list[PresenceEvent] = []
        present = bool(face_event.face_present)
        centered = present and face_event.gaze_direction == "looking_at_camera"
        count = face_event.face_count if face_event.face_count > 0 else (1 if present else 0)
        self._face_count = count

        if present:
            self._face_seen_ns = now
            first_ever = not self._ever_seen
            self._ever_seen = True
            if not self._present:
                self._present = True
                self._present_since_ns = now
                away_s = 0.0
                if self._absent_since_ns:
                    away_s = (now - self._absent_since_ns) / 1e9
                    self._absent_since_ns = 0
                if not first_ever:
                    events.append(self._emit("returned", now, away_s))
            if centered:
                self._away_direction = ""
                self._away_observed_since_ns = 0
                self._last_centered_ns = now
                if not self._looking:
                    self._looking = True
                    self._looking_start_ns = now
                    if self._away_since_ns:
                        away_s = (now - self._away_since_ns) / 1e9
                        self._away_since_ns = 0
                        events.append(self._emit("looked_back", now, away_s))
            else:
                self._away_direction = str(face_event.gaze_direction)
                if self._away_observed_since_ns == 0:
                    self._away_observed_since_ns = now
                if self._looking and (now - self._away_observed_since_ns) >= self._away_after_ns:
                    events.append(self._commit_looked_away(now))
        elif self._present and (now - self._face_seen_ns) >= self._absent_after_ns:
            events.append(self._commit_left_view(now))

        if count > 1:
            self._multi_face_clear_since_ns = 0
            if self._multi_face_observed_since_ns == 0:
                self._multi_face_observed_since_ns = now
            if (
                not self._multiple_faces
                and (now - self._multi_face_observed_since_ns) >= self._multi_face_after_ns
            ):
                events.append(self._commit_multiple_faces(now))
        else:
            self._multi_face_observed_since_ns = 0
            if self._multiple_faces:
                if self._multi_face_clear_since_ns == 0:
                    self._multi_face_clear_since_ns = now
                if (
                    now - self._multi_face_clear_since_ns
                ) >= self._multi_face_clear_after_ns:
                    events.append(self._commit_multi_face_cleared(now))

        if events:
            self._trim(now)
        return events

    def poll(self, now_ns: int | None = None) -> list[PresenceEvent]:
        """Apply time-based transitions when frames stop arriving (camera paused or stream lost)."""
        now = self._clock(now_ns)
        events: list[PresenceEvent] = []
        if not self._present:
            return events
        if self._looking and self._away_observed_since_ns and (
            now - self._away_observed_since_ns
        ) >= self._away_after_ns:
            events.append(self._commit_looked_away(now))
        if (now - self._face_seen_ns) >= self._absent_after_ns:
            events.append(self._commit_left_view(now))
        elif self._present:
            if (
                not self._multiple_faces
                and self._multi_face_observed_since_ns
                and (now - self._multi_face_observed_since_ns) >= self._multi_face_after_ns
            ):
                events.append(self._commit_multiple_faces(now))
            if (
                self._multiple_faces
                and self._multi_face_clear_since_ns
                and (now - self._multi_face_clear_since_ns) >= self._multi_face_clear_after_ns
            ):
                events.append(self._commit_multi_face_cleared(now))
        if events:
            self._trim(now)
        return events

    def begin_utterance(self, now_ns: int | None = None) -> None:
        """Open the attention window at the first speech frame."""
        self._utterance_start_ns = self._clock(now_ns)

    def end_utterance(self, now_ns: int | None = None) -> UtteranceAttention | None:
        """Close the utterance window opened by begin_utterance and score attention over it."""
        end_ns = self._clock(now_ns)
        start_ns = self._utterance_start_ns
        if start_ns == 0 or end_ns <= start_ns:
            self._utterance_start_ns = 0
            return None
        self._utterance_start_ns = 0
        self._last_utterance = self._attention(start_ns, end_ns)
        self._trim(end_ns)
        return self._last_utterance

    def snapshot(self, now_ns: int | None = None) -> PresenceSnapshot:
        """Return the current debounced state and the last utterance's attention."""
        now = self._clock(now_ns)
        last = self._events[-1] if self._events else None
        utterance = self._last_utterance
        return PresenceSnapshot(
            present=self._present,
            looking_at_camera=self._looking,
            ever_seen=self._ever_seen,
            absent_for_s=(now - self._absent_since_ns) / 1e9 if not self._present and self._absent_since_ns else 0.0,
            away_for_s=(
                (now - self._away_since_ns) / 1e9
                if self._present and not self._looking and self._away_since_ns
                else 0.0
            ),
            last_event_kind=last.kind if last else None,
            last_event_age_s=(now - last.at_ns) / 1e9 if last else 0.0,
            last_event_duration_s=last.duration_s if last else 0.0,
            utterance=utterance,
            utterance_age_s=(now - utterance.finished_ns) / 1e9 if utterance else 0.0,
            face_count=self._face_count,
            multiple_faces=self._multiple_faces,
            multiple_faces_for_s=(
                (now - self._multiple_faces_since_ns) / 1e9
                if self._multiple_faces and self._multiple_faces_since_ns
                else 0.0
            ),
            away_direction=(
                self._away_direction if self._present and not self._looking else ""
            ),
        )

    def _clock(self, candidate_ns: int | None) -> int:
        """Monotonic observation clock; synthetic/out-of-order timestamps never move it back."""
        now = int(candidate_ns or time.perf_counter_ns())
        self._last_observe_ns = max(now, self._last_observe_ns)
        return self._last_observe_ns

    def _commit_looked_away(self, now_ns: int) -> PresenceEvent:
        end_ns = self._last_centered_ns or self._away_observed_since_ns or now_ns
        self._append_interval(self._looking_intervals, self._looking_start_ns, end_ns)
        self._looking = False
        self._looking_start_ns = 0
        self._away_since_ns = end_ns
        self._away_observed_since_ns = 0
        return self._emit("looked_away", now_ns)

    def _commit_left_view(self, now_ns: int) -> PresenceEvent:
        # The departure happened at the last frame that still showed a face, not now.
        end_ns = self._face_seen_ns
        self._append_interval(self._present_intervals, self._present_since_ns, end_ns)
        if self._looking:
            self._append_interval(self._looking_intervals, self._looking_start_ns, end_ns)
        self._present = False
        self._looking = False
        self._looking_start_ns = 0
        self._away_observed_since_ns = 0
        self._away_since_ns = 0
        self._face_count = 0
        self._away_direction = ""
        self._multi_face_observed_since_ns = 0
        self._multi_face_clear_since_ns = 0
        if self._multiple_faces:
            self._multiple_faces = False
            self._multiple_faces_since_ns = 0
        self._absent_since_ns = end_ns
        return self._emit("left_view", now_ns)

    def _commit_multiple_faces(self, now_ns: int) -> PresenceEvent:
        self._multiple_faces = True
        self._multiple_faces_since_ns = self._multi_face_observed_since_ns
        self._multi_face_observed_since_ns = 0
        self._multi_face_clear_since_ns = 0
        return self._emit("multiple_faces", now_ns)

    def _commit_multi_face_cleared(self, now_ns: int) -> PresenceEvent:
        duration_s = (
            (now_ns - self._multiple_faces_since_ns) / 1e9
            if self._multiple_faces_since_ns
            else 0.0
        )
        self._multiple_faces = False
        self._multiple_faces_since_ns = 0
        self._multi_face_clear_since_ns = 0
        self._multi_face_observed_since_ns = 0
        return self._emit("multiple_faces_cleared", now_ns, duration_s)

    def _emit(self, kind: PresenceEventKind, at_ns: int, duration_s: float = 0.0) -> PresenceEvent:
        event = PresenceEvent(kind=kind, at_ns=at_ns, duration_s=duration_s)
        self._events.append(event)
        return event

    def _attention(self, start_ns: int, end_ns: int) -> UtteranceAttention:
        now = max(end_ns, self._last_observe_ns)
        duration_s = max(1e-3, (end_ns - start_ns) / 1e9)
        present_ns = self._overlap(self._present_intervals, start_ns, end_ns)
        looking_ns = self._overlap(self._looking_intervals, start_ns, end_ns)
        if self._present:
            present_ns += self._overlap_open(self._present_since_ns, now, start_ns, end_ns)
        if self._looking:
            looking_ns += self._overlap_open(self._looking_start_ns, now, start_ns, end_ns)
        away_ns = max(0, present_ns - looking_ns)
        return UtteranceAttention(
            duration_s=duration_s,
            away_ratio=min(1.0, away_ns / (duration_s * 1e9)),
            finished_ns=end_ns,
        )

    @staticmethod
    def _overlap(intervals: deque[tuple[int, int]], start_ns: int, end_ns: int) -> int:
        total = 0
        for begin, finish in intervals:
            total += max(0, min(finish, end_ns) - max(begin, start_ns))
        return total

    @staticmethod
    def _overlap_open(begin: int, finish: int, start_ns: int, end_ns: int) -> int:
        if begin == 0 or finish <= begin:
            return 0
        return max(0, min(finish, end_ns) - max(begin, start_ns))

    @staticmethod
    def _append_interval(intervals: deque[tuple[int, int]], begin_ns: int, end_ns: int) -> None:
        if begin_ns and end_ns > begin_ns:
            intervals.append((begin_ns, end_ns))

    def _trim(self, now_ns: int) -> None:
        cutoff_ns = now_ns - int(_INTERVAL_RETENTION_S * 1e9)
        for intervals in (self._present_intervals, self._looking_intervals):
            while intervals and intervals[0][1] < cutoff_ns:
                intervals.popleft()
