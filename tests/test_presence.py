"""Presence tracker tests: debounce, absence/return durations, gaze, per-utterance attention,
monotonic timestamps, and polling when the frame stream stalls."""

from __future__ import annotations

import time

import pytest

from backend.config import PresenceConfig
from backend.core.context import ConversationContextManager
from backend.core.events import FaceStateEvent, GazeDirection
from backend.core.presence import PresenceTracker

# Boundaries shared by the tests: 1.5 s without a face commits "left view", 1.0 s of off-camera
# gaze commits "looked away".
_CFG = PresenceConfig(absent_after_s=1.5, away_after_s=1.0, away_ratio_threshold=0.5)


def _base_ns() -> int:
    """Synthetic clock ahead of perf_counter_ns so a stalled test process cannot outrun it."""
    return time.perf_counter_ns() + 60_000_000_000


def _at(base_ns: int, ms: float) -> int:
    return base_ns + int(ms * 1_000_000)


def _face(
    base_ns: int,
    ms: float,
    *,
    present: bool = True,
    gaze: GazeDirection = "looking_at_camera",
) -> FaceStateEvent:
    return FaceStateEvent(
        epoch=1,
        timestamp_ns=_at(base_ns, ms),
        face_present=present,
        gaze_direction=gaze,
    )


def test_presence_single_dropped_frame_keeps_user_in_view() -> None:
    """One missed detection frame (32 ms) is below the debounce and must not flip presence."""
    tracker = PresenceTracker(_CFG)
    base = _base_ns()

    assert tracker.observe(_face(base, 0)) == []
    assert tracker.observe(_face(base, 32)) == []
    # A single dropped frame, then the next frame finds the face again.
    assert tracker.observe(_face(base, 64, present=False)) == []
    assert tracker.observe(_face(base, 96)) == []

    snap = tracker.snapshot(_at(base, 96))
    assert snap.present is True
    assert snap.ever_seen is True
    assert snap.looking_at_camera is True
    assert snap.last_event_kind is None


def test_presence_absence_commits_left_view_and_returned_spans_from_last_face() -> None:
    """left_view is committed after absent_after_s of missing frames, and the returned event's
    duration covers the whole time away, counted from the last frame that showed a face."""
    tracker = PresenceTracker(_CFG)
    base = _base_ns()

    tracker.observe(_face(base, 0))
    tracker.observe(_face(base, 100))  # last confirmed face frame

    # 0.9 s without a face is still inside the debounce window.
    assert tracker.observe(_face(base, 1000, present=False)) == []

    events = tracker.observe(_face(base, 1600, present=False))  # exactly 1.5 s since the face
    assert [e.kind for e in events] == ["left_view"]
    assert events[0].at_ns == _at(base, 1600)

    snap = tracker.snapshot(_at(base, 1600))
    assert snap.present is False
    assert snap.absent_for_s == pytest.approx(1.5)
    assert snap.last_event_kind == "left_view"

    # Back 2.4 s after the last face frame (the debounce time is part of the away duration).
    events = tracker.observe(_face(base, 2500))
    assert [e.kind for e in events] == ["returned"]
    assert events[0].duration_s == pytest.approx(2.4)

    snap = tracker.snapshot(_at(base, 2500))
    assert snap.present is True
    assert snap.absent_for_s == 0.0
    assert snap.last_event_kind == "returned"
    assert snap.last_event_duration_s == pytest.approx(2.4)


def test_presence_looking_away_needs_full_debounce() -> None:
    """Gaze away is only committed after away_after_s, so head jitter or a glance is ignored."""
    tracker = PresenceTracker(_CFG)
    base = _base_ns()

    tracker.observe(_face(base, 0))
    assert tracker.observe(_face(base, 200)) == []

    # Off-camera gaze starts at 400 ms; the debounce counts from that first away frame.
    assert tracker.observe(_face(base, 400, gaze="looking_left")) == []
    assert tracker.observe(_face(base, 1200, gaze="looking_left")) == []  # 0.8 s away
    snap = tracker.snapshot(_at(base, 1200))
    assert snap.looking_at_camera is True
    assert snap.last_event_kind is None

    assert tracker.observe(_face(base, 1399, gaze="looking_left")) == []  # 0.999 s away
    events = tracker.observe(_face(base, 1400, gaze="looking_left"))  # 1.0 s away
    assert [e.kind for e in events] == ["looked_away"]

    snap = tracker.snapshot(_at(base, 1400))
    assert snap.looking_at_camera is False
    assert snap.last_event_kind == "looked_away"


def test_presence_utterance_away_ratio_drives_looked_away_summary() -> None:
    """The per-utterance away_ratio decides whether the live context says the candidate looked
    away for most of their answer; a brief glance keeps the normal in-view sentence."""
    # Off-camera for the whole 4 s utterance: asked as the "most of their answer" case.
    tracker = PresenceTracker(_CFG)
    context = ConversationContextManager(presence=tracker)
    base = _base_ns()

    tracker.begin_utterance(_at(base, 0))
    tracker.observe(_face(base, 0))
    for ms in (200, 600, 1000, 1400):
        tracker.observe(_face(base, ms, gaze="user_away"))
    attention = tracker.end_utterance(_at(base, 4000))

    assert attention is not None
    assert attention.duration_s == pytest.approx(4.0)
    assert attention.away_ratio >= 0.5
    assert context.get_face_state_summary() == "The candidate looked away for most of their answer."

    # A glance that ends inside the debounce window leaves the user looking at the camera.
    tracker = PresenceTracker(_CFG)
    context = ConversationContextManager(presence=tracker)
    base = _base_ns()

    tracker.begin_utterance(_at(base, 0))
    tracker.observe(_face(base, 0))
    for ms in (200, 500, 900):
        tracker.observe(_face(base, ms, gaze="user_away"))
    tracker.observe(_face(base, 1100))  # back before away_after_s elapsed
    for ms in (1500, 3000, 3950):
        tracker.observe(_face(base, ms))
    attention = tracker.end_utterance(_at(base, 4000))

    assert attention is not None
    assert attention.away_ratio < 0.5
    assert context.get_face_state_summary() == "The candidate is in view and looking at the camera."


def test_presence_out_of_order_timestamps_do_not_rewind() -> None:
    """A stale frame timestamp (clock skew, reordered packet) must not rewind the tracker or
    fake a shorter absence."""
    tracker = PresenceTracker(_CFG)
    base = _base_ns()

    tracker.observe(_face(base, 0))
    tracker.observe(_face(base, 2000))

    # A frame stamped 1.5 s before the last observation is clamped to the current clock.
    assert tracker.observe(_face(base, 500, present=False)) == []
    snap = tracker.snapshot(_at(base, 500))
    assert snap.present is True
    assert snap.absent_for_s == 0.0

    assert tracker.observe(_face(base, 3000, present=False)) == []  # 1.0 s after the face
    events = tracker.observe(_face(base, 3600, present=False))  # 1.6 s after the face
    assert [e.kind for e in events] == ["left_view"]
    assert events[0].at_ns == _at(base, 3600)
    assert tracker.snapshot(_at(base, 3600)).absent_for_s == pytest.approx(1.6)


def test_presence_poll_commits_absence_after_frames_stop() -> None:
    """poll() applies the same absence debounce when no more frames arrive (camera paused)."""
    tracker = PresenceTracker(_CFG)
    base = _base_ns()

    tracker.observe(_face(base, 0))
    assert tracker.poll(_at(base, 1400)) == []
    assert tracker.snapshot(_at(base, 1400)).present is True

    events = tracker.poll(_at(base, 1500))
    assert [e.kind for e in events] == ["left_view"]
    snap = tracker.snapshot(_at(base, 1500))
    assert snap.present is False
    assert snap.absent_for_s == pytest.approx(1.5)

    # The committed absence is not emitted twice on later polls.
    assert tracker.poll(_at(base, 5000)) == []
