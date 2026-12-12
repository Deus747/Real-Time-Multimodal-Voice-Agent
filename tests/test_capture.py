"""Session capture tests: the on-disk layout `benchmarks/replay.py` consumes.

Each inbound packet becomes one events.jsonl line whose audio offset/size seek into
audio.pcm, plus one frames/<seq>.jpg file for video packets.
"""

from __future__ import annotations

import json
import struct

import cv2
import numpy as np
import pytest

from backend.core.capture import (
    ENV_VAR,
    MSG_AUDIO_IN,
    MSG_VIDEO_IN,
    SessionCapture,
    capture_from_env,
)


def _jpeg() -> bytes:
    ok, encoded = cv2.imencode(".jpg", np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


@pytest.mark.asyncio
async def test_capture_records_audio_frames_and_events(tmp_path, monkeypatch) -> None:
    """Audio payloads concatenate byte-exactly, the frame file matches its packet, and the
    event offsets/sizes address the recorded files."""
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    cap = capture_from_env()
    assert isinstance(cap, SessionCapture)
    assert cap.directory.parent == tmp_path

    audio_a = bytes(range(256)) * 4  # 1024 bytes = one 32 ms PCM16 frame
    audio_b = bytes(range(255, -1, -1)) * 4
    frame = _jpeg()
    capture_ts_ms = 1234.5678

    cap.record(struct.pack("<BI", MSG_AUDIO_IN, 7) + audio_a)
    cap.record(struct.pack("<BId", MSG_VIDEO_IN, 7, capture_ts_ms) + frame)
    cap.record(struct.pack("<BI", MSG_AUDIO_IN, 8) + audio_b)
    cap.close()  # drains the writer thread and closes the files

    pcm = (cap.directory / "audio.pcm").read_bytes()
    assert pcm == audio_a + audio_b

    frames = sorted((cap.directory / "frames").iterdir())
    assert [p.name for p in frames] == ["000000.jpg"]
    assert frames[0].read_bytes() == frame

    lines = (cap.directory / "events.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    assert [e["type"] for e in events] == ["audio_in", "video_in", "audio_in"]
    assert [e["epoch"] for e in events] == [7, 7, 8]
    assert [e["t_ms"] for e in events] == sorted(e["t_ms"] for e in events)

    first, video, second = events
    assert (first["offset"], first["size"]) == (0, len(audio_a))
    assert (second["offset"], second["size"]) == (len(audio_a), len(audio_b))
    assert pcm[first["offset"] : first["offset"] + first["size"]] == audio_a
    assert pcm[second["offset"] : second["offset"] + second["size"]] == audio_b

    assert video["frame"] == "frames/000000.jpg"
    assert video["size"] == len(frame)
    assert video["capture_ts_ms"] == pytest.approx(1234.568)
    assert (cap.directory / video["frame"]).stat().st_size == video["size"]


@pytest.mark.asyncio
async def test_capture_disabled_writes_nothing(tmp_path, monkeypatch) -> None:
    """Without VOICE_AGENT_CAPTURE_DIR recording is a no-op: no session directory, no files."""
    monkeypatch.delenv(ENV_VAR, raising=False)
    cap = capture_from_env()
    assert not isinstance(cap, SessionCapture)

    cap.record(struct.pack("<BI", MSG_AUDIO_IN, 1) + b"\x00\x01" * 512)
    cap.record(struct.pack("<BId", MSG_VIDEO_IN, 1, 1.0) + _jpeg())
    await cap.aclose()

    assert list(tmp_path.iterdir()) == []
