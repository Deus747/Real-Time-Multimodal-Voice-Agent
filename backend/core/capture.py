"""Optional packet capture for replaying real browser traffic offline.

Enabled by `VOICE_AGENT_CAPTURE_DIR`; each session then writes
`<dir>/<YYYYmmdd_HHMMSS>_<session id>/` with:

- `audio.pcm`: every inbound 16 kHz PCM16 mono payload, concatenated in arrival order
- `frames/<seq>.jpg`: every inbound camera frame, one file per packet
- `events.jsonl`: one line per inbound packet with a monotonic timestamp, type, epoch and
  either the audio byte offset/size or the frame file (plus the client capture timestamp
  when the packet carries one)

Packet parsing happens on the event loop (a couple of struct reads), all file writes happen on
a daemon thread fed by a queue, and a disabled capture is a no-op object so a session that does
not opt in pays only one method call per packet. `benchmarks/replay.py` consumes the directory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import struct
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

ENV_VAR = "VOICE_AGENT_CAPTURE_DIR"
MSG_AUDIO_IN = 0x01
MSG_VIDEO_IN = 0x02
_JPEG_MAGIC = b"\xff\xd8"
_EVENT_MAX_BATCH = 64


@dataclass(slots=True)
class _Write:
    kind: str
    payload: bytes
    line: bytes
    frame_name: str | None = None


class SessionCapture:
    """Record one session's inbound packets; writes are drained by a daemon thread."""

    def __init__(self, root: Path) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.directory = root / f"{stamp}_{uuid.uuid4().hex[:8]}"
        (self.directory / "frames").mkdir(parents=True)
        self._audio_file = (self.directory / "audio.pcm").open("wb", buffering=256 * 1024)
        self._events_file = (self.directory / "events.jsonl").open("wb", buffering=64 * 1024)
        self._t0 = time.monotonic()
        self._audio_offset = 0
        self._frame_seq = 0
        self._queue: queue.SimpleQueue[_Write | None] = queue.SimpleQueue()
        self._closed = False
        self._failed = False
        self._writer = threading.Thread(
            target=self._writer_loop, name="session-capture", daemon=True
        )
        self._writer.start()
        logger.info("Recording session capture to %s", self.directory)

    def record(self, packet: bytes) -> None:
        """Queue one raw inbound wire packet (called from the event loop)."""
        if self._closed or self._failed or len(packet) < 5:
            return
        msg_type = packet[0]
        (epoch,) = struct.unpack_from("<I", packet, 1)
        if msg_type not in (MSG_AUDIO_IN, MSG_VIDEO_IN):
            return
        payload = packet[5:]
        if not payload:
            return
        t_ms = round((time.monotonic() - self._t0) * 1000.0, 3)
        if msg_type == MSG_AUDIO_IN:
            event = {
                "t_ms": t_ms,
                "type": "audio_in",
                "epoch": epoch,
                "offset": self._audio_offset,
                "size": len(payload),
            }
            self._audio_offset += len(payload)
            self._queue.put_nowait(_Write("audio", payload, _json_line(event)))
            return

        # The video header is type+epoch today and type+epoch+float64 capture timestamp under
        # the newer contract. Detect it from the JPEG SOI marker instead of a build-time flag so
        # captures stay readable when the browser and server headers evolve independently.
        capture_ts_ms: float | None = None
        if payload[:2] == _JPEG_MAGIC:
            frame = payload
        elif len(payload) >= 10 and payload[8:10] == _JPEG_MAGIC:
            (capture_ts_ms,) = struct.unpack_from("<d", payload, 0)
            frame = payload[8:]
        else:
            frame = payload  # not a decodable JPEG; keep the bytes so the packet can be inspected
        frame_name = f"frames/{self._frame_seq:06d}.jpg"
        self._frame_seq += 1
        event = {
            "t_ms": t_ms,
            "type": "video_in",
            "epoch": epoch,
            "frame": frame_name,
            "size": len(frame),
        }
        if capture_ts_ms is not None:
            event["capture_ts_ms"] = round(capture_ts_ms, 3)
        self._queue.put_nowait(
            _Write("video", frame, _json_line(event), frame_name=frame_name)
        )

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def close(self) -> None:
        """Drain queued writes and stop the writer thread (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._writer.join(timeout=15.0)
        if self._writer.is_alive():
            logger.warning("Session capture writer did not stop within 15s")
        else:
            self._audio_file.close()
            self._events_file.close()
            logger.info("Session capture complete: %s", self.directory)

    def _writer_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                batch = [item]
                # Drain what is already queued so the file flush is once per batch, not per packet
                while len(batch) < _EVENT_MAX_BATCH:
                    try:
                        nxt = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._write_batch(batch)
                        return
                    batch.append(nxt)
                self._write_batch(batch)
        except Exception:
            logger.exception("Session capture writer failed")
        finally:
            try:
                self._audio_file.flush()
                self._events_file.flush()
            except Exception:
                pass

    def _write_batch(self, batch: list[_Write]) -> None:
        if self._failed:
            return
        try:
            for item in batch:
                if item.kind == "audio":
                    self._audio_file.write(item.payload)
                elif item.frame_name is not None:
                    (self.directory / item.frame_name).write_bytes(item.payload)
                self._events_file.write(item.line + b"\n")
            self._audio_file.flush()
            self._events_file.flush()
        except OSError as exc:
            # A full disk must not stall or kill the session: report once and stop recording.
            logger.warning("Session capture stopped after write error: %s", exc)
            self._failed = True


class _NullCapture:
    """Disabled capture: one cheap call per packet, no allocations, no files."""

    __slots__ = ()

    def record(self, packet: bytes) -> None:
        return None

    async def aclose(self) -> None:
        return None


_NULL_CAPTURE = _NullCapture()


def capture_from_env() -> SessionCapture | _NullCapture:
    """Build the recorder configured by `VOICE_AGENT_CAPTURE_DIR`, or the no-op recorder."""
    root = os.environ.get(ENV_VAR, "").strip()
    if not root:
        return _NULL_CAPTURE
    try:
        return SessionCapture(Path(root))
    except OSError as exc:
        logger.warning("Cannot create session capture under %s: %s", root, exc)
        return _NULL_CAPTURE


def _json_line(event: dict[str, object]) -> bytes:
    return json.dumps(event, separators=(",", ":")).encode("ascii")
