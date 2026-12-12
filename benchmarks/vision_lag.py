"""Camera -> face_state lag breakdown for the video pipeline.

Drives the real `SessionOrchestrator` video path in-process with browser-like JPEG frames at
~4.5 fps and reports, per stage, the P50 of the camera-to-face_state chain:

    client capture -> receive (queue) -> JPEG decode -> MediaPipe (face_state) -> frame filter -> send

The wire format is the browser one: `<BId` (type 0x02, epoch, client capture ts in ms) + JPEG.
`--legacy-header` sends the old 5-byte `<BI` header so the same script can measure a checkout
that predates the timestamped header (the timestamp is then approximated from the send clock).

Run from the repo root, wrapped in the GPU lock because the session loads Parakeet/MediaPipe:

    flock .scratch/gpu.lock .venv/Scripts/python.exe -m benchmarks.vision_lag --frames 60

The VLM/TTS engine is replaced with a no-op so only the vision path is exercised.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import av
import cv2

import backend.gpu  # noqa: F401  (preload CUDA/cuDNN DLLs before any ORT session)
from backend.config import REPO_ROOT, load_config
from backend.core.session import MSG_VIDEO_IN, SessionOrchestrator
from backend.inference.base import AudioOutputChunk, InferenceEngine

SEND_INTERVAL_S = 0.22  # matches the browser's 220 ms frame pump
FRAME_SIDE = 384
JPEG_QUALITY = 68

MODEL_PATHS = (
    ("vad", "silero_model"),
    ("speaker_id", "model_path"),
    ("turn_detector", "model_path"),
    ("asr", "model_dir"),
    ("vision", "mobileclip_model"),
    ("vision", "face_landmarker_model"),
)


class _NullEngine(InferenceEngine):
    """No-op inference engine: this benchmark only exercises the vision path."""

    name = "vision-benchmark-null"

    async def warmup(self) -> None:
        return None

    async def synthesize_greeting(self, text: str, epoch: int = 0) -> Any:
        if False:  # pragma: no cover - keeps this an async generator
            yield AudioOutputChunk(epoch=epoch)

    def stream_response(self, request: Any) -> Any:
        async def _empty() -> Any:
            if False:  # pragma: no cover
                yield AudioOutputChunk(epoch=request.epoch)

        return _empty()

    async def health(self) -> dict[str, Any]:
        return {"ready": True}


def _remap_models(config: Any, models_root: Path) -> None:
    """Point model paths at another checkout's weights (ovnfs checkouts start without them)."""
    for section, attr in MODEL_PATHS:
        setattr(getattr(config, section), attr, str(models_root / getattr(getattr(config, section), attr).split("models/")[-1]))


def load_frames(max_frames: int) -> list[bytes]:
    """Decode the benchmark clip into 384x384 JPEGs, one every 6th frame like the e2e harness."""
    clip = REPO_ROOT / "benchmarks" / "fixtures" / "youtube_test.mp4"
    if not clip.is_file():
        raise SystemExit(f"missing benchmark clip: {clip}")
    container = av.open(str(clip))
    encoded: list[bytes] = []
    for idx, frame in enumerate(container.decode(video=0)):
        if idx % 6:
            continue
        bgr = cv2.resize(frame.to_ndarray(format="bgr24"), (FRAME_SIDE, FRAME_SIDE), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            encoded.append(buf.tobytes())
        if len(encoded) >= max_frames:
            break
    container.close()
    if not encoded:
        raise SystemExit("benchmark clip produced no frames")
    return encoded


def pct(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    lo, hi = int(rank), min(int(rank) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def describe(label: str, values: list[float]) -> str:
    if not values:
        return f"{label:26s} n=0"
    return (
        f"{label:26s} n={len(values):3d}  p50={pct(values, 50):7.1f}  "
        f"p90={pct(values, 90):7.1f}  mean={statistics.fmean(values):7.1f} ms"
    )


class Recorder:
    """Collects the timing points patched into the session's video path."""

    def __init__(self) -> None:
        self.received_perf_ns: int = 0
        self.queue_ms: list[float] = []
        self.chain_ms: list[float] = []
        self.filter_ms: list[float] = []
        self.face_ms: list[float] = []
        self.filter_decode_ms: list[float] = []
        self.face_decode_ms: list[float] = []
        self.lag_echo_ms: list[float] = []
        self.lag_send_ms: list[float] = []
        self.sent_capture_wall_ms: list[float] = []
        self.face_states: int = 0
        self.keyframes: int = 0
        self.face_state_bytes: list[int] = []

    def reset(self) -> None:
        """Drop warm-up samples: the first frames pay ORT/MediaPipe first-run costs."""
        for name in (
            "queue_ms", "chain_ms", "filter_ms", "face_ms", "filter_decode_ms",
            "face_decode_ms", "lag_echo_ms", "lag_send_ms", "sent_capture_wall_ms",
            "face_state_bytes",
        ):
            getattr(self, name).clear()
        self.face_states = 0
        self.keyframes = 0

    def patch(self, session: SessionOrchestrator) -> None:
        recorder = self

        original_process_one = session._process_one_video_frame

        async def process_one_with_queue() -> None:
            start_ns = time.perf_counter_ns()
            if recorder.received_perf_ns:
                recorder.queue_ms.append((start_ns - recorder.received_perf_ns) / 1e6)
            await original_process_one()

        session._process_one_video_frame = process_one_with_queue  # type: ignore[method-assign]

        original_face_stage = session._decode_and_extract_face_sync
        original_filter_stage = session._filter_frame_sync
        face_stage_ms = [0.0]

        def face_stage_with_timing(*args: Any, **kwargs: Any) -> Any:
            start_ns = time.perf_counter_ns()
            try:
                return original_face_stage(*args, **kwargs)
            finally:
                face_stage_ms[0] = (time.perf_counter_ns() - start_ns) / 1e6

        def filter_stage_with_timing(*args: Any, **kwargs: Any) -> Any:
            start_ns = time.perf_counter_ns()
            try:
                return original_filter_stage(*args, **kwargs)
            finally:
                # Both stages run on the single vision worker; their sum is the per-frame vision
                # CPU time the face_state send in between does not count toward.
                recorder.chain_ms.append(
                    face_stage_ms[0] + (time.perf_counter_ns() - start_ns) / 1e6
                )

        session._decode_and_extract_face_sync = face_stage_with_timing  # type: ignore[method-assign]
        session._filter_frame_sync = filter_stage_with_timing  # type: ignore[method-assign]

        original_filter = session.visual_buffer.process_frame

        def filter_with_timing(*args: Any, **kwargs: Any) -> Any:
            start_ns = time.perf_counter_ns()
            try:
                return original_filter(*args, **kwargs)
            finally:
                recorder.filter_ms.append((time.perf_counter_ns() - start_ns) / 1e6)

        session.visual_buffer.process_frame = filter_with_timing  # type: ignore[method-assign]

        original_face = session.face_extractor.process_frame

        def face_with_timing(*args: Any, **kwargs: Any) -> Any:
            start_ns = time.perf_counter_ns()
            try:
                return original_face(*args, **kwargs)
            finally:
                recorder.face_ms.append((time.perf_counter_ns() - start_ns) / 1e6)

        session.face_extractor.process_frame = face_with_timing  # type: ignore[method-assign]

        original_filter_decode = session.visual_buffer._decode_and_resize

        def filter_decode_with_timing(*args: Any, **kwargs: Any) -> Any:
            start_ns = time.perf_counter_ns()
            try:
                return original_filter_decode(*args, **kwargs)
            finally:
                recorder.filter_decode_ms.append((time.perf_counter_ns() - start_ns) / 1e6)

        session.visual_buffer._decode_and_resize = filter_decode_with_timing  # type: ignore[method-assign]

        original_face_decode = session.face_extractor._to_rgb

        def face_decode_with_timing(*args: Any, **kwargs: Any) -> Any:
            start_ns = time.perf_counter_ns()
            try:
                return original_face_decode(*args, **kwargs)
            finally:
                recorder.face_decode_ms.append((time.perf_counter_ns() - start_ns) / 1e6)

        session.face_extractor._to_rgb = face_decode_with_timing  # type: ignore[method-assign]

    def on_sent(self, capture_wall_ms: float) -> None:
        self.sent_capture_wall_ms.append(capture_wall_ms)

    def on_json(self, msg: dict[str, Any]) -> None:
        arrival_wall_ms = time.time() * 1000.0
        kind = msg.get("type")
        if kind == "face_state":
            self.face_states += 1
            self.face_state_bytes.append(len(str(msg)))
            frame_ts = msg.get("frame_ts_ms")
            if isinstance(frame_ts, (int, float)) and frame_ts > 0:
                self.lag_echo_ms.append(arrival_wall_ms - float(frame_ts))
            if self.sent_capture_wall_ms:
                self.lag_send_ms.append(arrival_wall_ms - self.sent_capture_wall_ms[-1])
        elif kind == "keyframe":
            self.keyframes += 1


async def measure(args: argparse.Namespace) -> None:
    config = load_config()
    if args.models_root:
        _remap_models(config, Path(args.models_root))

    recorder = Recorder()

    async def send_json(msg: dict[str, Any]) -> None:
        recorder.on_json(msg)

    async def send_binary(_payload: bytes) -> None:
        return None

    session = SessionOrchestrator(
        config=config,
        engine=_NullEngine(),
        send_json=send_json,
        send_binary=send_binary,
    )
    recorder.patch(session)

    frames = load_frames(args.frames + args.warmup)
    await session.start()
    if args.no_overlay_geometry:
        await session.handle_json_message({"type": "set_overlay", "geometry": False})
    await asyncio.sleep(0.2)  # let the video worker enter its wait loop

    header_fmt = "<BI" if args.legacy_header else "<BId"
    start = time.perf_counter()
    for idx, jpeg in enumerate(frames):
        due = start + idx * SEND_INTERVAL_S
        delay = due - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        capture_wall_ms = time.time() * 1000.0
        recorder.received_perf_ns = time.perf_counter_ns()
        if args.legacy_header:
            packet = struct.pack(header_fmt, MSG_VIDEO_IN, 0) + jpeg
        else:
            packet = struct.pack(header_fmt, MSG_VIDEO_IN, 0, capture_wall_ms) + jpeg
        recorder.on_sent(capture_wall_ms)
        await session.handle_binary_packet(packet)
        if idx + 1 == args.warmup:
            recorder.reset()
            session.profiler._samples.clear()  # type: ignore[attr-defined]
    await asyncio.sleep(1.0)  # drain the last frame

    request = session._build_turn_request(
        epoch=0, user_transcript="freshest frame check", user_audio_pcm16=b""
    )
    freshest_ok = bool(request.keyframes_jpeg) and request.keyframes_jpeg[-1] == frames[-1]
    summary = session.profiler.summary()["metrics"]
    await session.close()

    measured = args.frames
    print(f"\nvision lag breakdown — {measured} frames at {SEND_INTERVAL_S * 1000:.0f} ms spacing")
    print(f"wire header: {'legacy <BI (5 B)' if args.legacy_header else 'timestamped <BId (13 B)'}")
    print("-" * 78)
    for label, values in (
        ("camera -> face_state (echo)", recorder.lag_echo_ms),
        ("camera -> face_state (send approx)", recorder.lag_send_ms),
        ("server queue wait", recorder.queue_ms),
        ("vision chain total", recorder.chain_ms),
        ("  JPEG decode (filter, 1st)", recorder.filter_decode_ms),
        ("  JPEG decode (face, 2nd)", recorder.face_decode_ms),
        ("  frame filter total", recorder.filter_ms),
        ("  MediaPipe face", recorder.face_ms),
    ):
        print(describe(label, values))
    print(f"face_state msgs={recorder.face_states} keyframes={recorder.keyframes} "
          f"payload_mean={statistics.fmean(recorder.face_state_bytes) if recorder.face_state_bytes else 0:.0f} chars")
    print(f"freshest frame last for the VLM: {freshest_ok} "
          f"(keyframes_jpeg={len(request.keyframes_jpeg)})")
    if summary:
        print("-" * 78)
        for name in sorted(summary):
            if name.startswith("vision_"):
                metric = summary[name]
                print(f"{name:26s} n={metric['count']:3d}  p50={metric['p50']:7.1f}  "
                      f"p90={metric['p90']:7.1f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=60, help="measured frames (default 60)")
    parser.add_argument("--warmup", type=int, default=10, help="warm-up frames (default 10)")
    parser.add_argument("--models-root", default="", help="models/ directory of another checkout")
    parser.add_argument("--legacy-header", action="store_true", help="send the old 5-byte video header")
    parser.add_argument(
        "--no-overlay-geometry",
        action="store_true",
        help="hide the overlay so face_state carries no landmark geometry",
    )
    measure_args = parser.parse_args()
    asyncio.run(measure(measure_args))


if __name__ == "__main__":
    main()
