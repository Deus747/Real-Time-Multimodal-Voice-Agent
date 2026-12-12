"""FastAPI app: WebRTC (/webrtc/offer) and WebSocket (/ws/stream) transports, health API, HUD.

Each client connection gets its own `SessionOrchestrator`. GPU models are shared process-wide
and warmed once at startup; sessions wait for that warmup so no user turn runs cold.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import REPO_ROOT, ensure_local_model_env, load_config
from backend.core.session import SessionOrchestrator
from backend.inference import warm_pipeline
from backend.inference.llama_server import llama_server_healthy

ensure_local_model_env()

logger = logging.getLogger(__name__)
# uvicorn configures only its own loggers; give the backend's per-turn [TURN] timing lines a handler
if not logging.getLogger("backend").handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger("backend").addHandler(_handler)
    logging.getLogger("backend").setLevel(logging.INFO)
FRONTEND_DIR = REPO_ROOT / "frontend"

app_state: dict[str, Any] = {
    "config": load_config(),
    "peer_connections": set(),
    "sessions": set(),
    # Startup warmup progress, exposed through /api/health
    "prewarm": {"done": False},
}
# Set once GPU warmup has finished (or is disabled); new sessions wait on it
_prewarm_done = asyncio.Event()


class WebRTCOfferRequest(BaseModel):
    sdp: str
    type: str


async def _prewarm_pipeline() -> None:
    """Run the shared GPU warmup once, then release the sessions waiting on `_prewarm_done`."""
    status = app_state["prewarm"]
    t0 = asyncio.get_running_loop().time()
    try:
        status.update(await warm_pipeline(app_state["config"]))
    except Exception as exc:
        # The message already names the failed component, the cause and the fix; the HUD
        # shows it through /api/health instead of reporting the models as ready.
        status["error"] = str(exc)
        logger.error("GPU startup failed: %s", exc)
    finally:
        status["done"] = True
        status["seconds"] = round(asyncio.get_running_loop().time() - t0, 1)
        _prewarm_done.set()
        logger.info("Pipeline prewarm finished: %s", status)


async def _create_session(**kwargs: Any) -> SessionOrchestrator:
    """Wait for the startup warmup, then build and register a session."""
    await _prewarm_done.wait()
    session = SessionOrchestrator(config=app_state["config"], **kwargs)
    app_state["sessions"].add(session)
    return session


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Start the GPU prewarm and close peer connections and sessions on shutdown."""
    ensure_local_model_env()
    prewarm_task: asyncio.Task[None] | None = None
    if os.environ.get("VOICE_AGENT_PREWARM", "1") != "0":
        prewarm_task = asyncio.create_task(_prewarm_pipeline())
    else:
        app_state["prewarm"]["done"] = True
        _prewarm_done.set()
    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()

    def _proactor_exception_handler(
        ev_loop: asyncio.AbstractEventLoop,
        context: dict[str, Any],
    ) -> None:
        # Windows proactor loops log a ConnectionResetError (WinError 10054) whenever a browser
        # drops a socket; those are normal disconnects, not errors.
        exc = context.get("exception")
        if isinstance(exc, ConnectionResetError) or (
            isinstance(exc, OSError) and getattr(exc, "winerror", None) == 10054
        ):
            return
        if prev_handler is not None:
            prev_handler(ev_loop, context)
        else:
            ev_loop.default_exception_handler(context)

    loop.set_exception_handler(_proactor_exception_handler)
    try:
        yield
    finally:
        if prewarm_task is not None and not prewarm_task.done():
            prewarm_task.cancel()
        if prev_handler is not None:
            loop.set_exception_handler(prev_handler)
        for pc in list(app_state["peer_connections"]):
            try:
                await asyncio.wait_for(pc.close(), timeout=5.0)
            except Exception:
                pass
        app_state["peer_connections"].clear()
        for sess in list(app_state["sessions"]):
            try:
                await sess.close()
            except Exception:
                pass
        app_state["sessions"].clear()


app = FastAPI(
    title="Real-Time Multimodal Voice Agent",
    version="1.0.0",
    lifespan=lifespan,
)

cfg = app_state["config"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.server.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/favicon.ico", include_in_schema=False)
async def favicon() -> Response:
    """Answer the browser favicon request without a body."""
    return Response(status_code=204)


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    """Report prewarm progress, llama-server reachability, and active sessions."""
    llm = app_state["config"].llm
    return {
        "status": "ok",
        "llm": {
            "model": llm.model,
            "base_url": llm.base_url,
            "reachable": await llama_server_healthy(llm.base_url, timeout_s=0.5),
        },
        "active_sessions": len(app_state["sessions"]),
        "prewarm": app_state["prewarm"],
    }


@app.post("/webrtc/offer")
async def webrtc_offer(offer: WebRTCOfferRequest) -> JSONResponse:
    """Wrap setup so a failed offer closes/removes the half-created session and peer connection."""
    setup: dict[str, Any] = {}
    try:
        return await _webrtc_offer_impl(offer, setup)
    except HTTPException:
        raise
    except Exception as exc:
        session = setup.get("session")
        if session is not None:
            app_state["sessions"].discard(session)
            try:
                await session.close()
            except Exception:
                pass
        pc = setup.get("pc")
        if pc is not None:
            app_state["peer_connections"].discard(pc)
            try:
                await pc.close()
            except Exception:
                pass
        logger.warning("WebRTC offer setup failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"WebRTC setup failed: {exc}") from exc


async def _webrtc_offer_impl(
    offer: WebRTCOfferRequest, setup: dict[str, Any]
) -> JSONResponse:
    try:
        from aiortc import RTCPeerConnection, RTCSessionDescription
        from av.audio.resampler import AudioResampler
    except ImportError as exc:
        raise HTTPException(status_code=501, detail=f"aiortc/av unavailable: {exc}") from exc

    config = app_state["config"]
    session = await _create_session()
    setup["session"] = session
    pc = RTCPeerConnection()
    setup["pc"] = pc
    app_state["peer_connections"].add(pc)
    dc_ref: dict[str, Any] = {"channel": None}
    bg_tasks: set[asyncio.Task[Any]] = set()
    cleaned_up = False

    async def send_json(payload: dict[str, Any]) -> None:
        ch = dc_ref["channel"]
        if ch is not None and ch.readyState == "open":
            ch.send(json.dumps(payload))

    async def send_binary(payload: bytes) -> None:
        ch = dc_ref["channel"]
        if ch is not None and ch.readyState == "open":
            ch.send(payload)

    session.set_senders(send_json, send_binary)
    await session.start()

    def _spawn(coro: Any) -> asyncio.Task[Any]:
        t = asyncio.create_task(coro)
        bg_tasks.add(t)

        def _done(task: asyncio.Task[Any]) -> None:
            bg_tasks.discard(task)
            if not task.cancelled():
                try:
                    task.exception()
                except asyncio.CancelledError:
                    pass

        t.add_done_callback(_done)
        return t

    async def _cleanup_pc() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        for t in list(bg_tasks):
            if not t.done():
                t.cancel()
        if bg_tasks:
            await asyncio.gather(*bg_tasks, return_exceptions=True)
        app_state["peer_connections"].discard(pc)
        app_state["sessions"].discard(session)
        await session.close()
        ch = dc_ref["channel"]
        if ch is not None and ch.readyState != "closed":
            try:
                ch.close()
            except Exception:
                pass
        if pc.connectionState != "closed":
            try:
                await asyncio.wait_for(pc.close(), timeout=5.0)
            except Exception:
                pass

    @pc.on("datachannel")
    def on_datachannel(channel: Any) -> None:
        dc_ref["channel"] = channel

        @channel.on("open")
        def on_open() -> None:
            _spawn(send_json({"type": "epoch_sync", "epoch": session.epoch_counter.current}))
            _spawn(send_json({"type": "agent_state", "state": "IDLE"}))

        if channel.readyState == "open":
            _spawn(send_json({"type": "epoch_sync", "epoch": session.epoch_counter.current}))
            _spawn(send_json({"type": "agent_state", "state": "IDLE"}))

        @channel.on("message")
        def on_message(message: Any) -> None:
            if isinstance(message, (bytes, bytearray)):
                _spawn(session.handle_binary_packet(bytes(message)))
            elif isinstance(message, str):
                try:
                    parsed = json.loads(message)
                    if isinstance(parsed, dict):
                        _spawn(session.handle_json_message(parsed))
                except json.JSONDecodeError:
                    pass

    @pc.on("track")
    def on_track(track: Any) -> None:
        if track.kind == "audio":
            resampler = AudioResampler(format="s16", layout="mono", rate=16000)

            async def _read_audio() -> None:
                pcm_buf = bytearray()
                frame_bytes = config.audio.frame_samples * 2
                try:
                    while True:
                        frame = await track.recv()
                        for resampled in resampler.resample(frame):
                            pcm_buf.extend(resampled.to_ndarray().astype(np.int16).tobytes())
                        while len(pcm_buf) >= frame_bytes:
                            chunk = bytes(pcm_buf[:frame_bytes])
                            del pcm_buf[:frame_bytes]
                            await session.handle_audio_frame(chunk)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass

            _spawn(_read_audio())

        elif track.kind == "video":

            async def _read_video() -> None:
                try:
                    while True:
                        frame = await track.recv()
                        bgr = frame.to_ndarray(format="bgr24")
                        await session.handle_video_frame(bgr, is_rgb=False)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    pass

            _spawn(_read_video())

    @pc.on("connectionstatechange")
    async def on_connectionstatechange() -> None:
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await _cleanup_pc()

    await pc.setRemoteDescription(RTCSessionDescription(sdp=offer.sdp, type=offer.type))
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)
    return JSONResponse({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})


@app.websocket("/ws/stream")
async def websocket_stream(websocket: WebSocket) -> None:
    """Binary WebSocket transport: one session per connection."""
    await websocket.accept()
    send_lock = asyncio.Lock()
    ws_closed = False

    async def send_json(payload: dict[str, Any]) -> None:
        if ws_closed:
            return
        try:
            async with send_lock:
                if not ws_closed:
                    await websocket.send_text(json.dumps(payload))
        except (WebSocketDisconnect, ConnectionResetError, RuntimeError):
            pass

    async def send_binary(payload: bytes) -> None:
        if ws_closed:
            return
        try:
            async with send_lock:
                if not ws_closed:
                    await websocket.send_bytes(payload)
        except (WebSocketDisconnect, ConnectionResetError, RuntimeError):
            pass

    session = await _create_session(send_json=send_json, send_binary=send_binary)
    try:
        await session.start()
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if "bytes" in message and message["bytes"] is not None:
                await session.handle_binary_packet(message["bytes"])
            elif "text" in message and message["text"] is not None:
                try:
                    parsed = json.loads(message["text"])
                    if isinstance(parsed, dict):
                        await session.handle_json_message(parsed)
                except json.JSONDecodeError:
                    pass
    except WebSocketDisconnect:
        pass
    finally:
        ws_closed = True
        app_state["sessions"].discard(session)
        await session.close()


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
