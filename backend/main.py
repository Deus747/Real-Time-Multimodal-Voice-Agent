"""FastAPI application exposing WebRTC (/webrtc/offer), WebSocket (/ws/stream), REST APIs, and HUD."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import MODELS_DIR, REPO_ROOT, ensure_local_model_env, load_config
from backend.core.session import SessionOrchestrator
from backend.inference import create_engine

ensure_local_model_env()

logger = logging.getLogger(__name__)
FRONTEND_DIR = REPO_ROOT / "frontend"

app_state: dict[str, Any] = {
    "config": load_config(),
    "peer_connections": set(),
    "sessions": set(),
}


class EngineSwitchRequest(BaseModel):
    profile: str


class WebRTCOfferRequest(BaseModel):
    sdp: str
    type: str
    profile: str | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_local_model_env()
    yield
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
    title="AURA-RT Multimodal Voice Agent",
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
    return Response(status_code=204)


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    config = app_state["config"]
    engine = create_engine(config.active_profile, config)
    try:
        engine_health = await engine.health()
    finally:
        await engine.close()

    return {
        "status": "ok",
        "active_profile": config.active_profile,
        "available_profiles": list(config.profiles.keys()),
        "models_dir": str(MODELS_DIR),
        "engine": engine_health,
        "active_sessions": len(app_state["sessions"]),
    }


@app.post("/api/config/engine")
async def api_switch_engine(body: EngineSwitchRequest) -> dict[str, Any]:
    config = app_state["config"]
    if body.profile not in config.profiles:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown profile '{body.profile}'. Available: {list(config.profiles.keys())}",
        )
    config.active_profile = body.profile
    engine = create_engine(body.profile, config)
    try:
        health = await engine.health()
    finally:
        await engine.close()
    return {"status": "ok", "active_profile": body.profile, "engine": health}


@app.post("/webrtc/offer")
async def webrtc_offer(offer: WebRTCOfferRequest) -> JSONResponse:
    try:
        from aiortc import RTCPeerConnection, RTCSessionDescription
        from av.audio.resampler import AudioResampler
    except ImportError as exc:
        raise HTTPException(status_code=501, detail=f"aiortc/av unavailable: {exc}") from exc

    config = app_state["config"]
    profile = offer.profile or config.active_profile
    pc = RTCPeerConnection()
    app_state["peer_connections"].add(pc)

    session = SessionOrchestrator(config=config, profile=profile)
    app_state["sessions"].add(session)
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
        t.add_done_callback(bg_tasks.discard)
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
async def websocket_stream(
    websocket: WebSocket,
    profile: str | None = Query(default=None),
) -> None:
    await websocket.accept()
    config = app_state["config"]
    selected_profile = profile if (profile and profile in config.profiles) else config.active_profile
    send_lock = asyncio.Lock()

    async def send_json(payload: dict[str, Any]) -> None:
        async with send_lock:
            await websocket.send_text(json.dumps(payload))

    async def send_binary(payload: bytes) -> None:
        async with send_lock:
            await websocket.send_bytes(payload)

    session = SessionOrchestrator(
        config=config,
        profile=selected_profile,
        send_json=send_json,
        send_binary=send_binary,
    )
    app_state["sessions"].add(session)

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
        app_state["sessions"].discard(session)
        await session.close()


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
