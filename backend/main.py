"""FastAPI application exposing WebRTC (/webrtc/offer), WebSocket (/ws/stream), REST APIs, and HUD."""

from __future__ import annotations

import asyncio
import json
import logging
import os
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

_initial_cfg = load_config()
_initial_cloud_prof = (
    _initial_cfg.profiles.get("deepseek_v4")
    or _initial_cfg.profiles.get("cloud_api")
    or {}
)
app_state: dict[str, Any] = {
    "config": _initial_cfg,
    "peer_connections": set(),
    "sessions": set(),
    "cloud_config": {
        "api_key": os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("CLOUD_API_KEY") or "",
        "base_url": str(
            os.environ.get("CLOUD_API_BASE_URL")
            or _initial_cloud_prof.get("base_url", "https://api.deepseek.com/v1")
        ),
        "model": str(
            os.environ.get("CLOUD_API_MODEL")
            or _initial_cloud_prof.get("model", "deepseek-flash")
        ),
        "reasoning_effort": str(
            os.environ.get("CLOUD_API_REASONING_EFFORT")
            or _initial_cloud_prof.get("reasoning_effort", "none")
        ),
        "vision_enabled": bool(_initial_cloud_prof.get("vision_enabled", True)),
        "tts_backend": str(_initial_cloud_prof.get("tts_backend", "kokoro")),
        "tts_voice": str(_initial_cloud_prof.get("tts_voice", "am_michael")),
    },
}


class EngineSwitchRequest(BaseModel):
    profile: str


class CloudConfigRequest(BaseModel):
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    vision_enabled: bool | None = None
    tts_backend: str | None = None
    tts_voice: str | None = None
    activate: bool = True


class WebRTCOfferRequest(BaseModel):
    sdp: str
    type: str
    profile: str | None = None


def _masked_cloud_status() -> dict[str, Any]:
    cloud = app_state["cloud_config"]
    key_set = bool(str(cloud.get("api_key", "")).strip())
    if not key_set:
        try:
            from backend.inference.cloud_api import CloudAPIEngine

            key_set = any(
                bool(CloudAPIEngine._resolve_setting(k))
                for k in ("DEEPSEEK_API_KEY", "CLOUD_API_KEY")
            )
        except Exception:
            pass
    return {
        "api_key_set": key_set,
        "base_url": str(cloud.get("base_url", "https://api.deepseek.com/v1")),
        "model": str(cloud.get("model", "deepseek-flash")),
        "reasoning_effort": str(cloud.get("reasoning_effort", "none")),
        "vision_enabled": bool(cloud.get("vision_enabled", True)),
        "tts_backend": str(cloud.get("tts_backend", "kokoro")),
        "tts_voice": str(cloud.get("tts_voice", "am_michael")),
    }


def _apply_cloud_to_engine(engine: Any) -> None:
    cloud = app_state["cloud_config"]
    if hasattr(engine, "configure"):
        try:
            kwargs: dict[str, Any] = {
                "base_url": cloud.get("base_url"),
                "model": cloud.get("model"),
                "vision_enabled": cloud.get("vision_enabled"),
                "reasoning_effort": cloud.get("reasoning_effort"),
                "tts_backend": cloud.get("tts_backend"),
                "tts_voice": cloud.get("tts_voice"),
            }
            if str(cloud.get("api_key", "")).strip():
                kwargs["api_key"] = cloud.get("api_key")
            for _ in range(4):
                try:
                    engine.configure(**kwargs)
                    break
                except TypeError as exc:
                    removed = False
                    for opt in ("tts_backend", "tts_voice", "reasoning_effort"):
                        if opt in str(exc) and opt in kwargs:
                            kwargs.pop(opt, None)
                            removed = True
                    if not removed:
                        kwargs.pop("tts_backend", None)
                        kwargs.pop("tts_voice", None)
                        kwargs.pop("reasoning_effort", None)
                        engine.configure(**kwargs)
                        break
        except Exception as exc:
            logger.warning("Cloud engine configure failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_local_model_env()
    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()

    def _proactor_exception_handler(
        ev_loop: asyncio.AbstractEventLoop,
        context: dict[str, Any],
    ) -> None:
        exc = context.get("exception")
        msg = str(context.get("message", ""))
        if isinstance(exc, ConnectionResetError) or (
            isinstance(exc, OSError) and getattr(exc, "winerror", None) == 10054
        ):
            if "_ProactorBasePipeTransport" in msg or "connection_lost" in msg or not msg:
                return
            return
        if prev_handler is not None:
            prev_handler(ev_loop, context)
        else:
            ev_loop.default_exception_handler(context)

    loop.set_exception_handler(_proactor_exception_handler)
    try:
        yield
    finally:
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
    _apply_cloud_to_engine(engine)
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
        "cloud_api": _masked_cloud_status(),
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
    _apply_cloud_to_engine(engine)
    try:
        health = await engine.health()
    finally:
        await engine.close()
    return {"status": "ok", "active_profile": body.profile, "engine": health}


@app.post("/api/config/cloud")
async def api_configure_cloud(body: CloudConfigRequest) -> dict[str, Any]:
    config = app_state["config"]
    cloud = app_state["cloud_config"]

    if body.api_key is not None:
        cloud["api_key"] = body.api_key.strip()
    if body.base_url is not None and body.base_url.strip():
        cloud["base_url"] = body.base_url.strip().rstrip("/")
    if body.model is not None and body.model.strip():
        cloud["model"] = body.model.strip()
    if body.reasoning_effort is not None and body.reasoning_effort.strip():
        effort = body.reasoning_effort.strip().lower()
        if effort not in ("none", "minimal", "low", "high"):
            raise HTTPException(
                status_code=400,
                detail="Invalid reasoning_effort. Must be one of: none, minimal, low, high",
            )
        cloud["reasoning_effort"] = effort
    if body.vision_enabled is not None:
        cloud["vision_enabled"] = bool(body.vision_enabled)
    if body.tts_backend is not None and body.tts_backend.strip():
        backend_val = body.tts_backend.strip().lower()
        if backend_val in ("kokoro", "piper"):
            cloud["tts_backend"] = backend_val
    if body.tts_voice is not None and body.tts_voice.strip():
        cloud["tts_voice"] = body.tts_voice.strip()

    target_profile = "deepseek_v4" if "deepseek_v4" in config.profiles else "cloud_api"
    for prof_name in ("deepseek_v4", "cloud_api"):
        if prof_name in config.profiles or prof_name == target_profile:
            prof = config.profiles.setdefault(prof_name, {"engine": "cloud_api"})
            prof["base_url"] = cloud["base_url"]
            prof["model"] = cloud["model"]
            prof["reasoning_effort"] = cloud["reasoning_effort"]
            prof["vision_enabled"] = cloud["vision_enabled"]
            prof["tts_backend"] = cloud["tts_backend"]
            prof["tts_voice"] = cloud["tts_voice"]

    if body.activate:
        config.active_profile = target_profile

    for sess in list(app_state["sessions"]):
        if body.activate and sess.active_profile not in ("deepseek_v4", "cloud_api"):
            try:
                await sess.switch_engine(target_profile)
            except Exception as exc:
                logger.warning("Live session hot-switch to %s failed: %s", target_profile, exc)
        sess.configure_cloud(cloud)

    return {
        "status": "ok",
        "active_profile": config.active_profile,
        "cloud_api": _masked_cloud_status(),
    }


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

    session = SessionOrchestrator(
        config=config,
        profile=profile,
        cloud_config=app_state["cloud_config"],
    )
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

    session = SessionOrchestrator(
        config=config,
        profile=selected_profile,
        cloud_config=app_state["cloud_config"],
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
        ws_closed = True
        app_state["sessions"].discard(session)
        await session.close()


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
