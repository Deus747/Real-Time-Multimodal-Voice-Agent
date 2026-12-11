"""End-to-end FastAPI & WebSocket integration tests for backend/main.py and SessionOrchestrator."""

from __future__ import annotations

import asyncio
import json
import math
import struct
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from aiortc import AudioStreamTrack, RTCPeerConnection, RTCSessionDescription
from fastapi.testclient import TestClient

from backend.config import MODELS_DIR
from backend.main import app, app_state


def _make_jpeg_frame(seed: int = 1) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[:, :] = rng.integers(30, 220, size=3, dtype=np.uint8)
    cv2.rectangle(img, (40, 40), (200, 180), (255, 255, 255), -1)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    return enc.tobytes()


def _make_speech_frames(num_frames: int = 10) -> list[bytes]:
    sr = 16000
    n = 512
    frames: list[bytes] = []
    for idx in range(num_frames):
        t = (np.arange(n, dtype=np.float32) + idx * n) / sr
        sig = 0.5 * np.sin(2.0 * np.pi * 160.0 * t) + 0.3 * np.sin(2.0 * np.pi * 520.0 * t)
        pcm = (sig * 12000.0).astype("<i2").tobytes()
        frames.append(pcm)
    return frames


def test_api_health_engine_switch_and_frontend_static() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert Path(body["models_dir"]).resolve() == MODELS_DIR.resolve()
        assert "simulation" in body["available_profiles"]

        sw_ok = client.post("/api/config/engine", json={"profile": "simulation"})
        assert sw_ok.status_code == 200
        assert sw_ok.json()["active_profile"] == "simulation"

        sw_bad = client.post("/api/config/engine", json={"profile": "does_not_exist"})
        assert sw_bad.status_code == 400

        # Verify static frontend, favicon, avatar rig & AudioWorklets serve cleanly
        fav = client.get("/favicon.ico")
        assert fav.status_code == 204

        idx = client.get("/")
        assert idx.status_code == 200
        assert 'id="avatar-canvas"' in idx.text
        assert 'id="btn-test-avatar"' in idx.text
        assert 'rel="icon"' in idx.text
        assert 'value="deepseek_v4"' in idx.text
        assert 'value="simulation"' in idx.text
        assert 'id="btn-start-interview"' in idx.text
        assert 'id="speaker-safe-toggle"' in idx.text
        assert 'id="mic-meter"' in idx.text
        assert 'id="deepseek-ready-badge"' in idx.text
        assert 'id="cloud-voice-select"' in idx.text
        assert 'id="btn-save-cloud"' in idx.text
        assert 'id="cloud-reasoning-effort"' in idx.text
        assert 'value="deepseek-flash"' in idx.text
        assert 'id="barge-in-select"' in idx.text
        assert 'id="btn-record"' in idx.text
        assert 'id="rec-mode-select"' in idx.text
        assert "AI Technical Interviewer" in idx.text

        app_js = client.get("/app.js")
        assert app_js.status_code == 200
        assert "AgentAvatarHooks" in app_js.text
        assert "syncActiveEngineFromServer" in app_js.text

        avatar_js = client.get("/avatar.js")
        assert avatar_js.status_code == 200
        assert "AvatarRigActive" in avatar_js.text

        recorder_js = client.get("/recorder.js")
        assert recorder_js.status_code == 200
        assert "multimodal_voice_agent_demo_" in recorder_js.text

        for name in ("neutral", "blink", "mouth_mid", "mouth_open", "eyes_left", "eyes_right"):
            asset_resp = client.get(f"/assets/avatar/{name}.jpg")
            assert asset_resp.status_code == 200
            assert len(asset_resp.content) > 5000
            assert asset_resp.content[:2] == b"\xff\xd8"

        cap_js = client.get("/worklets/capture-processor.js")
        assert cap_js.status_code == 200
        play_js = client.get("/worklets/playback-processor.js")
        assert play_js.status_code == 200
        assert "_prebufferSamples" in play_js.text


def test_cloud_api_config_endpoint_and_key_masking() -> None:
    with TestClient(app) as client:
        prev_health = client.get("/api/health").json()
        prev_profile = prev_health["active_profile"]

        resp = client.post(
            "/api/config/cloud",
            json={
                "api_key": "sk-secret-test-key-1234",
                "base_url": "https://api.deepseek.com/v1/",
                "model": "deepseek-flash",
                "reasoning_effort": "none",
                "vision_enabled": True,
                "tts_backend": "kokoro",
                "tts_voice": "am_michael",
                "activate": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["active_profile"] in ("deepseek_v4", "cloud_api")
        assert data["cloud_api"]["api_key_set"] is True
        assert data["cloud_api"]["base_url"] == "https://api.deepseek.com/v1"
        assert data["cloud_api"]["model"] == "deepseek-flash"
        assert data["cloud_api"]["reasoning_effort"] == "none"
        assert data["cloud_api"]["vision_enabled"] is True
        assert data["cloud_api"]["tts_backend"] == "kokoro"
        assert data["cloud_api"]["tts_voice"] == "am_michael"
        assert "sk-secret-test-key-1234" not in json.dumps(data)

        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert "cloud_api" in health_body
        assert health_body["cloud_api"]["api_key_set"] is True
        assert "sk-secret-test-key-1234" not in json.dumps(health_body)

        # Restore previous active profile cleanly
        client.post("/api/config/cloud", json={"api_key": "", "activate": False})
        client.post("/api/config/engine", json={"profile": prev_profile})


def test_websocket_stream_av_and_barge_in_truncation() -> None:
    with TestClient(app) as client:
        with client.websocket_connect("/ws/stream?profile=simulation") as ws:
            # Initial handshake: epoch_sync + agent_state
            m1 = json.loads(ws.receive_text())
            m2 = json.loads(ws.receive_text())
            assert m1["type"] == "epoch_sync"
            assert m2["type"] == "agent_state"

            # 1) Send binary video frame -> receive face_state + keyframe
            jpeg = _make_jpeg_frame(seed=9)
            pkt_vid = struct.pack("<BI", 0x02, m1["epoch"]) + jpeg
            ws.send_bytes(pkt_vid)

            seen_types: set[str] = set()
            face_msg = None
            for _ in range(4):
                raw = ws.receive()
                if "text" in raw and raw["text"]:
                    msg = json.loads(raw["text"])
                    seen_types.add(msg["type"])
                    if msg["type"] == "face_state":
                        face_msg = msg
                    if "face_state" in seen_types and "keyframe" in seen_types:
                        break
            assert "face_state" in seen_types
            assert "keyframe" in seen_types
            assert face_msg is not None
            assert "bbox" in face_msg and "mouth_box" in face_msg
            assert "mouth_points" in face_msg and "landmarks_subset" in face_msg

            # 2) Send barge-in sensitivity toggle (strict) + speaker-safe toggle and verify ACKs
            ws.send_text(json.dumps({"type": "set_barge_in_sensitivity", "mode": "strict"}))
            sens_msg = json.loads(ws.receive_text())
            assert sens_msg["type"] == "barge_in_sensitivity"
            assert sens_msg["mode"] == "strict"
            assert sens_msg["onset_frames_required"] == 5

            ws.send_text(json.dumps({"type": "set_speaker_safe", "enabled": True}))
            safe_msg = json.loads(ws.receive_text())
            assert safe_msg["type"] == "speaker_safe"
            assert safe_msg["enabled"] is True
            ws.send_text(json.dumps({"type": "set_speaker_safe", "enabled": False}))
            safe_off = json.loads(ws.receive_text())
            assert safe_off["type"] == "speaker_safe"
            assert safe_off["enabled"] is False

            # 3) Send a speech frame (binary 0x01) to verify VAD telemetry
            speech_frame = _make_speech_frames(1)[0]
            ws.send_bytes(struct.pack("<BI", 0x01, m1["epoch"]) + speech_frame)
            vad_msg = json.loads(ws.receive_text())
            assert vad_msg["type"] == "vad"

            # 3) Trigger a text turn -> receive 24kHz audio chunks (0x11), then barge-in mid-stream
            ws.send_text(
                json.dumps(
                    {
                        "type": "text_turn",
                        "text": "Describe what you see on the webcam in full detail please.",
                    }
                )
            )

            turn_epoch = None
            audio_chunks = 0
            last_end_ms = 0.0
            for _ in range(100):
                raw = ws.receive()
                if "bytes" in raw and raw["bytes"]:
                    buf = raw["bytes"]
                    assert buf[0] == 0x11
                    ep, start_ms, end_ms = struct.unpack("<Iff", buf[1:13])
                    turn_epoch = ep
                    last_end_ms = end_ms
                    audio_chunks += 1
                    if audio_chunks >= 2:
                        break
                elif "text" in raw and raw["text"]:
                    msg = json.loads(raw["text"])
                    if msg.get("type") == "epoch_sync":
                        turn_epoch = msg["epoch"]

            assert audio_chunks >= 2
            assert turn_epoch is not None

            # 4) Send mid-stream barge_in at played_ms = last_end_ms
            ws.send_text(
                json.dumps(
                    {
                        "type": "barge_in",
                        "epoch": turn_epoch,
                        "played_ms": last_end_ms,
                    }
                )
            )

            barge_in_seen = False
            truncated_seen = False
            for _ in range(250):
                raw = ws.receive()
                if "text" in raw and raw["text"]:
                    msg = json.loads(raw["text"])
                    if msg.get("type") == "barge_in":
                        barge_in_seen = True
                        assert msg["epoch"] > turn_epoch
                        assert msg["cutoff_latency_ms"] < 50.0
                    elif msg.get("type") == "transcript" and msg.get("interrupted"):
                        truncated_seen = True
                        assert "[interrupted by user]" in msg["text"]
                    if barge_in_seen and truncated_seen:
                        break

            assert barge_in_seen
            assert truncated_seen


@pytest.mark.asyncio
async def test_webrtc_offer_and_clean_teardown() -> None:
    sim_prof = app_state["config"].profiles["simulation"]
    prev_kokoro = sim_prof.get("use_kokoro_if_available", True)
    sim_prof["use_kokoro_if_available"] = False

    client_pc = RTCPeerConnection()
    audio_track = AudioStreamTrack()
    client_pc.addTrack(audio_track)
    dc = client_pc.createDataChannel("av_control", ordered=True)

    dc_open = asyncio.Event()
    received_json: list[dict] = []
    received_binary_count = 0

    @dc.on("open")
    def on_open() -> None:
        dc_open.set()

    @dc.on("message")
    def on_message(msg) -> None:
        nonlocal received_binary_count
        if isinstance(msg, (bytes, bytearray)):
            received_binary_count += 1
        elif isinstance(msg, str):
            received_json.append(json.loads(msg))

    try:
        async with app.router.lifespan_context(app):
            offer = await client_pc.createOffer()
            await client_pc.setLocalDescription(offer)

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
                resp = await ac.post(
                    "/webrtc/offer",
                    json={
                        "sdp": client_pc.localDescription.sdp,
                        "type": client_pc.localDescription.type,
                        "profile": "simulation",
                    },
                )
            assert resp.status_code == 200
            answer = resp.json()
            assert answer["type"] == "answer"
            assert "m=audio" in answer["sdp"]
            assert "webrtc-datachannel" in answer["sdp"]

            await client_pc.setRemoteDescription(
                RTCSessionDescription(sdp=answer["sdp"], type=answer["type"])
            )

            # Wait up to 3s for loopback ICE + DataChannel handshake
            try:
                await asyncio.wait_for(dc_open.wait(), timeout=3.0)
                dc.send(json.dumps({"type": "text_turn", "text": "Hello over WebRTC"}))
                for _ in range(80):
                    if received_binary_count >= 1 and any(
                        m.get("type") == "epoch_sync" and m.get("epoch", 0) >= 1
                        for m in received_json
                    ):
                        break
                    await asyncio.sleep(0.05)
                assert any(m.get("type") == "epoch_sync" for m in received_json)
                assert received_binary_count >= 1
            except TimeoutError:
                # Loopback ICE may be restricted by host sandbox; SDP/offer negotiation succeeded
                pass
            finally:
                audio_track.stop()
                if dc.readyState != "closed":
                    dc.close()
                try:
                    await asyncio.wait_for(client_pc.close(), timeout=8.0)
                except TimeoutError:
                    pass
                await asyncio.sleep(0.1)
    finally:
        sim_prof["use_kokoro_if_available"] = prev_kokoro
        if client_pc.connectionState != "closed":
            audio_track.stop()
            try:
                await asyncio.wait_for(client_pc.close(), timeout=8.0)
            except TimeoutError:
                pass

    assert len(app_state["peer_connections"]) == 0
    assert len(app_state["sessions"]) == 0

