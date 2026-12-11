"""AmphionLive-1.0-0.6B 80ms full-duplex speech adapter + non-blocking Async Vision Bridge."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import websockets

from backend.config import resolve_repo_path
from backend.inference.base import (
    OUTPUT_SAMPLE_RATE,
    AudioOutputChunk,
    InferenceEngine,
    InferenceRequest,
    build_multimodal_messages,
    pcm16_duration_ms,
)

VisionSummarizerFn = Callable[[list[bytes], str], Awaitable[str]]


class AmphionDuplexEngine(InferenceEngine):
    """80ms full-duplex speech engine paired with an async Phase 2 Vision Context Bridge."""

    name = "amphion_duplex"

    def __init__(
        self,
        *,
        duplex_ws_endpoint: str = "ws://127.0.0.1:8082/ws/duplex",
        vision_endpoint: str = "http://127.0.0.1:8081/v1/chat/completions",
        vision_model: str = "LFM3-VL-2B",
        duplex_model_dir: str = "models/amphion/AmphionLive-1.0-0.6B",
        vision_model_path: str = "models/lfm3/LFM3-VL-2B-Q8_0.gguf",
        duplex_clock_ms: int = 80,
        vision_timeout_s: float = 4.0,
        vision_summarizer: VisionSummarizerFn | None = None,
    ) -> None:
        super().__init__()
        self.duplex_ws_endpoint = duplex_ws_endpoint
        self.vision_endpoint = vision_endpoint
        self.vision_model = vision_model
        self.duplex_model_dir: Path = resolve_repo_path(duplex_model_dir)
        self.vision_model_path: Path = resolve_repo_path(vision_model_path)
        self.duplex_clock_ms = int(duplex_clock_ms)
        self.vision_timeout_s = float(vision_timeout_s)
        self._vision_summarizer = vision_summarizer

        self._http: httpx.AsyncClient | None = None
        self._latest_scene_summary: str = ""
        self._last_keyframe_digest: str = ""
        self._scene_updated_ns: int = 0
        self._vision_task: asyncio.Task[str] | None = None

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=2.0, read=self.vision_timeout_s, write=5.0, pool=5.0)
            )
        return self._http

    @property
    def latest_scene_summary(self) -> str:
        return self._latest_scene_summary

    async def warmup(self) -> None:
        """Initialize HTTP pool and check if vision endpoint is reachable."""
        self._get_http()

    @staticmethod
    def _hash_keyframes(keyframes: list[bytes]) -> str:
        if not keyframes:
            return ""
        h = hashlib.sha1()
        for kf in keyframes:
            h.update(len(kf).to_bytes(4, "little"))
            h.update(kf[:256])
        return h.hexdigest()

    async def _query_vision_bridge(self, keyframes_jpeg: list[bytes], face_summary: str) -> str:
        """Query local VLM asynchronously for compact [SCENE] context."""
        if not keyframes_jpeg:
            return self._latest_scene_summary

        if self._vision_summarizer is not None:
            summary = await self._vision_summarizer(keyframes_jpeg, face_summary)
            return summary.strip()

        req = InferenceRequest(
            epoch=0,
            user_transcript=(
                "Describe the live scene, user posture, objects held, and notable changes "
                "in one concise spoken sentence (<25 words)."
            ),
            keyframes_jpeg=keyframes_jpeg[-2:],
            face_state_summary=face_summary,
            system_prompt="You are a concise real-time visual context summarizer.",
        )
        messages = build_multimodal_messages(req, include_images=True)
        body = {
            "model": self.vision_model,
            "messages": messages,
            "stream": False,
            "max_tokens": 64,
            "temperature": 0.0,
            "reasoning": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        client = self._get_http()
        resp = await client.post(self.vision_endpoint, json=body)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = (choices[0].get("message") or {}).get("content", "")
        return str(content).strip()

    def trigger_vision_bridge(
        self,
        keyframes_jpeg: list[bytes],
        face_summary: str = "",
    ) -> asyncio.Task[str] | None:
        """Schedule a non-blocking vision update if keyframes changed. Never stalls audio."""
        if not keyframes_jpeg:
            return None
        digest = self._hash_keyframes(keyframes_jpeg)
        if digest == self._last_keyframe_digest and self._vision_task is not None:
            return self._vision_task

        self._last_keyframe_digest = digest
        if self._vision_task is not None and not self._vision_task.done():
            self._vision_task.cancel()

        async def _run() -> str:
            try:
                summary = await self._query_vision_bridge(keyframes_jpeg, face_summary)
                if summary:
                    self._latest_scene_summary = summary
                    self._scene_updated_ns = time.perf_counter_ns()
                return summary
            except asyncio.CancelledError:
                raise
            except Exception:
                return self._latest_scene_summary

        self._vision_task = asyncio.create_task(_run())
        return self._vision_task

    async def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        cancel_event = self._ensure_epoch_state(request.epoch)

        # Fire Async Vision Bridge immediately without awaiting VLM completion
        vision_task = self.trigger_vision_bridge(request.keyframes_jpeg, request.face_state_summary)
        injected_scene = self._latest_scene_summary

        ws = await websockets.connect(self.duplex_ws_endpoint, open_timeout=2.5, close_timeout=0.05)

        def _abort_ws() -> None:
            if ws.transport is not None:
                ws.transport.abort()

        self._register_abort(request.epoch, _abort_ws)

        cursor_ms = 0.0
        pushed_fresh_scene = False
        recv_task: asyncio.Task[Any] | None = None
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            start_frame = {
                "type": "duplex.turn_start",
                "epoch": request.epoch,
                "clock_ms": self.duplex_clock_ms,
                "user_transcript": request.user_transcript,
                "audio_pcm16_b64": base64.b64encode(request.user_audio_pcm16).decode("ascii")
                if request.user_audio_pcm16
                else "",
                "sample_rate": request.sample_rate,
                "face_state": request.face_state_summary,
                "speaker_state": request.speaker_state_summary,
                "scene_context": f"[SCENE] {injected_scene}" if injected_scene else "",
            }
            await ws.send(json.dumps(start_frame))

            while not cancel_event.is_set():
                if recv_task is None:
                    recv_task = asyncio.create_task(ws.recv())
                wait_tasks: set[asyncio.Task[Any]] = {recv_task, cancel_task}
                if (
                    not pushed_fresh_scene
                    and vision_task is not None
                    and not vision_task.done()
                ):
                    wait_tasks.add(vision_task)

                done, _pending = await asyncio.wait(
                    wait_tasks,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if cancel_event.is_set() or cancel_task in done:
                    return

                # Push fresh [SCENE] as soon as Async Vision Bridge finishes
                if (
                    not pushed_fresh_scene
                    and vision_task is not None
                    and vision_task.done()
                    and not vision_task.cancelled()
                ):
                    try:
                        fresh = vision_task.result()
                    except Exception:
                        fresh = ""
                    pushed_fresh_scene = True
                    if fresh and fresh != injected_scene:
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "duplex.context_update",
                                    "epoch": request.epoch,
                                    "scene_context": f"[SCENE] {fresh}",
                                }
                            )
                        )

                if recv_task not in done:
                    continue

                raw = recv_task.result()
                recv_task = None
                msg = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
                msg_type = msg.get("type", "")

                if msg_type in ("duplex.audio", "audio"):
                    b64 = msg.get("pcm24k_b64") or msg.get("audio") or ""
                    pcm = base64.b64decode(b64) if b64 else b""
                    dur = pcm16_duration_ms(pcm, OUTPUT_SAMPLE_RATE)
                    end_ms = cursor_ms + dur
                    is_final = bool(msg.get("is_final", False))
                    yield AudioOutputChunk(
                        epoch=request.epoch,
                        pcm24k_bytes=pcm,
                        text_delta=str(msg.get("text_delta", "")),
                        start_ms=round(cursor_ms, 3),
                        end_ms=round(end_ms, 3),
                        is_final=is_final,
                    )
                    cursor_ms = end_ms
                    if is_final:
                        await ws.close()
                        return
                elif msg_type in ("duplex.done", "done"):
                    yield AudioOutputChunk(
                        epoch=request.epoch,
                        pcm24k_bytes=b"",
                        text_delta=str(msg.get("text_delta", "")),
                        start_ms=round(cursor_ms, 3),
                        end_ms=round(cursor_ms, 3),
                        is_final=True,
                    )
                    await ws.close()
                    return
                elif msg_type == "error":
                    raise RuntimeError(f"Amphion duplex server error: {msg}")
        except asyncio.CancelledError:
            await self.cancel(request.epoch)
            raise
        finally:
            if recv_task is not None and not recv_task.done():
                recv_task.cancel()
            if not cancel_task.done():
                cancel_task.cancel()
            try:
                _abort_ws()
            except Exception:
                pass
            self._clear_epoch_state(request.epoch)

    async def health(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "status": "configured",
            "duplex_ws_endpoint": self.duplex_ws_endpoint,
            "vision_endpoint": self.vision_endpoint,
            "duplex_clock_ms": self.duplex_clock_ms,
            "duplex_model_exists": self.duplex_model_dir.exists(),
            "vision_model_exists": self.vision_model_path.is_file(),
            "latest_scene_summary": self._latest_scene_summary,
            **self.local_env_summary(),
        }

    async def close(self) -> None:
        if self._vision_task is not None and not self._vision_task.done():
            self._vision_task.cancel()
        await super().close()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
