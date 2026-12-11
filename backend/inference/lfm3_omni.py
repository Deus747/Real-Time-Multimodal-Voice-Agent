"""Liquid AI LFM3-Omni-2B inference client via persistent warm /v1/realtime + Async Vision Cache."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import websockets

logger = logging.getLogger(__name__)

from backend.config import resolve_repo_path
from backend.inference.base import (
    BYTES_PER_SAMPLE_INT16,
    OUTPUT_SAMPLE_RATE,
    AudioOutputChunk,
    ClauseSplitter,
    InferenceEngine,
    InferenceRequest,
    PiperONNXSynthesizer,
    StreamingThinkFilter,
    build_multimodal_messages,
    float32_to_pcm16_bytes,
    pcm16_duration_ms,
    pcm16_to_wav_bytes,
    prepare_utterance_pcm24k,
    resample_pcm16_hq,
    slice_pcm_into_chunks,
    strip_thinking_tags,
)
from backend.inference.simulation import synthesize_formant_speech_pcm24k

_VISUAL_QUERY_RE = re.compile(
    r"\b(see|seeing|look|looking|watch|watching|holding|hold|wear|wearing|"
    r"shirt|color|colors|background|behind|frame|camera|describe|show|showing|"
    r"desk|room|object|face|glasses|clothes)\b",
    re.IGNORECASE,
)


def is_explicit_visual_query(text: str) -> bool:
    """Return True when the user explicitly asks to inspect the live camera frame."""
    return bool(text and _VISUAL_QUERY_RE.search(text))


def downscale_keyframe_jpeg(jpeg_bytes: bytes, *, max_dim: int = 256, quality: int = 75) -> bytes:
    """Downscale a JPEG keyframe so its longest edge is <= max_dim."""
    if not jpeg_bytes:
        return b""
    try:
        import cv2

        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            return jpeg_bytes
        h, w = img.shape[:2]
        if max(h, w) <= max_dim:
            return jpeg_bytes
        scale = float(max_dim) / float(max(h, w))
        resized = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if ok:
            return buf.tobytes()
    except Exception:
        pass
    return jpeg_bytes


class LFM3OmniEngine(InferenceEngine):
    """Streaming client for local llama-server running LiquidAI/LFM3-Omni-2B (--reasoning off).

    Maintains a persistent warm /v1/realtime WebSocket session across turns (avoiding
    per-turn reconnect and system-prompt KV invalidation) and an Async Speculative
    Visual State Cache that pre-captions Phase 2 keyframes during user speech so
    video-to-speech turns execute in <500ms TTFAB.
    """

    name = "lfm3_omni"

    def __init__(
        self,
        *,
        endpoint: str = "http://127.0.0.1:8081",
        ws_endpoint: str | None = None,
        model_name: str = "LFM3-Omni-2B",
        model_path: str = "models/lfm3/LFM3-Omni-2B-Q8_0.gguf",
        mmproj_path: str = "models/lfm3/mmproj-LFM3-Omni-2B-F16.gguf",
        llama_server_bin: str = "models/bin_vulkan/llama-server.exe",
        reasoning: bool = False,
        max_tokens: int = 96,
        tts_backend: str = "piper",
        consistent_voice: bool = True,
        voice: str = "female",
        prefer_realtime_ws: bool = True,
        tts_model_path: str = "models/tts/kokoro-v1.0.onnx",
        tts_voices_path: str = "models/tts/voices-v1.0.bin",
        piper_model_dir: str = "models/tts/piper/vits-piper-en_US-ryan-medium-int8",
        tts_voice: str = "af_heart",
        request_timeout_s: float = 45.0,
    ) -> None:
        super().__init__()
        self.endpoint = endpoint.rstrip("/")
        if ws_endpoint:
            self.ws_endpoint = ws_endpoint
        elif self.endpoint.startswith("https://"):
            self.ws_endpoint = "wss://" + self.endpoint[len("https://") :] + "/v1/realtime"
        elif self.endpoint.startswith("http://"):
            self.ws_endpoint = "ws://" + self.endpoint[len("http://") :] + "/v1/realtime"
        else:
            self.ws_endpoint = "ws://127.0.0.1:8081/v1/realtime"
        self.model_name = model_name
        self.model_path: Path = resolve_repo_path(model_path)
        self.mmproj_path: Path = resolve_repo_path(mmproj_path)
        self.llama_server_bin: Path = resolve_repo_path(llama_server_bin)
        self.reasoning = bool(reasoning)
        self.max_tokens = int(max_tokens)
        self.tts_backend = tts_backend.lower()
        self.consistent_voice = bool(consistent_voice)
        self.voice = voice
        self.prefer_realtime_ws = bool(prefer_realtime_ws)
        self.tts_model_path: Path = resolve_repo_path(tts_model_path)
        self.tts_voices_path: Path = resolve_repo_path(tts_voices_path)
        self.piper = PiperONNXSynthesizer(piper_model_dir)
        self.tts_voice = tts_voice
        self.request_timeout_s = float(request_timeout_s)

        self._http: httpx.AsyncClient | None = None
        self._kokoro: Any = None
        self._server_reachable: bool = False

        # Persistent warm /v1/realtime WebSocket state
        self._ws: Any = None
        self._ws_lock = asyncio.Lock()
        self._ws_supported: bool = True

        # Async Speculative Visual State Cache (single-flight + cooldown + active-turn guard)
        self._latest_visual_digest: str = ""
        self._latest_visual_scene: str = ""
        self._vision_task: asyncio.Task[str] | None = None
        self._vision_lock = asyncio.Lock()
        self._last_vision_t: float = 0.0
        self._vision_cooldown_s: float = 3.0
        self._generating: bool = False

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=self.endpoint,
                timeout=httpx.Timeout(connect=5.0, read=20.0, write=10.0, pool=5.0),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=15.0),
            )
        return self._http

    async def _reset_http(self) -> None:
        client = self._http
        self._http = None
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception:
                pass

    @staticmethod
    def _hash_keyframes(keyframes: list[bytes]) -> str:
        if not keyframes:
            return ""
        h = hashlib.sha1()
        for kf in keyframes:
            h.update(len(kf).to_bytes(4, "little"))
            h.update(kf[:256])
        return h.hexdigest()

    async def _ensure_realtime_ws(self) -> Any:
        """Return an open, session-configured /v1/realtime WebSocket."""
        if not self._ws_supported:
            raise RuntimeError("Realtime WebSocket endpoint unavailable on server")
        if self._ws is not None:
            state = getattr(self._ws, "state", None)
            is_open = (
                getattr(self._ws, "close_code", None) is None
                and (state is None or state == websockets.State.OPEN or "OPEN" in repr(state))
            )
            if is_open:
                return self._ws
            self._ws = None

        try:
            ws = await websockets.connect(self.ws_endpoint, open_timeout=2.0, close_timeout=0.05)
        except Exception as exc:
            if type(exc).__name__ in ("InvalidStatus", "InvalidStatusCode", "InvalidHandshake"):
                self._ws_supported = False
            raise
        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "type": "realtime",
                        "instructions": (
                            "You are a fast, helpful real-time multimodal voice assistant. "
                            "Reply concisely in one short spoken sentence."
                        ),
                        "output_modalities": ["text", "audio"],
                        "audio": {
                            "input": {
                                "format": {"type": "audio/pcm", "rate": 16000},
                                "turn_detection": None,
                            },
                            "output": {
                                "format": {"type": "audio/pcm", "rate": OUTPUT_SAMPLE_RATE},
                                "voice": self.voice,
                                "language": "en",
                            },
                        },
                    },
                }
            )
        )
        self._ws = ws
        return ws

    def _drop_realtime_ws(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                if ws.transport is not None:
                    ws.transport.abort()
            except Exception:
                pass

    async def warmup(self) -> None:
        """Probe llama-server health, warm Piper/Kokoro fallback, and open persistent WS."""
        client = self._get_http()
        try:
            resp = await client.get("/health", timeout=2.0)
            self._server_reachable = resp.status_code == 200
        except Exception:
            self._server_reachable = False

        if self.tts_backend in ("piper", "auto") and self.piper.is_available and not self.piper.is_loaded:
            await asyncio.to_thread(self.piper.load)

        if (
            (self.tts_backend == "kokoro" or (self.tts_backend == "auto" and not self.piper.is_loaded))
            and self._kokoro is None
            and self.tts_model_path.is_file()
            and self.tts_voices_path.is_file()
        ):
            try:
                from kokoro_onnx import Kokoro

                self._kokoro = await asyncio.to_thread(
                    Kokoro,
                    str(self.tts_model_path),
                    str(self.tts_voices_path),
                )
            except Exception:
                self._kokoro = None

        if self._server_reachable and self.prefer_realtime_ws and not self.consistent_voice:
            try:
                await self._ensure_realtime_ws()
            except Exception:
                self._ws = None

    @property
    def _visual_summary(self) -> str:
        return self._latest_visual_scene

    @staticmethod
    def _swallow_task_exception(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        try:
            exc = task.exception()
            if exc is not None:
                logger.debug("Background visual caption task failed safely: %s", exc)
        except Exception:
            pass

    async def update_visual_context(
        self,
        keyframes_jpeg: list[bytes],
        face_state_summary: str = "",
    ) -> str:
        """Speculatively caption Phase 2 keyframes in the background (never raises)."""
        if not keyframes_jpeg or self._generating:
            return self._latest_visual_scene

        digest = self._hash_keyframes(keyframes_jpeg)
        if digest == self._latest_visual_digest and self._latest_visual_scene:
            return self._latest_visual_scene

        now = time.monotonic()
        if (now - self._last_vision_t) < self._vision_cooldown_s and self._latest_visual_scene:
            return self._latest_visual_scene

        if self._vision_lock.locked():
            return self._latest_visual_scene

        async with self._vision_lock:
            if self._generating:
                return self._latest_visual_scene
            now = time.monotonic()
            if (now - self._last_vision_t) < self._vision_cooldown_s and self._latest_visual_scene:
                return self._latest_visual_scene

            self._latest_visual_digest = digest
            self._last_vision_t = now
            try:
                compact_kf = downscale_keyframe_jpeg(keyframes_jpeg[-1], max_dim=256, quality=75)
                req = InferenceRequest(
                    epoch=0,
                    user_transcript="Describe the scene, colors, and objects in one brief phrase (<15 words).",
                    keyframes_jpeg=[compact_kf] if compact_kf else [],
                    face_state_summary=face_state_summary,
                    system_prompt="You are a concise visual indexer.",
                    metadata={"max_tokens": 32},
                )
                messages = build_multimodal_messages(req, include_images=True)
                client = self._get_http()
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": self.model_name,
                        "messages": messages,
                        "stream": False,
                        "temperature": 0.0,
                        "max_tokens": 32,
                        "reasoning": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=httpx.Timeout(connect=5.0, read=20.0, write=10.0, pool=5.0),
                )
                resp.raise_for_status()
                choices = resp.json().get("choices") or []
                raw_scene = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
                scene = strip_thinking_tags(raw_scene)
                if scene:
                    self._latest_visual_scene = scene
                    self._server_reachable = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Background visual context update skipped: %s", exc)
            return self._latest_visual_scene

    def trigger_speculative_visual_update(
        self,
        keyframes_jpeg: list[bytes],
        face_state_summary: str = "",
    ) -> asyncio.Task[str] | None:
        """Fire-and-forget speculative visual captioning with single-flight, cooldown, and exception guard."""
        if not keyframes_jpeg or self._generating or self._vision_lock.locked():
            return None
        if (time.monotonic() - self._last_vision_t) < self._vision_cooldown_s and self._latest_visual_scene:
            return None
        digest = self._hash_keyframes(keyframes_jpeg)
        if digest == self._latest_visual_digest and (
            self._latest_visual_scene or (self._vision_task is not None and not self._vision_task.done())
        ):
            return self._vision_task
        if self._vision_task is not None and not self._vision_task.done():
            return self._vision_task

        task = asyncio.create_task(self.update_visual_context(keyframes_jpeg, face_state_summary))
        task.add_done_callback(self._swallow_task_exception)
        self._vision_task = task
        return task

    def _build_turn_events(self, request: InferenceRequest, visual_scene: str = "") -> list[dict[str, Any]]:
        """Build per-turn OpenAI Realtime GA messages (reusing already-configured session)."""
        ctx_tags: list[str] = []
        if visual_scene:
            ctx_tags.append(f"[VISUAL_SCENE: {visual_scene}]")
        if request.face_state_summary:
            ctx_tags.append(f"[FACE: {request.face_state_summary}]")
        if request.speaker_state_summary:
            ctx_tags.append(f"[SPEAKER: {request.speaker_state_summary}]")

        prompt_text = request.user_transcript.strip()
        if not prompt_text and not request.user_audio_pcm16:
            prompt_text = "Greet the candidate briefly and ask your next interview question."
        if ctx_tags and prompt_text:
            prompt_text = f"{' '.join(ctx_tags)} {prompt_text}"
        elif ctx_tags:
            prompt_text = " ".join(ctx_tags)

        events: list[dict[str, Any]] = []
        if request.user_audio_pcm16 and not request.user_transcript.strip():
            # Stream raw 16kHz PCM audio via OpenAI Realtime audio buffer when transcript is absent
            events.append(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(request.user_audio_pcm16).decode("ascii"),
                }
            )
            events.append({"type": "input_audio_buffer.commit"})

        content_items: list[dict[str, Any]] = []
        if prompt_text:
            content_items.append({"type": "input_text", "text": prompt_text})

        if content_items:
            events.append(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": content_items,
                    },
                }
            )
        events.append(
            {
                "type": "response.create",
                "response": {
                    "output_modalities": ["text", "audio"],
                },
            }
        )
        return events

    async def _stream_realtime_ws(
        self,
        request: InferenceRequest,
        cancel_event: asyncio.Event,
        visual_scene: str = "",
    ) -> AsyncIterator[AudioOutputChunk]:
        async with self._ws_lock:
            ws = await self._ensure_realtime_ws()
            self._register_abort(request.epoch, self._drop_realtime_ws)

            cursor_ms = 0.0
            pending_text = ""
            audio_remainder = b""
            chunk_bytes_20ms = int((OUTPUT_SAMPLE_RATE * 20) / 1000) * BYTES_PER_SAMPLE_INT16  # 960 B
            cancel_task = asyncio.create_task(cancel_event.wait())
            cancel_task.add_done_callback(self._swallow_task_exception)
            recv_task: asyncio.Task[Any] | None = None
            completed_cleanly = False

            try:
                for payload in self._build_turn_events(request, visual_scene=visual_scene):
                    if cancel_event.is_set():
                        return
                    await ws.send(json.dumps(payload))

                while not cancel_event.is_set():
                    if recv_task is None:
                        recv_task = asyncio.create_task(ws.recv())
                        recv_task.add_done_callback(self._swallow_task_exception)
                    done, _ = await asyncio.wait(
                        {recv_task, cancel_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if cancel_event.is_set() or cancel_task in done:
                        return

                    try:
                        raw = recv_task.result()
                    except (ConnectionResetError, OSError, websockets.ConnectionClosed):
                        if cancel_event.is_set():
                            return
                        raise
                    recv_task = None
                    event = json.loads(raw) if isinstance(raw, (str, bytes)) else {}
                    ev_type = event.get("type", "")

                    if ev_type in (
                        "response.output_text.delta",
                        "response.output_audio_transcript.delta",
                        "response.audio_transcript.delta",
                        "response.text.delta",
                    ):
                        delta_txt = str(event.get("delta", ""))
                        if not self.reasoning:
                            delta_txt = strip_thinking_tags(delta_txt)
                        pending_text += delta_txt
                    elif ev_type in ("response.output_audio.delta", "response.audio.delta"):
                        b64_audio = event.get("delta", "")
                        raw_pcm = base64.b64decode(b64_audio) if b64_audio else b""
                        combined = audio_remainder + raw_pcm
                        usable = len(combined) - (len(combined) % BYTES_PER_SAMPLE_INT16)
                        pcm = combined[:usable]
                        audio_remainder = combined[usable:]
                        if not pcm:
                            continue
                        # Slice oversized frames into steady 20ms chunks for low-latency playback
                        if len(pcm) > chunk_bytes_20ms:
                            for ch in slice_pcm_into_chunks(
                                request.epoch,
                                pcm,
                                pending_text,
                                start_offset_ms=cursor_ms,
                                chunk_duration_ms=20,
                                mark_final=False,
                            ):
                                cursor_ms = ch.end_ms
                                yield ch
                            pending_text = ""
                        else:
                            dur = pcm16_duration_ms(pcm, OUTPUT_SAMPLE_RATE)
                            end_ms = cursor_ms + dur
                            yield AudioOutputChunk(
                                epoch=request.epoch,
                                pcm24k_bytes=pcm,
                                text_delta=pending_text,
                                start_ms=round(cursor_ms, 3),
                                end_ms=round(end_ms, 3),
                                is_final=False,
                            )
                            cursor_ms = end_ms
                            pending_text = ""
                    elif ev_type in ("response.done", "response.audio.done"):
                        completed_cleanly = True
                        yield AudioOutputChunk(
                            epoch=request.epoch,
                            pcm24k_bytes=b"",
                            text_delta=pending_text,
                            start_ms=round(cursor_ms, 3),
                            end_ms=round(cursor_ms, 3),
                            is_final=True,
                        )
                        return
                    elif ev_type == "error":
                        raise RuntimeError(f"llama-server realtime error: {event}")
            finally:
                if recv_task is not None and not recv_task.done():
                    recv_task.cancel()
                if not cancel_task.done():
                    cancel_task.cancel()
                if not completed_cleanly:
                    self._drop_realtime_ws()

    async def _stream_http_sse(
        self,
        request: InferenceRequest,
        cancel_event: asyncio.Event,
        *,
        scene_note: str = "",
        include_images: bool = False,
    ) -> AsyncIterator[AudioOutputChunk]:
        """Stream multimodal vision+audio+text via HTTP SSE with concurrent micro-clause TTS."""
        if not self.piper.is_loaded and self._kokoro is None:
            await self.warmup()

        client = self._get_http()
        messages = build_multimodal_messages(
            request,
            scene_note=scene_note,
            include_images=include_images,
        )

        if request.user_audio_pcm16 and not request.user_transcript.strip():
            wav_b64 = base64.b64encode(
                pcm16_to_wav_bytes(request.user_audio_pcm16, request.sample_rate)
            ).decode("ascii")
            last_msg = messages[-1]
            if isinstance(last_msg.get("content"), str):
                last_msg["content"] = [{"type": "text", "text": last_msg["content"]}]
            if isinstance(last_msg.get("content"), list):
                last_msg["content"].append(
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
                )

        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "temperature": 0.0,
            "max_tokens": int(request.metadata.get("max_tokens", self.max_tokens)),
            "reasoning": self.reasoning,
            "chat_template_kwargs": {"enable_thinking": self.reasoning},
        }

        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        audio_queue: asyncio.Queue[AudioOutputChunk | BaseException | None] = asyncio.Queue()
        think_filter = StreamingThinkFilter()
        splitter = ClauseSplitter(
            min_clause_chars=4,
            min_comma_chars=12,
            max_clause_chars=96,
            first_clause_words=3,
        )

        async def _http_producer() -> None:
            saw_native_audio = False
            cursor_ms = 0.0
            emitted_any_token = False
            try:
                for attempt in range(2):
                    client = self._get_http()
                    try:
                        async with client.stream("POST", "/v1/chat/completions", json=body) as resp:
                            resp.raise_for_status()
                            self._register_abort(request.epoch, resp.aclose)
                            async for line in resp.aiter_lines():
                                if cancel_event.is_set():
                                    return
                                if not line or not line.startswith("data:"):
                                    continue
                                payload = line[5:].strip()
                                if payload == "[DONE]":
                                    break
                                data = json.loads(payload)
                                choices = data.get("choices") or []
                                if not choices:
                                    continue
                                delta = choices[0].get("delta") or {}
                                txt = delta.get("content") or ""
                                audio_obj = delta.get("audio") or {}
                                b64_pcm = audio_obj.get("data") or ""
                                if b64_pcm:
                                    saw_native_audio = True
                                    emitted_any_token = True
                                    pcm = base64.b64decode(b64_pcm)
                                    dur = pcm16_duration_ms(pcm, OUTPUT_SAMPLE_RATE)
                                    end_ms = cursor_ms + dur
                                    await audio_queue.put(
                                        AudioOutputChunk(
                                            epoch=request.epoch,
                                            pcm24k_bytes=pcm,
                                            text_delta=strip_thinking_tags(txt) if not self.reasoning else txt,
                                            start_ms=round(cursor_ms, 3),
                                            end_ms=round(end_ms, 3),
                                            is_final=False,
                                        )
                                    )
                                    cursor_ms = end_ms
                                elif txt:
                                    emitted_any_token = True
                                    clean_txt = think_filter.push(txt) if not self.reasoning else txt
                                    if clean_txt:
                                        for clause in splitter.push(clean_txt):
                                            await clause_queue.put(clause)
                        break
                    except (httpx.RemoteProtocolError, httpx.ReadError, ConnectionResetError, OSError):
                        if cancel_event.is_set():
                            return
                        await self._reset_http()
                        if attempt == 0 and not emitted_any_token:
                            continue
                        raise
                if cancel_event.is_set():
                    return
                if not saw_native_audio:
                    if not self.reasoning:
                        rem = think_filter.flush()
                        if rem:
                            for clause in splitter.push(rem):
                                await clause_queue.put(clause)
                    tail = splitter.flush()
                    if tail and not cancel_event.is_set():
                        await clause_queue.put(tail)
                else:
                    await audio_queue.put(
                        AudioOutputChunk(
                            epoch=request.epoch,
                            pcm24k_bytes=b"",
                            text_delta="",
                            start_ms=round(cursor_ms, 3),
                            end_ms=round(cursor_ms, 3),
                            is_final=True,
                        )
                    )
                    await audio_queue.put(None)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if not cancel_event.is_set():
                    await audio_queue.put(exc)
            finally:
                await clause_queue.put(None)

        async def _tts_consumer() -> None:
            cursor_ms = 0.0
            emitted_any = False
            try:
                while not cancel_event.is_set():
                    clause = await clause_queue.get()
                    if clause is None:
                        break
                    pcm = await self._fallback_tts(clause)
                    if cancel_event.is_set():
                        return
                    for ch in slice_pcm_into_chunks(
                        request.epoch,
                        pcm,
                        clause + " ",
                        start_offset_ms=cursor_ms,
                        chunk_duration_ms=20,
                        mark_final=False,
                    ):
                        cursor_ms = ch.end_ms
                        emitted_any = True
                        await audio_queue.put(ch)
                if emitted_any and not cancel_event.is_set():
                    await audio_queue.put(
                        AudioOutputChunk(
                            epoch=request.epoch,
                            pcm24k_bytes=b"",
                            text_delta="",
                            start_ms=round(cursor_ms, 3),
                            end_ms=round(cursor_ms, 3),
                            is_final=True,
                        )
                    )
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if not cancel_event.is_set():
                    await audio_queue.put(exc)
            finally:
                await audio_queue.put(None)

        prod_task = asyncio.create_task(_http_producer())
        tts_task = asyncio.create_task(_tts_consumer())
        prod_task.add_done_callback(self._swallow_task_exception)
        tts_task.add_done_callback(self._swallow_task_exception)
        self._register_abort(request.epoch, prod_task.cancel)
        self._register_abort(request.epoch, tts_task.cancel)
        cancel_task = asyncio.create_task(cancel_event.wait())
        cancel_task.add_done_callback(self._swallow_task_exception)
        get_task: asyncio.Task[Any] | None = None

        try:
            while not cancel_event.is_set():
                if get_task is None:
                    get_task = asyncio.create_task(audio_queue.get())
                    get_task.add_done_callback(self._swallow_task_exception)
                done, _ = await asyncio.wait(
                    {get_task, cancel_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if cancel_event.is_set() or cancel_task in done:
                    return
                item = get_task.result()
                get_task = None
                if item is None:
                    return
                if isinstance(item, BaseException):
                    if cancel_event.is_set():
                        return
                    raise item
                yield item
        finally:
            if get_task is not None and not get_task.done():
                get_task.cancel()
            if not cancel_task.done():
                cancel_task.cancel()
            prod_task.cancel()
            tts_task.cancel()

    async def _fallback_tts(self, text: str) -> bytes:
        if self.tts_backend in ("piper", "auto") and self.piper.is_loaded:
            pcm = await asyncio.to_thread(self.piper.synthesize_pcm24k, text)
            if pcm:
                return pcm
        if self.tts_backend in ("kokoro", "auto") and self._kokoro is not None:
            try:
                samples, sr = await asyncio.to_thread(
                    self._kokoro.create,
                    text,
                    voice=self.tts_voice,
                    speed=1.05,
                    lang="en-us",
                )
                pcm = float32_to_pcm16_bytes(np.asarray(samples, dtype=np.float32))
                if int(sr) != OUTPUT_SAMPLE_RATE:
                    pcm = resample_pcm16_hq(pcm, int(sr), OUTPUT_SAMPLE_RATE)
                return prepare_utterance_pcm24k(pcm)
            except Exception:
                pass
        return prepare_utterance_pcm24k(
            synthesize_formant_speech_pcm24k(text, sample_rate=OUTPUT_SAMPLE_RATE)
        )

    async def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        cancel_event = self._ensure_epoch_state(request.epoch)
        self._generating = True
        try:
            scene_text = (
                self._latest_visual_scene
                or str(request.metadata.get("visual_summary") or request.metadata.get("scene_summary") or "").strip()
            )
            send_sync_image = bool(
                request.keyframes_jpeg
                and not scene_text
                and is_explicit_visual_query(request.user_transcript)
            )
            if send_sync_image:
                compact = downscale_keyframe_jpeg(request.keyframes_jpeg[-1], max_dim=256, quality=75)
                effective_kfs = [compact] if compact else []
            else:
                effective_kfs = []

            effective_request = InferenceRequest(
                epoch=request.epoch,
                user_audio_pcm16=request.user_audio_pcm16,
                user_transcript=request.user_transcript,
                keyframes_jpeg=effective_kfs,
                face_state_summary=request.face_state_summary,
                speaker_state_summary=request.speaker_state_summary,
                conversation_history=request.conversation_history,
                system_prompt=request.system_prompt,
                sample_rate=request.sample_rate,
                metadata=request.metadata,
            )

            use_ws = (
                (not self.consistent_voice)
                and self.prefer_realtime_ws
                and self._ws_supported
                and not send_sync_image
            )

            if use_ws:
                try:
                    async for chunk in self._stream_realtime_ws(
                        effective_request, cancel_event, visual_scene=scene_text
                    ):
                        if self.is_epoch_cancelled(request.epoch):
                            return
                        yield chunk
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.debug("Realtime WS fallback to HTTP SSE: %s", exc)
                    if self.is_epoch_cancelled(request.epoch):
                        return

            try:
                async for chunk in self._stream_http_sse(
                    effective_request,
                    cancel_event,
                    scene_note=scene_text,
                    include_images=send_sync_image,
                ):
                    if self.is_epoch_cancelled(request.epoch):
                        return
                    yield chunk
            except asyncio.CancelledError:
                raise
            except Exception:
                if self.is_epoch_cancelled(request.epoch):
                    return
                raise
        except asyncio.CancelledError:
            await self.cancel(request.epoch)
            raise
        finally:
            self._generating = False
            self._clear_epoch_state(request.epoch)

    async def health(self) -> dict[str, Any]:
        await self.warmup()
        fallback_bin = resolve_repo_path("models/bin/llama-server.exe")
        return {
            "engine": self.name,
            "status": "ready" if self._server_reachable else "server_offline",
            "endpoint": self.endpoint,
            "ws_endpoint": self.ws_endpoint,
            "server_reachable": self._server_reachable,
            "ws_warm_connected": self._ws is not None,
            "consistent_voice": self.consistent_voice,
            "latest_visual_scene": self._latest_visual_scene,
            "reasoning": self.reasoning,
            "piper_loaded": self.piper.is_loaded,
            "kokoro_loaded": self._kokoro is not None,
            "model_exists": self.model_path.is_file(),
            "mmproj_exists": self.mmproj_path.is_file(),
            "llama_server_exists": self.llama_server_bin.is_file() or fallback_bin.is_file(),
            **self.local_env_summary(),
        }

    async def close(self) -> None:
        if self._vision_task is not None and not self._vision_task.done():
            self._vision_task.cancel()
        self._drop_realtime_ws()
        await super().close()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
