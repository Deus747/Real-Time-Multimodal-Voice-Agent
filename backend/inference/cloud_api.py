"""DeepSeek V4.1 multimodal streaming engine + GPU Kokoro (am_michael) / Piper Ryan TTS."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from backend.config import REPO_ROOT
from backend.inference.base import (
    OUTPUT_SAMPLE_RATE,
    AudioOutputChunk,
    ClauseSplitter,
    InferenceEngine,
    InferenceRequest,
    KokoroONNXSynthesizer,
    PiperONNXSynthesizer,
    StreamingThinkFilter,
    build_multimodal_messages,
    downscale_keyframe_jpeg,
    is_explicit_visual_query,
    prepare_utterance_pcm24k,
    slice_pcm_into_chunks,
)
from backend.inference.simulation import synthesize_formant_speech_pcm24k

DEFAULT_CLOUD_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_CLOUD_MODEL = "deepseek-flash"
DEFAULT_REASONING_EFFORT = "none"
VALID_REASONING_EFFORTS = ("none", "minimal", "low", "high")
VALID_TTS_BACKENDS = ("kokoro", "piper", "auto", "formant")


def _read_dotenv_value(var_name: str) -> str:
    """Read an optional setting from local .env without modifying environment or git."""
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        return ""
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == var_name:
                return v.strip().strip('"').strip("'")
    except Exception:
        pass
    return ""


class DeepSeekV4Engine(InferenceEngine):
    """Streaming DeepSeek V4.1 native Vision LLM client + GPU Kokoro (am_michael) / Piper TTS."""

    name = "deepseek_v4"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        api_key_env: str = "DEEPSEEK_API_KEY",
        api_key: str | None = None,
        vision_enabled: bool = True,
        max_tokens: int = 120,
        temperature: float = 0.5,
        tts_backend: str = "kokoro",
        tts_voice: str = "am_michael",
        kokoro_model_path: str = "models/tts/kokoro-v1.0.onnx",
        kokoro_voices_path: str = "models/tts/voices-v1.0.bin",
        piper_model_dir: str = "models/tts/piper/vits-piper-en_US-ryan-medium-int8",
        chunk_duration_ms: int = 20,
        first_clause_words: int = 3,
        request_timeout_s: float = 30.0,
    ) -> None:
        super().__init__()
        resolved_base = (
            base_url
            if base_url is not None
            else (self._resolve_setting("CLOUD_API_BASE_URL") or DEFAULT_CLOUD_BASE_URL)
        )
        resolved_model = (
            model
            if model is not None
            else (self._resolve_setting("CLOUD_API_MODEL") or DEFAULT_CLOUD_MODEL)
        )
        resolved_effort = (
            reasoning_effort
            if reasoning_effort is not None
            else (self._resolve_setting("CLOUD_API_REASONING_EFFORT") or DEFAULT_REASONING_EFFORT)
        )
        self.base_url = str(resolved_base).strip().rstrip("/")
        self.model = str(resolved_model).strip()
        self.reasoning_effort = self._normalize_reasoning_effort(resolved_effort)
        self.api_key_env = api_key_env
        self._runtime_api_key: str = (api_key or "").strip()
        self.vision_enabled = bool(vision_enabled)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.tts_backend = self._normalize_tts_backend(tts_backend)
        self.tts_voice = (tts_voice or "am_michael").strip()
        self.kokoro = KokoroONNXSynthesizer(
            kokoro_model_path,
            kokoro_voices_path,
            voice=self.tts_voice,
        )
        self.piper = PiperONNXSynthesizer(piper_model_dir)
        self.chunk_duration_ms = int(chunk_duration_ms)
        self.first_clause_words = int(first_clause_words)
        self.request_timeout_s = float(request_timeout_s)

        self._http: httpx.AsyncClient | None = None
        self._warmed_up: bool = False

    @staticmethod
    def _normalize_reasoning_effort(value: str | None) -> str:
        norm = str(value or DEFAULT_REASONING_EFFORT).strip().lower()
        if norm not in VALID_REASONING_EFFORTS:
            raise ValueError(
                f"Invalid reasoning_effort {value!r}; expected one of {VALID_REASONING_EFFORTS}."
            )
        return norm

    @staticmethod
    def _normalize_tts_backend(value: str | None) -> str:
        norm = str(value or "kokoro").strip().lower()
        return norm if norm in VALID_TTS_BACKENDS else "kokoro"

    @staticmethod
    def _resolve_setting(var_name: str) -> str:
        if not var_name:
            return ""
        val = os.environ.get(var_name, "").strip()
        if val:
            return val
        return _read_dotenv_value(var_name)

    def _resolve_api_key(self) -> str:
        if self._runtime_api_key:
            return self._runtime_api_key
        for env_key in (self.api_key_env, "DEEPSEEK_API_KEY", "CLOUD_API_KEY"):
            resolved = self._resolve_setting(env_key)
            if resolved:
                return resolved
        return ""

    @property
    def api_key_set(self) -> bool:
        return bool(self._resolve_api_key())

    def configure(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        vision_enabled: bool | None = None,
        tts_backend: str | None = None,
        tts_voice: str | None = None,
    ) -> dict[str, Any]:
        """Update DeepSeek V4.1 credentials, thinking effort, vision, or male voice at runtime."""
        if api_key is not None:
            new_key = api_key.strip()
            if new_key != self._runtime_api_key:
                self._runtime_api_key = new_key
                self._warmed_up = False
        if base_url is not None and base_url.strip():
            new_url = base_url.strip().rstrip("/")
            if new_url != self.base_url:
                self.base_url = new_url
                self._warmed_up = False
                old_client = self._http
                self._http = None
                if old_client is not None and not old_client.is_closed:
                    try:
                        loop = asyncio.get_running_loop()
                        t = loop.create_task(old_client.aclose())
                        t.add_done_callback(lambda task: task.exception() if not task.cancelled() else None)
                    except RuntimeError:
                        pass
        if model is not None and model.strip():
            self.model = model.strip()
        if reasoning_effort is not None and reasoning_effort.strip():
            self.reasoning_effort = self._normalize_reasoning_effort(reasoning_effort)
        if vision_enabled is not None:
            self.vision_enabled = bool(vision_enabled)
        if tts_backend is not None and tts_backend.strip():
            self.tts_backend = self._normalize_tts_backend(tts_backend)
        if tts_voice is not None and tts_voice.strip():
            self.tts_voice = tts_voice.strip()
            self.kokoro.voice = self.tts_voice

        return {
            "api_key_set": self.api_key_set,
            "base_url": self.base_url,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "vision_enabled": self.vision_enabled,
            "tts_backend": self.tts_backend,
            "tts_voice": self.tts_voice,
            "kokoro_loaded": self.kokoro.is_loaded,
            "kokoro_provider": self.kokoro.active_provider,
            "piper_loaded": self.piper.is_loaded,
        }

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(connect=5.0, read=self.request_timeout_s, write=10.0, pool=5.0),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=15.0),
            )
        return self._http

    async def warmup(self) -> None:
        client = self._get_http()

        async def _prewarm_tls() -> None:
            if not self.base_url.startswith("https://"):
                return
            try:
                api_key = self._resolve_api_key()
                headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                await client.get("/models", headers=headers, timeout=3.0)
            except Exception:
                pass

        async def _load_tts() -> None:
            if self.tts_backend in ("kokoro", "auto") and not self.kokoro.is_loaded:
                loaded_kokoro = await asyncio.to_thread(self.kokoro.load)
                if loaded_kokoro and self.tts_backend == "kokoro":
                    return
            if self.tts_backend in ("piper", "auto", "kokoro") and not self.piper.is_loaded:
                await asyncio.to_thread(self.piper.load)

        await asyncio.gather(_load_tts(), _prewarm_tls())
        self._warmed_up = True

    async def _synthesize_clause(self, clause: str) -> bytes:
        if self.tts_backend in ("kokoro", "auto"):
            if not self.kokoro.is_loaded and self.kokoro.is_available:
                await asyncio.to_thread(self.kokoro.load)
            if self.kokoro.is_loaded:
                try:
                    pcm = await asyncio.to_thread(self.kokoro.synthesize_pcm24k, clause, voice=self.tts_voice)
                    if pcm:
                        return pcm
                except Exception:
                    pass
        if self.tts_backend in ("piper", "auto", "kokoro"):
            if not self.piper.is_loaded and self.piper.is_available:
                await asyncio.to_thread(self.piper.load)
            if self.piper.is_loaded:
                pcm = await asyncio.to_thread(self.piper.synthesize_pcm24k, clause)
                if pcm:
                    return pcm
        return prepare_utterance_pcm24k(
            synthesize_formant_speech_pcm24k(clause, sample_rate=OUTPUT_SAMPLE_RATE)
        )

    async def synthesize_greeting(self, text: str, epoch: int = 0) -> AsyncIterator[AudioOutputChunk]:
        """Stream spoken opening greeting chunks using the exact active Male Kokoro/Piper voice."""
        if not self._warmed_up:
            await self.warmup()
        cancel_event = self._ensure_epoch_state(epoch)
        try:
            splitter = ClauseSplitter(
                min_clause_chars=4,
                min_comma_chars=12,
                max_clause_chars=96,
                first_clause_words=self.first_clause_words,
            )
            clauses = splitter.push(text.strip())
            tail = splitter.flush()
            if tail:
                clauses.append(tail)

            cursor_ms = 0.0
            for idx, clause in enumerate(clauses):
                if cancel_event.is_set() or self.is_epoch_cancelled(epoch):
                    return
                pcm = await self._synthesize_clause(clause)
                if cancel_event.is_set() or self.is_epoch_cancelled(epoch):
                    return
                is_last = idx == len(clauses) - 1
                sub_chunks = slice_pcm_into_chunks(
                    epoch,
                    pcm,
                    clause + (" " if not is_last else ""),
                    start_offset_ms=cursor_ms,
                    chunk_duration_ms=self.chunk_duration_ms,
                    mark_final=is_last,
                )
                for ch in sub_chunks:
                    cursor_ms = ch.end_ms
                    if cancel_event.is_set() or self.is_epoch_cancelled(epoch):
                        return
                    yield ch
        finally:
            self._clear_epoch_state(epoch)

    def _should_attach_image(self, request: InferenceRequest) -> bool:
        if not (self.vision_enabled and request.keyframes_jpeg):
            return False
        if "visual_changed" in request.metadata:
            if bool(request.metadata.get("visual_changed")):
                return True
            if int(request.metadata.get("turn_index", 1) or 1) == 0:
                return True
            return is_explicit_visual_query(request.user_transcript)
        return True

    async def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        if not self._warmed_up:
            await self.warmup()

        api_key = self._resolve_api_key()
        if not api_key:
            raise RuntimeError(
                f"Cloud API key is not configured. Set {self.api_key_env} or configure via /api/config/cloud."
            )

        cancel_event = self._ensure_epoch_state(request.epoch)
        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        audio_queue: asyncio.Queue[AudioOutputChunk | BaseException | None] = asyncio.Queue()

        attach_image = self._should_attach_image(request)
        effective_kfs: list[bytes] = []
        if attach_image and request.keyframes_jpeg:
            compact = downscale_keyframe_jpeg(request.keyframes_jpeg[-1], max_dim=320, quality=78)
            if compact:
                effective_kfs = [compact]

        meta_scene = str(
            request.metadata.get("visual_summary") or request.metadata.get("scene_summary") or ""
        ).strip()
        scene_parts: list[str] = []
        if meta_scene:
            scene_parts.append(meta_scene)
        if not attach_image and (request.keyframes_jpeg or request.face_state_summary):
            scene_parts.append(
                "Webcam stream steady; use live face, gaze, and mouth cues alongside earlier visual context."
            )
        scene_note = " ".join(scene_parts)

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

        messages = build_multimodal_messages(
            effective_request,
            scene_note=scene_note,
            include_images=attach_image,
        )
        req_max_tokens = int(request.metadata.get("max_tokens", self.max_tokens))
        effective_max_tokens = (
            req_max_tokens if self.reasoning_effort == "none" else max(req_max_tokens * 3, 384)
        )
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": effective_max_tokens,
        }
        if self.reasoning_effort == "none":
            body["thinking"] = {"type": "disabled"}
            body["temperature"] = self.temperature
        else:
            body["reasoning_effort"] = self.reasoning_effort
            body["thinking"] = {"type": "enabled"}
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        think_filter = StreamingThinkFilter()
        splitter = ClauseSplitter(
            min_clause_chars=4,
            min_comma_chars=12,
            max_clause_chars=96,
            first_clause_words=self.first_clause_words,
        )

        async def _llm_producer() -> None:
            client = self._get_http()
            try:
                async with client.stream("POST", "/chat/completions", json=body, headers=headers) as resp:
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
                        # Explicitly ignore DeepSeek reasoning_content traces
                        txt = delta.get("content") or ""
                        if not txt:
                            continue
                        clean_tok = think_filter.push(str(txt))
                        if clean_tok:
                            for clause in splitter.push(clean_tok):
                                await clause_queue.put(clause)
                    rem = think_filter.flush()
                    if rem:
                        for clause in splitter.push(rem):
                            await clause_queue.put(clause)
                    tail = splitter.flush()
                    if tail and not cancel_event.is_set():
                        await clause_queue.put(tail)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if not cancel_event.is_set():
                    await audio_queue.put(exc)
            finally:
                await clause_queue.put(None)

        async def _tts_consumer() -> None:
            cursor_ms = 0.0
            try:
                while not cancel_event.is_set():
                    clause = await clause_queue.get()
                    if clause is None:
                        break
                    pcm24k = await self._synthesize_clause(clause)
                    if cancel_event.is_set():
                        return
                    for ch in slice_pcm_into_chunks(
                        request.epoch,
                        pcm24k,
                        clause + " ",
                        start_offset_ms=cursor_ms,
                        chunk_duration_ms=self.chunk_duration_ms,
                        mark_final=False,
                    ):
                        cursor_ms = ch.end_ms
                        await audio_queue.put(ch)
                if not cancel_event.is_set():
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

        def _swallow(t: asyncio.Task[Any]) -> None:
            if not t.cancelled():
                try:
                    t.exception()
                except Exception:
                    pass

        llm_task = asyncio.create_task(_llm_producer())
        tts_task = asyncio.create_task(_tts_consumer())
        llm_task.add_done_callback(_swallow)
        tts_task.add_done_callback(_swallow)
        self._register_abort(request.epoch, llm_task.cancel)
        self._register_abort(request.epoch, tts_task.cancel)
        cancel_task = asyncio.create_task(cancel_event.wait())
        cancel_task.add_done_callback(_swallow)
        get_task: asyncio.Task[Any] | None = None

        try:
            while not cancel_event.is_set():
                if get_task is None:
                    get_task = asyncio.create_task(audio_queue.get())
                    get_task.add_done_callback(_swallow)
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
        except asyncio.CancelledError:
            llm_task.cancel()
            tts_task.cancel()
            await self.cancel(request.epoch)
            raise
        except Exception:
            if self.is_epoch_cancelled(request.epoch):
                return
            raise
        finally:
            if get_task is not None and not get_task.done():
                get_task.cancel()
            if not cancel_task.done():
                cancel_task.cancel()
            llm_task.cancel()
            tts_task.cancel()
            self._clear_epoch_state(request.epoch)

    async def health(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "status": "ready" if self.api_key_set else "missing_api_key",
            "api_key_set": self.api_key_set,
            "base_url": self.base_url,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "vision_enabled": self.vision_enabled,
            "max_tokens": self.max_tokens,
            "tts_backend": self.tts_backend,
            "tts_voice": self.tts_voice,
            "kokoro_loaded": self.kokoro.is_loaded,
            "kokoro_provider": self.kokoro.active_provider,
            "piper_loaded": self.piper.is_loaded,
            "piper_model": str(self.piper.onnx_path.name),
            **self.local_env_summary(),
        }

    async def close(self) -> None:
        await super().close()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()


CloudAPIEngine = DeepSeekV4Engine
