"""Cloud API streaming inference engine (DeepSeek V4.1 / OpenAI-compatible) + Male Piper TTS."""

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
    PiperONNXSynthesizer,
    StreamingThinkFilter,
    build_multimodal_messages,
    prepare_utterance_pcm24k,
    slice_pcm_into_chunks,
)
from backend.inference.simulation import synthesize_formant_speech_pcm24k


def _read_dotenv_value(var_name: str) -> str:
    """Read an optional secret from local .env without modifying environment or git."""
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


class CloudAPIEngine(InferenceEngine):
    """Streaming OpenAI-compatible Cloud LLM/VLM client (DeepSeek V4.1) + fast local Piper TTS."""

    name = "cloud_api"

    def __init__(
        self,
        *,
        base_url: str = "https://api.deepseek.com/v1",
        model: str = "deepseek-chat",
        api_key_env: str = "DEEPSEEK_API_KEY",
        api_key: str | None = None,
        vision_enabled: bool = False,
        max_tokens: int = 96,
        temperature: float = 0.4,
        tts_backend: str = "piper",
        piper_model_dir: str = "models/tts/piper/vits-piper-en_US-ryan-medium-int8",
        chunk_duration_ms: int = 40,
        first_clause_words: int = 4,
        request_timeout_s: float = 30.0,
    ) -> None:
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self._runtime_api_key: str = (api_key or "").strip()
        self.vision_enabled = bool(vision_enabled)
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.tts_backend = tts_backend.lower()
        self.piper = PiperONNXSynthesizer(piper_model_dir)
        self.chunk_duration_ms = int(chunk_duration_ms)
        self.first_clause_words = int(first_clause_words)
        self.request_timeout_s = float(request_timeout_s)

        self._http: httpx.AsyncClient | None = None
        self._warmed_up: bool = False

    def _resolve_api_key(self) -> str:
        if self._runtime_api_key:
            return self._runtime_api_key
        for env_key in (self.api_key_env, "DEEPSEEK_API_KEY", "CLOUD_API_KEY"):
            if not env_key:
                continue
            val = os.environ.get(env_key, "").strip()
            if val:
                return val
            dotenv_val = _read_dotenv_value(env_key)
            if dotenv_val:
                return dotenv_val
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
        vision_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """Update cloud API credentials/endpoint at runtime without server restart."""
        if api_key is not None:
            self._runtime_api_key = api_key.strip()
        if base_url is not None and base_url.strip():
            new_url = base_url.strip().rstrip("/")
            if new_url != self.base_url:
                self.base_url = new_url
                if self._http is not None and not self._http.is_closed:
                    # Recreate persistent pool on endpoint change
                    self._http = None
        if model is not None and model.strip():
            self.model = model.strip()
        if vision_enabled is not None:
            self.vision_enabled = bool(vision_enabled)

        return {
            "api_key_set": self.api_key_set,
            "base_url": self.base_url,
            "model": self.model,
            "vision_enabled": self.vision_enabled,
        }

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(connect=5.0, read=self.request_timeout_s, write=10.0, pool=5.0),
            )
        return self._http

    async def warmup(self) -> None:
        self._get_http()
        if self.tts_backend in ("piper", "auto") and not self.piper.is_loaded:
            await asyncio.to_thread(self.piper.load)
        self._warmed_up = True

    async def _synthesize_clause(self, clause: str) -> bytes:
        if self.tts_backend in ("piper", "auto") and self.piper.is_loaded:
            pcm = await asyncio.to_thread(self.piper.synthesize_pcm24k, clause)
            if pcm:
                return pcm
        return prepare_utterance_pcm24k(
            synthesize_formant_speech_pcm24k(clause, sample_rate=OUTPUT_SAMPLE_RATE)
        )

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

        scene_note = ""
        if not self.vision_enabled and request.keyframes_jpeg:
            scene_note = (
                f"{len(request.keyframes_jpeg)} live webcam keyframe(s) captured; "
                "rely on live face/gaze/speaker tags for visual awareness."
            )

        messages = build_multimodal_messages(
            request,
            scene_note=scene_note,
            include_images=self.vision_enabled,
        )
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": int(request.metadata.get("max_tokens", self.max_tokens)),
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        think_filter = StreamingThinkFilter()
        splitter = ClauseSplitter(
            min_clause_chars=5,
            min_comma_chars=16,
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
                await audio_queue.put(exc)
            finally:
                await audio_queue.put(None)

        llm_task = asyncio.create_task(_llm_producer())
        tts_task = asyncio.create_task(_tts_consumer())
        self._register_abort(request.epoch, llm_task.cancel)
        self._register_abort(request.epoch, tts_task.cancel)
        cancel_task = asyncio.create_task(cancel_event.wait())
        get_task: asyncio.Task[Any] | None = None

        try:
            while not cancel_event.is_set():
                if get_task is None:
                    get_task = asyncio.create_task(audio_queue.get())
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
                    raise item
                yield item
        except asyncio.CancelledError:
            llm_task.cancel()
            tts_task.cancel()
            await self.cancel(request.epoch)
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
            "vision_enabled": self.vision_enabled,
            "max_tokens": self.max_tokens,
            "tts_backend": self.tts_backend,
            "piper_loaded": self.piper.is_loaded,
            "piper_model": str(self.piper.onnx_path.name),
            **self.local_env_summary(),
        }

    async def close(self) -> None:
        await super().close()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
