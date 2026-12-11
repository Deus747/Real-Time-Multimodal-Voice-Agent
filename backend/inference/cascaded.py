"""Cascaded streaming pipeline: ASR -> Streaming VLM -> ClauseSplitter -> Concurrent TTS."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from backend.config import resolve_repo_path
from backend.inference.base import (
    OUTPUT_SAMPLE_RATE,
    AudioOutputChunk,
    ClauseSplitter,
    InferenceEngine,
    InferenceRequest,
    PiperONNXSynthesizer,
    StreamingThinkFilter,
    build_multimodal_messages,
    float32_to_pcm16_bytes,
    pcm16_to_wav_bytes,
    prepare_utterance_pcm24k,
    resample_pcm16_hq,
    slice_pcm_into_chunks,
    strip_thinking_tags,
)
from backend.inference.lfm3_omni import downscale_keyframe_jpeg, is_explicit_visual_query
from backend.inference.simulation import synthesize_formant_speech_pcm24k

logger = logging.getLogger(__name__)

VLMTokenStreamFn = Callable[[InferenceRequest], AsyncIterator[str]]
ClauseTTSFn = Callable[[str], Awaitable[bytes]]


class StreamingASRAdapter:
    """ASR hook supporting sherpa-onnx local models or OpenAI-compatible transcription."""

    def __init__(
        self,
        *,
        asr_model_dir: str = "models/asr",
        asr_endpoint: str | None = None,
    ) -> None:
        self.asr_model_dir: Path = resolve_repo_path(asr_model_dir)
        self.asr_endpoint = asr_endpoint
        self._local_asr: Any = None

    def _ensure_local_asr(self) -> Any:
        if self._local_asr is None:
            try:
                from backend.audio.asr import StreamingASREngine

                engine = StreamingASREngine(model_dir=self.asr_model_dir)
                if engine.is_ready:
                    self._local_asr = engine
            except Exception:
                self._local_asr = False
        return self._local_asr if self._local_asr is not False else None

    async def transcribe(
        self,
        audio_pcm16: bytes,
        sample_rate: int = 16000,
        transcript_hint: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> str:
        if transcript_hint.strip():
            return transcript_hint.strip()
        if not audio_pcm16:
            return ""

        local_asr = self._ensure_local_asr()
        if local_asr is not None:
            local_asr.reset()
            local_asr.accept_pcm16(audio_pcm16)
            text = local_asr.finalize()
            if text:
                return text

        if self.asr_endpoint and http_client is not None:
            try:
                wav_bytes = pcm16_to_wav_bytes(audio_pcm16, sample_rate)
                files = {"file": ("turn.wav", wav_bytes, "audio/wav")}
                resp = await http_client.post(self.asr_endpoint, files=files, data={"model": "asr"})
                if resp.status_code == 200:
                    text = str(resp.json().get("text", "")).strip()
                    if text:
                        return text
            except Exception:
                pass
        return ""


class CascadedEngine(InferenceEngine):
    """Pipelined ASR -> Streaming VLM -> ClauseSplitter -> Concurrent Piper/Kokoro/Magpie TTS."""

    name = "cascaded"

    def __init__(
        self,
        *,
        vlm_endpoint: str = "http://127.0.0.1:8081/v1/chat/completions",
        vlm_model: str = "local-vlm",
        enable_thinking: bool = False,
        max_tokens: int = 96,
        asr_model_dir: str = "models/asr",
        asr_endpoint: str | None = None,
        tts_backend: str = "piper",  # "piper" | "kokoro" | "magpie" | "formant"
        tts_model_path: str = "models/tts/kokoro-v1.0.onnx",
        tts_voices_path: str = "models/tts/voices-v1.0.bin",
        tts_voice: str = "af_heart",
        piper_model_dir: str = "models/tts/piper/vits-piper-en_US-ryan-medium-int8",
        magpie_endpoint: str = "http://127.0.0.1:8083/v1/audio/speech",
        chunk_duration_ms: int = 40,
        first_clause_words: int = 4,
        vlm_stream_fn: VLMTokenStreamFn | None = None,
        tts_fn: ClauseTTSFn | None = None,
    ) -> None:
        super().__init__()
        self.vlm_endpoint = vlm_endpoint
        self.vlm_model = vlm_model
        self.enable_thinking = bool(enable_thinking)
        self.max_tokens = int(max_tokens)
        self.asr = StreamingASRAdapter(asr_model_dir=asr_model_dir, asr_endpoint=asr_endpoint)
        self.tts_backend = tts_backend.lower()
        self.tts_model_path: Path = resolve_repo_path(tts_model_path)
        self.tts_voices_path: Path = resolve_repo_path(tts_voices_path)
        self.tts_voice = tts_voice
        self.piper = PiperONNXSynthesizer(piper_model_dir)
        self.magpie_endpoint = magpie_endpoint
        self.chunk_duration_ms = int(chunk_duration_ms)
        self.first_clause_words = int(first_clause_words)
        self._vlm_stream_fn = vlm_stream_fn
        self._tts_fn = tts_fn

        self._http: httpx.AsyncClient | None = None
        self._kokoro: Any = None
        self._warmed_up: bool = False

        # Async Speculative Visual State Cache (max 1 <=256px frame, never stalls spoken turns)
        self._latest_visual_digest: str = ""
        self._latest_visual_scene: str = ""
        self._vision_lock = asyncio.Lock()
        self._last_vision_t: float = 0.0
        self._vision_cooldown_s: float = 3.0
        self._generating: bool = False

    @property
    def _visual_summary(self) -> str:
        return self._latest_visual_scene

    @staticmethod
    def _hash_keyframes(keyframes: list[bytes]) -> str:
        if not keyframes:
            return ""
        h = hashlib.sha1()
        for kf in keyframes[-1:]:
            h.update(len(kf).to_bytes(4, "little"))
            h.update(kf[:256])
        return h.hexdigest()

    async def update_visual_context(
        self,
        keyframes_jpeg: list[bytes],
        face_state_summary: str = "",
    ) -> str:
        """Speculatively caption the latest <=256px keyframe in background (never raises)."""
        if not keyframes_jpeg or self._generating or self._vision_lock.locked():
            return self._latest_visual_scene

        digest = self._hash_keyframes(keyframes_jpeg)
        if digest == self._latest_visual_digest and self._latest_visual_scene:
            return self._latest_visual_scene
        if (time.monotonic() - self._last_vision_t) < self._vision_cooldown_s and self._latest_visual_scene:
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
                resp = await self._get_http().post(
                    self.vlm_endpoint,
                    json={
                        "model": self.vlm_model,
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
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Cascaded background visual update skipped: %s", exc)
            return self._latest_visual_scene

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=3.0, read=30.0, write=10.0, pool=5.0)
            )
        return self._http

    async def warmup(self) -> None:
        self._get_http()
        if self.tts_backend in ("piper", "auto") and not self.piper.is_loaded:
            loaded = await asyncio.to_thread(self.piper.load)
            if not loaded and self.tts_backend == "auto":
                self.tts_backend = "kokoro"

        if (
            self._kokoro is None
            and (self.tts_backend == "kokoro" or (self.tts_backend == "piper" and not self.piper.is_loaded))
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
        self._warmed_up = True

    async def _stream_vlm_tokens(
        self,
        request: InferenceRequest,
        cancel_event: asyncio.Event,
        *,
        scene_note: str = "",
        include_images: bool = False,
    ) -> AsyncIterator[str]:
        if self._vlm_stream_fn is not None:
            async for tok in self._vlm_stream_fn(request):
                if cancel_event.is_set():
                    return
                yield tok
            return

        client = self._get_http()
        messages = build_multimodal_messages(
            request,
            scene_note=scene_note,
            include_images=include_images,
        )
        body: dict[str, Any] = {
            "model": self.vlm_model,
            "messages": messages,
            "stream": True,
            "temperature": 0.0,
            "max_tokens": int(request.metadata.get("max_tokens", self.max_tokens)),
            "reasoning": self.enable_thinking,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        async with client.stream("POST", self.vlm_endpoint, json=body) as resp:
            resp.raise_for_status()
            self._register_abort(request.epoch, resp.aclose)
            async for line in resp.aiter_lines():
                if cancel_event.is_set():
                    return
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    return
                data = json.loads(payload)
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                if txt:
                    yield str(txt)

    async def _synthesize_clause(self, clause: str, epoch: int) -> bytes:
        if self._tts_fn is not None:
            return await self._tts_fn(clause)

        if self.tts_backend == "magpie":
            client = self._get_http()
            async with client.stream(
                "POST",
                self.magpie_endpoint,
                json={
                    "model": "magpie-tts",
                    "input": clause,
                    "voice": self.tts_voice,
                    "response_format": "pcm",
                },
            ) as resp:
                resp.raise_for_status()
                self._register_abort(epoch, resp.aclose)
                buf = bytearray()
                async for part in resp.aiter_bytes():
                    if self.is_epoch_cancelled(epoch):
                        return b""
                    buf.extend(part)
                return bytes(buf)

        if self.tts_backend in ("piper", "auto") and self.piper.is_loaded:
            pcm = await asyncio.to_thread(self.piper.synthesize_pcm24k, clause)
            if pcm:
                return pcm

        if self._kokoro is not None and self.tts_backend != "formant":
            samples, sr = await asyncio.to_thread(
                self._kokoro.create,
                clause,
                voice=self.tts_voice,
                speed=1.05,
                lang="en-us",
            )
            pcm = float32_to_pcm16_bytes(np.asarray(samples, dtype=np.float32))
            if int(sr) != OUTPUT_SAMPLE_RATE:
                pcm = resample_pcm16_hq(pcm, int(sr), OUTPUT_SAMPLE_RATE)
            return prepare_utterance_pcm24k(pcm)

        return prepare_utterance_pcm24k(
            synthesize_formant_speech_pcm24k(clause, sample_rate=OUTPUT_SAMPLE_RATE)
        )

    async def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        if not self._warmed_up:
            await self.warmup()

        cancel_event = self._ensure_epoch_state(request.epoch)
        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        audio_queue: asyncio.Queue[AudioOutputChunk | BaseException | None] = asyncio.Queue()

        transcript = await self.asr.transcribe(
            request.user_audio_pcm16,
            sample_rate=request.sample_rate,
            transcript_hint=request.user_transcript,
            http_client=self._get_http(),
        )
        effective_transcript = transcript or request.user_transcript
        scene_text = (
            self._latest_visual_scene
            or str(request.metadata.get("visual_summary") or request.metadata.get("scene_summary") or "").strip()
        )
        send_sync_image = bool(
            request.keyframes_jpeg
            and not scene_text
            and is_explicit_visual_query(effective_transcript)
        )
        if send_sync_image:
            compact = downscale_keyframe_jpeg(request.keyframes_jpeg[-1], max_dim=256, quality=75)
            effective_kfs = [compact] if compact else []
        else:
            effective_kfs = []

        effective_request = InferenceRequest(
            epoch=request.epoch,
            user_audio_pcm16=request.user_audio_pcm16,
            user_transcript=effective_transcript,
            keyframes_jpeg=effective_kfs,
            face_state_summary=request.face_state_summary,
            speaker_state_summary=request.speaker_state_summary,
            conversation_history=request.conversation_history,
            system_prompt=request.system_prompt,
            sample_rate=request.sample_rate,
            metadata=request.metadata,
        )

        self._generating = True
        think_filter = StreamingThinkFilter()
        splitter = ClauseSplitter(
            min_clause_chars=5,
            min_comma_chars=16,
            max_clause_chars=96,
            first_clause_words=self.first_clause_words,
        )

        async def _vlm_producer() -> None:
            try:
                async for tok in self._stream_vlm_tokens(
                    effective_request,
                    cancel_event,
                    scene_note=scene_text,
                    include_images=send_sync_image,
                ):
                    if cancel_event.is_set():
                        return
                    clean_tok = think_filter.push(tok) if not self.enable_thinking else tok
                    if clean_tok:
                        for clause in splitter.push(clean_tok):
                            await clause_queue.put(clause)
                if not self.enable_thinking:
                    rem_tok = think_filter.flush()
                    if rem_tok:
                        for clause in splitter.push(rem_tok):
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
                    pcm24k = await self._synthesize_clause(clause, request.epoch)
                    if cancel_event.is_set():
                        return
                    chunks = slice_pcm_into_chunks(
                        request.epoch,
                        pcm24k,
                        clause + " ",
                        start_offset_ms=cursor_ms,
                        chunk_duration_ms=self.chunk_duration_ms,
                        mark_final=False,
                    )
                    for ch in chunks:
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

        vlm_task = asyncio.create_task(_vlm_producer())
        tts_task = asyncio.create_task(_tts_consumer())
        vlm_task.add_done_callback(_swallow)
        tts_task.add_done_callback(_swallow)
        self._register_abort(request.epoch, vlm_task.cancel)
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
            vlm_task.cancel()
            tts_task.cancel()
            await self.cancel(request.epoch)
            raise
        except Exception:
            if self.is_epoch_cancelled(request.epoch):
                return
            raise
        finally:
            self._generating = False
            if get_task is not None and not get_task.done():
                get_task.cancel()
            if not cancel_task.done():
                cancel_task.cancel()
            vlm_task.cancel()
            tts_task.cancel()
            self._clear_epoch_state(request.epoch)

    async def health(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "status": "ready"
            if (self.piper.is_loaded or self._kokoro is not None or self.tts_backend in ("magpie", "formant"))
            else "degraded",
            "vlm_endpoint": self.vlm_endpoint,
            "enable_thinking": self.enable_thinking,
            "max_tokens": self.max_tokens,
            "tts_backend": self.tts_backend,
            "piper_loaded": self.piper.is_loaded,
            "piper_model_exists": self.piper.is_available,
            "kokoro_loaded": self._kokoro is not None,
            "kokoro_model_exists": self.tts_model_path.is_file(),
            "magpie_endpoint": self.magpie_endpoint,
            **self.local_env_summary(),
        }

    async def close(self) -> None:
        await super().close()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
