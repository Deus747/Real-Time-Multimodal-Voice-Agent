"""LFM3-VL-2B streaming engine: llama-server SSE tokens -> clauses -> Kokoro GPU audio.

The LLM producer and the TTS consumer run as two tasks joined by a clause queue, so the first
clause is synthesized while the model is still generating the rest of the reply. Every
request is keyed by an epoch; `cancel(epoch)` closes the HTTP stream and both tasks at once
(barge-in).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from backend.config import LLMConfig, TTSConfig
from backend.inference.base import (
    AudioOutputChunk,
    ClauseSplitter,
    InferenceEngine,
    InferenceRequest,
    KokoroONNXSynthesizer,
    StreamingBracketFilter,
    build_multimodal_messages,
    downscale_keyframe_jpeg,
    is_explicit_visual_query,
    slice_pcm_into_chunks,
)
from backend.inference.llama_server import ensure_llama_server, llama_server_healthy

# Clause splitting tuned for speech: the first clause flushes after 3 words so audio starts early.
_SPLITTER_KWARGS = {"min_clause_chars": 4, "min_comma_chars": 12, "max_clause_chars": 96, "first_clause_words": 3}
# Per-epoch timing entries kept for the session's turn log
_MAX_TIMING_ENTRIES = 32


class LFM3VLEngine(InferenceEngine):
    """Local LFM3-VL-2B (llama-server, OpenAI-compatible SSE) + Kokoro am_michael on CUDA."""

    name = "lfm3_vl"

    def __init__(
        self,
        llm: LLMConfig | None = None,
        tts: TTSConfig | None = None,
        *,
        reply_openers: list[str] | None = None,
        request_timeout_s: float = 30.0,
    ) -> None:
        super().__init__()
        self.llm = llm or LLMConfig()
        self.tts = tts or TTSConfig()
        self.base_url = self.llm.base_url.rstrip("/")
        self.kokoro = KokoroONNXSynthesizer(self.tts.model_path, self.tts.voices_path, voice=self.tts.voice)
        self.reply_openers = [o.strip() for o in (reply_openers or []) if o.strip()]
        self.request_timeout_s = float(request_timeout_s)
        self.server_ready = False
        self._http: httpx.AsyncClient | None = None
        # Per-epoch stage timings in ms since stream start: llm_first_token_ms,
        # first_clause_ms, tts_first_ms (synthesis time of the first clause), first_audio_ms.
        self.turn_timings: dict[int, dict[str, float]] = {}

    # ------------------------------------------------------------------ lifecycle

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(connect=5.0, read=self.request_timeout_s, write=10.0, pool=5.0),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4, keepalive_expiry=60.0),
            )
        return self._http

    async def warmup(self) -> None:
        """Start (or attach to) llama-server and load Kokoro on the GPU, concurrently."""

        async def _server() -> None:
            if not self.server_ready:
                self.server_ready = await ensure_llama_server(self.llm)

        async def _tts() -> None:
            if not self.kokoro.is_loaded:
                await asyncio.to_thread(self.kokoro.load)

        await asyncio.gather(_server(), _tts())

    async def prime_prompt_cache(self, system_prompt: str) -> None:
        """Prefill the system prompt into llama-server's slot KV cache before the first turn."""
        body = self._build_body(
            [{"role": "system", "content": system_prompt.strip()}, {"role": "user", "content": "Hello."}],
            max_tokens=1,
        )
        body["stream"] = False
        # Priming only fills the slot KV cache; grammar would constrain a one-token generation
        # without changing the prompt tokens cached for real turns.
        body.pop("grammar", None)
        resp = await self._get_http().post("/chat/completions", json=body)
        resp.raise_for_status()

    async def health(self) -> dict[str, Any]:
        reachable = await llama_server_healthy(self.base_url)
        return {
            "engine": self.name,
            "status": "ready" if reachable else "llama_server_unreachable",
            "llm": self.llm.model,
            "llm_base_url": self.base_url,
            "vision_enabled": self.llm.vision_enabled,
            "tts_voice": self.tts.voice,
            "tts_loaded": self.kokoro.is_loaded,
            "tts_provider": self.kokoro.active_provider,
        }

    async def close(self) -> None:
        await super().close()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()

    # ------------------------------------------------------------------ request building

    def _build_body(self, messages: list[dict[str, Any]], max_tokens: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.llm.model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": self.llm.temperature,
            # Reuse the slot's KV cache for the identical prefix (system prompt + history)
            "cache_prompt": True,
        }
        if self.reply_openers:
            body["grammar"] = self._opener_grammar(messages)
        return body

    def _opener_grammar(self, messages: list[dict[str, Any]]) -> str:
        """GBNF: the reply starts with one configured opener (pre-synthesized audio), then is free.

        The model still picks the opener and writes the rest; the opener used by the previous
        assistant turn is excluded so consecutive replies vary.
        """
        previous = next((str(m["content"]) for m in reversed(messages) if m["role"] == "assistant"), "")
        options = [o for o in self.reply_openers if not previous.startswith(o)] or self.reply_openers
        alternatives = " | ".join(json.dumps(o) for o in options)
        return f'root ::= opener " " tail\nopener ::= {alternatives}\ntail ::= [^\\x00]*\n'

    def _should_attach_image(self, request: InferenceRequest) -> bool:
        """Attach the camera keyframe on the first turn, after a scene change, or when asked.

        Otherwise the model answers from the text-only live-context note, which keeps the
        common turn free of image encoding.
        """
        if not (self.llm.vision_enabled and request.keyframes_jpeg):
            return False
        if request.metadata.get("visual_changed", True):
            return True
        if request.metadata.get("turn_index") == 0:
            return True
        return is_explicit_visual_query(request.user_transcript)

    def _build_messages(self, request: InferenceRequest) -> list[dict[str, Any]]:
        attach_image = self._should_attach_image(request)
        keyframes: list[bytes] = []
        if attach_image:
            compact = downscale_keyframe_jpeg(request.keyframes_jpeg[-1], max_dim=self.llm.image_max_dim)
            if compact:
                keyframes = [compact]

        scene_note = str(request.metadata.get("visual_summary") or "").strip()
        if not attach_image and (request.keyframes_jpeg or request.face_state_summary):
            scene_note = (
                f"{scene_note} Webcam stream steady; use live face, gaze, and mouth cues "
                "alongside earlier visual context."
            ).strip()

        effective = InferenceRequest(
            epoch=request.epoch,
            user_transcript=request.user_transcript,
            keyframes_jpeg=keyframes,
            face_state_summary=request.face_state_summary,
            speaker_state_summary=request.speaker_state_summary,
            conversation_history=request.conversation_history,
            system_prompt=request.system_prompt,
            metadata=request.metadata,
        )
        request.metadata["image_attached"] = bool(keyframes)
        messages = build_multimodal_messages(effective, scene_note=scene_note, include_images=attach_image)
        last = messages[-1]["content"]
        # The exact user text sent this turn is stored in history, so the next prompt extends this
        # one byte-for-byte and llama-server reuses its cached prefix.
        request.metadata["sent_user_text"] = last if isinstance(last, str) else str(last[0]["text"])
        return messages

    # ------------------------------------------------------------------ synthesis

    async def _synthesize_clause(self, clause: str) -> bytes:
        if not self.kokoro.is_loaded and not await asyncio.to_thread(self.kokoro.load):
            raise RuntimeError("Kokoro GPU TTS is unavailable (CUDAExecutionProvider required)")
        return await asyncio.to_thread(self.kokoro.synthesize_pcm24k, clause, voice=self.tts.voice)

    async def synthesize_greeting(self, text: str, epoch: int = 0) -> AsyncIterator[AudioOutputChunk]:
        """Stream a fixed text (the opening greeting) as audio chunks, clause by clause."""
        cancel_event = self._ensure_epoch_state(epoch)
        try:
            splitter = ClauseSplitter(**_SPLITTER_KWARGS)
            clauses = splitter.push(text.strip())
            tail = splitter.flush()
            if tail:
                clauses.append(tail)
            cursor_ms = 0.0
            for idx, clause in enumerate(clauses):
                if cancel_event.is_set():
                    return
                pcm = await self._synthesize_clause(clause)
                is_last = idx == len(clauses) - 1
                for chunk in slice_pcm_into_chunks(
                    epoch,
                    pcm,
                    clause + ("" if is_last else " "),
                    start_offset_ms=cursor_ms,
                    chunk_duration_ms=self.tts.chunk_duration_ms,
                    mark_final=is_last,
                ):
                    if cancel_event.is_set():
                        return
                    cursor_ms = chunk.end_ms
                    yield chunk
        finally:
            self._clear_epoch_state(epoch)

    # ------------------------------------------------------------------ streaming turn

    async def stream_response(self, request: InferenceRequest) -> AsyncIterator[AudioOutputChunk]:
        """Yield 24 kHz audio chunks for one turn; returns silently once the epoch is cancelled."""
        t_start = time.perf_counter()
        timings: dict[str, float] = {}
        self.turn_timings[request.epoch] = timings
        while len(self.turn_timings) > _MAX_TIMING_ENTRIES:
            self.turn_timings.pop(next(iter(self.turn_timings)))

        def _mark(key: str) -> None:
            if key not in timings:
                timings[key] = round((time.perf_counter() - t_start) * 1000.0, 2)

        cancel_event = self._ensure_epoch_state(request.epoch)
        if cancel_event.is_set():
            # Barge-in landed before this turn started: never open a llama-server request.
            self._clear_epoch_state(request.epoch)
            return
        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        audio_queue: asyncio.Queue[AudioOutputChunk | BaseException | None] = asyncio.Queue()
        body = self._build_body(
            self._build_messages(request), int(request.metadata.get("max_tokens", self.llm.max_tokens))
        )
        bracket_filter = StreamingBracketFilter()
        splitter = ClauseSplitter(**_SPLITTER_KWARGS)

        async def _llm_producer() -> None:
            """SSE token deltas -> spoken-text filter -> clause queue."""
            try:
                async with self._get_http().stream("POST", "/chat/completions", json=body) as resp:
                    resp.raise_for_status()
                    self._register_abort(request.epoch, resp.aclose)
                    async for line in resp.aiter_lines():
                        if cancel_event.is_set():
                            return
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        choices = json.loads(payload).get("choices") or []
                        token = (choices[0].get("delta") or {}).get("content") if choices else None
                        if not token:
                            continue
                        _mark("llm_first_token_ms")
                        for clause in splitter.push(bracket_filter.push(token)):
                            _mark("first_clause_ms")
                            await clause_queue.put(clause)
                    rest = bracket_filter.flush()
                    clauses = splitter.push(rest) if rest else []
                    tail = splitter.flush()
                    for clause in clauses + ([tail] if tail else []):
                        if not cancel_event.is_set():
                            await clause_queue.put(clause)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if not cancel_event.is_set():
                    await audio_queue.put(exc)
            finally:
                await clause_queue.put(None)

        async def _tts_consumer() -> None:
            """Clauses -> Kokoro PCM -> fixed-size audio chunks, ending with an empty final chunk."""
            cursor_ms = 0.0
            try:
                while not cancel_event.is_set():
                    clause = await clause_queue.get()
                    if clause is None:
                        break
                    t_tts = time.perf_counter()
                    pcm24k = await self._synthesize_clause(clause)
                    timings.setdefault("tts_first_ms", round((time.perf_counter() - t_tts) * 1000.0, 2))
                    if cancel_event.is_set():
                        return
                    _mark("first_audio_ms")
                    for chunk in slice_pcm_into_chunks(
                        request.epoch,
                        pcm24k,
                        clause + " ",
                        start_offset_ms=cursor_ms,
                        chunk_duration_ms=self.tts.chunk_duration_ms,
                        mark_final=False,
                    ):
                        cursor_ms = chunk.end_ms
                        await audio_queue.put(chunk)
                if not cancel_event.is_set():
                    end = round(cursor_ms, 3)
                    await audio_queue.put(
                        AudioOutputChunk(epoch=request.epoch, start_ms=end, end_ms=end, is_final=True)
                    )
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                if not cancel_event.is_set():
                    await audio_queue.put(exc)
            finally:
                await audio_queue.put(None)

        def _consume_exception(task: asyncio.Task[Any]) -> None:
            if not task.cancelled():
                task.exception()

        llm_task = asyncio.create_task(_llm_producer())
        tts_task = asyncio.create_task(_tts_consumer())
        cancel_task = asyncio.create_task(cancel_event.wait())
        for task in (llm_task, tts_task):
            task.add_done_callback(_consume_exception)
            self._register_abort(request.epoch, task.cancel)
        get_task: asyncio.Task[Any] | None = None

        try:
            while not cancel_event.is_set():
                if get_task is None:
                    get_task = asyncio.create_task(audio_queue.get())
                done, _ = await asyncio.wait({get_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
                if cancel_task in done:
                    return
                item = get_task.result()
                get_task = None
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        except asyncio.CancelledError:
            await self.cancel(request.epoch)
            raise
        except Exception:
            if self.is_epoch_cancelled(request.epoch):
                return
            raise
        finally:
            for task in (get_task, cancel_task, llm_task, tts_task):
                if task is not None and not task.done():
                    task.cancel()
            self._clear_epoch_state(request.epoch)
