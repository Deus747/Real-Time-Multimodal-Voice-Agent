"""LFM3-VL-2B streaming engine: llama-server SSE tokens -> clauses -> Kokoro GPU audio.

The LLM producer and the TTS consumer run as two tasks joined by a clause queue, so the first
clause is synthesized while the model is still generating the rest of the reply. Every
request is keyed by an epoch; `cancel(epoch)` closes the HTTP stream and both tasks at once
(barge-in).

Latency design (measured with `benchmarks/llm_latency.py`):

- one pinned llama-server slot per engine (`id_slot`), so a cancelled speculative request
  never leaves the next turn on a cold slot;
- the camera frame is its own user message placed after the conversation history and before
  the spoken turn, so `prime_visual` can prefill exactly the prefix the next turn will use;
- per-request first-token/stall timeouts, a health watchdog that restarts the auto-started
  server, and a short spoken recovery line instead of silent dead air.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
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
    build_visual_message,
    clean_spoken_text,
    downscale_keyframe_jpeg,
    is_explicit_visual_query,
    slice_pcm_into_chunks,
)
from backend.inference.llama_server import (
    ensure_llama_server,
    llama_server_healthy,
    restart_llama_server,
)

logger = logging.getLogger(__name__)

# Clause splitting tuned for speech: the first clause flushes after 3 words so audio starts early.
_SPLITTER_KWARGS = {"min_clause_chars": 4, "min_comma_chars": 12, "max_clause_chars": 96, "first_clause_words": 3}
# Per-epoch timing entries kept for the session's turn log
_MAX_TIMING_ENTRIES = 32
_VISUAL_CAPTION = "Live camera view:"


class LFM3VLEngine(InferenceEngine):
    """Local LFM3-VL-2B (llama-server, OpenAI-compatible SSE) + Kokoro am_michael on CUDA."""

    name = "lfm3_vl"

    def __init__(
        self,
        llm: LLMConfig | None = None,
        tts: TTSConfig | None = None,
        *,
        reply_openers: list[str] | None = None,
        question_openers: list[str] | None = None,
        system_prompt: str = "",
        id_slot: int | None = None,
    ) -> None:
        super().__init__()
        self.llm = llm or LLMConfig()
        self.tts = tts or TTSConfig()
        self.base_url = self.llm.base_url.rstrip("/")
        self.kokoro = KokoroONNXSynthesizer(self.tts.model_path, self.tts.voices_path, voice=self.tts.voice)
        self.reply_openers = [o.strip() for o in (reply_openers or []) if o.strip()]
        parsed_question = [o.strip() for o in (question_openers or []) if o.strip()]
        self.question_openers = parsed_question or list(self.reply_openers)
        self.system_prompt = system_prompt.strip()
        # Pinned llama-server slot: all requests of this session share one KV cache.
        self.id_slot = int(id_slot) if id_slot is not None else None
        self.server_ready = False
        self._http: httpx.AsyncClient | None = None
        # Per-epoch stage timings in ms since stream start: llm_first_token_ms, opener_ms,
        # first_clause_ms, llm_text_first_clause_ms (first model-generated clause), tts_first_ms
        # (synthesis time of the first clause), first_audio_ms.
        self.turn_timings: dict[int, dict[str, float]] = {}
        # Prompt mirror for prime_visual: the history the next request will start from plus
        # the exact assistant text this engine produced (which the session stores verbatim).
        self._history_mirror: list[dict[str, str]] = []
        self._mirror_ready = True
        self._turn_active = 0
        # Compact JPEG + chat message that prime_visual already filled into the slot, plus a
        # token so the session can record exactly which keyframe the next prompt carries.
        self._pending_visual: tuple[bytes, dict[str, Any]] | None = None
        self._pending_visual_token: int | None = None
        self._prime_token_seq = 0
        self._prime_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._recovery_task: asyncio.Task[None] | None = None
        self._server_fault = False
        self._watchdog_stop = False
        # Deterministic opener rotation for pre-rolled opener audio.
        self._opener_cursor = -1

    # ------------------------------------------------------------------ lifecycle

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(
                    connect=2.0,
                    read=max(self.llm.stall_timeout_s, self.llm.prime_timeout_s + 2.0),
                    write=10.0,
                    pool=5.0,
                ),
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
        if self.server_ready:
            if self.system_prompt:
                try:
                    await self.prime_prompt_cache(self.system_prompt)
                except Exception as exc:  # noqa: BLE001 - priming is best effort
                    logger.debug("System prompt priming failed: %s", exc)
            if self._watchdog_task is None:
                self._watchdog_task = asyncio.create_task(self._watchdog())

    async def _watchdog(self) -> None:
        """Restart a dead or stalled auto-started llama-server, then re-prime this slot."""
        while not self._watchdog_stop:
            await asyncio.sleep(self.llm.watchdog_interval_s)
            try:
                if self._server_fault:
                    await self._restart_server(force=True)
                elif not await llama_server_healthy(self.base_url, timeout_s=2.0):
                    logger.warning("llama-server health check failed at %s", self.base_url)
                    await self._restart_server(force=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the watchdog must survive one bad probe
                logger.warning("llama-server watchdog error: %s", exc)

    async def _restart_server(self, *, force: bool) -> None:
        self._server_fault = False
        self.server_ready = False
        # Keep-alive connections to the old process are dead after a restart.
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()
            self._http = None
        ok = await restart_llama_server(self.llm, force=force)
        self.server_ready = ok
        # Keep the fault flag set when the restart failed (e.g. an externally managed server)
        # so the watchdog retries instead of believing the fault is gone.
        self._server_fault = not ok
        # Slots are gone after a restart: drop the primed image and the mirror's cache claim.
        self._mirror_ready = False
        self._pending_visual = None
        self._pending_visual_token = None
        if ok and self.system_prompt:
            try:
                await self.prime_prompt_cache(self.system_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Re-priming after restart failed: %s", exc)

    def _note_failure(self, reason: str) -> None:
        """Mark the server as faulted and restart it in the background (never blocks a turn)."""
        self._server_fault = True
        if self._recovery_task is None or self._recovery_task.done():
            self._recovery_task = asyncio.create_task(self._restart_server(force=True))

    async def prime_prompt_cache(self, system_prompt: str) -> None:
        """Prefill the system prompt into this engine's pinned slot before the first turn."""
        self.system_prompt = system_prompt.strip()
        body = self._build_body(
            [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": "Hello."}],
            max_tokens=1,
            stream=False,
            grammar=False,
        )
        resp = await self._get_http().post("/chat/completions", json=body)
        resp.raise_for_status()

    async def prime_visual(self, jpeg: bytes) -> int | None:
        """Pre-fill a scene-change camera frame into the pinned slot while the user is talking.

        The request sent here is exactly the prefix of the next turn (`system + history +
        image message`), so the turn itself only prefills its new text. The work runs as a
        background task: the vision pipeline must never wait on the GPU.

        Returns a token identifying the primed frame, or None when nothing was primed. The
        session stores the token with the keyframe identity so its image gate records the
        frame the LLM actually saw (the primed frame can be older than the newest keyframe).
        """
        if not self.llm.vision_enabled or not jpeg:
            return None
        if self._turn_active or not self._mirror_ready or not self.system_prompt:
            # A turn is generating: its assistant reply will be history before the next
            # request, so a prefix primed now would not match. The next turn prefills the
            # image itself (the scene-change gate still applies).
            return None
        compact = await asyncio.to_thread(
            downscale_keyframe_jpeg, jpeg, max_dim=self.llm.image_max_dim
        )
        if not compact:
            return None
        if self._pending_visual is not None and self._pending_visual[0] == compact:
            return None
        visual = build_visual_message(compact, caption=_VISUAL_CAPTION)
        if visual is None:
            return None
        self._prime_token_seq += 1
        self._pending_visual = (compact, visual)
        self._pending_visual_token = self._prime_token_seq
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(dict(turn) for turn in self._history_mirror)
        messages.append(visual)
        if self._prime_task is not None and not self._prime_task.done():
            self._prime_task.cancel()
        self._prime_task = asyncio.create_task(self._prime_impl(messages))
        return self._pending_visual_token

    @property
    def pending_visual_token(self) -> int | None:
        """Token of the frame primed into the slot and not yet consumed by a turn."""
        return self._pending_visual_token

    async def _prime_impl(self, messages: list[dict[str, Any]]) -> None:
        body = self._build_body(messages, max_tokens=1, stream=False, grammar=False)
        body["temperature"] = 0.0
        try:
            async with asyncio.timeout(self.llm.prime_timeout_s):
                resp = await self._get_http().post("/chat/completions", json=body)
                resp.raise_for_status()
                data = resp.json()
            usage = data.get("usage") or {}
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            logger.debug(
                "prime_visual: %s prompt tokens, %s cached", usage.get("prompt_tokens"), cached
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - priming is an optimization, never an error
            logger.debug("prime_visual failed: %s", exc)

    async def close(self) -> None:
        """Stop the watchdog and release the HTTP client and engine state."""
        self._watchdog_stop = True
        for task in (self._prime_task, self._watchdog_task, self._recovery_task):
            if task is not None and not task.done():
                task.cancel()
        await super().close()
        if self._http is not None and not self._http.is_closed:
            await self._http.aclose()

    # ------------------------------------------------------------------ request building

    def _build_body(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        *,
        stream: bool = True,
        grammar: bool = True,
        forced_opener: str | None = None,
        thinking_budget: int = 0,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.llm.model,
            "messages": messages,
            "stream": stream,
            "max_tokens": max_tokens,
            "temperature": self.llm.temperature,
            # Reuse the slot's KV cache for the identical prefix (system prompt + history)
            "cache_prompt": True,
            "repeat_penalty": self.llm.repeat_penalty,
            "repeat_last_n": self.llm.repeat_last_n,
            # The template's generation prompt differs only after the cached prefix, so
            # switching thinking on or off never invalidates the slot's KV cache.
            "chat_template_kwargs": {"enable_thinking": thinking_budget > 0},
        }
        if thinking_budget > 0:
            # llama-server streams the <think> block as `reasoning_content` and force-closes it
            # after the budget; the spoken reply still gets its full max_tokens afterwards.
            body["thinking_budget_tokens"] = thinking_budget
            body["max_tokens"] = max_tokens + thinking_budget
        if self.llm.dry_multiplier > 0.0:
            body["dry_multiplier"] = self.llm.dry_multiplier
            body["dry_base"] = self.llm.dry_base
            body["dry_allowed_length"] = self.llm.dry_allowed_length
            body["dry_penalty_last_n"] = self.llm.dry_penalty_last_n
        if self.id_slot is not None:
            body["id_slot"] = self.id_slot
        # llama-server matches stop strings against the reasoning text too, and a <think> block
        # routinely contains blank lines and list markers, so thinking turns rely on max_tokens.
        if self.llm.stop_sequences and thinking_budget == 0:
            body["stop"] = list(self.llm.stop_sequences)
        if stream:
            # The final SSE chunk then carries usage and llama-server timings, so per-turn
            # prefill reuse is observable without polling /slots.
            body["stream_options"] = {"include_usage": True}
        # The opener grammar would also constrain the <think> block, so it is thinking-off only.
        if grammar and (self.reply_openers or self.question_openers) and thinking_budget == 0:
            body["grammar"] = self._opener_grammar(messages, forced_opener)
        return body

    def thinking_budget(self, request: InferenceRequest) -> int:
        """Reasoning token budget for this turn: the session's level, else the configured one."""
        level = str(request.metadata.get("thinking_level") or self.llm.thinking_level)
        return max(0, int(self.llm.thinking_budgets.get(level, 0)))

    def _opener_grammar(
        self, messages: list[dict[str, Any]], forced_opener: str | None = None
    ) -> str:
        """GBNF: the reply starts with one configured opener (pre-synthesized audio), then is free.

        With `forced_opener` the engine has already played that opener's cached audio, so the
        model must generate exactly those words (they are stripped from the transcript). Without
        it the model picks; the opener used by the previous assistant turn is then excluded so
        consecutive replies vary.
        """
        if forced_opener:
            return f'root ::= {json.dumps(forced_opener)} " " tail\ntail ::= [^\\x00]*\n'
        previous = next((str(m["content"]) for m in reversed(messages) if m["role"] == "assistant"), "")
        pool = self.reply_openers or self.question_openers
        options = [o for o in pool if not previous.startswith(o)] or pool
        alternatives = " | ".join(json.dumps(o) for o in options)
        return f'root ::= opener " " tail\nopener ::= {alternatives}\ntail ::= [^\\x00]*\n'

    @staticmethod
    def _is_user_question(text: str) -> bool:
        """Return True when a user transcript looks like a question."""
        stripped = text.strip()
        if not stripped:
            return False
        if stripped.endswith("?"):
            return True
        return bool(
            re.match(
                r"^(?:what(?:'s)?|how|can|could|would|will|do|does|did|is|are|was|were|"
                r"why|where|who|when|which)\s",
                stripped.lower(),
            )
        )

    def _next_opener(self, history: list[dict[str, Any]], user_transcript: str = "") -> str:
        """Rotate through the configured openers, avoiding the one the previous reply used."""
        pool = (
            self.question_openers
            if self.question_openers and self._is_user_question(user_transcript)
            else self.reply_openers
        )
        if not pool:
            return ""
        previous = next(
            (str(m.get("content", "")) for m in reversed(history) if m.get("role") == "assistant"),
            "",
        )
        for _ in range(len(pool)):
            self._opener_cursor = (self._opener_cursor + 1) % len(pool)
            opener = pool[self._opener_cursor]
            if not previous.startswith(opener):
                return opener
        return pool[0]

    def _should_attach_image(self, request: InferenceRequest) -> bool:
        """Attach the camera frame on the first turn, after a scene change, or when asked."""
        if not (self.llm.vision_enabled and request.keyframes_jpeg):
            return False
        if request.metadata.get("visual_changed", True):
            return True
        if request.metadata.get("turn_index") == 0:
            return True
        return is_explicit_visual_query(request.user_transcript)

    def will_attach_image(self, request: InferenceRequest) -> bool:
        """Whether this request's prompt will include a camera frame (for session bookkeeping)."""
        return self._should_attach_image(request)

    def _visual_for_turn(self, request: InferenceRequest) -> dict[str, Any] | None:
        """The image message for this turn: the primed frame when available, else the request's."""
        pending = self._pending_visual
        token = self._pending_visual_token
        self._pending_visual = None
        self._pending_visual_token = None
        if pending is not None:
            if token is not None:
                request.metadata["image_primed_token"] = token
            return pending[1]
        if not request.keyframes_jpeg:
            return None
        compact = downscale_keyframe_jpeg(request.keyframes_jpeg[-1], max_dim=self.llm.image_max_dim)
        return build_visual_message(compact, caption=_VISUAL_CAPTION)

    def _build_messages(
        self, request: InferenceRequest, visual_override: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        attach_image = self._should_attach_image(request)
        if visual_override is not None:
            visual = visual_override
        else:
            visual = self._visual_for_turn(request) if attach_image else None

        scene_note = str(request.metadata.get("visual_summary") or "").strip()
        request.metadata["image_attached"] = visual is not None
        messages = build_multimodal_messages(request, scene_note=scene_note)
        if visual is not None:
            # A stable position for the image: after the whole history, immediately before the
            # new spoken turn. `prime_visual` prefills exactly this prefix.
            messages.insert(len(messages) - 1, visual)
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
                pcm = await self._synthesize_clause(clean_spoken_text(clause))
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
        self._turn_active += 1
        self._history_mirror = [dict(turn) for turn in request.conversation_history]
        if request.system_prompt:
            self.system_prompt = request.system_prompt.strip()
        self._mirror_ready = True
        if self._prime_task is not None and not self._prime_task.done():
            # The real turn owns the slot now; a half-finished prime leaves whatever it
            # already prefilled in the KV cache, and this request extends it.
            self._prime_task.cancel()

        clause_queue: asyncio.Queue[str | None] = asyncio.Queue()
        audio_queue: asyncio.Queue[AudioOutputChunk | BaseException | None] = asyncio.Queue()
        bracket_filter = StreamingBracketFilter()
        splitter = ClauseSplitter(**_SPLITTER_KWARGS)
        emitted_clause = False
        completed = False
        spoken: list[str] = []
        llm_task: asyncio.Task[None] | None = None
        tts_task: asyncio.Task[None] | None = None
        cancel_task: asyncio.Task[bool] | None = None
        get_task: asyncio.Task[Any] | None = None
        thinking_budget = self.thinking_budget(request)
        # A pre-rolled opener needs the grammar to make the reply start with it, and the grammar
        # cannot run alongside thinking, so thinking turns start with the model's own words.
        forced_opener = (
            self._next_opener(request.conversation_history, request.user_transcript)
            if (
                self.llm.pre_roll_openers
                and (self.reply_openers or self.question_openers)
                and thinking_budget == 0
            )
            else ""
        )
        strip_text = ""
        strip_buf = ""

        try:
            visual_override = None
            if (
                self._pending_visual is None
                and self._should_attach_image(request)
                and request.keyframes_jpeg
            ):
                compact = await asyncio.to_thread(
                    downscale_keyframe_jpeg,
                    request.keyframes_jpeg[-1],
                    max_dim=self.llm.image_max_dim,
                )
                visual_override = build_visual_message(compact, caption=_VISUAL_CAPTION)
            body = self._build_body(
                self._build_messages(request, visual_override=visual_override),
                int(request.metadata.get("max_tokens", self.llm.max_tokens)),
                forced_opener=forced_opener or None,
                thinking_budget=thinking_budget,
            )

            async def _llm_producer() -> None:
                """SSE token deltas -> spoken-text filter -> clause queue."""
                nonlocal emitted_clause, strip_text, strip_buf
                attempt_started = time.perf_counter()
                # Whole-request deadline: a token trickle that never stalls long enough to
                # trip the per-token timeout must still end the turn.
                request_deadline = attempt_started + self.llm.request_timeout_s
                # The pre-rolled opener's audio has already been queued; the grammar forces the
                # model to emit exactly those words, so drop them from the generated text.
                strip_text = f"{forced_opener} " if forced_opener else ""
                strip_buf = ""

                def _strip_forced_opener(text: str) -> str:
                    nonlocal strip_text, strip_buf
                    if not strip_text:
                        return text
                    strip_buf += text
                    if strip_buf.startswith(strip_text):
                        # The next token often carries the required space plus a word
                        # (" I"), so release everything after the forced opener at once.
                        rest = strip_buf[len(strip_text):]
                        strip_text = ""
                        strip_buf = ""
                        return rest
                    if strip_text.startswith(strip_buf):
                        return ""
                    # The grammar should make this impossible; release whatever arrived.
                    released = strip_buf
                    strip_text = ""
                    strip_buf = ""
                    return released

                def _timing(key: str, value: float) -> None:
                    if key not in timings:
                        timings[key] = round(value, 2)

                stream_cm = self._get_http().stream("POST", "/chat/completions", json=body)
                try:
                    # Bound the header wait too: a wedged server can accept the connection and
                    # never answer, and the first-token timeout must cover that case.
                    async with asyncio.timeout(
                        min(self.llm.first_token_timeout_s, self.llm.request_timeout_s)
                    ):
                        resp = await stream_cm.__aenter__()
                        resp.raise_for_status()
                    self._register_abort(request.epoch, resp.aclose)
                    lines = resp.aiter_lines().__aiter__()
                    timeout_s = self.llm.first_token_timeout_s
                    while not cancel_event.is_set():
                        try:
                            remaining_s = request_deadline - time.perf_counter()
                            if remaining_s <= 0:
                                raise TimeoutError("llama-server request deadline exceeded")
                            line = await asyncio.wait_for(
                                anext(lines), timeout=min(timeout_s, remaining_s)
                            )
                        except StopAsyncIteration:
                            break
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        data = json.loads(payload)
                        choices = data.get("choices") or []
                        delta = (choices[0].get("delta") or {}) if choices else {}
                        token = delta.get("content")
                        if delta.get("reasoning_content"):
                            # Thinking tokens are never spoken, but they prove the stream is
                            # alive: switch from the first-token to the stall timeout.
                            timeout_s = self.llm.stall_timeout_s
                        server_timings = data.get("timings")
                        if server_timings:
                            # llama-server reports per-request KV reuse: prompt_n newly
                            # prefilled tokens and cache_n tokens from the cached prefix.
                            cache_n = int(server_timings.get("cache_n", 0))
                            _timing("cached_tokens", float(cache_n))
                            _timing("prompt_tokens", float(cache_n + int(server_timings.get("prompt_n", 0))))
                            _timing("prefill_ms", float(server_timings.get("prompt_ms", 0.0)))
                        if not token:
                            continue
                        _mark("llm_first_token_ms")
                        timeout_s = self.llm.stall_timeout_s
                        token = _strip_forced_opener(token)
                        if not token:
                            continue
                        for clause in splitter.push(bracket_filter.push(token)):
                            emitted_clause = True
                            _timing(
                                "llm_text_first_clause_ms",
                                (time.perf_counter() - t_start) * 1000.0,
                            )
                            _mark("first_clause_ms")
                            await clause_queue.put(clause)
                    rest = bracket_filter.flush()
                    clauses = splitter.push(rest) if rest else []
                    tail = splitter.flush()
                    for clause in clauses + ([tail] if tail else []):
                        if cancel_event.is_set():
                            break
                        emitted_clause = True
                        _timing(
                            "llm_text_first_clause_ms",
                            (time.perf_counter() - t_start) * 1000.0,
                        )
                        _mark("first_clause_ms")
                        await clause_queue.put(clause)
                    if not emitted_clause and not cancel_event.is_set():
                        # Only bracketed meta text reached the splitter and the bracket
                        # filter removed it: speak a short prompt instead of silence.
                        fallback = self.llm.empty_reply_line.strip()
                        if fallback:
                            _mark("llm_empty_reply_ms")
                            emitted_clause = True
                            await clause_queue.put(fallback)
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    if cancel_event.is_set():
                        return
                    timed_out = isinstance(exc, (TimeoutError, httpx.TimeoutException))
                    _timing("llm_error_ms", (time.perf_counter() - attempt_started) * 1000.0)
                    logger.warning(
                        "llama-server turn %s failed (%s): %s",
                        request.epoch,
                        "timeout" if timed_out else type(exc).__name__,
                        exc,
                    )
                    self._note_failure("timeout" if timed_out else type(exc).__name__)
                    if emitted_clause:
                        await audio_queue.put(exc)
                    else:
                        # Never leave the user in silence: speak a short recovery line. The
                        # watchdog restarts the server in the background.
                        recovery = self.llm.recovery_line.strip()
                        if recovery:
                            _mark("llm_recovery_ms")
                            emitted_clause = True
                            await clause_queue.put(recovery)
                finally:
                    try:
                        await stream_cm.__aexit__(None, None, None)
                    except Exception:  # noqa: BLE001 - the response may already be closed
                        pass
                    await clause_queue.put(None)

            async def _tts_consumer() -> None:
                """Clauses -> Kokoro PCM -> fixed-size audio chunks, ending with an empty final chunk."""
                cursor_ms = 0.0
                try:
                    while not cancel_event.is_set():
                        clause = await clause_queue.get()
                        if clause is None:
                            break
                        raw_clause = clause
                        clause = clean_spoken_text(clause)
                        if not clause:
                            continue
                        t_tts = time.perf_counter()
                        pcm24k = await self._synthesize_clause(clause)
                        timings.setdefault("tts_first_ms", round((time.perf_counter() - t_tts) * 1000.0, 2))
                        if forced_opener and raw_clause == forced_opener and pcm24k:
                            # The opener clip is cached, so its audio time is the turn's opener
                            # latency; the model's own first clause is measured separately.
                            _mark("opener_ms")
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

            if forced_opener:
                # Pre-synthesized and cached by warmup; speaking it now buys the model the
                # opener generation time (~30-50 ms) on the critical path to first audio.
                _mark("first_clause_ms")
                await clause_queue.put(forced_opener)

            llm_task = asyncio.create_task(_llm_producer())
            tts_task = asyncio.create_task(_tts_consumer())
            cancel_task = asyncio.create_task(cancel_event.wait())
            for task in (llm_task, tts_task):
                task.add_done_callback(_consume_exception)
                self._register_abort(request.epoch, task.cancel)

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
                if item.text_delta:
                    spoken.append(item.text_delta)
                if item.is_final:
                    completed = True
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
            self._turn_active = max(0, self._turn_active - 1)
            if completed and not self.is_epoch_cancelled(request.epoch):
                sent = request.metadata.get("sent_user_text")
                self._history_mirror = self._history_mirror + [
                    {"role": "user", "content": str(sent if sent is not None else request.user_transcript)},
                    {"role": "assistant", "content": "".join(spoken)},
                ]
            else:
                # The session truncated/retracted this exchange; its next request is the
                # authoritative history and re-syncs the mirror.
                self._mirror_ready = False
            self._pending_visual = None
            self._pending_visual_token = None
            self._clear_epoch_state(request.epoch)
