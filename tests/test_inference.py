"""Inference tests: LFM3-VL streaming engine (against a mock llama-server), Kokoro GPU TTS,
Parakeet ASR, model provisioning, and the streaming text helpers."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
import time
import zipfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import av
import cv2
import numpy as np
import pytest

from backend.audio.asr import StreamingASREngine
from backend.config import MODELS_DIR, REPO_ROOT, LLMConfig, load_config
from backend.gpu import create_gpu_session
from backend.inference import (
    ClauseSplitter,
    InferenceRequest,
    LFM3VLEngine,
    create_engine,
)
from backend.inference import lfm3_vl as lfm3_vl_module
from backend.inference.base import (
    StreamingBracketFilter,
    clean_spoken_text,
    is_explicit_visual_query,
    prepare_utterance_pcm24k,
    resample_pcm16_hq,
)
from tests.fakes import tone_pcm24k


# ---------------------------------------------------------------------------
# Mock llama-server: OpenAI-compatible SSE on a random local port
# ---------------------------------------------------------------------------
class MockLlamaServer:
    """Records request bodies/headers and streams `reply` as one SSE content delta.

    With `stall_first=True` the first request sends one delta and then hangs (no [DONE]),
    which exercises mid-stream cancellation. With `first_token_delay_s` the response headers
    are sent immediately but the first delta is held back, which exercises the first-token
    timeout.
    """

    def __init__(
        self,
        reply: str = "Nice, go on.",
        *,
        stall_first: bool = False,
        first_token_delay_s: float = 0.0,
    ) -> None:
        self.reply = reply
        self.stall_first = stall_first
        self.first_token_delay_s = first_token_delay_s
        self.requests: list[tuple[str, dict]] = []
        self.base_url = ""

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = (await reader.readuntil(b"\r\n\r\n")).decode("utf-8", errors="ignore")
        length = next(
            (int(line.split(":", 1)[1]) for line in head.splitlines() if line.lower().startswith("content-length:")),
            0,
        )
        body = json.loads(await reader.readexactly(length)) if length else {}
        if not head.startswith("POST"):
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{"status":"ok"}')
        else:
            self.requests.append((head, body))
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            await writer.drain()
            try:
                if self.first_token_delay_s:
                    await asyncio.sleep(self.first_token_delay_s)
                delta = {"choices": [{"delta": {"content": self.reply}}]}
                writer.write(f"data: {json.dumps(delta)}\n\n".encode())
                await writer.drain()
                if self.stall_first and len(self.requests) == 1:
                    await asyncio.sleep(1.2)
                else:
                    writer.write(b"data: [DONE]\n\n")
            except (ConnectionError, OSError):
                # The engine timed out or cancelled the turn and closed the stream.
                pass
        try:
            await writer.drain()
        except (ConnectionError, OSError):
            pass
        writer.close()

    @asynccontextmanager
    async def running(self) -> AsyncIterator[MockLlamaServer]:
        server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.base_url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        try:
            yield self
        finally:
            server.close()
            await server.wait_closed()


def _engine(base_url: str, *, llm_kwargs: dict | None = None, **kwargs) -> LFM3VLEngine:
    """LFM3VLEngine against the mock server, with tone audio instead of Kokoro synthesis."""
    engine = LFM3VLEngine(
        LLMConfig(base_url=base_url, autostart=False, **(llm_kwargs or {})), **kwargs
    )

    async def _tone(clause: str) -> bytes:
        return tone_pcm24k(60.0 * len(clause.split()))

    engine._synthesize_clause = _tone  # type: ignore[method-assign]
    return engine


def _image_parts(body: dict) -> list[dict]:
    return [
        part
        for message in body["messages"]
        if isinstance(message["content"], list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]


# ---------------------------------------------------------------------------
# Configuration and streaming text helpers
# ---------------------------------------------------------------------------
def test_local_cache_env_containment() -> None:
    """All ML caches resolve inside <repo_root>/models/ rather than the user profile."""
    cfg = load_config()
    assert isinstance(create_engine(cfg), LFM3VLEngine)
    for var in ("MODELS_DIR", "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"):
        val = Path(os.environ[var]).resolve()
        assert str(val).startswith(str(MODELS_DIR.resolve())), f"{var}={val} escaped {MODELS_DIR}"


def test_clause_splitter_punctuation_and_comma_flushing() -> None:
    """The first clause flushes after 3 words; later clauses on punctuation."""
    splitter = ClauseSplitter(min_clause_chars=4, min_comma_chars=12, max_clause_chars=80, first_clause_words=3)
    emitted: list[str] = []
    for tok in ["Hi ", "there ", "Alex, ", "let's ", "discuss ", "caching ", "today. ", "How ", "do ", "you ", "handle ", "eviction?"]:
        emitted.extend(splitter.push(tok))
    tail = splitter.flush()
    if tail:
        emitted.append(tail)
    assert len(emitted) >= 2
    assert "Hi there Alex," in emitted[0]
    assert emitted[-1].endswith("?")

    # Decimals, clock times and thousands separators stay inside one clause, whatever the token
    # boundaries, while a sentence that ends on a number still splits there.
    splitter = ClauseSplitter(min_clause_chars=4, min_comma_chars=12, max_clause_chars=80)
    emitted = []
    for tok in ["That takes 2", ".", "5 hours, so about 1,", "000 miles by 5:", "30 pm. It left at 3.", " Fine."]:
        emitted.extend(splitter.push(tok))
    assert emitted == ["That takes 2.5 hours,", "so about 1,000 miles by 5:30 pm.", "It left at 3.", "Fine."]
    assert splitter.flush() is None


def test_bracket_filter_drops_markers_across_token_splits() -> None:
    """Echoed context markers are never spoken; an unclosed long bracket is released as text."""
    flt = StreamingBracketFilter(max_span=40)
    out = "".join(flt.push(t) for t in ["Sure", " [interrup", "ted by user]", " go on."]) + flt.flush()
    assert " ".join(out.split()) == "Sure go on."
    long_open = "[" + "x" * 50
    assert flt.push(long_open) + flt.flush() == long_open
    # Stage directions and leaked template tags are dropped too.
    tokens = ["Thanks!", " (Waiting for", " the user's response)", "</th", "ink> Go", " ahead."]
    out = "".join(flt.push(t) for t in tokens) + flt.flush()
    assert " ".join(out.split()) == "Thanks! Go ahead."


def test_hq_resampling_to_24k() -> None:
    sine_22k = (np.sin(np.linspace(0, 40 * np.pi, 2205)) * 12000).astype("<i2").tobytes()
    out_24k = prepare_utterance_pcm24k(resample_pcm16_hq(sine_22k, 22050, 24000))
    assert len(out_24k) == 2400 * 2


def test_explicit_visual_query_classifier_broadened() -> None:
    positives = [
        "What's this on my desk?",
        "How many fingers am I holding up?",
        "Read this note",
        "Look at my mug",
        "Can you see my hat?",
        "I'm waving at you",
        "Tell me what's written on the paper",
        "What is on my wall?",
        "Is there anything in my hand?",
        "Count my thumbs",
    ]
    negatives = [
        "",
        "What is Redis?",
        "How do hash maps work?",
        "Right now I'm building a voice agent",
        "I like distributed systems and caching",
    ]
    for text in positives:
        assert is_explicit_visual_query(text) is True, text
    for text in negatives:
        assert is_explicit_visual_query(text) is False, text


@pytest.mark.asyncio
async def test_question_aware_openers_and_grammar() -> None:
    cfg = load_config()
    assert cfg.context.question_openers == ["Let's see.", "Sure.", "Okay."]

    assert LFM3VLEngine._is_user_question("What is Redis?") is True
    assert LFM3VLEngine._is_user_question("How does it work") is True
    assert LFM3VLEngine._is_user_question("Can you explain that") is True
    assert LFM3VLEngine._is_user_question("I built a cache.") is False
    assert LFM3VLEngine._is_user_question("") is False

    fallback = LFM3VLEngine(LLMConfig(autostart=False), reply_openers=["Got it.", "I see."])
    assert fallback.question_openers == ["Got it.", "I see."]
    await fallback.close()

    async with MockLlamaServer("It is an in-memory store.").running() as mock:
        engine = _engine(
            mock.base_url,
            reply_openers=["Got it.", "I see."],
            question_openers=["Let's see.", "Sure."],
        )
        history = [{"role": "assistant", "content": "Let's see. It is fast."}]
        assert engine._next_opener(history, "What is Redis?") == "Sure."
        assert engine._next_opener([], "I built a cache.") == "Got it."
        assert engine._next_opener([], "What is Redis?") == "Sure."

        # stream_response forces a question-pool opener and grammar for a question turn.
        req = InferenceRequest(
            epoch=81,
            user_transcript="What is Redis?",
            metadata={"visual_changed": False, "turn_index": 1},
        )
        _ = [c async for c in engine.stream_response(req)]
        grammar = mock.requests[-1][1]["grammar"]
        assert any(grammar.startswith(f"root ::= {json.dumps(o)} ") for o in engine.question_openers)
        assert not any(grammar.startswith(f"root ::= {json.dumps(o)} ") for o in engine.reply_openers)

        # A non-question turn uses the reply-opener pool instead.
        req2 = InferenceRequest(
            epoch=82,
            user_transcript="I built a cache.",
            metadata={"visual_changed": False, "turn_index": 2},
        )
        _ = [c async for c in engine.stream_response(req2)]
        grammar2 = mock.requests[-1][1]["grammar"]
        assert any(grammar2.startswith(f"root ::= {json.dumps(o)} ") for o in engine.reply_openers)
        assert not any(
            grammar2.startswith(f"root ::= {json.dumps(o)} ") for o in engine.question_openers
        )
        await engine.close()


# ---------------------------------------------------------------------------
# LFM3-VL engine against a mock llama-server
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_lfm3_vl_prompt_cache_contract_and_opener_grammar() -> None:
    """Requests carry cache_prompt, keep the system prompt byte-identical across turns, put
    live perception in the last user message, and record per-stage timings."""
    async with MockLlamaServer().running() as mock:
        engine = _engine(mock.base_url)
        await engine.warmup()
        assert engine.server_ready is True

        for epoch, face in ((41, "gaze=center"), (42, "gaze=left, mouth=open")):
            req = InferenceRequest(
                epoch=epoch,
                user_transcript="I built a cache.",
                face_state_summary=face,
                system_prompt="You are Alex.",
                metadata={"visual_changed": False, "turn_index": 1},
            )
            chunks = [c async for c in engine.stream_response(req)]
            assert any(c.pcm24k_bytes for c in chunks) and chunks[-1].is_final

        (_, body0), (_, body1) = mock.requests
        assert body0["cache_prompt"] is True and body1["cache_prompt"] is True
        assert body0["messages"][0] == body1["messages"][0] == {"role": "system", "content": "You are Alex."}
        assert "gaze=left" in body1["messages"][-1]["content"]
        assert "grammar" not in body1
        timings = engine.turn_timings[42]
        assert 0 < timings["llm_first_token_ms"] <= timings["first_clause_ms"] <= timings["first_audio_ms"]
        await engine.close()

    # With reply openers the reply must start with one of them, never the previous turn's
    openers = LFM3VLEngine(LLMConfig(autostart=False), reply_openers=["Got it.", "I see."])
    body = openers._build_body(
        [
            {"role": "system", "content": "You are Alex."},
            {"role": "assistant", "content": "Got it. Tell me more."},
            {"role": "user", "content": "Sure."},
        ],
        60,
    )
    assert 'opener ::= "I see."' in body["grammar"]
    assert "Got it." not in body["grammar"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}

    # Thinking: the turn's level maps to a reasoning budget added on top of the reply cap,
    # and the opener grammar (which would also constrain the <think> block) is dropped.
    budget = openers.thinking_budget(InferenceRequest(epoch=1, metadata={"thinking_level": "low"}))
    assert budget == LLMConfig().thinking_budgets["low"] > 0
    thinking = openers._build_body([{"role": "user", "content": "Why?"}], 60, thinking_budget=budget)
    assert thinking["chat_template_kwargs"] == {"enable_thinking": True}
    assert thinking["thinking_budget_tokens"] == budget
    assert thinking["max_tokens"] == 60 + budget
    assert "grammar" not in thinking
    assert "stop" not in thinking
    assert openers.thinking_budget(InferenceRequest(epoch=2, metadata={"thinking_level": "bogus"})) == 0
    await openers.close()


@pytest.mark.asyncio
async def test_lfm3_vl_visual_gating_and_keyframe_downscale() -> None:
    """One keyframe (<= image_max_dim) is attached on turn 0, after a scene change, or for an
    explicit visual question; steady-scene turns send text only."""
    ok, enc = cv2.imencode(".jpg", np.zeros((480, 480, 3), dtype=np.uint8))
    assert ok
    frame = enc.tobytes()

    async with MockLlamaServer("Great, tell me more.").running() as mock:
        engine = _engine(mock.base_url)
        cases = [
            ("Hi Alex, I built distributed services.", {"visual_changed": True, "turn_index": 0}, 1),
            ("We used Kafka and Redis.", {"visual_changed": False, "turn_index": 1}, 0),
            ("What am I holding in my hand?", {"visual_changed": False, "turn_index": 2}, 1),
        ]
        for epoch, (text, meta, expected_images) in enumerate(cases, start=31):
            req = InferenceRequest(epoch=epoch, user_transcript=text, keyframes_jpeg=[frame, frame], metadata=meta)
            _ = [c async for c in engine.stream_response(req)]
            images = _image_parts(mock.requests[-1][1])
            assert len(images) == expected_images, text
            assert req.metadata["image_attached"] is bool(expected_images)

        url = _image_parts(mock.requests[0][1])[0]["image_url"]["url"]
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        assert max(decoded.shape[:2]) <= engine.llm.image_max_dim
        await engine.close()


@pytest.mark.asyncio
async def test_lfm3_vl_downscales_keyframe_off_event_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    ok, enc = cv2.imencode(".jpg", np.zeros((480, 480, 3), dtype=np.uint8))
    assert ok
    frame = enc.tobytes()
    calls: list[dict] = []
    original = lfm3_vl_module.downscale_keyframe_jpeg

    def _tracked(jpeg_bytes: bytes, *, max_dim: int = 320, quality: int = 78) -> bytes:
        calls.append({"thread": threading.get_ident(), "max_dim": max_dim})
        return original(jpeg_bytes, max_dim=max_dim, quality=quality)

    monkeypatch.setattr(lfm3_vl_module, "downscale_keyframe_jpeg", _tracked)
    main_thread = threading.get_ident()

    async with MockLlamaServer("You are holding a cup.").running() as mock:
        engine = _engine(mock.base_url, llm_kwargs={"image_max_dim": 224})
        req = InferenceRequest(
            epoch=91,
            user_transcript="What am I holding in my hand?",
            keyframes_jpeg=[frame],
            metadata={"visual_changed": False, "turn_index": 1},
        )
        _ = [c async for c in engine.stream_response(req)]
        assert len(calls) == 1
        assert calls[0]["thread"] != main_thread
        assert calls[0]["max_dim"] == 224
        assert len(_image_parts(mock.requests[-1][1])) == 1
        assert req.metadata["image_attached"] is True
        await engine.close()


@pytest.mark.asyncio
async def test_lfm3_vl_mid_stream_cancel_and_recovery() -> None:
    """cancel(epoch) ends a stalled SSE stream in <25 ms without loop errors; the next turn works."""
    loop = asyncio.get_running_loop()
    orig_handler = loop.get_exception_handler()
    loop_errors: list[dict] = []
    loop.set_exception_handler(lambda _loop, ctx: loop_errors.append(ctx))
    try:
        async with MockLlamaServer("Great answer! Tell me more.", stall_first=True).running() as mock:
            engine = _engine(mock.base_url)
            got: list = []
            t_cancel = 0.0
            async for chunk in engine.stream_response(InferenceRequest(epoch=61, user_transcript="Hello Alex.")):
                got.append(chunk)
                t_cancel = time.perf_counter()
                await engine.cancel(61)
            assert got
            assert (time.perf_counter() - t_cancel) * 1000.0 < 25.0

            again = [c async for c in engine.stream_response(InferenceRequest(epoch=62, user_transcript="Carry on."))]
            assert any(c.pcm24k_bytes for c in again) and again[-1].is_final
            await engine.close()
        await asyncio.sleep(0.05)
        assert not loop_errors, f"Unexpected loop exceptions: {loop_errors}"
    finally:
        loop.set_exception_handler(orig_handler)


@pytest.mark.asyncio
async def test_lfm3_vl_first_token_stall_speaks_recovery_line_and_flags_fault() -> None:
    """A first token that never arrives within first_token_timeout_s marks the server faulted
    and speaks the configured recovery line instead of leaving the turn silent."""
    recovery = "Sorry, could you repeat that?"
    async with MockLlamaServer("unused", first_token_delay_s=0.6).running() as mock:
        engine = _engine(
            mock.base_url,
            llm_kwargs={
                "first_token_timeout_s": 0.2,
                "stall_timeout_s": 0.2,
                "recovery_line": recovery,
            },
        )
        chunks = [
            c
            async for c in engine.stream_response(
                InferenceRequest(epoch=71, user_transcript="Did you catch that?")
            )
        ]
        assert chunks[-1].is_final
        spoken = " ".join("".join(c.text_delta for c in chunks).split())
        assert "could you repeat that" in spoken
        assert "unused" not in spoken
        # The watchdog restart is scheduled; wait for it before asserting the fault marker.
        assert engine._recovery_task is not None
        await engine._recovery_task
        assert engine._server_fault is True
        await engine.close()


@pytest.mark.asyncio
async def test_lfm3_vl_spoken_clauses_strip_list_and_markdown_markers() -> None:
    """A list/markdown reply is cleaned before TTS: the synthesized clauses and the transcript
    carry the words but no "1." markers or asterisks."""
    synthesized: list[str] = []

    async def _record(clause: str) -> bytes:
        synthesized.append(clause)
        return tone_pcm24k(60.0 * len(clause.split()))

    async with MockLlamaServer("1. Use a cache.\n2. **Measure** first.").running() as mock:
        engine = _engine(mock.base_url)
        engine._synthesize_clause = _record  # type: ignore[method-assign]
        chunks = [
            c
            async for c in engine.stream_response(
                InferenceRequest(epoch=81, user_transcript="How do I speed up the first reply?")
            )
        ]
        await engine.close()

    assert chunks[-1].is_final
    assert synthesized
    assert all("*" not in clause and "#" not in clause for clause in synthesized)
    assert all(not clause.startswith(("1.", "2.")) for clause in synthesized)
    assert " ".join(" ".join(synthesized).split()) == "Use a cache. Measure first."
    assert " ".join("".join(c.text_delta for c in chunks).split()) == "Use a cache. Measure first."
    assert clean_spoken_text("]") == ""
    assert clean_spoken_text("... ") == ""


@pytest.mark.asyncio
async def test_lfm3_vl_prime_visual_is_a_prefix_of_the_next_turn() -> None:
    """prime_visual sends system + history + image, exactly the prefix the next turn sends, so
    llama-server can reuse the prefilled image tokens (the image position stays stable)."""
    ok, encoded = cv2.imencode(".jpg", np.full((480, 480, 3), 128, dtype=np.uint8))
    assert ok
    frame = encoded.tobytes()

    async with MockLlamaServer("Got it. Go on.").running() as mock:
        engine = _engine(mock.base_url, system_prompt="You are Alex.")
        first = InferenceRequest(
            epoch=91,
            user_transcript="Hello Alex.",
            system_prompt="You are Alex.",
            metadata={"visual_changed": False, "turn_index": 0},
        )
        first_chunks = [c async for c in engine.stream_response(first)]
        assert first_chunks[-1].is_final

        # The next turn's history is what the engine stored this turn (the session does the same).
        first_user_text = mock.requests[0][1]["messages"][-1]["content"]
        first_reply = "".join(c.text_delta for c in first_chunks)
        history = [
            {"role": "user", "content": first_user_text},
            {"role": "assistant", "content": first_reply},
        ]

        await engine.prime_visual(frame)
        assert engine._prime_task is not None
        await engine._prime_task

        prime_body = mock.requests[1][1]
        prime_messages = prime_body["messages"]
        assert prime_messages[0] == {"role": "system", "content": "You are Alex."}
        assert prime_messages[1:3] == history
        assert len(_image_parts(prime_body)) == 1

        second = InferenceRequest(
            epoch=92,
            user_transcript="What am I holding?",
            conversation_history=history,
            system_prompt="You are Alex.",
            keyframes_jpeg=[frame],
            metadata={"visual_changed": True, "turn_index": 1},
        )
        second_chunks = [c async for c in engine.stream_response(second)]
        assert second_chunks[-1].is_final
        await engine.close()

    turn_body = mock.requests[2][1]
    turn_messages = turn_body["messages"]
    assert len(turn_messages) == len(prime_messages) + 1
    assert turn_messages[: len(prime_messages)] == prime_messages
    assert turn_messages[-1] == {"role": "user", "content": "What am I holding?"}
    assert len(_image_parts(turn_body)) == 1
    assert second.metadata["image_attached"] is True


# ---------------------------------------------------------------------------
# GPU models
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_kokoro_gpu_greeting_streams_24k_audio() -> None:
    """Kokoro (am_michael) loads on CUDA and streams the greeting clause by clause."""
    cfg = load_config()
    if not (REPO_ROOT / cfg.tts.model_path).is_file():
        pytest.skip("Kokoro TTS weights not downloaded")
    engine = LFM3VLEngine(LLMConfig(autostart=False), cfg.tts)
    chunks = [c async for c in engine.synthesize_greeting("Hi there! I'm Alex.", epoch=12)]
    assert engine.kokoro.active_provider == "CUDAExecutionProvider"
    assert len(chunks) >= 2 and chunks[-1].is_final
    pcm = np.frombuffer(b"".join(c.pcm24k_bytes for c in chunks), dtype="<i2")
    assert pcm.size >= 4800 and np.max(np.abs(pcm)) > 200
    await engine.close()


def test_downloaded_models_load_cleanly_from_local_models_dir() -> None:
    """Every provisioned model under models/ loads, and the ONNX ones run on CUDA."""
    vad_sess = create_gpu_session(MODELS_DIR / "vad" / "silero_vad.onnx")
    assert vad_sess.get_providers()[0] == "CUDAExecutionProvider"
    out = vad_sess.run(
        None,
        {
            "input": np.zeros((1, 512), dtype=np.float32),
            "state": np.zeros((2, 1, 128), dtype=np.float32),
            "sr": np.array(16000, dtype=np.int64),
        },
    )
    assert 0.0 <= float(np.asarray(out[0]).reshape(-1)[0]) <= 1.0

    face_path = MODELS_DIR / "vision" / "face_landmarker.task"
    assert face_path.is_file() and zipfile.is_zipfile(face_path)

    spk_sess = create_gpu_session(MODELS_DIR / "speaker" / "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx")
    assert spk_sess.run(None, {"x": np.zeros((1, 120, 80), dtype=np.float32)})[0].shape == (1, 192)

    # Smart Turn v3.2 GPU export: fixed (1, 80, 800) Whisper log-mel input
    turn_sess = create_gpu_session(MODELS_DIR / "turn" / "smart_turn_v3_gpu.onnx")
    prob = turn_sess.run(None, {"input_features": np.zeros((1, 80, 800), dtype=np.float32)})[0]
    assert 0.0 <= float(prob.reshape(-1)[0]) <= 1.0

    assert (MODELS_DIR / "tts" / "kokoro-v1.0.onnx").is_file()
    assert (MODELS_DIR / "tts" / "voices-v1.0.bin").is_file()

    pk_dir = MODELS_DIR / "asr" / "parakeet-tdt-0.6b-v2-onnx"
    for name in ("vocab.txt", "nemo128.onnx", "encoder-model.onnx", "encoder-model.onnx.data", "decoder_joint-model.onnx"):
        assert (pk_dir / name).is_file(), name

    cfg = load_config()
    assert (REPO_ROOT / cfg.llm.model_path).is_file() and (REPO_ROOT / cfg.llm.mmproj_path).is_file()


def test_parakeet_tdt_gpu_asr_partial_finalize_and_reset() -> None:
    """Parakeet partials are non-destructive; finalize returns the punctuated utterance and clears."""
    para_dir = MODELS_DIR / "asr" / "parakeet-tdt-0.6b-v2-onnx"
    if not (para_dir / "config.json").is_file():
        pytest.skip("Parakeet TDT ONNX model not present")
    asr = StreamingASREngine(para_dir)
    assert asr.backend.startswith("parakeet_tdt_0.6b_v2_")

    ext_clip = REPO_ROOT / "benchmarks" / "fixtures" / "youtube_test.mp4"
    if ext_clip.is_file():
        container = av.open(str(ext_clip))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        parts = [rf.to_ndarray().reshape(-1) for f in container.decode(audio=0) for rf in resampler.resample(f)]
        container.close()
        pcm16 = np.concatenate(parts).astype(np.int16)[: 16000 * 10]
        expected_word = "interview"
        expected_ms = 10_000.0
    else:
        from backend.inference.base import KokoroONNXSynthesizer

        cfg = load_config()
        if not (REPO_ROOT / cfg.tts.model_path).is_file():
            pytest.skip("Neither external test clip nor Kokoro TTS model is present")
        tts = KokoroONNXSynthesizer(cfg.tts.model_path, cfg.tts.voices_path, voice=cfg.tts.voice)
        assert tts.load()
        pcm24 = tts.synthesize_pcm24k("Welcome to the technical interview today.", voice=cfg.tts.voice)
        pcm16 = np.frombuffer(resample_pcm16_hq(pcm24, 24000, 16000), dtype="<i2").copy()
        expected_word = "interview"
        expected_ms = len(pcm16) * 1000.0 / 16000.0

    for i in range(0, len(pcm16), 512):
        asr.accept_pcm16(pcm16[i : i + 512].tobytes())
    partial = asr.transcribe()
    assert asr.buffered_ms == pytest.approx(expected_ms)
    text = asr.finalize()
    assert text == partial
    assert expected_word in text.lower()
    assert any(p in text for p in (".", ","))
    assert asr.buffered_ms == 0.0

    asr.accept_pcm16(np.zeros(1600, dtype=np.int16).tobytes())
    asr.reset()
    assert asr.finalize() == ""


def test_parakeet_committed_prefix_limits_final_decode_to_new_speech() -> None:
    """After a committed mid-utterance pause, finalize decodes only the speech after it."""
    from backend.inference.base import KokoroONNXSynthesizer

    para_dir = MODELS_DIR / "asr" / "parakeet-tdt-0.6b-v2-onnx"
    cfg = load_config()
    if not (para_dir / "config.json").is_file() or not (REPO_ROOT / cfg.tts.model_path).is_file():
        pytest.skip("Parakeet or Kokoro model not present")
    tts = KokoroONNXSynthesizer(cfg.tts.model_path, cfg.tts.voices_path, voice=cfg.tts.voice)
    assert tts.load()

    def speech(text: str) -> bytes:
        return resample_pcm16_hq(tts.synthesize_pcm24k(text, voice=cfg.tts.voice), 24000, 16000)

    first, second = speech("The quick brown fox jumps over the lazy dog."), speech("Then it ran into the forest.")
    pause = np.zeros(16000 * 3 // 10, dtype=np.int16).tobytes()

    asr = StreamingASREngine(para_dir)
    asr.accept_pcm16(first + pause)
    prefix, extent = asr.transcribe_extent()
    assert "fox" in prefix.lower() and extent == (len(first) + len(pause)) // 2
    asr.commit_prefix(prefix, extent)
    asr.accept_pcm16(second)

    decoded_lengths: list[int] = []
    real_decode = asr._decode
    asr._decode = lambda audio: decoded_lengths.append(audio.size) or real_decode(audio)
    text = asr.finalize().lower()
    assert "fox" in text and "forest" in text
    assert decoded_lengths == [len(second) // 2]
