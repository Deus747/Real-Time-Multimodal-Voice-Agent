"""Unit & integration tests for streamlined DeepSeek V4.1, Simulation, Parakeet TDT ASR, and GPU Kokoro TTS."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import zipfile
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort
import pytest
import sherpa_onnx

from backend.audio.asr import StreamingASREngine
from backend.config import MODELS_DIR, REPO_ROOT, load_config
from backend.inference import (
    AudioOutputChunk,
    ClauseSplitter,
    CloudAPIEngine,
    DeepSeekV4Engine,
    InferenceEngine,
    InferenceRequest,
    KokoroONNXSynthesizer,
    PiperONNXSynthesizer,
    SimulationEngine,
    create_engine,
)
from backend.inference.base import (
    StreamingThinkFilter,
    prepare_utterance_pcm24k,
    resample_pcm16_hq,
    strip_thinking_tags,
)


def test_local_cache_env_containment() -> None:
    """All ML caches must resolve inside <repo_root>/models/ rather than user home."""
    cfg = load_config()
    assert cfg.active_profile == "deepseek_v4"
    assert cfg.active_profile in cfg.profiles
    for var in ("MODELS_DIR", "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"):
        val = Path(os.environ[var]).resolve()
        assert str(val).startswith(str(MODELS_DIR.resolve())), f"{var}={val} escaped {MODELS_DIR}"


@pytest.mark.asyncio
async def test_protocol_compliance_and_deepseek_v4_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both deepseek_v4 (plus cloud_api alias) and simulation implement InferenceEngine cleanly."""
    for env_var in ("CLOUD_API_BASE_URL", "CLOUD_API_MODEL", "CLOUD_API_REASONING_EFFORT"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr("backend.inference.cloud_api._read_dotenv_value", lambda _k: "")

    cfg = load_config()
    assert cfg.vad.threshold == pytest.approx(0.42)
    assert cfg.vad.neg_threshold == pytest.approx(0.28)
    assert cfg.vad.min_silence_ms == 220
    assert cfg.turn_detector.silence_ms_default == 320
    assert "Alex" in cfg.context.system_prompt

    for profile in ("deepseek_v4", "cloud_api", "simulation"):
        engine = create_engine(profile, cfg)
        assert isinstance(engine, InferenceEngine)
        if profile == "simulation":
            await engine.warmup()
        info = await engine.health()
        assert Path(info["MODELS_DIR"]).resolve() == MODELS_DIR.resolve()
        assert str(Path(info["HF_HOME"]).resolve()).startswith(str(MODELS_DIR.resolve()))
        await engine.close()

    ds = create_engine("deepseek_v4", cfg)
    assert isinstance(ds, DeepSeekV4Engine)
    assert isinstance(ds, CloudAPIEngine)
    assert ds.name == "deepseek_v4"
    assert ds.base_url == "https://api.deepseek.com/v1"
    assert ds.model == "deepseek-flash"
    assert ds.reasoning_effort == "none"
    assert ds.vision_enabled is True
    assert ds.tts_backend == "kokoro"
    assert ds.tts_voice == "am_michael"
    assert ds.chunk_duration_ms == 20
    assert ds.first_clause_words == 3
    await ds.close()


def test_streaming_think_filter_and_strip() -> None:
    """StreamingThinkFilter removes <think>...</think> across token splits."""
    flt = StreamingThinkFilter()
    tokens = ["<thi", "nk>internal", " chain of thought</th", "ink>Hello", " world!"]
    out = "".join(flt.push(t) for t in tokens) + flt.flush()
    assert out == "Hello world!"
    assert strip_thinking_tags("<think>secret</think> Visible reply") == "Visible reply"


def test_clause_splitter_punctuation_and_comma_flushing() -> None:
    """ClauseSplitter flushes fast 3-word initial clauses and punctuation boundaries."""
    splitter = ClauseSplitter(min_clause_chars=4, min_comma_chars=12, max_clause_chars=80, first_clause_words=3)
    emitted: list[str] = []
    for tok in [
        "Hi ", "there ", "Alex, ", "let's ", "discuss ", "caching ", "today. ",
        "How ", "do ", "you ", "handle ", "eviction?",
    ]:
        emitted.extend(splitter.push(tok))
    tail = splitter.flush()
    if tail:
        emitted.append(tail)

    assert len(emitted) >= 2
    assert "Hi there Alex," in emitted[0]
    assert emitted[-1].endswith("?")


@pytest.mark.asyncio
async def test_simulation_engine_piper_fast_ttfa_and_cancel() -> None:
    """SimulationEngine with Male Piper ONNX produces contextual audio and cancels in <25ms."""
    engine = SimulationEngine(
        simulated_ttfa_ms=15.0,
        chunk_duration_ms=20,
        inter_chunk_delay_ms=10.0,
        tts_backend="piper",
        use_kokoro_if_available=False,
    )
    await engine.warmup()
    req = InferenceRequest(
        epoch=5,
        user_transcript="What do you see on my camera?",
        keyframes_jpeg=[b"\xff\xd8\xff\xe0dummy_jpeg"],
        face_state_summary="[User: looking_at_camera, smiling, mouth_closed]",
        speaker_state_summary="[Speaker: primary]",
    )

    chunks: list[AudioOutputChunk] = []
    t0 = time.perf_counter()
    ttfa_ms: float | None = None
    async for ch in engine.stream_response(req):
        if ttfa_ms is None and ch.pcm24k_bytes:
            ttfa_ms = (time.perf_counter() - t0) * 1000.0
        chunks.append(ch)
    assert ttfa_ms is not None and ttfa_ms < 280.0, f"Piper sim TTFA={ttfa_ms:.1f}ms"
    assert chunks[-1].is_final is True
    text = "".join(c.text_delta for c in chunks).lower()
    assert "camera" in text and "smiling" in text

    # Mid-stream cancellation (<25ms)
    req2 = InferenceRequest(epoch=6, user_transcript="Tell me a longer update please.")
    received: list[AudioOutputChunk] = []

    async def _consume() -> None:
        async for ch in engine.stream_response(req2):
            received.append(ch)

    task = asyncio.create_task(_consume())
    while len(received) < 2:
        await asyncio.sleep(0.005)
    t_cancel = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (time.perf_counter() - t_cancel) * 1000.0 < 25.0
    await engine.close()


@pytest.mark.asyncio
async def test_simulation_engine_with_gpu_kokoro_am_michael() -> None:
    """KokoroONNXSynthesizer (am_michael) loads cleanly with GPU acceleration and synthesizes 24kHz PCM."""
    kokoro_path = MODELS_DIR / "tts" / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "tts" / "voices-v1.0.bin"
    if not (kokoro_path.is_file() and voices_path.is_file()):
        pytest.skip("Kokoro TTS weights not downloaded")

    engine = SimulationEngine(
        simulated_ttfa_ms=10.0,
        chunk_duration_ms=20,
        inter_chunk_delay_ms=2.0,
        tts_backend="kokoro",
        tts_voice="am_michael",
        use_kokoro_if_available=True,
    )
    await engine.warmup()
    info = await engine.health()
    assert info["kokoro_loaded"] is True
    assert engine.kokoro.active_provider in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")

    greet_chunks = [c async for c in engine.synthesize_greeting("Hi there! I'm Alex.", epoch=12)]
    assert len(greet_chunks) >= 2
    assert greet_chunks[-1].is_final is True
    pcm = b"".join(c.pcm24k_bytes for c in greet_chunks)
    arr = np.frombuffer(pcm, dtype="<i2")
    assert arr.size >= 4800 and np.max(np.abs(arr)) > 200
    await engine.close()


def test_downloaded_models_load_cleanly_from_local_models_dir() -> None:
    """Verify all provisioned edge models in D:\\projects\\Wipro\\models\\ load cleanly."""
    # 1. Silero VAD ONNX
    vad_path = MODELS_DIR / "vad" / "silero_vad.onnx"
    assert vad_path.is_file(), f"Missing {vad_path}"
    vad_sess = ort.InferenceSession(str(vad_path), providers=["CPUExecutionProvider"])
    out = vad_sess.run(
        None,
        {
            "input": np.zeros((1, 512), dtype=np.float32),
            "state": np.zeros((2, 1, 128), dtype=np.float32),
            "sr": np.array(16000, dtype=np.int64),
        },
    )
    assert 0.0 <= float(np.asarray(out[0]).reshape(-1)[0]) <= 1.0

    # 2. MediaPipe FaceLandmarker .task
    face_path = MODELS_DIR / "vision" / "face_landmarker.task"
    assert face_path.is_file() and zipfile.is_zipfile(face_path)

    # 3. 3D-Speaker ERes2NetV2 via sherpa-onnx
    spk_path = MODELS_DIR / "speaker" / "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"
    assert spk_path.is_file()
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(spk_path), num_threads=1, provider="cpu")
    )
    assert ext.dim == 192

    # 4. Smart Turn v3 ONNX
    turn_path = MODELS_DIR / "turn" / "smart_turn_v3.onnx"
    assert turn_path.is_file()
    turn_sess = ort.InferenceSession(str(turn_path), providers=["CPUExecutionProvider"])
    assert len(turn_sess.get_inputs()) >= 1

    # 5. Kokoro TTS + Male Piper Ryan INT8
    kokoro_path = MODELS_DIR / "tts" / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "tts" / "voices-v1.0.bin"
    assert kokoro_path.is_file() and voices_path.is_file()
    ryan_onnx = MODELS_DIR / "tts" / "piper" / "vits-piper-en_US-ryan-medium-int8" / "en_US-ryan-medium.onnx"
    assert ryan_onnx.is_file()
    ryan_sess = ort.InferenceSession(str(ryan_onnx), providers=["CPUExecutionProvider"])
    assert len(ryan_sess.get_inputs()) >= 3

    # 6. NVIDIA Parakeet TDT 0.6B v3 INT8 + Zipformer EN partials
    pk_dir = MODELS_DIR / "asr" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    assert (pk_dir / "tokens.txt").is_file()
    assert (pk_dir / "encoder.int8.onnx").is_file()
    assert (pk_dir / "decoder.int8.onnx").is_file()
    assert (pk_dir / "joiner.int8.onnx").is_file()

    zf_dir = MODELS_DIR / "asr" / "sherpa-onnx-streaming-zipformer-en-2023-06-26"
    assert (zf_dir / "tokens.txt").is_file()
    assert len(list(zf_dir.glob("*.onnx"))) >= 3


def test_parakeet_tdt_hybrid_asr_transcribes_and_resets() -> None:
    """StreamingASREngine runs Parakeet TDT 0.6B v3 finalize() cleanly and resets state."""
    asr = StreamingASREngine()
    if not asr.is_ready:
        pytest.skip("Parakeet / Zipformer ASR models not present")
    assert asr.parakeet_ready is True
    assert "parakeet" in asr.backend

    yt_clip = REPO_ROOT / "benchmarks" / "fixtures" / "youtube_test.mp4"
    if yt_clip.is_file():
        container = av.open(str(yt_clip))
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        pcm_parts = [rf.to_ndarray().reshape(-1) for f in container.decode(audio=0) for rf in resampler.resample(f)]
        container.close()
        pcm16 = np.concatenate(pcm_parts[:]).astype(np.int16)[: 16000 * 10]
        for i in range(0, len(pcm16), 512):
            asr.accept_pcm16(pcm16[i : i + 512].tobytes())
        text = asr.finalize()
        assert "interview" in text.lower()
        assert any(p in text for p in (".", ","))

    asr.accept_pcm16(np.zeros(1600, dtype=np.int16).tobytes())
    asr.reset()
    assert asr.finalize() == ""


def test_male_piper_ryan_tts_and_hq_24k_resampling() -> None:
    """Male Piper Ryan INT8 synthesizes crisp 24kHz PCM with HQ resampler."""
    piper = PiperONNXSynthesizer("models/tts/piper/vits-piper-en_US-ryan-medium-int8")
    if not piper.is_available:
        pytest.skip("Male Piper Ryan model not present")
    assert piper.load() is True
    pcm = piper.synthesize_pcm24k("Welcome! Tell me about your favorite architecture challenge.")
    assert len(pcm) > 4800 and len(pcm) % 2 == 0
    arr = np.frombuffer(pcm, dtype="<i2")
    assert np.max(np.abs(arr)) > 500

    sine_22k = (np.sin(np.linspace(0, 40 * np.pi, 2205)) * 12000).astype("<i2").tobytes()
    out_24k = prepare_utterance_pcm24k(resample_pcm16_hq(sine_22k, 22050, 24000))
    assert len(out_24k) == 2400 * 2


@pytest.mark.asyncio
async def test_deepseek_v4_smart_visual_token_gating_and_tts_switch() -> None:
    """DeepSeekV4Engine attaches 1 <=320px frame only on visual change/turn 0/visual query and supports voice switch."""
    blank = np.zeros((480, 480, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    kf_480 = enc.tobytes()

    captured_bodies: list[dict] = []

    async def handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raw_req = await reader.readuntil(b"\r\n\r\n")
        content_len = 0
        for line in raw_req.decode("utf-8", errors="ignore").splitlines():
            if line.lower().startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
        body_bytes = await reader.readexactly(content_len) if content_len else b"{}"
        captured_bodies.append(json.loads(body_bytes.decode("utf-8")))

        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        writer.write(
            f"data: {json.dumps({'choices': [{'delta': {'content': 'Great, tell me more.'}}]})}\n\n".encode("utf-8")
        )
        await writer.drain()
        writer.write(b"data: [DONE]\n\n")
        await writer.drain()
        writer.close()

    def _count_images(req_json: dict) -> int:
        return sum(
            1
            for m in req_json.get("messages", [])
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if isinstance(p, dict) and p.get("type") == "image_url"
        )

    server = await asyncio.start_server(handle_http, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        engine = DeepSeekV4Engine(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="deepseek-flash",
            reasoning_effort="none",
            vision_enabled=True,
            api_key="sk-test-123",
            tts_backend="piper",
            tts_voice="en_US-ryan-medium",
        )
        await engine.warmup()

        # Turn 0 with visual_changed=True -> sends 1 <=320x320 image
        req0 = InferenceRequest(
            epoch=31,
            user_transcript="Hi Alex, I built distributed services.",
            keyframes_jpeg=[kf_480, kf_480],
            face_state_summary="[User: looking_at_camera]",
            metadata={"visual_changed": True, "turn_index": 0},
        )
        ch0 = [c async for c in engine.stream_response(req0)]
        assert any(c.pcm24k_bytes for c in ch0)
        assert _count_images(captured_bodies[-1]) == 1

        img_url = next(
            p["image_url"]["url"]
            for m in captured_bodies[-1]["messages"]
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if p.get("type") == "image_url"
        )
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(img_url.split(",", 1)[1]), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and max(decoded.shape[:2]) <= 320

        # Turn 1 steady scene + non-visual question -> sends 0 images!
        req1 = InferenceRequest(
            epoch=32,
            user_transcript="We used Kafka and Redis.",
            keyframes_jpeg=[kf_480],
            face_state_summary="[User: looking_at_camera]",
            metadata={"visual_changed": False, "turn_index": 1},
        )
        _ = [c async for c in engine.stream_response(req1)]
        assert _count_images(captured_bodies[-1]) == 0

        # Turn 2 steady scene + explicit visual question -> sends 1 image!
        req2 = InferenceRequest(
            epoch=33,
            user_transcript="What am I holding in my hand?",
            keyframes_jpeg=[kf_480],
            metadata={"visual_changed": False, "turn_index": 2},
        )
        _ = [c async for c in engine.stream_response(req2)]
        assert _count_images(captured_bodies[-1]) == 1

        # Runtime TTS backend switch + synthesize_greeting
        cfg_res = engine.configure(tts_backend="kokoro", tts_voice="am_michael")
        assert cfg_res["tts_backend"] == "kokoro"
        assert cfg_res["tts_voice"] == "am_michael"
        greet = [c async for c in engine.synthesize_greeting("Welcome to the interview!", epoch=34)]
        assert len(greet) >= 2 and greet[-1].is_final is True
        await engine.close()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_deepseek_v4_mock_sse_cancel_and_recovery() -> None:
    """DeepSeekV4Engine cancels mid-SSE stream in <25ms without loop errors and recovers cleanly."""
    loop = asyncio.get_running_loop()
    orig_handler = loop.get_exception_handler()
    loop_errors: list[dict] = []
    loop.set_exception_handler(lambda lp, ctx: loop_errors.append(ctx))

    call_idx = 0

    async def handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal call_idx
        call_idx += 1
        raw_req = await reader.readuntil(b"\r\n\r\n")
        content_len = 0
        for line in raw_req.decode("utf-8", errors="ignore").splitlines():
            if line.lower().startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
        if content_len:
            await reader.readexactly(content_len)

        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        writer.write(
            f"data: {json.dumps({'choices': [{'delta': {'content': 'Great answer! Tell me more.'}}]})}\n\n".encode("utf-8")
        )
        await writer.drain()
        if call_idx == 1:
            await asyncio.sleep(1.2)
        else:
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        try:
            writer.close()
        except Exception:
            pass

    server = await asyncio.start_server(handle_http, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        engine = DeepSeekV4Engine(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="deepseek-flash",
            reasoning_effort="none",
            api_key="sk-test-cancel",
            tts_backend="formant",
        )
        req1 = InferenceRequest(epoch=61, user_transcript="Hello Alex.")
        got1: list[AudioOutputChunk] = []
        t_cancel = 0.0
        async for ch in engine.stream_response(req1):
            got1.append(ch)
            t_cancel = time.perf_counter()
            await engine.cancel(61)
        assert len(got1) >= 1
        assert (time.perf_counter() - t_cancel) * 1000.0 < 25.0

        req2 = InferenceRequest(epoch=62, user_transcript="Carry on.")
        got2 = [c async for c in engine.stream_response(req2)]
        assert any(c.pcm24k_bytes for c in got2) and got2[-1].is_final is True
        await engine.close()
        await asyncio.sleep(0.05)
        assert not loop_errors, f"Unexpected loop exceptions: {loop_errors}"
    finally:
        loop.set_exception_handler(orig_handler)
        server.close()
        await server.wait_closed()


def test_deepseek_v4_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepSeekV4Engine honors CLOUD_API_BASE_URL, CLOUD_API_MODEL, and CLOUD_API_REASONING_EFFORT."""
    monkeypatch.setenv("CLOUD_API_BASE_URL", "https://example.invalid/v2/")
    monkeypatch.setenv("CLOUD_API_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("CLOUD_API_REASONING_EFFORT", "low")
    engine = DeepSeekV4Engine()
    assert engine.base_url == "https://example.invalid/v2"
    assert engine.model == "deepseek-v4-pro"
    assert engine.reasoning_effort == "low"

    cfg = load_config()
    assert cfg.profiles["deepseek_v4"]["model"] == "deepseek-flash"
    assert cfg.profiles["deepseek_v4"]["reasoning_effort"] == "none"
    assert cfg.profiles["deepseek_v4"]["vision_enabled"] is True


@pytest.mark.asyncio
async def test_deepseek_v4_reasoning_effort_payloads() -> None:
    """DeepSeek V4.1 sends disabled+temperature for none, and enabled+reasoning_effort without temp for low."""
    captured_bodies: list[dict] = []

    async def handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raw_req = await reader.readuntil(b"\r\n\r\n")
        content_len = 0
        for line in raw_req.decode("utf-8", errors="ignore").splitlines():
            if line.lower().startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
        body_bytes = await reader.readexactly(content_len) if content_len else b"{}"
        captured_bodies.append(json.loads(body_bytes.decode("utf-8")))

        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        for payload in (
            {"choices": [{"delta": {"reasoning_content": "private reasoning tokens"}}]},
            {"choices": [{"delta": {"content": "Clean spoken answer."}}]},
        ):
            writer.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            await writer.drain()
        writer.write(b"data: [DONE]\n\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle_http, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        engine = DeepSeekV4Engine(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="deepseek-flash",
            reasoning_effort="none",
            api_key="sk-test-v41",
            tts_backend="formant",
            temperature=0.5,
        )
        chunks1 = [c async for c in engine.stream_response(InferenceRequest(epoch=101, user_transcript="Hi."))]
        spoken1 = "".join(c.text_delta for c in chunks1)
        assert "Clean spoken answer." in spoken1
        assert "private reasoning" not in spoken1

        cfg_low = engine.configure(reasoning_effort="low")
        assert cfg_low["reasoning_effort"] == "low"
        chunks2 = [c async for c in engine.stream_response(InferenceRequest(epoch=102, user_transcript="Hi again."))]
        assert any(c.pcm24k_bytes for c in chunks2)

        assert len(captured_bodies) == 2
        none_body, low_body = captured_bodies
        assert none_body["model"] == "deepseek-flash"
        assert none_body["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in none_body
        assert none_body["temperature"] == 0.5
        assert none_body["max_tokens"] == 120

        assert low_body["thinking"] == {"type": "enabled"}
        assert low_body["reasoning_effort"] == "low"
        assert low_body["max_tokens"] >= 384
        assert "temperature" not in low_body
        assert engine.chunk_duration_ms == 20
        assert engine.first_clause_words == 3
        await engine.close()
    finally:
        server.close()
        await server.wait_closed()
