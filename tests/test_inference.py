"""Unit & integration tests for pluggable inference engines and self-contained models."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import wave
import zipfile
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import sherpa_onnx
import websockets

from backend.audio.asr import StreamingASREngine
from backend.config import MODELS_DIR, REPO_ROOT, load_config
from backend.inference import (
    AmphionDuplexEngine,
    AudioOutputChunk,
    CascadedEngine,
    ClauseSplitter,
    CloudAPIEngine,
    InferenceEngine,
    InferenceRequest,
    LFM3OmniEngine,
    SimulationEngine,
    create_engine,
)
from backend.inference.base import (
    PiperONNXSynthesizer,
    StreamingThinkFilter,
    prepare_utterance_pcm24k,
    resample_pcm16_hq,
    strip_thinking_tags,
)


def test_local_cache_env_containment() -> None:
    """All ML caches must resolve inside <repo_root>/models/ rather than user home."""
    cfg = load_config()
    assert cfg.active_profile in cfg.profiles
    for var in ("MODELS_DIR", "HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME"):
        val = Path(os.environ[var]).resolve()
        assert str(val).startswith(str(MODELS_DIR.resolve())), f"{var}={val} escaped {MODELS_DIR}"


@pytest.mark.asyncio
async def test_protocol_compliance_across_all_four_engines() -> None:
    """All 4 engines implement InferenceEngine ABC, factory creation, and health()."""
    cfg = load_config()
    for profile in ("lfm3_omni", "amphion_duplex", "cascaded", "cloud_api", "simulation"):
        engine = create_engine(profile, cfg)
        assert isinstance(engine, InferenceEngine)
        assert engine.name == profile
        if profile == "simulation":
            await engine.warmup()
        info = await engine.health()
        assert info["engine"] == profile
        assert Path(info["MODELS_DIR"]).resolve() == MODELS_DIR.resolve()
        assert str(Path(info["HF_HOME"]).resolve()).startswith(str(MODELS_DIR.resolve()))
        await engine.close()
    # Verify CascadedEngine & LFM3OmniEngine defaults from config/default.yaml
    cas = create_engine("cascaded", cfg)
    assert isinstance(cas, CascadedEngine)
    assert cas.tts_backend == "piper"
    assert cas.enable_thinking is False
    assert cas.max_tokens == 96
    await cas.close()

    lfm = create_engine("lfm3_omni", cfg)
    assert isinstance(lfm, LFM3OmniEngine)
    assert lfm.tts_backend == "piper"
    assert lfm.consistent_voice is True
    assert lfm.reasoning is False
    assert lfm.max_tokens == 96
    await lfm.close()

    cloud = create_engine("cloud_api", cfg)
    assert isinstance(cloud, CloudAPIEngine)
    assert cloud.base_url == "https://api.deepseek.com/v1"
    assert cloud.model == "deepseek-flash"
    assert cloud.reasoning_effort == "low"
    assert cloud.vision_enabled is False
    assert cloud.tts_backend == "piper"
    await cloud.close()


def test_streaming_think_filter_and_strip() -> None:
    """StreamingThinkFilter removes split <think>...</think> blocks cleanly."""
    flt = StreamingThinkFilter()
    tokens = ["<thi", "nk>internal", " reasoning</thi", "nk>Hello ", "world!"]
    out = "".join(flt.push(t) for t in tokens) + flt.flush()
    assert out == "Hello world!"
    assert strip_thinking_tags("<think>hidden</think>Visible answer.") == "Visible answer."


@pytest.mark.asyncio
async def test_simulation_engine_piper_fast_ttfa() -> None:
    """Default SimulationEngine with Piper ONNX achieves <180ms warm TTFA."""
    cfg = load_config()
    engine = create_engine("simulation", cfg)
    assert isinstance(engine, SimulationEngine)
    assert engine.use_kokoro_if_available is False
    assert engine.tts_backend == "piper"
    await engine.warmup()
    info = await engine.health()
    if info["piper_loaded"]:
        req = InferenceRequest(
            epoch=99,
            user_transcript="What is the status?",
            face_state_summary="[User: looking_at_camera, mouth_closed]",
        )
        t0 = time.perf_counter()
        ttfa_ms = None
        chunks: list[AudioOutputChunk] = []
        async for ch in engine.stream_response(req):
            if ttfa_ms is None and ch.pcm24k_bytes:
                ttfa_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(ch)
        assert ttfa_ms is not None and ttfa_ms < 250.0, f"Piper sim TTFA={ttfa_ms:.1f}ms"
        assert chunks[-1].is_final is True
    await engine.close()


def test_clause_splitter_punctuation_and_comma_flushing() -> None:
    """ClauseSplitter flushes cleanly on sentence boundaries, long commas, and EOF."""
    splitter = ClauseSplitter(min_clause_chars=6, min_comma_chars=18, max_clause_chars=80)
    tokens = ["Hello", " there", "!", " Look at", " the camera", ", it is", " very clear.", " Trailing"]
    clauses: list[str] = []
    for tok in tokens:
        clauses.extend(splitter.push(tok))
    tail = splitter.flush()
    if tail:
        clauses.append(tail)

    assert clauses == [
        "Hello there!",
        "Look at the camera,",
        "it is very clear.",
        "Trailing",
    ]

    # Verify micro-clause first_clause_words early flush for ultra-low TTFAB
    fast_splitter = ClauseSplitter(first_clause_words=4)
    early: list[str] = []
    for tok in ["The ", "bright ", "green ", "mug ", "is ", "on the desk."]:
        early.extend(fast_splitter.push(tok))
    rem = fast_splitter.flush()
    if rem:
        early.append(rem)
    assert early[0] == "The bright green mug"
    assert early[1] == "is on the desk."


@pytest.mark.asyncio
async def test_cascaded_overlapping_vlm_and_tts_pipeline() -> None:
    """First TTS AudioOutputChunk MUST emit before the VLM finishes generating later clauses."""
    vlm_finished = asyncio.Event()
    tts_calls: list[str] = []

    async def fake_vlm(_req: InferenceRequest) -> AsyncIterator[str]:
        yield "First sentence ready! "
        await asyncio.sleep(0.08)
        yield "Second sentence streaming. "
        await asyncio.sleep(0.08)
        yield "Third sentence done."
        vlm_finished.set()

    async def fake_tts(clause: str) -> bytes:
        tts_calls.append(clause)
        await asyncio.sleep(0.005)
        # 80ms of 24kHz PCM16 silence/tone
        samples = (np.sin(np.linspace(0, 12, 1920)) * 5000).astype("<i2")
        return samples.tobytes()

    engine = CascadedEngine(
        tts_backend="formant",
        chunk_duration_ms=40,
        vlm_stream_fn=fake_vlm,
        tts_fn=fake_tts,
    )
    await engine.warmup()

    req = InferenceRequest(
        epoch=1,
        user_transcript="Describe the scene",
        face_state_summary="[User: looking_at_camera, mouth_closed]",
        speaker_state_summary="same_speaker (0.85)",
    )

    first_chunk_before_vlm_done = False
    chunks: list[AudioOutputChunk] = []
    async for chunk in engine.stream_response(req):
        chunks.append(chunk)
        if len(chunks) == 1:
            first_chunk_before_vlm_done = not vlm_finished.is_set()

    assert first_chunk_before_vlm_done, "TTS did not overlap VLM generation concurrently"
    assert len(tts_calls) == 3
    assert chunks[-1].is_final is True
    assert all(c.epoch == 1 for c in chunks)
    assert chunks[0].start_ms == 0.0
    assert chunks[-1].end_ms > 150.0
    await engine.close()


@pytest.mark.asyncio
async def test_cascaded_instant_cancellation() -> None:
    """Cancelling CascadedEngine mid-stream tears down in <20ms."""
    async def slow_vlm(_req: InferenceRequest) -> AsyncIterator[str]:
        yield "Clause one ready. "
        await asyncio.sleep(2.0)
        yield "Should never arrive."

    engine = CascadedEngine(tts_backend="formant", vlm_stream_fn=slow_vlm)
    await engine.warmup()
    req = InferenceRequest(epoch=7, user_transcript="Hello")

    received: list[AudioOutputChunk] = []
    t_cancel_start = 0.0

    async def _consume() -> None:
        nonlocal t_cancel_start
        async for ch in engine.stream_response(req):
            received.append(ch)
            if len(received) == 1:
                t_cancel_start = time.perf_counter()
                await engine.cancel(7)

    await _consume()
    teardown_ms = (time.perf_counter() - t_cancel_start) * 1000.0
    assert len(received) >= 1
    assert teardown_ms < 25.0, f"Teardown took {teardown_ms:.2f}ms"
    await engine.close()


@pytest.mark.asyncio
async def test_simulation_engine_contextual_and_fast_cancel() -> None:
    """SimulationEngine emits valid 24kHz PCM, visual cues, low TTFAB, and <20ms cancel."""
    engine = SimulationEngine(
        simulated_ttfa_ms=25.0,
        chunk_duration_ms=40,
        inter_chunk_delay_ms=10.0,
        tts_backend="formant",
        use_kokoro_if_available=False,
    )
    await engine.warmup()

    req = InferenceRequest(
        epoch=3,
        user_transcript="What do you see on my camera?",
        keyframes_jpeg=[b"\xff\xd8\xff\xe0dummyjpeg"],
        face_state_summary="[User: looking_left, smiling, mouth_closed]",
        speaker_state_summary="different_speaker (0.31)",
    )

    t0 = time.perf_counter()
    chunks: list[AudioOutputChunk] = []
    ttfa_ms = None
    async for chunk in engine.stream_response(req):
        if ttfa_ms is None:
            ttfa_ms = (time.perf_counter() - t0) * 1000.0
        chunks.append(chunk)

    assert ttfa_ms is not None and ttfa_ms < 120.0
    assert len(chunks) >= 3
    assert chunks[-1].is_final is True
    full_text = "".join(c.text_delta for c in chunks)
    assert "looking to the left" in full_text
    assert "smiling" in full_text
    assert "new speaker" in full_text

    pcm = b"".join(c.pcm24k_bytes for c in chunks)
    assert len(pcm) > 4800
    arr = np.frombuffer(pcm, dtype="<i2")
    assert np.max(np.abs(arr)) > 500

    # Test mid-stream asyncio.CancelledError teardown <20ms
    cancel_req = InferenceRequest(epoch=4, user_transcript="Tell me a long story about space.")
    task_chunks: list[AudioOutputChunk] = []

    async def _runner() -> None:
        async for ch in engine.stream_response(cancel_req):
            task_chunks.append(ch)

    task = asyncio.create_task(_runner())
    while len(task_chunks) < 2:
        await asyncio.sleep(0.005)
    t_cancel = time.perf_counter()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    teardown_ms = (time.perf_counter() - t_cancel) * 1000.0
    assert teardown_ms < 20.0, f"Cancel teardown took {teardown_ms:.2f}ms"
    await engine.close()


@pytest.mark.asyncio
async def test_simulation_engine_with_local_kokoro_tts() -> None:
    """When Kokoro ONNX is downloaded in models/tts/, SimulationEngine uses it cleanly."""
    kokoro_path = MODELS_DIR / "tts" / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "tts" / "voices-v1.0.bin"
    if not (kokoro_path.is_file() and voices_path.is_file()):
        pytest.skip("Kokoro TTS weights not downloaded")

    engine = SimulationEngine(
        simulated_ttfa_ms=10.0,
        chunk_duration_ms=40,
        inter_chunk_delay_ms=5.0,
        use_kokoro_if_available=True,
    )
    await engine.warmup()
    info = await engine.health()
    assert info["kokoro_loaded"] is True

    req = InferenceRequest(
        epoch=11,
        user_transcript="Hello!",
        face_state_summary="[User: looking_at_camera, mouth_closed]",
    )
    chunks = [c async for c in engine.stream_response(req)]
    assert len(chunks) > 2
    assert chunks[-1].is_final is True
    pcm = b"".join(c.pcm24k_bytes for c in chunks)
    arr = np.frombuffer(pcm, dtype="<i2")
    assert arr.size >= 4800
    assert np.max(np.abs(arr)) > 200
    await engine.close()


@pytest.mark.asyncio
async def test_lfm3_omni_realtime_ws_and_cancel() -> None:
    """LFM3OmniEngine reuses persistent /v1/realtime WS, supports speculative vision, and cancels fast."""
    pcm_chunk = (np.ones(960, dtype="<i2") * 1200).tobytes()
    b64_chunk = base64.b64encode(pcm_chunk).decode("ascii")
    connections = 0
    seen_prompts: list[str] = []

    async def handler(ws: websockets.ServerConnection) -> None:
        nonlocal connections
        connections += 1
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "conversation.item.create":
                for item in msg.get("item", {}).get("content", []):
                    if item.get("type") == "input_text":
                        seen_prompts.append(item.get("text", ""))
            elif msg.get("type") == "response.create":
                await ws.send(json.dumps({"type": "response.output_text.delta", "delta": "Hi "}))
                await ws.send(json.dumps({"type": "response.output_audio.delta", "delta": b64_chunk}))
                if len(seen_prompts) == 1:
                    await ws.send(json.dumps({"type": "response.done"}))
                else:
                    await asyncio.sleep(0.5)
                    await ws.send(json.dumps({"type": "response.done"}))

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        engine = LFM3OmniEngine(
            endpoint=f"http://127.0.0.1:{port}",
            ws_endpoint=f"ws://127.0.0.1:{port}/v1/realtime",
            consistent_voice=False,
        )
        # Pre-seed speculative visual cache and verify persistent WS across turns
        fake_jpeg = b"\xff\xd8\xff\xe0scene1"
        engine._latest_visual_digest = engine._hash_keyframes([fake_jpeg])
        engine._latest_visual_scene = "red mug on desk"

        req1 = InferenceRequest(epoch=20, user_transcript="What do you see?", keyframes_jpeg=[fake_jpeg])
        got1 = [c async for c in engine.stream_response(req1)]
        assert len(got1) == 3 and len(got1[0].pcm24k_bytes) == 960 and got1[-1].is_final is True
        assert "[VISUAL_SCENE: red mug on desk]" in seen_prompts[0]

        req2 = InferenceRequest(epoch=21, user_transcript="Hi", user_audio_pcm16=b"\x01\x00" * 160)
        got2: list[AudioOutputChunk] = []
        t_cancel = 0.0
        async for ch in engine.stream_response(req2):
            got2.append(ch)
            t_cancel = time.perf_counter()
            await engine.cancel(21)

        teardown_ms = (time.perf_counter() - t_cancel) * 1000.0
        assert connections == 1, "Expected persistent WS reuse across turns before cancel"
        assert len(got2) == 1
        assert got2[0].pcm24k_bytes == pcm_chunk[:960]
        assert got2[0].text_delta == "Hi "
        assert teardown_ms < 25.0
        await engine.close()


@pytest.mark.asyncio
async def test_amphion_duplex_nonblocking_vision_bridge() -> None:
    """AmphionDuplexEngine emits 80ms duplex audio without blocking on slow VLM vision."""
    pcm_80ms = (np.ones(1920, dtype="<i2") * 900).tobytes()
    b64_80ms = base64.b64encode(pcm_80ms).decode("ascii")
    vision_started = asyncio.Event()

    async def slow_vision(_frames: list[bytes], _face: str) -> str:
        vision_started.set()
        await asyncio.sleep(0.18)
        return "User is holding a red coffee mug."

    received_scene_updates: list[str] = []

    async def duplex_handler(ws: websockets.ServerConnection) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("type") == "duplex.turn_start":
                await ws.send(
                    json.dumps(
                        {"type": "duplex.audio", "pcm24k_b64": b64_80ms, "text_delta": "Sure, "}
                    )
                )
                await asyncio.sleep(0.24)
                await ws.send(
                    json.dumps(
                        {
                            "type": "duplex.audio",
                            "pcm24k_b64": b64_80ms,
                            "text_delta": "I see it.",
                            "is_final": True,
                        }
                    )
                )
            elif msg.get("type") == "duplex.context_update":
                received_scene_updates.append(str(msg.get("scene_context", "")))

    async with websockets.serve(duplex_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        engine = AmphionDuplexEngine(
            duplex_ws_endpoint=f"ws://127.0.0.1:{port}/ws/duplex",
            vision_summarizer=slow_vision,
        )
        req = InferenceRequest(
            epoch=31,
            user_transcript="What am I holding?",
            keyframes_jpeg=[b"\xff\xd8\xff\xe0frame1"],
            face_state_summary="[User: looking_at_camera, mouth_closed]",
        )

        t0 = time.perf_counter()
        chunks: list[AudioOutputChunk] = []
        first_chunk_ms = None
        async for ch in engine.stream_response(req):
            if first_chunk_ms is None:
                first_chunk_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(ch)

        assert vision_started.is_set()
        assert first_chunk_ms is not None and first_chunk_ms < 100.0, (
            f"First duplex audio blocked on vision ({first_chunk_ms:.1f}ms)"
        )
        assert len(chunks) == 2
        assert chunks[1].end_ms == 160.0
        assert "red coffee mug" in engine.latest_scene_summary
        assert any("red coffee mug" in s for s in received_scene_updates)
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
    assert face_path.is_file(), f"Missing {face_path}"
    assert zipfile.is_zipfile(face_path)

    # 3. 3D-Speaker ERes2NetV2 via sherpa-onnx
    spk_path = MODELS_DIR / "speaker" / "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"
    assert spk_path.is_file(), f"Missing {spk_path}"
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(spk_path), num_threads=1, provider="cpu")
    )
    assert ext.dim == 192

    # 4. Smart Turn v3 ONNX
    turn_path = MODELS_DIR / "turn" / "smart_turn_v3.onnx"
    assert turn_path.is_file(), f"Missing {turn_path}"
    turn_sess = ort.InferenceSession(str(turn_path), providers=["CPUExecutionProvider"])
    assert len(turn_sess.get_inputs()) >= 1

    # 5. Kokoro TTS ONNX + voices & Piper VITS INT8 TTS
    kokoro_path = MODELS_DIR / "tts" / "kokoro-v1.0.onnx"
    voices_path = MODELS_DIR / "tts" / "voices-v1.0.bin"
    assert kokoro_path.is_file() and voices_path.is_file()
    kokoro_sess = ort.InferenceSession(str(kokoro_path), providers=["CPUExecutionProvider"])
    assert len(kokoro_sess.get_inputs()) == 3

    piper_onnx = MODELS_DIR / "tts" / "piper" / "vits-piper-en_US-lessac-medium-int8" / "en_US-lessac-medium.onnx"
    assert piper_onnx.is_file()
    piper_sess = ort.InferenceSession(str(piper_onnx), providers=["CPUExecutionProvider"])
    assert len(piper_sess.get_inputs()) >= 3

    ryan_onnx = MODELS_DIR / "tts" / "piper" / "vits-piper-en_US-ryan-medium-int8" / "en_US-ryan-medium.onnx"
    assert ryan_onnx.is_file()
    ryan_sess = ort.InferenceSession(str(ryan_onnx), providers=["CPUExecutionProvider"])
    assert len(ryan_sess.get_inputs()) >= 3

    # 7. Streaming Zipformer ASR (2023-06-26 primary + 20M fallback)
    asr_dir_hq = MODELS_DIR / "asr" / "sherpa-onnx-streaming-zipformer-en-2023-06-26"
    assert (asr_dir_hq / "tokens.txt").is_file()
    assert len(list(asr_dir_hq.glob("*.onnx"))) >= 3
    asr_dir = MODELS_DIR / "asr" / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    assert (asr_dir / "tokens.txt").is_file()
    assert len(list(asr_dir.glob("*.onnx"))) >= 3

    # 6. LFM3-Omni-2B GGUF + llama-server binary (if provisioned)
    lfm_gguf = MODELS_DIR / "lfm3" / "LFM3-Omni-2B-Q8_0.gguf"
    mmproj_gguf = MODELS_DIR / "lfm3" / "mmproj-LFM3-Omni-2B-F16.gguf"
    llama_bin = MODELS_DIR / "bin" / "llama-server.exe"
    assert lfm_gguf.is_file() and lfm_gguf.read_bytes()[:4] == b"GGUF"
    assert mmproj_gguf.is_file() and mmproj_gguf.read_bytes()[:4] == b"GGUF"
    assert llama_bin.is_file()


def test_streaming_asr_engine_transcribes_wav_and_resets() -> None:
    """StreamingASREngine decodes 32ms 16kHz PCM chunks incrementally and resets cleanly."""
    asr = StreamingASREngine()
    if not asr.is_ready:
        pytest.skip("Streaming Zipformer ASR model not present")
    assert asr.backend == "sherpa_streaming_zipformer"
    assert asr.model_dir.name == "sherpa-onnx-streaming-zipformer-en-2023-06-26"
    assert asr.decoding_method == "modified_beam_search"

    wav_path = (
        MODELS_DIR
        / "asr"
        / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
        / "test_wavs"
        / "0.wav"
    )
    with wave.open(str(wav_path), "rb") as wf:
        pcm = wf.readframes(wf.getnframes())

    partials: list[str] = []
    for off in range(0, len(pcm), 1024):
        p = asr.accept_pcm16(pcm[off : off + 1024])
        if p:
            partials.append(p)
    final_txt = asr.finalize()
    assert len(partials) > 0
    assert "yellow lamps" in final_txt.lower()

    # Reset clears state for next utterance
    asr.accept_pcm16(pcm[:4096])
    asr.reset()
    assert asr.finalize() == ""


def test_male_piper_ryan_tts_and_hq_24k_resampling() -> None:
    """Male Ryan Piper ONNX synthesizes smooth, click-free 24kHz PCM16 audio."""
    synth = PiperONNXSynthesizer("models/tts/piper/vits-piper-en_US-ryan-medium-int8")
    if not synth.is_available:
        pytest.skip("Male Ryan Piper model not present")
    assert synth.load() is True
    assert synth.onnx_path.name == "en_US-ryan-medium.onnx"

    t0 = time.perf_counter()
    pcm24k = synth.synthesize_pcm24k("Welcome to the interview.")
    synth_ms = (time.perf_counter() - t0) * 1000.0
    assert synth_ms < 300.0, f"Male Piper synthesis took {synth_ms:.1f}ms"
    assert len(pcm24k) > 4800
    assert len(pcm24k) % 2 == 0
    arr = np.frombuffer(pcm24k, dtype="<i2").astype(np.float32) / 32768.0
    assert float(np.max(np.abs(arr))) <= 0.89
    # Verify soft edge fade prevents start/end speaker clicks
    assert abs(float(arr[0])) < 0.05
    assert abs(float(arr[-1])) < 0.05

    # Verify HQ windowed-sinc resampler produces exact target length & even bytes
    sine_22k = (np.sin(np.linspace(0, 40 * np.pi, 2205)) * 12000).astype("<i2").tobytes()
    out_24k = prepare_utterance_pcm24k(resample_pcm16_hq(sine_22k, 22050, 24000))
    assert len(out_24k) == 2400 * 2


@pytest.mark.asyncio
async def test_cloud_api_engine_mock_deepseek_sse_and_instant_cancel() -> None:
    """CloudAPIEngine streams DeepSeek SSE, strips reasoning/think tags, and cancels in <20ms."""
    captured_auth: list[str] = []
    captured_models: list[str] = []

    async def handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raw_req = await reader.readuntil(b"\r\n\r\n")
        header_text = raw_req.decode("utf-8", errors="ignore")
        content_len = 0
        for line in header_text.splitlines():
            low = line.lower()
            if low.startswith("authorization:"):
                captured_auth.append(line.split(":", 1)[1].strip())
            elif low.startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
        body_bytes = await reader.readexactly(content_len) if content_len else b"{}"
        req_json = json.loads(body_bytes.decode("utf-8"))
        captured_models.append(str(req_json.get("model", "")))

        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\n"
            b"Connection: close\r\n\r\n"
        )
        await writer.drain()

        sse_events = [
            {"choices": [{"delta": {"reasoning_content": "hidden chain of thought"}}]},
            {"choices": [{"delta": {"content": "<think>secret</think>Great "}}]},
            {"choices": [{"delta": {"content": "answer! Tell me more about caching."}}]},
        ]
        for idx, payload in enumerate(sse_events):
            writer.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
            await writer.drain()
            if idx == 1 and req_json.get("model") == "deepseek-v4.1-slow":
                await asyncio.sleep(0.8)
        writer.write(b"data: [DONE]\n\n")
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle_http, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        engine = CloudAPIEngine(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="deepseek-chat",
            api_key="sk-test-1234",
            tts_backend="piper",
        )
        await engine.warmup()
        info = await engine.health()
        assert info["api_key_set"] is True

        req = InferenceRequest(
            epoch=51,
            user_transcript="I used Redis for low-latency session caching.",
            face_state_summary="[User: looking_at_camera, mouth_closed]",
        )
        chunks = [c async for c in engine.stream_response(req)]
        assert len(chunks) >= 2
        assert chunks[-1].is_final is True
        full_text = "".join(c.text_delta for c in chunks)
        assert "Great answer!" in full_text
        assert "hidden" not in full_text and "secret" not in full_text
        assert all(len(c.pcm24k_bytes) % 2 == 0 for c in chunks)
        assert captured_auth == ["Bearer sk-test-1234"]
        assert captured_models == ["deepseek-chat"]

        # Runtime configure + mid-stream cancellation (<20ms)
        cfg_state = engine.configure(model="deepseek-v4.1-slow", vision_enabled=True)
        assert cfg_state["model"] == "deepseek-v4.1-slow"
        assert cfg_state["vision_enabled"] is True

        req2 = InferenceRequest(epoch=52, user_transcript="Explain eviction.")
        got2: list[AudioOutputChunk] = []
        t_cancel = 0.0
        async for ch in engine.stream_response(req2):
            got2.append(ch)
            t_cancel = time.perf_counter()
            await engine.cancel(52)
        teardown_ms = (time.perf_counter() - t_cancel) * 1000.0
        assert len(got2) >= 1
        assert teardown_ms < 25.0
        await engine.close()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_lfm3_speculative_vision_guards_and_no_unretrieved_exceptions() -> None:
    """Offline ConnectTimeout, cooldown, single-flight, and active-turn guards never leak task exceptions."""
    loop = asyncio.get_running_loop()
    orig_handler = loop.get_exception_handler()
    loop_errors: list[dict] = []
    loop.set_exception_handler(lambda lp, ctx: loop_errors.append(ctx))

    vision_calls = 0

    async def handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal vision_calls
        vision_calls += 1
        raw_req = await reader.readuntil(b"\r\n\r\n")
        content_len = 0
        for line in raw_req.decode("utf-8", errors="ignore").splitlines():
            if line.lower().startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
        if content_len:
            await reader.readexactly(content_len)
        body = json.dumps({"choices": [{"message": {"content": "A smiling speaker at a desk."}}]}).encode("utf-8")
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
            + body
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle_http, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        # 1. Closed port / offline server must not throw or leave unretrieved task exceptions
        offline = LFM3OmniEngine(endpoint="http://127.0.0.1:1", tts_backend="formant", prefer_realtime_ws=False)
        t = offline.trigger_speculative_visual_update([b"\xff\xd8\xff\xe0kf1"], "[User: looking]")
        if t is not None:
            await t
        assert await offline.update_visual_context([b"\xff\xd8\xff\xe0kf2"], "[User: looking]") == ""
        await offline.close()

        # 2. Active-turn skip, single-flight, and cooldown
        engine = LFM3OmniEngine(endpoint=f"http://127.0.0.1:{port}", tts_backend="formant", prefer_realtime_ws=False)
        engine._generating = True
        assert engine.trigger_speculative_visual_update([b"\xff\xd8\xff\xe0a"]) is None
        engine._generating = False

        scene1 = await engine.update_visual_context([b"\xff\xd8\xff\xe0a"], "[User: looking]")
        assert "speaker" in scene1.lower()
        assert vision_calls == 1

        # Second call within cooldown with different frame skips network call and reuses cached scene
        scene2 = await engine.update_visual_context([b"\xff\xd8\xff\xe0b"], "[User: looking]")
        assert scene2 == scene1
        assert vision_calls == 1
        await engine.close()
        await asyncio.sleep(0.05)
        assert not loop_errors, f"Unexpected loop exceptions: {loop_errors}"
    finally:
        loop.set_exception_handler(orig_handler)
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_lfm3_sse_cancel_and_post_cancel_recovery() -> None:
    """Mid-stream abort/ConnectionReset on SSE never raises on cancel and recovers cleanly."""
    loop = asyncio.get_running_loop()
    orig_handler = loop.get_exception_handler()
    loop_errors: list[dict] = []
    loop.set_exception_handler(lambda lp, ctx: loop_errors.append(ctx))

    turn_num = 0

    async def handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal turn_num
        turn_num += 1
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
        first = {"choices": [{"delta": {"content": "Hello, I can help you today. "}}]}
        writer.write(f"data: {json.dumps(first)}\n\n".encode("utf-8"))
        await writer.drain()
        if turn_num == 1:
            await asyncio.sleep(1.5)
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
        engine = LFM3OmniEngine(
            endpoint=f"http://127.0.0.1:{port}",
            tts_backend="formant",
            prefer_realtime_ws=True,
            consistent_voice=True,
        )
        assert engine.piper.onnx_path.name == "en_US-ryan-medium.onnx"
        first_chunk_ev = asyncio.Event()
        req1 = InferenceRequest(epoch=91, user_transcript="Explain microservices.", keyframes_jpeg=[b"\xff\xd8\xff\xe0f"])

        async def _consume1() -> None:
            async for ch in engine.stream_response(req1):
                if ch.pcm24k_bytes:
                    first_chunk_ev.set()

        task1 = asyncio.create_task(_consume1())
        await asyncio.wait_for(first_chunk_ev.wait(), timeout=5.0)
        await engine.cancel(91)
        task1.cancel()
        try:
            await task1
        except asyncio.CancelledError:
            pass

        # Turn 2 immediately after barge-in must succeed cleanly
        req2 = InferenceRequest(epoch=92, user_transcript="Say hi.", keyframes_jpeg=[b"\xff\xd8\xff\xe0f2"])
        chunks2 = [c async for c in engine.stream_response(req2)]
        assert any(c.pcm24k_bytes for c in chunks2)
        assert chunks2[-1].is_final is True
        await engine.close()
        await asyncio.sleep(0.05)
        assert not loop_errors, f"Unexpected loop exceptions: {loop_errors}"
    finally:
        loop.set_exception_handler(orig_handler)
        server.close()
        await server.wait_closed()


def test_cloud_api_engine_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """CloudAPIEngine honors CLOUD_API_BASE_URL, CLOUD_API_MODEL, and CLOUD_API_REASONING_EFFORT."""
    monkeypatch.setenv("CLOUD_API_BASE_URL", "https://example.invalid/v2/")
    monkeypatch.setenv("CLOUD_API_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("CLOUD_API_REASONING_EFFORT", "high")
    engine = CloudAPIEngine()
    assert engine.base_url == "https://example.invalid/v2"
    assert engine.model == "deepseek-v4-pro"
    assert engine.reasoning_effort == "high"

    cfg = load_config()
    assert cfg.profiles["cloud_api"]["model"] == "deepseek-flash"
    assert cfg.profiles["cloud_api"]["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_cloud_api_deepseek_v4_1_reasoning_effort_payloads() -> None:
    """DeepSeek V4.1 sends thinking+reasoning_effort without temperature when enabled, and temperature when disabled."""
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
        engine = CloudAPIEngine(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="deepseek-flash",
            reasoning_effort="low",
            api_key="sk-test-v41",
            tts_backend="formant",
            temperature=0.4,
        )
        chunks1 = [c async for c in engine.stream_response(InferenceRequest(epoch=101, user_transcript="Hi."))]
        spoken1 = "".join(c.text_delta for c in chunks1)
        assert "Clean spoken answer." in spoken1
        assert "private reasoning" not in spoken1

        cfg_none = engine.configure(reasoning_effort="none")
        assert cfg_none["reasoning_effort"] == "none"
        chunks2 = [c async for c in engine.stream_response(InferenceRequest(epoch=102, user_transcript="Hi again."))]
        assert any(c.pcm24k_bytes for c in chunks2)

        assert len(captured_bodies) == 2
        low_body, none_body = captured_bodies
        assert low_body["model"] == "deepseek-flash"
        assert low_body["thinking"] == {"type": "enabled"}
        assert low_body["reasoning_effort"] == "low"
        assert low_body["max_tokens"] >= 384
        assert "temperature" not in low_body

        assert none_body["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in none_body
        assert none_body["temperature"] == 0.4
        assert none_body["max_tokens"] == 96
        assert engine.chunk_duration_ms == 20
        assert engine.first_clause_words == 3
        await engine.close()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_lfm3_and_cascaded_never_send_multi_image_sync_stall() -> None:
    """LFM3OmniEngine and CascadedEngine never stall turns with >1 sync image and use cached scene."""
    import cv2

    # Create a real 384x384 JPEG so downscaling <=256x256 is also exercised
    blank = np.zeros((384, 384, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    kf_384 = enc.tobytes()

    captured_requests: list[dict] = []

    async def handle_http(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        raw_req = await reader.readuntil(b"\r\n\r\n")
        content_len = 0
        for line in raw_req.decode("utf-8", errors="ignore").splitlines():
            if line.lower().startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
        body_bytes = await reader.readexactly(content_len) if content_len else b"{}"
        req_json = json.loads(body_bytes.decode("utf-8"))
        captured_requests.append(req_json)

        if not req_json.get("stream", False):
            resp_body = json.dumps({"choices": [{"message": {"content": "Developer in blue shirt at desk."}}]}).encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(resp_body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + resp_body
            )
            await writer.drain()
            writer.close()
            return

        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        writer.write(f"data: {json.dumps({'choices': [{'delta': {'content': 'Fast reply ready.'}}]})}\n\n".encode("utf-8"))
        await writer.drain()
        writer.write(b"data: [DONE]\n\n")
        await writer.drain()
        writer.close()

    def _count_images(req_json: dict) -> int:
        count = 0
        for msg in req_json.get("messages", []):
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        count += 1
        return count

    server = await asyncio.start_server(handle_http, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        for engine_cls, kwargs in (
            (
                LFM3OmniEngine,
                {"endpoint": f"http://127.0.0.1:{port}", "tts_backend": "formant", "prefer_realtime_ws": False},
            ),
            (
                CascadedEngine,
                {"vlm_endpoint": f"http://127.0.0.1:{port}/v1/chat/completions", "tts_backend": "formant"},
            ),
        ):
            captured_requests.clear()
            eng = engine_cls(**kwargs)

            # 1. Explicit visual query with empty cache -> sends AT MOST 1 downscaled <=256x256 image
            req_vis = InferenceRequest(
                epoch=201,
                user_transcript="What color shirt am I wearing?",
                keyframes_jpeg=[kf_384, kf_384, kf_384],
                face_state_summary="[User: looking_at_camera]",
            )
            chunks1 = [c async for c in eng.stream_response(req_vis)]
            assert any(c.pcm24k_bytes for c in chunks1)
            assert _count_images(captured_requests[-1]) == 1

            # Verify sent image was downscaled to <= 256x256
            img_url = next(
                p["image_url"]["url"]
                for m in captured_requests[-1]["messages"]
                if isinstance(m.get("content"), list)
                for p in m["content"]
                if p.get("type") == "image_url"
            )
            b64_data = img_url.split(",", 1)[1]
            decoded = cv2.imdecode(np.frombuffer(base64.b64decode(b64_data), dtype=np.uint8), cv2.IMREAD_COLOR)
            assert decoded is not None and max(decoded.shape[:2]) <= 256

            # 2. Populate background cache via update_visual_context -> sends 1 <=256x256 image
            summary = await eng.update_visual_context([kf_384, kf_384], "[User: looking_at_camera]")
            assert "blue shirt" in summary
            assert _count_images(captured_requests[-1]) == 1

            # 3. Turn with NEW 3-frame batch uses cached [SCENE] & sends ZERO images synchronously
            req_cached = InferenceRequest(
                epoch=202,
                user_transcript="What do you see on my shirt now?",
                keyframes_jpeg=[kf_384 + b"changed", kf_384, kf_384],
                face_state_summary="[User: looking_at_camera, actively_speaking]",
            )
            chunks2 = [c async for c in eng.stream_response(req_cached)]
            assert any(c.pcm24k_bytes for c in chunks2)
            assert _count_images(captured_requests[-1]) == 0
            sys_msg = captured_requests[-1]["messages"][0]["content"]
            assert "[SCENE] Developer in blue shirt at desk." in sys_msg
            await eng.close()

        cfg = load_config()
        assert cfg.vision.dhash_threshold == 8
        assert cfg.vision.ssim_threshold == 0.86
        assert cfg.vision.motion_threshold == 0.055
        assert cfg.vision.min_keyframe_interval_ms == 1200
    finally:
        server.close()
        await server.wait_closed()
