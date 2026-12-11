# Real-Time Multimodal Voice Agent

> **Sub-500 ms Streaming Audio + Vision Voice Agent with `<150 ms` Tri-Modal Barge-In, Speaker Continuity, and Self-Contained Local Models on RTX 5060 Ti 16GB**

---

## 1. Architecture Overview

```text
+----------------------------------------------------------------------------------+
|                       BROWSER CLIENT (Zero-Build HTML5 / JS)                     |
|  Webcam (4.5fps async JPEG pump) + Mic (16kHz Int16 PCM, AEC/NS/AGC)              |
|  AudioWorklet Capture (anti-alias decimate) + Playback (24->48kHz, 60ms prebuf)  |
|  Sci-Fi HUD Face Tracker + AI Technical Interviewer 2D Avatar (60 FPS Canvas)    |
+-------------------+------------------------------------------^-------------------+
                    | WebRTC (aiortc + RTCDataChannel)         | 24kHz PCM + Epoch
                    |        [or Binary WebSocket /ws/stream]  | + Telemetry JSON
+-------------------v------------------------------------------+-------------------+
|                 DECOUPLED ASYNC EVENT BUS (FastAPI / Python 3.11)                |
|                                                                                  |
|  +------------------------------+      +--------------------------------------+  |
|  | PHASE 1: AUDIO PERCEPTION    |      | PHASE 2: VISUAL PERCEPTION           |  |
|  | - Silero VAD ONNX (<1ms)     |      | - Latest-frame-wins Vision Worker    |  |
|  | - Zipformer Streaming ASR    |      | - DynamicVisualBuffer (384x384)      |  |
|  | - ERes2NetV2 Speaker ID      |      | - MediaPipe FaceLandmarker (478 pts, |  |
|  | - Smart Turn v3 ONNX (EOU)   |      |   52 blendshapes, pose, HUD geom)    |  |
|                 |                      +-------------+------------------+-----+  |
|                 v                                    | (Mouth/Gaze)     |        |
|  +---------------------------------------------------+--+               |        |
|  | PHASE 4: TRI-MODAL AV-VAD & BARGE-IN CONTROLLER      |               |        |
|  | - Stage 1 (<100ms): VAD + Mouth Open -> Epoch Bump   |               |        |
|  | - Stage 2 (~350ms): ERes2NetV2 Speaker Verify        |               |        |
|  | - ChunkAlignmentLedger -> exact played_ms Truncation |               |        |
|  +------------------------------+-----------------------+               |        |
|                                 v                                       v        |
|  +----------------------------------------------------------------------------+  |
|  | PHASE 3: PLUGGABLE INFERENCE ENGINE (backend/inference/)                   |  |
|  | - lfm3_omni      : LiquidAI LFM3-Omni-2B (/v1/realtime + HTTP+Piper)      |  |
|  | - cloud_api      : DeepSeek V4.1 / OpenAI SSE + StreamingThinkFilter+Piper|  |
|  | - amphion_duplex : AmphionLive-1.0-0.6B (80ms) + Async Vision Bridge       |  |
|  | - cascaded       : Zipformer ASR -> VLM -> ClauseSplitter -> Piper/Magpie |  |
|  | - simulation     : Deterministic offline engine + Male Piper Ryan TTS     |  |
|  +----------------------------------------------------------------------------+  |
+----------------------------------------------------------------------------------+
```

---

## 2. Self-Contained Model Inventory (`models/`)

All ONNX weights, MediaPipe `.task` files, GGUF weights, `llama-server` binaries, and HuggingFace/Torch caches (`HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`) are pinned strictly inside `models/` with zero reliance on user-home caches:

| Component | File Path (`models/...`) | Compute | Purpose |
| :--- | :--- | :---: | :--- |
| Acoustic VAD | `models/vad/silero_vad.onnx` | CPU | Sub-1 ms per 32 ms frame speech detection |
| Speaker Continuity | `models/speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx` | CPU | `sherpa-onnx` 192-D voiceprint continuity |
| Semantic EOU | `models/turn/smart_turn_v3.onnx` | CPU | Pipecat Smart Turn v3.2 INT8 turn completion |
| Face / Gaze / Mouth | `models/vision/face_landmarker.task` | CPU | MediaPipe 478 landmarks + 52 ARKit blendshapes |
| Streaming ASR | `models/asr/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/` | CPU | ~2.5 ms/frame incremental `StreamingASREngine` |
| Neural TTS (Primary Male) | `models/tts/piper/vits-piper-en_US-ryan-medium-int8/en_US-ryan-medium.onnx` | CPU | ~125 ms INT8 male interviewer voice (22.05->24 kHz HQ sinc) |
| Neural TTS (Fallback / High-Prosody) | `models/tts/piper/vits-piper-en_US-lessac-medium-int8/` & `kokoro-v1.0.onnx` | CPU | Fallback Piper + 54-voice Kokoro-82M |
| Omni Multimodal Model | `models/lfm3/LFM3-Omni-2B-Q8_0.gguf` + `mmproj-LFM3-Omni-2B-F16.gguf` | RTX 5060 Ti | Native text/image/audio/video -> text/speech |
| Local Inference Server | `models/bin_vulkan/llama-server.exe` & `models/bin/llama-server.exe` | RTX 5060 Ti | `llama.cpp` b13146 Vulkan & CUDA binaries |

---

## 3. Quickstart (Windows / Python 3.11)

```powershell
# 1. Create virtual environment and install dependencies
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# 2. Check GPU, ONNX Runtime, and local model inventory
.venv\Scripts\python.exe scripts\check_gpu.py

# 3. Provision self-contained models into models/
#    Use --tier edge (VAD/Face/Speaker/Turn/Kokoro) or --tier all (+ LFM3-Omni-2B + llama-server)
.venv\Scripts\python.exe scripts\download_models.py --tier all

# 4. One-click Windows launch (auto-starts llama-server + FastAPI HUD & opens browser)
.\run_agent.bat

# Or launch manually:
powershell -ExecutionPolicy Bypass -File scripts\start_lfm3_server.ps1
.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in Chrome/Edge, grant webcam & microphone permissions, select an engine profile (`simulation`, `lfm3_omni`, `cascaded`, `amphion_duplex`, or `cloud_api`), and click **Connect**. You can also click **Cloud API** in the top bar (or `POST /api/config/cloud`) to enter a `DEEPSEEK_API_KEY` / OpenAI-compatible endpoint (stored only in server memory or `.env`), or click **Test Avatar** (`#btn-test-avatar`) to preview 60 FPS eye-gaze tracking, blinking, and RMS lip-sync without a microphone or webcam.

### Interactive 2D Male Technical Interviewer Avatar & Sci-Fi HUD (`frontend/avatar.js`, `frontend/app.js`)
- **Pixel-Aligned 512x512 Portrait Rig (`frontend/assets/avatar/`):** `neutral.jpg`, `blink.jpg`, `mouth_mid.jpg`, `mouth_open.jpg`, `eyes_left.jpg`, `eyes_right.jpg` (Male Technical Interviewer persona `Alex`, paired with `en_US-ryan-medium` Male Piper TTS).
- **Calibrated Feathered Region Compositing:** Renders at 60 FPS on `#avatar-canvas` (420x420) via `window.AgentAvatarHooks`, animating the Eye Band (`(0.50, 0.382)`, `rx=0.175`, `ry=0.055`, user gaze tracking + micro-saccades + 150 ms blinks) independently from the Mouth Band (`(0.50, 0.545)`, `rx=0.115`, `ry=0.060`, spring-damped 16 ms `agentRms` lip-sync snapping closed on `<150 ms` barge-in).
- **Anti-Stutter Audio & Real-Time Sci-Fi Face Tracker:** `playback-processor.js` performs continuous fractional-phase resampling (`24 kHz -> 48 kHz/hardware rate`) with a 60 ms jitter pre-buffer; `capture-processor.js` applies fractional-box anti-aliasing decimation; `app.js` renders corner-bracket bounding boxes, iris crosshairs, nose-tip 3D gaze vectors, and pulsing lip polygons aligned to the mirrored webcam feed.

---

## 4. Docker Setup

```bash
# Run voice-agent container (mounts ./models strictly inside /app/models)
docker compose up --build voice-agent

# Optional: also launch CUDA llama-server sidecar for LFM3-Omni-2B
docker compose --profile gpu up --build
```

---

## 5. Tests & Automated Benchmarks

```powershell
# Run full unit & integration test suite
.venv\Scripts\python.exe -m pytest tests/ -v

# Run fast offline multi-run benchmark suite (Phases 1-4 + Simulation)
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode offline --runs 10

# Run full GPU benchmark suite on RTX 5060 Ti 16GB (auto-starts & stops llama-server)
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full --runs 10
```

Generated reports are written to `benchmarks/results/benchmark_summary.json` and `benchmarks/results/benchmark_report.md`. See [`REPORT.md`](REPORT.md) for the complete technical analysis and measured latency tables.
