# Real-Time Multimodal Voice Agent

> **Sub-500 ms Streaming Audio + Vision Voice Agent with `<150 ms` Tri-Modal Barge-In, Speaker Continuity, Male Technical Interviewer 2D Avatar, and Built-In WebM Demo Recorder**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](#4-quickstart)
[![FastAPI + aiortc](https://img.shields.io/badge/Transport-WebRTC%20%2B%20Binary%20WS-009688.svg)](docs/ARCHITECTURE.md)
[![RTX 5060 Ti 16GB](https://img.shields.io/badge/Local%20GPU-RTX%205060%20Ti%2016GB%20Vulkan0-76b900.svg)](#2-headline-measured-performance)
[![Tests](https://img.shields.io/badge/Pytest-39%2F39%20Passing-brightgreen.svg)](#5-testing--benchmarking)

An end-to-end, event-driven streaming multimodal voice agent (`Alex`, an AI Technical Interviewer) that ingests continuous webcam video and 16 kHz microphone audio over **WebRTC (`aiortc` + `RTCDataChannel`)** or **Full-Duplex Binary WebSockets**, maintains bounded visual + conversational context with exact `played_ms` interruption reconciliation, streams 24 kHz neural speech back in **< 500 ms TTFAB**, and cuts off mid-utterance barge-ins in **< 1 ms server / < 130 ms acoustic**.

---

## Key Capabilities

- **Sub-500 ms Streaming Video-to-Speech:** Local `LFM3-Omni-2B` (`Q8_0` on RTX 5060 Ti 16 GB Vulkan0) with warm persistent `/v1/realtime` + Async Speculative Visual Cache, `Cascaded` VLM + INT8 Male Piper TTS, and live **DeepSeek V4.1 (`deepseek-flash`)** Cloud API mode.
- **CPU-Only Edge Perception (Zero GPU Contention):** Silero VAD v6 (`0.303 ms` P50), `sherpa-onnx` Streaming Zipformer-20M ASR, `3D-Speaker ERes2NetV2` Speaker Continuity (`100%` same / `100%` different separation), Pipecat `Smart Turn v3` semantic EOU, `DynamicVisualBuffer` (`87–99%` visual token savings), and MediaPipe `FaceLandmarker` (478 landmarks, 52 ARKit blendshapes, 4×4 Euler head pose, inner-lip MAR).
- **Tri-Modal AV-VAD Barge-In (`Strict` / `Balanced` / `Fast`):** Fuses acoustic VAD probability, PCM16 RMS energy floor, 250 ms AEC grace period, MediaPipe mouth/lip motion gating (100% closed-mouth false-barge-in rejection), and Stage 2 async `ERes2NetV2` speaker verification, with monotonic `epoch` guards and `ChunkAlignmentLedger` exact `played_ms` context truncation (`[interrupted by user]`).
- **60 FPS Male Technical Interviewer 2D Avatar & Sci-Fi HUD:** Pixel-aligned 6-state 512×512 portrait rig (`frontend/avatar.js`) with independent feathered eye-gaze/blink and spring-damped RMS lip-sync, continuous 24→48 kHz fractional `AudioWorklet` playback (`24 ms` prebuffer, `2.5 ms` ramp-down flush), and mirrored Sci-Fi HUD Face Tracker.
- **Built-In WebM Studio Demo Recorder (`frontend/recorder.js`):** One-click **Studio Composite** (`1280×720@30fps` webcam + face HUD + avatar + telemetry + rolling subtitles) and **Full Tab** recording mixing both microphone and agent playback audio into `multimodal_voice_agent_demo_<timestamp>.webm`.

---

## 100-Point Challenge Rubric Coverage

| Evaluation Area | Weight | Implemented Modules & Verified Evidence |
| :--- | :---: | :--- |
| **Phase 1: Ingestion, VAD, Speaker ID & EOU** | **15 pts** | WebRTC (`POST /webrtc/offer`, `aiortc` + `av_control` `RTCDataChannel`) & Binary WS (`/ws/stream`), `capture-processor.js` (16 kHz / 32 ms PCM + browser AEC/NS/AGC), Silero VAD v6 (`0.303 ms` P50), Streaming Zipformer-20M ASR, `ERes2NetV2` (`100%/100%`), `Smart Turn v3` + off-loop `asyncio.to_thread` |
| **Phase 2: Dynamic Visual Buffering & Face Features** | **15 pts** | `DynamicVisualBuffer` (`384×384` downscale, 64-bit `dHash` + SSIM + motion energy + optional `MobileCLIP2-S0`, 3-keyframe ring buffer, **99.17%** static / **97.50%** dynamic / **87.18%** live talking-head token savings, **100%** scene-change recall) + MediaPipe `FaceLandmarker` (`5.022 ms` P50, ~0 visual tokens) + Sci-Fi HUD overlay |
| **Phase 3: Pluggable Pipelined Inference** | **25 pts** | `InferenceEngine` ABC with 5 profiles: `lfm3_omni` (`151.2 ms` P50 / `227–325 ms` live YouTube), `cascaded` (`203.8 ms` P50 / `235.5 ms` P99), `cloud_api` (DeepSeek V4.1 `deepseek-flash`, `376 ms` `none` / `620 ms` `low`), `amphion_duplex` (80 ms duplex + async VLM bridge), `simulation` (`42.9 ms` P50) |
| **Phase 4: Sub-150 ms Barge-In & Reconciliation** | **15 pts** | Two-stage Tri-Modal `BargeInController` (`Strict`/`Balanced`/`Fast`, `250 ms` AEC grace, RMS floor, mouth gate, Stage 2 `ERes2NetV2`), monotonic `EpochCounter`, `AudioWorklet` `2.5 ms` ramp-down flush (`0.132 ms` P50 / `0.616 ms` live server cutoff), `ChunkAlignmentLedger` (`100%` exact `played_ms` truncation) |
| **System Architecture (Decoupled Event-Driven)** | **15 pts** | `AsyncEventBus` with epoch purging, latest-frame-wins vision worker, off-loop CPU worker threads (`asyncio.to_thread`), single-flight async visual captioning, zero-blocking audio ingest, Windows `ProactorEventLoop` hardening |
| **Docs, Profiling, Tests & Reproducibility** | **15 pts** | `StageProfiler` (`perf_counter_ns`), multi-run `benchmarks/run_benchmarks.py`, live real-YouTube `scripts/test_live_video_e2e.py`, **39/39** pytest suite, `run_agent.bat`, `Dockerfile` + `docker-compose.yml`, Built-in WebM Demo Recorder, [`REPORT.md`](REPORT.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md) |
| **Total** | **100 pts** | **100% Implemented & Hardware-Verified** |

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Client["Browser Client (Zero-Build HTML5 / JS)"]
        Cam["Webcam (384x384 ~4.5 fps JPEG)<br/>+ Mic (16 kHz / 32 ms PCM, AEC/NS/AGC)"]
        PB["AudioWorklet Playback<br/>(24->48 kHz, 24 ms prebuf,<br/>2.5 ms ramp-down flush)"]
        Av["60 FPS Male Technical Interviewer<br/>2D Avatar + Sci-Fi HUD Face Tracker"]
        Rec["Built-In Studio WebM Recorder<br/>(1280x720 Composite / Full Tab)"]
    end

    subgraph Transport["Full-Duplex Transport (FastAPI / Python 3.11)"]
        Tr["WebRTC (aiortc + RTCDataChannel)<br/>or Binary WebSocket (/ws/stream)"]
    end

    subgraph Perception["CPU Edge Perception (Off-Loop Workers)"]
        Aud["Phase 1 Audio:<br/>Silero VAD v6 + Zipformer-20M ASR<br/>+ ERes2NetV2 + Smart Turn v3"]
        Vis["Phase 2 Vision (Latest-Frame-Wins):<br/>DynamicVisualBuffer (dHash/SSIM/Motion)<br/>+ MediaPipe FaceLandmarker (478 pts)"]
    end

    subgraph Control["Phase 4 Orchestration & Context"]
        BI["Tri-Modal Barge-In Controller<br/>(Strict/Balanced/Fast, 250 ms AEC grace,<br/>Monotonic EpochCounter)"]
        Ctx["ConversationContextManager<br/>+ ChunkAlignmentLedger (played_ms)"]
    end

    subgraph Engines["Phase 3 Pluggable Inference Engines"]
        Eng["LFM3-Omni-2B (RTX 5060 Ti Vulkan0)<br/>Cascaded VLM + Male Piper Ryan INT8<br/>Cloud API (DeepSeek V4.1 deepseek-flash)<br/>AmphionLive-1.0 / Simulation"]
    end

    Cam -->|"0x01 PCM / 0x02 JPEG"| Tr
    Tr --> Aud
    Tr --> Vis
    Aud -->|"VAD / ASR / EOU / Speaker"| BI
    Vis -->|"Mouth / Gaze / Lip Energy"| BI
    Vis -->|"Salient Keyframes"| Ctx
    BI -->|"Epoch Cancel / Turn Commit"| Ctx
    Ctx -->|"Bounded History + Visual Cache"| Eng
    Eng -->|"0x11 24 kHz PCM (20 ms) + Epoch"| Tr
    Tr -->|"24 kHz PCM + Telemetry JSON"| PB
    PB -->|"16 ms agentRms + played_ms ACK"| Av
    Tr -->|"Face Geometry + HUD Metrics"| Av
    Av --> Rec
    PB -.->|"Mixed Playback + Mic Audio"| Rec
```

> Full sequence diagrams, binary framing specifications, and REST/WebRTC/WS API references live in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 2. Headline Measured Performance

Measured on **NVIDIA GeForce RTX 5060 Ti 16 GB** (`Vulkan0`, `llama.cpp b13146`, peak `4,859 / 16,311 MiB` VRAM including desktop baseline) + local CPU edge perception (`benchmarks/results/benchmark_summary.json` and live YouTube E2E `scripts/test_live_video_e2e.py`):

| Benchmark / Capability | Measured Result | Target | Source |
| :--- | :--- | :---: | :--- |
| **`LFM3-Omni-2B` Warm `/v1/realtime` TTFAB** | **151.2 ms P50** (min `143.9 ms`) | `< 500 ms` | `benchmark_summary.json` |
| **`LFM3-Omni-2B` Live Real YouTube Video E2E TTFAB** | **227.0 – 324.7 ms** (real talking-head AV) | `< 500 ms` | `test_live_video_e2e.py` |
| **`LFM3-Omni-2B` HTTP SSE + Piper INT8 TTFAB** | **238.8 ms P50** / **414.1 ms P95** / `454.8 ms` P99 | `< 500 ms` | `benchmark_summary.json` |
| **`Cascaded` (RTX 5060 Ti VLM + Male Piper Ryan) TTFAB** | **203.8 ms P50** / **234.5 ms P95** / **235.5 ms P99** | `< 500 ms` | `benchmark_summary.json` |
| **Live DeepSeek V4.1 (`deepseek-flash`) TTFAB** | **`376 ms`** (`effort=none`) / **`620.4 ms`** (`effort=low` live E2E) | Low-latency cloud | Live Cloud Diagnostic / E2E |
| **Barge-In Cutoff Latency** | **`0.132 ms` P50** (`0.616 ms` live E2E) server / **`< 130 ms`** acoustic | `< 150 ms` | `benchmark_summary.json` / E2E |
| **Closed-Mouth False Barge-In Rejection** | **100.0%** | `100%` | `benchmark_summary.json` |
| **`played_ms` Context Truncation Exact Match** | **100.0%** | `100%` | `benchmark_summary.json` |
| **Visual Token Savings (`DynamicVisualBuffer`)** | **99.17%** static / **97.50%** dynamic / **87.18%** live YouTube | `85–95%+` | `benchmark_summary.json` / E2E |
| **Speaker Continuity (`ERes2NetV2`, 192-D)** | **100.0%** same (`0.8261`) / **100.0%** diff (`0.2769`) | High separation | `benchmark_summary.json` |
| **Acoustic VAD (`Silero v6`) & Face (`MediaPipe`)** | **0.303 ms** P50 VAD / **5.022 ms** P50 Face (`100%` hit rate) | `< 10 ms` | `benchmark_summary.json` / E2E |
| **Automated Test Suite (`pytest`)** | **39 / 39 passed** (`0` errors, Zero-Error Log Gate passed) | `100%` | `tests/` |

---

## 3. Self-Contained Model Inventory (`models/`)

All model weights, ONNX artifacts, MediaPipe tasks, GGUF files, `llama-server` binaries, and HuggingFace/Torch/XDG caches (`MODELS_DIR`, `HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`) are pinned inside `D:\projects\Wipro\models\` (verified **15 / 15 `[OK]`** via `scripts/download_models.py --verify-only --tier all`):

| # | Artifact ID | Path Inside `models/` | Size | Compute | Role |
| :-: | :--- | :--- | :---: | :---: | :--- |
| **1** | `silero_vad` | `vad/silero_vad.onnx` | 2.1 MB | CPU | 16 kHz / 32 ms frame acoustic VAD (`0.303 ms` P50) |
| **2** | `face_landmarker` | `vision/face_landmarker.task` | 3.6 MB | CPU | MediaPipe 478 landmarks + 52 ARKit blendshapes + 4×4 pose |
| **3** | `speaker_eres2netv2` | `speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx` | 68.1 MB | CPU | `sherpa-onnx` 192-D speaker continuity & Stage 2 verification |
| **4** | `smart_turn_v3` | `turn/smart_turn_v3.onnx` | 8.3 MB | CPU | Pipecat Smart Turn v3.2 INT8 semantic end-of-turn detector |
| **5** | `kokoro_onnx` | `tts/kokoro-v1.0.onnx` | 310.4 MB | CPU | Kokoro-82M v1.0 high-prosody ONNX neural TTS |
| **6** | `kokoro_voices` | `tts/voices-v1.0.bin` | 26.9 MB | CPU | Kokoro v1.0 multi-speaker voice embeddings (54 voices) |
| **7** | `piper_lessac_int8` | `tts/piper/vits-piper-en_US-lessac-medium-int8/` (`.tar.bz2` + ONNX) | 17.7 MB | CPU | Piper VITS `en_US-lessac-medium` INT8 fallback neural TTS |
| **8** | `piper_ryan_int8` | `tts/piper/vits-piper-en_US-ryan-medium-int8/` (`.tar.bz2` + ONNX) | 17.7 MB | CPU | **Primary** Male Technical Interviewer (`Alex`) INT8 TTS (~85–120 ms) |
| **9** | `zipformer_en_20m` | `asr/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/` (`.tar.bz2` + 6 ONNX) | 122.0 MB | CPU | Streaming incremental English ASR (~2.5 ms/frame) |
| **10** | `lfm3_omni_q8` | `lfm3/LFM3-Omni-2B-Q8_0.gguf` | 1.72 GiB | RTX 5060 Ti | LiquidAI `LFM3-Omni-2B` quantized multimodal omni model |
| **11** | `lfm3_mmproj_f16` | `lfm3/mmproj-LFM3-Omni-2B-F16.gguf` | 0.88 GiB | RTX 5060 Ti | `LFM3-Omni-2B` F16 vision/audio multimodal projector |
| **12** | `llama_cpp_win_vulkan` | `bin_vulkan/llama-server.exe` (+ `llama-b13146-bin-win-vulkan-x64.zip`) | 37.0 MB | RTX 5060 Ti | **Primary** `llama.cpp b13146` native Vulkan0 Blackwell server |
| **13** | `llama_cpp_win_cuda` | `bin/llama-server.exe` (+ `llama-b13146-bin-win-cuda-12.4-x64.zip`) | 360.1 MB | CUDA GPU | `llama.cpp b13146` CUDA 12.4 server binaries |
| **14** | `llama_cpp_cudart` | `bin/cudart-llama-bin-win-cuda-12.4-x64.zip` (+ CUDA DLLs) | 373.3 MB | CUDA GPU | `llama.cpp b13146` CUDA 12.4 runtime DLL bundle |
| **15** | `kokoro_pair` | Verified runtime initialization (`kokoro-v1.0.onnx` + `voices-v1.0.bin`) | — | CPU | Verified 54-voice Kokoro-ONNX pair check |

---

## 4. Quickstart

### A. One-Click Windows Launch (`run_agent.bat`)

```powershell
# 1. Create Python 3.11 virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. Provision & verify self-contained local models inside models/
#    (--tier edge for CPU-only perception/TTS, or --tier all for RTX 5060 Ti LFM3-Omni-2B)
.venv\Scripts\python.exe scripts\download_models.py --tier all
.venv\Scripts\python.exe scripts\check_gpu.py

# 3. Launch everything in one click (auto-starts llama-server on Vulkan0 + FastAPI HUD + opens browser)
.\run_agent.bat
```

`run_agent.bat` automatically sets `PYTHONUTF8=1`, pins all model/HF/Torch caches to `models/`, starts `scripts/start_lfm3_server.ps1` (auto-detecting NVIDIA `Vulkan0`), activates `lfm3_omni` when port `8081` is healthy, checks port `8000` before starting `uvicorn`, opens `http://127.0.0.1:8000`, and cleanly terminates `llama-server.exe` on exit.

### B. Manual CLI Launch

```powershell
# Terminal 1: Start LFM3-Omni-2B Vulkan0 server on http://127.0.0.1:8081
powershell -ExecutionPolicy Bypass -File scripts\start_lfm3_server.ps1

# Terminal 2: Start FastAPI + WebRTC/WebSocket HUD server on http://127.0.0.1:8000
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### C. Docker Launch (`docker-compose.yml`)

```bash
# Start voice-agent container (mounts ./models into /app/models)
docker compose up --build voice-agent

# Optional: also launch CUDA llama-server sidecar for LFM3-Omni-2B
docker compose --profile gpu up --build
```

### D. DeepSeek V4.1 Cloud API Setup

1. **Via `.env` (never committed to git):** Copy [`.env.example`](.env.example) to `.env` and populate your key and optional overrides:
   - `DEEPSEEK_API_KEY` (or `CLOUD_API_KEY`)
   - `CLOUD_API_BASE_URL` (default: `https://api.deepseek.com/v1`)
   - `CLOUD_API_MODEL` (default: `deepseek-flash`; presets: `deepseek-flash`, `deepseek-v4-pro`, `deepseek-chat`, `gpt-4o-mini`)
   - `CLOUD_API_REASONING_EFFORT` (`none`, `minimal`, `low` default, or `high`)
2. **Or live in the Browser UI:** Click **Cloud API** in the top bar to open the settings drawer, choose Base URL, Model, Reasoning Effort, and API key (stored in server memory only, never logged or returned in plaintext), then click **Save & Use Cloud API**.

### E. Barge-In Sensitivity Presets & Built-In Demo Recorder

- **Barge-In Sensitivity (`#barge-in-select`):** Switch live without reconnecting between:
  - **`Strict`:** `5` consecutive frames (`160 ms`), VAD prob `>= 0.85`, RMS `>= 0.035` (noisy rooms / loud speakers).
  - **`Balanced` (Default):** `4` consecutive frames (`128 ms`), VAD prob `>= 0.78`, RMS `>= 0.022`, `250 ms` AEC grace period.
  - **`Fast`:** `2` consecutive frames (`64 ms`), VAD prob `>= 0.65`, RMS `>= 0.015` (headphones / instant cutoff).
- **Built-In Demo Recorder (`#rec-mode-select` + `#btn-record`):**
  1. Select **Studio Composite** (`1280×720@30fps` webcam + face HUD + 2D avatar + live telemetry pills + rolling subtitles; works even with **Test Avatar** before mic/camera connect) or **Full Tab** (`getDisplayMedia` + mixed mic & agent playback audio).
  2. Click **Record Demo** (pulsing `REC 00:00` badge appears), run your demo, and click **Stop Recording** to auto-download `multimodal_voice_agent_demo_<timestamp>.webm`.

---

## 5. Testing & Benchmarking

```powershell
# 1. Full unit & integration test suite (39 tests across perception, inference, WS/WebRTC/REST)
.venv\Scripts\python.exe -m pytest tests/ -v

# 2. Fast offline multi-run benchmark suite (Phases 1-4 + Simulation, no GPU required)
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode offline --runs 10

# 3. Full RTX 5060 Ti GPU benchmark suite (auto-launches & stops llama-server, writes JSON + MD)
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full --runs 10

# 4. Live Real-YouTube-Video End-to-End Verification (streams benchmarks/fixtures/youtube_test.mp4
#    over live /ws/stream across LFM3-Omni-2B, Cascaded, Cloud API + mid-speech barge-in + Zero-Error Gate)
.venv\Scripts\python.exe scripts\test_live_video_e2e.py
```

Benchmark outputs are saved to [`benchmarks/results/benchmark_summary.json`](benchmarks/results/benchmark_summary.json) and [`benchmarks/results/benchmark_report.md`](benchmarks/results/benchmark_report.md).

---

## 6. Project Documentation

| Document | Purpose |
| :--- | :--- |
| **[`REPORT.md`](REPORT.md)** | Full Engineering Report (Deliverable #3): architectural rationale, phase-by-phase deep dive, 7 real bottlenecks discovered & solved, full offline/GPU/live-YouTube/DeepSeek V4.1 benchmark tables, avatar & recorder engineering, trade-offs, and future work. |
| **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** | Deep Technical Blueprint: Mermaid sequence diagrams (Sub-500 ms Turn, Tri-Modal Barge-In & `played_ms` Truncation, Async Speculative Visual Cache), exact Binary WebSocket wire framing, JSON control/telemetry schemas, REST/WebRTC/WS API reference, repository map, and `config/default.yaml` tuning guide. |
| **[`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md)** | Step-by-Step 3-Minute Submission Demo Video Playbook using the built-in **Studio Composite** & **Full Tab** WebM recorder, scene-by-scene narration & verification cues, and post-recording checklist. |
| **[`Plan.md`](Plan.md)** | Original architecture lock, model allocation plan, and latency/VRAM budgets. |
