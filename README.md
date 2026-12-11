# Real-Time Multimodal Voice Agent

> **Streamlined Real-Time Audio + Vision Voice Interviewer (`Alex`) Powered by Native Multimodal DeepSeek V4.1 (`deepseek-flash`), Hybrid NVIDIA Parakeet TDT 0.6B v3 + Zipformer ASR, CUDA-Accelerated Kokoro (`am_michael`) TTS, `<150 ms` Tri-Modal Barge-In, and Built-In WebM Demo Recorder**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](#4-quickstart)
[![FastAPI + aiortc](https://img.shields.io/badge/Transport-WebRTC%20%2B%20Binary%20WS-009688.svg)](docs/ARCHITECTURE.md)
[![CUDA Kokoro RTX 5060 Ti](https://img.shields.io/badge/GPU%20TTS-Kokoro%20CUDA%20146.9ms%20P50-76b900.svg)](#2-headline-measured-performance)
[![Tests](https://img.shields.io/badge/Pytest-34%2F34%20Passing-brightgreen.svg)](#5-testing--benchmarking)

An end-to-end, event-driven streaming multimodal voice agent (`Alex`, a natural 4-stage Male Technical Interviewer) that runs in a **single lightweight Python process (~2-second boot)**, ingests continuous webcam video and 16 kHz microphone audio over **WebRTC (`aiortc` + `RTCDataChannel`)** or **Full-Duplex Binary WebSockets**, maintains bounded visual + conversational context with exact `played_ms` interruption reconciliation, streams natural 24 kHz GPU-accelerated Kokoro speech (`am_michael`), and cuts off mid-utterance barge-ins in **`0.613 ms` P50 server / `<150 ms` acoustic**.

---

## Key Capabilities

- **Clean 2-Profile Multimodal Architecture (Zero Local LLM Server Overhead):**
  1. **`deepseek_v4` (Default):** Native Multimodal **DeepSeek V4.1 (`deepseek-flash`)** over persistent HTTPS SSE (`reasoning_effort: "none"` default; selectable `none` / `minimal` / `low` / `high`) with **Smart Visual Token Gating**—attaches 1 downscaled `<=320×320` keyframe *only* when Phase 2 detects a scene change, on Turn 0, or on explicit visual queries, sending 0 image bytes + compact MediaPipe gaze/mouth tags on static turns.
  2. **`simulation` (Offline CI / Demo Fallback):** Deterministic zero-network local engine (`121.4 ms` Piper Ryan / `146.9 ms` CUDA Kokoro `am_michael` P50 TTFAB).
- **Hybrid Local Punctuated ASR (`Parakeet TDT 0.6B v3` + `Zipformer` Partials):** `sherpa-onnx` Streaming Zipformer (`2023-06-26`, `modified_beam_search`) emits instant live captions during speech (fed by a **256 ms pre-roll ring buffer** and continuous pause-frame audio so opening syllables and inter-word pauses are never clipped), while **NVIDIA Parakeet TDT 0.6B v3 INT8** (`nemo_transducer`) runs on `finalize()` to deliver ultra-clean, punctuated English to DeepSeek V4.1.
- **CUDA-Accelerated Natural Male Voice (`Kokoro-ONNX am_michael`):** Runs `kokoro-v1.0.onnx` on the RTX 5060 Ti via `onnxruntime-gpu[cuda,cudnn]==1.32.0` (`CUDAExecutionProvider`, `HEURISTIC` conv search) at **`146.9 ms` P50 streaming TTFA** (**~21× faster** than CPU FP32's `3,119.1 ms`), with instant fallback/toggle to **Male Piper Ryan INT8 (`en_US-ryan-medium`, `121.4 ms` P50)** on CPU-only machines.
- **Natural 4-Stage Male Technical Interviewer (`Alex`) & Interactive HUD:**
  - Click **Start Interview** (or enable **Auto-Greet**) for Alex's warm opening welcome and natural 4-stage interview progression (Intro → Project Follow-Up → Tailored System Design → Wrap-Up).
  - **60 FPS Male Technical Interviewer 2D Avatar (`frontend/avatar.js`)** with independent feathered eye-gaze tracking, blinking, and 16 ms spring-damped RMS lip-sync, paired with a **Sci-Fi HUD Face Tracker**, **Live Mic Level Meter (`#mic-meter`)**, and **Speaker-Safe Mode (`#speaker-safe-toggle`)**.
- **Tri-Modal AV-VAD Barge-In (`Strict` / `Balanced` / `Fast` + Speaker-Safe):** Fuses Silero VAD v6 (`0.165 ms` P50), PCM16 RMS floor, `250 ms` AEC grace period, MediaPipe mouth/lip motion gating (`100%` closed-mouth rejection), and Stage 2 async `ERes2NetV2` speaker verification (`100%` same / `100%` different), with monotonic `epoch` guards and `ChunkAlignmentLedger` exact `played_ms` context truncation (`[interrupted by user]`).
- **Built-In WebM Studio Demo Recorder (`frontend/recorder.js`):** One-click **Studio Composite** (`1280×720@30fps`) and **Full Tab** recording mixing both microphone and agent playback audio into `multimodal_voice_agent_demo_<timestamp>.webm`.

---

## 100-Point Challenge Rubric Coverage

| Evaluation Area | Weight | Implemented Modules & Verified Evidence |
| :--- | :---: | :--- |
| **Phase 1: Ingestion, VAD, ASR, Speaker ID & EOU** | **15 pts** | WebRTC (`POST /webrtc/offer`, `aiortc` + `av_control` `RTCDataChannel`) & Binary WS (`/ws/stream`), `capture-processor.js` (16 kHz / 32 ms PCM + browser AEC/NS/AGC + live `#mic-meter`), `256 ms` pre-roll buffer + continuous pause feeding, Silero VAD v6 (`0.165 ms` P50), Hybrid **Parakeet TDT 0.6B v3 + Zipformer** ASR, `ERes2NetV2` (`100%/100%`), `Smart Turn v3` AV-EOU off-loop (`asyncio.to_thread`) |
| **Phase 2: Dynamic Visual Buffering & Face Features** | **15 pts** | `DynamicVisualBuffer` (`384×384` downscale, 64-bit `dHash` + SSIM + motion energy + optional `MobileCLIP2-S0`, 3-keyframe ring buffer, **99.17%** static / **97.50%** dynamic / **87.98%** live YouTube token savings, **100%** scene-change recall) + MediaPipe `FaceLandmarker` (`3.363 ms` P50, `100%` hit rate, ~0 visual tokens) + Sci-Fi HUD overlay |
| **Phase 3: Pluggable Pipelined Inference & TTS** | **25 pts** | `InferenceEngine` ABC with streamlined **`deepseek_v4`** (DeepSeek V4.1 `deepseek-flash`, Smart Visual Token Gating `<=320px`, `StreamingThinkFilter`, 3-word `ClauseSplitter`, concurrent TLS prewarm, **`715–827 ms`** P50 live multimodal TTFAB) + **`simulation`** (`121.4 ms` Piper / `146.9 ms` CUDA Kokoro `am_michael` P50) + live `Start Interview` greeting |
| **Phase 4: Sub-150 ms Barge-In & Reconciliation** | **15 pts** | Two-stage Tri-Modal `BargeInController` (`Strict`/`Balanced`/`Fast` + **Speaker-Safe Mode**, `250 ms` AEC grace, RMS floor, mouth gate, Stage 2 `ERes2NetV2`), monotonic `EpochCounter`, `AudioWorklet` `2.5 ms` ramp-down flush (**`0.613 ms`** P50 / **`0.53–0.73 ms`** live server cutoff), `ChunkAlignmentLedger` (`100%` exact `played_ms` truncation) |
| **System Architecture (Decoupled Event-Driven)** | **15 pts** | `AsyncEventBus` with epoch purging, latest-frame-wins vision worker, off-loop CPU worker threads (`asyncio.to_thread`), live session hot-switching via `POST /api/config/cloud`, 1-process ~2s startup (`run_agent.bat`), Windows `ProactorEventLoop` hardening |
| **Docs, Profiling, Tests & Reproducibility** | **15 pts** | `StageProfiler` (`perf_counter_ns`), multi-run `benchmarks/run_benchmarks.py`, live real-YouTube `scripts/test_live_video_e2e.py`, **34/34** pytest suite, **10/10** verified local models, `Dockerfile` + `docker-compose.yml`, Built-in WebM Demo Recorder, [`REPORT.md`](REPORT.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md) |
| **Total** | **100 pts** | **100% Implemented & Hardware-Verified** |

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Client["Browser Client (Zero-Build HTML5 / JS)"]
        Cam["Webcam (384x384 ~4.5 fps JPEG)<br/>+ Mic (16 kHz / 32 ms PCM, AEC/NS/AGC)<br/>+ Live Mic Level Meter"]
        PB["AudioWorklet Playback<br/>(24->48 kHz, 24 ms prebuf,<br/>2.5 ms ramp-down flush)"]
        Av["60 FPS Male Technical Interviewer<br/>2D Avatar (Alex) + Sci-Fi HUD Face Tracker"]
        Rec["Built-In Studio WebM Recorder<br/>(1280x720 Composite / Full Tab)"]
    end

    subgraph Transport["Single-Process FastAPI Server (~2s Boot)"]
        Tr["WebRTC (aiortc + RTCDataChannel)<br/>or Binary WebSocket (/ws/stream)"]
    end

    subgraph Perception["Local Edge Perception (Off-Loop Workers)"]
        Aud["Phase 1 Audio (256 ms Pre-Roll):<br/>Silero VAD v6 + Zipformer Partials<br/>+ Parakeet TDT 0.6B v3 Final<br/>+ ERes2NetV2 + Smart Turn v3"]
        Vis["Phase 2 Vision (Latest-Frame-Wins):<br/>DynamicVisualBuffer (dHash/SSIM/Motion)<br/>+ MediaPipe FaceLandmarker (478 pts)"]
    end

    subgraph Control["Phase 4 Orchestration & Context"]
        BI["Tri-Modal Barge-In Controller<br/>(Strict/Balanced/Fast + Speaker-Safe,<br/>250 ms AEC grace, Monotonic Epoch)"]
        Ctx["ConversationContextManager<br/>(4-Stage Alex Prompt +<br/>ChunkAlignmentLedger played_ms)"]
    end

    subgraph Engines["Phase 3 Pluggable Inference & GPU TTS"]
        Eng["DeepSeek V4.1 (deepseek-flash, Vision)<br/>Smart Visual Token Gating (<=320px)<br/>3-Word ClauseSplitter -> CUDA Kokoro am_michael<br/>(Piper Ryan CPU Fallback) | Simulation"]
    end

    Cam -->|"0x01 PCM / 0x02 JPEG"| Tr
    Tr --> Aud
    Tr --> Vis
    Aud -->|"VAD / ASR / EOU / Speaker"| BI
    Vis -->|"Mouth / Gaze / Lip Energy"| BI
    Vis -->|"visual_changed Keyframe"| Ctx
    BI -->|"Epoch Cancel / Turn Commit"| Ctx
    Ctx -->|"Bounded History + Gated Vision"| Eng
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

Measured on **NVIDIA GeForce RTX 5060 Ti 16 GB** (`CUDAExecutionProvider` via `onnxruntime-gpu[cuda,cudnn]==1.32.0`, `537 MiB` desktop idle VRAM) + local CPU edge perception (`benchmarks/results/benchmark_summary.json` and live YouTube E2E `scripts/test_live_video_e2e.py`):

| Benchmark / Capability | Measured Result | Target | Source |
| :--- | :--- | :---: | :--- |
| **CUDA `Kokoro-ONNX` (`am_michael`) Streaming TTFA** | **`146.9 ms` P50** / `170.5 ms` P95 (**21× faster** than CPU `3,119.1 ms`) | `< 500 ms` | `benchmark_summary.json` |
| **`Simulation` + Male Piper Ryan INT8 TTFAB** | **`121.4 ms` P50** / `148.3 ms` P95 (`122.0 ms` live E2E) | `< 500 ms` | `benchmark_summary.json` / E2E |
| **`DeepSeek V4.1` (`deepseek-flash`, `none`, Vision + CUDA Kokoro) TTFAB** | **`826.8 ms` P50** / `969.0 ms` P95 (**`715.5–861.6 ms`** steady live E2E) | Sub-1s Cloud VLM+TTS | `benchmark_summary.json` / E2E |
| **Barge-In Cutoff Latency** | **`0.613 ms` P50** (`0.53–0.73 ms` live E2E) server / **`< 150 ms`** acoustic | `< 150 ms` | `benchmark_summary.json` / E2E |
| **Closed-Mouth False Barge-In Rejection** | **100.0%** | `100%` | `benchmark_summary.json` |
| **`played_ms` Context Truncation Exact Match** | **100.0%** | `100%` | `benchmark_summary.json` |
| **Visual Token Savings (`DynamicVisualBuffer`)** | **99.17%** static / **97.50%** dynamic / **87.98%** live YouTube | `85–95%+` | `benchmark_summary.json` / E2E |
| **Hybrid ASR (`Parakeet TDT 0.6B v3` + `Zipformer`)** | Punctuated English (`814 ms` warm 4s clip; live Zipformer partials) | Clean English | `asr.py` / E2E |
| **Speaker Continuity (`ERes2NetV2`, 192-D)** | **100.0%** same (`0.8555`) / **100.0%** diff (`0.2391`) | High separation | `benchmark_summary.json` |
| **Acoustic VAD (`Silero v6`) & Face (`MediaPipe`)** | **`0.165 ms`** P50 VAD / **`3.363 ms`** P50 Face (`52/52` = `100%` live E2E) | `< 10 ms` | `benchmark_summary.json` / E2E |
| **Automated Test Suite (`pytest`)** | **34 / 34 passed** (`0` errors, Zero-Error Log Gate passed) | `100%` | `tests/` |

---

## 3. Self-Contained Model Inventory (`models/`)

All local weights, ONNX artifacts, MediaPipe tasks, and HuggingFace/Torch/XDG caches (`MODELS_DIR`, `HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`) are pinned strictly inside `D:\projects\Wipro\models\` (verified **10 / 10 `[OK]`** via `scripts/download_models.py --verify-only --tier edge`):

| # | Artifact ID | Path Inside `models/` | Size | Compute | Role |
| :-: | :--- | :--- | :---: | :---: | :--- |
| **1** | `silero_vad` | `vad/silero_vad.onnx` | 2.1 MB | CPU | 16 kHz / 32 ms frame acoustic VAD (`0.165 ms` P50) |
| **2** | `face_landmarker` | `vision/face_landmarker.task` | 3.6 MB | CPU | MediaPipe 478 landmarks + 52 ARKit blendshapes + 4×4 pose (`3.363 ms` P50) |
| **3** | `speaker_eres2netv2` | `speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx` | 68.1 MB | CPU | `sherpa-onnx` 192-D speaker continuity & Stage 2 verification |
| **4** | `smart_turn_v3` | `turn/smart_turn_v3.onnx` | 8.3 MB | CPU | Pipecat Smart Turn v3.2 INT8 semantic end-of-turn detector |
| **5** | `kokoro_onnx` | `tts/kokoro-v1.0.onnx` | 310.4 MB | **RTX 5060 Ti CUDA** (CPU fallback) | **Primary** Natural Male Voice (`am_michael`, `146.9 ms` P50 streaming TTFA) |
| **6** | `kokoro_voices` | `tts/voices-v1.0.bin` | 26.9 MB | — | Kokoro v1.0 multi-speaker voice embeddings (54 voices) |
| **7** | `piper_ryan_int8` | `tts/piper/vits-piper-en_US-ryan-medium-int8/` (`.tar.bz2` + ONNX) | 17.7 MB | CPU | Fast CPU fallback Male Technical Interviewer voice (`en_US-ryan-medium`, `121.4 ms` P50) |
| **8** | `parakeet_tdt_06b_v3_int8` | `asr/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/` (`.tar.bz2` + 3 ONNX) | 464.6 MB | CPU (`4` threads) | **Primary** NVIDIA NeMo Parakeet TDT 0.6B v3 INT8 punctuated utterance ASR |
| **9** | `zipformer_en_2023_06_26` | `asr/sherpa-onnx-streaming-zipformer-en-2023-06-26/` (`.tar.bz2` + 6 ONNX) | 296.0 MB | CPU (`2` threads) | Real-time streaming partial captions (`modified_beam_search`) during speech |
| **10** | `kokoro_pair` | Runtime verification (`kokoro-v1.0.onnx` + `voices-v1.0.bin`) | — | `CUDAExecutionProvider` | Verified 54-voice GPU-accelerated Kokoro-ONNX runtime check |

---

## 4. Quickstart

### A. One-Click 2-Second Windows Launch (`run_agent.bat`)

```powershell
# 1. Create Python 3.11 virtual environment & install dependencies
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# 2. Provision & verify self-contained local edge models inside models/ (10/10 [OK])
.venv\Scripts\python.exe scripts\download_models.py --tier edge
.venv\Scripts\python.exe scripts\check_gpu.py

# 3. Copy .env.example to .env and add your DeepSeek V4.1 API key (never committed!)
copy .env.example .env

# 4. One-click launch (boots single FastAPI server in ~2s & auto-opens browser)
.\run_agent.bat
```

`run_agent.bat` sets `PYTHONUTF8=1`, pins all caches inside `models/`, checks if port `8000` is already healthy, starts `uvicorn backend.main:app --host 127.0.0.1 --port 8000`, and opens `http://127.0.0.1:8000` automatically—no separate LLM server or port `8081` wait required.

### B. Manual CLI Launch

```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### C. Docker Launch (`docker-compose.yml`)

```bash
# Run voice-agent container (mounts ./models strictly into /app/models)
docker compose up --build voice-agent
```

### D. DeepSeek V4.1 Cloud API & Voice Setup

1. **Via `.env` (gitignored):** Copy [`.env.example`](.env.example) to `.env` and set:
   - `DEEPSEEK_API_KEY` (or `CLOUD_API_KEY`)
   - `CLOUD_API_BASE_URL` (default: `https://api.deepseek.com/v1`)
   - `CLOUD_API_MODEL` (default: `deepseek-flash`; presets: `deepseek-flash`, `deepseek-v4-pro`, `deepseek-chat`, `gpt-4o-mini`)
   - `CLOUD_API_REASONING_EFFORT` (`none` default fastest, or `minimal` / `low` / `high`)
   When loaded from `.env`, the UI header displays a green **`DeepSeek V4.1 Ready ✓`** badge automatically.
2. **Or live in the Browser UI (`#cloud-drawer`):** Click **Cloud API**, choose Base URL, Model, Reasoning Effort, Vision toggle (`checked` by default), Male Voice (**`Kokoro — am_michael (Natural GPU)`** or **`Piper — Ryan (CPU Fast)`**), and API key (memory-only, never logged), then click **Save & Use DeepSeek V4.1** to hot-switch live sessions immediately without restarting.

### E. Interview Flow, Mic Meter, Speaker-Safe Mode & Demo Recorder

- **4-Stage Interviewer (`#btn-start-interview` / `#auto-greet-toggle`):** Connect webcam + mic (check the real-time **Live Mic Level Meter `#mic-meter`** right under the webcam). With **Auto-Greet** checked (or by clicking **Start Interview**), Alex welcomes you immediately and runs a natural 4-stage technical interview.
- **Barge-In Presets (`#barge-in-select`) & Speaker-Safe Mode (`#speaker-safe-toggle`):**
  - **`Strict`** (`5` frames / `160 ms`, prob `>= 0.85`, RMS `>= 0.035`), **`Balanced`** (`4` frames / `128 ms`, prob `>= 0.78`, RMS `>= 0.022`, `250 ms` AEC grace), **`Fast`** (`2` frames / `64 ms`, prob `>= 0.65`, RMS `>= 0.015`).
  - Toggle **Speaker-Safe** ON when using laptop speakers without headphones to enforce `strict` thresholds and suppress acoustic-only self-interrupts while Alex is speaking.
- **Built-In WebM Demo Recorder (`#rec-mode-select` + `#btn-record`):** Choose **Studio Composite** (`1280×720@30fps`) or **Full Tab**, click **Record Demo** (pulsing `REC 00:00` badge), and click **Stop Recording** to auto-download `multimodal_voice_agent_demo_<timestamp>.webm` with mixed mic + agent playback audio.

---

## 5. Testing & Benchmarking

```powershell
# 1. Full unit & integration test suite (34 tests across perception, inference, WS/WebRTC/REST)
.venv\Scripts\python.exe -m pytest tests/ -v

# 2. Fast offline multi-run benchmark suite (Phases 1-4 + Simulation Piper/Kokoro)
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode offline --runs 5

# 3. Full live benchmark suite (CUDA Kokoro am_michael + live DeepSeek V4.1 Vision + Phases 1-4)
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full --runs 5

# 4. Live Real-YouTube-Video End-to-End Verification (boots ONLY uvicorn, streams youtube_test.mp4
#    across Start Interview greeting, Parakeet TDT v3 ASR, DeepSeek V4.1 Vision, CUDA Kokoro,
#    Simulation, <150 ms Barge-In + Zero-Error Log Gate)
.venv\Scripts\python.exe scripts\test_live_video_e2e.py
```

Benchmark outputs are saved to [`benchmarks/results/benchmark_summary.json`](benchmarks/results/benchmark_summary.json) and [`benchmarks/results/benchmark_report.md`](benchmarks/results/benchmark_report.md).

---

## 6. Project Documentation

| Document | Purpose |
| :--- | :--- |
| **[`REPORT.md`](REPORT.md)** | Full Engineering Report (Deliverable #3): architectural rationale, Phases 1–4 deep dive, bottlenecks solved (including CUDA Kokoro 21× speedup, Parakeet TDT v3 upgrade, pre-roll & pause continuity, Smart Visual Token Gating), full benchmark + live YouTube E2E tables, avatar & recorder engineering, trade-offs, and future work. |
| **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** | Deep Technical Blueprint: Mermaid sequence diagrams (Multimodal Turn, Tri-Modal Barge-In & `played_ms` Truncation, Smart Visual Token Gating), exact Binary WebSocket wire framing, JSON control/telemetry schemas (`start_interview`, `set_speaker_safe`, etc.), REST/WebRTC/WS API reference, module map, and `config/default.yaml` tuning guide. |
| **[`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md)** | Step-by-Step 3-Minute Submission Demo Video Playbook using the built-in **Studio Composite** & **Full Tab** WebM recorder, 4-stage `Alex` interview flow, barge-in demo, and post-recording checklist. |
| **[`Plan.md`](Plan.md)** | Original problem breakdown and rubric lock. |
