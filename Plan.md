# Plan: Real-Time Multimodal Voice Agent (Sub-500ms Video-to-Speech Streaming)

> **Status:** Planning & Architecture Lock (No application code written yet)  
> **Target Hardware:** NVIDIA RTX 5060 Ti 16GB (eGPU) + Local CPU Edge Modules  
> **Git Remote (`origin`):** `https://github.com/Deus747/Real-Time-Multimodal-Voice-Agent.git` (`main` initialized locally)

---

## 1. Objective & Evaluation Rubric Alignment

Build a 100% local, open-weight, event-driven streaming multimodal voice agent that ingests continuous webcam video and microphone audio over WebRTC/WebSockets, maintains active multi-turn conversational & visual context, streams synthesized speech back with **TTFAB < 500 ms**, and handles mid-utterance user interruptions (barge-in) with **< 150 ms cancellation** of both generation and playback.

| Evaluation Area | Target Implementation | Points |
| :--- | :--- | :---: |
| **Phase 1: Ingestion & VAD** | WebRTC (`aiortc` + `RTCDataChannel`) + Binary WS fallback, `AudioWorklet` + WebRTC AEC, `TEN VAD` (`Silero v6` fallback), `ERes2NetV2` Speaker Continuity, `Smart Turn v3` EOU | 15 |
| **Phase 2: Dynamic Visual Buffering** | Multi-stage CV gatekeeper (`dHash` + SSIM/Motion + optional `MobileCLIP2`), token-budgeted keyframe ring buffer, `MediaPipe FaceLandmarker` (gaze, head pose, mouth open/closed, AV-VAD) | 15 |
| **Phase 3: Pipelined Inference (VLM + TTS / Full-Duplex)** | Pluggable engine supporting: **(A)** `AmphionLive-1.0-0.6B` (smallest 80ms full-duplex speech model) + Async Visual Context Bridge (`LFM3-VL-2B` / `Qwen3-VL-4B`), **(B)** `Liquid AI LFM3-Omni-2B` (smallest native Video+Audio->Speech omni, `Q8_0` via `llama.cpp`), and **(C)** Cascaded VLM+TTS (`Nemotron 3.5 ASR` + VLM + `Magpie TTS` / `Kokoro-82M`) for A/B benchmarking | 25 |
| **Phase 4: Interruption (Barge-In)** | `<150ms` Tri-Modal Barge-In (Acoustic VAD + Mouth/Lip Motion + Async Voiceprint Check), monotonic `epoch` IDs, `AudioWorklet` instant ramp-down flush, `played_ms` playback ledger & exact history truncation | 15 |
| **System Architecture** | Clean decoupled async event bus (`asyncio.Queue` pipelines separating transport, perception, state, inference, rendering, telemetry) | 15 |
| **Docs, Profiling & Reproducibility** | Automated multi-run benchmark harness (P50/P95/P99), deterministic offline simulation mode, live telemetry HUD, scripts/Docker, demo video guide, final engineering report | 15 |
| **Total** | | **100** |

---

## 2. Model Lineup & Hardware Allocation (RTX 5060 Ti 16GB + CPU)

All lightweight perception/gating models run on **CPU** (zero GPU contention, <15 ms total overhead), leaving the **16 GB VRAM** dedicated to ultra-low-latency multimodal inference.

| # | Role | Primary Model | Fallback / Alternative | Footprint | Compute | Latency Target |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: |
| **1a** | **Acoustic VAD** | **TEN VAD** | Silero VAD v6 (ONNX) | ~306 KB / 2 MB | CPU | < 1 ms / 32ms frame |
| **1b** | **Speaker Continuity ("Same Voice?")** | **3D-Speaker `ERes2NetV2`** (`sherpa-onnx`) | `CAM++` (27 MB) / `Streaming Sortformer` | ~68 MB | CPU | 5–15 ms / window |
| **2** | **Semantic End-of-Turn (EOU)** | **Smart Turn v3** (ONNX INT8) | Tuned adaptive silence + MAR closure | ~8 MB | CPU | 12–65 ms |
| **3a** | **Dynamic Visual Filter** | **`dHash` + SSIM / Motion Energy** | + Optional `MobileCLIP2-S0` semantic gate | 0 MB / ~45 MB | CPU | < 2 ms (<10 ms w/ CLIP) |
| **3b** | **Face / Gaze / Mouth Detection** | **MediaPipe `FaceLandmarker`** (478 pts + 52 blendshapes + pose) | Graceful audio-only fallback when occluded | ~3.8 MB | CPU | 3–8 ms / frame |
| **4a** | **Smallest Full-Duplex Speech Model (Audio)** | **`AmphionLive-1.0-0.6B`** (`Qwen3-0.6B` Thinker + `AmphionLive-1.0-Talker`, 80ms duplex clock) | `AmphionLive-1.0-1.7B` | ~2–3 GB VRAM | RTX 5060 Ti 16GB | **80 ms duplex clock** (native barge-in & backchannels) |
| **4b** | **Smallest Native Video+Audio Omni Model** | **Liquid AI `LFM3-Omni-2B`** (`Q8_0` GGUF via `llama.cpp`) | `MiniCPM-o 4.5` (Omni-Flow, <12 GB) | ~4.5 GB VRAM | RTX 5060 Ti 16GB | **120–200 ms TTFA** |
| **4c** | **Vision Bridge / Cascaded VLM + TTS** | `LFM3-VL-2B` / `Qwen3-VL-4B` / `Gemma 4 E4B` + `NVIDIA Magpie TTS (357M)` | `Moonshine Streaming` + `Kokoro-82M` (CPU/ONNX) | ~4–8 GB VRAM | RTX 5060 Ti 16GB | **250–450 ms TTFAB** |

> **eGPU Optimization Notes:**
> - Keep model weights pinned in VRAM (`llama-server` persistent process, `--reasoning off`) so zero weight transfers cross the Thunderbolt/USB4 bus during turns.
> - Downscale video frames to `384×384` JPEG (~15–25 KB) before host-to-device transfer (<1–2 ms).

---

## 3. High-Level Event-Driven Architecture

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                         BROWSER CLIENT (HTML5 / JS)                          │
│  Webcam (640x480@15fps) + Mic (16kHz PCM, echoCancellation=true)             │
│  AudioWorklet (Capture 32ms frames + Playback 24kHz ring buffer & <3ms flush)│
│  Live Telemetry HUD (TTFAB waterfall, Gaze/Mouth, Speaker ID, Keyframe strip)│
└───────────────┬──────────────────────────────────────────────▲───────────────┘
                │ WebRTC (aiortc: Video + Audio + DataChannel) │ 24kHz PCM + Epoch
                │        [or Binary WebSocket fallback]        │ + Telemetry JSON
┌───────────────▼──────────────────────────────────────────────┴───────────────┐
│                   DECOUPLED ASYNC EVENT BUS (Python / FastAPI)               │
│                                                                              │
│  ┌──────────────────────────────┐      ┌──────────────────────────────────┐  │
│  │ PHASE 1: AUDIO PERCEPTION    │      │ PHASE 2: VISUAL PERCEPTION       │  │
│  │ • TEN VAD / Silero v6 (<1ms) │      │ • Dynamic Visual Filter          │  │
│  │ • ERes2NetV2 Voiceprint      │      │   (dHash + SSIM/Motion + Budget) │  │
│  │   (same_speaker / bystander) │      │ • MediaPipe FaceLandmarker       │  │
│  │ • Smart Turn v3 (EOU)        │      │   (Gaze, Yaw/Pitch, Mouth/MAR)   │  │
│  └──────────────┬───────────────┘      └───────────┬───────────────┬──────┘  │
│                 │                                  │ (Lip/Gaze)    │ (Frames)│
│                 ▼                                  ▼               │         │
│  ┌───────────────────────────────────────────────────┐             │         │
│  │ PHASE 4: TRI-MODAL AV-VAD & BARGE-IN CONTROLLER   │             │         │
│  │ • Monotonic Epoch Counter (drops zombie packets)  │             │         │
│  │ • Stage 1 (<100ms): VAD + Mouth Open -> Flush     │             │         │
│  │ • Stage 2 (~350ms): ERes2NetV2 Speaker Verify     │             │         │
│  │ • Playback Ledger -> played_ms History Truncation │             │         │
│  └──────────────────────────┬────────────────────────┘             │         │
│                             ▼                                      ▼         │
│  ┌────────────────────────────────────────────────────────────────────────┐  │
│  │ PHASE 3: CONVERSATION CONTEXT + PLUGGABLE INFERENCE ENGINE             │  │
│  │ • Multi-Turn Context Manager (truncated history + face/speaker tags)   │  │
│  │ • Engine A (Primary): LFM3-Omni-2B via llama.cpp (/v1/realtime)        │  │
│  │ • Engine B (Cascaded): Streaming ASR -> VLM -> Clause Splitter -> TTS  │  │
│  │ • Engine C (Simulation): Deterministic Replay Engine (offline testing) │  │
│  └────────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Detailed Phase-by-Phase Execution Plan

### Phase 1: Streaming Ingestion, VAD, Speaker Continuity & Turn-Taking
1. **Full-Duplex Transport Layer:**
   - Primary WebRTC endpoint (`POST /webrtc/offer`) via `aiortc` receiving live video + audio tracks and bidirectional `RTCDataChannel` for <10ms control/barge-in/telemetry events.
   - Binary WebSocket fallback (`/ws/stream`) wired to the exact same internal async queues (`audio_in_q`, `video_in_q`, `control_q`, `audio_out_q`).
2. **Client `AudioWorklet` Pipeline:**
   - Captures 16 kHz mono Int16 PCM in 32ms (512-sample) frames with browser-native `echoCancellation: true`, `noiseSuppression: true`, `autoGainControl: true`.
   - Separate playback `AudioWorklet` for 24 kHz PCM streaming that tracks exact `played_samples` -> `played_ms` and supports instant 2–3ms soft ramp-down flush on `epoch` change.
3. **Acoustic VAD (`TEN VAD` + `Silero v6` fallback):**
   - Processes every 32ms frame in <1ms; maintains speech state machine (`IDLE`, `USER_SPEAKING`, `PAUSE_EVAL`, `AGENT_SPEAKING`, `INTERRUPTED`).
4. **Speaker Continuity Tracker (`ERes2NetV2` via `sherpa-onnx`):**
   - Auto-enrolls primary speaker voiceprint on first 0.5–1.0s of verified speech (smoothed via EMA).
   - Evaluates sliding speech windows every ~300ms: outputs `same_speaker_continuing` (`sim >= 0.55`), `uncertain`, or `different_speaker_detected` (`sim < 0.45`).
5. **Semantic End-of-Turn (`Smart Turn v3`):**
   - Invoked on brief VAD silence (~100–150ms) to distinguish finished turns from mid-thought pauses in 12–65ms, fused with `mouth_closed` visual cue.

### Phase 2: Dynamic Visual Buffering, Token Optimization & Face Feature Detection
1. **Multi-Stage Dynamic Visual Filter (`DynamicVisualBuffer`):**
   - **Stage 1 (Spatial Downscaling):** Resize incoming frames to `384×384` (caps VLM visual tokens vs. 1080p).
   - **Stage 2 (Temporal Deduplication):** Compute 64-bit `dHash` Hamming distance + grayscale motion energy / SSIM delta (<2ms CPU). Drop static/redundant frames (target **85–95% frame & token reduction**).
   - **Stage 3 (Optional Semantic Gate):** `MobileCLIP2-S0` cosine similarity check against the last retained keyframe for semantic novelty.
   - **Stage 4 (Token-Budgeted Ring Buffer):** Maintains up to `K` (default 3) salient keyframes with timestamps, change scores, and estimated visual token counts; tracks live `frames_received`, `frames_kept`, `compression_ratio`, and `tokens_saved`.
2. **Real-Time Face Feature Module (`MediaPipe FaceLandmarker`):**
   - Runs in `LIVE_STREAM` mode (~3–8ms CPU) extracting 478 3D landmarks, 52 ARKit blendshapes, and 4×4 head pose matrix.
   - Computes structured per-frame state (costing ~0 visual tokens):
     - **Gaze & Head Pose:** `yaw`, `pitch`, `roll`, iris/eyeLook vectors -> `looking_at_camera`, `looking_left/right/up/down`, `user_away`.
     - **Mouth & Lip Activity:** `jawOpen`, inner-lip **MAR**, and 150ms lip-motion variance -> `mouth_closed`, `mouth_open`, `actively_speaking`.
     - **Micro-Cues:** `face_present`, `eyes_closed`, `smiling`, `brow_furrowed`.
   - Feeds compact context tags (`[User: looking_at_camera, mouth_open, same_speaker]`) to the orchestrator and AV-VAD fusion gate.

### Phase 3: Pipelined Streaming Inference (Full-Duplex + Omni + Cascaded)
1. **Clean Pluggable `InferenceEngine` Interface:**
   - **`AmphionLiveDuplexEngine` (Smallest Full-Duplex + Live Vision Bridge):** Runs `AmphionLive-1.0-0.6B` (80ms full-duplex listen/speak/barge-in + backchannels) paired with an asynchronous Phase 2 Visual State Bridge (`LFM3-VL-2B` / `Qwen3-VL-4B` summarizing salient keyframes + MediaPipe gaze/mouth state into real-time context & async visual tool calls).
   - **`LFM3OmniEngine` (Smallest Native Video+Audio Omni):** Streams 16 kHz user audio + buffered keyframes + compact face/speaker context directly to local `llama-server` (`LFM3-Omni-2B` `Q8_0`, `--reasoning off`) and yields 24 kHz PCM chunks + interleaved text tokens (~120–200ms TTFA).
   - **`CascadedVLMTTSPipeline` (Benchmark Comparison):** Overlaps streaming ASR (`Nemotron 3.5 ASR` / `Moonshine`) -> streaming VLM (`Qwen3-VL-4B` / `Gemma 4 E4B` / `LFM3-VL-2B` with thinking disabled) -> punctuation/clause chunker -> streaming TTS (`NVIDIA Magpie TTS` / `Kokoro-82M`).
   - **`SimulationEngine` (Offline Reproducible Testing):** Deterministic mock/replay engine exercising the full transport, VAD, visual buffer, chunk streaming, and barge-in cancellation paths with zero GPU/model downloads required.
2. **Multi-Turn Context Manager:**
   - Retains sliding conversational turns, visual keyframe metadata, and interruption markers while bounding total context window size to prevent latency drift over long sessions.
3. **TTFAB Profiling Instrumentation:**
   - High-resolution `time.perf_counter_ns()` timestamps at every stage boundary (`t_vad_eou`, `t_turn_commit`, `t_vlm_first_token`, `t_tts_first_audio`, `t_client_first_play`).

### Phase 4: Interruption Handling (<150ms Barge-In) & Context Reconciliation
1. **Monotonic Epoch Guard:** Every outbound audio chunk & text delta carries `epoch`; client and server drop any packet with `epoch != active_epoch`.
2. **Two-Stage Tri-Modal Barge-In:**
   - **Stage 1 (<80–110 ms):** Acoustic VAD onset + MediaPipe `mouth_open / lip_motion` (suppresses false barge-in when `face_present && mouth_closed`; auto-falls back to audio-only when `face_present == False`). Immediately flushes client `AudioWorklet` (2–3ms soft ramp) and sends `{ type: "barge_in", epoch, played_ms }` over `RTCDataChannel`.
   - **Server Cancellation:** Immediately calls `.cancel()` on in-flight inference/TTS `asyncio.Task`s, aborts active `llama-server` stream, and clears outbound queues.
   - **Stage 2 (~300–400 ms, async):** `ERes2NetV2` verifies `same_speaker` vs. `different_speaker` to guard conversation state against bystander hijack.
3. **Playback-Clock Context Reconciliation:**
   - Server maintains a `ChunkAlignmentLedger` mapping cumulative audio timestamps (`start_ms`, `end_ms`) to text segments.
   - On `barge_in(played_ms)`, truncates the assistant's turn strictly to heard content + `[interrupted by user]`, discards unheard tail tokens, preserves KV-prefix cache up to the turn boundary, and incorporates any newly buffered Phase 2 keyframes for seamless mid-sentence topic/object shifts.

### Phase 5: Benchmarking, Telemetry HUD & Submission Deliverables
1. **Live Web Telemetry Dashboard:**
   - Webcam overlay (face gaze vector, yaw/pitch, mouth state badge, speaker continuity badge), live VAD/AV-VAD waveform, visual keyframe buffer strip (kept vs. dropped % + tokens saved), latency waterfall (TTFAB + stage breakdown), and live barge-in log.
2. **Automated Multi-Run Benchmark Suite (`benchmarks/run_benchmarks.py`):**
   - Runs $N \ge 20$ automated turns + programmed mid-speech barge-in injections + background-noise/closed-mouth negative tests + static-vs-dynamic video sequences.
   - Outputs structured JSON + CSV + Markdown tables:
     - **TTFAB** (`P50`, `P95`, `P99`, Mean) — Target `< 500 ms`
     - **Barge-In Cutoff Latency** (`P50`, `P95`, Max) — Target `< 150 ms`
     - **Visual Filtering Efficiency** (Frame Drop %, Estimated Visual Token Savings %, Scene-Change Recall)
     - **AV-VAD + Speaker Continuity** (False Barge-In Rejection Rate under background noise / closed mouth / second speaker)
     - **Context Truncation Accuracy** (% exact match to `played_ms`)
3. **Reproducibility & Final Deliverables:**
   - `README.md` (clear architecture diagrams, one-command setup, hardware notes)
   - `scripts/` (model download helper, `llama-server` launcher for 5060 Ti 16GB, benchmark runner) + `Dockerfile` / `docker-compose.yml`
   - `REPORT.md` (full technical report of design, trade-offs, benchmarks, Omni vs. Cascaded comparison)
   - Demo recording checklist & deterministic simulation script for the demo video.

---

## 5. Planned Repository Structure

```text
D:\projects\Wipro\
├── Plan.md                         # This architecture & implementation plan
├── README.md                       # Setup, usage, architecture, quickstart
├── REPORT.md                       # Final technical report & benchmark analysis
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Reproducible container setup
├── config/
│   └── default.yaml                # Hardware profiles (5060ti_omni, 5060ti_cascaded, sim)
├── backend/
│   ├── main.py                     # FastAPI app, WebRTC (/webrtc/offer) & WS (/ws/stream)
│   ├── core/
│   │   ├── events.py               # Typed event schemas & monotonic epoch primitives
│   │   ├── bus.py                  # Decoupled asyncio queue event bus
│   │   ├── session.py              # Per-client session state machine & orchestrator
│   │   ├── context.py              # Multi-turn history + played_ms truncation ledger
│   │   └── telemetry.py            # Nanosecond profiler & P50/P95/P99 aggregator
│   ├── audio/
│   │   ├── vad.py                  # TEN VAD + Silero VAD v6 wrapper
│   │   ├── speaker_id.py           # ERes2NetV2 speaker continuity / verification
│   │   └── turn_detector.py        # Smart Turn v3 EOU detector
│   ├── vision/
│   │   ├── frame_filter.py         # dHash + SSIM/Motion + optional MobileCLIP2 ring buffer
│   │   └── face_features.py        # MediaPipe FaceLandmarker (gaze, pose, mouth/MAR)
│   ├── barge_in/
│   │   └── controller.py           # Tri-modal AV-VAD fusion + Stage 1/2 cancellation
│   └── inference/
│       ├── base.py                 # Abstract InferenceEngine protocol
│       ├── amphion_duplex.py       # AmphionLive-1.0-0.6B (80ms full-duplex) + Async Vision Bridge
│       ├── lfm3_omni.py            # Liquid AI LFM3-Omni-2B (llama.cpp /v1/realtime)
│       ├── cascaded.py             # Streaming ASR + VLM + Clause Splitter + TTS
│       └── simulation.py           # Deterministic offline simulation engine
├── frontend/
│   ├── index.html                  # Live Multimodal Agent UI + Telemetry HUD
│   ├── app.js                      # WebRTC / WS client, overlay renderer, HUD charts
│   ├── styles.css                  # Clean real-time control room dashboard UI
│   └── worklets/
│       ├── capture-processor.js    # 16kHz 32ms PCM capture AudioWorklet
│       └── playback-processor.js   # 24kHz ring-buffer playback + <3ms flush + played_ms
├── benchmarks/
│   ├── run_benchmarks.py           # Multi-run TTFAB, Barge-In, Visual Filter, Context tests
│   └── fixtures/                   # Synthetic/deterministic audio+video test generators
└── scripts/
    ├── download_models.py          # Fetches ONNX / MediaPipe / GGUF weights
    └── start_lfm3_server.ps1       # Launches llama-server optimized for RTX 5060 Ti 16GB
```

---

## 6. Latency & VRAM Budgets

### TTFAB Budget (< 500 ms Target — Primary `LFM3-Omni-2B` on RTX 5060 Ti 16GB)
| Stage | Budget |
| :--- | :---: |
| Audio capture frame + WebRTC/WS transit | ~20–35 ms |
| TEN VAD silence trigger + Smart Turn v3 EOU | ~80–120 ms |
| `LFM3-Omni-2B` (`Q8_0`) first 24 kHz audio chunk | ~120–200 ms |
| Outbound transport + `AudioWorklet` playback start | ~15–30 ms |
| **Total Expected TTFAB** | **~235–385 ms** (Target: **< 500 ms**) |

### Barge-In Cutoff Budget (< 150 ms Target)
| Stage | Budget |
| :--- | :---: |
| 32ms PCM frame capture + TEN VAD (<1ms) + MediaPipe lip check (cached <5ms) | ~35 ms |
| 2-frame onset confirmation (anti-click) | ~32 ms |
| Client `AudioWorklet` ramp-down flush + `RTCDataChannel` cancel dispatch | ~5–15 ms |
| Server `asyncio.Task` cancellation + `llama-server` abort | ~10–25 ms |
| **Total Expected Barge-In Cutoff** | **~82–107 ms** (Target: **< 150 ms**) |

### VRAM Budget (16 GB RTX 5060 Ti)
- **Full-Duplex + Vision Bridge Mode:** `AmphionLive-1.0-0.6B` + Talker (~2.5–3.5 GB) + `LFM3-VL-2B` / `Qwen3-VL-4B` (~2.5–4.5 GB) = **~5.5–8 GB VRAM** (~8+ GB free!)
- **Native Video+Audio Omni Mode:** `LFM3-Omni-2B` (`Q8_0`) + KV cache = **~4.5–5.5 GB VRAM** (~10.5 GB free!)
- **Cascaded Benchmark Mode:** `Nemotron 3.5 ASR (0.6B)` (~1.3 GB) + `Qwen3-VL-4B` / `Gemma 4 E4B` (~4.5 GB) + `Magpie TTS (357M)` (~1.5 GB) = **~7.5–8.5 GB VRAM** (~7.5 GB free!)

---

## 7. Open Items Before Starting Phase 1 Implementation

- [x] **Git Repository Linked:** `https://github.com/Deus747/Real-Time-Multimodal-Voice-Agent.git` (`origin` configured locally on `main`).
- [ ] **Pick Default Primary Engine:**
  - **Mode A:** `AmphionLive-1.0-0.6B` (80ms full-duplex speech) + Async Vision Bridge (`LFM3-VL-2B` / `Qwen3-VL-4B`)
  - **Mode B:** `Liquid AI LFM3-Omni-2B` (single-model native Video + Audio -> Speech)
  - *(Both will be pluggable in the repo; just choose which one is the default!)*
- [ ] **Green Light:** Confirm `Plan.md` to begin Phase 1 implementation.
