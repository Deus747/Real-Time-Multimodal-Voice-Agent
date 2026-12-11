# Engineering Report: Real-Time Multimodal Voice Agent

> **Target Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (`16311 MiB` VRAM, Driver `616.64`, CUDA UMD `13.4`) + Local CPU Edge Modules  
> **Repository:** `D:\projects\Wipro` (100% self-contained local weights & caches in `models/`)

---

## 1. Problem Analysis & Design Objectives

Building a local real-time multimodal voice agent requires solving four coupled latency and state-consistency bottlenecks simultaneously:

1. **Continuous Ingestion Without Event-Loop Blocking:** Processing 16 kHz audio in 32 ms (512-sample) frames and 15 fps webcam frames concurrently without starving the asyncio transport loop.
2. **Visual Token Explosion:** Feeding raw 15 fps video directly into a multimodal LLM wastes thousands of visual tokens per second on static scenes and spikes prefill latency.
3. **Streaming First-Byte Latency (TTFAB < 500 ms):** Avoiding sequential wait barriers between ASR, VLM/Omni generation, and neural TTS.
4. **Sub-150 ms Interruption (Barge-In) & Context Reconciliation:** Rejecting background coughs/bystander chatter while instantly halting both audio generation and playback on genuine user speech, and truncating conversation history strictly to what the user actually heard (`played_ms`).

---

## 2. System Architecture & Key Design Decisions

### 2.1 Self-Contained Local Execution (`models/`)
`backend/config.py` (`ensure_local_model_env()`) and `scripts/download_models.py` pin `MODELS_DIR`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TRANSFORMERS_CACHE`, `TORCH_HOME`, and `XDG_CACHE_HOME` inside `<repo_root>/models/`, ensuring zero reliance on user-home caches and clean container volume mounting (`./models:/app/models`).

### 2.2 Phase 1 — Audio Perception (`backend/audio/`)
- **Acoustic VAD (`vad.py`):** Runs Silero VAD ONNX (`models/vad/silero_vad.onnx`, `CPUExecutionProvider`, 1 thread) on 32 ms 512-sample frames with automatic spectral/RMS energy fallback.
- **Streaming Local ASR (`asr.py`):** Runs `sherpa-onnx-streaming-zipformer-en-20M-2023-02-17` (`models/asr/`) directly in `SessionOrchestrator` (~2.5 ms per 32 ms frame), emitting live `user_transcript` partials while `USER_SPEAKING`, finalizing on EOU, and resetting cleanly on barge-in.
- **Speaker Continuity (`speaker_id.py`):** Uses 3D-Speaker ERes2NetV2 (`models/speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx`) via `sherpa-onnx` (`dim=192`) with EMA auto-enrollment and cosine similarity scoring (`same_speaker`, `uncertain`, `different_speaker`).
- **Semantic End-of-Turn (`turn_detector.py`):** Runs Pipecat Smart Turn v3.2 INT8 ONNX (`models/turn/smart_turn_v3.onnx`) fused with MediaPipe `mouth_closed` state so mid-thought pauses with an open mouth are held (`silence_ms_mouth_open: 450 ms`) while closed-mouth completions commit quickly (`silence_ms_mouth_closed: 120 ms`).

### 2.3 Phase 2 — Dynamic Visual Buffering & Face Features (`backend/vision/`)
- **Dynamic Visual Filter (`frame_filter.py`):** Downscales incoming frames to `384x384`, computes 64-bit `dHash` Hamming distance + grayscale SSIM + motion energy (with optional `MobileCLIP2-S0` semantic gate hook), and maintains a 3-keyframe ring buffer.
- **Face & Gaze Telemetry (`face_features.py`):** Runs MediaPipe `FaceLandmarker` (`models/vision/face_landmarker.task`) on a dedicated thread-affine worker to extract 478 3D landmarks, 52 ARKit blendshapes, 4x4 Euler head pose (`yaw`, `pitch`, `roll`), iris gaze direction, and inner-lip MAR + 150 ms lip motion variance (`mouth_closed`, `mouth_open`, `actively_speaking`), costing ~0 visual tokens.

### 2.4 Phase 3 — Pluggable Inference Engines (`backend/inference/`)
All engines implement the cancellable `InferenceEngine` ABC (`base.py`) emitting `AudioOutputChunk(epoch, pcm24k_bytes, text_delta, start_ms, end_ms, is_final)`:
- **`LFM3OmniEngine` (`lfm3_omni.py`):** Connects to local `llama-server` (`LiquidAI/LFM3-Omni-2B-Q8_0.gguf` + `mmproj-LFM3-Omni-2B-F16.gguf`, `--reasoning off`, `--parallel 2`).
  - *Persistent Warm `/v1/realtime` + Speculative Vision Cache:* Keeps a persistent WebSocket session open across turns (sending `session.update` once at `warmup()` so the system-prompt KV prefix stays hot) and runs an **Async Speculative Visual State Cache** (`update_visual_context`) over `/v1/chat/completions` on slot 1 during user speech, injecting `[VISUAL_SCENE: ...]` into `/v1/realtime` at turn-end for **135.8 ms P50 TTFAB**.
  - *Direct Multimodal HTTP SSE + Micro-Clause Piper TTS:* For unseen keyframes or HTTP-only mode, streams `/v1/chat/completions` through `ClauseSplitter(first_clause_words=4)` into `PiperONNXSynthesizer`, achieving **244.2 ms P50 / 352.7 ms P95 TTFAB**.
- **`AmphionDuplexEngine` (`amphion_duplex.py`):** Streams 80 ms full-duplex audio frames over WebSocket while dispatching Phase 2 keyframe summarization to an asynchronous non-blocking VLM bridge (`trigger_vision_bridge`) that injects `[SCENE]` updates without stalling the 80 ms duplex clock.
- **`CascadedEngine` (`cascaded.py`):** Overlaps `StreamingASREngine` (`sherpa-onnx` Zipformer-EN-20M, ~2.5 ms/32 ms frame) -> streaming VLM (`enable_thinking=False`) -> `ClauseSplitter(first_clause_words=4)` -> concurrent `asyncio.Queue` -> Male `PiperONNXSynthesizer` (`vits-piper-en_US-ryan-medium-int8`, windowed-sinc 22.05->24 kHz resampling + 3 ms cosine edge fades), achieving **203.8 ms P50 / 234.5 ms P95 TTFAB** on live `384x384` image+text turns (with `Kokoro-ONNX` and `NVIDIA Magpie TTS` also supported).
- **`CloudAPIEngine` (`cloud_api.py`):** OpenAI-compatible SSE streaming client (DeepSeek `https://api.deepseek.com/v1` / `deepseek-chat` or `deepseek-v4.1`) with runtime `configure()`, `reasoning_content` + `<think>...</think>` suppression via `StreamingThinkFilter`, live visual/face/speaker context injection, and concurrent Male Piper TTS.
- **`SimulationEngine` (`simulation.py`):** Deterministic zero-network engine producing context-aware replies using Male Piper ONNX (~124 ms mean TTFA) or formant speech synthesis with `<20 ms` `asyncio.CancelledError` teardown.

### 2.5 Phase 4 — Tri-Modal Barge-In & Context Reconciliation (`backend/barge_in/`, `backend/core/`)
- **Monotonic Epoch Guard:** Every audio packet and inference task carries `epoch`; stale packets are purged immediately (`purge_stale_epoch`) and dropped on both client `AudioWorklet` and server.
- **Two-Stage Tri-Modal Gate:**
  - *Stage 1:* Requires acoustic VAD onset + (`mouth_open` / lip motion OR `face_present == False` audio fallback). Visible closed-mouth background speech is suppressed (`suppressed_false_barge_in`). Confirmed triggers bump `epoch`, cancel active `InferenceEngine` tasks, and flush playback.
  - *Stage 2 (Async):* `ERes2NetV2` verifies `same_speaker` vs `different_speaker` on post-barge-in audio.
- **`played_ms` Context Truncation:** `ChunkAlignmentLedger` maps `(start_ms, end_ms)` audio intervals to text segments so `truncate_at_played_ms(epoch, played_ms)` retains only heard words + `[interrupted by user]`.

---

## 3. RTX 5060 Ti 16 GB Hardware Calibration Notes

During live bring-up with `llama.cpp` release `b13146` on the **RTX 5060 Ti (Blackwell `sm_120`, Driver `616.64`, CUDA UMD `13.4`)**:
- The CUDA `12.4` build (`models/bin/llama-server.exe`) does not ship native `sm_120` cubins, causing >25–60 s PTX-JIT stalls during initial model warmup.
- Provisioning the official `b13146` Windows Vulkan x64 build (`models/bin_vulkan/llama-server.exe --device Vulkan1 --parallel 2`) eliminates PTX-JIT stalls completely, loading `LFM3-Omni-2B-Q8_0.gguf` + `mmproj-LFM3-Omni-2B-F16.gguf` into **3,357 MiB / 16,311 MiB VRAM** (~20.6% VRAM utilization, leaving ~12.9 GB free) with **43.2 tok/s** decode speed.
- Passing `--parallel 2` is essential when combining a persistent `/v1/realtime` WebSocket session (which holds slot 0) with concurrent `/v1/chat/completions` speculative visual indexing on slot 1.

---

## 4. Measured Benchmark Results (`benchmarks/results/benchmark_summary.json`)

All results below were measured on `D:\projects\Wipro` (`--mode full --runs 10`, N=10 multi-turn runs per Phase 3/4 benchmark after warmup; hardware: NVIDIA GeForce RTX 5060 Ti 16 GB, `llama.cpp b13146` Vulkan1 backend, local CPU edge models).

### 4.1 Phase 1: Audio Perception (CPU)

| Module | Backend | Measured Result |
| :--- | :--- | :--- |
| **Acoustic VAD** (144 x 32 ms frames) | `silero_v6` (`silero_vad.onnx`) | **P50: 0.303 ms**, **P95: 0.801 ms**, Mean: 0.363 ms (87.5% speech detection) |
| **Speaker Continuity** (Kokoro `af_heart` vs `am_michael`) | `sherpa_eres2netv2` (`dim=192`) | Same-speaker mean: **0.8261 (`100.0%` acc)** vs Different-speaker mean: **0.2769 (`100.0%` sep)** across 9+9 active windows |
| **Semantic EOU** (20 evaluations) | `smart_turn_v3` (`smart_turn_v3.onnx`) | **P50: 80.842 ms**, **P95: 109.195 ms** (100% closed-mouth EOU, 100% open-mouth pause hold) |

### 4.2 Phase 2: Dynamic Visual Buffering & Face Features (CPU)

| Stage | Frame Drop % | Est. Visual Token Savings | Scene-Change Recall | Latency (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: |
| **Static Webcam** (30 frames) | **96.67%** (29/30 dropped) | **99.17%** (`30,720 -> 256` tokens) | N/A | < 2.0 ms |
| **Dynamic Scenes** (40 frames, 4 distinct scenes) | **90.00%** (36/40 dropped) | **97.50%** (`40,960 -> 1,024` tokens) | **100.0%** (4/4 scenes) | **13.485 ms / 18.877 ms** |
| **MediaPipe FaceLandmarker** (20 frames) | N/A | ~0 visual tokens | N/A | **5.022 ms / 7.341 ms** |

### 4.3 Phase 3: Streaming Inference Engine Comparison (`N = 10` runs each, `< 500 ms` Target)

| Engine Profile | Modality | Mean TTFAB | P50 TTFAB | P95 TTFAB | P99 TTFAB | Mean Turn Total |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `simulation_formant` | Vision + Text -> Speech | 40.933 ms | **42.858 ms** | **43.880 ms** | 43.961 ms | 44.810 ms |
| `lfm3_omni_realtime_warm` (RTX 5060 Ti) | Vision (Cached) + Text -> Speech | 805.672 ms | **151.245 ms** | 3751.062 ms | 6091.432 ms | 1815.876 ms |
| `cascaded_vlm_piper` (RTX 5060 Ti VLM + Piper INT8) | Vision + Text -> Speech | 207.410 ms | **203.819 ms** | **234.513 ms** | 235.500 ms | 344.659 ms |
| `lfm3_omni_http_piper` (RTX 5060 Ti HTTP + Piper INT8) | Vision + Text -> Speech | 269.007 ms | **238.849 ms** | **414.062 ms** | 454.786 ms | 427.061 ms |

*(Historical unoptimized baseline prior to Phase 3 TTS optimization: CPU FP32 `kokoro-v1.0.onnx` added ~3.3 s per clause, yielding `3649.5 ms` P50 for `cascaded_vlm_kokoro`, `4135.6 ms` P50 for `lfm3_omni_multimodal`, and `12219.4 ms` P50 for full-utterance `simulation_kokoro`.)*

### 4.4 Phase 4: Tri-Modal Barge-In & Context Reconciliation (`N = 10` runs)

| Metric | Measured Result | Target |
| :--- | :---: | :---: |
| **Barge-In Cutoff Latency (P50 / P95 / Max)** | **0.132 ms / 0.181 ms / 0.191 ms** | `< 150 ms` |
| **Closed-Mouth False Barge-In Rejection** | **100.0%** | `100%` |
| **`played_ms` Context Truncation Accuracy** | **100.0%** | `100%` |

---

## 5. Bottleneck Analysis & Trade-offs

1. **Piper INT8 + Micro-Clause Splitting (`203.8 ms` P50 / `234.5 ms` P95 TTFAB):**  
   Replacing CPU FP32 Kokoro (~3.3 s/clause) with `PiperONNXSynthesizer` (`vits-piper-en_US-lessac-medium-int8`, `87–120 ms` CPU synthesis) and flushing the very first clause after 4 words (`ClauseSplitter(first_clause_words=4)`) dropped `CascadedEngine` multimodal TTFAB by **17.9x** (`3649.5 ms -> 203.8 ms` P50), hitting well under the 500 ms budget even on P99 (`235.5 ms`) with `384x384` JPEG vision inputs.
2. **Persistent Warm `/v1/realtime` vs. Occasional Long-Tail Outlier:**  
   Keeping one warm `/v1/realtime` WebSocket open with speculative `[VISUAL_SCENE]` caching cut `LFM3-Omni-2B` P50 TTFAB from `1150.8 ms` to **151.2 ms** (min `143.9 ms`). However, 1 of 10 runs hit a `6676.5 ms` outlier (`P95 = 3751.1 ms`) due to long audio generation / context re-evaluation inside `llama.cpp` `/v1/realtime`, whereas `cascaded_vlm_piper` (`234.5 ms` P95) and `lfm3_omni_http_piper` (`414.1 ms` P95) remained tightly bounded below 455 ms across all 10 runs.
3. **ERes2NetV2 Active-Speech Window Calibration (`0.1816 -> 0.8261` cosine, `100%` accuracy):**  
   Earlier 320 ms sliding windows without VAD gating fed short unvoiced consonants/pauses into `ERes2NetV2` and risked seeding enrollment on a 320 ms fragment (`0.18–0.30` cosine). Requiring `>= 1.0 s` of active speech before initial enrollment, gating out silence frames (`RMS < 0.005`), and evaluating every 320 ms hop over a rolling `1.2 s` speech buffer raised same-speaker cosine to **0.8261 (`100.0%` accuracy)** vs **0.2769 (`100.0%` separation)** for a distinct voice (`am_michael`).

---

## 6. Interactive 2D Male Technical Interviewer Avatar, Anti-Stutter Audio & HUD Face Tracker

The browser HUD (`frontend/`, launched via `run_agent.bat` or `uvicorn backend.main:app`) integrates a 60 FPS HTML5 Canvas 2D **AI Technical Interviewer** (`frontend/avatar.js`) backed by 6 pixel-aligned 512x512 JPEG (`q=90`) Nano Banana male interviewer portraits in `frontend/assets/avatar/` (`neutral.jpg`, `blink.jpg`, `mouth_mid.jpg`, `mouth_open.jpg`, `eyes_left.jpg`, `eyes_right.jpg`, ~30–33 KB each) paired with the `en_US-ryan-medium` Male Piper voice:

- **Calibrated Feathered Region Compositing:** Uses an offscreen scratch canvas with soft elliptical alpha masks so eyes and mouth animate independently and simultaneously without seams:
  - **Eye Band (`center=(0.50, 0.382)`, `rx=0.175`, `ry=0.055`):** Blends `neutral` <-> `eyes_left` / `eyes_right` tracking MediaPipe `FaceLandmarker` user gaze/head yaw (with natural idle micro-saccades) and overlays 150 ms blinks (`blink.jpg`) every 3.0–5.5 s plus reactive barge-in blinks.
  - **Mouth Band (`center=(0.50, 0.545)`, `rx=0.115`, `ry=0.060`):** Spring-damped lip-sync driven by 16 ms `agentRms` updates from `frontend/worklets/playback-processor.js` (`neutral` -> `mouth_mid` -> `mouth_open`), snapping cleanly closed on `<150 ms` barge-in.
- **Anti-Stutter Audio/Video Pipeline & Sci-Fi HUD Face Tracker:**
  - `playback-processor.js` runs continuous fractional-phase linear resampling (`24,000 Hz -> globalThis.sampleRate`) with a 10 s ring buffer and 60 ms jitter pre-buffer (`stream_end` drain + 2 ms fade-in / 2.5 ms ramp-down), while `capture-processor.js` performs fractional-box anti-aliasing decimation to `16 kHz`.
  - `SessionOrchestrator` uses a latest-frame-wins (drop-oldest) vision worker so MediaPipe never blocks audio/VAD, and `frontend/app.js` renders a 60 FPS smoothed Sci-Fi HUD Face Tracker (corner-bracket `bbox`, iris crosshairs, nose-tip 3D gaze vector, pulsing lip polygon + `jaw_open` meter) aligned to the mirrored webcam feed.
- **Hooks & Interactive Demo:** Exposed via `window.AgentAvatarHooks = { onAgentRms, onFaceState, onAgentState }`, with a state aura ring (`IDLE`, `USER_SPEAKING`, `AGENT_SPEAKING`, `BARGE_IN`), live `Eyes` / `Mouth` sub-badges, and a 4-second **Test Avatar** (`#btn-test-avatar`) button for immediate verification without mic/webcam hardware.

---

## 7. Future Work

- **GPU-Accelerated Kokoro / Magpie TTS:** Upgrade `onnxruntime-gpu` / Magpie TTS once host CUDA 13.5+ alignment is installed so high-prosody Kokoro-82M also synthesizes in `<80 ms` on GPU.
- **Upstream `llama.cpp` `/v1/realtime` `input_image` Support:** Once upstream `llama-server` supports direct `input_image` items inside `/v1/realtime`, remove the speculative HTTP visual indexer hop for single-pass native video+audio -> speech.
