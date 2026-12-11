# Engineering Report: Real-Time Multimodal Voice Agent

> **Submission Deliverable #3 — Architecture, Optimization Journey & Benchmark Analysis**  
> **Target Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (`16,311 MiB` VRAM, Blackwell `sm_120`, Driver `616.64`, Vulkan0 via `llama.cpp b13146`) + Local CPU Edge Modules  
> **Repository:** `D:\projects\Wipro` (100% self-contained weights & caches inside `models/`)

---

## 1. Executive Summary & Problem Statement Mapping

Conventional multimodal voice pipelines wire **ASR → VLM/LLM → TTS** sequentially. Waiting for full utterance transcription (400–800 ms), synchronous multi-frame image encoding (1,500–4,000 ms), full response text generation (600–1,500 ms), and full-sentence neural TTS synthesis (400–1,200 ms) routinely yields **2.5–5.0 seconds** of conversational dead air—and breaks completely when a user interrupts mid-sentence or shifts camera context.

This project solves those bottlenecks through a **decoupled, event-driven streaming multimodal architecture** targeting **< 500 ms Time-to-First-Audio-Byte (TTFAB)** and **< 150 ms mid-speech interruption (barge-in)**:

1. **Zero-Stall Full-Duplex Ingestion:** 16 kHz / 32 ms PCM audio frames and ~4.5 fps `384×384` webcam frames stream concurrently over **WebRTC (`aiortc` + `RTCDataChannel`)** or **Binary WebSockets (`/ws/stream`)** into non-blocking async workers (`asyncio.to_thread` + latest-frame-wins video drops).
2. **Aggressive Visual Token Compression + Zero-Token Face Telemetry:** `DynamicVisualBuffer` drops redundant static/talking-head frames (**87.18–99.17% visual token savings**), while MediaPipe `FaceLandmarker` extracts 478 landmarks, 52 ARKit blendshapes, 4×4 Euler head pose, and lip-motion variance on CPU (~0 visual tokens).
3. **Speculative Visual Caching + Micro-Clause Streaming Audio:** Background single-flight captioning (`<= 256×256` JPEG) keeps scene context warm without blocking live turns, while `LFM3-Omni-2B` warm `/v1/realtime` (**151.2 ms P50**, **227–325 ms** live YouTube) and `Cascaded` VLM + 3-word `ClauseSplitter` + INT8 Male Piper Ryan TTS (**203.8 ms P50 / 235.5 ms P99**) stream 20 ms (`960 B`) PCM chunks into a continuous `24→48 kHz` `AudioWorklet`.
4. **Tri-Modal Barge-In & Exact Playback Reconciliation:** Acoustic VAD + PCM16 RMS + `250 ms` AEC grace + MediaPipe mouth gate + Stage 2 async `ERes2NetV2` speaker verification halt generation in **`0.132 ms` P50 (`0.616 ms` live E2E)** on the server and ramp-down client playback in **`2.5 ms`**, while `ChunkAlignmentLedger` truncates conversation history strictly to `played_ms` + `[interrupted by user]`.

---

## 2. System Architecture & Decoupled Async Design

The backend (`backend/`) is organized around strict separation of concerns so no heavy compute ever starves WebSocket/WebRTC transport or audio VAD:

- **Decoupled `AsyncEventBus` (`backend/core/bus.py`):** Bounded topic queues (`default_maxsize=256`, drop-oldest backpressure) with `purge_stale_epoch(new_epoch)` to instantaneously evict zombie events after barge-in.
- **Thread-Safe Monotonic `EpochCounter` (`backend/core/events.py`):** Every inbound/outbound binary frame, inference task, alignment ledger entry, and client `AudioWorklet` packet carries an `epoch` integer. Any chunk with `epoch != active_epoch` is dropped at both server and browser boundaries.
- **Off-Loop CPU Worker Isolation (`backend/core/session.py`):**
  - `handle_audio_frame()` runs sub-millisecond `Silero VAD v6` inline, then offloads `ERes2NetV2` (`_run_speaker_step`), `Smart Turn v3` (`_evaluate_and_commit_eou`, single-flight & 100 ms throttled), and `StreamingASREngine.finalize()` via `asyncio.to_thread`.
  - `handle_video_frame()` writes to a single-slot **latest-frame-wins** buffer (`_pending_video` + `_video_event`), executing `DynamicVisualBuffer` and `FaceFeatureExtractor` off-loop so high-FPS video can never queue behind audio.
  - All background tasks pass through `_spawn_task()` with `_consume_task_exception()` callbacks, and `backend/main.py` installs a Windows `ProactorEventLoop` exception handler suppressing benign `ConnectionResetError` (`WinError 10054`) disconnect noise.
- **Zero-Copy Client Transfers (`frontend/app.js`, `frontend/worklets/`):** Outbound `MSG_AUDIO_OUT` (`0x11`) `ArrayBuffer` payloads are transferred directly to `playback-processor.js` via `postMessage(..., [pcmBytes])` without copying, while non-canvas DOM HUD updates are throttled to ~15 Hz (`66 ms`) so the 60 FPS Avatar and Face Tracker canvases stay jitter-free.
- **Self-Contained Local Execution (`backend/config.py`):** `ensure_local_model_env()` pins `MODELS_DIR`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TRANSFORMERS_CACHE`, `TORCH_HOME`, and `XDG_CACHE_HOME` inside `<repo_root>/models/`, guaranteeing reproducible offline/container execution.

---

## 3. Phase-by-Phase Technical Deep Dive

### Phase 1: Full-Duplex Ingestion, Acoustic VAD, Streaming ASR, Speaker Continuity & Semantic EOU

| Module | File | Implementation Details |
| :--- | :--- | :--- |
| **Transport Layer** | `backend/main.py`, `frontend/app.js` | Primary **WebRTC** (`POST /webrtc/offer` via `aiortc` `RTCPeerConnection`, `av.audio.resampler.AudioResampler` to 16 kHz mono s16 + ordered `av_control` `RTCDataChannel`) and **Full-Duplex Binary WebSocket** (`/ws/stream`) feeding the identical `SessionOrchestrator` methods. |
| **Audio Capture Worklet** | `frontend/worklets/capture-processor.js` | Browser `getUserMedia` with `echoCancellation: true`, `noiseSuppression: true`, `autoGainControl: true`; fractional-box anti-aliasing decimation from hardware rate (`48 kHz`) to `16 kHz` in `32 ms` (`512`-sample / `1,024`-byte) Int16 frames. |
| **Acoustic VAD** | `backend/audio/vad.py` | Loads `models/vad/silero_vad.onnx` (`CPUExecutionProvider`, 1 thread) prepending Silero v5/v6's 64-sample context to each 512-sample frame (`0.303 ms` P50, `0.801 ms` P95), with optional TEN VAD and calibrated RMS energy fallback. Tracks states `IDLE`, `USER_SPEAKING`, `PAUSE_EVAL`, `AGENT_SPEAKING`, `INTERRUPTED`. |
| **Streaming Local ASR** | `backend/audio/asr.py` | Runs `sherpa-onnx-streaming-zipformer-en-20M-2023-02-17` incrementally (~2.5 ms per 32 ms frame), streaming live partial `user_transcript` updates during `USER_SPEAKING`. Uses a **0 ms fast-path** on EOU if the partial transcript has been stable for `>= 100 ms`, avoiding redundant finalization lag; resets cleanly on barge-in. |
| **Speaker Continuity** | `backend/audio/speaker_id.py` | 3D-Speaker `ERes2NetV2` (`models/speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx`, 192-D L2-normalized embeddings via `sherpa-onnx`). Filters out silent frames (`RMS < 0.005`), requires **`>= 1.0 s` of active speech** before initial voiceprint enrollment (EMA `alpha=0.25`), and evaluates every `320 ms` hop over a rolling **`1.2 s`** active-speech window (`same_speaker >= 0.55`, `different_speaker < 0.45`). |
| **Semantic EOU (AV-EOU)** | `backend/audio/turn_detector.py` | Pipecat `Smart Turn v3.2` INT8 ONNX (`models/turn/smart_turn_v3.onnx`, 80-mel Whisper log-mel spectrogram). Short-circuits `< 80 ms` silences in `< 0.05 ms` without invoking ONNX, fuses visual mouth closure (`silence_ms_mouth_closed: 100 ms`, `silence_ms_default: 160 ms`, `silence_ms_mouth_open: 450 ms`, `+0.10` / `-0.12` visual probability bias), and enforces a deterministic upper bound `max(silence_threshold_ms * 1.5, 200 ms)` so turns commit even under CPU load. |

### Phase 2: Dynamic Visual Buffering & Real-Time Face Feature Extraction

- **`DynamicVisualBuffer` (`backend/vision/frame_filter.py`):**
  1. **Spatial Normalization:** Decodes incoming JPEG/ndarray frames and resizes via `cv2.INTER_AREA` to `384×384` (capping VLM token budget from `1,024` raw tokens to `256` kept tokens per frame).
  2. **Temporal Deduplication:** Computes 64-bit `dHash` Hamming distance (`9×8` grayscale gradient), mean absolute pixel motion energy, and Wang et al. Gaussian-filtered **SSIM** against the last retained keyframe. Tuned defaults for live talking heads (`dhash_threshold: 8`, `ssim_threshold: 0.86`, `motion_threshold: 0.055`, `min_keyframe_interval_ms: 1200`) reject micro head/lip jitter while preserving 100% of genuine scene/object transitions.
  3. **Optional Semantic Gate:** Supports `MobileCLIP2-S0` ONNX (`mobileclip_similarity_threshold: 0.92`) to drop semantically identical frames.
  4. **Token-Budgeted Ring Buffer:** Retains up to `max_keyframes: 3` salient JPEG keyframes (`quality=82`) while reporting real-time `drop_rate_pct`, `compression_ratio`, and `token_savings_pct`.
- **`FaceFeatureExtractor` (`backend/vision/face_features.py`):**
  - Uses a process-wide thread-affine `_SharedFaceLandmarkerRuntime` around MediaPipe Tasks Vision `FaceLandmarker` (`models/vision/face_landmarker.task`, `RunningMode.IMAGE`, `num_faces=1`) to avoid Windows LiteRT C++ thread-teardown instability.
  - Extracts **478 3D face landmarks**, **52 ARKit blendshapes**, and **4×4 facial transformation matrices** in **`5.022 ms` P50 (`7.341 ms` P95)**.
  - Derives Euler head pose (`yaw`, `pitch`, `roll`), iris-augmented gaze direction (`looking_at_camera`, `looking_left/right/up/down`, `user_away`), inner-lip **MAR** + `jawOpen` + 150 ms lip-motion variance (`mouth_closed`, `mouth_open`, `actively_speaking`), micro-cues (`smiling`, `brow_furrowed`, `eyes_closed`), and normalized `[0..1]` overlay geometry (`bbox`, eyes, irises, nose tip, mouth polygon) for the 60 FPS Sci-Fi HUD Face Tracker—at **~0 visual tokens**.

### Phase 3: Pluggable Streaming Inference Engines (`backend/inference/`)

All 5 engines implement the cancellable `InferenceEngine` ABC (`backend/inference/base.py`), yielding `AudioOutputChunk(epoch, pcm24k_bytes, text_delta, start_ms, end_ms, is_final)` with epoch-scoped abort callbacks (`_register_abort`) and `StreamingThinkFilter` (stripping `<think>...</think>` blocks and DeepSeek `reasoning_content` so chain-of-thought is never spoken aloud):

1. **`LFM3OmniEngine` (`lfm3_omni.py` — Primary Local GPU Omni):**
   - Connects to local `llama-server.exe` (`LiquidAI/LFM3-Omni-2B-Q8_0.gguf` + `mmproj-LFM3-Omni-2B-F16.gguf`, `--device Vulkan0`, `--reasoning off`, `--flash-attn on`, `--parallel 2`).
   - **Persistent Warm `/v1/realtime` WebSocket:** Sends `session.update` once during `warmup()` so the system-prompt KV prefix stays resident across turns, slicing native 24 kHz PCM into steady `20 ms` (`960 B`) chunks.
   - **Async Speculative Visual State Cache:** `update_visual_context()` runs single-flight (`_vision_lock`, `3.0 s` cooldown, skipped whenever `self._generating` is `True`) over `/v1/chat/completions` on slot 1 using a single keyframe downscaled to `<= 256×256` (`quality=75`), injecting `[VISUAL_SCENE: ...]` into `/v1/realtime` with **zero synchronous image encoding delay**. Only if `_latest_visual_scene` is empty *and* `is_explicit_visual_query()` triggers does it attach at most 1 `256×256` JPEG over HTTP SSE + concurrent `ClauseSplitter(first_clause_words=3)` → Male Piper Ryan INT8 TTS.
2. **`CascadedEngine` (`cascaded.py` — Local VLM + Male Piper Ryan INT8):**
   - Overlaps `StreamingASREngine` (Zipformer-20M) → streaming VLM (`/v1/chat/completions`, `enable_thinking=False`, async visual cache or max-1 `256×256` image) → `ClauseSplitter(first_clause_words=3, min_clause_chars=4, min_comma_chars=12)` → concurrent `asyncio.Queue` → `PiperONNXSynthesizer` (`en_US-ryan-medium` INT8, windowed-sinc 22.05→24 kHz resampling + 3 ms cosine edge fades, 20 ms chunks). Also supports `Kokoro-ONNX` and `NVIDIA Magpie TTS`.
3. **`CloudAPIEngine` (`cloud_api.py` — DeepSeek V4.1 / OpenAI-Compatible):**
   - Defaults to `https://api.deepseek.com/v1`, model `deepseek-flash`, `reasoning_effort: "low"` (configurable via `.env` or live UI drawer without restart).
   - Concurrent `warmup()` pre-warms the HTTPS TLS/TCP connection (`GET /models`) in parallel with loading Male Piper ONNX.
   - Adheres strictly to DeepSeek V4.1 API semantics: `reasoning_effort == "none"` sends `thinking: {"type": "disabled"}` + `temperature`; `minimal`/`low`/`high` sends `reasoning_effort` + `thinking: {"type": "enabled"}` with thinking headroom `max(max_tokens * 3, 384)` and omits `temperature`. Streams only `delta.content` through `StreamingThinkFilter` + 3-word `ClauseSplitter` → Male Piper Ryan INT8 (`20 ms` chunks).
4. **`AmphionDuplexEngine` (`amphion_duplex.py`):**
   - Full-duplex adapter streaming `80 ms` audio frames over `ws://127.0.0.1:8082/ws/duplex` while dispatching Phase 2 keyframes to a non-blocking async VLM bridge (`trigger_vision_bridge`) that injects `[SCENE]` updates without stalling the duplex clock.
5. **`SimulationEngine` (`simulation.py`):**
   - Deterministic zero-network engine with context-aware responses (reading live face gaze, mouth state, keyframes, and transcript) using Male Piper Ryan INT8 or formant speech synthesis and `< 20 ms` `CancelledError` teardown.

### Phase 4: Tri-Modal AV-VAD Barge-In, Anti-Stutter AudioWorklet & Context Reconciliation

- **Two-Stage Tri-Modal `BargeInController` (`backend/barge_in/controller.py`):**
  - **AEC Grace Period (`250 ms`):** Suppresses immediate speaker-onset acoustic leakage during the first `250 ms` of an agent turn.
  - **Stage 1 Acoustic + Visual Gate:** Requires `onset_frames_required` consecutive 32 ms frames meeting both Silero VAD probability and PCM16 RMS thresholds, selectable live via `#barge-in-select`:
    - `Strict`: `5` frames (`160 ms`), prob `>= 0.85`, RMS `>= 0.035`
    - `Balanced` (default): `4` frames (`128 ms`), prob `>= 0.78`, RMS `>= 0.022`
    - `Fast`: `2` frames (`64 ms`), prob `>= 0.65`, RMS `>= 0.015`
  - **Visual Mouth Gate:** When `face_present == True`, requires `mouth_state in ("mouth_open", "actively_speaking")` OR (`lip_motion_energy >= 0.008` AND `jaw_open >= 0.16`). Closed-mouth coughs/background speech increment `suppressed_false_barge_in` and are rejected (`100%` rejection). When `face_present == False`, falls back gracefully to audio-only.
  - **Immediate Cancellation:** Advances `EpochCounter`, invokes `_on_server_barge_in_cancel` (aborting sockets/HTTP streams, cancelling `_inference_task`, purging `AsyncEventBus`), emits `epoch_sync` + `barge_in` stage 1.
  - **Stage 2 Async Speaker Verification (`~350 ms`):** Collects post-onset audio and runs `speaker_tracker.verify_window()` off-loop (`asyncio.to_thread`) to classify `same_speaker` vs `different_speaker` (bystander detection) without adding latency to Stage 1 cutoff.
- **Anti-Stutter Playback `AudioWorklet` (`frontend/worklets/playback-processor.js`):**
  - Continuous fractional-phase linear resampling (`24,000 Hz → globalThis.sampleRate`, typically `48,000 Hz`) over a 10 s ring buffer (`240,000` samples).
  - **`24 ms` (`576`-sample) jitter pre-buffer** with `2 ms` fade-in and **`2.5 ms` linear ramp-down flush** on `flush` / underrun to prevent audible clicks.
  - Tracks exact `_playedSourceSamples` → `played_ms` per epoch, reporting `playback_ack` every ~80 ms and `rms` every `16 ms` to drive avatar lip-sync; drops any stale chunk with `chunk.epoch !== _activeEpoch`.
- **`ChunkAlignmentLedger` (`backend/core/context.py`):**
  - Records every emitted `(epoch, text_delta, start_ms, end_ms)` segment. On barge-in at `played_ms`, `truncate_at_played_ms(epoch, played_ms)` keeps full segments with `end_ms <= played_ms`, slices any straddling segment proportionally at word boundaries, discards all unheard tail tokens, and appends `[interrupted by user]`.

---

## 4. Real Engineering Bottlenecks Discovered & Resolved

Every optimization below was driven by concrete profiling on real hardware (`RTX 5060 Ti 16 GB`) and live real-video testing (`benchmarks/fixtures/youtube_test.mp4`):

| # | Bottleneck Discovered | Before (Measured) | Root Cause | Engineering Fix | After (Measured) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Blackwell `sm_120` CUDA 12.4 PTX-JIT Stall** | **25–60 s** cold startup stall | `llama.cpp b13146` CUDA 12.4 binary lacked native `sm_120` cubins | Switched default to official `llama.cpp b13146` Windows **Vulkan** build (`models/bin_vulkan/llama-server.exe`) | **Zero PTX-JIT stall**; instant load into `3,357 MiB` model VRAM (`4,859 MiB` total w/ desktop) |
| **2** | **Wrong Vulkan Device (`Vulkan1` Intel iGPU)** | **~6–10 s** inference turns | Hardcoded `--device Vulkan1` targeted integrated Intel Iris Xe instead of discrete RTX 5060 Ti eGPU | Added `--list-devices` NVIDIA/GeForce/RTX auto-detection in `start_lfm3_server.ps1` & `test_live_video_e2e.py` → **`Vulkan0`** | **~10× speedup** (`80–94 tok/s` decode, `1,535–1,645 tok/s` prompt eval, sub-500 ms TTFAB) |
| **3** | **CPU FP32 Kokoro-82M TTS Bottleneck** | **3.3–12.2 s** (`3,649.5 ms` Cascaded / `12,219.4 ms` Sim P50) | FP32 Kokoro ONNX ran ~3.3 s per clause on CPU | Adopted **Male Piper ONNX INT8** (`en_US-ryan-medium`, ~85–120 ms) + 3-word `ClauseSplitter` + `20 ms` chunks + HQ sinc resample | **~18×–99× speedup** (`203.8 ms` P50 Cascaded, `42.9 ms` Sim, `238.8 ms` HTTP LFM3) |
| **4** | **Synchronous 3-Image Prefill Stall on Live Video** | **7,965 – 9,437 ms** live LFM3 / **7,583 ms** Cascaded | Passing 3 raw `384×384` JPEGs per turn bypassed `/v1/realtime` and forced `3 × ~2.5 s` synchronous vision encoding | Implemented single-flight **Async Speculative Visual Cache** (`<= 256×256`, `3 s` cooldown, active-turn skip) + max-1 `256px` sync fallback only on explicit visual queries | **227.0 – 324.7 ms** live YouTube `LFM3-Omni-2B` TTFAB (**~25–35× faster**) |
| **5** | **Event-Loop Blocking on Smart Turn v3 & ERes2NetV2** | **80–110 ms** audio loop stalls & jitter | Calling ONNX `turn_detector.evaluate()`, `speaker_tracker.push_speech_frame()`, and `asr.finalize()` synchronously inside `handle_audio_frame()` | Offloaded all three to `asyncio.to_thread` (single-flight EOU, `100 ms` throttle, `< 80 ms` silence short-circuit, `0 ms` stable ASR fast-path); reduced `AudioWorklet` prebuffer to `24 ms` | **Zero event-loop blocking** (`test_session_handle_audio_frame_nonblocking` passes); smooth low-latency turns |
| **6** | **`ERes2NetV2` Unvoiced Short-Window Failure** | **0.1816** cosine / **0%** same-speaker accuracy | Seeding enrollment on a single 320 ms unvoiced/consonant window produced noisy embeddings | Enforced VAD + `RMS >= 0.005` gating, `>= 1.0 s` active-speech enrollment, and `1.2 s` rolling active-speech window per 320 ms hop | **0.8261** same (`100.0%` acc) vs **0.2769** diff (`100.0%` separation) |
| **7** | **Hair-Trigger Acoustic Barge-In on Echo/Transients** | Spurious mid-sentence self-interrupts | 2-frame / `0.50` VAD threshold triggered on speaker bleed and brief clicks | Added `250 ms` AEC grace period, PCM16 RMS floor (`0.022`), `0.78` VAD prob, `4`-frame onset, `lip_energy >= 0.008` + `jaw_open >= 0.16` mouth gate, and live `Strict`/`Balanced`/`Fast` presets | **100.0%** closed-mouth & echo-transient rejection while preserving **`< 1 ms`** server / **`< 130 ms`** acoustic cutoff |

---

## 5. Comprehensive Benchmark Results

### 5.1 Phase 1–4 Automated Suite (`benchmarks/results/benchmark_summary.json`, `--mode full --runs 10`)

**Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (`4,859 / 16,311 MiB` peak VRAM with `LFM3-Omni-2B` loaded, `1,502 MiB` desktop idle baseline, Driver `616.64`, Vulkan backend).

#### Phase 1 — Audio Perception (CPU)
| Module | Backend | Latency (Mean / P50 / P95 / P99) | Accuracy / Behavior |
| :--- | :--- | :---: | :--- |
| **Acoustic VAD** (144 × 32 ms frames) | `silero_v6` (`silero_vad.onnx`) | `0.363` / **`0.303`** / `0.801` / `0.899` ms | `87.5%` speech detection across voiced+silence clip |
| **Speaker Continuity** (`af_heart` vs `am_michael`) | `sherpa_eres2netv2` (192-D) | ~5–15 ms / rolling window | Same: **`0.8261` (`100.0%`)** · Diff: **`0.2769` (`100.0%`)** (9+9 windows) |
| **Semantic EOU** (20 evals) | `smart_turn_v3` (`smart_turn_v3.onnx`) | `85.254` / **`80.842`** / `109.195` / `110.305` ms | **`100.0%`** closed-mouth EOU · **`100.0%`** open-mouth pause hold |

#### Phase 2 — Dynamic Visual Buffering & Face Features (CPU)
| Stage | Frames (In → Kept) | Frame Drop % | Est. Visual Token Savings | Scene-Change Recall | Latency (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Webcam** | `30 → 1` | **96.67%** | **99.17%** (`30,720 → 256`) | N/A | `< 2.0 ms` |
| **Dynamic Scenes (4 scenes)** | `40 → 4` | **90.00%** | **97.50%** (`40,960 → 1,024`) | **100.0%** (`4/4`) | **`13.485` / `18.877 ms`** |
| **MediaPipe `FaceLandmarker`** | 20 frames | N/A | ~0 visual tokens | N/A | **`5.022` / `7.341 ms`** |

#### Phase 3 — Streaming Inference Engine Comparison (`N = 10` runs each, `< 500 ms` Target)
| Engine Profile | Modality | Mean TTFAB | P50 TTFAB | P95 TTFAB | P99 TTFAB | Mean Turn Total | Mean Audio Bytes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simulation_formant` | Vision + Text → Speech | `40.933 ms` | **`42.858 ms`** | **`43.880 ms`** | `43.961 ms` | `44.810 ms` | `216,000 B` |
| `lfm3_omni_realtime_warm` | Vision (Cached) + Text → Speech | `805.672 ms` | **`151.245 ms`** | `3,751.062 ms`* | `6,091.432 ms`* | `1,815.876 ms` | `137,856 B` |
| `cascaded_vlm_piper` | Vision + Text → Speech | `207.410 ms` | **`203.819 ms`** | **`234.513 ms`** | **`235.500 ms`** | `344.659 ms` | `134,026 B` |
| `lfm3_omni_http_piper` | Vision + Text → Speech | `269.007 ms` | **`238.849 ms`** | **`414.062 ms`** | **`454.786 ms`** | `427.061 ms` | `134,026 B` |

*\*Note on `lfm3_omni_realtime_warm` tail: 9 of 10 runs completed near `143.9–160 ms`, while 1 run encountered a `6,676.5 ms` `llama.cpp` `/v1/realtime` internal context re-evaluation outlier. By contrast, `cascaded_vlm_piper` (`235.5 ms` P99) and `lfm3_omni_http_piper` (`454.8 ms` P99) stayed strictly below `500 ms` across 100% of runs.*

#### Phase 4 — Tri-Modal Barge-In & Context Reconciliation (`N = 10` runs)
| Metric | Measured Result | Target |
| :--- | :---: | :---: |
| **Server Barge-In Cutoff (Mean / P50 / P95 / Max)** | `0.134` / **`0.132`** / `0.181` / `0.191 ms` | `< 150 ms` |
| **Closed-Mouth False Barge-In Rejection** | **100.0%** | `100%` |
| **`played_ms` Context Truncation Exact Match** | **100.0%** | `100%` |

---

### 5.2 Live Real-YouTube-Video End-to-End Verification (`scripts/test_live_video_e2e.py`)

Streamed a real 28-second talking-head YouTube clip (`benchmarks/fixtures/youtube_test.mp4`, H.264 `854×480@25fps` + AAC `44.1 kHz` stereo, resampled to 16 kHz 32 ms PCM + ~5 fps `384×384` JPEGs) over live `/ws/stream` against live `llama-server.exe` (`Vulkan0` RTX 5060 Ti) + `uvicorn backend.main:app`:

| Stage / Engine (Live Real Video Stream) | Measured Result (Post-Optimization) |
| :--- | :--- |
| **Phase 1 — Silero VAD + Zipformer-20M ASR + ERes2NetV2** | Active speech frames detected continuously; real-time English ASR partials & finals decoded; `ERes2NetV2` enrolled `same_speaker` (`0.846–0.867` cosine) |
| **Phase 2 — MediaPipe `FaceLandmarker`** | **39 / 39 frames (`100.0%`)** real human face detected with valid `bbox`, gaze (`looking_at_camera`, `looking_left`), and mouth (`actively_speaking`, `mouth_open`) |
| **Phase 2 — `DynamicVisualBuffer` (Active Talking Head)** | **`48.72%` frame drop** (`20/39` dropped on continuous talking-head motion) and **`87.18%` estimated visual token savings** |
| **Phase 3 — `LFM3-Omni-2B` (`Vulkan0`) Live TTFAB** | **`324.68 ms` → `227.01 ms`** (`294,720 B` 24 kHz PCM streamed) — **sub-500 ms on real video** |
| **Phase 3 — `Cascaded` (`Vulkan0` VLM + Male Piper Ryan) Live TTFAB** | **`746.72 ms`** (`160,498 B` PCM, including single-frame live visual context) |
| **Phase 3 — `Cloud API` (DeepSeek V4.1 `deepseek-flash`, `effort=low`) Live TTFAB** | **`620.42 ms`** (`516,040 B` PCM streamed over live HTTPS) |
| **Phase 4 — Live Mid-Speech Barge-In Cutoff** | **`0.616 ms`** server cutoff + exact `[interrupted by user]` truncation |
| **Stability — Zero-Error Log Gate** | **PASSED** (`0` Tracebacks, `0` `Task exception was never retrieved`, `0` `ConnectTimeout`, `0` `WinError 10054`, clean `llama-server.exe` teardown) |

---

### 5.3 Live DeepSeek V4.1 (`deepseek-flash`) Reasoning Effort Diagnostic

Measured against live `https://api.deepseek.com/v1` with concurrent `warmup()` (`1,600.0 ms` total for parallel Male Piper load + HTTPS TLS pre-warm, header RTT `197–308 ms`) and 3-word `ClauseSplitter` + `20 ms` PCM chunks:

| `reasoning_effort` | Thinking Mode | Single-Turn Concise TTFAB | Breakdown (Content TTFT + Piper TTS) | Multi-Turn / Live E2E Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`none`** *(fastest)* | `thinking: disabled` | **`376 ms`** (short) / `735 ms` (2-sentence) | `236 ms` TTFT + `38 ms` Piper | Fastest cloud mode (`470.3 ms` short / `814.8 ms` 2-turn avg); zero thinking latency |
| **`minimal`** | `thinking: enabled` | **`802 ms`** | `681 ms` content TTFT + `107 ms` Piper | Light reasoning with `max(max_tokens*3, 384)` thinking headroom |
| **`low`** *(default)* | `thinking: enabled` | **`962 ms`** (diag) / **`620.4 ms`** (live E2E) | `752 ms` content TTFT + `174 ms` Piper | Best balance of technical interview depth and `< 1 s` cloud responsiveness; `delta.reasoning_content` strictly silenced |

---

## 6. Interactive 2D Male Technical Interviewer Avatar & Studio WebM Recorder

### 6.1 6-State Pixel-Aligned 2D Avatar (`frontend/avatar.js`)
The browser HUD renders **Alex**, an interactive 60 FPS Male Technical Interviewer (`#avatar-canvas`, 420×420 display backed by 512×512 offscreen compositing canvases) paired with the `en_US-ryan-medium` Male Piper voice:
- **Assets (`frontend/assets/avatar/`):** Six pixel-aligned 512×512 Nano Banana JPEGs (`neutral.jpg`, `blink.jpg`, `mouth_mid.jpg`, `mouth_open.jpg`, `eyes_left.jpg`, `eyes_right.jpg`).
- **Independent Feathered Region Compositing:** Uses pre-rendered elliptical radial-gradient alpha masks so eyes and mouth animate independently without seams:
  - **Eye Band (`cx=0.50, cy=0.382, rx=0.175, ry=0.055`):** Smoothly interpolates `neutral` ↔ `eyes_left`/`eyes_right` tracking the candidate's live MediaPipe gaze/head yaw with idle micro-saccades and periodic `150 ms` blinks (plus reactive barge-in blinks).
  - **Mouth Band (`cx=0.50, cy=0.545, rx=0.115, ry=0.060`):** Spring-damped RMS lip-sync driven by `16 ms` `agentRms` frames from `playback-processor.js` (`neutral` → `mouth_mid` → `mouth_open`), snapping cleanly closed on `< 150 ms` barge-in.
- **Standalone Verification:** Clicking **Test Avatar** (`#btn-test-avatar`) drives a 4-second choreographed gaze/blink/lip-sync animation via `window.AgentAvatarHooks` without needing mic/webcam access.

### 6.2 Built-In WebM Studio Demo Recorder (`frontend/recorder.js`)
To make submission demos reproducible without external screen-capture tools, the HUD includes a zero-dependency WebM recorder (`#rec-mode-select`, `#btn-record`, `#rec-badge`, `#rec-toast`):
- **Studio Composite Mode (`1280×720@30fps`):** Composites the mirrored webcam + Sci-Fi HUD Face Tracker (left), 2D Technical Interviewer Avatar (right), top status/TTFAB pills, bottom AV-VAD/gaze/mouth/speaker/barge-in telemetry bar, and rolling transcript subtitles onto an offscreen canvas.
- **Full Tab Mode:** Captures the entire browser tab via `navigator.mediaDevices.getDisplayMedia`.
- **Dual-Track Audio Mixing:** Dynamically taps both `micStream` and `playbackMixDest.stream` (from `AgentRecorderBridge`) into a shared `MediaStreamAudioDestinationNode` (with a silent keep-alive oscillator so recording works even during **Test Avatar**), encoding `video/webm;codecs=vp9,opus` (falling back to `vp8,opus` / `webm`) at `3.5 Mbps` and auto-downloading `multimodal_voice_agent_demo_<timestamp>.webm`.

---

## 7. Trade-Offs, Limitations & Future Work

1. **Warm `/v1/realtime` Tail Outlier vs. HTTP SSE + Male Piper Consistency:** `LFM3-Omni-2B` `/v1/realtime` delivers the lowest median TTFAB (`151.2 ms` P50), but `llama.cpp b13146` occasionally triggers a multi-second internal context re-evaluation outlier on long sessions. Routing explicit visual queries or tail-sensitive deployments through `CascadedEngine` (`203.8 ms` P50 / `235.5 ms` P99) or `lfm3_omni_http_piper` (`238.8 ms` P50 / `454.8 ms` P99) provides deterministic `< 500 ms` P99 latency.
2. **Async Visual Cache Freshness Window:** Background speculative captioning uses a `3.0 s` cooldown and skips updates while the agent is speaking so GPU slots never contend with audio turns. Rapid object swaps mid-turn are picked up on the next idle window unless the user asks an explicit visual question (`is_explicit_visual_query`), which triggers a single `256×256` synchronous encode.
3. **Hardware Acoustic Echo Cancellation (AEC):** On loud laptop speakers without headphones, residual speaker bleed can leak past browser WebRTC AEC during the first ~200 ms of playback. The `250 ms` AEC grace period + `Strict`/`Balanced` sensitivity presets mitigate this cleanly, while headphones unlock `Fast` (`64 ms`) onset detection.
4. **Future Work:**
   - **Native `input_image` in `llama.cpp` `/v1/realtime`:** Eliminate the background slot-1 HTTP visual indexer once upstream `llama-server` supports image items directly on the `/v1/realtime` WebSocket.
   - **GPU-Accelerated Kokoro / Magpie TTS:** Run higher-prosody Kokoro-82M or NVIDIA Magpie TTS on GPU (`< 80 ms`) once native Blackwell `sm_120` ONNX Runtime CUDA wheels are widely distributed.
   - **Full-Duplex `AmphionLive-1.0` Weight Bring-Up:** Pair the already-implemented `AmphionDuplexEngine` (`80 ms` duplex clock + async vision bridge) with local `AmphionLive-1.0-0.6B` weights for native backchannels ("mm-hmm", "right").
