# Engineering Report: Real-Time Multimodal Voice Agent

> **Submission Deliverable #3 — Streamlined Architecture, Optimization Journey & Benchmark Analysis**  
> **Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (`16,311 MiB` VRAM, Blackwell `sm_120`, Driver `616.64`, CUDA 13.5 + cuDNN 9.29 via `onnxruntime-gpu[cuda,cudnn]==1.32.0`) + Local CPU Edge Modules  
> **Repository:** `D:\projects\Wipro` (100% self-contained local weights & caches inside `models/`)

---

## 1. Executive Summary & Problem Statement Mapping

Conventional multimodal voice pipelines wire **ASR → VLM/LLM → TTS** sequentially. Waiting for full utterance transcription, uploading redundant raw video frames on every turn, waiting for full-response text generation, and synthesizing complete sentences on CPU routinely yields **2.5–5.0 seconds** of conversational dead air—while clipping opening syllables, cutting speakers off during natural word pauses, and failing on mid-speech interruptions.

This project implements a **streamlined, single-process, event-driven streaming multimodal voice agent (`Alex`, a 4-stage Male Technical Interviewer)** engineered around two clean inference profiles (**`deepseek_v4`** default + **`simulation`** offline fallback):

1. **Zero-Stall Full-Duplex Ingestion (`~2 s` Single-Process Boot):** 16 kHz / 32 ms PCM audio frames and ~4.5 fps `384×384` webcam frames stream concurrently over **WebRTC (`aiortc` + `RTCDataChannel`)** or **Binary WebSockets (`/ws/stream`)** into non-blocking off-loop workers (`asyncio.to_thread` + latest-frame-wins video drops).
2. **Clip-Free Hybrid Punctuated ASR (`Parakeet TDT 0.6B v3` + `Zipformer` Partials):** A **`256 ms` pre-roll ring buffer** + continuous pause-frame audio feeding prevent clipped opening syllables and broken inter-word pauses; `Zipformer (2023-06-26)` emits instant live partials during speech, while **NVIDIA Parakeet TDT 0.6B v3 INT8** runs on `finalize()` to deliver crisp, punctuated English.
3. **Smart Visual Token Gating + Zero-Token Face Telemetry:** `DynamicVisualBuffer` drops redundant static/talking-head frames (**87.98–99.17% visual token savings**, **100% scene-change recall**), while `SessionOrchestrator` + `DeepSeekV4Engine` attach a single downscaled `<=320×320` JPEG *only* when a scene change occurred, on Turn 0, or on explicit visual queries—sending **0 image bytes** on static turns while MediaPipe `FaceLandmarker` supplies continuous 478-point gaze/mouth telemetry at **~0 visual tokens**.
4. **GPU-Accelerated Natural Voice (`CUDA Kokoro am_michael`) & `<150 ms` Tri-Modal Barge-In:** Running `Kokoro-ONNX` on the RTX 5060 Ti via `onnxruntime-gpu[cuda,cudnn]==1.32.0` cut neural TTS from `3,119.1 ms` (CPU) to **`146.9 ms` P50 streaming TTFA** (**21× faster**), while `BargeInController` (`Strict`/`Balanced`/`Fast` + **Speaker-Safe Mode**) + `ChunkAlignmentLedger` halt generation in **`0.613 ms` P50** server time (`2.5 ms` client `AudioWorklet` ramp-down) and truncate history strictly to `played_ms` + `[interrupted by user]`.

---

## 2. System Architecture & Decoupled Async Design

The backend (`backend/`) runs in a single FastAPI/Uvicorn process (`run_agent.bat` boots in ~2 seconds with zero external local LLM servers) and enforces strict isolation between transport I/O, CPU perception, GPU TTS, and cloud SSE streaming:

- **Decoupled `AsyncEventBus` (`backend/core/bus.py`):** Bounded topic queues (`default_maxsize=256`, drop-oldest backpressure) with `purge_stale_epoch(new_epoch)` to instantaneously clear zombie packets on barge-in.
- **Thread-Safe Monotonic `EpochCounter` (`backend/core/events.py`):** Every inbound/outbound binary frame, inference task, alignment ledger entry, and client `AudioWorklet` packet carries an `epoch` integer; any stale packet (`epoch != active_epoch`) is dropped at both server and browser boundaries.
- **Off-Loop Worker Isolation (`backend/core/session.py`):**
  - `handle_audio_frame()` runs `Silero VAD v6` (`0.165 ms` P50) inline, appends to the `256 ms` pre-roll deque while idle, feeds continuous speech+pause frames to Zipformer partials, and offloads `ERes2NetV2` (`_run_speaker_step`), `Smart Turn v3` (`_evaluate_and_commit_eou`, single-flight & 100 ms throttled), and `Parakeet TDT 0.6B v3` `finalize()` via `asyncio.to_thread`.
  - `handle_video_frame()` uses a single-slot **latest-frame-wins** buffer (`_pending_video` + `_video_event`), running `DynamicVisualBuffer` and `FaceFeatureExtractor` off-loop so video never queues behind audio.
  - All background tasks pass through `_spawn_task()` with `_consume_task_exception()` callbacks, and `backend/main.py` installs a Windows `ProactorEventLoop` exception handler suppressing benign `ConnectionResetError` (`WinError 10054`) client-disconnect noise.
- **Live Session Hot-Switching (`backend/main.py`):** `POST /api/config/cloud` updates runtime credentials, model, `reasoning_effort`, `vision_enabled`, `tts_backend`, and `tts_voice`, and immediately reconfigures or hot-switches every active WebSocket/WebRTC session onto `deepseek_v4`.
- **Self-Contained Local Execution (`backend/config.py`):** `ensure_local_model_env()` pins `MODELS_DIR`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`, `TRANSFORMERS_CACHE`, `TORCH_HOME`, and `XDG_CACHE_HOME` inside `<repo_root>/models/`.

---

## 3. Phase-by-Phase Technical Deep Dive

### Phase 1: Full-Duplex Ingestion, Pre-Roll, Hybrid Parakeet+Zipformer ASR, Speaker ID & AV-EOU

| Module | File | Implementation Details |
| :--- | :--- | :--- |
| **Transport Layer** | `backend/main.py`, `frontend/app.js` | Primary **WebRTC** (`POST /webrtc/offer` via `aiortc`, `av.audio.resampler.AudioResampler` to 16 kHz mono s16 + ordered `av_control` `RTCDataChannel`) and **Full-Duplex Binary WebSocket** (`/ws/stream`), both defaulting to `config.active_profile` (`deepseek_v4`). |
| **Capture Worklet & Mic Meter** | `frontend/worklets/capture-processor.js`, `frontend/app.js` | Browser `getUserMedia` (`echoCancellation`, `noiseSuppression`, `autoGainControl`); unity-gain fractional-box anti-aliasing decimation to `16 kHz` in `32 ms` (`512`-sample / `1,024`-byte) Int16 frames, paired with a live **Mic Level Meter (`#mic-meter`)** beneath the webcam. |
| **Pre-Roll & Pause Continuity** | `backend/core/session.py` | Maintains a rolling **`256 ms` pre-roll deque** (`deque(maxlen=8)` of 32 ms frames) flushed into `_speech_chunks` and `asr.accept_pcm16()` on VAD onset or Stage 1 barge-in so opening syllables are never dropped. Continues feeding every 32 ms frame into ASR during brief mid-turn pauses (`_max_turn_chunks=1000`), always runs `asr.finalize()` on commit, and ignores tiny stray noise bursts (`speech_duration_ms < 220 ms` with empty transcript). |
| **Acoustic VAD** | `backend/audio/vad.py` | `models/vad/silero_vad.onnx` (`CPUExecutionProvider`, 1 thread, `threshold: 0.42`, `neg_threshold: 0.28`, `min_silence_ms: 220`) prepending Silero v5/v6's 64-sample context to each 512-sample frame (`0.165 ms` P50, `0.468 ms` P95), with TEN VAD / calibrated RMS energy fallback. |
| **Hybrid Local Punctuated ASR** | `backend/audio/asr.py` | Drop-in `StreamingASREngine` combining two local `sherpa-onnx` models: **`sherpa-onnx-streaming-zipformer-en-2023-06-26`** (`modified_beam_search`, `max_active_paths=4`, `num_threads=2`) streams live partial captions during `accept_pcm16()`, while **`NVIDIA Parakeet TDT 0.6B v3 INT8`** (`OfflineRecognizer.from_transducer`, `model_type="nemo_transducer"`, `num_threads=4`, `400 ms` silence tail padding) runs on `finalize()` to emit clean punctuated English. |
| **Speaker Continuity** | `backend/audio/speaker_id.py` | `3D-Speaker ERes2NetV2` (`models/speaker/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx`, 192-D L2-normalized embeddings). Gates out silent frames (`RMS < 0.005`), requires `>= 1.0 s` active speech for initial EMA enrollment (`alpha=0.25`), and scores every `320 ms` hop over a rolling `1.2 s` active-speech buffer (`same >= 0.55`, `diff < 0.45`). |
| **Semantic EOU (AV-EOU)** | `backend/audio/turn_detector.py` | Pipecat `Smart Turn v3.2` INT8 ONNX (`models/turn/smart_turn_v3.onnx`, 80-mel Whisper log-mel features). Short-circuits `< 80 ms` silence in `< 0.05 ms`, fuses MediaPipe `mouth_closed` (`silence_ms_mouth_closed: 240 ms`, `silence_ms_default: 320 ms`, `silence_ms_mouth_open: 550 ms`), and enforces a natural deterministic ceiling `max(silence_threshold_ms * 1.5, 320 ms)` so users are never cut off mid-sentence. |

### Phase 2: Dynamic Visual Buffering & Real-Time Face Feature Extraction

- **`DynamicVisualBuffer` (`backend/vision/frame_filter.py`):**
  1. Downscales incoming frames via `cv2.INTER_AREA` to `384×384` (reducing visual token footprint from `1,024` raw to `256` kept tokens per frame).
  2. Applies 64-bit `dHash` Hamming distance (`>= 8`), mean absolute motion energy (`>= 0.055`), and Wang et al. Gaussian-filtered **SSIM** (`< 0.86`) with `min_keyframe_interval_ms: 1200` (plus optional `MobileCLIP2-S0` semantic gate at `0.92`) in **`6.037 ms` P50 (`7.367 ms` P95)**.
  3. Maintains a 3-keyframe JPEG ring buffer (`quality=82`) while reporting real-time `drop_rate_pct` and `token_savings_pct`.
- **`FaceFeatureExtractor` (`backend/vision/face_features.py`):**
  - Wraps MediaPipe Tasks Vision `FaceLandmarker` (`models/vision/face_landmarker.task`, `RunningMode.IMAGE`, `num_faces=1`) in a process-wide thread-affine `_SharedFaceLandmarkerRuntime`.
  - Extracts **478 3D landmarks**, **52 ARKit blendshapes**, and **4×4 facial transformation matrices** in **`3.363 ms` P50 (`5.711 ms` P95)**, producing Euler head pose (`yaw`, `pitch`, `roll`), iris-augmented gaze direction, inner-lip **MAR** + `jawOpen` + 150 ms lip-motion variance, micro-cues (`smiling`, `brow_furrowed`, `eyes_closed`), and normalized `[0..1]` overlay geometry (`bbox`, eyes, irises, nose tip, mouth polygon) at **~0 visual tokens**.

### Phase 3: Streamlined Pluggable Inference (`deepseek_v4` + `simulation`) & GPU Kokoro TTS

All engines implement the cancellable `InferenceEngine` ABC (`backend/inference/base.py`), yielding `AudioOutputChunk(epoch, pcm24k_bytes, text_delta, start_ms, end_ms, is_final)` with epoch-scoped abort callbacks, `StreamingThinkFilter`, `ClauseSplitter(first_clause_words=3, min_clause_chars=4, min_comma_chars=12)`, and `synthesize_greeting(text, epoch)` for the opening interview welcome:

1. **`DeepSeekV4Engine` (`backend/inference/cloud_api.py`, alias `CloudAPIEngine` — Default Profile `deepseek_v4`):**
   - Connects over persistent HTTPS keep-alive (`warmup()` runs concurrent TLS/TCP pre-warm `GET /models` + GPU Kokoro load) to `https://api.deepseek.com/v1`, model `deepseek-flash`, default `reasoning_effort: "none"`, `vision_enabled: true`, `max_tokens: 120`, `temperature: 0.5`.
   - **Smart Visual Token Gating:** `SessionOrchestrator` tracks `_latest_keyframe_id`, `_last_sent_keyframe_id`, and `_turn_index`, passing `metadata={"visual_changed": visual_changed, "turn_index": turn_index}`. `DeepSeekV4Engine` attaches **at most 1 downscaled `<=320×320` JPEG (`image_url`)** *only* when `vision_enabled=True` AND (`visual_changed` OR `turn_index == 0` OR `is_explicit_visual_query()`). Static turns send **0 image bytes** alongside compact MediaPipe gaze/mouth/speaker tags!
   - **DeepSeek V4.1 Reasoning Semantics:** `reasoning_effort == "none"` sends `thinking: {"type": "disabled"}` + `temperature`; `minimal`/`low`/`high` sends `reasoning_effort` + `thinking: {"type": "enabled"}` with thinking headroom `max(max_tokens * 3, 384)` and omits `temperature`. Streams only `delta.content` through `StreamingThinkFilter` so chain-of-thought is never spoken aloud.
   - **4-Stage Natural Male Technical Interviewer (`Alex`):** Configured in `config/default.yaml` to guide candidates naturally through (1) warm welcome & self-introduction, (2) genuine project/challenge follow-up, (3) tailored system-design/technical questions one at a time, and (4) encouragement & wrap-up, in 1–3 natural spoken sentences with zero markdown or raw metric recitals.
2. **CUDA-Accelerated `KokoroONNXSynthesizer` + Male Piper Fallback (`backend/inference/base.py`):**
   - `preload_cuda_onnx_dlls()` loads CUDA 13.5 + cuDNN 9.29 DLLs from `onnxruntime-gpu[cuda,cudnn]==1.32.0`, initializing `kokoro-v1.0.onnx` (`am_michael`, 24 kHz) on `CUDAExecutionProvider` (`cudnn_conv_algo_search="HEURISTIC"`) with automatic fallback to `CPUExecutionProvider` or `PiperONNXSynthesizer` (`en_US-ryan-medium` INT8, windowed-sinc 22.05→24 kHz resampling + 3 ms cosine edge fades). Both emit `20 ms` (`960 B`) PCM chunks.
3. **`SimulationEngine` (`backend/inference/simulation.py` — Offline CI/Demo Profile `simulation`):**
   - Deterministic zero-network engine producing context-aware replies referencing live gaze, mouth state, keyframes, and transcript using Male Piper Ryan (`121.4 ms` P50) or CUDA Kokoro `am_michael` (`146.9 ms` P50).

### Phase 4: Tri-Modal AV-VAD Barge-In, Speaker-Safe Mode & Exact `played_ms` Reconciliation

- **Two-Stage Tri-Modal `BargeInController` (`backend/barge_in/controller.py`):**
  - **250 ms AEC Grace Period:** Blocks speaker-onset acoustic leakage during the first `250 ms` of an agent turn.
  - **Live Presets (`#barge-in-select`) + Speaker-Safe Mode (`#speaker-safe-toggle`):**
    - `Strict`: `5` frames (`160 ms`), VAD prob `>= 0.85`, RMS `>= 0.035`
    - `Balanced` (default): `4` frames (`128 ms`), VAD prob `>= 0.78`, RMS `>= 0.022`
    - `Fast`: `2` frames (`64 ms`), VAD prob `>= 0.65`, RMS `>= 0.015`
    - **Speaker-Safe Mode (`set_speaker_safe`):** Designed for laptop speakers without headphones—locks `strict` acoustic thresholds and suppresses acoustic-only barge-in when no visibly speaking face is present, while returning early in `SessionOrchestrator` if `agent_speaking` and barge-in did not trigger so agent echo never opens false user turns.
  - **Visual Mouth Gate:** When `face_present == True`, requires `mouth_state in ("mouth_open", "actively_speaking")` OR (`lip_motion_energy >= 0.008` AND `jaw_open >= 0.16`). Closed-mouth noise increments `suppressed_false_barge_in` (`100%` rejection).
  - **Stage 2 Async Speaker Verify (`~350 ms`):** Offloads `ERes2NetV2` `verify_window()` via `asyncio.to_thread` to classify `same_speaker` vs `different_speaker` (bystander) without slowing Stage 1 cutoff.
- **Anti-Stutter `AudioWorklet` (`frontend/worklets/playback-processor.js`) & `ChunkAlignmentLedger` (`backend/core/context.py`):**
  - Continuous fractional-phase linear resampling (`24,000 Hz → globalThis.sampleRate`), `24 ms` (`576`-sample) jitter pre-buffer, `2 ms` fade-in, **`2.5 ms` linear ramp-down flush**, exact `played_ms` tracking (`playback_ack` every ~80 ms), `16 ms` `agentRms` updates, and instant epoch mismatch rejection.
  - On barge-in at `played_ms`, `ChunkAlignmentLedger.truncate_at_played_ms(epoch, played_ms)` retains strictly the heard words + `[interrupted by user]` and discards all unheard tail tokens.

---

## 4. Real Engineering Bottlenecks Discovered & Resolved

Every architectural iteration was driven by concrete profiling on real hardware (`RTX 5060 Ti 16 GB`) and live YouTube talking-head video (`benchmarks/fixtures/youtube_test.mp4`):

| # | Bottleneck Discovered | Before (Measured) | Root Cause | Engineering Fix | After (Measured) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **CPU FP32 Kokoro-82M TTS Stall & DirectML Failure** | **`3,119.1 ms`** / clause on CPU; `DmlExecutionProvider` failed on `ConvTranspose` | CPU FP32 Kokoro exceeded 3 s/clause; `onnxruntime-directml` lacked op support for Kokoro's `/N.1/pool/ConvTranspose` | Installed **`onnxruntime-gpu[cuda,cudnn]==1.32.0`** (native Blackwell CUDA 13.5 + cuDNN 9.29) + `preload_cuda_onnx_dlls()` + `HEURISTIC` conv search + Piper Ryan CPU fallback | **`146.9 ms` P50** streaming TTFA (`228.7–316.1 ms` full clause — **~10×–21× faster**) |
| **2** | **Mangled Live English ASR & Clipped Syllables** | Zipformer-20M greedy mangled clean speech (`"S throat... interview us"`); first 64–128 ms syllable dropped | Small 20M greedy model lacked punctuation/context; ASR only started *after* VAD triggered and skipped frames during pauses | Upgraded to Hybrid **NVIDIA Parakeet TDT 0.6B v3 INT8** (`nemo_transducer`, `num_threads=4`, `400 ms` tail) + **Zipformer `2023-06-26`** beam partials, **`256 ms` pre-roll deque**, continuous pause feeding, unconditional `finalize()` | Clean punctuated English (`"Asked multiple times throughout the interview process. And in this video..."`) |
| **3** | **Local 2B VLM Multi-Server Complexity & Multi-Image Stall** | 7.9–9.4 s 3-image sync prefill + ~2.8 GB local weights + separate `llama-server` lifecycle & voice mismatch | Managing a separate local GGUF server caused VRAM contention, slow multi-image prefill, and split voices | Consolidated onto **single-process FastAPI** + native multimodal **DeepSeek V4.1 (`deepseek-flash`, `none`)** + **Smart Visual Token Gating** (1 `<=320px` JPEG only on scene change / Turn 0) + unified **CUDA Kokoro `am_michael`** | **~2 s single-process boot**, **~2.8 GB disk freed**, **`715.5–861.6 ms`** steady live multimodal TTFAB, single consistent male voice |
| **4** | **Event-Loop Blocking & Premature Mid-Sentence Cutoffs** | `80–120 ms` audio loop stalls; aggressive `100–200 ms` silence cut users off mid-sentence | Synchronous ONNX EOU/Speaker/ASR calls inside `handle_audio_frame()`; too-tight `100 ms` silence thresholds | Offloaded `ERes2NetV2`, `Smart Turn v3`, and `Parakeet finalize()` via `asyncio.to_thread`; tuned natural pauses (`vad.threshold: 0.42`, `min_silence_ms: 220`, `mouth_closed: 240`, `mouth_open: 550`, ceiling `max(1.5x, 320 ms)`) | **Zero event-loop blocking** (`test_session_handle_audio_frame_nonblocking` passes); natural conversational turn-taking |
| **5** | **`ERes2NetV2` Unvoiced Short-Window Failure** | `0.1816` cosine / `0%` same-speaker accuracy | Seeding enrollment on a single 320 ms unvoiced fragment produced noisy 192-D embeddings | Enforced `RMS >= 0.005` gating, `>= 1.0 s` active-speech enrollment, and `1.2 s` rolling active-speech window per 320 ms hop | **`0.8555`** same (`100.0%` acc) vs **`0.2391`** diff (`100.0%` separation) |
| **6** | **Hair-Trigger Barge-In & Laptop Speaker Self-Echo** | Spurious mid-sentence self-interrupts on speaker bleed | Low acoustic thresholds allowed speaker output to re-trigger VAD & open false ASR turns | Added `250 ms` AEC grace, RMS floor (`0.022`), `0.78` VAD prob, `4`-frame onset, mouth gate (`lip_energy >= 0.008`, `jaw_open >= 0.16`), live `Strict`/`Balanced`/`Fast` presets, **Speaker-Safe Mode**, and agent-speaking echo guard | **`100.0%`** closed-mouth & echo rejection with **`0.613 ms`** P50 server cutoff |

---

## 5. Comprehensive Benchmark Results

### 5.1 Phase 1–4 Automated Suite (`benchmarks/results/benchmark_summary.json`, `--mode full --runs 5`)

**Hardware:** NVIDIA GeForce RTX 5060 Ti 16 GB (`537 / 16,311 MiB` idle VRAM, Driver `616.64`, Kokoro Provider: `CUDAExecutionProvider`).

#### Phase 1 — Audio Perception & Hybrid ASR
| Module | Backend | Latency (Mean / P50 / P95 / P99) | Accuracy / Behavior |
| :--- | :--- | :---: | :--- |
| **Acoustic VAD** (144 × 32 ms frames) | `silero_v6` (`silero_vad.onnx`) | `0.221` / **`0.165`** / `0.468` / `0.629` ms | `88.19%` speech detection across voiced+silence clip |
| **Hybrid Punctuated ASR** | `parakeet_tdt_0.6b_v3 + zipformer_partials` | `1,960.32 ms` (benchmark clip; `814.3 ms` warm 4s clip) | Live Zipformer partials + punctuated Parakeet final (`num_threads=4` CPU optimal) |
| **Speaker Continuity** (`af_heart` vs `am_michael`) | `sherpa_eres2netv2` (192-D) | ~5–15 ms / rolling window | Same: **`0.8555` (`100.0%`)** · Diff: **`0.2391` (`100.0%`)** (9+9 windows) |
| **Semantic EOU** (20 evals) | `smart_turn_v3` (`smart_turn_v3.onnx`) | `94.025` / **`91.282`** / `123.592` / `127.574` ms | **`100.0%`** closed-mouth EOU · **`100.0%`** open-mouth pause hold |

#### Phase 2 — Dynamic Visual Buffering & Face Features (CPU)
| Stage | Frames (In → Kept) | Frame Drop % | Est. Visual Token Savings | Scene-Change Recall | Latency (P50 / P95) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Static Webcam** | `30 → 1` | **96.67%** | **99.17%** (`30,720 → 256`) | N/A | `< 2.0 ms` |
| **Dynamic Scenes (4 scenes)** | `40 → 4` | **90.00%** | **97.50%** (`40,960 → 1,024`) | **100.0%** (`4/4`) | **`6.037` / `7.367 ms`** |
| **MediaPipe `FaceLandmarker`** | 20 frames | N/A | ~0 visual tokens | N/A | **`3.363` / `5.711 ms`** |

#### Phase 3 — Streaming Inference & GPU TTS Comparison (`N = 5` runs each)
| Engine Profile | Modality | Mean TTFAB | P50 TTFAB | P95 TTFAB | P99 TTFAB | Mean Turn Total | Mean Audio Bytes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `simulation_piper_ryan` | Vision + Text → Speech | `126.839 ms` | **`121.436 ms`** | **`148.279 ms`** | `148.941 ms` | `1,768.876 ms` | `526,518 B` |
| `simulation_kokoro_gpu_am_michael` | Audio/Text → Speech (CUDA) | `144.641 ms` | **`146.905 ms`** | **`170.486 ms`** | `174.137 ms` | `1,489.834 ms` | `619,819 B` |
| `deepseek_v4_flash_vision_kokoro` | Vision + Text → Speech (Live Cloud + CUDA) | `838.401 ms` | **`826.751 ms`** | **`969.043 ms`** | `993.862 ms` | `1,189.094 ms` | `153,158 B` |

*(Direct Smart Visual Token Gating comparison on `youtube_test.mp4` with live `deepseek-flash` + CUDA Kokoro `am_michael`: Turn 0 with `visual_changed=True` and 1 `320×320` JPEG = **`1,189.1 ms`** TTFAB; Turn 1 with `visual_changed=False` and 0 image bytes = **`715.5 ms`** TTFAB — a **~474 ms** speedup on static turns.)*

#### Phase 4 — Tri-Modal Barge-In & Context Reconciliation (`N = 10` runs)
| Metric | Measured Result | Target |
| :--- | :---: | :---: |
| **Server Barge-In Cutoff (Mean / P50 / P95 / Max)** | `0.568` / **`0.613`** / `0.794` / `0.824 ms` | `< 150 ms` |
| **Closed-Mouth False Barge-In Rejection** | **100.0%** | `100%` |
| **`played_ms` Context Truncation Exact Match** | **100.0%** | `100%` |

---

### 5.2 Live Real-YouTube-Video End-to-End Verification (`scripts/test_live_video_e2e.py`)

Streamed a real talking-head YouTube video (`benchmarks/fixtures/youtube_test.mp4`, H.264 `854×480@25fps` + AAC `44.1 kHz` stereo, resampled to 16 kHz 32 ms PCM + ~5 fps `384×384` JPEGs) over live `/ws/stream` against a **single `uvicorn` process** (zero `llama-server`):

| Stage / Capability (Live Real Video Stream) | Verified Result (`406d58f`) |
| :--- | :--- |
| **`start_interview` Opening Greeting** | **`499,104 B`** 24 kHz CUDA Kokoro PCM — *"Hi there! I'm Alex, thanks for joining me today. To kick things off, could you introduce yourself and tell me a bit about what you've been working on lately?"* |
| **Phase 1 — Silero VAD + Hybrid ASR (`Parakeet TDT v3` + `Zipformer`)** | `285` VAD speech frames, `31` live Zipformer partials, Parakeet TDT v3 final: **`"Asked multiple times throughout the interview process. And in this video, I will explain why we interviewers ask this question, and I will explain how you can prepare for this question in the best way."`** |
| **Phase 1 — `ERes2NetV2` Speaker Continuity** | Enrolled `same_speaker` (`0.8671` / `0.8462` / `0.8484` cosine) |
| **Phase 2 — MediaPipe `FaceLandmarker` + `DynamicVisualBuffer`** | **`52 / 52` (`100.0%`)** real human face + `bbox` detections; **`51.92%`** frame drop & **`87.98%`** estimated visual token savings on active talking-head motion |
| **Phase 3 — `DeepSeek V4.1` (`deepseek_v4`, `none`, Vision) + CUDA Kokoro `am_michael`** | Steady-state TTFAB **`717.54 – 861.62 ms`** (`941,632 B` total PCM across 3 turns; Turn 1 `3,922.46 ms` includes 10 s utterance Parakeet finalize + Turn-0 `320px` vision encode) |
| **Phase 3 — `Simulation` Offline Fallback** | **`122.02 ms`** TTFAB (`502,108 B` PCM) |
| **Phase 4 — Live Mid-Speech Barge-In Cutoff** | **`0.725 ms`** server cutoff (`0.532 ms` second run) + exact `[interrupted by user]` truncation |
| **Stability — Zero-Error Log Gate & Pytest** | **PASSED** (`0` Tracebacks, `0` Task exceptions, `0` ConnectTimeout, `0` WinError 10054) · **`34 / 34` pytest passed** |

---

## 6. Interactive 2D Male Technical Interviewer Avatar (`Alex`) & Studio WebM Recorder

### 6.1 6-State Pixel-Aligned 2D Avatar (`frontend/avatar.js`)
The browser HUD renders **Alex** (`#avatar-canvas`, 420×420 display backed by 512×512 offscreen compositing canvases) paired with the natural **Kokoro `am_michael`** male voice (or Piper `en_US-ryan-medium` fallback):
- **Assets (`frontend/assets/avatar/`):** Six pixel-aligned 512×512 Nano Banana JPEGs (`neutral.jpg`, `blink.jpg`, `mouth_mid.jpg`, `mouth_open.jpg`, `eyes_left.jpg`, `eyes_right.jpg`).
- **Independent Feathered Region Compositing:** Pre-built elliptical radial-gradient alpha masks animate the **Eye Band (`cx=0.50, cy=0.382, rx=0.175, ry=0.055`)** (tracking user gaze/head yaw + micro-saccades + `150 ms` blinks + barge-in blinks) independently from the **Mouth Band (`cx=0.50, cy=0.545, rx=0.115, ry=0.060`)** (spring-damped 16 ms `agentRms` lip-sync snapping cleanly closed on `<150 ms` barge-in).
- **Standalone Verification:** Clicking **Test Avatar** (`#btn-test-avatar`) previews a 4-second choreographed animation via `window.AgentAvatarHooks` before connecting mic/webcam.

### 6.2 Built-In WebM Studio Demo Recorder (`frontend/recorder.js`)
- **Studio Composite (`1280×720@30fps`):** Composites mirrored webcam + Sci-Fi HUD Face Tracker (left), 2D Avatar (right), top status/TTFAB pills, bottom AV-VAD/gaze/mouth/speaker/barge-in telemetry bar, and rolling transcript subtitles.
- **Full Tab Mode:** Captures the full browser tab via `getDisplayMedia`.
- **Dual-Track Audio Mixing:** Dynamically taps `micStream` and `playbackMixDest.stream` (`AgentRecorderBridge`) into a shared `MediaStreamAudioDestinationNode` (with a silent keep-alive oscillator so **Test Avatar** records cleanly), encoding `vp9,opus` → `vp8,opus` → `webm` at `3.5 Mbps` into `multimodal_voice_agent_demo_<timestamp>.webm`.

---

## 7. Trade-Offs, Limitations & Future Work

1. **Parakeet TDT 0.6B v3 CPU Finalize Latency vs. Transcript Quality:** Prebuilt `sherpa-onnx 2.0.4` wheels ship CPU-only execution (`num_threads=4` is optimal at `814 ms` warm on a 4 s clip, `~1.9–2.1 s` on long 10–12 s monologues). This trades ~0.8 s of post-utterance compute for near-human punctuated English; live Zipformer partials keep the UI visually instantaneous while the user speaks.
2. **Cloud Round-Trip vs. Local Privacy:** Moving multimodal reasoning to DeepSeek V4.1 (`deepseek-flash`) eliminates 2.8 GB of local VLM weights and separate server management while improving technical interview intelligence dramatically, at the cost of ~200–350 ms HTTPS RTT (`715–862 ms` steady TTFAB including GPU Kokoro). All perception (VAD, ASR, Speaker ID, Face Landmarker, Visual Filter) and TTS remain 100% local.
3. **Future Work:**
   - **GPU-Accelerated Parakeet TDT v3:** Enable `CUDAExecutionProvider` for `sherpa-onnx` once official CUDA 13 wheels are published, cutting utterance finalize latency from `~814 ms` to `< 120 ms` and bringing full end-to-end spoken turns strictly under `500 ms`.
   - **Adaptive Mid-Turn Backchannels:** Emit subtle acoustic acknowledgments ("mm-hmm", "got it") during long candidate technical explanations using `Smart Turn v3` pause probabilities.
