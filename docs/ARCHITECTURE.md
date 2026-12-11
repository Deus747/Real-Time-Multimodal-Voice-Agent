# Technical Architecture Blueprint

This document provides the low-level protocol specifications, concurrency flows, API schemas, repository module map, and configuration tuning guide for the streamlined **Real-Time Multimodal Voice Agent** (`D:\projects\Wipro` — DeepSeek V4.1 Vision + Hybrid Parakeet TDT 0.6B v3 / Zipformer ASR + CUDA Kokoro `am_michael`).

---

## 1. End-to-End Sequence Diagrams

### 1.1 Normal Multimodal Turn (Pre-Roll, Hybrid ASR, Smart Visual Gating & CUDA Kokoro)

```mermaid
sequenceDiagram
    autonumber
    participant Client as Browser Client<br/>(AudioWorklet + Canvas + Mic Meter)
    participant Server as FastAPI + SessionOrchestrator
    participant Local as Local Edge Workers<br/>(Silero / Zipformer / Parakeet / ERes2NetV2 / SmartTurn)
    participant Engine as DeepSeekV4Engine<br/>(DeepSeek V4.1 + CUDA Kokoro)

    Note over Client,Local: Idle Pre-Roll + Continuous Streaming Ingestion (16 kHz / 32 ms PCM + ~4.5 fps JPEG)
    Client->>Server: Binary 0x01 [epoch:u32][1024B PCM16]
    Server->>Server: Buffer last 8 frames (256 ms) in _pre_roll_pcm while idle
    Server->>Local: Silero VAD v6 (0.165 ms P50) -> is_speech=true
    Server->>Local: Flush 256 ms pre-roll + live frames -> Zipformer (2023-06-26) partials
    Local-->>Server: Live partial user_transcript (continuous across inter-word pauses)
    Server-->>Client: JSON {type: "user_transcript", is_final: false}
    Server->>Local: asyncio.to_thread(ERes2NetV2 push_speech_frame)

    Note over Client,Local: User Finishes Utterance (Mouth Closed >= 240 ms / Default >= 320 ms)
    Client->>Server: Binary 0x01 (silence frames)
    Server->>Local: asyncio.to_thread(Smart Turn v3 evaluate + FaceState mouth_closed)
    Local-->>Server: TurnCommitEvent (is_turn_complete=true)
    Server->>Local: asyncio.to_thread(Parakeet TDT 0.6B v3 finalize() + 400 ms tail)
    Local-->>Server: Clean punctuated English transcript
    Server-->>Client: JSON {type: "epoch_sync", epoch: N} + {type: "agent_state", state: "AGENT_SPEAKING"}

    Note over Server,Engine: Pipelined Cloud VLM SSE -> 3-Word ClauseSplitter -> CUDA Kokoro am_michael
    Server->>Engine: stream_response(InferenceRequest, metadata={visual_changed, turn_index})
    Engine->>Engine: Attach 1 <=320px JPEG ONLY if visual_changed / turn 0 / visual query
    Engine-->>Server: First AudioOutputChunk (20 ms / 960 B 24 kHz PCM + text_delta)
    Server-->>Client: JSON {type: "telemetry", vad_ms, eou_ms, asr_ms, ttfab_ms}
    Server-->>Client: Binary 0x11 [epoch:u32][start_ms:f32][end_ms:f32][PCM24k]
    Client->>Client: AudioWorklet 24 ms prebuf -> 24->48 kHz resample -> 16 ms agentRms -> 2D Avatar lip-sync
    Engine-->>Server: Remaining 20 ms chunks ... is_final=true
    Server-->>Client: JSON {type: "stream_end", epoch: N} + {type: "agent_state", state: "IDLE"}
```

### 1.2 Tri-Modal Barge-In, Speaker-Safe Mode & `played_ms` Context Truncation

```mermaid
sequenceDiagram
    autonumber
    participant Client as Browser Client<br/>(playback-processor.js)
    participant Orch as SessionOrchestrator
    participant BI as BargeInController
    participant Ctx as ChunkAlignmentLedger
    participant Eng as Active InferenceEngine

    Note over Client,Eng: Agent actively streaming Epoch N (24 kHz PCM — greeting or reply)
    Client-->>Orch: JSON {type: "playback_ack", epoch: N, played_ms: 1140.0}
    Client->>Orch: Binary 0x01 (consecutive 32 ms frames: prob>=0.78, RMS>=0.022)
    Orch->>BI: process_step(vad_event, latest_face, pcm16, played_ms=1140.0)

    alt elapsed < 250 ms AEC grace OR (face_present && mouth_closed) OR (speaker_safe && face_absent)
        BI-->>Orch: None (suppressed_false_barge_in += 1; echo guard returns early so no false turn opens)
    else Stage 1 Confirmed (mouth_open / lip_energy>=0.008 & jaw_open>=0.16, or audio fallback)
        BI->>BI: EpochCounter.next() -> Epoch N+1
        BI->>Orch: _on_server_barge_in_cancel(new_epoch=N+1, played_ms=1140.0)
        Orch->>Eng: engine.cancel(N) + inference_task.cancel() (abort HTTPS SSE + TTS tasks)
        Orch->>Ctx: truncate_at_played_ms(epoch=N, played_ms=1140.0)
        Ctx-->>Orch: "<heard words only> [interrupted by user]"
        Orch->>Orch: Flush 256 ms pre-roll into interrupting user turn
        Orch-->>Client: JSON {type: "epoch_sync", epoch: N+1}
        Orch-->>Client: JSON {type: "transcript", epoch: N, interrupted: true}
        Orch-->>Client: JSON {type: "barge_in", stage: 1, cutoff_latency_ms: 0.53-0.73}
        Client->>Client: playback-processor flush (2.5 ms linear ramp-down, drop all epoch != N+1)
        Client->>Client: 2D Avatar snaps mouth closed + reactive blink

        Note over BI,Orch: Stage 2 Async Verification (~350 ms later, non-blocking)
        BI->>BI: asyncio.to_thread(ERes2NetV2 verify_window)
        BI-->>Orch: _on_stage2_verified(same_speaker / different_speaker, score)
        Orch-->>Client: JSON {type: "barge_in", stage: 2, speaker_status, speaker_score}
    end
```

### 1.3 Smart Visual Token Gating Loop

```mermaid
sequenceDiagram
    autonumber
    participant Client as Browser (~4.5 fps JPEG)
    participant Video as Latest-Frame-Wins<br/>Video Worker
    participant Filter as DynamicVisualBuffer<br/>+ MediaPipe FaceLandmarker
    participant Orch as SessionOrchestrator<br/>(_latest_keyframe_id)
    participant Cloud as DeepSeekV4Engine<br/>(deepseek-flash)

    Client->>Video: Binary 0x02 [epoch][384x384 JPEG] (overwrites _pending_video slot)
    Video->>Filter: asyncio.to_thread(_process_vision_sync)
    Filter-->>Video: FaceStateEvent (3.36 ms P50) + KeyframeEvent (only if salient)
    Video-->>Client: JSON {type: "face_state", bbox, irises, gaze, mouth_state}

    opt Salient Keyframe Emitted (dHash>=8 OR SSIM<0.86 OR motion>=0.055, interval>=1200 ms)
        Video->>Orch: _latest_keyframe_id = keyframe.frame_id
        Video-->>Client: JSON {type: "keyframe", jpeg_b64, drop_rate_pct, token_savings_pct}
    end

    Note over Orch,Cloud: On User Turn Commit (turn_index = T)
    Orch->>Orch: visual_changed = (T == 0) || (_latest_keyframe_id != _last_sent_keyframe_id)
    Orch->>Cloud: InferenceRequest(keyframes_jpeg, metadata={visual_changed, turn_index: T})
    alt vision_enabled && (visual_changed || T == 0 || is_explicit_visual_query())
        Cloud->>Cloud: Downscale latest keyframe to <= 320x320 JPEG & attach image_url (1 image max)
    else Static Scene Turn
        Cloud->>Cloud: Send 0 image bytes + compact MediaPipe gaze/mouth/speaker context tags (~474 ms faster)
    end
```

---

## 2. Wire Protocol Specifications

Both **Binary WebSocket (`/ws/stream`)** and **WebRTC `RTCDataChannel` (`av_control`, `ordered: true`)** share the identical binary and JSON wire framing handled by `SessionOrchestrator.handle_binary_packet()` and `SessionOrchestrator.handle_json_message()`.

### 2.1 Binary Frame Layout (Little-Endian)

| Message Constant | Byte 0 (`uint8`) | Direction | Header Struct | Header Size | Payload |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `MSG_AUDIO_IN` | `0x01` | Client → Server | `<BI` (`type`, `epoch: uint32`) | **5 bytes** | `1,024` bytes (`512` samples @ 16 kHz mono Int16 PCM, 32 ms) |
| `MSG_VIDEO_IN` | `0x02` | Client → Server | `<BI` (`type`, `epoch: uint32`) | **5 bytes** | `384×384` JPEG bytes (`q=0.68`, ~4.5 fps async pump) |
| `MSG_AUDIO_OUT` | `0x11` | Server → Client | `<BIff` (`type`, `epoch: uint32`, `start_ms: float32`, `end_ms: float32`) | **13 bytes** | `960` bytes (`480` samples @ 24 kHz mono Int16 PCM, 20 ms chunks) |

- **Zombie Packet Rejection:** On receipt of `0x11`, `frontend/app.js` reads `epoch = view.getUint32(1, true)`. If `epoch !== activeEpoch`, the frame is discarded immediately before reaching `playback-processor.js`.

### 2.2 JSON Control & Telemetry Schemas

#### Client → Server JSON Messages
| `type` | Required / Optional Fields | Behavior |
| :--- | :--- | :--- |
| `start_interview` | — | Triggers `handle_start_interview()`: streams Alex's opening greeting through the active engine's TTS (interruptible `<150 ms`) and records it in `ConversationContextManager`. |
| `barge_in` | `epoch: int`, `played_ms: float`, `new_epoch?: int` | Immediate client-initiated barge-in; cancels inference, bumps epoch, truncates assistant turn at `played_ms`. |
| `playback_ack` | `epoch: int`, `played_ms: float` | Sent every ~80 ms by `playback-processor.js` so the server holds an accurate client playback cursor. |
| `text_turn` | `text: str`, `epoch?: int` | Triggers an explicit multimodal turn (auto-cancels any active turn first). |
| `set_engine` | `profile: "deepseek_v4" \| "simulation"` | Live-switches `SessionOrchestrator` engine (`cloud_api` also accepted as alias), warms it up, and returns `engine_switched`. |
| `set_barge_in_sensitivity` | `mode: "strict" \| "balanced" \| "fast"` | Applies `BARGE_IN_SENSITIVITY_PRESETS[mode]` live and returns `barge_in_sensitivity` ACK. |
| `set_speaker_safe` | `enabled: bool` | Enables/disables **Speaker-Safe Mode** (locks `strict` thresholds + suppresses acoustic-only triggers without visible mouth motion while Alex speaks). |

#### Server → Client JSON Messages
| `type` | Key Fields | Purpose |
| :--- | :--- | :--- |
| `epoch_sync` | `epoch: int` | Synchronizes active monotonic epoch across client and `playback-processor.js`. |
| `agent_state` | `state: "IDLE" \| "USER_SPEAKING" \| "AGENT_SPEAKING" \| "BARGE_IN"` | Drives UI status pill and 2D Avatar state aura ring. |
| `vad` | `is_speech: bool`, `probability: float`, `state: str` | Real-time VAD waveform and speech state HUD (throttled every 3rd silent frame). |
| `user_transcript` | `text: str`, `is_final: bool`, `epoch: int` | Live incremental Zipformer partials (`is_final: false`) and Parakeet TDT 0.6B v3 punctuated final (`is_final: true`). |
| `transcript` | `role: "user" \| "assistant"`, `epoch: int`, `text: str`, `is_delta: bool`, `interrupted: bool` | Streaming assistant deltas, opening greeting, user turns, and `[interrupted by user]` replacements. |
| `face_state` | `face_present`, `gaze_direction`, `yaw`, `pitch`, `roll`, `mouth_state`, `jaw_open`, `mar`, `lip_motion_energy`, `context_tag`, `bbox`, `left_eye`, `right_eye`, `left_iris`, `right_iris`, `nose_tip`, `mouth_box`, `mouth_points`, `landmarks_subset` | Drives 60 FPS Sci-Fi HUD Face Tracker and 2D Avatar eye-gaze tracking. |
| `speaker_id` | `status`, `score`, `enrolled` | Updates `ERes2NetV2` speaker continuity badge (`enrolling`, `same_speaker`, `uncertain`, `different_speaker`). |
| `keyframe` | `frame_id`, `jpeg_b64`, `dhash_distance`, `ssim_score`, `drop_rate_pct`, `token_savings_pct`, `frames_kept`, `frames_received` | Updates Visual Keyframe Buffer strip and compression KPIs. |
| `barge_in` | `stage: 1 \| 2`, `epoch`, `previous_epoch`, `played_ms?`, `reason`, `cutoff_latency_ms?`, `suppressed_false_barge_in?`, `speaker_status?`, `speaker_score?` | Triggers client `AudioWorklet` flush (`stage: 1`) and updates barge-in / bystander verification metrics (`stage: 2`). |
| `telemetry` | `vad_ms?`, `eou_ms?`, `asr_ms?`, `vlm_ttft_ms?`, `tts_ttfa_ms?`, `ttfab_ms?`, `total_from_silence_ms?`, `summary` | Updates live latency waterfall bars and rolling P50/P95 KPIs. |
| `stream_end` | `epoch: int` | Signals `playback-processor.js` to drain remaining pre-buffered samples cleanly. |
| `engine_switched` | `profile: str`, `health: object` | Confirms live engine switch and new backend readiness. |
| `barge_in_sensitivity` | `mode`, `onset_frames_required`, `barge_in_vad_threshold`, `barge_in_rms_threshold` | Confirms applied barge-in preset. |

---

## 3. REST, WebRTC & WebSocket API Reference (`backend/main.py`)

| Method & Path | Request Body / Query | Response | Notes |
| :--- | :--- | :--- | :--- |
| **`GET /api/health`** | — | `{status, active_profile, available_profiles, models_dir, engine, cloud_api, active_sessions}` | `cloud_api` returns masked `api_key_set: bool`, `base_url`, `model`, `reasoning_effort`, `vision_enabled`, `tts_backend`, `tts_voice` (never raw key). |
| **`POST /api/config/engine`** | `{"profile": "deepseek_v4" \| "simulation"}` | `{"status": "ok", "active_profile", "engine": <health>}` | Returns HTTP `400` on unknown profile name. |
| **`POST /api/config/cloud`** | `{"api_key?": str, "base_url?": str, "model?": str, "reasoning_effort?": "none"\|"minimal"\|"low"\|"high", "vision_enabled?": bool, "tts_backend?": "kokoro"\|"piper", "tts_voice?": str, "activate": true}` | `{"status": "ok", "active_profile", "cloud_api": <masked>}` | Updates server memory + immediately reconfigures or hot-switches all live active sessions onto `deepseek_v4`; HTTP `400` on invalid `reasoning_effort`. |
| **`POST /webrtc/offer`** | `{"sdp": str, "type": "offer", "profile?": str}` | `{"sdp": str, "type": "answer"}` | Establishes `aiortc` `RTCPeerConnection` (defaulting to `config.active_profile`) with live audio/video tracks + `av_control` `RTCDataChannel`. |
| **`WS /ws/stream`** | `?profile=<profile_name>` (optional, defaults to `deepseek_v4`) | Bidirectional Binary + JSON stream | Full-duplex WebSocket transport with serialized `asyncio.Lock` sends and automatic session cleanup. |
| **`GET /`** | — | Static HTML5/JS/CSS + Worklets + Avatar assets | Serves `frontend/` directly with zero build step. |

---

## 4. Repository Module Map

```text
D:\projects\Wipro\
├── README.md                              # Evaluator front page, rubric coverage, quickstart
├── REPORT.md                              # Full engineering report & benchmark analysis
├── Plan.md                                # Initial problem breakdown & rubric lock
├── run_agent.bat                          # 1-process ~2s Windows launcher (uvicorn + auto-open browser)
├── Dockerfile & docker-compose.yml        # Reproducible container setup (mounts ./models -> /app/models)
├── .env.example                           # DeepSeek V4.1 env template (secrets stay in gitignored .env)
├── config/
│   └── default.yaml                       # Central configuration for perception, barge-in, 4-stage Alex prompt & 2 profiles
├── backend/
│   ├── main.py                            # FastAPI server, REST hot-switch APIs, WebRTC (/webrtc/offer), WS (/ws/stream)
│   ├── config.py                          # Pydantic/dataclass loader + ensure_local_model_env() cache pinning
│   ├── core/
│   │   ├── events.py                      # Typed dataclasses + thread-safe EpochCounter
│   │   ├── bus.py                         # Bounded AsyncEventBus + purge_stale_epoch()
│   │   ├── session.py                     # SessionOrchestrator (256 ms pre-roll, off-loop workers, greeting, visual gating)
│   │   ├── context.py                     # ConversationContextManager + ChunkAlignmentLedger (played_ms truncation)
│   │   └── telemetry.py                   # StageProfiler (perf_counter_ns + P50/P95/P99 aggregation)
│   ├── audio/
│   │   ├── vad.py                         # Silero VAD v6 ONNX + TEN VAD / energy fallback
│   │   ├── asr.py                         # Hybrid NVIDIA Parakeet TDT 0.6B v3 (final) + Zipformer 2023-06-26 (partials)
│   │   ├── speaker_id.py                  # 3D-Speaker ERes2NetV2 (1.0 s enroll + 1.2 s rolling window)
│   │   └── turn_detector.py               # Pipecat Smart Turn v3 ONNX + mouth_closed AV-EOU fusion
│   ├── vision/
│   │   ├── frame_filter.py                # DynamicVisualBuffer (384x384, dHash/SSIM/motion, optional MobileCLIP2)
│   │   └── face_features.py               # Thread-affine MediaPipe FaceLandmarker (478 pts, 52 blendshapes, pose)
│   ├── barge_in/
│   │   └── controller.py                  # Two-stage Tri-Modal BargeInController + Strict/Balanced/Fast + Speaker-Safe
│   └── inference/
│       ├── __init__.py                    # create_engine() factory (deepseek_v4 / cloud_api alias / simulation)
│       ├── base.py                        # InferenceEngine ABC, ClauseSplitter, StreamingThinkFilter, CUDA Kokoro & Piper TTS
│       ├── cloud_api.py                   # DeepSeekV4Engine (CloudAPIEngine alias): Vision gating, TLS prewarm, Kokoro/Piper
│       └── simulation.py                  # Deterministic offline replay engine + Piper / CUDA Kokoro TTS
├── frontend/
│   ├── index.html & styles.css            # Control room HUD, DeepSeek V4.1 drawer, Start Interview, Mic Meter, Speaker-Safe
│   ├── app.js                             # WebRTC/WS client, binary framer, 60 FPS Sci-Fi HUD Face Tracker, AgentRecorderBridge
│   ├── avatar.js                          # 60 FPS 6-state feathered-mask Male Technical Interviewer 2D Avatar (Alex)
│   ├── recorder.js                        # Built-in Studio Composite (1280x720@30fps) & Full Tab WebM Recorder
│   ├── assets/avatar/*.jpg                # 6 pixel-aligned 512x512 Nano Banana portraits
│   └── worklets/
│       ├── capture-processor.js           # 16 kHz / 32 ms unity-gain anti-aliased capture AudioWorklet
│       └── playback-processor.js          # 24->48 kHz fractional resampler, 24 ms prebuf, 2.5 ms flush, played_ms
├── benchmarks/
│   ├── fixtures.py                        # Synthetic audio/video fixture generators
│   ├── run_benchmarks.py                  # Automated multi-run Phase 1-4 + CUDA Kokoro + DeepSeek V4.1 benchmark harness
│   └── results/                           # benchmark_summary.json & benchmark_report.md
├── scripts/
│   ├── check_gpu.py                       # GPU, ONNX Runtime CUDA provider & local model inventory diagnostic
│   ├── download_models.py                 # Self-contained edge model downloader & verifier (10/10 artifacts)
│   └── test_live_video_e2e.py             # Live real-YouTube-video E2E verification (single uvicorn + Zero-Error Gate)
├── docs/
│   ├── ARCHITECTURE.md                    # This technical blueprint
│   └── DEMO_GUIDE.md                      # 3-minute submission demo video recording playbook
└── tests/                                 # 34 pytest unit & integration tests (perception, inference, WS/WebRTC/REST)
```

---

## 5. `config/default.yaml` Tuning Guide

| Section & Key | Default | Effect & When to Tune |
| :--- | :---: | :--- |
| `active_profile` | `"deepseek_v4"` | Default live profile (`simulation` for zero-network offline CI/demo). |
| `vad.threshold` / `neg_threshold` / `min_silence_ms` | `0.42` / `0.28` / `220` | Tuned to catch softer voices cleanly while avoiding mid-word dropouts. Raise `threshold` (`0.50`) in very noisy rooms. |
| `speaker_id.same_speaker_threshold` / `different_speaker_threshold` | `0.55` / `0.45` | Cosine similarity thresholds for `ERes2NetV2` (`0.8555` same vs `0.2391` diff measured). |
| `turn_detector.silence_ms_mouth_closed` / `silence_ms_mouth_open` / `silence_ms_default` | `240` / `550` / `320` | Natural conversational turn pacing: holds mid-thought pauses while mouth is visibly open (`550 ms`) and commits smoothly when mouth closes (`240 ms`, deterministic upper bound `max(1.5x, 320 ms)`). |
| `vision.dhash_threshold` / `ssim_threshold` / `motion_threshold` / `min_keyframe_interval_ms` | `8` / `0.86` / `0.055` / `1200` | Tuned for active talking heads (`52–97%` frame drop, `88–99%` visual token savings). Lower thresholds (`6` / `0.90` / `0.035` / `500`) to capture smaller visual shifts faster. |
| `barge_in.onset_frames_required` / `require_mouth_when_face_present` | `4` / `true` | Runtime live presets (`Strict: 5`, `Balanced: 4`, `Fast: 2`) plus **Speaker-Safe Mode** override acoustic thresholds via UI without restarting. |
| `profiles.deepseek_v4.model` / `reasoning_effort` / `vision_enabled` | `deepseek-flash` / `none` / `true` | Keep `reasoning_effort: "none"` for fastest multimodal turns (`715–862 ms` steady); switch to `low` for deeper system-design reasoning. |
| `profiles.deepseek_v4.tts_backend` / `tts_voice` | `kokoro` / `am_michael` | Uses RTX 5060 Ti `CUDAExecutionProvider` (`146.9 ms` P50 streaming TTFA); switch to `piper` (`en_US-ryan-medium`) on CPU-only laptops (`121.4 ms` P50). |
