# Architecture

The voice agent runs as a single FastAPI/Uvicorn process. Each client connection gets a `SessionOrchestrator`; the heavy shared models are warmed once at startup. Audio and images arrive over WebRTC or a binary WebSocket, the reply is pre-generated during the end-of-turn pause, and every outbound packet is tagged with a monotonic epoch so a barge-in can invalidate work already in flight.

## 1. Process model

- **One event loop.** Uvicorn runs a single asyncio loop. Inbound audio handling stays on the loop only for VAD scoring, buffer bookkeeping and dispatch.
- **Off-loop GPU work.** ASR, Smart Turn evaluation, speaker verification, vision processing, Kokoro synthesis and the vision worker run in `asyncio.to_thread`. LLM streaming is async HTTP against `llama-server`.
- **One session per connection.** `SessionOrchestrator` owns the VAD state machine, the utterance buffers, the speculative task, the active inference task, the context ledger and the outbound send callbacks. It keeps one long-lived video worker task and short-lived tasks for partial ASR, EOU evaluation, speaker scoring, speculation and the active inference stream; `_spawn_task()` attaches an exception consumer, and `close()` cancels the set.
- **Shared heavy models.** The llama-server child process, the Parakeet TDT model and the Kokoro ONNX session are process-wide. `create_engine()` returns a lightweight engine object per session that uses them; each session constructs its own VAD, Smart Turn, speaker and presence modules.
- **Startup prewarm.** The lifespan task starts llama-server, primes the system-prompt prefix, warms every Parakeet length bucket up to 20 s, warms Kokoro token lengths 1–64, and synthesizes all reply openers. `GET /api/health` exposes `prewarm.done`; `_create_session()` waits on it, so no live session starts cold.
- **Presence and capture are per session.** `PresenceTracker` debounces the face events into leave/return/look-away state and drives proactive check-ins. `SessionCapture` is a no-op unless `VOICE_AGENT_CAPTURE_DIR` is set; when enabled it writes every inbound packet with its timestamp for `benchmarks.replay`.

## 2. Module map

| Path | Responsibility |
| :--- | :--- |
| `backend/main.py` | FastAPI app, lifespan prewarm, `/api/health`, WebRTC offer, WebSocket stream, static frontend mount, Windows Proactor disconnect handling |
| `backend/config.py` | Pydantic config models, YAML loader (`VOICE_AGENT_CONFIG`), local cache environment, repo-relative path resolution |
| `backend/gpu.py` | CUDA provider selection, `require_cuda()`, GPU session options with small non-spinning host pools, CUDA/cuDNN DLL preload |
| `backend/core/session.py` | `SessionOrchestrator`: audio/video handlers, turn buffers, speculation, EOU commit, inference launch, barge-in reconciliation, presence turns, telemetry emission |
| `backend/core/presence.py` | `PresenceTracker`: debounced `left_view`/`returned`/`looked_away`/`looked_back`/`multiple_faces`/`multiple_faces_cleared`, per-answer away ratio, absent/away/multi-face timers, proactive check-in eligibility |
| `backend/core/capture.py` | `SessionCapture`: opt-in raw packet and timestamp recording (`VOICE_AGENT_CAPTURE_DIR`) for replay |
| `backend/core/bus.py` | `AsyncEventBus`: bounded per-topic queues, drop-oldest backpressure, `purge_stale_epoch()` |
| `backend/core/events.py` | Typed events (`VADEvent`, `TurnCommitEvent`, `FaceStateEvent`, `KeyframeEvent`, `BargeInEvent`, …) and the monotonic `EpochCounter` |
| `backend/core/context.py` | Conversation history, cache-stable message building, live-context tag, `ChunkAlignmentLedger` for `played_ms` truncation and exchange retraction |
| `backend/core/telemetry.py` | `StageProfiler`: nanosecond spans, per-turn waterfall, count/mean/min/max/P50/P90/P95/P99 summaries |
| `backend/audio/vad.py` | Silero VAD v6 ONNX on CUDA, 32 ms frames, pre-roll and speech-state machine |
| `backend/audio/asr.py` | Parakeet TDT 0.6B v2 fp32 ONNX on CUDA via `onnx-asr`, 1 s buckets, live partials, 320 ms committed-prefix segmentation, bounded long-tail decodes |
| `backend/audio/turn_detector.py` | Smart Turn v3.2 GPU inference, Whisper mel front end, silence/mouth fusion, fast commit |
| `backend/audio/speaker_id.py` | ERes2NetV2 embeddings, Kaldi-compatible fbank, enrollment and continuity scoring |
| `backend/vision/frame_filter.py` | `DynamicVisualBuffer`: 384×384 downscale, dHash, SSIM, motion, MobileCLIP2 scene gate, keyframe ring |
| `backend/vision/face_features.py` | MediaPipe FaceLandmarker worker: landmarks, blendshapes, pose, gaze, mouth state, lip motion |
| `backend/barge_in/controller.py` | Two-stage AV-VAD barge-in: presets, AEC grace, RMS floor, mouth gate, epoch bump, Stage 2 speaker verification |
| `backend/inference/base.py` | `InferenceEngine` interface, `InferenceRequest`/`AudioOutputChunk`, clause splitter, bracket filter, Kokoro synthesizer, resampling/chunk helpers |
| `backend/inference/lfm3_vl.py` | The reply engine: request building, image gating, GBNF opener grammar and pre-roll, image pre-fill, LLM stream, clause-to-TTS pipeline, timeouts and recovery, epoch cancellation |
| `backend/inference/llama_server.py` | Binary resolution (`LLAMA_SERVER_BIN`), health polling, server arguments, autostart and shutdown |
| `backend/inference/__init__.py` | `create_engine(config)` factory |

## 3. One turn with speculation

```mermaid
sequenceDiagram
    autonumber
    participant C as Browser
    participant T as Transport<br/>WebRTC / WebSocket
    participant O as SessionOrchestrator
    participant G as GPU workers<br/>VAD, ASR, Smart Turn, speaker
    participant E as LFM3VLEngine<br/>llama-server + Kokoro

    Note over C,G: Idle. The last 256 ms of audio sit in the pre-roll deque.
    C->>T: 0x01 audio packet (epoch, 32 ms PCM16)
    T->>O: handle_binary_packet
    O->>G: VAD frame (inline, CUDA)
    G-->>O: speech detected
    O->>O: flush pre-roll + append to turn buffer
    O->>G: partial ASR every 320 ms of new audio
    G-->>O: transcript so far
    O-->>C: user_transcript (is_final=false)

    Note over O,E: 64 ms of silence. Speculation starts. Audio is held.
    O->>O: _start_speculation - snapshot speech chunks
    O->>G: asyncio.to_thread(final ASR on the snapshot)
    G-->>O: speculative transcript
    O->>E: stream_response(cache-stable request)
    E-->>O: AudioOutputChunks into the speculation queue
    Note over O: Any further speech frame cancels the task and discards the queue.

    Note over C,G: User stops. Smart Turn earns a commit.
    O->>G: Smart Turn evaluate (to_thread) every 64 ms after the fast-commit floor
    G-->>O: complete at 0.80 or higher after 224 ms of silence
    O->>O: adopt speculative transcript; bump epoch
    O-->>C: epoch_sync + agent_state=AGENT_SPEAKING
    O-->>C: 0x11 audio chunk (epoch, start_ms, end_ms, PCM24k)
    O-->>C: telemetry (eou_ms, vlm_ttft_ms, tts_ttfa_ms, ttfab_ms)
    E-->>O: remaining chunks
    O-->>C: transcript deltas
    O-->>C: stream_end + agent_state=IDLE
```

The key invariant: the speculative transcript is only adopted if no speech frame arrived after the snapshot. A speech frame cancels the task, so a stale transcript can never be committed. If Smart Turn fires without a speculative task, the session falls back to a normal off-loop `finalize()`.

The request is built for prefix reuse. The system prompt is byte-stable, live perception is appended to the final user message as `[Live context | ...]`, and the exact user text sent is stored in history. Combined with `cache_prompt: true` and `--swa-full` on llama-server, a turn processes only the new suffix of the prompt. History is trimmed in blocks to half when the 48-turn / 16,000-character budget is hit, so a prefix invalidation is rare; when one happens, the remaining history re-prefills once at roughly 130–240 ms for 500–740 tokens.

Vision follows the same per-turn discipline. A turn attaches one keyframe on the first turn, when the latest keyframe's MobileCLIP cosine similarity to the last image sent drops below `vision.scene_change_similarity` (0.85), when that image is older than `vision.image_refresh_s` (30 s), or on an explicit visual question. A talking head stays at roughly 0.87–0.97 cosine against the previous frame, so ordinary turns send no image and stay on the text-only path; image-attached turns are reported as a separate `ttfab_image_ms` series. At turn time the request carries the **freshest** camera frame (`_freshest_frame_jpeg`), not the newest kept keyframe, so the image matches the moment of the question.

Two details keep the image path from paying a second prefill. When a scene change is accepted, `prime_visual(jpeg)` builds exactly the prefix the next turn will use (`system + history + image message`) and pre-fills it into the session's pinned llama-server slot while the user is still talking. It returns a token that the session stores with the keyframe identity, because the primed frame can be older than the newest keyframe; the image gate then compares against the frame the model actually saw. A turn that consumes a primed frame prefills only its new text (39–49 tokens), and its first generated clause is 129–139 ms instead of 172 ms unprimed.

The first audio byte is also decoupled from the model. At startup the configured reply openers are synthesized and cached; the engine plays one through a pre-roll stream while the LLM generates the rest, and the GBNF grammar forces the same opener text so the words heard match the transcript. TTFAB therefore counts the opener byte, while `vlm_ttft_ms` (the model's first generated clause) and `opener_ms` are recorded separately.

Presence is a per-session rule layer over the face events (MediaPipe `FaceLandmarker` runs with `vision.max_faces = 3` and picks the largest face as primary). `PresenceTracker.observe()` debounces per-frame face state into `left_view` (≥ 1.5 s out of frame), `returned`, `looked_away` (≥ 1.0 s off-camera, tracking side vs general direction), `looked_back`, `multiple_faces` (≥ 1.0 s with >1 face visible), and `multiple_faces_cleared` (≥ 1.5 s back to one face), and carries an away ratio per answer. `SessionOrchestrator` turns the latest state into one natural live-context sentence per turn, emits a `presence` HUD message, counts the events in telemetry, and — when `presence.proactive` is true and the agent is idle — launches one proactive `[Event: ...]` turn per episode after `prompt_absent_after_s` (8 s) out of view, `prompt_multi_face_after_s` (3 s) with >1 face visible, or `prompt_away_after_s` (6 s) looking off to the side / away (with 20 s cooldowns). A return after an absence prompt schedules one welcome-back turn after a 1.5 s grace period, cancelled if the candidate starts talking first.

### 3.1 Camera path and capture timestamp

The browser encodes each camera frame synchronously (10–14 ms) before sending it; canvas `toBlob` would use a background encoder pool that starves for about 400 ms under model load and put camera → `face_state` at 528 ms P50. The pose is sent before the keyframe filter, so presence and overlay do not wait on vision gating. Video packets carry the client capture timestamp, and the session records `vision_transport_ms` and `vision_lag_ms` from it, which makes the full camera-to-overlay latency observable in the HUD instead of only the server-side processing time.

## 4. Barge-in

```mermaid
sequenceDiagram
    autonumber
    participant C as Browser<br/>playback worklet
    participant O as SessionOrchestrator
    participant B as BargeInController
    participant G as GPU workers
    participant E as Active engine

    Note over C,E: Agent is speaking epoch N.
    C-->>O: playback_ack (epoch=N, played_ms)
    C->>O: 0x01 frames with speech onset
    O->>B: process_step(vad, face, pcm, played_ms)

    alt AEC grace, RMS floor, or face present with mouth closed
        B-->>O: None
        Note over B: suppressed_false_barge_in += 1
    else Stage 1 confirmed after onset frames
        B->>B: EpochCounter advances to N+1
        B->>O: cancel callback(new_epoch, played_ms)
        O->>E: cancel(N) + task.cancel()
        O->>O: bus.purge_stale_epoch(N+1)
        alt played_ms < 200 ms
            O->>O: retract exchange + re-seed committed audio into ASR
        else played_ms >= 200 ms
            O->>O: truncate assistant text at played_ms
        end
        O-->>C: epoch_sync(N+1)
        O-->>C: transcript(interrupted=true, text heard so far)
        O-->>C: barge_in(stage=1, cutoff_latency_ms)
        C->>C: drop old-epoch packets and ramp down in 2.5 ms
        B->>G: Stage 2 speaker verification (to_thread, ~350 ms later)
        G-->>B: same_speaker / different_speaker + score
        O-->>C: barge_in(stage=2, speaker_status, speaker_score)
    end
```

`played_ms` is the minimum of the sent/acknowledged playback position and wall-clock time since the first audio byte, because a speculative reply is sent in a burst and the sent position can run far ahead of what the user heard. The Stage 2 verification never delays the cutoff; it only updates the speaker badge and context.

## 5. Concurrency and epochs

| Concern | Mechanism |
| :--- | :--- |
| Monotonic invalidation | `EpochCounter` in `core/events.py`; every binary packet carries an epoch, and the client drops audio whose epoch is not current |
| Stale queue contents | `AsyncEventBus.purge_stale_epoch()` drains queued events for epochs older than the new one |
| Stale generation | `InferenceEngine` keeps an epoch-scoped cancellation event and an abort callback; `cancel(epoch)` aborts the llama-server request and stops TTS |
| Slow vision | Latest-frame-wins `_pending_video` slot and a dedicated worker task; a new frame overwrites an unprocessed one |
| Slow perception | Partial ASR, final ASR, Smart Turn, speaker ID and vision run through `asyncio.to_thread`, never inline on the audio path |
| CPU oversubscription | `backend/gpu.py` gives every ONNX session one host thread, one inter-op thread and disables intra-op spinning |
| Send ordering | Transports serialize sends (WebSocket lock; WebRTC data channel is ordered) and tolerate disconnects without raising into the session |
| Background task errors | Session tasks attach a done-callback that consumes exceptions; a failed speculative task cannot kill the connection |

The async generators and cancellation points are all epoch-aware: a task that wakes up after a barge-in sees `is_valid(epoch) == false` and exits without sending.

### 5.1 Robustness and recovery

`llm.request_timeout_s` (30 s) bounds a whole request, `llm.first_token_timeout_s` (4 s) bounds the wait for the first token, `llm.stall_timeout_s` (6 s) bounds a stalled stream, and `llm.prime_timeout_s` (12 s) bounds a background image prime. On a first-token or stall timeout the engine speaks `llm.recovery_line`, records the failure and lets the watchdog restart the auto-started server; a turn that hits the timeout is ended rather than left hanging. `_watchdog()` probes `/health` every `llm.watchdog_interval_s` (5 s) and restarts a dead child process. Stop sequences, `repeat_penalty` 1.12 and a markdown/list-marker filter keep a generated reply speakable before it reaches TTS. Each completed turn logs one `[TURN]` line with TTFAB, EOU, ASR, first generated clause, opener time, TTS, launch-to-audio, the speculative flag and image state; proactive turns log `proactive=True`.

## 6. Wire protocol

Both transports carry the same framing. The WebRTC `av_control` data channel and the WebSocket `/ws/stream` both route binary messages to `SessionOrchestrator.handle_binary_packet()` and text messages to `handle_json_message()`.

### 6.1 Binary packets (little-endian)

| Constant | Byte 0 | Direction | Header | Header size | Payload |
| :--- | :---: | :--- | :--- | :---: | :--- |
| `MSG_AUDIO_IN` | `0x01` | Client → server | `<BI`: type, epoch (`uint32`) | 5 bytes | 1,024 bytes = 512 samples × 16-bit mono PCM at 16 kHz (32 ms) |
| `MSG_VIDEO_IN` | `0x02` | Client → server | `<BId`: type, epoch (`uint32`), client capture timestamp (`float64`, ms since epoch) | 13 bytes | JPEG bytes from the browser frame pump. The timestamp drives `vision_transport_ms` and `vision_lag_ms`. On WebRTC, the video track also delivers decoded BGR frames directly to `handle_video_frame()`. |
| `MSG_AUDIO_OUT` | `0x11` | Server → client | `<BIff`: type, epoch (`uint32`), `start_ms` (`float32`), `end_ms` (`float32`) | 13 bytes | 20 ms chunks of 24 kHz mono PCM16 (960 bytes) |

`struct` format strings in use are exactly `<I` for the inbound epoch, `<BId` for inbound video and `<BIff` for outbound audio. The client checks the epoch at byte offset 1 before passing a chunk to the playback worklet; packets from an older epoch are discarded.

### 6.2 JSON messages

Client → server:

| `type` | Fields | Behavior |
| :--- | :--- | :--- |
| `start_interview` | — | Cancels any active turn and streams the opening greeting with the active engine's TTS |
| `text_turn` | `text` | Starts a turn from typed text through the same inference and TTS path, without audio speculation |
| `barge_in` | `epoch`, `played_ms`, optional `new_epoch` | Client-initiated cancellation and context reconciliation |
| `playback_ack` | `epoch`, `played_ms` | Playback cursor used for exact truncation |
| `set_barge_in_sensitivity` | `mode`: `strict`, `balanced`, `fast` | Applies an onset/threshold preset live |
| `set_speaker_safe` | `enabled` | Forces the strict preset and suppresses acoustic-only triggers when no face is visible |
| `set_thinking_level` | `level`: `off`, `low`, `medium`, `high` | Sets the per-request reasoning budget for the session's next turns |

Server → client:

| `type` | Key fields | Purpose |
| :--- | :--- | :--- |
| `epoch_sync` | `epoch` | Active epoch for the client and playback worklet |
| `agent_state` | `state`: `IDLE`, `AGENT_SPEAKING` | Status indicator and avatar state |
| `vad` | `is_speech`, `probability`, `state` | VAD meter and indicator |
| `user_transcript` | `text`, `is_final`, `epoch` | Live Parakeet partials; `is_final` is false for partials |
| `transcript` | `role`, `epoch`, `text`, `is_delta`, `interrupted` | User turns, assistant deltas, and the truncated text after a barge-in |
| `speaker_id` | `status`, `score`, `enrolled` | Speaker-continuity badge |
| `face_state` | `face_present`, `gaze_direction`, `yaw`, `pitch`, `roll`, `mouth_state`, `jaw_open`, `mar`, `lip_motion_energy`, `context_tag`, `bbox`, eye/iris/nose/mouth geometry | Face overlay, gaze tracking and mouth cues |
| `keyframe` | `frame_id`, `jpeg_b64`, `dhash_distance`, `ssim_score`, `drop_rate_pct`, `token_savings_pct`, `frames_kept`, `frames_received` | Keyframe strip and filter KPIs |
| `barge_in` | Stage 1: `stage`, `epoch`, `previous_epoch`, `played_ms`, `reason`, `cutoff_latency_ms`, `suppressed_false_barge_in`. Stage 2 adds `speaker_status`, `speaker_score` | Cutoff and verification |
| `telemetry` | `vad_ms`, `eou_ms`, `asr_ms`, `vlm_ttft_ms`, `opener_ms`, `llm_first_token_ms`, `tts_ttfa_ms`, `launch_to_audio_ms`, `ttfab_ms`, `speculative`, `image_attached`, `thinking`, optional `spec_start_ms`/`spec_asr_ms`, `summary`; proactive turns set `proactive: true` and omit `ttfab_ms`; thinking turns go to `ttfab_thinking_ms` instead of the TTFAB percentiles | Per-turn waterfall plus rolling summary |
| `presence` | `state`: `looking`, `looking_away`, `absent`; `event`, `present`, `looking_at_camera`, `absent_for_s`, `away_for_s` | Presence badge and proactive-turn state |
| `stream_end` | `epoch` | No more audio for this epoch |
| `barge_in_sensitivity` | `mode`, `onset_frames_required`, `barge_in_vad_threshold`, `barge_in_rms_threshold`, `speaker_safe` | Confirms the applied preset |
| `speaker_safe` | `enabled`, `barge_in` | Confirms speaker-safe state |
| `thinking_level` | `level`, `budget_tokens` | Confirms the applied thinking level |

`telemetry.summary` is the `StageProfiler` snapshot: `metrics.<name>` contains `count`, `mean`, `min`, `max`, `p50`, `p90`, `p95`, `p99`; `counters` holds event counts; `recent_waterfalls` holds the last ten per-turn entries. `ttfab_ms` is recorded in `ttfab_text_ms` or `ttfab_image_ms` as well, so the HUD can show the two series separately. `opener_ms` is the cost of the pre-synthesized opener that supplied the first audio byte; `vlm_ttft_ms` is the model's first generated clause, so the two are never conflated. `vision_lag_ms` and `vision_transport_ms` come from the video packet's capture timestamp. `counters` include `presence_left_view`, `presence_returned`, `presence_looked_away`, `presence_looked_back` and `proactive_turns`.

## 7. HTTP and WebSocket API

| Method and path | Request | Response |
| :--- | :--- | :--- |
| `GET /api/health` | — | `{status, llm: {model, base_url, reachable}, active_sessions, prewarm}`; `prewarm.done` gates new sessions server-side |
| `POST /webrtc/offer` | `{sdp, type}` | `{sdp, type}`; `aiortc` peer connection with audio/video tracks and an ordered control data channel |
| `WS /ws/stream` | Binary packets and JSON text frames | Same messages as the data channel; sends are serialized and disconnects are tolerated |
| `GET /` | — | Static `frontend/` (HTML, CSS, JS, worklets, avatar assets); no build step |

## 8. Configuration reference

`config/default.yaml` is the source of truth. `VOICE_AGENT_CONFIG` points at an overlay that is deep-merged over it; the Compose overlay `config/docker.yaml` sets only the LLM base URL and `llm.autostart`.

| Key | Default | Notes |
| :--- | :---: | :--- |
| `llm.base_url` / `llm.autostart` | `http://127.0.0.1:8081/v1` / `true` | Backend starts `models/bin/llama-server.exe` and waits on `/health` |
| `llm.ctx_size` / `parallel` / `n_gpu_layers` | `16384` / `2` / `99` | Two slots keep a cancelled request from blocking the next turn |
| `llm.image_max_dim` | `224` | Longest edge of the single keyframe sent per visual turn |
| `tts.voice` / `chunk_duration_ms` | `am_michael` / `20` | 24 kHz output, 20 ms binary chunks |
| `vad.threshold` / `neg_threshold` / `min_silence_ms` | `0.42` / `0.28` / `220` | Acoustic VAD tuning |
| `turn_detector.fast_commit_threshold` / `fast_commit_silence_ms` | `0.80` / `224` | Early commit rule used when speculation is already running |
| `turn_detector.silence_ms_mouth_closed` / `mouth_open` / `default` | `240` / `550` / `320` | Backstops when Smart Turn stays below the fast threshold |
| `speculation.start_silence_ms` | `64` | Start ASR + LLM + TTS during the pause; hold audio |
| `vision.dhash_threshold` / `ssim_threshold` / `motion_threshold` | `8` / `0.86` / `0.055` | Keyframe salience |
| `vision.max_keyframes` | `3` | Keyframe ring-buffer bound |
| `vision.scene_change_similarity` / `vision.image_refresh_s` | `0.85` / `30.0` | Re-attach an image when its MobileCLIP cosine to the last image sent falls below 0.85, or the sent image is older than 30 s |
| `barge_in.onset_frames_required` / `stage2_verify_delay_ms` | `3` / `350` | Balanced preset timing (3-of-5 window); strict/fast presets override the onset count |
| `llm.thinking_level` / `thinking_budgets` | `off` / `64`, `192`, `512` tokens | Optional reasoning before the reply; switchable per session from the UI |
| `context.reply_openers` / `question_openers` | 5 + 3 phrases | Pre-synthesized at startup; the grammar forces one (selecting from `question_openers` for user questions) and excludes the previous opener |
| `context.max_turns` / `max_context_chars` | `48` / `16000` | Trimmed in blocks to half to preserve prompt-prefix reuse |
| `asr.segment_pause_ms` / `asr.max_segment_s` | `320` / `10.0` | Freeze the transcript at a turn-ending pause; bound every decode for continuous talkers |
| `llm.pre_roll_openers` / `llm.image_max_dim` | `true` / `224` | Stream the cached opener first; longest edge of the one image per visual turn |
| `llm.first_token_timeout_s` / `stall_timeout_s` / `watchdog_interval_s` | `4.0` / `6.0` / `5.0` | Timeouts that end a stalled turn; the watchdog restarts a dead llama-server |
| `llm.request_timeout_s` / `prime_timeout_s` | `30.0` / `12.0` | Whole-request bound; background image-prime bound |
| `presence.absent_after_s` / `away_after_s` | `1.5` / `1.0` | Debounce before a leave or look-away event |
| `presence.prompt_absent_after_s` / `prompt_away_after_s` / `prompt_multi_face_after_s` | `8.0` / `6.0` / `3.0` | Proactive check-in thresholds while idle (with 20 s cooldowns for look-away and multi-face); welcome-back after `1.5 s` back in view |
| `presence.proactive` / `away_ratio_threshold` | `true` / `0.5` | Master switch for proactive turns; per-answer away ratio definition |
