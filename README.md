# Real-Time Multimodal Voice Agent

A local, GPU-only voice agent that watches the webcam and answers out loud, with a median time to first audio byte of **296 ms** on the scripted benchmark (**318 ms** on image-attached turns) and **263 ms** on real recorded speech: Silero VAD v6, Smart Turn v3.2, Parakeet TDT 0.6B v2, LFM3-VL-2B on llama.cpp, and Kokoro-82M TTS, with speculative reply generation, question-aware pre-synthesized reply openers and epoch-based barge-in.

**Repository:** [github.com/Deus747/Real-Time-Multimodal-Voice-Agent](https://github.com/Deus747/Real-Time-Multimodal-Voice-Agent)

![HUD during a live session with a real webcam and microphone](docs/images/hud_live_camera.png)

*Live session, real webcam and microphone, 18 turns: TTFAB 424 ms P50 / 603 ms P90 / 696 ms P95 (voice-only 392 ms P50, n = 7; with image 477 ms P50, n = 11); barge-in cutoff 70 ms P50 / 116 ms P95 (n = 7); camera lag 48 ms; frame filter dropped 98.2% of 1,738 frames.*

## Headline latency

End-to-end TTFAB = last speech sample of the user's utterance → first agent audio byte leaving the server. Measured with the real session pipeline, audio paced in real time at 32 ms per frame, over 40 timed turns per run (five rounds of eight utterances), on a laptop Intel Core i7-1365U (2P + 8E) + NVIDIA RTX 5060 Ti 16 GB eGPU, Windows 11, CUDA 13.5, with normal desktop load. All turns are warm: a session waits for the one-time GPU prewarm before it accepts audio, and the benchmark runs the same warmup before the timed turns.

The common turn is audio-only: **296 ms P50 / 534 ms P90**, with **85.0% of turns under 500 ms**. With the camera connected, turns that need no new image run at **282 ms P50 / 473 ms P90** (93.1% under 500 ms). Turns that attach an image run at **318 ms P50, n = 11** (54.5% under 500 ms) — down from 439 ms P50 before adding early visual priming on live partial visual queries, off-loop JPEG downscaling, and 64 ms EOU polling.

| Run | n | P50 | P90 | P95 | Max | Under 500 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Audio only | 40 | **295.8 ms** | **534.1 ms** | 582.3 ms | 607.7 ms | 85.0% |
| Camera video, no image attached | 29 | **282.3 ms** | **473.3 ms** | 658.8 ms | 802.2 ms | 93.1% |
| Camera video, image attached | 11 | **318.2 ms** | 741.1 ms | 806.4 ms | 871.6 ms | 54.5% |
| Camera video, all turns | 40 | 310.1 ms | 738.0 ms | 773.5 ms | 871.6 ms | 82.5% |

**Real recorded speech.** The scripted corpus is clean and paced; the live-like evidence is the replay benchmark (`benchmarks/replay.py`), which feeds 240 s of a talking-head video's audio and camera frames into the real `SessionOrchestrator` over the binary wire format, with polite turn-taking (the source pauses while the agent speaks and resumes 300 ms later). Across 53 turns from three single-speaker evaluation clips (not bundled in the repository for size/licensing; full per-turn logs are committed in `benchmarks/results/replay_final_*.json`, and `--source` accepts any local video file or captured session):

| Evaluation clip | n | P50 | P90 | P95 | Under 400 ms | Under 500 ms | False endpoints |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clip 1 — conversation lesson, natural pauses | 24 | **253.2 ms** | 461.6 ms | 477.1 ms | 83.3% | 95.8% | 0 |
| Clip 2 — continuous talk, cuts and pauses | 20 | **260.7 ms** | 762.9 ms | 1457.1 ms | 80.0% | 85.0% | 2 |
| Clip 3 — continuous talk, looks away | 9 | **266.1 ms** | 932.1 ms | 1847.9 ms | 77.8% | 88.9% | 1 |
| All replays (pooled) | 53 | 263.2 ms | 477.0 ms | 1061.3 ms | 81.1% | 90.6% | 3 |

The median is stable at 253–266 ms across speaking styles because the reply is ready before the turn ends. The tail is not: continuous monologues push P90/P95 into the hundreds of milliseconds to seconds, because the endpointer must wait for a real pause. Two of the three false-endpoint flags are deliberate forced commits after 32 s of uninterrupted speech (`max_turn_speech`); the 2–3 s turns after such a reply are fragments that span the agent's own answer in polite replay. That leaves one genuine early commit in ~53 turns. All 53 timed turns were answered; 49 of them used the speculative path.

**TTFAB counts the opener, and the report says so.** Each reply starts with a context-neutral pre-synthesized opener (`Okay.`, `Right.`, `I see.`, `Got it.`, `Uh-huh.` for statements; `Let's see.`, `Sure.`, `Okay.` for user questions), forced by a GBNF grammar and streamed while the LLM generates the rest. TTFAB is the first audio byte the user hears, which is that opener. The HUD and telemetry report the model's first generated clause separately as `vlm_ttft_ms` (P50 210 ms on the scripted audio-only run; 187–274 ms on the replays) plus `opener_ms`, so the LLM is never shown faster than it is.

Source: `benchmarks/results/e2e_ttfab_audio_only.json`, `benchmarks/results/e2e_ttfab.json`, `benchmarks/results/replay_final_*.json`; the no-image/image rows use the turn log's `image_attached` field. See [REPORT.md](REPORT.md) for the full distributions and the stage medians.

## How it works

```mermaid
flowchart LR
    Mic["Microphone<br/>16 kHz PCM16, 32 ms frames"] --> Transport
    Cam["Camera<br/>JPEG frames + capture timestamp"] --> Transport

    Transport["WebRTC data channel<br/>or binary WebSocket"] --> VAD["Silero VAD v6<br/>ONNX, CUDA"]
    Transport --> Gate["Keyframe gate<br/>dHash + SSIM + motion"]

    VAD --> ASR["Parakeet TDT 0.6B v2<br/>ONNX, CUDA"]
    VAD --> EOU["Smart Turn v3.2<br/>ONNX, CUDA"]
    VAD -.->|"64 ms of silence"| Spec["Speculative turn<br/>ASR -> opener + LLM -> TTS<br/>audio held"]

    ASR --> LLM["LFM3-VL-2B<br/>llama.cpp, CUDA"]
    Gate -->|"freshest 224 px frame<br/>on scene change, refresh or question"| LLM
    Spec -.-> LLM
    EOU -->|"turn commit"| Release["Release held reply<br/>TTFAB = max(commit, opener ready)"]
    Spec -.-> Release

    LLM --> TTS["Kokoro-82M<br/>ONNX, CUDA, 24 kHz"]
    TTS --> Release
    Release --> Transport
    Transport --> Playback["AudioWorklet playback"]

    VAD -.->|"speech onset while agent speaks"| Barge["Barge-in controller<br/>AV-VAD + epoch cancel"]
    Gate -.-> Barge
    Barge -.->|"cancel epoch"| LLM
    Barge -.-> TTS
```

The browser captures at 16 kHz and sends 32 ms PCM16 frames plus JPEG webcam frames over either a WebRTC data channel or a binary WebSocket. Inbound audio goes through Silero VAD v6 on the GPU; speech frames feed Parakeet TDT for live captions, and silence frames are evaluated by Smart Turn v3.2 for end-of-turn.

The reply is generated before the end of the turn is known. After 64 ms of silence the session transcribes the utterance so far, builds the request, starts LLM and TTS while holding the audio, and plays the pre-synthesized opener first. Any further speech cancels that work. When Smart Turn commits, the held transcript is adopted without a second ASR pass and the first audio byte is released immediately. TTFAB is therefore `max(end-of-turn commit, opener ready)` rather than the sum of every stage.

Vision is gated per turn. A 64-bit dHash, SSIM and motion check keeps at most a small ring of keyframes. A turn attaches one 224 px JPEG only on the first turn, when the latest keyframe's MobileCLIP cosine similarity to the last image sent drops below 0.85 (a talking head stays around 0.87–0.97), when that image is older than 30 s, or when the user explicitly asks about what the camera sees (including deictic queries like *"what is this?"* or *"how many fingers?"*). Static turns after the first send zero image bytes and answer from compact face, gaze and mouth context. The gate keys are `vision.scene_change_similarity` and `vision.image_refresh_s`. The VLM gets the **freshest** frame at turn time, not the last kept keyframe, and `prime_visual` pre-fills the pinned llama-server slot while the user is still talking — both on scene changes and as soon as a live partial ASR transcript matches an explicit visual query — so the turn prefills only its new text. Unprimed image downscaling runs off the event loop.

The browser encodes each camera frame synchronously in 10–14 ms (canvas `toBlob` starves on a background thread pool under model load and measured 528 ms), sends the pose before the keyframe filter, and stamps video packets with the capture time: camera → `face_state` is 65 ms P50 with a video file and 27 ms with a fake webcam. Presence is debounced from the face state (tracking up to `vision.max_faces` = 3 faces, using the largest face as primary) into `left_view`, `returned`, `looked_away`, `looked_back`, `multiple_faces` and `multiple_faces_cleared`; the LLM gets one natural sentence per turn, and while idle the agent runs proactive `[Event: ...]` check-ins after 8 s out of view, 6 s looking off to the side / away, or 3 s with multiple faces in view (plus a welcome-back after a 1.5 s grace period).

Barge-in fuses VAD, an RMS floor, mouth and lip-motion cues, and a second-stage speaker check. Its threshold follows the reply audio being played and a learned room-echo level, so it works on open speakers: in the offline echo benchmark it produced 0 false interrupts/min at −30 to −6 dB speaker echo and caught 13/13 real interruptions at 150 ms P50. A confirmed onset bumps a monotonic epoch: generation is cancelled, queued audio for the old epoch is purged, the client ramps down, and the assistant turn is truncated to exactly what was played. If less than 200 ms was played, the exchange is retracted and the committed audio is re-seeded into ASR so a mid-sentence pause is answered once, not twice. The engine is guarded against a stalled model: 4 s first-token and 6 s stall timeouts, a 5 s health watchdog, and a spoken recovery line while the server restarts.

## Models

| Model | Role | Runtime | Precision | Device |
| :--- | :--- | :--- | :--- | :--- |
| Silero VAD v6 | Acoustic voice activity, 32 ms frames | ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| Smart Turn v3.2 | Semantic end-of-turn probability | ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| Parakeet TDT 0.6B v2 | Live captions and final transcript | onnx-asr / ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| ERes2NetV2 | Speaker continuity, barge-in stage 2 | ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| LFM3-VL-2B | Reply generation and visual grounding | llama.cpp b13171 `llama-server` | Q8_0 GGUF, F16 projector | RTX 5060 Ti 16 GB |
| Kokoro-82M | Speech synthesis, `am_michael`, 24 kHz | ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| MediaPipe FaceLandmarker | Mouth, gaze and lip-motion cues | MediaPipe | n/a | CPU |

All neural inference for speech, turn detection, speaker identity, reply generation and TTS runs on the GPU. Face landmarks are the deliberate exception: MediaPipe's Python package has no Windows GPU delegate, so they run in a worker thread at **3.387 ms P50 / 4.926 ms P95** (n = 20 frames), off the audio critical path. `PresenceTracker` is a rule layer over those events, not a model. The backend starts `llama-server` itself on port 8081; no separate model-server command is required.

## Quick start

Requirements:

- Windows 10/11 x64, Python 3.11+ (or `uv`), and the Microsoft Visual C++ 2015-2022 x64 Redistributable.
- An NVIDIA GPU of the RTX 20 / GTX 16 series or newer (compute capability 7.5+) with an NVIDIA driver of version 580 or newer. No CUDA toolkit is needed: the CUDA 13 and cuDNN libraries come with the pip packages and the llama.cpp download.
- About 9.5 GB of free VRAM (measured with one live session); a 12 GB or larger GPU is recommended.
- Several GB of free disk for the model download.

```bat
setup.bat
startup.bat
```

`setup.bat` creates `.venv`, installs `requirements.txt`, downloads the models and the CUDA llama.cpp build into `models\`, and runs `scripts/check_gpu.py`. That check loads a real model on the GPU and starts the llama.cpp build; if anything is missing or unsupported (no NVIDIA driver, driver older than 580, GPU too old, too little VRAM, CPU-only ONNX Runtime, missing DLLs or model files) it prints a `[PROBLEM]` line with what failed, why, and how to fix it. Setup is idempotent: verified files are skipped on re-runs. If the server itself cannot load the GPU pipeline, the console and the HUD show the same kind of message instead of reporting the models as ready.

`startup.bat` starts the server and opens `http://127.0.0.1:8000`. On the first start the backend warms the GPU models, the llama.cpp prompt cache, the ASR length buckets, the Kokoro shapes and the pre-synthesized reply openers. Wait until the HUD's "warming up" indicator clears, then press **Connect** and grant microphone and camera access. The page can be opened earlier; new sessions wait server-side for warmup to finish rather than running cold.

For a repeatable demo or a replay without a person in front of the camera, open **Settings → Input source → Video file**, choose a local clip, and connect. The clip's frames and audio feed the same pipeline (with an option to pause the clip while the agent speaks); local playback stays silent. `VOICE_AGENT_CAPTURE_DIR=<dir>` records a real session's raw mic audio, frames and timestamps so it can be replayed later.

**Settings → Thinking** lets the model reason before it answers (Low / Medium / High = 64 / 192 / 512-token budgets). It is off by default because the reasoning is decoded before the first spoken word; thinking turns are shown separately in the HUD and excluded from the TTFAB statistics.

## Docker

With the NVIDIA Container Toolkit installed:

```bash
docker compose up --build
```

This starts the voice agent on `http://127.0.0.1:8000` and a `llama-lfm3` service serving LFM3-VL-2B on port 8081, using `config/docker.yaml` (the same defaults as `config/default.yaml`, with the LLM base URL pointing at the service and backend autostart disabled). Provision `models/` on the host first; it is mounted into both containers.

## Configuration

`config/default.yaml` is loaded at startup and drives every tunable. The sections that matter for latency:

| Section | What it controls |
| :--- | :--- |
| `llm` | llama-server base URL, GGUF and projector paths, autostart, context size, parallel slots, GPU layers, token limit, vision toggle, keyframe longest edge (224 px), opener pre-roll, request/first-token/stall/prime timeouts, health-watchdog interval, recovery line, stop sequences, repetition penalty |
| `tts` | Kokoro model and voices, voice name (`am_michael`), 20 ms output chunks |
| `vad` | Silero VAD v6 model path, speech/negative thresholds, minimum speech and silence durations |
| `turn_detector` | Smart Turn model, EOU threshold, silence budgets for mouth-open and mouth-closed, fast-commit threshold (0.80 at 224 ms) |
| `speculation` | Enable/disable speculative generation and the silence offset that starts it (64 ms) |
| `asr` | Parakeet v2 model directory, 1 s shape buckets, live-partial interval (320 ms), `segment_pause_ms` 320 (freeze the transcript at a pause that can end the turn), `max_segment_s` 10 (bound every decode for continuous talkers) |
| `vision` | Keyframe resolution, dHash/SSIM/motion thresholds, ring-buffer size, token accounting, the per-turn image gate (`vision.scene_change_similarity` 0.85), the staleness refresh (`vision.image_refresh_s` 30 s) and the lip-opening threshold |
| `presence` | Presence debounce (`absent_after_s` 1.5, `away_after_s` 1.0, `multi_face_after_s` 1.0), proactive check-ins while idle (`prompt_absent_after_s` 8 s, `prompt_away_after_s` 6 s, `prompt_multi_face_after_s` 3 s with 20 s cooldowns), welcome-back delay (1.5 s), away-ratio threshold, master switch (`presence.proactive`) |
| `context` | History budget (48 turns / 16,000 characters), trimmed in blocks to half to protect the prompt-prefix cache; the pre-synthesized reply openers |
| `barge_in` | Enable/disable, onset frames, stage-2 verification delay, mouth requirement when a face is visible |

Relevant defaults: `asr.segment_pause_ms: 320`, `asr.max_segment_s: 10.0`, `presence.proactive: true`, `presence.prompt_absent_after_s: 8.0`, `llm.pre_roll_openers: true`, `llm.first_token_timeout_s: 4.0`, `llm.stall_timeout_s: 6.0`, `llm.watchdog_interval_s: 5.0`.

Environment variables:

| Variable | Effect |
| :--- | :--- |
| `LLAMA_SERVER_BIN` | Overrides the llama-server executable; otherwise the configured `models/bin/llama-server.exe`, then `PATH`. |
| `VOICE_AGENT_CONFIG` | Path to an overlay YAML deep-merged over `config/default.yaml` (Docker uses `/app/config/docker.yaml`, which only sets `llm.base_url` and `llm.autostart`). |
| `VOICE_AGENT_PREWARM` | `0` skips startup prewarm. Intended for tests; latency measurements need prewarm enabled. |
| `VOICE_AGENT_CAPTURE_DIR` | Records raw inbound audio, frames and timestamps for the session under this directory, for `benchmarks.replay --source`. |

## Benchmarks

```bat
:: Component benchmarks: perception, vision filtering, engine latency, barge-in
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode offline
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full

:: Scripted end-to-end TTFAB, real-time paced, 5 rounds (40 turns)
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5 --no-video

:: Real-speech replay: a video file or a captured session, through the live pipeline
.venv\Scripts\python.exe -m benchmarks.replay --source <video file> --max-seconds 240
.venv\Scripts\python.exe -m benchmarks.replay --source <capture directory> --mode polite

:: ASR accuracy (requires external captioned clips in benchmarks/fixtures/clips/) and engine isolation
.venv\Scripts\python.exe -m benchmarks.asr_wer
.venv\Scripts\python.exe -m benchmarks.llm_latency --mode image --prime --image-turns 0,6,12
```

`run_benchmarks` writes `benchmarks/results/benchmark_summary.json` and `benchmark_report.md`; `e2e_ttfab` writes `benchmarks/results/e2e_ttfab.json` (with webcam frames) and `e2e_ttfab_audio_only.json`; `replay` writes `benchmarks/results/replay_<name>.json`; `asr_wer` writes `benchmarks/results/asr_wer_*.json`. The E2E harness drives the real `SessionOrchestrator` in-process with real models, paces one 32 ms audio frame per 32 ms of wall clock, and records the ground-truth speech end as the last 10 ms window above −35 dBFS. Results are therefore warm-turn measurements: the harness runs the same one-time warmup as the server before timing, and that warmup is excluded from the statistics.

The replay harness feeds the same binary packets as the browser, pacing audio and ~4.5 fps camera frames in real time. In polite mode the source pauses while the agent speaks and resumes 300 ms after the reply ends; in overlap mode it keeps talking and exercises barge-in. Each turn records TTFAB, EOU, speculative/final ASR, first generated clause, TTS, the transcript, the reply and a false-endpoint flag measured from the source's own RMS VAD. The reference replay logs in `benchmarks/results/replay_final_*.json` were recorded on three 3–6 minute 480p single-speaker English clips (external media not bundled in the repository); pass any local video file or captured session directory to `--source` to run on your own media.

The PDF engineering report is regenerated from the result JSON files, without a GPU:

```bat
.venv\Scripts\python.exe reports\build_report.py
```

Component highlights: the LFM3-VL-2B engine reached its first audio chunk at **231.3 ms P50 / 387.3 ms P95** (n = 10, TTS cache cleared); Silero VAD scored a 32 ms frame in **1.301 ms P50**, Smart Turn evaluated in **9.768 ms P50**, and the server barge-in cutoff was **0.218 ms P50**. Source: `benchmarks/results/benchmark_summary.json`.

Speech recognition: Parakeet TDT 0.6B v2 with 320 ms segments scores **3.1% WER** (3.5% on a repeat) at **99 ms decode P50 / 238 ms P90** on 48 utterances of 3–15 s cut from four external talking-head clips (not bundled in the repository; full results are committed in `benchmarks/results/asr_wer_*.json`), versus 5.8% for Parakeet v3 at 160 ms and 4.3% for Canary-1B v2 at 448 ms P50. Long 27–42 s items, decoded in bounded segments, score 3.7% at 106 ms P50. Three of the four clips use auto-generated captions as their reference, so those WER values compare two ASR systems rather than a human transcript.

The reference scripted corpus combines six real human speech segments cut from an external interview clip (pass `--video <path>` to use your own clip; on a fresh clone without an external video, `e2e_ttfab.py` automatically falls back to Kokoro synthetic candidate utterances and synthetic camera frames) plus synthetic answers spoken by a different Kokoro voice. Synthetic clips with internal pauses longer than 250 ms (the longest pause in the real speech) are excluded and logged, because the synthetic voice inserts 400–570 ms sentence-final pauses that no low-latency endpointer should wait through. In the scripted benchmark, false endpoints are counted separately and never treated as latency samples; the replay distributions keep every timed turn and report flagged turns in their own column.

## Limitations

- **Image-attached scripted turns still have a wider tail.** P50 improved to 318 ms (vs 282 ms for no-image turns) with early partial-ASR visual priming, and 54.5% of image turns are under 500 ms. Encoding and image-token prefill remain the price of visual grounding when an unprimed frame arrives; gating keeps that price off static turns.
- **Monologue tails.** Continuous speech can defer the end of the turn for seconds; the 32 s monologue cap guarantees an answer, but the forced commit and the fragment right after it are visible in the replay false-endpoint column.
- **WER references are partly machine-generated.** Only one of the four clips has a human transcript; the other three use auto-captions.
- **The laptop CPU is part of the system.** The 10-core i7 and its scheduling affect the remaining CPU work (face landmarks, vision worker); a different machine will move those numbers.
- **TTFAB is server-side** and excludes network transit and the playback pre-buffer; the opener pre-roll means TTFAB measures the first heard byte, not the model's first clause.

## Tests

```bat
.venv\Scripts\python.exe -m pytest tests -q
```

The suite covers binary framing and WebSocket transport, perception and turn detection, ASR segmentation and long-turn bounding, presence debouncing and proactive events, inference and TTS chunking, context truncation, and configuration loading. It currently passes **61 tests**.

## Repository layout

```text
.
├── backend/
│   ├── main.py                 FastAPI app, prewarm, WebRTC and WebSocket transports
│   ├── config.py               Typed YAML configuration and local model paths
│   ├── gpu.py                  GPU-only ONNX session options and CUDA preload
│   ├── core/
│   │   ├── session.py          SessionOrchestrator: turn state, speculation, barge-in
│   │   ├── presence.py         Debounced presence events and proactive check-ins
│   │   ├── capture.py          Optional session capture for replay
│   │   ├── bus.py              Bounded topic event bus with epoch purging
│   │   ├── events.py           Typed events and monotonic EpochCounter
│   │   ├── context.py          Conversation history and chunk-alignment ledger
│   │   └── telemetry.py        StageProfiler with P50/P90/P95/P99 summaries
│   ├── audio/                  VAD, Parakeet ASR, Smart Turn, speaker continuity
│   ├── vision/                 Keyframe filter and MediaPipe face features
│   ├── barge_in/               Two-stage AV-VAD barge-in controller
│   └── inference/              Engine interface, LFM3-VL engine, llama-server lifecycle
├── frontend/                   Zero-build HTML/CSS/JS client and audio worklets
├── benchmarks/
│   ├── run_benchmarks.py       Component benchmarks
│   ├── e2e_ttfab.py            Real-time end-to-end TTFAB
│   ├── replay.py               Real video / captured session replay
│   ├── asr_wer.py              ASR accuracy and decode benchmarks
│   ├── llm_latency.py          Isolated engine latency, image and prefill tests
│   ├── vision_lag.py           Camera-to-face-state latency in a real browser
│   └── results/                Generated JSON and Markdown reports
├── config/                     default.yaml, docker.yaml
├── scripts/                    Model provisioning and GPU checks
├── tests/                      Pytest suite
├── docs/                       ARCHITECTURE.md, images/
├── reports/                    build_report.py: REPORT.pdf from the result JSON
├── Dockerfile
├── docker-compose.yml
├── setup.bat
├── startup.bat
├── requirements.txt
├── REPORT.md
└── README.md
```

## HUD metrics

The HUD reports one waterfall per turn plus rolling session statistics. The waterfall stages overlap; they are not additive.

| Metric | Definition |
| :--- | :--- |
| EOU commit | Last user speech frame → Smart Turn end-of-turn commit, including the silence wait. |
| VLM first clause | LLM request → first speakable generated clause (not the first raw token). |
| Opener | Cost of fetching the pre-synthesized opener audio; TTFAB counts the byte, this is its own stage. |
| TTS first clause | GPU synthesis time for the first clause; near zero when it is a cached reply opener. |
| ASR | Commit → transcript; near zero when the speculative transcript is adopted. |
| Vision lag | Camera capture timestamp → `face_state` in the browser, from the packet's capture timestamp. |
| TTFAB | Last user speech frame → first agent audio byte sent. When speculative, `max(commit, opener ready)`. |
| Presence | Badge state from the debounced tracker: looking, looking away or absent. |

Percentiles are computed over warm turns only, because a session does not accept audio until the shared GPU prewarm has finished. Text-only turns and image-attached turns are recorded as separate series (`ttfab_text_ms`, `ttfab_image_ms`) so image encoding cost does not distort the text-only distribution. Proactive presence turns have no user speech end and are counted as `proactive_turns` instead of being blended into TTFAB. The session statistics panel reports count, P50, P90 and P95 for the current connection; one-off cold starts and excluded warmup work are never blended into those numbers.
