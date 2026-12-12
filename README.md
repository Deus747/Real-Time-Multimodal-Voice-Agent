# Real-Time Multimodal Voice Agent

A local, GPU-only voice agent that watches the webcam and answers out loud, with a median time to first audio byte under 500 ms: Silero VAD v6, Smart Turn v3.2, Parakeet TDT 0.6B v3, LFM3-VL-2B on llama.cpp, and Kokoro-82M TTS, with speculative reply generation and epoch-based barge-in.

**Repository:** [github.com/Deus747/Real-Time-Multimodal-Voice-Agent](https://github.com/Deus747/Real-Time-Multimodal-Voice-Agent)

## Headline latency

End-to-end TTFAB = last speech sample of the user's utterance → first agent audio byte leaving the server. Measured with the real session pipeline, audio paced in real time at 32 ms per frame, over 40 timed turns per run (five rounds of eight utterances), on a laptop Intel Core i7-1365U (2P + 8E) + NVIDIA RTX 5060 Ti 16 GB eGPU, Windows 11, CUDA 13.5, with normal desktop load. All turns are warm: a session waits for the one-time GPU prewarm before it accepts audio, and the benchmark runs the same warmup before the timed turns.

The common turn is audio-only: **336 ms P50 / 536 ms P90**. With the camera connected, turns that need no new image run at **302 ms P50 / 492 ms P90**. Turns that attach an image are a separate, slower series — **574 ms P50, n = 13** — because they pay for image encoding and image-token prefill on top of the reply.

| Run | n | P50 | P90 | P95 | Max | Under 500 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Audio only | 40 | **336.0 ms** | **535.7 ms** | 564.7 ms | 605.9 ms | 80.0% |
| Webcam video, no image attached | 27 | **301.9 ms** | **492.4 ms** | 537.2 ms | 546.2 ms | 88.9% |
| Webcam video, image attached | 13 | 574.4 ms | 860.3 ms | 880.2 ms | 881.8 ms | 30.8% |
| Webcam video, all turns | 40 | 359.4 ms | 674.0 ms | 789.3 ms | 881.8 ms | 70.0% |

![Live session HUD](docs/images/hud.png)

*Live browser session after n = 19 turns: session TTFAB P50 354.2 ms, P90 497.0 ms, P95 515.2 ms. The panel keeps no-image turns (P50 297.5 ms, n = 9) and image-attached turns (P50 427.8 ms, n = 10) as separate series, and reports barge-in cutoff P50 49.0 ms / P95 104.6 ms (n = 7).*

**Live session with real speech.** With the user's real webcam and microphone on laptop speakers (no headphones), the HUD reported TTFAB P50 **891 ms** / P90 **1645 ms** / P95 **2399 ms** over n = 27 turns; no-image P50 894 ms (n = 20), image P50 749 ms (n = 7); barge-in cutoff 93.7 ms P50 / 198.6 ms P95 (n = 5), with 2 false barge-ins suppressed. Long real answers with many short pauses made the end-of-turn decode cover the whole utterance (speculative ASR 600–1400 ms on long answers, 130–160 ms on short ones). [Screenshot](docs/images/hud_live_camera.png). Fixes since — single-flight stale-skip ASR, 160 ms committed-prefix segmentation, an echo-adaptive 2.5× barge-in floor and MAR-based mouth state — are not yet re-measured live.

Every turn was answered in both runs, all 40 turns per run used the speculative path, and neither run produced a false endpoint (no case where the agent spoke before the user finished). Source: `benchmarks/results/e2e_ttfab_audio_only.json` and `benchmarks/results/e2e_ttfab.json`; the no-image/image rows use the turn log's `image_attached` field. See [REPORT.md](REPORT.md) for the full distribution and stage medians.

## How it works

```mermaid
flowchart LR
    Mic["Microphone<br/>16 kHz PCM16, 32 ms frames"] --> Transport
    Cam["Camera<br/>JPEG frames"] --> Transport

    Transport["WebRTC data channel<br/>or binary WebSocket"] --> VAD["Silero VAD v6<br/>ONNX, CUDA"]
    Transport --> Gate["Keyframe gate<br/>dHash + SSIM + motion"]

    VAD --> ASR["Parakeet TDT 0.6B v3<br/>ONNX, CUDA"]
    VAD --> EOU["Smart Turn v3.2<br/>ONNX, CUDA"]
    VAD -.->|"64 ms of silence"| Spec["Speculative turn<br/>ASR -> LLM -> TTS<br/>audio held"]

    ASR --> LLM["LFM3-VL-2B<br/>llama.cpp, CUDA"]
    Gate -->|"one 224 px keyframe<br/>on scene change, refresh or question"| LLM
    Spec -.-> LLM
    EOU -->|"turn commit"| Release["Release held reply<br/>TTFAB = max(commit, audio ready)"]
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

The reply is generated before the end of the turn is known. After 64 ms of silence the session transcribes the utterance so far, builds the request, and starts LLM and TTS while holding the audio. Any further speech cancels that work. When Smart Turn commits, the held transcript is adopted without a second ASR pass and the first audio byte is released immediately. TTFAB is therefore `max(end-of-turn commit, audio ready)` rather than the sum of every stage.

Vision is gated per turn. A 64-bit dHash, SSIM and motion check keeps at most a small ring of keyframes. A turn attaches one 224 px JPEG only on the first turn, when the latest keyframe's MobileCLIP cosine similarity to the last image sent drops below 0.85 (a talking head stays around 0.87–0.97), when that image is older than 30 s, or when the user explicitly asks about what the camera sees. Static turns after the first send zero image bytes and answer from compact face, gaze and mouth context. The gate keys are `vision.scene_change_similarity` and `vision.image_refresh_s`.

Barge-in fuses VAD, an RMS floor, mouth and lip-motion cues, and a second-stage speaker check. A confirmed onset bumps a monotonic epoch: generation is cancelled, queued audio for the old epoch is purged, the client ramps down, and the assistant turn is truncated to exactly what was played. If less than 200 ms was played, the exchange is retracted and the committed audio is re-seeded into ASR so a mid-sentence pause is answered once, not twice.

## Models

| Model | Role | Runtime | Precision | Device |
| :--- | :--- | :--- | :--- | :--- |
| Silero VAD v6 | Acoustic voice activity, 32 ms frames | ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| Smart Turn v3.2 | Semantic end-of-turn probability | ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| Parakeet TDT 0.6B v3 | Live captions and final transcript | onnx-asr / ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| ERes2NetV2 | Speaker continuity, barge-in stage 2 | ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| LFM3-VL-2B | Reply generation and visual grounding | llama.cpp b13171 `llama-server` | Q8_0 GGUF, F16 projector | RTX 5060 Ti 16 GB |
| Kokoro-82M | Speech synthesis, `am_michael`, 24 kHz | ONNX Runtime | FP32 | RTX 5060 Ti 16 GB |
| MediaPipe FaceLandmarker | Mouth, gaze and lip-motion cues | MediaPipe | n/a | CPU |

All neural inference for speech, turn detection, speaker identity, reply generation and TTS runs on the GPU. Face landmarks are the deliberate exception: MediaPipe's Python package has no Windows GPU delegate, so they run in a worker thread at **3.387 ms P50 / 4.926 ms P95** (n = 20 frames), off the audio critical path. The backend starts `llama-server` itself on port 8081; no separate model-server command is required.

## Quick start

Requirements: Windows 11, Python 3.11+, an NVIDIA GPU with a current driver, and several GB of free disk for the model download.

```bat
setup.bat
startup.bat
```

`setup.bat` creates `.venv`, installs `requirements.txt`, downloads the models and the CUDA llama.cpp build into `models\`, and runs a GPU sanity check. It is idempotent: verified files are skipped on re-runs.

`startup.bat` starts the server and opens `http://127.0.0.1:8000`. On the first start the backend warms the GPU models, the llama.cpp prompt cache, the ASR length buckets, the Kokoro shapes and the pre-synthesized reply openers. Wait until the HUD's "warming up" indicator clears, then press **Connect** and grant microphone and camera access. The page can be opened earlier; new sessions wait server-side for warmup to finish rather than running cold.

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
| `llm` | llama-server base URL, GGUF and projector paths, autostart, context size, parallel slots, GPU layers, token limit, vision toggle, keyframe longest edge (224 px) |
| `tts` | Kokoro model and voices, voice name (`am_michael`), 20 ms output chunks |
| `vad` | Silero VAD v6 model path, speech/negative thresholds, minimum speech and silence durations |
| `turn_detector` | Smart Turn model, EOU threshold, silence budgets for mouth-open and mouth-closed, fast-commit threshold (0.80 at 224 ms) |
| `speculation` | Enable/disable speculative generation and the silence offset that starts it (64 ms) |
| `vision` | Keyframe resolution, dHash/SSIM/motion thresholds, ring-buffer size, token accounting, the per-turn image gate (`vision.scene_change_similarity` 0.85) and the staleness refresh (`vision.image_refresh_s` 30 s) |
| `context` | History budget (48 turns / 16,000 characters), trimmed in blocks to half to protect the prompt-prefix cache; the 14 pre-synthesized reply openers |
| `barge_in` | Enable/disable, onset frames, stage-2 verification delay, mouth requirement when a face is visible |

Environment variables:

| Variable | Effect |
| :--- | :--- |
| `LLAMA_SERVER_BIN` | Overrides the llama-server executable; otherwise the configured `models/bin/llama-server.exe`, then `PATH`. |
| `VOICE_AGENT_CONFIG` | Path to an overlay YAML deep-merged over `config/default.yaml` (Docker uses `/app/config/docker.yaml`, which only sets `llm.base_url` and `llm.autostart`). |
| `VOICE_AGENT_PREWARM` | `0` skips startup prewarm. Intended for tests; latency measurements need prewarm enabled. |

## Benchmarks

```bat
:: Component benchmarks: perception, vision filtering, engine latency, barge-in
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode offline
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full

:: End-to-end TTFAB, real-time paced, 5 rounds (40 turns)
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5 --no-video
```

`run_benchmarks` writes `benchmarks/results/benchmark_summary.json` and `benchmark_report.md`; `e2e_ttfab` writes `benchmarks/results/e2e_ttfab.json` (with webcam frames) and `e2e_ttfab_audio_only.json`. The E2E harness drives the real `SessionOrchestrator` in-process with real models, paces one 32 ms audio frame per 32 ms of wall clock, and records the ground-truth speech end as the last 10 ms window above −35 dBFS. Results are therefore warm-turn measurements: the harness runs the same one-time warmup as the server before timing, and that warmup is excluded from the statistics.

The PDF engineering report is regenerated from the result JSON files, without a GPU:

```bat
.venv\Scripts\python.exe reports\build_report.py
```

Component highlights: the LFM3-VL-2B engine reached its first audio chunk at **231.3 ms P50 / 387.3 ms P95** (n = 10, TTS cache cleared); Silero VAD scored a 32 ms frame in **1.301 ms P50**, Smart Turn evaluated in **9.768 ms P50**, and the server barge-in cutoff was **0.218 ms P50**. Source: `benchmarks/results/benchmark_summary.json`.

The corpus is six real human speech segments cut from a YouTube interview plus synthetic answers spoken by a different Kokoro voice. Synthetic clips with internal pauses longer than 250 ms (the longest pause in the real speech) are excluded and logged, because the synthetic voice inserts 400–570 ms sentence-final pauses that no low-latency endpointer should wait through. False endpoints are counted separately and never treated as latency samples.

## Tests

```bat
.venv\Scripts\python.exe -m pytest tests -q
```

The suite covers binary framing and WebSocket transport, perception and turn detection, inference and TTS chunking, context truncation, and configuration loading. It currently passes **33 tests**.

## Repository layout

```text
.
├── backend/
│   ├── main.py                 FastAPI app, prewarm, WebRTC and WebSocket transports
│   ├── config.py               Typed YAML configuration and local model paths
│   ├── gpu.py                  GPU-only ONNX session options and CUDA preload
│   ├── core/
│   │   ├── session.py          SessionOrchestrator: turn state, speculation, barge-in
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
│   └── results/                Generated JSON and Markdown reports
├── config/                     default.yaml, docker.yaml
├── scripts/                    Model provisioning and GPU checks
├── tests/                      Pytest suite
├── docs/                       ARCHITECTURE.md, DEMO_SCRIPT.md, images/
├── reports/                    build_report.py: REPORT.pdf from the result JSON
├── Dockerfile
├── docker-compose.yml
├── setup.bat
├── startup.bat
├── requirements.txt
├── REPORT.md
├── REPORT.pdf
└── README.md
```

## HUD metrics

The HUD reports one waterfall per turn plus rolling session statistics. The waterfall stages overlap; they are not additive.

| Metric | Definition |
| :--- | :--- |
| EOU commit | Last user speech frame → Smart Turn end-of-turn commit, including the silence wait. |
| VLM first clause | LLM request → first speakable clause (not the first raw token). |
| TTS first clause | GPU synthesis time for the first clause; 0.4 ms P50 (n = 40) when the clause is a cached reply opener. |
| ASR | Commit → transcript; near zero when the speculative transcript is adopted. |
| TTFAB | Last user speech frame → first agent audio byte sent. When speculative, `max(commit, audio ready)`. |

Percentiles are computed over warm turns only, because a session does not accept audio until the shared GPU prewarm has finished. Text-only turns and image-attached turns are recorded as separate series (`ttfab_text_ms`, `ttfab_image_ms`) so image encoding cost does not distort the text-only distribution. The session statistics panel reports count, P50, P90 and P95 for the current connection; one-off cold starts and excluded warmup work are never blended into those numbers.
