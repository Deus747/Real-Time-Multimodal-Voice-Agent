# Engineering Report: Real-Time Multimodal Voice Agent

[github.com/Deus747/Real-Time-Multimodal-Voice-Agent](https://github.com/Deus747/Real-Time-Multimodal-Voice-Agent)

A local voice agent that watches the webcam and answers out loud, with a median time from the end of the user's speech to the first audio byte of **336 ms** on an audio-only turn, while every model that decides or produces a turn runs on one consumer GPU. This report covers the design, the measured latency decomposition, the component benchmarks, the measurement method and the limitations.

All measurements come from one machine: laptop Intel Core i7-1365U (2 P-cores + 8 E-cores), NVIDIA GeForce RTX 5060 Ti 16 GB eGPU, Windows 11, CUDA 13.5, llama.cpp b13171, with a normal desktop load (browser and Steam). Numbers are therefore not from an idle machine. Every figure is read from `benchmarks/results/e2e_ttfab_audio_only.json`, `benchmarks/results/e2e_ttfab.json`, `benchmarks/results/benchmark_summary.json`, the live-session HUD and `[TURN]` logs in §3.4, or derived by arithmetic over them; sample counts are stated with each result.

## 1. Problem

A conventional voice pipeline is a chain of blocking stages: wait for silence, finalize the transcript, call the language model, wait for a complete reply, synthesize speech, then play it. Each stage adds dead air at exactly the moment the user expects a response, and the end-of-turn decision is the hardest to hurry without producing a fast but wrong answer.

The design goal was therefore not "make each model faster" but "remove the serial dependency between the end of the turn and the first audio byte". The system starts the reply before the turn is known to be over, holds the audio, and releases it the moment an end-of-turn decision commits. Latency then depends on the slower of two parallel paths instead of the sum of all stages.

## 2. System overview

One process, one asyncio event loop, one `SessionOrchestrator` per connection. Microphone audio and webcam frames arrive over WebRTC or a binary WebSocket in the same framing. Silero VAD v6 scores every 32 ms frame on CUDA; speech frames feed Parakeet TDT 0.6B v3 for live captions, and silence frames feed Smart Turn v3.2 for the semantic end-of-turn decision. LFM3-VL-2B runs on `llama-server` (llama.cpp) and Kokoro-82M synthesizes 24 kHz audio, both on the same GPU. MediaPipe FaceLandmarker produces mouth, gaze and lip-motion cues on the CPU, off the audio path.

The speculative path is the core of the design. After 64 ms of silence the session finalizes the utterance so far, builds a cache-stable request and starts LLM plus TTS while holding the audio. Any further speech frame cancels that work. When Smart Turn commits, the held transcript is adopted without a second ASR pass and the first audio byte is released immediately. TTFAB is therefore close to `max(end-of-turn commit, audio ready)` rather than the sum of every stage.

Three supporting decisions keep that path fast:

- **One engine.** LFM3-VL-2B in Q8_0 with an F16 projector is the only reply model. The cloud LLM path, simulation engine, Piper TTS, engine profiles, energy VAD and CPU fallbacks were removed, so there is no alternate path with different latency behaviour. Missing weights fail loudly at load instead of silently degrading.
- **Shared prewarm.** At startup the backend starts `llama-server`, prefills the system prompt, warms every Parakeet length bucket up to 20 s, warms Kokoro shapes up to 64 phonemes and pre-synthesizes 14 reply openers. New sessions wait for `warm_pipeline` before accepting audio; the HUD shows "Warming up GPU models". The end-to-end benchmark runs the same warmup, so every reported turn is a warm turn.
- **Prefix-cache discipline.** The system prompt is byte-stable, live perception is appended to the final user message as a `[Live context | ...]` suffix, and history is trimmed in blocks. The budget is 48 turns / 16,000 characters, trimmed to half when either bound is hit, so llama.cpp re-prefills the remaining history rarely (a re-prefill of ~500–740 tokens costs about 130–240 ms).

Vision is gated per turn. A 64-bit dHash, SSIM and motion check maintains a three-keyframe ring. A turn attaches one 224 px JPEG on the first turn, when the latest keyframe's MobileCLIP cosine similarity to the **last image sent** drops below 0.85, when that image is older than 30 s, or on an explicit visual question. A talking head stays at roughly 0.87–0.97 cosine, so ordinary talking turns send zero image bytes; a different scene measured 0.23 and attaches immediately. The 224 px longest edge was chosen because it encodes in 71 ms versus 100 ms to first token at 320 px in isolation.

The transport, session, inference and barge-in layers share one monotonic epoch. Cancelling a turn bumps the epoch, discards queued work for the old epoch, aborts the llama-server request and truncates the assistant turn to the words actually played. A cancelled speculative request does not block the next turn because `llama-server` runs with two parallel slots.

## 3. End-to-end latency

### 3.1 Headline results

Both runs use 40 timed turns: five rounds of eight utterances, audio paced in real time at one 32 ms frame per 32 ms of wall clock. TTFAB is measured from the last 10 ms window above −35 dBFS in the user's utterance to the first agent audio byte leaving the server. Every turn was answered, every turn used the speculative path, and both runs report zero false endpoints (80 timed turns total).

| Run | n | P50 | P90 | P95 | Max | Mean | Under 500 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Audio only | 40 | **336.0 ms** | **535.7 ms** | 564.7 ms | 605.9 ms | 385.0 ms | 80.0% |
| Webcam video, no image attached | 27 | **301.9 ms** | **492.4 ms** | 537.2 ms | 546.2 ms | 341.3 ms | 88.9% |
| Webcam video, image attached | 13 | 574.4 ms | 860.3 ms | 880.2 ms | 881.8 ms | 603.6 ms | 30.8% |
| Webcam video, all turns | 40 | 359.4 ms | 674.0 ms | 789.3 ms | 881.8 ms | 426.5 ms | 70.0% |

The audio-only run is the reference series: **336 ms P50, 536 ms P90**, with 80% of turns under 500 ms. With the camera connected, the 27 turns that keep the text-only path are slightly faster at **302 ms P50 / 492 ms P90** (89% under 500 ms) because they carry no image work. The 13 turns that attach an image form a separate, slower series at **574 ms P50** — 272 ms above the no-image median — and they are the main contributor to the with-video tail. The with-video aggregate (359 ms P50, 674 ms P90) is a mixture of those two populations and should not be read as a single distribution.

### 3.2 Stage medians

Stages overlap: speculation starts before the turn commits, so the columns are not additive.

| Stage | Audio only (n = 40) | Video, no image (n = 27) | Video, image (n = 13) |
| :--- | :---: | :---: | :---: |
| Speculation starts after | 64 ms of silence | 64 ms of silence | 64 ms of silence |
| Speculative ASR | 66.1 ms | 65.0 ms | 59.2 ms |
| End-of-turn commit (from last speech frame) | 246.2 ms | 243.3 ms | 278.9 ms |
| ASR after commit (speculative transcript adopted) | 0.6 ms | 0.5 ms | 0.2 ms |
| LLM first clause (from request) | 132.1 ms | 126.8 ms | 221.1 ms |
| TTS first clause | 0.4 ms | 0.4 ms | 0.4 ms |
| **TTFAB** | **336.0 ms** | **301.9 ms** | **574.4 ms** |

On an audio-only turn the speculative chain — 64 ms of silence, about 66 ms of speculative ASR and 132 ms to the first LLM clause — is ready at roughly 263 ms, just after the 246 ms end-of-turn commit. The reply therefore waits on the commit, not on the model. The remaining gap between the commit median and TTFAB (about 90 ms) covers the capture frame boundary, release of the held audio queue and the first outbound packet.

An image turn is generation-bound instead: the same 64 ms wait plus about 59 ms of ASR and 221 ms to the first clause needs roughly 344 ms, which exceeds its 279 ms commit. Image encoding and the extra image tokens are visible directly in the first-clause median: 127 ms without an image, 221 ms with one. TTS stays at 0.4 ms in both series because the first clause is one of the pre-synthesized reply openers.

### 3.3 Tails

The audio-only P90 and P95 (536 ms and 565 ms) come from utterances whose last words sound unfinished: Smart Turn correctly holds the turn rather than cutting the user mid-thought, so the commit waits for the silence bound. On the real-speech corpus, one such utterance pushed EOU to 450–860 ms. This is the endpointer trading a controlled latency cost for not interrupting the user.

The with-video tail is dominated by image turns: their P90 is 860 ms versus 492 ms for no-image turns. Two effects compound. First, the image path costs an encode plus image-token prefill. Second, the benchmark video shows a talking face that is not the live speaker, so the mouth-open backstop can lengthen the commit; the video run's EOU maximum is 846.8 ms. With a real webcam the user's mouth closes when they stop speaking, so the image row is a conservative estimate of visual-turn latency.

### 3.4 Live session with real speech

One separate live session used the user's real webcam and microphone with laptop speakers and no headphones. Over **n = 27 turns** the HUD reported TTFAB P50 **891 ms**, P90 **1645 ms**, P95 **2399 ms**; no-image P50 894 ms (n = 20), image P50 749 ms (n = 7); barge-in cutoff P50 93.7 ms / P95 198.6 ms (n = 5), with **2 false barge-ins suppressed**. These are live-session measurements, not the paced benchmark series, and are not pooled with it.

![Live session with the user's real webcam and microphone](docs/images/hud_live_camera.png)

*Live session after n = 27 turns with real speech and the user's camera. The latency panel reports P50 891 ms, P90 1645 ms, P95 2399 ms and the no-image / image split; the barge-in panel shows 93.7 ms P50 cutoff and 2 suppressed false barge-ins.*

Per-turn logs identified the cause. Real answers are longer than the benchmark utterances and contain many short pauses. The end-of-turn ASR decode covered the whole utterance: speculative ASR took **600–1400 ms on long answers** and **130–160 ms on short ones**, and the last turns of that session were **430–570 ms**. Speculation kept working, but the post-turn finalize became the dominant term, so TTFAB followed it upward.

Fixes made after that session, **not yet re-measured live**:

- **Single-flight ASR with stale-skip.** Only one GPU decode runs at a time; a request made stale by newer speech is skipped instead of queueing behind older decodes.
- **Committed-prefix segmentation.** A mid-utterance pause of at least 160 ms (`asr.segment_pause_ms`) freezes the transcript before it, so the end-of-turn decode covers only the speech after the last pause. A unit test proves only the new segment is decoded.
- **Echo-adaptive barge-in.** An interruption must be 2.5× louder than the tracked speaker-echo level, so speaker bleed without headphones no longer triggers cancellation.
- **Lip-opening mouth state.** Mouth state now uses MAR instead of the `jawOpen` blendshape, which read 0.28 on the user's closed mouth and disabled the closed-mouth barge-in gate.
- **Per-turn profiling.** The backend logs a `[TURN]` line with the full breakdown, which is the view used to diagnose the session above.

## 4. Component results

### 4.1 Perception and turn decision

| Metric | Result | n |
| :--- | :--- | :---: |
| Silero VAD v6, per 32 ms frame | **1.301 ms P50 / 3.900 ms P95**; 88.19% speech detection | 144 frames |
| Parakeet TDT 0.6B v3 finalize | **64.205 ms P50 / 71.326 ms P95** on a 2.12 s clip | 3 runs |
| Smart Turn v3.2 evaluation | **9.768 ms P50 / 14.486 ms P95** | 21 calls |
| Smart Turn probabilities | complete **0.876**, incomplete **0.320** | 7 utterances |
| Commit behavior | mouth-closed commit 85.71%, incomplete-hold 71.43%, open-mouth hold **100.0%** | 7 utterances |
| Speaker continuity (ERes2NetV2) | **0.8479** same-speaker vs **0.2565** different-speaker cosine; 100% / 100% separation | 9 + 9 windows |
| MediaPipe FaceLandmarker | **3.387 ms P50 / 4.926 ms P95** | 20 frames |

The end-of-turn decision is the latency floor of the whole system. The GPU evaluation is fast enough to run every 100 ms after the fast-commit floor, and the semantic probability separates complete from incomplete utterances by a wide margin. The mouth bits are backstops, not the primary signal: an open mouth holds a mid-sentence pause every time in the test set.

### 4.2 Visual frame filtering and gating

| Stage | Frame drop | Token savings | Scene-change recall | Latency |
| :--- | :---: | :---: | :---: | :--- |
| Static webcam, 30 frames | **96.67%** | **99.17%** | not applicable | not measured |
| Dynamic scenes, 40 frames, 4 scenes | **90.0%** | **97.5%** | **100%** | **6.261 ms P50 / 16.991 ms P95** |

Token savings use the configured accounting of 1,024 raw tokens per frame versus 256 per kept keyframe. The practical effect is larger than the percentages suggest: with the MobileCLIP gate, a static talking-head turn after the first sends no image at all, so the common turn stays in the text-only latency distribution. The gate is recall-oriented — a different scene measured 0.23 cosine against the last image, far below the 0.85 threshold, while a talking head stays at 0.87–0.97.

### 4.3 Engine-level latency

`benchmarks/run_benchmarks.py` drives the LFM3-VL engine directly, without VAD or end-of-turn detection, with the TTS clip cache cleared before each timed turn. Over 10 runs the engine reached its first audio chunk at **231.3 ms P50 / 387.3 ms P95** (mean 263.8 ms, max 427.7 ms), and completed the whole turn at 495.0 ms P50 / 941.3 ms P95. The end-to-end numbers are larger because they include the capture frame, VAD, the end-of-turn wait and the release path; the engine numbers isolate the reply stack.

### 4.4 Barge-in

| Metric | Result | n |
| :--- | :--- | :---: |
| Server barge-in cutoff | **0.218 ms P50 / 0.412 ms P95 / 0.493 ms max** | 10 |
| Closed-mouth false barge-in rejection | **100.0%** | 10 |
| Exact `played_ms` context truncation | **100.0%** | 10 |

The server cutoff starts at the first acoustic frame that passes the VAD and RMS thresholds and ends when the epoch advances and generation is cancelled. It excludes onset qualification: the balanced preset requires 4 consecutive 32 ms frames (128 ms) before Stage 1 confirms. The full budget is therefore about 128 ms of onset qualification + 0.4 ms of server cutoff + 2.5 ms of client ramp-down ≈ 131 ms, inside the 150 ms target. This decomposition is arithmetic over measured and configured values, not a separately measured acoustic number.

The live speaker session measured 93.7 ms P50 / 198.6 ms P95 cutoff (n = 5) and suppressed 2 false barge-ins. After that session the controller gained an echo-adaptive RMS floor — an interruption must be 2.5× the tracked speaker-echo level — and mouth state moved from the `jawOpen` blendshape to lip opening (MAR), because `jawOpen` read 0.28 on the user's closed mouth and kept the closed-mouth gate from engaging. Those changes are not yet re-measured in a live session.

## 5. Engineering decisions

| Decision | What changed | Measured effect |
| :--- | :--- | :--- |
| GPU-only inference | Silero VAD, Smart Turn, Parakeet and Kokoro on CUDA; every ONNX session pinned to `CUDAExecutionProvider` with no CPU fallback; small non-spinning host thread pools | Parakeet finalize 64.2 ms P50; VAD 1.3 ms per frame; the 10-core laptop CPU is no longer on the turn-critical path |
| Exact Smart Turn front end | Replaced the mel front end with a port of the Whisper feature extractor used in training; the model output is used as a probability, not passed through a second sigmoid | Complete utterances at 0.876 vs incomplete at 0.320; 9.8 ms per evaluation |
| Fast commit rule | Commit at Smart Turn ≥ 0.80 after ≥ 224 ms of silence, with mouth-open and mouth-closed silence budgets as backstops | 246 ms EOU P50 and zero false endpoints across 80 timed turns |
| Speculative generation | At 64 ms of silence: transcribe, build the request, start LLM and TTS, hold the audio, cancel on speech, release on commit | 100% of timed turns used the speculative path; audio is ready before the commit on audio-only turns |
| Prefix-cache discipline | `--swa-full`, byte-stable system prompt, live context as a suffix, block trimming at 48 turns / 16k chars | A turn re-processes only its new suffix; a rare history re-prefill costs about 130–240 ms |
| Pre-synthesized reply openers | GBNF grammar restricts the first clause to one of 14 acknowledgments; their audio is synthesized at startup | First-clause TTS 0.4 ms P50, so synthesis hides behind the commit |
| Per-turn image gate | MobileCLIP cosine to the last image sent < 0.85, 30 s staleness refresh, explicit visual questions, first turn; 224 px longest edge | Static talking-head turns send zero image bytes; image turns are a separate series at 574 ms P50 |
| Startup prewarm | llama-server + prompt prefill, every ASR bucket, Kokoro shapes to 64 phonemes, all openers; sessions wait for it | No cold cuDNN plan or cold prompt processing in any reported turn |
| Epoch-based cancellation | One monotonic epoch across packets, generation and playback; epoch purge and exact `played_ms` truncation | Barge-in cutoff 0.2 ms server-side; interrupted replies resume from the words actually heard |
| Single-flight ASR + committed-prefix segmentation | One GPU decode at a time with stale-skip; a mid-utterance pause ≥ 160 ms (`asr.segment_pause_ms`) freezes the prefix, so the end-of-turn decode covers only the new segment | Unit test proves only the new segment is decoded; addresses the long-answer ASR cost seen live (not yet re-measured) |
| Echo-adaptive barge-in + MAR mouth state | Interruption must be 2.5× the tracked speaker echo; mouth state uses lip opening (MAR) rather than the `jawOpen` blendshape | 2 false barge-ins suppressed in the live speaker session; the benchmark cutoff is unchanged |

## 6. Methodology

`benchmarks/e2e_ttfab.py` drives the real `SessionOrchestrator` in-process with real models over the same binary framing the WebSocket transport uses.

- **Audio** is 16 kHz mono PCM16 in 32 ms frames, one frame per 32 ms of wall clock. Webcam frames, when enabled, are delivered at about 5 fps from a video fixture.
- **Ground truth** is the last 10 ms window above −35 dBFS in the utterance, mapped onto the wall clock of the paced stream. TTFAB includes up to one 32 ms capture frame, VAD, end-of-turn detection, ASR, LLM and TTS. It excludes network transit to the browser and the playback worklet's jitter pre-buffer.
- **Corpus** per round: six real human speech segments cut from a recorded interview at pauses of at least 300 ms, plus synthetic answers spoken by a different Kokoro voice. Synthetic clips with internal pauses longer than 250 ms — the longest mid-utterance pause in the real speech — are excluded and logged, because that voice inserts 400–570 ms sentence-final pauses. That leaves 8 utterances per round; five rounds give **40 turns per run**.
- **Warmup** is one-time and excluded: the harness runs the same model, prompt-cache, ASR-bucket and Kokoro warmup as the server before timing.
- **False endpoints** are counted separately: a turn where the agent produced audio before the ground-truth speech end is not a latency sample. Both runs report zero.
- **Text-only and image turns** are tracked as separate profiler series (`ttfab_text_ms`, `ttfab_image_ms`), and the no-image/image rows above are computed from the turn log's `image_attached` field. The two runs differ by whether webcam frames are present, which is the cleanest controlled comparison available.

Percentiles use linear interpolation over the sorted samples, matching `benchmarks/e2e_ttfab.py` and the in-app `StageProfiler`. With n = 40, P95 interpolates near the top of the sample and should be read as a tail indicator, not a stable fifth percentile.

Component benchmarks run every module in isolation: VAD over 144 frames, Parakeet finalize over 3 timed runs on a 2.12 s clip, Smart Turn over 21 calls and 7 utterances, speaker continuity over 9 same-speaker and 9 different-speaker windows, visual filtering over 30 static and 40 dynamic frames across 4 scenes, face landmarks over 20 frames, and barge-in over 10 repetitions.

## 7. Limitations

1. **Image turns are slower in the paced benchmark.** The image series is 272 ms slower at P50 than the no-image series (574 ms vs 302 ms) and only 31% of image turns are under 500 ms. Keyframe encoding and image-token prefill are the cost of visual grounding; gating keeps that cost off static turns but cannot remove it from turns that genuinely need an image.
2. **Real speech changes the tail.** In a live session with the user's real webcam, microphone and laptop speakers, P50/P90/P95 were 891/1645/2399 ms over n = 27 turns. Real answers were longer and full of short pauses, and the end-of-turn decode covered the whole utterance (600–1400 ms speculative ASR on long answers). The paced benchmark does not reproduce that pattern, so its 565 ms audio-only P95 is not a real-speech tail estimate. The segmentation, single-flight ASR and mouth-state fixes are in place but not yet re-measured live.
3. **Reply openers constrain style.** The first clause is one of 14 short acknowledgments, which buys the 0.4 ms first-clause TTS and hides synthesis behind the commit, but the model cannot open with arbitrary phrasing.
4. **The laptop CPU is part of the system.** Non-spinning ONNX pools were necessary to stop the 10-core CPU from oversubscribing; reruns on a different CPU will move the numbers, especially face landmarks and the vision worker.
5. **The local model is 2B parameters.** It is fast and fully local, but less capable on complex reasoning than a larger model. The pipeline is built to hide model latency, not to compensate for model quality.
6. **TTFAB is server-side.** The measurement stops at the first byte leaving the server. Network transit and the client's playback pre-buffer add to the user-perceived delay and are not included.
7. **The corpus is partly synthetic.** Four of six synthetic utterances were excluded because their internal pauses exceed 250 ms. Excluding them is honest but reduces corpus diversity; the real human segments carry the measurement.
8. **The barge-in metric has a defined start point.** The 0.2 ms cutoff excludes the 128 ms onset qualification. The ~131 ms full budget is an arithmetic decomposition, and the 150 ms target is met under that definition, not by the 0.2 ms number alone. The live speaker session measured 93.7 ms P50 / 198.6 ms P95 (n = 5) and suppressed 2 false barge-ins; the echo-adaptive floor and MAR mouth state added after that session are not yet re-measured.
9. **Visual-verbal accuracy is not scored.** The harness logs whether a turn attached an image and what the model replied, and explicit visual questions are answered from the attached frame, but there is no quantitative visual-QA benchmark. This report claims latency and gating results only.
10. **Background load adds variance.** A browser and Steam were running during measurement. That is realistic for a laptop, but a clean machine would likely show lower tails.

## 8. Reproduction

```bat
:: Environment, models and GPU check
setup.bat

:: Run the app
startup.bat
:: open http://127.0.0.1:8000, wait for warmup, Connect

:: Tests
.venv\Scripts\python.exe -m pytest tests -q

:: Component benchmarks
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full

:: End-to-end TTFAB, 5 rounds = 40 turns per run
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5 --no-video
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5

:: Rebuild this report as a PDF from the result JSON
.venv\Scripts\python.exe reports\build_report.py
```

Outputs:

- `benchmarks/results/benchmark_summary.json` and `benchmark_report.md`
- `benchmarks/results/e2e_ttfab_audio_only.json` and `benchmarks/results/e2e_ttfab.json`
- `REPORT.pdf` at the repository root

The E2E harness prints per-turn latency, stage timings, the speculative flag and the exclusion log. Both JSON files contain the full turn log, including `image_attached`, `ttfab_ms`, `eou_ms`, `vlm_ttft_ms` and `tts_ttfa_ms`, so every distribution in this report can be recomputed from them. `pytest tests -q` currently passes 33 tests.

## 9. Implementation map

| Concern | Where it lives |
| :--- | :--- |
| Transport, prewarm, session lifecycle | `backend/main.py`, `backend/core/session.py` |
| VAD, ASR, end-of-turn, speaker continuity | `backend/audio/` |
| Keyframe filter, MobileCLIP gate, face cues | `backend/vision/` |
| Two-stage barge-in and epoch cancellation | `backend/barge_in/controller.py`, `backend/core/events.py`, `backend/core/bus.py` |
| Reply engine, image gating, clause-to-TTS pipeline | `backend/inference/lfm3_vl.py`, `backend/inference/base.py` |
| llama-server lifecycle and flags | `backend/inference/llama_server.py` |
| Context budget, openers, cache-stable messages | `backend/core/context.py` |
| Benchmarks and result JSON | `benchmarks/e2e_ttfab.py`, `benchmarks/run_benchmarks.py` |
| PDF report generator | `reports/build_report.py` |
