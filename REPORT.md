# Engineering Report: Real-Time Multimodal Voice Agent

[github.com/Deus747/Real-Time-Multimodal-Voice-Agent](https://github.com/Deus747/Real-Time-Multimodal-Voice-Agent)

A local voice agent that watches the webcam and answers out loud, with a median time from the end of the user's speech to the first audio byte of **296 ms** on an audio-only turn (**318 ms** on image-attached turns) and **263 ms** on real recorded speech, while every model that decides or produces a turn runs on one consumer GPU. This report covers the design, the measured latency decomposition, the component benchmarks, the measurement method and the limitations.

All measurements come from one machine: laptop Intel Core i7-1365U (2 P-cores + 8 E-cores), NVIDIA GeForce RTX 5060 Ti 16 GB eGPU, Windows 11, CUDA 13.5, llama.cpp b13171, under normal desktop background load (not an idle machine). Every figure is read from `benchmarks/results/e2e_ttfab_audio_only.json`, `benchmarks/results/e2e_ttfab.json`, `benchmarks/results/replay_final_*.json`, `benchmarks/results/asr_wer_after*.json`, `benchmarks/results/asr_wer_final.json`, `benchmarks/results/asr_wer_canary.json` and `benchmarks/results/benchmark_summary.json`, or derived by arithmetic over them; sample counts are stated with each result.

## 1. Problem

A conventional voice pipeline is a chain of blocking stages: wait for silence, finalize the transcript, call the language model, wait for a complete reply, synthesize speech, then play it. Each stage adds dead air at exactly the moment the user expects a response, and the end-of-turn decision is the hardest to hurry without producing a fast but wrong answer.

The design goal was therefore not "make each model faster" but "remove the serial dependency between the end of the turn and the first audio byte". The system starts the reply before the turn is known to be over, holds the audio, and releases it the moment an end-of-turn decision commits. It also starts each answer with a pre-synthesized opener, so the first audio byte does not wait for the language model to produce its first generated clause. Latency then depends on the slower of two parallel paths instead of the sum of all stages.

## 2. System overview

One process, one asyncio event loop, one `SessionOrchestrator` per connection. Microphone audio and webcam frames arrive over WebRTC or a binary WebSocket in the same framing. Silero VAD v6 scores every 32 ms frame on CUDA; speech frames feed Parakeet TDT 0.6B v2 for live captions, and silence frames feed Smart Turn v3.2 for the semantic end-of-turn decision. LFM3-VL-2B runs on `llama-server` (llama.cpp) and Kokoro-82M synthesizes 24 kHz audio, both on the same GPU. MediaPipe FaceLandmarker produces mouth, gaze and lip-motion cues on the CPU, off the audio path.

The speculative path is the core of the design. After 64 ms of silence the session finalizes the utterance so far, builds a cache-stable request and starts LLM plus TTS while holding the audio. Any further speech frame cancels that work. When Smart Turn commits, the held transcript is adopted without a second ASR pass and the first audio byte is released immediately. TTFAB is therefore close to `max(end-of-turn commit, audio ready)` rather than the sum of every stage.

Three supporting decisions keep that path fast:

- **One engine.** LFM3-VL-2B in Q8_0 with an F16 projector is the only reply model. There is no cloud LLM path, alternate engine or CPU fallback, so no second path has different latency behaviour. Missing weights fail loudly at load instead of silently degrading.
- **Shared prewarm.** At startup the backend starts `llama-server`, prefills the system prompt, warms every Parakeet length bucket up to 20 s, warms Kokoro shapes up to 64 phonemes and pre-synthesizes the reply openers. New sessions wait for `warm_pipeline` before accepting audio; the HUD shows "Warming up GPU models". The end-to-end benchmark runs the same warmup, so every reported turn is a warm turn.
- **Prefix-cache discipline.** The system prompt is byte-stable, live perception is appended to the final user message as a `[Live context | ...]` suffix, and history is trimmed in blocks. The budget is 48 turns / 16,000 characters, trimmed to half when either bound is hit, so llama.cpp re-prefills the remaining history rarely (a re-prefill of ~500–740 tokens costs about 130–240 ms). Each session pins one llama-server slot, and a scene-change frame is pre-filled into that slot while the user is still talking (`prime_visual`), so an image turn prefills only its new text.

### 2.1 Opener pre-roll

Each reply starts with a context-neutral, pre-synthesized opener — `Okay.`, `Right.`, `I see.`, `Got it.`, `Uh-huh.` for statements, and `Let's see.`, `Sure.`, `Okay.` when the user asked a question — forced by a GBNF grammar and streamed while the model generates the rest. TTFAB counts the first audio byte the user hears, which is that opener. The HUD and telemetry report the model's first generated clause separately as `vlm_ttft_ms`, plus `opener_ms`, so the model is never shown faster than it is. On the scripted audio-only run the model's first clause is 210 ms P50 while TTFAB is 296 ms P50; on the replays the first generated clause is 186–274 ms P50. The opener is chosen before the model sees the answer, so only neutral acknowledgements are allowed: evaluative words like "Great." can be wrong after a sad or negative reply.

### 2.2 Presence and proactive turns

`PresenceTracker` (`backend/core/presence.py`) debounces per-frame face state (with MediaPipe `FaceLandmarker` configured for `max_faces = 3` and primary-face selection by largest bounding box) into events: `left_view` after 1.5 s out of frame, `returned`, `looked_away` after 1.0 s off-camera (tracking side vs general direction), `looked_back`, `multiple_faces` after 1.0 s with >1 face visible, and `multiple_faces_cleared` after 1.5 s back to one face. Each answer also carries an away ratio. The LLM receives one natural sentence per turn ("The candidate left the camera view 6 s ago.", "...looking off to the side.", "More than one person is visible on camera."). While idle, proactive `[Event: ...]` check-ins fire once per episode (with cooldowns) after 8 s out of view, 6 s looking off to the side / away, or 3 s with multiple people visible; returning after an absence triggers a welcome-back after a 1.5 s grace period. All proactive turns are disabled with `presence.proactive: false`. The HUD presence badge shows looking, looking to side / away, multiple faces, or absent.

### 2.3 Vision gating, freshest frame and image pre-fill

Vision is gated per turn. A 64-bit dHash, SSIM and motion check maintains a three-keyframe ring. A turn attaches one 224 px JPEG on the first turn, when the latest keyframe's MobileCLIP cosine similarity to the **last image sent** drops below 0.85, when that image is older than 30 s, or on an explicit visual question. A talking head stays at roughly 0.87–0.97 cosine, so ordinary talking turns send zero image bytes; a different scene measured 0.23 and attaches immediately. The 224 px longest edge was chosen because it encodes in 71 ms versus 100 ms to first token at 320 px in isolation.

Two details matter for a real camera. The VLM receives the freshest frame at turn time, not the last kept keyframe, so the image matches what the candidate is doing now. And when a scene change is detected — or as soon as a live partial ASR transcript matches an explicit visual query while the user is still speaking — `prime_visual` pre-fills that frame into the pinned llama-server slot in the background; the next turn then prefills only its new text (39–49 tokens), and its first generated clause is 129–139 ms instead of 172 ms unprimed. Any unprimed JPEG downscale runs off the event loop.

The browser encodes each camera frame synchronously in 10–14 ms, sends the pose before the keyframe filter, and stamps every video packet with its capture time, so the HUD reports the full camera-to-overlay lag: **65 ms P50 with a video-file source** and **27 ms with a fake webcam** (§4.4).

The transport, session, inference and barge-in layers share one monotonic epoch. Cancelling a turn bumps the epoch, discards queued work for the old epoch, aborts the llama-server request and truncates the assistant turn to the words actually played. A cancelled speculative request does not block the next turn because `llama-server` runs with two parallel slots.

## 3. End-to-end latency

### 3.1 Scripted benchmark

Both runs use 40 timed turns: five rounds of eight utterances, audio paced in real time at one 32 ms frame per 32 ms of wall clock. TTFAB is measured from the last 10 ms window above −35 dBFS in the user's utterance to the first agent audio byte leaving the server. Every turn was answered, every turn used the speculative path, and both runs report zero false endpoints (80 timed turns total).

| Run | n | P50 | P90 | P95 | Max | Mean | Under 500 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Audio only | 40 | **295.8 ms** | **534.1 ms** | 582.3 ms | 607.7 ms | 353.5 ms | 85.0% |
| Camera video, no image attached | 29 | **282.3 ms** | **473.3 ms** | 658.8 ms | 802.2 ms | 347.9 ms | 93.1% |
| Camera video, image attached | 11 | **318.2 ms** | 741.1 ms | 806.4 ms | 871.6 ms | 511.2 ms | 54.5% |
| Camera video, all turns | 40 | 310.1 ms | 738.0 ms | 773.5 ms | 871.6 ms | 392.8 ms | 82.5% |

The audio-only run is the reference series: **296 ms P50, 534 ms P90**, with 85.0% of turns under 500 ms. With the camera connected, the 29 turns that keep the text-only path run at **282 ms P50 / 473 ms P90** (93.1% under 500 ms) because they carry no image work. The 11 turns that attach an image reach **318 ms P50** (54.5% under 500 ms; down from 439 ms P50 before adding early partial-ASR visual priming, off-loop JPEG downscaling, and 64 ms EOU polling), with their tail remaining wider (741 ms P90) when an unprimed frame or open-mouth backstop coincides. The with-video aggregate (310 ms P50, 738 ms P90) is a mixture of those two populations and should not be read as a single distribution. The no-image and image split rows are computed from the turn log's `image_attached` field.

### 3.2 Replay on real speech

The scripted corpus is clean, paced, and short. The primary evidence for a live-like workload is the replay benchmark: `benchmarks/replay.py` feeds a talking-head video's audio and frames into the real `SessionOrchestrator` over the binary wire format, 240 s per clip, with polite turn-taking (the source pauses while the agent speaks and resumes 300 ms after it stops). The three external 480p English clips are not bundled in the repository; the full per-turn logs are committed under `benchmarks/results/replay_final_*.json`, and `--source` accepts any local video file or captured session. All 53 turns used the same pipeline as the browser; no model is stubbed.

| Evaluation clip | n | P50 | P90 | P95 | Under 400 ms | Under 500 ms | EOU P50 | LLM first clause P50 | False endpoints |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Clip 1 — conversation lesson, natural pauses | 24 | **253.2 ms** | 461.6 ms | 477.1 ms | 83.3% | 95.8% | 251.4 ms | 186.5 ms | 0 |
| Clip 2 — continuous talk, cuts and pauses | 20 | **260.7 ms** | 762.9 ms | 1457.1 ms | 80.0% | 85.0% | 249.6 ms | 213.7 ms | 2 |
| Clip 3 — continuous talk, looks away | 9 | **266.1 ms** | 932.1 ms | 1847.9 ms | 77.8% | 88.9% | 264.1 ms | 273.9 ms | 1 |
| All replays (pooled) | 53 | 263.2 ms | 477.0 ms | 1061.3 ms | 81.1% | 90.6% | — | — | 3 |

The median is stable across very different speaking styles — 253–266 ms P50 — because the reply is ready before the end of the turn and the first byte is the pre-synthesized opener. The tail is not stable: continuous monologues push P90 to 763–932 ms and P95 to 1.5–1.8 s, because the endpointer has to wait for a real pause.

**The false endpoints are reported honestly.** In the two continuous-monologue videos, 2 of the 3 flags are deliberate forced commits after 32 s of uninterrupted speech (`max_turn_speech`; the agent must eventually answer a monologue). The 2–3 s "turns" in those videos are fragments captured right after such a forced reply, whose end-of-turn decision spans the agent's own reply in polite replay. That leaves one genuine early commit — a 100 ms pause inside an unfinished sentence — in roughly 53 replay turns. The replay distributions keep every timed turn, including the flagged ones, and the count is shown here rather than hidden; the scripted runs report zero and exclude nothing.

### 3.3 Stage medians

Stages overlap: speculation starts before the turn commits, so the columns are not additive.

| Stage | Audio only (n = 40) | Video, no image (n = 29) | Video, image (n = 11) |
| :--- | :---: | :---: | :---: |
| Speculation starts after | 63.2 ms of silence | 58.4 ms of silence | 63.0 ms of silence |
| Speculative ASR | 92.5 ms | 94.8 ms | 113.2 ms |
| End-of-turn commit (from last speech frame) | 244.2 ms | 246.5 ms | 266.1 ms |
| ASR after commit (speculative transcript adopted) | 2.8 ms | 1.3 ms | 3.5 ms |
| First generated LLM clause (from request) | 210.2 ms | 223.2 ms | 269.2 ms |
| TTS first clause | 1.5 ms | 1.4 ms | 1.0 ms |
| **TTFAB** | **295.8 ms** | **282.3 ms** | **318.2 ms** |

On an audio-only turn the speculative chain — 63 ms of silence, 93 ms of speculative ASR and 210 ms to the first LLM clause — reaches ~366 ms, after the 244 ms commit. The first audio byte does not wait for it: the opener audio is pre-synthesized and ready at once, so the commit is the release trigger and TTFAB is 296 ms. The remaining ~52 ms between the commit and TTFAB covers the capture frame boundary, release of the held audio queue and the first outbound packet.

With early partial-ASR visual priming and 64 ms EOU polling, image turns now commit at 266 ms P50 and reach first audio at **318 ms P50** (down from 439 ms P50 unprimed), while the LLM's own first generated clause takes 269 ms vs 223 ms without an image. TTS stays near 1 ms in every series.

### 3.4 Tails

The audio-only P90 and P95 (534 ms and 582 ms) come from utterances whose last words sound unfinished: Smart Turn correctly holds the turn rather than cutting the user mid-thought, so the commit waits for the silence bound. This is the endpointer trading a controlled latency cost for not interrupting the user. On the real-speech replays the same trade is larger, because a person talking continuously does not produce the clean sentence-final pauses of the scripted corpus: P95 reaches 1.5–1.8 s on the two continuous videos while the median stays under 270 ms.

The with-video scripted tail is still wider on image turns: their P90 is 741 ms versus 473 ms for no-image turns (and max dropped from 1,034 ms to 872 ms). Two effects compound. First, an unprimed image path costs an encode plus image-token prefill. Second, the benchmark video shows a talking face that is not the live speaker, so the mouth-open backstop can lengthen the commit; the video run's EOU maximum is 828.2 ms (down from 992.7 ms). With a real webcam the user's mouth closes when they stop speaking, so the image row is a conservative estimate of visual-turn latency.

### 3.5 Live webcam session

![HUD during a live session with a real webcam and microphone](docs/images/hud_live_camera.png)

A live session in the browser, with a real person on the webcam and microphone, gives the same picture with a smaller sample:

| Metric (HUD, one session) | Value | n |
| :--- | :---: | :---: |
| TTFAB, all turns | **424.1 ms P50** / 602.9 ms P90 / 695.6 ms P95 | 18 |
| TTFAB, voice-only turns | 392.3 ms P50 | 7 |
| TTFAB, image attached | 477.4 ms P50 | 11 |
| Barge-in cutoff (first qualifying speech frame → reply cancelled) | **69.8 ms P50** / 115.8 ms P95 | 7 |
| Camera lag (capture → face state) | 48 ms | last frame |
| Frame filter | 98.2% of 1,738 frames dropped, 99.5% visual tokens saved | session |

The live median sits above the scripted and replay medians mainly because 11 of the 18 turns attached an image: the conversation included visual questions ("How many fingers can you see?"), and image turns are the slower series in every run. The voice-only turns of the same session ran at 392 ms P50. The live barge-in figure includes onset qualification, so it is the end-to-end interruption time the 150 ms target refers to.

### 3.6 TTFAB counts the opener; the model's first clause is separate

This distinction is central to reading the numbers. `ttfab_ms` is the time to the first **audio byte**, and that byte is the cached opener. `vlm_ttft_ms` (shown as "VLM first clause" in the HUD and "LLM first clause" in the result JSON) is the model's first generated clause, and `opener_ms` is the cost of fetching the opener audio. On the scripted audio-only run: TTFAB 296 ms, model first clause 210 ms, opener 1.5 ms. Reporting only TTFAB would hide that the model's first clause arrives later; reporting only the model clause would understate the audio the user actually hears. Both are reported, per turn, in the `[TURN]` log line.

## 4. Component results

### 4.1 Speech recognition

`benchmarks/asr_wer.py` scores 48 utterances of 3–15 s cut from four external talking-head clips (not bundled in the repository; full results are committed in `benchmarks/results/asr_wer_*.json`), comparing normalized word error rate (WER) against each clip's reference captions. One clip has manual subtitles; the other three use auto-generated captions, so those scores compare two ASR systems rather than a human transcript.

| Model / config | WER | Decode P50 | Decode P90 |
| :--- | :---: | :---: | :---: |
| **Parakeet TDT 0.6B v2, 320 ms segments (adopted)** | **3.1%** (3.5% repeat) | **99 ms** | 238 ms |
| Parakeet TDT 0.6B v3, 160 ms segments | 5.8% | 94 ms | 205 ms |
| Canary-1B v2, 320 ms segments | 4.3% | 448 ms | 962 ms |
| Parakeet TDT 0.6B v2, long utterances 27–42 s, bounded segments | 3.7% | 106 ms | 278 ms |

Parakeet v2 with 320 ms segmentation is used: it is more accurate than v3 and Canary, and its decode stays in the same latency band as v3. Decodes are single-flight (a request made stale by newer speech is skipped), and a mid-utterance pause of at least 320 ms freezes the transcript before it, so the end-of-turn decode covers only the speech after the last pause. A continuous talker's uncommitted tail is decoded in bounded pieces of at most 10 s, and a monologue commits by force at 32 s. The long-utterance set (12 concatenated items of 27–42 s) scores 3.7% WER with a 106 ms P50 decode under that bound. Browser captures run with noise suppression off and AGC plus echo cancellation on.

### 4.2 Perception and turn decision

| Metric | Result | n |
| :--- | :--- | :---: |
| Silero VAD v6, per 32 ms frame | **1.301 ms P50 / 3.900 ms P95**; 88.19% speech detection | 144 frames |
| Parakeet finalize, 2.12 s clip (component suite) | **64.205 ms P50 / 71.326 ms P95** | 3 runs |
| Smart Turn v3.2 evaluation | **9.768 ms P50 / 14.486 ms P95** | 21 calls |
| Smart Turn probabilities | complete **0.876**, incomplete **0.320** | 7 utterances |
| Commit behavior | mouth-closed commit 85.71%, incomplete-hold 71.43%, open-mouth hold **100.0%** | 7 utterances |
| Speaker continuity (ERes2NetV2) | **0.8479** same-speaker vs **0.2565** different-speaker cosine; 100% / 100% separation | 9 + 9 windows |
| MediaPipe FaceLandmarker | **3.387 ms P50 / 4.926 ms P95** | 20 frames |

The end-of-turn decision is the latency floor of the whole system. The GPU evaluation is fast enough to run every 100 ms after the fast-commit floor, and the semantic probability separates complete from incomplete utterances by a wide margin. The mouth bits are backstops, not the primary signal: an open mouth holds a mid-sentence pause every time in the test set.

### 4.3 Visual frame filtering and gating

| Stage | Frame drop | Token savings | Scene-change recall | Latency |
| :--- | :---: | :---: | :---: | :--- |
| Static webcam, 30 frames | **96.67%** | **99.17%** | not applicable | not measured |
| Dynamic scenes, 40 frames, 4 scenes | **90.0%** | **97.5%** | **100%** | **6.261 ms P50 / 16.991 ms P95** |

Token savings use the configured accounting of 1,024 raw tokens per frame versus 256 per kept keyframe. The practical effect is larger than the percentages suggest: with the MobileCLIP gate, a static talking-head turn after the first sends no image at all, so the common turn stays in the text-only latency distribution. The gate is recall-oriented — a different scene measured 0.23 cosine against the last image, far below the 0.85 threshold, while a talking head stays at 0.87–0.97.

### 4.4 Camera latency

| Camera source | Camera → `face_state` P50 |
| :--- | :---: |
| Real Chromium client, video-file source | **65 ms** |
| Real Chromium client, fake webcam | **27 ms** |
| Canvas `toBlob` encoding (alternative, not used) | 528 ms |

Each frame is encoded synchronously in 10–14 ms. Canvas `toBlob` encodes on a background thread pool that starves for about 400 ms under model load, which is why it is not used. The pose is sent before the keyframe filter, and each video packet carries its client capture timestamp (13-byte header, `<BId`). The session records `vision_transport_ms` and `vision_lag_ms` from that timestamp, so the HUD shows the true camera-to-overlay latency rather than only server-side processing time. The VLM is given the freshest frame at turn time.

### 4.5 Engine-level latency

`benchmarks/run_benchmarks.py` drives the LFM3-VL engine directly, without VAD or end-of-turn detection, with the TTS clip cache cleared before each timed turn. Over 10 runs the engine reached its first audio chunk at **231.3 ms P50 / 387.3 ms P95** (mean 263.8 ms, max 427.7 ms), and completed the whole turn at 495.0 ms P50 / 941.3 ms P95. The end-to-end numbers are larger because they include the capture frame, VAD, the end-of-turn wait and the release path; the engine numbers isolate the reply stack.

### 4.6 Barge-in

| Metric | Result | n |
| :--- | :--- | :---: |
| Server barge-in cutoff | **0.218 ms P50 / 0.412 ms P95 / 0.493 ms max** | 10 |
| Closed-mouth false barge-in rejection | **100.0%** | 10 |
| Exact `played_ms` context truncation | **100.0%** | 10 |

The server cutoff starts at the first acoustic frame that passes the VAD and RMS thresholds and ends when the epoch advances and generation is cancelled. It excludes onset qualification: the balanced preset requires 3 qualifying 32 ms frames within a 5-frame window (96 ms for consecutive onset frames) before Stage 1 confirms. The full budget is therefore about 96 ms of onset qualification + 0.4 ms of server cutoff + 2.5 ms of client ramp-down ≈ 99 ms (up to ~131 ms with a one-frame dip), inside the 150 ms target. This decomposition is arithmetic over measured and configured values, not a separately measured acoustic number. Mouth state uses lip opening (MAR) rather than the `jawOpen` blendshape.

**Open speakers.** Without headphones the microphone hears the agent's own voice. The controller compares mic energy with the reply audio the server is playing at that moment and a learned echo coupling (how loudly the room returns the agent's voice), and only input clearly above the predicted echo counts as an interruption; between the agent's words the threshold drops, so interruptions there are caught fast. The reply stays interruptible until the estimated client playback ends, not until the server finishes sending, and the client playback buffer grows instead of dropping audio of long replies. `benchmarks/barge_in_offline.py` replays real speech clips interrupting long replies under simulated speaker echo (13 interruptions per level):

| Speaker echo | False interrupts / min | Interruptions caught (normal voice) |
| :--- | :---: | :--- |
| −30 / −20 dB | **0** | all caught, 118–150 ms |
| −12 dB | **0** | 13/13 caught, 150 ms P50 (P90 211) |
| −6 dB, loud speakers, no echo cancelling | **0** | 13/13 caught, 150 ms P50 (P90 182) |

For comparison, a fixed echo-ratio gate on the same set gives 6.0 and 2.7 false interrupts/min at −12 and −6 dB and catches 8/13 and 9/13.

### 4.7 Conversation style and optional thinking

The system prompt describes a persona and a direction rather than a script: a friendly interviewer who follows the conversation, plays along with small talk or role-play and answers in one or two sentences. llama.cpp's DRY sampler penalizes copying earlier sentences at no measurable decode cost, and parenthesized stage directions or leaked `</think>` tags are never spoken. On two scripted 14-turn conversations (interview and role-play) the agent never re-introduced itself and reused about 0.5% of earlier phrases verbatim, against 1–2 self-introductions per conversation and about 2% reuse for a fixed-script prompt.

**Settings → Thinking** (Off by default) gives the model a per-request reasoning budget of 64, 192 or 512 tokens through the template's `enable_thinking` flag and llama-server's `thinking_budget_tokens`. The prefix cache is unaffected, but reasoning is decoded before the first spoken word and thinking turns do not use the pre-rolled opener: on a warm server the first spoken content arrives at ~0.9 s with the 64-token budget versus ~0.34 s with thinking off. Thinking turns are reported separately (`ttfab_thinking_ms`) and excluded from the TTFAB percentiles; every number in this report is thinking-off.

### 4.8 Presence, robustness and profiling

Presence costs no GPU time: it is a rule layer over the face events the pipeline already produces. It adds one short natural sentence to the live-context suffix and occasional proactive turns (reported as `proactive_turns` in the replay summaries) that are excluded from TTFAB because they have no user speech end.

The reply engine is guarded against a stalled model: a 4 s first-token timeout and 6 s stall timeout abort the turn, a spoken recovery line ("Sorry, I lost my train of thought for a second. Could you say that again?") covers the gap, and a health watchdog probes llama-server every 5 s and restarts it if needed. Stop sequences cut list drift, a 1.12 repetition penalty and the DRY sampler suppress loops, and markdown/list markers are stripped before TTS. Every turn logs a `[TURN]` line with TTFAB, EOU, ASR, first generated clause, opener time, TTS, launch-to-audio, the speculative flag and image state; proactive turns log their own line.

## 5. Engineering decisions

| Decision | Design | Measured effect |
| :--- | :--- | :--- |
| GPU-only inference | Silero VAD, Smart Turn, Parakeet and Kokoro on CUDA; every ONNX session pinned to `CUDAExecutionProvider` with no CPU fallback; small non-spinning host thread pools | VAD 1.3 ms per frame; ASR decode 99 ms P50; the 10-core laptop CPU is not on the turn-critical path |
| Exact Smart Turn front end | Port of the Whisper feature extractor used in training; the model output is used as a probability, not passed through a second sigmoid | Complete utterances at 0.876 vs incomplete at 0.320; 9.8 ms per evaluation |
| Fast commit rule | Commit at Smart Turn ≥ 0.80 after ≥ 224 ms of silence, with mouth-open and mouth-closed silence budgets as backstops | 244 ms EOU P50 and zero false endpoints across 80 scripted turns |
| Speculative generation | At 64 ms of silence: transcribe, build the request, start LLM and TTS, hold the audio, cancel on speech, release on commit | 100% of scripted turns used the speculative path; the held audio is ready before the commit |
| Opener pre-roll | GBNF grammar restricts the first clause to one of the configured acknowledgements; their audio is synthesized at startup and streamed while the model generates | First audio byte is a cached opener; model's first clause reported separately (183 ms P50 scripted, 186–274 ms replay) |
| Prompt diet and prefix cache | `--swa-full`, byte-stable system prompt, live context as a suffix, block trimming at 48 turns / 16k chars, one pinned slot per session | System prompt 211 tokens, live suffix 17 tokens, prefill ~50 tokens/turn; re-prefill ~130–240 ms and rare |
| Image pre-fill | `prime_visual` pre-fills a scene-change frame into the pinned slot while the user talks, tracked by token so the gate compares against the frame the model saw | Image turns prefill 39–49 new tokens; first clause 129–139 ms vs 172 ms unprimed |
| Per-turn image gate | MobileCLIP cosine to the last image sent < 0.85, 30 s staleness refresh, explicit visual questions, first turn; 224 px longest edge; freshest frame at turn time | Talking-head turns send zero image bytes; image turns are a separate 439 ms P50 series |
| Bounded long-turn ASR | Single-flight decodes with stale-skip; 320 ms committed-prefix pauses; decodes bounded to 10 s; 32 s monologue commit | Long-utterance WER 3.7%, decode P50 106 ms; replay medians stable at 253–266 ms |
| Presence and proactive check-ins | Debounced `left_view`/`returned`/`looked_away`/`multiple_faces` events, one natural sentence per turn, proactive check-ins after 8 s absent, 6 s looking to side/away, or 3 s multiple faces, plus welcome-back on return | Proactive turns happen and are counted separately; no change to TTFAB |
| Recovery and profiling | 30 s request, 4 s first-token and 6 s stall timeouts; 5 s health watchdog; spoken recovery line; `[TURN]` log line per turn | A stalled server never leaves dead air; every turn is diagnosable from one log line |
| Epoch-based cancellation | One monotonic epoch across packets, generation and playback; epoch purge and exact `played_ms` truncation | Barge-in cutoff 0.2 ms server-side; interrupted replies resume from the words actually heard |
| Echo-referenced barge-in | Interruption threshold follows the reply audio being played and a learned room echo coupling; interruptible until client playback ends | 0 false interrupts/min at −30 to −6 dB speaker echo; 13/13 interruptions caught at 150 ms P50 |

## 6. Methodology

`benchmarks/e2e_ttfab.py` drives the real `SessionOrchestrator` in-process with real models over the same binary framing the WebSocket transport uses.

- **Audio** is 16 kHz mono PCM16 in 32 ms frames, one frame per 32 ms of wall clock. Webcam frames, when enabled, are delivered at about 5 fps from a talking-head video source (or synthetic camera frames when no local clip is provided).
- **Ground truth** is the last 10 ms window above −35 dBFS in the utterance, mapped onto the wall clock of the paced stream. TTFAB includes up to one 32 ms capture frame, VAD, end-of-turn detection, ASR, LLM and TTS. It excludes network transit to the browser and the playback worklet's jitter pre-buffer.
- **Corpus** per round: six real human speech segments cut from an external interview clip at pauses of at least 300 ms, plus synthetic answers spoken by a different Kokoro voice (on a fresh clone without `--video`, the harness automatically falls back to Kokoro synthetic turns and synthetic camera frames). Synthetic clips with internal pauses longer than 250 ms — the longest mid-utterance pause in the real speech — are excluded and logged, because that voice inserts 400–570 ms sentence-final pauses. That leaves 8 utterances per round; five rounds give **40 turns per run**.
- **Warmup** is one-time and excluded: the harness runs the same model, prompt-cache, ASR-bucket and Kokoro warmup as the server before timing.
- **False endpoints** are counted separately: a turn where the agent produced audio before the ground-truth speech end is not a latency sample. The scripted runs report zero.

The replay benchmark feeds a real video's audio and camera frames through the same binary packets the browser sends, at ~4.5 fps for video, paced in real time. In polite mode the source pauses while the agent speaks and resumes 300 ms after the reply ends, which is how a person waits for an answer. A false endpoint is an end-of-turn commit made while the source was still mid-sentence, measured from the source's own 10 ms RMS VAD at the estimated commit instant, and requiring the committed transcript not to read as a completed thought. Replay TTFAB uses the source's last speech sample, the same definition as the scripted benchmark. Flagged turns stay in the replay distribution and are counted in the table above. The 240 s window per video is a fixed budget, not a selection of good turns.

`benchmarks/asr_wer.py` slices four external captioned clips (supplied locally under `benchmarks/fixtures/clips/`) at their caption boundaries, resamples to 16 kHz, and runs the adopted model through `backend/audio/asr.py` with the production segmentation settings, reporting WER, decode time and commits per turn. The long set concatenates those slices into 27–42 s items to exercise the bounded-decode path.

Percentiles use linear interpolation over the sorted samples, matching `benchmarks/e2e_ttfab.py`, `benchmarks/replay.py` and the in-app `StageProfiler`. With n = 40, P95 interpolates near the top of the sample and should be read as a tail indicator, not a stable fifth percentile; the replay counts (9–24 per video) are smaller still and their P95 is shown for shape, not precision.

Component benchmarks run every module in isolation: VAD over 144 frames, Parakeet finalize over 3 timed runs on a 2.12 s clip, Smart Turn over 21 calls and 7 utterances, speaker continuity over 9 same-speaker and 9 different-speaker windows, visual filtering over 30 static and 40 dynamic frames across 4 scenes, face landmarks over 20 frames, and barge-in over 10 repetitions.

Session capture is opt-in: `VOICE_AGENT_CAPTURE_DIR=<dir>` records every inbound packet with its timestamp, and `python -m benchmarks.replay --source <capture dir>` replays the session through the live pipeline. This turns a live failure into a repeatable benchmark instead of a one-off observation.

## 7. Limitations

1. **Image turns have a wider tail in the scripted benchmark.** Image-attached turns reach 318 ms P50 (vs 282 ms for no-image turns) with 54.5% under 500 ms and 741 ms P90. Keyframe encoding and image-token prefill remain the cost of visual grounding when an unprimed frame arrives; gating and early partial-ASR priming keep that cost off static and visually cued turns.
2. **Monologue tails are real.** Continuous speech can defer the end-of-turn decision for seconds. The P95 of the two continuous replays is 1.5–1.8 s. A forced commit at 32 s of uninterrupted speech is deliberate: the agent answers a monologue even though no pause decided the turn, and the 2–3 s fragment after that reply can look like an early commit in polite replay. One genuine early commit occurred in ~53 replay turns.
3. **The WER reference is partly machine-generated.** Three of the four clips have auto-generated captions rather than a human transcript, so their WER compares two ASR systems. Only one clip has manual subtitles.
4. **Reply openers constrain style.** The first clause is a short acknowledgement, which buys the cached first audio byte and hides model startup, but the model cannot open with arbitrary phrasing. TTFAB also measures the opener, not the model's first clause; both are reported so the distinction is explicit.
5. **The laptop CPU is part of the system.** Non-spinning ONNX pools were necessary to stop the 10-core CPU from oversubscribing; reruns on a different CPU will move the numbers, especially face landmarks and the vision worker.
6. **The local model is 2B parameters.** It is fast and fully local, but less capable on complex reasoning than a larger model. The pipeline is built to hide model latency, not to compensate for model quality.
7. **TTFAB is server-side.** The measurement stops at the first byte leaving the server. Network transit and the client's playback pre-buffer add to the user-perceived delay and are not included.
8. **Replay is recorded speech, not a live person.** The polite mode pauses the source while the agent speaks and resumes 300 ms later, which models a cooperative user. Overlapping speech is supported but not part of the reported replay numbers.
9. **The barge-in metric has a defined start point.** The 0.2 ms component cutoff excludes the onset qualification; the live HUD figure (69.8 ms P50 / 115.8 ms P95) includes it but comes from 7 interruptions in one session. The speaker-echo results are from the offline benchmark; a soft-spoken user with loud speakers (−6 dB) is detected later (P90 534–780 ms).
10. **Background load adds variance.** Measurements ran under normal desktop background load rather than an isolated benchmark boot, so a dedicated machine would likely show lower tails.
11. **Presence is rule-based.** Leave/return, sustained look-away, and multi-face events come from debounced face count and pose, not from visual face-identity recognition (audio speaker continuity handles voice identity separately).

## 8. Reproduction

```bat
:: Environment, models and GPU check
setup.bat

:: Run the app
startup.bat
:: open http://127.0.0.1:8000, wait for warmup, Connect
:: Settings → Input source → Video file feeds a local clip instead of webcam + mic

:: Tests
.venv\Scripts\python.exe -m pytest tests -q

:: Component benchmarks
.venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full

:: Scripted end-to-end TTFAB, 5 rounds = 40 turns per run
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5 --no-video
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5

:: Real-speech replay (video file or captured session)
.venv\Scripts\python.exe -m benchmarks.replay --source <video file> --max-seconds 240
.venv\Scripts\python.exe -m benchmarks.replay --source <capture directory>

:: WER and engine isolation
.venv\Scripts\python.exe -m benchmarks.asr_wer
.venv\Scripts\python.exe -m benchmarks.llm_latency

:: Rebuild this report as a PDF from the result JSON
.venv\Scripts\python.exe reports\build_report.py
```

Outputs:

- `benchmarks/results/benchmark_summary.json` and `benchmark_report.md`
- `benchmarks/results/e2e_ttfab_audio_only.json` and `benchmarks/results/e2e_ttfab.json`
- `benchmarks/results/replay_final_<video>.json` and `benchmarks/results/asr_wer_after.json`
- `REPORT.pdf` at the repository root

The E2E harness prints per-turn latency, stage timings, the speculative flag and the exclusion log. Both JSON files contain the full turn log, including `image_attached`, `ttfab_ms`, `eou_ms`, `vlm_ttft_ms` and `tts_ttfa_ms`, so every distribution in this report can be recomputed from them. The replay JSON files contain the same fields per turn plus `source_pause_ms`, `transcript_complete` and the false-endpoint flag. `pytest tests -q` passes 61 tests.

## 9. Implementation map

| Concern | Where it lives |
| :--- | :--- |
| Transport, prewarm, session lifecycle | `backend/main.py`, `backend/core/session.py` |
| VAD, ASR, end-of-turn, speaker continuity | `backend/audio/` |
| Keyframe filter, MobileCLIP gate, face cues | `backend/vision/` |
| Presence debounce and proactive check-ins | `backend/core/presence.py` |
| Session capture for replay | `backend/core/capture.py` |
| Two-stage barge-in and epoch cancellation | `backend/barge_in/controller.py`, `backend/core/events.py`, `backend/core/bus.py` |
| Reply engine, opener pre-roll, image gating, clause-to-TTS pipeline | `backend/inference/lfm3_vl.py`, `backend/inference/base.py` |
| llama-server lifecycle, watchdog and recovery | `backend/inference/llama_server.py`, `backend/inference/lfm3_vl.py` |
| Context budget, openers, cache-stable messages | `backend/core/context.py` |
| Benchmarks: scripted, replay, WER, engine, camera lag | `benchmarks/e2e_ttfab.py`, `benchmarks/replay.py`, `benchmarks/asr_wer.py`, `benchmarks/llm_latency.py`, `benchmarks/vision_lag.py` |
| PDF report generator | `reports/build_report.py` |
