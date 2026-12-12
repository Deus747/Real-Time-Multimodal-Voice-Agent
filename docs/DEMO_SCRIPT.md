# Demo Shooting Script

A 4 minute 30 second screen recording for the voice agent. Times are cumulative; trim the conversation or the benchmark segment to land anywhere between 3 and 5 minutes. The script names HUD panels by function because the frontend layout is being redesigned.

## Pre-recording checklist

- [ ] **Headphones on — strongly recommended for the recording.** The live speaker session without headphones produced 2 false barge-ins from speaker bleed; the echo-adaptive floor now helps, but headphones are the clean setup. Keep Speaker-Safe off so barge-in stays sharp.
- [ ] **Close GPU-heavy applications** (games, other model servers, browser tabs running WebGL). Leave the agent, the terminal and OBS running.
- [ ] **Start the agent before recording:** `startup.bat`, then wait for the "warming up" indicator to clear. Sessions already wait for GPU prewarm server-side, so do not record extra "warmup turns" or hide turns; every turn shown is a warm turn.
- [ ] **Quiet room, door closed, phone silenced.** The VAD is sensitive by design.
- [ ] **OBS:** 1080p, 30 fps, CQP 18–22, 48 kHz audio, microphone track separate from desktop audio if possible.
- [ ] **Browser:** window at 1920×1080, zoom 100%, bookmarks bar hidden, only the agent tab open.
- [ ] **Terminal:** font size 16 or larger, clean scrollback, working directory at the repository root.
- [ ] **Prop ready:** a mug, phone or notebook for the visual question.
- [ ] **Camera framing:** face and hands visible, background static, light in front of you rather than behind.
- [ ] **Test clip:** record 10 seconds, play it back, confirm both your voice and the agent's voice are audible.

## Scene list

| Time | Scene | Purpose |
| :--- | :--- | :--- |
| 0:00–0:20 | Intro and architecture | State the claim and show the pipeline |
| 0:20–0:45 | Cold start and setup | Show that the project runs from two scripts |
| 0:45–2:00 | Natural conversation, 5 turns | Show sub-500 ms TTFAB and live captions |
| 2:00–2:30 | Visual question | Show an image-attached turn |
| 2:30–3:05 | Barge-in | Show cancellation and continuation |
| 3:05–3:30 | Frame filtering | Show drop rate and keyframe strip |
| 3:30–4:15 | Benchmark run and results | Show reproducible measurement |
| 4:15–4:30 | Closing | Restate what is local and where to look |

## Scene 1 — Intro and architecture (0:00–0:20)

**On screen:** the agent UI, camera connected, HUD visible. At 0:08 overlay or cut to a clean version of the architecture diagram from `README.md` (browser → transport → VAD → Smart Turn → Parakeet → LFM3-VL → Kokoro → playback), then back to the UI.

**Presenter (exact):**
> "This is a local, real-time voice agent. Microphone audio and webcam frames arrive over WebRTC or a binary WebSocket. Everything that decides a turn runs on the GPU: Silero VAD, Smart Turn, Parakeet speech recognition, LFM3-VL on llama.cpp, and Kokoro speech synthesis. The reply is generated during the pause before the turn even ends."

**HUD:** idle state, camera preview, face tracking active, no latency numbers yet.

## Scene 2 — Cold start and setup (0:20–0:45)

**On screen:** terminal. Show the two commands, then the server log reaching prewarm completion. Cut to the browser as the warming-up indicator clears. If the models are already provisioned, show the commands and the completed GPU check output rather than re-running the multi-GB download on camera. This can be a short pre-recorded insert; do not restart the agent mid-demo.

```bat
setup.bat
startup.bat
```

**Presenter (exact):**
> "Setup is two scripts. `setup.bat` creates the environment, downloads the models and the CUDA llama.cpp build, and checks the GPU. `startup.bat` launches the server and opens the app. The first start warms the GPU models, the speech-recognition shape buckets, the Kokoro voice shapes and the llama.cpp prompt cache. We wait for warming up to finish, then Connect."

**HUD:** warming-up indicator visible, then cleared. Do not talk over the warmup; cut the waiting time.

## Scene 3 — Natural conversation, five turns (0:45–2:00)

**On screen:** full UI, camera on, conversation panel and latency waterfall visible. After each turn, hold for two seconds so the waterfall is readable. After the fifth turn, open the session stats panel and point at P50, P90, P95 and the sample count.

**Presenter (exact lines to speak, naturally):**
1. "I'm a backend engineer, mostly Python and event-driven services."
2. "My last project was a streaming pipeline handling about ten thousand events per second."
3. "We used Kafka for ingestion and Redis for session state. The hard part was keeping tail latency predictable."
4. "I'd start by sharding by tenant, then add read replicas once the hot keys show up."
5. "Honestly, the biggest lesson was to measure before optimizing."

**Presenter voice-over after turn 3 or 5:**
> "Every turn shows the same waterfall: end-of-turn commit, first LLM clause, first TTS clause, and total time to first audio. The reply was already being generated from sixty-four milliseconds of silence, so the first audio byte waits on the end-of-turn commit, not on the model."

**HUD expected:**
- Live partial captions while speaking; final transcript on pause.
- Speculative badge on each turn.
- EOU commit roughly 220–320 ms, LLM first clause roughly 100–220 ms, TTS first clause near zero because the opener is pre-synthesized, TTFAB typically 250–600 ms.
- Session stats after five turns: n = 5, with P50/P90/P95. A longer live session over 19 turns settles around P50 354 ms, P90 497 ms, P95 515 ms; individual values vary, so do not read five-turn numbers as benchmark numbers.

## Scene 4 — Visual question (2:00–2:30)

**On screen:** pick up the prop and hold it clearly in the camera. Wait for the keyframe strip to gain a thumbnail, then ask the question. Watch the image indicator on the turn.

**Presenter (exact):**
> "What am I holding up to the camera right now?"

**Presenter voice-over after the reply:**
> "This turn attached a keyframe, so it carries image encoding on top of the normal pipeline. In the benchmark, turns that attach an image are a separate series: 574 milliseconds P50, over 13 image turns. Turns that need no new image run at 302 milliseconds P50, and the audio-only run is 336. Each run uses 40 warm turns, and the HUD keeps the text-only and image-attached series separate."

**HUD expected:**
- Keyframe strip gains one thumbnail when the object enters the frame.
- Image-attached indicator on the turn.
- TTFAB higher than the text-only turns, typically 500–750 ms.

## Scene 5 — Barge-in (2:30–3:05)

**On screen:** let the agent start a multi-sentence answer. At about one second in, interrupt while its audio is still playing. Keep your mouth visibly open as you speak. Then let the new answer proceed.

**Presenter (exact interruption):**
> "Hold on, Alex, let's switch to the deployment story instead."

**Presenter voice-over immediately after the interruption:**
> "The barge-in panel shows the server cutoff: the time from the first qualifying onset frame to the epoch bump and cancellation. In the benchmark it is 0.218 milliseconds at P50, 0.412 at P95, 0.493 maximum over ten trials. The full acoustic budget includes four thirty-two millisecond onset frames and a two-and-a-half millisecond client ramp-down, so about 131 milliseconds end to end, inside the 150 millisecond target."

**Presenter voice-over as the new answer starts:**
> "The interrupted reply is truncated to the words that were actually played, so the model continues from the interruption instead of repeating an unheard tail."

**HUD expected:**
- Agent audio ramps down without a click.
- Barge-in panel increments and shows cutoff latency, epoch change and, after about 350 ms, the stage-2 speaker status.
- Conversation panel marks the assistant turn as interrupted.
- Next turn starts from the interrupting sentence.

## Scene 6 — Frame filtering (3:05–3:30)

**On screen:** frame-filter panel with drop rate, token savings, frames received/kept and the keyframe strip. Sit still for three seconds, then move to a new position, then hold up the prop again.

**Presenter (exact):**
> "The vision path only pays for what changes. In the benchmark, sitting still drops about 96.7 percent of frames and saves about 99.2 percent of the estimated visual tokens. Moving through four distinct scenes drops 90 percent and still recalls every scene change. A static turn after the first sends zero image bytes; only a salient keyframe reaches the model."

**HUD expected:**
- Drop percentage climbing while still.
- Keyframe strip unchanged while still, then one new thumbnail per salient change.
- Frames received counter increasing; frames kept increasing slowly.
- No effect on audio latency.

## Scene 7 — Benchmark run and results (3:30–4:15)

**On screen:** terminal, repository root. Run the command, show the harness starting and the per-turn lines, then cut to the results table (open `benchmarks/results/e2e_ttfab.json` or the report).

```bat
.venv\Scripts\python.exe -m benchmarks.e2e_ttfab --rounds 5
```

**Presenter (exact):**
> "The benchmark drives the real session pipeline in process, with real models. Audio is paced in real time, one thirty-two millisecond frame every thirty-two milliseconds, so framing, VAD, end-of-turn, recognition, the LLM and speech synthesis are all included. Speech end is the last ten millisecond window above minus thirty-five dBFS. Five rounds of eight utterances gives 40 warm turns."

**On the results table, read:**
> "Audio only: 336 milliseconds P50 and 536 P90, with 80 percent of turns under 500 milliseconds. With the camera connected, the 27 turns that need no new image run at 302 P50 and 492 P90; the 13 image turns are a separate series at 574 P50. All with-video turns together are 359 P50 and 674 P90. Both runs answered all 40 turns with zero false endpoints. Barge-in cutoff was 0.218 milliseconds P50 over ten trials."

**HUD/terminal expected:** run command prints `[E2E]` per-turn lines with TTFAB, EOU, LLM clause and TTS values; the final line prints P50/P90/P95/max, under-500 percentage and false endpoints. The backend also prints one `[TURN]` line per turn with the full breakdown (TTFAB, EOU, ASR, VLM first clause, TTS, image flag); use that line as the profiling view when narrating a live turn in the terminal.

## Scene 8 — Closing (4:15–4:30)

**On screen:** back to the live UI, camera connected, conversation visible.

**Presenter (exact):**
> "Everything runs on this machine: no API key, no cloud model, no separate model server. The architecture, the measurement method and the reproduction commands are in the repository, and the same benchmark can be rerun with one command."

## Numbers used in this script

| Number | Value | Source |
| :--- | :--- | :--- |
| Audio-only TTFAB | 336.0 ms P50, 535.7 P90, 564.7 P95, 80.0% under 500 ms | `e2e_ttfab_audio_only.json`, n = 40 |
| Video, no image | 301.9 ms P50, 492.4 P90, 537.2 P95, 88.9% under 500 ms | `e2e_ttfab.json`, n = 27 |
| Video, image attached | 574.4 ms P50, 860.3 P90, 880.2 P95, 30.8% under 500 ms | `e2e_ttfab.json`, n = 13 |
| Video, all turns | 359.4 ms P50, 674.0 P90, 789.3 P95, 70.0% under 500 ms | `e2e_ttfab.json`, n = 40 |
| False endpoints | 0 in both runs | both E2E JSON files, 80 turns total |
| Barge-in cutoff | 0.218 ms P50, 0.412 ms P95, 0.493 ms max | `benchmark_summary.json`, n = 10 |
| Acoustic budget | 4 × 32 ms + 0.218 ms + 2.5 ms ≈ 131 ms | arithmetic over config and measured cutoff |
| Live HUD session (real webcam + mic, before the latest fixes) | P50 891.0, P90 1644.9, P95 2398.9; n = 27 | `docs/images/hud_live_camera.png` |
| Static frame drop | 96.67% drop, 99.17% token savings | `benchmark_summary.json`, 30 frames |
| Dynamic frame drop | 90.0% drop, 97.5% token savings, 100% scene recall | `benchmark_summary.json`, 40 frames / 4 scenes |

## Post-recording checks

- [ ] Both voices audible and lip-sync plausible.
- [ ] No personal notifications, API keys or unrelated tabs on screen.
- [ ] Every number spoken matches the table above; no ad-libbed latency claims.
- [ ] The barge-in scene clearly shows the cutoff value and the interrupted turn.
- [ ] The benchmark scene shows the command and the result line, not just a slide.
- [ ] Export at 1080p30; if the video must be MP4:
  ```bash
  ffmpeg -i demo.webm -c:v libx264 -preset fast -crf 20 -c:a aac -b:a 160k demo.mp4
  ```
