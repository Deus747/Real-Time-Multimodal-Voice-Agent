# Submission Demo Video Playbook (3-Minute Storyboard)

This guide walks through recording a crisp, publication-grade **3-minute submission demo video** directly inside the browser using the project's built-in **WebM Demo Recorder** (`frontend/recorder.js`)—no OBS or third-party audio routing required.

---

## Pre-Flight Checklist (2 Minutes Before Recording)

1. **Audio Setup:** Use headphones if you want to showcase `Fast` barge-in (`64 ms`), or standard speakers with `Balanced` (`128 ms` + `250 ms` AEC grace period) to prove echo resistance.
2. **GPU & Models Ready:** Verify your RTX 5060 Ti eGPU is connected and `models/` is populated:
   ```powershell
   .venv\Scripts\python.exe scripts\check_gpu.py
   ```
3. **Optional DeepSeek V4.1 Key (for Scene 5):** Ensure `DEEPSEEK_API_KEY` is set in your local `.env` (copied from `.env.example`, never shown on camera!) or ready to paste into the masked password field in the **Cloud API** drawer.
4. **Choose Recorder Mode:**
   - **Studio Composite (Recommended for Scenes 1–4):** Renders a clean `1280×720 @ 30 fps` broadcast frame combining your mirrored webcam + Sci-Fi HUD Face Tracker (left), the 60 FPS Male Technical Interviewer 2D Avatar (right), live header pills (Engine, TTFAB, State, `REC` timer), footer AV-VAD/gaze/mouth/speaker/barge-in telemetry, and rolling subtitles—with both your mic and Alex's voice mixed automatically.
   - **Full Tab Mode (Recommended for Scene 5 or showing full Telemetry Waterfall & Keyframe Strip):** Captures the entire browser tab via `getDisplayMedia` while mixing mic + agent playback audio.

---

## 3-Minute Demo Storyboard

### Scene 1 (0:00 – 0:30): One-Click Launch, GPU Readiness & 2D Avatar Preview
1. Run `.\run_agent.bat` in PowerShell. Point out:
   - Automatic RTX 5060 Ti `Vulkan0` detection (`llama-server.exe --parallel 2 --reasoning off`) on port `8081`.
   - Automatic FastAPI startup on `http://127.0.0.1:8000` with `LFM3-Omni-2B` (`lfm3_omni`) pre-selected.
2. In the browser top bar, select **Studio Composite** (or **Full Tab**) in `#rec-mode-select` and click **Record Demo** (`#btn-record`). Confirm the pulsing red **`REC 00:00`** badge appears.
3. Click **Test Avatar** (`#btn-test-avatar`) *before* connecting mic/camera to showcase the 60 FPS pixel-aligned Male Technical Interviewer 2D Avatar (`Alex`) sweeping gaze left/right, blinking, and running spring-damped lip-sync.
4. Click **Connect** (`#btn-connect`) and grant webcam + microphone permissions.

### Scene 2 (0:30 – 1:05): Live Sci-Fi HUD Face Tracker & Dynamic Visual Buffer
1. Face the camera and let the **Sci-Fi HUD Face Tracker** lock on (corner-bracket bounding box, cyan iris crosshairs, nose-tip 3D gaze vector, and pulsing mouth polygon).
2. **Demonstrate real-time face telemetry (~0 visual tokens):**
   - Look **left**, then **right**, then **back at the camera** — point out the 2D Avatar's eyes tracking your gaze and the `Gaze` badge updating in real time.
   - Hold still for 3–4 seconds — point out the **Visual Keyframe Buffer** showing **85–99% frame drop & visual token savings** while your static scene stays cached.
   - Hold up an everyday object (e.g., a coffee mug, phone, or notebook) — watch a single new salient keyframe immediately enter the ring buffer (`100%` scene-change recall) and trigger the async background visual cache.

### Scene 3 (1:05 – 1:50): Multi-Turn Live Visual-Verbal Technical Interview (`< 500 ms` TTFAB)
1. Speak naturally to `Alex` (e.g., *"Hi Alex, I'm ready for the systems interview. By the way, what am I holding right now?"*):
   - Watch **Zipformer-20M Streaming ASR** display real-time partial transcripts as you speak.
   - Watch **ERes2NetV2** enroll your voiceprint (`enrolling` → `same_speaker` with cosine `> 0.80`).
   - Close your mouth at the end of the sentence — **Smart Turn v3 + AV-EOU** commits cleanly and `LFM3-Omni-2B` replies in **< 500 ms TTFAB** with synchronized lip-sync on the Male Technical Interviewer Avatar.
2. Answer Alex's follow-up technical question for a second turn, highlighting the live **Latency Waterfall** (`VAD`, `EOU`, `VLM TTFT`, `TTS TTFA`, `TTFAB < 500 ms`).

### Scene 4 (1:50 – 2:25): Live Mid-Speech Barge-In & False-Trigger Rejection
1. **Closed-Mouth False-Barge-In Rejection (Tri-Modal AV-VAD):**
   - Ask Alex a question that produces a 2-sentence answer (e.g., *"Explain how WebRTC handles jitter buffers and packet loss."*).
   - While Alex is speaking, keep your **mouth visibly closed** and tap the desk or play a brief background sound. Point out that Alex **does not stop** and the **Suppressed** false-barge-in counter increments.
2. **Genuine Mid-Speech Barge-In (`< 150 ms` Cutoff + Exact `played_ms` Truncation):**
   - Immediately speak over Alex mid-sentence with your mouth open (e.g., *"Wait—actually let's switch topics to KV-cache optimization!"*).
   - Highlight four simultaneous reactions:
     1. Alex's audio ramps down smoothly in **`2.5 ms`** (no click/pop) and his avatar mouth snaps closed with a reactive blink.
     2. Server cutoff registers **`< 1 ms`** (`< 130 ms` total acoustic onset) and the **Epoch** badge increments.
     3. The interrupted assistant bubble in the transcript is truncated strictly to the words you actually heard + **`[interrupted by user]`**.
     4. Alex immediately responds to your new topic (`KV-cache optimization`) without hallucinating unheard tail sentences.
   - *(Optional)* Briefly show the **Barge-In Sensitivity** dropdown (`Strict` / `Balanced` / `Fast`) switching live.

### Scene 5 (2:25 – 3:00): Live Cloud API Switch (DeepSeek V4.1) & Automated Proof
1. Click **Cloud API** in the top bar (keep the API key input masked!), show the `deepseek-flash` preset and `reasoning_effort` selector (`none` / `minimal` / `low` / `high`), and click **Save & Use Cloud API** (or select `Cloud API` in `#engine-select`).
2. Speak one concise technical follow-up question to demonstrate live **DeepSeek V4.1** streaming via `StreamingThinkFilter` (zero spoken `<think>` traces) + Male Piper Ryan INT8 TTS.
3. Click **Stop Recording** (`#btn-record`). Your browser automatically downloads:
   ```text
   multimodal_voice_agent_demo_<YYYYMMDD_HHMMSS>.webm
   ```
4. *(Optional CLI Closing Shot — 10 s)* Show the verification commands and results in a terminal:
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/ -v
   .venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full --runs 10
   .venv\Scripts\python.exe scripts\test_live_video_e2e.py
   ```

---

## Post-Recording Verification Checklist

- [ ] Play back the downloaded `.webm` file and verify **both** your microphone voice and Alex's synthesized voice are clearly audible and lip-synced.
- [ ] Confirm **no `.env` file contents or raw API keys** appeared on screen at any point.
- [ ] Verify the video clearly shows: (1) `< 500 ms` TTFAB telemetry, (2) visual keyframe drop / token savings %, (3) live gaze/mouth HUD tracking, (4) mid-speech barge-in + `[interrupted by user]` transcript truncation, and (5) live engine switching.
- [ ] Optional MP4 conversion for upload portals that require `.mp4`:
  ```powershell
  ffmpeg -i multimodal_voice_agent_demo_*.webm -c:v libx264 -preset fast -crf 20 -c:a aac -b:a 160k demo_submission.mp4
  ```
