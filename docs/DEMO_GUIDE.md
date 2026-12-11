# Submission Demo Video Playbook (3-Minute Storyboard)

This guide walks through recording a crisp, publication-grade **3-minute submission demo video** directly inside the browser using the project's built-in **WebM Demo Recorder** (`frontend/recorder.js`)—no OBS or external audio routing required.

---

## Pre-Flight Checklist (2 Minutes Before Recording)

1. **API Key & Hardware Ready:**
   - Ensure `DEEPSEEK_API_KEY` is configured in your local `.env` (copied from `.env.example`, **never shown on screen!**).
   - Verify your RTX 5060 Ti GPU (`CUDAExecutionProvider` for Kokoro `am_michael`) and `10/10` local models:
     ```powershell
     .venv\Scripts\python.exe scripts\check_gpu.py
     .venv\Scripts\python.exe scripts\download_models.py --verify-only --tier edge
     ```
2. **Audio Setup (Headphones vs. Laptop Speakers):**
   - **Headphones:** Leave **Speaker-Safe** OFF and use `Balanced` (`128 ms`) or `Fast` (`64 ms`) barge-in for razor-sharp interruptions.
   - **Laptop Speakers (No Headphones):** Check **Speaker-Safe** (`#speaker-safe-toggle`) next to the Barge-In preset to prevent speaker echo from self-interrupting Alex.
3. **Choose Recorder Mode (`#rec-mode-select`):**
   - **Studio Composite (Recommended for Scenes 1–4):** Renders a clean `1280×720 @ 30 fps` broadcast frame combining your mirrored webcam + Sci-Fi HUD Face Tracker (left), the 60 FPS Male Technical Interviewer 2D Avatar (right), live header pills (Engine, TTFAB, State, `REC` timer), footer AV-VAD/gaze/mouth/speaker/barge-in telemetry, and rolling subtitles—with both your mic and Alex's voice mixed automatically.
   - **Full Tab Mode (Recommended for Scene 5 or showing the Latency Waterfall, Mic Meter & Keyframe Strip):** Captures the entire browser tab via `getDisplayMedia` while mixing mic + agent playback audio.

---

## 3-Minute Demo Storyboard

### Scene 1 (0:00 – 0:30): 2-Second Single-Process Launch, `DeepSeek V4.1 Ready ✓` & 2D Avatar Preview
1. Run `.\run_agent.bat` in PowerShell. Point out:
   - Single-process startup (`uvicorn backend.main:app` on port `8000`) boots in **~2 seconds** with zero separate LLM server processes.
   - Browser auto-opens to `http://127.0.0.1:8000` with **`DeepSeek V4.1 Multimodal (Flash)`** selected and the green **`DeepSeek V4.1 Ready ✓`** header badge active.
2. Select **Studio Composite** (or **Full Tab**) in `#rec-mode-select` and click **Record Demo** (`#btn-record`). Confirm the pulsing red **`REC 00:00`** badge appears.
3. Click **Test Avatar** (`#btn-test-avatar`) *before* connecting mic/camera to showcase **Alex**'s 60 FPS feathered-mask eye gaze, blinking, and RMS lip-sync.
4. Confirm **Auto-Greet** (`#auto-greet-toggle`) is checked, click **Connect** (`#btn-connect`), and grant webcam + microphone permissions.

### Scene 2 (0:30 – 1:05): Opening Interview Greeting, Live Mic Meter & Face/Vision Perception
1. Upon connect (or clicking **Start Interview** `#btn-start-interview`), Alex immediately greets you in the natural GPU-accelerated **Kokoro `am_michael`** male voice:
   > *"Hi there! I'm Alex, thanks for joining me today. To kick things off, could you introduce yourself and tell me a bit about what you've been working on lately?"*
2. Point out the **Live Mic Level Meter (`#mic-meter`)** reacting cleanly under the webcam and the **Sci-Fi HUD Face Tracker** locking onto your face (corner-bracket `bbox`, cyan iris crosshairs, nose-tip 3D gaze vector, pulsing mouth polygon).
3. **Demonstrate real-time visual efficiency:**
   - Look **left**, then **right**, then **back at the camera** — Alex's 2D Avatar eyes track your gaze while MediaPipe supplies face telemetry at **~0 visual tokens**.
   - Hold still for 3 seconds — point out **88–99% visual token savings** in the Keyframe Buffer (static turns send **0 image bytes** to DeepSeek V4.1!).
   - Hold up an everyday object (e.g., a mug, phone, or notebook) — watch a single salient keyframe immediately enter the ring buffer (`100%` scene-change recall, setting `visual_changed=True` for the next turn).

### Scene 3 (1:05 – 1:55): Natural 4-Stage Multimodal Technical Interview
1. **Stage 1 (Self-Introduction + Visual Awareness):** Introduce yourself naturally and mention a recent project (and optionally ask *"By the way, what am I holding right now?"*):
   - Watch **Zipformer (`2023-06-26`)** stream live partial captions as you speak (with zero clipped opening syllables thanks to the `256 ms` pre-roll buffer).
   - Watch **ERes2NetV2** enroll your voiceprint (`enrolling` → `same_speaker`, cosine `> 0.85`).
   - Pause naturally at the end of your sentence — **Smart Turn v3** + **NVIDIA Parakeet TDT 0.6B v3** finalize clean punctuated English, and **DeepSeek V4.1 (`deepseek-flash`, `none`)** replies with CUDA Kokoro `am_michael` lip-sync in **~715–860 ms** steady TTFAB!
2. **Stage 2 → Stage 3 (Project Follow-Up & System Design):** Answer Alex's follow-up question and let him pivot naturally into a focused technical/system-design question, highlighting the live **Latency Waterfall** and zero-image speedup on static turns.

### Scene 4 (1:55 – 2:30): Live Mid-Speech Barge-In & Closed-Mouth Rejection
1. **Closed-Mouth False-Barge-In Rejection (Tri-Modal AV-VAD):**
   - While Alex is answering a technical question, keep your **mouth visibly closed** and tap the desk or make a brief background noise. Point out that Alex **keeps speaking uninterrupted** and the **Suppressed** counter increments.
2. **Genuine Mid-Speech Barge-In (`< 150 ms` Cutoff + Exact `played_ms` Truncation):**
   - Immediately speak over Alex mid-sentence with your mouth open (e.g., *"Hold on Alex—let's pivot to latency optimization and WebRTC jitter buffers!"*).
   - Highlight four simultaneous reactions:
     1. Alex's audio ramps down smoothly in **`2.5 ms`** (no click/pop) and his avatar mouth snaps closed with a reactive blink.
     2. Server cutoff registers **`< 1 ms`** (`0.53–0.73 ms` measured) and the **Epoch** badge increments.
     3. The interrupted assistant turn in the transcript is truncated strictly to the words you actually heard + **`[interrupted by user]`**.
     4. Alex acknowledges gracefully and pivots immediately to WebRTC jitter buffers without repeating unheard tail sentences.
   - Briefly show toggling **Barge-In Sensitivity** (`Strict` / `Balanced` / `Fast`) and **Speaker-Safe Mode** live.

### Scene 5 (2:30 – 3:00): Live Settings Hot-Switch, Offline Simulation & Automated Proof
1. Click **Cloud API** (`#btn-cloud-drawer`, keeping the API key field masked!) to show:
   - `deepseek-flash` + `reasoning_effort` selector (`none` / `minimal` / `low` / `high`) + `vision_enabled` toggle.
   - Live Male Voice toggle between **`Kokoro — am_michael (Natural GPU)`** and **`Piper — Ryan (CPU Fast)`**.
2. Switch `#engine-select` briefly to **Offline Simulation** (`simulation`) and send one quick text/voice turn to prove **~122 ms** local zero-network fallback works seamlessly.
3. Click **Stop Recording** (`#btn-record`). Your browser automatically downloads:
   ```text
   multimodal_voice_agent_demo_<YYYYMMDD_HHMMSS>.webm
   ```
4. *(Optional 10-second CLI Closing Shot)* Display the verified test and benchmark commands:
   ```powershell
   .venv\Scripts\python.exe -m pytest tests/ -v
   .venv\Scripts\python.exe -m benchmarks.run_benchmarks --mode full --runs 5
   .venv\Scripts\python.exe scripts\test_live_video_e2e.py
   ```

---

## Post-Recording Verification Checklist

- [ ] Play back the downloaded `.webm` file and confirm **both** your microphone voice and Alex's `am_michael` voice are clearly audible and lip-synced.
- [ ] Confirm **no `.env` file contents or raw API keys** appeared anywhere on screen.
- [ ] Verify the recording clearly demonstrates: (1) `Start Interview` 4-stage flow, (2) punctuated Parakeet TDT v3 transcript + live Zipformer partials, (3) Smart Visual Token Gating & `88–99%` visual token savings, (4) live gaze/mouth Sci-Fi HUD tracking, and (5) mid-speech barge-in + `[interrupted by user]` truncation.
- [ ] Optional MP4 conversion for upload portals requiring `.mp4`:
  ```powershell
  ffmpeg -i multimodal_voice_agent_demo_*.webm -c:v libx264 -preset fast -crf 20 -c:a aac -b:a 160k demo_submission.mp4
  ```
