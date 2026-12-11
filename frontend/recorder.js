/**
 * Built-In Demo Video + Audio Recorder (Studio Composite 1280x720 + Full Tab Mode).
 * Mixes both User Microphone Audio and Agent Spoken Playback Audio via Web Audio
 * MediaStreamAudioDestinationNode, and works gracefully even during Test Avatar
 * before mic/camera connect.
 */
(() => {
  "use strict";

  const btnRecord = document.getElementById("btn-record");
  const recModeSelect = document.getElementById("rec-mode-select");
  const recBadge = document.getElementById("rec-badge");
  const recToast = document.getElementById("rec-toast");
  if (!btnRecord || !recModeSelect || !recBadge) return;

  const COMP_W = 1280;
  const COMP_H = 720;
  const COMP_FPS = 30;

  let recording = false;
  let mediaRecorder = null;
  let recordedChunks = [];
  let recordStartMs = 0;
  let timerInterval = null;
  let compositeRafId = null;
  let compositeCanvas = null;
  let compositeCtx = null;
  let compositeStream = null;
  let displayStream = null;
  let mixCtx = null;
  let mixDest = null;
  let connectedMicRef = null;
  let connectedPlaybackRef = null;
  let toastTimer = null;

  function formatDuration(ms) {
    const totalSec = Math.max(0, Math.floor(ms / 1000));
    const mm = String(Math.floor(totalSec / 60)).padStart(2, "0");
    const ss = String(totalSec % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function showToast(text) {
    if (!recToast) return;
    recToast.textContent = text;
    recToast.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      recToast.classList.add("hidden");
      toastTimer = null;
    }, 6500);
  }

  function pickMimeType() {
    const candidates = [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp8,opus",
      "video/webm",
    ];
    if (typeof MediaRecorder === "undefined" || typeof MediaRecorder.isTypeSupported !== "function") {
      return "";
    }
    return candidates.find((c) => MediaRecorder.isTypeSupported(c)) || "";
  }

  function getBridgeSnapshot() {
    if (window.AgentRecorderBridge && typeof window.AgentRecorderBridge.getSnapshot === "function") {
      return window.AgentRecorderBridge.getSnapshot();
    }
    return {
      connected: false,
      engine: (document.getElementById("engine-select") || {}).value || "simulation",
      bargeInMode: (document.getElementById("barge-in-select") || {}).value || "balanced",
      activeEpoch: 0,
      agentState: "IDLE",
      agentRms: 0,
      faceState: null,
      micStream: null,
      playbackMixStream: null,
    };
  }

  function ensureMixedAudioDestination() {
    if (!mixCtx) {
      mixCtx = new AudioContext();
      mixDest = mixCtx.createMediaStreamDestination();
      // Keep audio track alive cleanly even during Test Avatar before mic/playback connects
      const osc = mixCtx.createOscillator();
      const silentGain = mixCtx.createGain();
      silentGain.gain.value = 0;
      osc.connect(silentGain);
      silentGain.connect(mixDest);
      osc.start();
    }
    if (mixCtx.state === "suspended") {
      mixCtx.resume().catch(() => {});
    }
    syncMixedAudioSources();
    return mixDest.stream;
  }

  function syncMixedAudioSources() {
    if (!mixCtx || !mixDest) return;
    const snap = getBridgeSnapshot();

    if (snap.micStream && snap.micStream !== connectedMicRef) {
      const audioTracks = snap.micStream.getAudioTracks();
      if (audioTracks.length > 0) {
        try {
          const micAudioOnly = new MediaStream(audioTracks);
          const micNode = mixCtx.createMediaStreamSource(micAudioOnly);
          micNode.connect(mixDest);
          connectedMicRef = snap.micStream;
        } catch (_) {}
      }
    } else if (!snap.micStream) {
      connectedMicRef = null;
    }

    if (snap.playbackMixStream && snap.playbackMixStream !== connectedPlaybackRef) {
      const pbTracks = snap.playbackMixStream.getAudioTracks();
      if (pbTracks.length > 0) {
        try {
          const pbNode = mixCtx.createMediaStreamSource(snap.playbackMixStream);
          pbNode.connect(mixDest);
          connectedPlaybackRef = snap.playbackMixStream;
        } catch (_) {}
      }
    } else if (!snap.playbackMixStream) {
      connectedPlaybackRef = null;
    }
  }

  function readLatestSubtitle() {
    const logEl = document.getElementById("transcript-log");
    if (!logEl || !logEl.lastElementChild) {
      return "Ready — click Connect or Test Avatar to demonstrate multimodal voice & vision.";
    }
    const items = logEl.children;
    const recent = [];
    const start = Math.max(0, items.length - 2);
    for (let i = start; i < items.length; i++) {
      const txt = (items[i].textContent || "").replace(/\s+/g, " ").trim();
      if (txt) recent.push(txt);
    }
    const joined = recent.join("   |   ");
    return joined.length > 138 ? `${joined.slice(0, 135)}...` : joined;
  }

  function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r);
    ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r);
    ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  }

  function renderCompositeFrame() {
    if (!recording || !compositeCtx) return;
    syncMixedAudioSources();

    const ctx = compositeCtx;
    const snap = getBridgeSnapshot();
    const webcamVideo = document.getElementById("webcam-video");
    const faceOverlay = document.getElementById("face-overlay");
    const avatarCanvas = document.getElementById("avatar-canvas");

    // 1) Background
    const bgGrad = ctx.createLinearGradient(0, 0, COMP_W, COMP_H);
    bgGrad.addColorStop(0, "#080c14");
    bgGrad.addColorStop(1, "#0f172a");
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, COMP_W, COMP_H);

    // 2) Header strip (y=0..64)
    ctx.fillStyle = "rgba(15, 22, 36, 0.94)";
    ctx.fillRect(0, 0, COMP_W, 60);
    ctx.strokeStyle = "#1e2d48";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, 60);
    ctx.lineTo(COMP_W, 60);
    ctx.stroke();

    ctx.fillStyle = "#e6eefc";
    ctx.font = "700 20px Inter, Segoe UI, sans-serif";
    ctx.fillText("AURA-RT // AI Technical Interviewer", 24, 37);

    const ttfabText = (document.getElementById("val-ttfab") || {}).textContent || "-- ms";
    const engineLabel = String(snap.engine || "simulation").toUpperCase();
    const agentState = String(snap.agentState || "IDLE");
    const elapsedStr = formatDuration(performance.now() - recordStartMs);

    ctx.font = "600 13px Consolas, monospace";
    const pills = [
      { text: `ENGINE: ${engineLabel}`, fg: "#38bdf8", bg: "rgba(56,189,248,0.14)" },
      { text: `TTFAB: ${ttfabText}`, fg: "#4ade80", bg: "rgba(34,197,94,0.14)" },
      { text: `STATE: ${agentState}`, fg: "#e6eefc", bg: "rgba(129,140,248,0.18)" },
      { text: `● REC ${elapsedStr}`, fg: "#f87171", bg: "rgba(239,68,68,0.20)" },
    ];
    let px = COMP_W - 24;
    for (let i = pills.length - 1; i >= 0; i--) {
      const p = pills[i];
      const tw = ctx.measureText(p.text).width + 20;
      px -= tw;
      ctx.fillStyle = p.bg;
      drawRoundedRect(ctx, px, 16, tw, 28, 14);
      ctx.fill();
      ctx.fillStyle = p.fg;
      ctx.fillText(p.text, px + 10, 35);
      px -= 10;
    }

    // 3) Left panel: Webcam (mirrored) + Face Tracker overlay
    const lx = 24;
    const ly = 78;
    const lw = 604;
    const lh = 492;
    ctx.save();
    drawRoundedRect(ctx, lx, ly, lw, lh, 14);
    ctx.clip();
    ctx.fillStyle = "#05080e";
    ctx.fillRect(lx, ly, lw, lh);

    if (webcamVideo && webcamVideo.readyState >= 2 && webcamVideo.videoWidth > 0) {
      // Preserve aspect-ratio cover & mirror horizontally like CSS scaleX(-1)
      const scale = Math.max(lw / webcamVideo.videoWidth, lh / webcamVideo.videoHeight);
      const dw = webcamVideo.videoWidth * scale;
      const dh = webcamVideo.videoHeight * scale;
      const dx = lx + (lw - dw) * 0.5;
      const dy = ly + (lh - dh) * 0.5;
      ctx.save();
      ctx.translate(lx + lw, 0);
      ctx.scale(-1, 1);
      ctx.drawImage(webcamVideo, lx + lw - (dx + dw), dy, dw, dh);
      ctx.restore();
    } else {
      ctx.fillStyle = "#151f33";
      ctx.font = "600 16px Consolas, monospace";
      ctx.fillText("USER CAMERA STANDBY", lx + lw / 2 - 96, ly + lh / 2 - 6);
      ctx.fillStyle = "#8b9bb8";
      ctx.font = "13px Inter, Segoe UI, sans-serif";
      ctx.fillText("Connect mic/camera or record Test Avatar directly", lx + lw / 2 - 148, ly + lh / 2 + 20);
    }

    if (faceOverlay && faceOverlay.width > 0 && faceOverlay.height > 0) {
      ctx.drawImage(faceOverlay, lx, ly, lw, lh);
    }
    ctx.restore();

    ctx.strokeStyle = "#1e2d48";
    ctx.lineWidth = 1.5;
    drawRoundedRect(ctx, lx, ly, lw, lh, 14);
    ctx.stroke();

    // 4) Right panel: 2D Interactive Avatar
    const rx = 652;
    const ry = 78;
    const rw = 604;
    const rh = 492;
    ctx.save();
    drawRoundedRect(ctx, rx, ry, rw, rh, 14);
    ctx.clip();
    const avBg = ctx.createRadialGradient(rx + rw / 2, ry + rh / 2, 20, rx + rw / 2, ry + rh / 2, rw * 0.6);
    avBg.addColorStop(0, "#132038");
    avBg.addColorStop(1, "#070b12");
    ctx.fillStyle = avBg;
    ctx.fillRect(rx, ry, rw, rh);

    if (avatarCanvas && avatarCanvas.width > 0 && avatarCanvas.height > 0) {
      const size = Math.min(rw - 44, rh - 44);
      const ax = rx + (rw - size) * 0.5;
      const ay = ry + (rh - size) * 0.5;
      ctx.drawImage(avatarCanvas, ax, ay, size, size);
    }
    ctx.restore();

    ctx.strokeStyle = "#1e2d48";
    ctx.lineWidth = 1.5;
    drawRoundedRect(ctx, rx, ry, rw, rh, 14);
    ctx.stroke();

    // 5) Footer HUD strip + Live Rolling Subtitle (y=586..704)
    const fx = 24;
    const fy = 586;
    const fw = COMP_W - 48;
    const fh = 116;
    ctx.fillStyle = "rgba(15, 22, 36, 0.94)";
    drawRoundedRect(ctx, fx, fy, fw, fh, 12);
    ctx.fill();
    ctx.strokeStyle = "#1e2d48";
    ctx.stroke();

    const vadText = ((document.getElementById("vad-state-pill") || {}).textContent || "IDLE").trim();
    const gazeText = ((document.getElementById("gaze-badge") || {}).textContent || "Gaze: --").trim();
    const mouthText = ((document.getElementById("mouth-badge") || {}).textContent || "Mouth: --").trim();
    const spkText = ((document.getElementById("speaker-badge") || {}).textContent || "Speaker: --").trim();
    const supText = ((document.getElementById("kpi-suppressed") || {}).textContent || "0").trim();
    const cutText = ((document.getElementById("kpi-last-cutoff") || {}).textContent || "-- ms").trim();

    ctx.fillStyle = "#38bdf8";
    ctx.font = "600 13px Consolas, monospace";
    ctx.fillText(
      `VAD: ${vadText}  |  ${gazeText}  |  ${mouthText}  |  ${spkText}  |  Barge-In Cutoff: ${cutText} (Suppressed: ${supText})`,
      fx + 16,
      fy + 28
    );

    ctx.strokeStyle = "#1e2d48";
    ctx.beginPath();
    ctx.moveTo(fx + 16, fy + 42);
    ctx.lineTo(fx + fw - 16, fy + 42);
    ctx.stroke();

    ctx.fillStyle = "#e6eefc";
    ctx.font = "600 17px Inter, Segoe UI, sans-serif";
    ctx.fillText(readLatestSubtitle(), fx + 16, fy + 76);

    ctx.fillStyle = "#8b9bb8";
    ctx.font = "12px Consolas, monospace";
    ctx.fillText(
      `Epoch: ${snap.activeEpoch}  |  Barge-In Mode: ${String(snap.bargeInMode || "balanced").toUpperCase()}  |  Agent RMS: ${Number(snap.agentRms || 0).toFixed(2)}`,
      fx + 16,
      fy + 101
    );

    compositeRafId = requestAnimationFrame(renderCompositeFrame);
  }

  function updateRecordingUI(isRecording) {
    recording = isRecording;
    btnRecord.textContent = isRecording ? "Stop Recording" : "Record Demo";
    btnRecord.classList.toggle("btn-rec-active", isRecording);
    recModeSelect.disabled = isRecording;
    recBadge.classList.toggle("hidden", !isRecording);
    if (!isRecording) {
      recBadge.textContent = "● REC 00:00";
    }
  }

  function cleanupResources() {
    if (timerInterval) {
      clearInterval(timerInterval);
      timerInterval = null;
    }
    if (compositeRafId) {
      cancelAnimationFrame(compositeRafId);
      compositeRafId = null;
    }
    if (compositeStream) {
      compositeStream.getTracks().forEach((t) => t.stop());
      compositeStream = null;
    }
    if (displayStream) {
      displayStream.getTracks().forEach((t) => t.stop());
      displayStream = null;
    }
    if (mixCtx) {
      mixCtx.close().catch(() => {});
      mixCtx = null;
    }
    mixDest = null;
    connectedMicRef = null;
    connectedPlaybackRef = null;
    compositeCtx = null;
    compositeCanvas = null;
  }

  function downloadRecording(blob, durationMs) {
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    const filename = `multimodal_voice_agent_demo_${stamp}.webm`;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);

    const sizeMb = (blob.size / (1024 * 1024)).toFixed(2);
    showToast(`Saved ${filename} (${sizeMb} MB · ${formatDuration(durationMs)})`);
  }

  async function startRecording() {
    if (recording) return;
    if (typeof MediaRecorder === "undefined") {
      showToast("MediaRecorder is not supported in this browser.");
      return;
    }

    const mode = recModeSelect.value;
    recordedChunks = [];
    recordStartMs = performance.now();
    updateRecordingUI(true);

    try {
      const audioStream = ensureMixedAudioDestination();
      let videoTracks = [];

      if (mode === "tab") {
        displayStream = await navigator.mediaDevices.getDisplayMedia({
          video: { frameRate: COMP_FPS },
          audio: true,
        });
        videoTracks = displayStream.getVideoTracks();
        const tabAudio = displayStream.getAudioTracks();
        if (tabAudio.length > 0 && mixCtx && mixDest) {
          try {
            const tabSrc = mixCtx.createMediaStreamSource(new MediaStream(tabAudio));
            tabSrc.connect(mixDest);
          } catch (_) {}
        }
        if (videoTracks[0]) {
          videoTracks[0].addEventListener("ended", () => {
            if (recording) stopRecording();
          });
        }
      } else {
        compositeCanvas = document.createElement("canvas");
        compositeCanvas.width = COMP_W;
        compositeCanvas.height = COMP_H;
        compositeCtx = compositeCanvas.getContext("2d");
        renderCompositeFrame();
        compositeStream = compositeCanvas.captureStream(COMP_FPS);
        videoTracks = compositeStream.getVideoTracks();
      }

      const finalStream = new MediaStream([
        ...videoTracks,
        ...audioStream.getAudioTracks(),
      ]);

      const mimeType = pickMimeType();
      mediaRecorder = mimeType
        ? new MediaRecorder(finalStream, { mimeType, videoBitsPerSecond: 3_500_000 })
        : new MediaRecorder(finalStream);

      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          recordedChunks.push(ev.data);
        }
      };

      mediaRecorder.onstop = () => {
        const durationMs = performance.now() - recordStartMs;
        const blobType = mimeType || "video/webm";
        const blob = new Blob(recordedChunks, { type: blobType });
        recordedChunks = [];
        mediaRecorder = null;
        cleanupResources();
        updateRecordingUI(false);
        if (blob.size > 0) {
          downloadRecording(blob, durationMs);
        }
      };

      mediaRecorder.start(500);
      timerInterval = setInterval(() => {
        recBadge.textContent = `● REC ${formatDuration(performance.now() - recordStartMs)}`;
      }, 500);
    } catch (err) {
      console.error("Demo recorder error:", err);
      cleanupResources();
      updateRecordingUI(false);
      showToast(`Recording canceled: ${err && err.message ? err.message : "unavailable"}`);
    }
  }

  function stopRecording() {
    if (!recording) return;
    recording = false;
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    } else {
      cleanupResources();
      updateRecordingUI(false);
    }
  }

  btnRecord.addEventListener("click", () => {
    if (recording) stopRecording();
    else startRecording();
  });

  window.addEventListener("beforeunload", () => {
    if (recording) stopRecording();
    else cleanupResources();
  });
})();
