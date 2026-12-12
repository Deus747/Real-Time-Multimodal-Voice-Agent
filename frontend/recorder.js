/**
 * Optional demo recorder: captures the console as a 1280x720 composite video
 * plus mixed microphone / agent playback audio, and downloads a WebM.
 */
(() => {
  "use strict";

  const btnRecord = document.getElementById("btn-record");
  const recBadge = document.getElementById("rec-badge");
  const recToast = document.getElementById("rec-toast");
  if (!btnRecord || !recBadge) return;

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
    clearTimeout(toastTimer);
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
    return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
  }

  function getBridgeSnapshot() {
    if (window.AgentRecorderBridge && typeof window.AgentRecorderBridge.getSnapshot === "function") {
      return window.AgentRecorderBridge.getSnapshot();
    }
    return {
      agentState: "IDLE",
      micStream: null,
      playbackMixStream: null,
    };
  }

  function ensureMixedAudioDestination() {
    if (!mixCtx) {
      mixCtx = new AudioContext();
      mixDest = mixCtx.createMediaStreamDestination();
      // Keep a silent track alive so recording works before mic/playback exist.
      const osc = mixCtx.createOscillator();
      const silentGain = mixCtx.createGain();
      silentGain.gain.value = 0;
      osc.connect(silentGain);
      silentGain.connect(mixDest);
      osc.start();
    }
    if (mixCtx.state === "suspended") mixCtx.resume().catch(() => {});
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
          const micNode = mixCtx.createMediaStreamSource(new MediaStream(audioTracks));
          micNode.connect(mixDest);
          connectedMicRef = snap.micStream;
        } catch (_) {}
      }
    } else if (!snap.micStream) {
      connectedMicRef = null;
    }

    if (snap.playbackMixStream && snap.playbackMixStream !== connectedPlaybackRef) {
      if (snap.playbackMixStream.getAudioTracks().length > 0) {
        try {
          const playbackNode = mixCtx.createMediaStreamSource(snap.playbackMixStream);
          playbackNode.connect(mixDest);
          connectedPlaybackRef = snap.playbackMixStream;
        } catch (_) {}
      }
    } else if (!snap.playbackMixStream) {
      connectedPlaybackRef = null;
    }
  }

  function readLatestSubtitle() {
    const logEl = document.getElementById("transcript-log");
    if (!logEl || !logEl.lastElementChild) return "Connect to start a live session.";
    const items = logEl.children;
    const recent = [];
    const start = Math.max(0, items.length - 2);
    for (let i = start; i < items.length; i++) {
      const text = (items[i].textContent || "").replace(/\s+/g, " ").trim();
      if (text) recent.push(text);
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

  function drawBrandMark(ctx, x, y) {
    ctx.fillStyle = "#111114";
    ctx.strokeStyle = "#26262c";
    ctx.lineWidth = 1;
    drawRoundedRect(ctx, x, y, 30, 30, 8);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#7aa2ff";
    const bars = [
      [9, 12, 2, 6],
      [14, 9, 2, 12],
      [19, 11, 2, 8],
    ];
    bars.forEach(([bx, by, bw, bh]) => {
      drawRoundedRect(ctx, x + bx, y + by, bw, bh, 1);
      ctx.fill();
    });
  }

  function drawHeaderPill(ctx, rightX, label, color) {
    ctx.font = "500 11px Consolas, monospace";
    const width = ctx.measureText(label).width + 20;
    const x = rightX - width;
    ctx.fillStyle = "rgba(255,255,255,0.035)";
    ctx.strokeStyle = "#26262c";
    ctx.lineWidth = 1;
    drawRoundedRect(ctx, x, 17, width, 26, 13);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.fillText(label, x + 10, 34);
    return x - 8;
  }

  function renderCompositeFrame() {
    if (!recording || !compositeCtx) return;
    syncMixedAudioSources();

    const ctx = compositeCtx;
    const snap = getBridgeSnapshot();
    const webcamVideo = document.getElementById("webcam-video");
    const faceOverlay = document.getElementById("face-overlay");
    const avatarCanvas = document.getElementById("avatar-canvas");

    ctx.fillStyle = "#070708";
    ctx.fillRect(0, 0, COMP_W, COMP_H);

    // Header
    ctx.fillStyle = "#0c0c0e";
    ctx.fillRect(0, 0, COMP_W, 60);
    ctx.strokeStyle = "#1b1b20";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, 60.5);
    ctx.lineTo(COMP_W, 60.5);
    ctx.stroke();

    drawBrandMark(ctx, 24, 15);
    ctx.fillStyle = "#f0f0f3";
    ctx.font = "600 15px Inter, Segoe UI, system-ui, sans-serif";
    ctx.fillText("Multimodal Voice Agent", 66, 30);
    ctx.fillStyle = "#83838d";
    ctx.font = "11px Inter, Segoe UI, system-ui, sans-serif";
    ctx.fillText("LFM3-VL · Parakeet · Kokoro — on-device GPU", 66, 45);

    const ttfabText = (document.getElementById("val-ttfab") || {}).textContent || "—";
    const agentState = String(snap.agentState || "IDLE").replace(/_/g, " ");
    const elapsed = formatDuration(performance.now() - recordStartMs);

    let px = COMP_W - 24;
    px = drawHeaderPill(ctx, px, `REC ${elapsed}`, "#f87171");
    px = drawHeaderPill(ctx, px, `STATE ${agentState}`, "#b7b7c0");
    drawHeaderPill(ctx, px, `TTFAB ${ttfabText}`, "#7aa2ff");

    // Camera panel
    const lx = 24;
    const ly = 78;
    const lw = 604;
    const lh = 492;
    ctx.save();
    drawRoundedRect(ctx, lx, ly, lw, lh, 12);
    ctx.clip();
    ctx.fillStyle = "#000";
    ctx.fillRect(lx, ly, lw, lh);

    if (webcamVideo && webcamVideo.readyState >= 2 && webcamVideo.videoWidth > 0) {
      // Mirror to match the on-screen preview, preserving aspect-ratio cover.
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
      ctx.fillStyle = "#5c5c66";
      ctx.font = "600 13px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText("CAMERA IDLE", lx + lw / 2, ly + lh / 2 - 6);
      ctx.fillStyle = "#45454e";
      ctx.font = "12px Inter, Segoe UI, system-ui, sans-serif";
      ctx.fillText("Connect to enable vision", lx + lw / 2, ly + lh / 2 + 16);
      ctx.textAlign = "left";
    }

    if (faceOverlay && faceOverlay.width > 0 && faceOverlay.height > 0) {
      ctx.drawImage(faceOverlay, lx, ly, lw, lh);
    }
    ctx.restore();

    ctx.strokeStyle = "#26262c";
    ctx.lineWidth = 1;
    drawRoundedRect(ctx, lx, ly, lw, lh, 12);
    ctx.stroke();

    // Avatar panel
    const rx = 652;
    const ry = 78;
    const rw = 604;
    const rh = 492;
    ctx.save();
    drawRoundedRect(ctx, rx, ry, rw, rh, 12);
    ctx.clip();
    ctx.fillStyle = "#08080a";
    ctx.fillRect(rx, ry, rw, rh);
    if (avatarCanvas && avatarCanvas.width > 0 && avatarCanvas.height > 0) {
      const size = Math.min(rw - 44, rh - 44);
      ctx.drawImage(avatarCanvas, rx + (rw - size) * 0.5, ry + (rh - size) * 0.5, size, size);
    }
    ctx.restore();

    ctx.strokeStyle = "#26262c";
    drawRoundedRect(ctx, rx, ry, rw, rh, 12);
    ctx.stroke();

    // Footer
    const fx = 24;
    const fy = 586;
    const fw = COMP_W - 48;
    const fh = 110;
    ctx.fillStyle = "#0c0c0e";
    ctx.strokeStyle = "#1b1b20";
    drawRoundedRect(ctx, fx, fy, fw, fh, 10);
    ctx.fill();
    ctx.stroke();

    const vadText = ((document.getElementById("vad-state-pill") || {}).textContent || "IDLE").trim();
    const gazeText = ((document.getElementById("gaze-badge") || {}).textContent || "Gaze: —").trim();
    const mouthText = ((document.getElementById("mouth-badge") || {}).textContent || "Mouth: —").trim();
    const speakerText = ((document.getElementById("speaker-badge") || {}).textContent || "Speaker: —").trim();
    const suppressedText = ((document.getElementById("kpi-suppressed") || {}).textContent || "0").trim();
    const cutoffText = ((document.getElementById("kpi-last-cutoff") || {}).textContent || "—").trim();

    ctx.fillStyle = "#83838d";
    ctx.font = "500 11px Consolas, monospace";
    ctx.fillText(
      `VAD ${vadText}   ·   ${gazeText}   ·   ${mouthText}   ·   ${speakerText}   ·   CUTOFF ${cutoffText}   ·   SUPPRESSED ${suppressedText}`,
      fx + 16,
      fy + 26
    );

    ctx.strokeStyle = "#1b1b20";
    ctx.beginPath();
    ctx.moveTo(fx + 16, fy + 38.5);
    ctx.lineTo(fx + fw - 16, fy + 38.5);
    ctx.stroke();

    ctx.fillStyle = "#f0f0f3";
    ctx.font = "500 15px Inter, Segoe UI, system-ui, sans-serif";
    ctx.fillText(readLatestSubtitle(), fx + 16, fy + 70);

    ctx.fillStyle = "#5c5c66";
    ctx.font = "10px Consolas, monospace";
    ctx.fillText("TARGET TTFAB < 500 ms   ·   LOCAL GPU PIPELINE", fx + 16, fy + 94);

    compositeRafId = requestAnimationFrame(renderCompositeFrame);
  }

  function updateRecordingUI(isRecording) {
    recording = isRecording;
    btnRecord.textContent = isRecording ? "Stop" : "Record";
    btnRecord.classList.toggle("is-active", isRecording);
    recBadge.classList.toggle("hidden", !isRecording);
    if (!isRecording) recBadge.textContent = "REC 00:00";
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
      compositeStream.getTracks().forEach((track) => track.stop());
      compositeStream = null;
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

    recordedChunks = [];
    recordStartMs = performance.now();
    updateRecordingUI(true);

    try {
      const audioStream = ensureMixedAudioDestination();

      compositeCanvas = document.createElement("canvas");
      compositeCanvas.width = COMP_W;
      compositeCanvas.height = COMP_H;
      compositeCtx = compositeCanvas.getContext("2d");
      renderCompositeFrame();
      compositeStream = compositeCanvas.captureStream(COMP_FPS);

      const finalStream = new MediaStream([
        ...compositeStream.getVideoTracks(),
        ...audioStream.getAudioTracks(),
      ]);

      const mimeType = pickMimeType();
      mediaRecorder = mimeType
        ? new MediaRecorder(finalStream, { mimeType, videoBitsPerSecond: 3_500_000 })
        : new MediaRecorder(finalStream);

      mediaRecorder.ondataavailable = (event) => {
        if (event.data && event.data.size > 0) recordedChunks.push(event.data);
      };

      mediaRecorder.onstop = () => {
        const durationMs = performance.now() - recordStartMs;
        const blob = new Blob(recordedChunks, { type: mimeType || "video/webm" });
        recordedChunks = [];
        mediaRecorder = null;
        cleanupResources();
        updateRecordingUI(false);
        if (blob.size > 0) downloadRecording(blob, durationMs);
      };

      mediaRecorder.start(500);
      timerInterval = setInterval(() => {
        recBadge.textContent = `REC ${formatDuration(performance.now() - recordStartMs)}`;
      }, 500);
    } catch (err) {
      console.error("Recorder error:", err);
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
