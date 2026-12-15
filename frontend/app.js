/**
 * Real-time multimodal voice agent frontend.
 * - WebSocket (default) or WebRTC transport, selectable in Settings.
 * - Input source selectable in Settings: webcam + mic, or a local video clip played in the
 *   camera panel whose frames and audio are fed through the same capture paths.
 * - 16 kHz capture AudioWorklet, 24 kHz playback AudioWorklet with epoch-aware
 *   barge-in flush and playback acknowledgements.
 * - Settings: transport, input source, barge-in sensitivity, speaker-safe mode and the
 *   per-session thinking level.
 * - Telemetry HUD: face/gaze/mouth chips, frame filter, per-turn waterfall and
 *   session percentiles from the backend `telemetry` summaries.
 */
(() => {
  "use strict";

  const MSG_AUDIO_IN = 0x01;
  const MSG_VIDEO_IN = 0x02;
  const MSG_AUDIO_OUT = 0x11;

  const DOM_THROTTLE_MS = 66; // ~15 Hz DOM writes; canvas keeps its own 60 fps loop
  const WATERFALL_MAX_MS = 600;
  const TTFAB_TARGET_MS = 500;
  // A face pose older than this is no longer drawn: it would sit on the wrong live frame.
  const OVERLAY_MAX_AGE_MS = 250;
  const OVERLAY_CLEAR_MS = 500;
  const CAMERA_LAG_WINDOW = 31;
  // Never let a slow link grow a queue of stale camera frames; drop and wait for the next draw.
  const VIDEO_SEND_BUFFER_LIMIT = 1 << 17; // ~5 frames at 384x384 q0.68
  const VIDEO_JPEG_QUALITY = 0.68;
  // Input sources: the webcam/mic pair, or a local clip that stands in for both.
  const SOURCE_CAMERA = "camera";
  const SOURCE_FILE = "file";
  // Polite file playback mirrors the replay benchmark: resume 300 ms after the reply ends,
  // and never hold the clip longer than a reply could plausibly run.
  const FILE_PAUSE_TAIL_MS = 300;
  const FILE_PAUSE_MAX_MS = 60000;

  const $ = (id) => document.getElementById(id);

  const btnConnect = $("btn-connect");
  const btnMute = $("btn-mute");
  const btnClearLog = $("btn-clear-log");
  const transportSelect = $("transport-select");
  const bargeInSelect = $("barge-in-select");
  const thinkingSelect = $("thinking-select");
  const speakerSafeToggle = $("speaker-safe-toggle");
  const settingsDetails = $("settings");
  const sourceSelect = $("source-select");
  const fileSourceFields = $("file-source-fields");
  const videoFileInput = $("video-file-input");
  const pauseFileToggle = $("pause-file-toggle");
  const videoPlaceholderTitle = $("video-placeholder-title");
  const videoPlaceholderNote = $("video-placeholder-note");

  const connBadge = $("conn-badge");
  const bootStatus = $("boot-status");
  const bootStatusText = $("boot-status-text");

  const micMeterFill = $("mic-meter-fill");
  const micRmsText = $("mic-rms-text");

  const videoStage = document.querySelector(".video-stage");
  const webcamVideo = $("webcam-video");
  const faceOverlay = $("face-overlay");
  const faceCtx = faceOverlay.getContext("2d");

  const vadCanvas = $("vad-canvas");
  const vadCtx = vadCanvas.getContext("2d");
  const vadStatePill = $("vad-state-pill");
  const kpiVadProb = $("kpi-vad-prob");

  const transcriptLog = $("transcript-log");
  const textTurnForm = $("text-turn-form");
  const textPromptInput = $("text-prompt-input");

  const facePresentBadge = $("face-present-badge");
  const gazeBadge = $("gaze-badge");
  const mouthBadge = $("mouth-badge");
  const speakerBadge = $("speaker-badge");
  const presenceBadge = $("presence-badge");
  const cameraLagBadge = $("camera-lag-badge");

  const waterfallImageTag = $("waterfall-image-tag");
  const valTtfab = $("val-ttfab");
  // "VLM 1st clause" is the model's own latency; the pre-rolled opener is a cached clip that
  // plays first, so show it as a dim secondary row instead of folding it into the VLM bar.
  const openerRow = document.createElement("div");
  openerRow.className = "wf-row";
  openerRow.style.opacity = "0.62";
  const openerLabel = document.createElement("span");
  openerLabel.className = "wf-label";
  openerLabel.title = "Pre-rolled opener audio (cached clip, spoken before the model answers)";
  openerLabel.textContent = "Opener";
  const openerTrack = document.createElement("div");
  openerTrack.className = "wf-track";
  const openerBar = document.createElement("div");
  openerBar.id = "wf-opener";
  openerBar.className = "wf-bar bar-eou";
  openerTrack.appendChild(openerBar);
  const openerValue = document.createElement("strong");
  openerValue.id = "val-opener";
  openerValue.className = "wf-value";
  openerValue.textContent = "—";
  openerRow.append(openerLabel, openerTrack, openerValue);
  const vlmValue = $("val-vlm");
  const vlmRow = vlmValue ? vlmValue.closest(".wf-row") : null;
  if (vlmRow) {
    const vlmLabel = vlmRow.querySelector(".wf-label");
    if (vlmLabel) vlmLabel.title = "LLM time to its first model-generated clause (opener excluded)";
    vlmRow.after(openerRow);
  }
  const statTtfabN = $("stat-ttfab-n");
  const statTtfabText = $("stat-ttfab-text");
  const statTtfabImage = $("stat-ttfab-image");
  const statTtfabThinking = $("stat-ttfab-thinking");
  const waterfallThinkingTag = $("waterfall-thinking-tag");
  const statBargeN = $("stat-barge-n");
  const kpiSuppressed = $("kpi-suppressed");
  const kpiLastCutoff = $("kpi-last-cutoff");

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------

  let connected = false;
  let connecting = false;
  let backendReady = false;
  let muted = false;
  let activeEpoch = 0;
  let currentAgentState = "IDLE";

  let ws = null;
  let rtcPc = null;
  let rtcDataChannel = null;
  let mediaStream = null;
  let captureCtx = null;
  let captureNode = null;
  let playbackCtx = null;
  let playbackNode = null;
  let playbackMixDest = null;
  let videoTimer = null;

  // Input source state. `videoFileUrl` is the blob URL currently loaded in #webcam-video.
  let videoFileUrl = null;
  let videoFile = null;
  let videoMirrored = true; // only the webcam preview is mirrored
  let pausedForAgent = false; // clip held because the agent is speaking
  let pauseTailTimer = null;
  let pauseGuardTimer = null;
  // A media element can be bound to a MediaElementAudioSourceNode only once per page (closing
  // the AudioContext does not release the binding), so the clip's audio graph outlives sessions.
  let fileAudioCtx = null;
  let fileAudioSource = null;

  const videoSendCanvas = document.createElement("canvas");
  const videoSendCtx = videoSendCanvas.getContext("2d");

  const vadHistory = new Array(120).fill(0);
  const transcriptNodes = new Map(); // "<role>:<epoch>" -> message element
  let liveUserNode = null; // replaces the partial with the committed user turn

  let trackerTarget = null;
  let trackerSmooth = null;
  let lastVadDomAt = 0;
  let lastFaceDomAt = 0;
  let lastMicDomAt = 0;
  // Rolling camera->face_state lag (now - frame_ts_ms) shown as a P50 in the camera panel.
  const cameraLagSamples = [];
  let lastFreshFaceAt = 0;

  // ---------------------------------------------------------------------------
  // Avatar hooks (consumed by avatar.js)
  // ---------------------------------------------------------------------------

  const avatarListeners = {
    onAgentRms: [],
    onFaceState: [],
    onAgentState: [],
  };

  window.AgentAvatarHooks = {
    onAgentRms(rms) {
      avatarListeners.onAgentRms.forEach((fn) => fn(rms));
    },
    onFaceState(faceState) {
      avatarListeners.onFaceState.forEach((fn) => fn(faceState));
    },
    onAgentState(state) {
      currentAgentState = state;
      avatarListeners.onAgentState.forEach((fn) => fn(state));
    },
    subscribe(hookName, fn) {
      if (avatarListeners[hookName]) avatarListeners[hookName].push(fn);
    },
  };

  window.AgentRecorderBridge = {
    getSnapshot() {
      return {
        agentState: currentAgentState,
        micStream: mediaStream,
        playbackMixStream: playbackMixDest ? playbackMixDest.stream : null,
      };
    },
  };

  // ---------------------------------------------------------------------------
  // Connection status
  // ---------------------------------------------------------------------------

  function setBootStatus(state, text) {
    bootStatus.dataset.state = state;
    bootStatusText.textContent = text;
  }

  function setConnBadge(label, variant) {
    connBadge.textContent = label;
    connBadge.className = variant ? `status-pill status-${variant}` : "status-pill";
  }

  function refreshConnectButton() {
    btnConnect.textContent = connected ? "End session" : connecting ? "Connecting…" : "Connect";
    btnConnect.classList.toggle("btn-end", connected);
    btnConnect.classList.toggle("btn-primary", !connected);
    // The file source needs a clip before a session can start.
    const needsFile = selectedSource() === SOURCE_FILE && !videoFileUrl;
    btnConnect.disabled = connecting || (!connected && (!backendReady || needsFile));
    btnConnect.title = !connected && needsFile ? "Choose a video file in Settings first" : "";
  }

  function setConnectedUI(isConnected) {
    connected = isConnected;
    if (!isConnected) muted = false;
    btnMute.disabled = !isConnected;
    btnMute.textContent = muted ? "Unmute" : "Mute";
    btnMute.classList.toggle("is-active", isConnected && muted);
    transportSelect.disabled = isConnected;
    sourceSelect.disabled = isConnected;
    videoFileInput.disabled = isConnected;
    refreshConnectButton();
  }

  async function checkHealth() {
    const controller = new AbortController();
    const abortTimer = setTimeout(() => controller.abort(), 4000);
    try {
      const resp = await fetch("/api/health", {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!resp.ok) throw new Error(`health ${resp.status}`);
      const data = await resp.json();
      const startupError = data && data.prewarm && data.prewarm.error;
      if (startupError) {
        // The backend could not load the GPU pipeline; keep Connect disabled and say why.
        setBootStatus("error", `GPU startup failed: ${startupError}`);
        if (!connected) setConnBadge("ERROR");
        return false;
      }
      const ready = Boolean(data && data.prewarm && data.prewarm.done);
      if (!ready) {
        setBootStatus("warming", "Warming up GPU models…");
        if (!connected) setConnBadge("WARMING", "warming");
        return false;
      }
      if (!backendReady) {
        backendReady = true;
        refreshConnectButton();
        if (!connected) setConnBadge("READY", "ready");
      }
      setBootStatus("ready", "GPU models ready");
      return true;
    } catch (_) {
      if (!backendReady) {
        setBootStatus("error", "Backend offline · retrying");
        if (!connected) setConnBadge("OFFLINE");
      }
      return false;
    } finally {
      clearTimeout(abortTimer);
    }
  }

  (async function pollHealth() {
    // Gate Connect until the shared GPU models report ready. Stops once warm.
    while (!(await checkHealth())) {
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  })();

  // ---------------------------------------------------------------------------
  // Control-plane send helpers
  // ---------------------------------------------------------------------------

  function sendJsonControl(payload) {
    const raw = JSON.stringify(payload);
    if (rtcDataChannel && rtcDataChannel.readyState === "open") {
      rtcDataChannel.send(raw);
    } else if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(raw);
    }
  }

  function sendRaw(buffer) {
    if (rtcDataChannel && rtcDataChannel.readyState === "open") {
      rtcDataChannel.send(buffer);
    } else if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(buffer);
    }
  }

  function sendBinaryFrame(typeByte, epoch, payloadBytes) {
    const buf = new Uint8Array(5 + payloadBytes.byteLength);
    buf[0] = typeByte;
    new DataView(buf.buffer).setUint32(1, epoch, true);
    buf.set(new Uint8Array(payloadBytes), 5);
    sendRaw(buf.buffer);
  }

  // Video packets carry the client capture time: <BId (type, epoch, capture ts ms) + JPEG.
  // The server echoes it as frame_ts_ms so the HUD can show the true camera lag.
  function sendVideoFrame(epoch, captureTsMs, payloadBytes) {
    const buffered =
      rtcDataChannel && rtcDataChannel.readyState === "open"
        ? rtcDataChannel.bufferedAmount
        : ws && ws.readyState === WebSocket.OPEN
        ? ws.bufferedAmount
        : 0;
    if (buffered > VIDEO_SEND_BUFFER_LIMIT) return;

    const buf = new ArrayBuffer(13 + payloadBytes.byteLength);
    const view = new DataView(buf);
    view.setUint8(0, MSG_VIDEO_IN);
    view.setUint32(1, epoch, true);
    view.setFloat64(5, captureTsMs, true);
    new Uint8Array(buf, 13).set(new Uint8Array(payloadBytes));
    sendRaw(buf);
  }

  // ---------------------------------------------------------------------------
  // Media + worklets
  // ---------------------------------------------------------------------------

  const AUDIO_CONSTRAINTS = {
    // Keep echo cancellation (the agent's own TTS reaches the mic). Disable Chrome's voice-chat
    // noise suppressor: it is tuned for near-field speech and its non-linear residual noise hurts
    // far-field Parakeet input, which is already trained on noisy audio. Keep AGC: a quiet,
    // far-from-mic talker would otherwise fall under the VAD/barge-in RMS thresholds.
    echoCancellation: true,
    noiseSuppression: false,
    autoGainControl: true,
    sampleRate: 16000,
  };

  const VIDEO_CONSTRAINTS = {
    width: { ideal: 640 },
    height: { ideal: 480 },
    frameRate: { ideal: 15 },
  };

  // ---------------------------------------------------------------------------
  // Input source: webcam/mic or a local video clip
  // ---------------------------------------------------------------------------

  function selectedSource() {
    return sourceSelect.value === SOURCE_FILE ? SOURCE_FILE : SOURCE_CAMERA;
  }

  function videoFileReady() {
    return selectedSource() === SOURCE_FILE && Boolean(videoFileUrl);
  }

  /** Toggle the file controls and keep the camera placeholder wording with the source. */
  function updateSourceUi() {
    const fileMode = selectedSource() === SOURCE_FILE;
    fileSourceFields.classList.toggle("hidden", !fileMode);
    videoStage.classList.toggle("is-file", fileMode);
    videoPlaceholderTitle.textContent = fileMode
      ? videoFile
        ? "Video file ready"
        : "Video file"
      : "Camera idle";
    videoPlaceholderNote.textContent = fileMode
      ? videoFile
        ? videoFile.name
        : "Choose a clip in Settings"
      : "Connect to enable vision";
  }

  /** Unload the current clip and release its object URL (only while disconnected). */
  function resetVideoFile() {
    cancelFilePause();
    webcamVideo.pause();
    webcamVideo.removeAttribute("src");
    webcamVideo.load();
    if (videoFileUrl) URL.revokeObjectURL(videoFileUrl);
    videoFileUrl = null;
    videoFile = null;
    videoStage.classList.remove("has-video");
  }

  /** Load a picked clip as a silent preview and arm Connect. */
  function previewVideoFile() {
    const file = videoFileInput.files && videoFileInput.files[0];
    resetVideoFile();
    if (!file) {
      updateSourceUi();
      refreshConnectButton();
      return;
    }
    videoFile = file;
    videoFileUrl = URL.createObjectURL(file);
    webcamVideo.srcObject = null;
    webcamVideo.src = videoFileUrl;
    webcamVideo.loop = true; // a short fixture keeps a demo alive
    webcamVideo.muted = true; // silent until the capture graph owns playback
    videoStage.classList.add("has-video");
    webcamVideo.play().catch(() => {});
    updateSourceUi();
    refreshConnectButton();
  }

  /** Apply the source select: park or preview the clip, and mirror only the webcam. */
  function applySourceMode() {
    if (connected || connecting) return; // the source is fixed for the session
    const fileMode = selectedSource() === SOURCE_FILE;
    videoMirrored = !fileMode;
    if (fileMode) {
      if (videoFileUrl) {
        // The clip URL is kept while in camera mode; reload it when switching back.
        if (webcamVideo.getAttribute("src") !== videoFileUrl) webcamVideo.src = videoFileUrl;
        videoStage.classList.add("has-video");
        webcamVideo.muted = true;
        webcamVideo.play().catch(() => {});
      }
    } else {
      // Keep the blob URL for a quick switch back, but unload it so the camera element cannot
      // fall back to the clip when srcObject is cleared on teardown.
      cancelFilePause();
      webcamVideo.pause();
      webcamVideo.muted = true;
      webcamVideo.removeAttribute("src");
      webcamVideo.load();
      videoStage.classList.remove("has-video");
    }
    updateSourceUi();
    refreshConnectButton();
  }

  // Polite file playback: hold the clip while the agent talks, like the replay benchmark.

  function cancelFilePause() {
    pausedForAgent = false;
    if (pauseTailTimer !== null) {
      clearTimeout(pauseTailTimer);
      pauseTailTimer = null;
    }
    if (pauseGuardTimer !== null) {
      clearTimeout(pauseGuardTimer);
      pauseGuardTimer = null;
    }
  }

  /** Resume the clip now (agent done, pause disabled, or the guard expired). */
  function resumeFileNow() {
    cancelFilePause();
    if (connected && videoFileReady()) webcamVideo.play().catch(() => {});
  }

  /** Resume FILE_PAUSE_TAIL_MS after the reply ended, matching the replay's polite mode. */
  function scheduleFileResume() {
    if (!pausedForAgent || pauseTailTimer !== null) return;
    pauseTailTimer = setTimeout(() => {
      pauseTailTimer = null;
      resumeFileNow();
    }, FILE_PAUSE_TAIL_MS);
  }

  function pauseFileForAgent() {
    if (!connected || !pauseFileToggle.checked || !videoFileReady() || webcamVideo.paused) return;
    pausedForAgent = true;
    webcamVideo.pause();
    // Safety net: never leave a demo frozen if the reply's IDLE state is lost.
    clearTimeout(pauseGuardTimer);
    pauseGuardTimer = setTimeout(() => {
      pauseGuardTimer = null;
      resumeFileNow();
    }, FILE_PAUSE_MAX_MS);
  }

  async function acquireMedia() {
    if (selectedSource() === SOURCE_FILE) {
      if (!videoFileUrl) throw new Error("Choose a video file before connecting");
      // The clip is the whole input: setupCapture wires its audio into the capture worklet and
      // the frame pump draws it. Restart from the top so every session is reproducible.
      webcamVideo.srcObject = null;
      if (webcamVideo.getAttribute("src") !== videoFileUrl) webcamVideo.src = videoFileUrl;
      videoMirrored = false;
      videoStage.classList.add("has-video");
      webcamVideo.loop = true;
      webcamVideo.muted = true; // silent until the capture graph owns playback
      try {
        webcamVideo.currentTime = 0;
      } catch (_) {}
      await webcamVideo.play();
      return;
    }

    let stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: AUDIO_CONSTRAINTS,
        video: VIDEO_CONSTRAINTS,
      });
    } catch (_) {
      // Camera and mic can fail independently; keep whichever is available.
      const tracks = [];
      try {
        const audioOnly = await navigator.mediaDevices.getUserMedia({ audio: AUDIO_CONSTRAINTS });
        tracks.push(...audioOnly.getAudioTracks());
      } catch (_) {}
      try {
        const videoOnly = await navigator.mediaDevices.getUserMedia({ video: VIDEO_CONSTRAINTS });
        tracks.push(...videoOnly.getVideoTracks());
      } catch (_) {}
      if (tracks.length > 0) stream = new MediaStream(tracks);
    }

    mediaStream = stream;
    if (!stream) return;

    webcamVideo.srcObject = stream;
    videoMirrored = true;
    const hasVideo = stream.getVideoTracks().length > 0;
    videoStage.classList.toggle("has-video", hasVideo);
    if (hasVideo) webcamVideo.play().catch(() => {});
  }

  async function setupPlayback() {
    playbackCtx = new AudioContext({ latencyHint: "interactive" });
    await playbackCtx.audioWorklet.addModule("/worklets/playback-processor.js");
    playbackNode = new AudioWorkletNode(playbackCtx, "playback-processor");
    playbackNode.connect(playbackCtx.destination);

    if (typeof playbackCtx.createMediaStreamDestination === "function") {
      playbackMixDest = playbackCtx.createMediaStreamDestination();
      playbackNode.connect(playbackMixDest);
    }

    playbackNode.port.postMessage({ type: "set_epoch", epoch: activeEpoch });
    playbackNode.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.type === "rms") {
        window.AgentAvatarHooks.onAgentRms(msg.rms);
      } else if (msg.type === "ack") {
        sendJsonControl({ type: "playback_ack", epoch: msg.epoch, played_ms: msg.playedMs });
      }
    };

    if (playbackCtx.state === "suspended") await playbackCtx.resume().catch(() => {});
  }

  /**
   * Clip audio graph, created once per page. `createMediaElementSource` may bind a media element
   * only once (a second call throws even after the old AudioContext was closed), so the graph
   * outlives sessions; teardown re-connects a fresh worklet node to the same source instead.
   */
  async function ensureFileAudioGraph() {
    if (!fileAudioCtx) {
      try {
        fileAudioCtx = new AudioContext({ sampleRate: 16000 });
      } catch (_) {
        fileAudioCtx = new AudioContext();
      }
    }
    if (!fileAudioSource) {
      await fileAudioCtx.audioWorklet.addModule("/worklets/capture-processor.js");
      fileAudioSource = fileAudioCtx.createMediaElementSource(webcamVideo);
    }
    return fileAudioCtx;
  }

  async function setupCapture() {
    const useFile = selectedSource() === SOURCE_FILE;
    if (useFile && !videoFileUrl) throw new Error("Choose a video file first");
    if (!useFile && (!mediaStream || mediaStream.getAudioTracks().length === 0)) return;

    let source;
    if (useFile) {
      captureCtx = await ensureFileAudioGraph();
      source = fileAudioSource;
    } else {
      // Ask the browser for a native 16 kHz render; it band-limits better than
      // the worklet's decimator. Fall back to the device rate when unsupported.
      try {
        captureCtx = new AudioContext({ sampleRate: 16000 });
      } catch (_) {
        captureCtx = new AudioContext();
      }
      await captureCtx.audioWorklet.addModule("/worklets/capture-processor.js");
      source = captureCtx.createMediaStreamSource(new MediaStream(mediaStream.getAudioTracks()));
    }

    captureNode = new AudioWorkletNode(captureCtx, "capture-processor");
    source.connect(captureNode);

    captureNode.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg || msg.type !== "audio_frame") return;

      const buf = msg.pcm16;
      const now = performance.now();
      if (now - lastMicDomAt >= 50) {
        lastMicDomAt = now;
        const samples = new Int16Array(buf);
        let sumSq = 0;
        for (let i = 0; i < samples.length; i++) {
          const s = samples[i] / 32768;
          sumSq += s * s;
        }
        const rms = samples.length > 0 ? Math.sqrt(sumSq / samples.length) : 0;
        micMeterFill.style.width = `${Math.min(100, Math.round(rms * 420))}%`;
        micRmsText.textContent = rms.toFixed(3);
      }

      sendBinaryFrame(MSG_AUDIO_IN, activeEpoch, buf);
    };

    if (captureCtx.state === "suspended") await captureCtx.resume().catch(() => {});

    if (useFile) {
      // Rewind the clip played while the graph was built so the capture starts at the top,
      // then unmute: a MediaElementAudioSourceNode reflects the element's muted state, while
      // Web Audio detaches the element's direct speaker output, so this feeds only the capture
      // worklet — the agent hears the clip and the room does not.
      try {
        webcamVideo.currentTime = 0;
      } catch (_) {}
      webcamVideo.muted = false;
    }
  }

  /** JPEG-encode the video canvas synchronously and return the raw bytes.
   *
   * `canvas.toBlob` hands the encode to a Chromium BEST_EFFORT background thread. With the local
   * inference server (llama-server, ASR, TTS) loading the same machine's CPU, that thread
   * starves: the callback fired 300-800 ms after the draw, which is exactly the camera lag the
   * HUD showed. The synchronous encoder finishes a 384x384 q0.68 frame in ~4-10 ms, so encode
   * inline at ~4.5 fps instead of queueing on a background thread.
   */
  function encodeJpegBytes(canvas, quality) {
    const url = canvas.toDataURL("image/jpeg", quality);
    const binary = atob(url.slice(url.indexOf(",") + 1));
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
  }

  function startVideoFramePump() {
    videoSendCanvas.width = 384;
    videoSendCanvas.height = 384;

    videoTimer = setInterval(() => {
      if (!connected || !webcamVideo.videoWidth) return;
      // Stamped at draw time, before JPEG encoding, exactly when these pixels were captured.
      const captureTsMs = performance.timeOrigin + performance.now();
      videoSendCtx.drawImage(webcamVideo, 0, 0, 384, 384);
      sendVideoFrame(
        activeEpoch,
        captureTsMs,
        encodeJpegBytes(videoSendCanvas, VIDEO_JPEG_QUALITY)
      );
    }, 220); // ~4.5 fps keyframe pump
  }

  // ---------------------------------------------------------------------------
  // Transports
  // ---------------------------------------------------------------------------

  async function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws/stream`);
    ws.binaryType = "arraybuffer";

    await new Promise((resolve, reject) => {
      ws.onopen = resolve;
      ws.onerror = reject;
    });

    ws.onmessage = handleServerMessage;
    ws.onclose = () => {
      if (connected) disconnect();
    };
  }

  async function waitForIceGathering(pc, timeoutMs = 500) {
    if (pc.iceGatheringState === "complete") return;
    await new Promise((resolve) => {
      const timer = setTimeout(resolve, timeoutMs);
      const onChange = () => {
        if (pc.iceGatheringState === "complete") {
          clearTimeout(timer);
          pc.removeEventListener("icegatheringstatechange", onChange);
          resolve();
        }
      };
      pc.addEventListener("icegatheringstatechange", onChange);
    });
  }

  async function connectWebRTC() {
    rtcPc = new RTCPeerConnection();
    rtcDataChannel = rtcPc.createDataChannel("av_control", { ordered: true });
    rtcDataChannel.binaryType = "arraybuffer";
    rtcDataChannel.onmessage = handleServerMessage;
    rtcDataChannel.onclose = () => {
      if (connected) disconnect();
    };
    rtcPc.onconnectionstatechange = () => {
      if (
        rtcPc &&
        (rtcPc.connectionState === "failed" ||
          rtcPc.connectionState === "closed" ||
          rtcPc.connectionState === "disconnected") &&
        connected
      ) {
        disconnect();
      }
    };

    const channelReady = new Promise((resolve) => {
      if (rtcDataChannel.readyState === "open") {
        resolve();
        return;
      }
      const timer = setTimeout(resolve, 2500);
      rtcDataChannel.onopen = () => {
        clearTimeout(timer);
        resolve();
      };
    });

    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => rtcPc.addTrack(track, mediaStream));
    }

    const offer = await rtcPc.createOffer();
    await rtcPc.setLocalDescription(offer);
    await waitForIceGathering(rtcPc, 500);

    const resp = await fetch("/webrtc/offer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sdp: rtcPc.localDescription.sdp,
        type: rtcPc.localDescription.type,
      }),
    });
    if (!resp.ok) {
      throw new Error(`WebRTC offer failed (${resp.status}); use the WebSocket transport`);
    }
    const answer = await resp.json();
    await rtcPc.setRemoteDescription(new RTCSessionDescription(answer));
    await channelReady;
  }

  // ---------------------------------------------------------------------------
  // Inbound messages
  // ---------------------------------------------------------------------------

  function handleServerMessage(event) {
    if (event.data instanceof ArrayBuffer) {
      const view = new DataView(event.data);
      if (view.byteLength < 13) return;
      if (view.getUint8(0) !== MSG_AUDIO_OUT) return;

      const epoch = view.getUint32(1, true);
      if (epoch !== activeEpoch) return; // stale packet from a flushed turn

      const pcmBytes = event.data.slice(13);
      if (playbackNode) {
        playbackNode.port.postMessage(
          { type: "audio_chunk", epoch, pcm24k: pcmBytes },
          [pcmBytes]
        );
      }
      return;
    }

    try {
      routeJsonMessage(JSON.parse(event.data));
    } catch (_) {
      // Ignore malformed control frames.
    }
  }

  function routeJsonMessage(data) {
    switch (data.type) {
      case "epoch_sync":
        adoptEpoch(data.epoch);
        break;
      case "vad":
        updateVadHud(data);
        break;
      case "face_state":
        updateFaceHud(data);
        break;
      case "presence":
        updatePresenceBadge(data);
        break;
      case "speaker_id":
        speakerBadge.textContent =
          `Speaker: ${SPEAKER_LABELS[data.status] || data.status || "enrolling"}`;
        speakerBadge.title = `Continuity score ${Number(data.score || 0).toFixed(2)}`;
        break;
      case "keyframe":
        updateKeyframeStrip(data);
        break;
      case "transcript":
        updateTranscript(data);
        break;
      case "user_transcript":
        updateUserPartial(data);
        break;
      case "stream_end":
        // Sending is done but playback is not: the clip resumes on agent_state IDLE, which the
        // server sends when the reply has finished playing.
        if (playbackNode) playbackNode.port.postMessage({ type: "stream_end", epoch: data.epoch });
        break;
      case "barge_in":
        handleServerBargeIn(data);
        break;
      case "telemetry":
        updateLatencyHud(data);
        break;
      case "agent_state":
        setAgentStatePill(data.state || "IDLE");
        break;
      default:
        break;
    }
  }

  function adoptEpoch(epoch) {
    if (typeof epoch !== "number" || epoch === activeEpoch) return;
    activeEpoch = epoch;
    if (playbackNode) playbackNode.port.postMessage({ type: "set_epoch", epoch });
  }

  function setAgentStatePill(state) {
    // Polite file playback: hold the clip while the agent talks, release shortly after it ends.
    if (state === "AGENT_SPEAKING") pauseFileForAgent();
    else scheduleFileResume();

    const agentStatePill = $("agent-state-pill");
    agentStatePill.textContent = String(state || "IDLE").replace(/_/g, " ");
    const variant =
      state === "AGENT_SPEAKING"
        ? "chip-ok"
        : state === "USER_SPEAKING"
        ? "chip-accent"
        : state === "BARGE_IN"
        ? "chip-danger"
        : "chip-muted";
    agentStatePill.className = `chip ${variant}`;
    window.AgentAvatarHooks.onAgentState(state || "IDLE");
  }

  function handleServerBargeIn(data) {
    // epoch_sync normally arrives just before barge_in and has already adopted
    // the new epoch; flush explicitly so buffered playback still ramps down.
    if (typeof data.epoch === "number") {
      activeEpoch = data.epoch;
      if (playbackNode) playbackNode.port.postMessage({ type: "flush", epoch: activeEpoch });
    }
    if (typeof data.suppressed_false_barge_in === "number") {
      kpiSuppressed.textContent = String(data.suppressed_false_barge_in);
    }
    if (typeof data.cutoff_latency_ms === "number" && data.stage === 1) {
      kpiLastCutoff.textContent = `${data.cutoff_latency_ms.toFixed(1)} ms`;
    }
    setAgentStatePill("BARGE_IN");
  }

  // ---------------------------------------------------------------------------
  // HUD: VAD + face
  // ---------------------------------------------------------------------------

  function updateVadHud(data) {
    const prob = Number(data.probability || 0);
    vadHistory.push(prob);
    if (vadHistory.length > 120) vadHistory.shift();

    const now = performance.now();
    if (now - lastVadDomAt < DOM_THROTTLE_MS) return;
    lastVadDomAt = now;

    kpiVadProb.textContent = prob.toFixed(2);
    vadStatePill.textContent = String(data.state || "IDLE").replace(/_/g, " ");
    vadStatePill.className = `chip ${data.is_speech ? "chip-accent" : "chip-muted"}`;
  }

  const GAZE_LABELS = {
    looking_at_camera: "camera",
    user_away: "away",
    looking_left: "left",
    looking_right: "right",
  };

  const MOUTH_LABELS = {
    mouth_closed: "closed",
    mouth_open: "open",
    actively_speaking: "speaking",
  };

  const SPEAKER_LABELS = {
    same_speaker: "same",
    uncertain: "uncertain",
    different_speaker: "different",
    enrolling: "enrolling",
  };

  function updateFaceHud(data) {
    window.AgentAvatarHooks.onFaceState(data);

    const now = performance.now();
    const frameTsMs = Number(data.frame_ts_ms);
    const ageMs =
      Number.isFinite(frameTsMs) && frameTsMs > 0
        ? performance.timeOrigin + now - frameTsMs
        : null;

    if (ageMs !== null && ageMs >= 0) {
      cameraLagSamples.push(ageMs);
      if (cameraLagSamples.length > CAMERA_LAG_WINDOW) cameraLagSamples.shift();
    }
    // A pose older than OVERLAY_MAX_AGE_MS belongs to a frame the camera has already moved
    // past; drawing it would offset the overlay. Keep the last fresh pose until it goes stale.
    if (ageMs === null || ageMs <= OVERLAY_MAX_AGE_MS) {
      trackerTarget = data;
      lastFreshFaceAt = now;
    }

    if (now - lastFaceDomAt < DOM_THROTTLE_MS) return;
    lastFaceDomAt = now;

    updateCameraLagHud();

    const present = Boolean(data.face_present);
    facePresentBadge.textContent = present ? "FACE LOCKED" : "NO FACE";
    facePresentBadge.className = `chip ${present ? "chip-ok" : "chip-muted"}`;

    const gaze = data.gaze_direction || "user_away";
    const mouth = data.mouth_state || "mouth_closed";
    gazeBadge.textContent = `Gaze: ${GAZE_LABELS[gaze] || gaze}`;
    mouthBadge.textContent = `Mouth: ${MOUTH_LABELS[mouth] || mouth}`;

    $("pose-yaw").textContent = `${Number(data.yaw || 0).toFixed(1)}°`;
    $("pose-pitch").textContent = `${Number(data.pitch || 0).toFixed(1)}°`;
    $("pose-roll").textContent = `${Number(data.roll || 0).toFixed(1)}°`;
    $("pose-mar").textContent =
      `${Number(data.mar || 0).toFixed(2)} / ${Number(data.jaw_open || 0).toFixed(2)}`;
  }

  function resetFaceHud() {
    facePresentBadge.textContent = "NO FACE";
    facePresentBadge.className = "chip chip-muted";
    gazeBadge.textContent = "Gaze: —";
    mouthBadge.textContent = "Mouth: —";
    speakerBadge.textContent = "Speaker: enrolling";
    speakerBadge.title = "";
    presenceBadge.textContent = "Presence: —";
    presenceBadge.className = "hud-chip";
    cameraLagBadge.textContent = "Cam lag: —";
    cameraLagBadge.className = "hud-chip";
    cameraLagSamples.length = 0;
    lastFreshFaceAt = 0;
    $("pose-yaw").textContent = "0.0°";
    $("pose-pitch").textContent = "0.0°";
    $("pose-roll").textContent = "0.0°";
    $("pose-mar").textContent = "0.00 / 0.00";
    vadStatePill.textContent = "IDLE";
    vadStatePill.className = "chip chip-muted";
    kpiVadProb.textContent = "0.00";
    vadHistory.fill(0);
  }

  function cameraLagP50() {
    if (cameraLagSamples.length === 0) return null;
    const sorted = [...cameraLagSamples].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)];
  }

  function updateCameraLagHud() {
    const p50 = cameraLagP50();
    if (p50 === null) {
      cameraLagBadge.textContent = "Cam lag: —";
      cameraLagBadge.className = "hud-chip";
      return;
    }
    cameraLagBadge.textContent = `Cam lag: ${Math.round(p50)} ms`;
    const variant =
      p50 <= OVERLAY_MAX_AGE_MS
        ? "hud-chip-ok"
        : p50 <= OVERLAY_MAX_AGE_MS * 1.6
        ? "hud-chip-warn"
        : "hud-chip-alert";
    cameraLagBadge.className = `hud-chip ${variant}`;
  }

  function updatePresenceBadge(data) {
    const state = data && data.state;
    let label = "Presence: —";
    if (state === "looking") label = "In view · looking";
    else if (state === "multiple_faces") {
      label = `Multiple faces (${data.face_count || 2})`;
    } else if (state === "looking_away") {
      const awayS = Number(data.away_for_s || 0);
      const side =
        data.away_direction === "looking_left" ||
        data.away_direction === "looking_right";
      const base = side ? "Looking to side" : "In view · looking away";
      label = awayS >= 3 ? `${base} ${Math.round(awayS)}s` : base;
    } else if (state === "absent") {
      const awayS = Number(data.absent_for_s || 0);
      label = awayS > 0 ? `Away ${Math.round(awayS)}s` : "Away";
    }
    presenceBadge.textContent = label;
    const variant =
      state === "looking"
        ? "hud-chip-ok"
        : state === "absent" || state === "multiple_faces"
        ? "hud-chip-alert"
        : state === "looking_away"
        ? "hud-chip-warn"
        : "";
    presenceBadge.className = `hud-chip ${variant}`.trim();
  }

  // Face overlay smoothing: exponential landmark interpolation for a stable 60 fps HUD.

  const lerpVal = (a, b, t) => a + (b - a) * t;

  function lerpPt(a, b, t) {
    if (!a) return b ? [b[0], b[1]] : null;
    if (!b) return [a[0], a[1]];
    return [lerpVal(a[0], b[0], t), lerpVal(a[1], b[1], t)];
  }

  function lerpBox(a, b, t) {
    if (!a) return b ? [...b] : null;
    if (!b) return [...a];
    return [0, 1, 2, 3].map((i) => lerpVal(a[i], b[i], t));
  }

  function lerpPts(a, b, t) {
    if (!b || b.length === 0) return [];
    if (!a || a.length !== b.length) return b.map((p) => [p[0], p[1]]);
    return b.map((p, i) => [lerpVal(a[i][0], p[0], t), lerpVal(a[i][1], p[1], t)]);
  }

  function stepFaceTrackerSmoothing() {
    if (!trackerTarget) return;
    if (!trackerTarget.face_present) {
      trackerSmooth = { ...trackerTarget };
      return;
    }
    const alpha = 0.38;
    if (!trackerSmooth || !trackerSmooth.face_present) {
      trackerSmooth = {
        ...trackerTarget,
        bbox: trackerTarget.bbox ? [...trackerTarget.bbox] : null,
        left_eye: trackerTarget.left_eye ? [...trackerTarget.left_eye] : null,
        right_eye: trackerTarget.right_eye ? [...trackerTarget.right_eye] : null,
        left_iris: trackerTarget.left_iris ? [...trackerTarget.left_iris] : null,
        right_iris: trackerTarget.right_iris ? [...trackerTarget.right_iris] : null,
        nose_tip: trackerTarget.nose_tip ? [...trackerTarget.nose_tip] : null,
        mouth_box: trackerTarget.mouth_box ? [...trackerTarget.mouth_box] : null,
        mouth_points: (trackerTarget.mouth_points || []).map((p) => [p[0], p[1]]),
        landmarks_subset: (trackerTarget.landmarks_subset || []).map((p) => [p[0], p[1]]),
      };
      return;
    }

    trackerSmooth = {
      ...trackerTarget,
      yaw: lerpVal(trackerSmooth.yaw || 0, trackerTarget.yaw || 0, alpha),
      pitch: lerpVal(trackerSmooth.pitch || 0, trackerTarget.pitch || 0, alpha),
      jaw_open: lerpVal(trackerSmooth.jaw_open || 0, trackerTarget.jaw_open || 0, alpha),
      bbox: lerpBox(trackerSmooth.bbox, trackerTarget.bbox, alpha),
      left_eye: lerpPt(trackerSmooth.left_eye, trackerTarget.left_eye, alpha),
      right_eye: lerpPt(trackerSmooth.right_eye, trackerTarget.right_eye, alpha),
      left_iris: lerpPt(trackerSmooth.left_iris, trackerTarget.left_iris, alpha),
      right_iris: lerpPt(trackerSmooth.right_iris, trackerTarget.right_iris, alpha),
      nose_tip: lerpPt(trackerSmooth.nose_tip, trackerTarget.nose_tip, alpha),
      mouth_box: lerpBox(trackerSmooth.mouth_box, trackerTarget.mouth_box, alpha),
      mouth_points: lerpPts(trackerSmooth.mouth_points, trackerTarget.mouth_points, alpha),
      landmarks_subset: lerpPts(trackerSmooth.landmarks_subset, trackerTarget.landmarks_subset, alpha),
    };
  }

  function mapTrackerPoint(nx, ny, mirrored) {
    const cw = faceOverlay.width;
    const ch = faceOverlay.height;
    let u = mirrored ? 1.0 - nx : nx;
    let v = ny;

    // Match the CSS object-fit: cover crop when the camera aspect differs from 4:3.
    const vw = webcamVideo.videoWidth;
    const vh = webcamVideo.videoHeight;
    if (vw > 0 && vh > 0) {
      const videoAspect = vw / vh;
      const canvasAspect = cw / ch;
      if (Math.abs(videoAspect - canvasAspect) > 0.02) {
        if (videoAspect > canvasAspect) {
          u = (u - 0.5) * (videoAspect / canvasAspect) + 0.5;
        } else {
          v = (v - 0.5) * (canvasAspect / videoAspect) + 0.5;
        }
      }
    }
    return [u * cw, v * ch];
  }

  function drawFaceOverlay(data, now) {
    const cw = faceOverlay.width;
    const ch = faceOverlay.height;
    faceCtx.clearRect(0, 0, cw, ch);
    if (!data) return;

    const mirrored = videoMirrored; // the webcam preview is mirrored; a local clip is not

    if (!data.face_present) {
      if (webcamVideo.videoWidth > 0) {
        faceCtx.save();
        faceCtx.strokeStyle = "rgba(248, 113, 113, 0.6)";
        faceCtx.lineWidth = 1.5;
        const pad = 42;
        const len = 22;
        [
          [pad, pad, 1, 1],
          [cw - pad, pad, -1, 1],
          [pad, ch - pad, 1, -1],
          [cw - pad, ch - pad, -1, -1],
        ].forEach(([x, y, sx, sy]) => {
          faceCtx.beginPath();
          faceCtx.moveTo(x + sx * len, y);
          faceCtx.lineTo(x, y);
          faceCtx.lineTo(x, y + sy * len);
          faceCtx.stroke();
        });
        faceCtx.fillStyle = "rgba(248, 113, 113, 0.8)";
        faceCtx.font = "600 11px Consolas, monospace";
        faceCtx.fillText("SEARCHING FOR FACE", pad + 8, pad + 18);
        faceCtx.restore();
      }
      return;
    }

    const mouthActive = data.mouth_state === "actively_speaking" || data.mouth_state === "mouth_open";
    const lookingAtCam = data.gaze_direction === "looking_at_camera";
    const primaryColor = mouthActive ? "#4ade80" : lookingAtCam ? "#7aa2ff" : "#fbbf24";

    faceCtx.save();

    if (Array.isArray(data.landmarks_subset) && data.landmarks_subset.length > 0) {
      faceCtx.fillStyle = "rgba(160, 160, 175, 0.45)";
      data.landmarks_subset.forEach((pt) => {
        const [x, y] = mapTrackerPoint(pt[0], pt[1], mirrored);
        faceCtx.beginPath();
        faceCtx.arc(x, y, 1.5, 0, Math.PI * 2);
        faceCtx.fill();
      });
    }

    if (Array.isArray(data.bbox) && data.bbox.length === 4) {
      const [xA, yA] = mapTrackerPoint(data.bbox[0], data.bbox[1], mirrored);
      const [xB, yB] = mapTrackerPoint(data.bbox[2], data.bbox[3], mirrored);
      const x1 = Math.min(xA, xB) - 10;
      const y1 = Math.min(yA, yB) - 12;
      const x2 = Math.max(xA, xB) + 10;
      const y2 = Math.max(yA, yB) + 10;
      const bLen = Math.max(14, Math.min(26, (x2 - x1) * 0.16));

      faceCtx.strokeStyle = primaryColor;
      faceCtx.shadowColor = primaryColor;
      faceCtx.shadowBlur = 6;
      faceCtx.lineWidth = 2;
      [
        [x1, y1, 1, 1],
        [x2, y1, -1, 1],
        [x1, y2, 1, -1],
        [x2, y2, -1, -1],
      ].forEach(([cx, cy, sx, sy]) => {
        faceCtx.beginPath();
        faceCtx.moveTo(cx + sx * bLen, cy);
        faceCtx.lineTo(cx, cy);
        faceCtx.lineTo(cx, cy + sy * bLen);
        faceCtx.stroke();
      });
      faceCtx.shadowBlur = 0;

      faceCtx.font = "600 10px Consolas, monospace";
      const tagText = mouthActive ? "SPEAKING" : lookingAtCam ? "GAZE LOCK" : "AWAY";
      faceCtx.fillStyle = "rgba(6, 6, 7, 0.8)";
      faceCtx.fillRect(x1, Math.max(4, y1 - 17), 76, 14);
      faceCtx.fillStyle = primaryColor;
      faceCtx.fillText(tagText, x1 + 5, Math.max(15, y1 - 6));
    }

    const drawEyeCrosshair = (eyePt, irisPt) => {
      if (!eyePt && !irisPt) return;
      const target = irisPt || eyePt;
      const [ix, iy] = mapTrackerPoint(target[0], target[1], mirrored);
      if (eyePt) {
        const [ex, ey] = mapTrackerPoint(eyePt[0], eyePt[1], mirrored);
        faceCtx.strokeStyle = "rgba(122, 162, 255, 0.55)";
        faceCtx.lineWidth = 1.2;
        faceCtx.beginPath();
        faceCtx.arc(ex, ey, 9, 0, Math.PI * 2);
        faceCtx.stroke();
      }
      faceCtx.strokeStyle = "#7aa2ff";
      faceCtx.lineWidth = 1.4;
      faceCtx.beginPath();
      faceCtx.moveTo(ix - 4, iy);
      faceCtx.lineTo(ix + 4, iy);
      faceCtx.moveTo(ix, iy - 4);
      faceCtx.lineTo(ix, iy + 4);
      faceCtx.stroke();
      faceCtx.fillStyle = "#dfe8ff";
      faceCtx.beginPath();
      faceCtx.arc(ix, iy, 1.8, 0, Math.PI * 2);
      faceCtx.fill();
    };
    drawEyeCrosshair(data.left_eye, data.left_iris);
    drawEyeCrosshair(data.right_eye, data.right_iris);

    const anchor = data.nose_tip || [0.5, 0.5];
    const [nx, ny] = mapTrackerPoint(anchor[0], anchor[1], mirrored);
    const yawSign = mirrored ? -1 : 1;
    const dx = Math.sin((Number(data.yaw || 0) * yawSign * Math.PI) / 180) * 68;
    const dy = -Math.sin((Number(data.pitch || 0) * Math.PI) / 180) * 68;
    const tx = nx + dx;
    const ty = ny + dy;

    faceCtx.strokeStyle = primaryColor;
    faceCtx.lineWidth = 1.8;
    faceCtx.beginPath();
    faceCtx.moveTo(nx, ny);
    faceCtx.lineTo(tx, ty);
    faceCtx.stroke();

    const angle = Math.atan2(ty - ny, tx - nx);
    if (Math.hypot(dx, dy) > 6) {
      faceCtx.fillStyle = primaryColor;
      faceCtx.beginPath();
      faceCtx.moveTo(tx, ty);
      faceCtx.lineTo(tx - 8 * Math.cos(angle - 0.45), ty - 8 * Math.sin(angle - 0.45));
      faceCtx.lineTo(tx - 8 * Math.cos(angle + 0.45), ty - 8 * Math.sin(angle + 0.45));
      faceCtx.closePath();
      faceCtx.fill();
    }

    const pulse = mouthActive ? 0.65 + 0.35 * Math.sin((now || 0) * 0.015) : 0.7;
    const mouthColor = mouthActive
      ? `rgba(74, 222, 128, ${pulse})`
      : "rgba(120, 120, 135, 0.75)";

    if (Array.isArray(data.mouth_points) && data.mouth_points.length >= 3) {
      faceCtx.strokeStyle = mouthColor;
      faceCtx.lineWidth = mouthActive ? 2 : 1.2;
      faceCtx.beginPath();
      data.mouth_points.forEach((pt, idx) => {
        const [mx, my] = mapTrackerPoint(pt[0], pt[1], mirrored);
        if (idx === 0) faceCtx.moveTo(mx, my);
        else faceCtx.lineTo(mx, my);
      });
      faceCtx.closePath();
      faceCtx.stroke();
    }

    if (Array.isArray(data.mouth_box) && data.mouth_box.length === 4) {
      const [mxA, myA] = mapTrackerPoint(data.mouth_box[0], data.mouth_box[1], mirrored);
      const [mxB, myB] = mapTrackerPoint(data.mouth_box[2], data.mouth_box[3], mirrored);
      const mx1 = Math.min(mxA, mxB) - 4;
      const my1 = Math.min(myA, myB) - 4;
      const mw = Math.max(12, Math.abs(mxB - mxA) + 8);
      const mh = Math.max(10, Math.abs(myB - myA) + 8);

      faceCtx.strokeStyle = mouthColor;
      faceCtx.lineWidth = 1.2;
      faceCtx.strokeRect(mx1, my1, mw, mh);

      const barX = mx1 + mw + 5;
      const barH = Math.max(18, mh);
      const jawFill = Math.max(0, Math.min(1, Number(data.jaw_open || 0) * 1.8));
      faceCtx.fillStyle = "rgba(17, 17, 20, 0.9)";
      faceCtx.fillRect(barX, my1, 3, barH);
      faceCtx.fillStyle = mouthActive ? "#4ade80" : "#5c5c66";
      faceCtx.fillRect(barX, my1 + barH - jawFill * barH, 3, jawFill * barH);
    }

    faceCtx.restore();
  }

  // ---------------------------------------------------------------------------
  // HUD: frame filter + conversation
  // ---------------------------------------------------------------------------

  function updateKeyframeStrip(data) {
    $("kpi-drop-pct").textContent = `${Number(data.drop_rate_pct || 0).toFixed(1)}%`;
    $("kpi-token-savings").textContent = `${Number(data.token_savings_pct || 0).toFixed(1)}%`;
    $("kpi-frames-ratio").textContent = `${data.frames_kept || 0} / ${data.frames_received || 0}`;

    if (!data.jpeg_b64) return;
    const strip = $("keyframe-strip");
    const empty = strip.querySelector(".empty-state");
    if (empty) empty.remove();

    const item = document.createElement("div");
    item.className = "keyframe-item";
    const img = document.createElement("img");
    img.src = `data:image/jpeg;base64,${data.jpeg_b64}`;
    img.alt = "Keyframe";
    const caption = document.createElement("span");
    caption.textContent = `#${data.frame_id} · d${data.dhash_distance}`;
    item.append(img, caption);
    strip.prepend(item);
    while (strip.children.length > 5) strip.removeChild(strip.lastChild);
  }

  function createMessageNode(role, partial) {
    const node = document.createElement("div");
    node.className =
      `msg ${role === "user" ? "msg-user" : "msg-assistant"}` + (partial ? " msg-partial" : "");
    const roleEl = document.createElement("div");
    roleEl.className = "msg-role";
    roleEl.textContent = role === "user" ? "You" : "Agent";
    const bodyEl = document.createElement("div");
    bodyEl.className = "msg-body";
    node.append(roleEl, bodyEl);
    transcriptLog.appendChild(node);
    return node;
  }

  const messageBody = (node) => node.querySelector(".msg-body");

  function scrollTranscript() {
    transcriptLog.scrollTop = transcriptLog.scrollHeight;
  }

  function markInterrupted(node) {
    node.classList.add("msg-interrupted");
    const roleEl = node.querySelector(".msg-role");
    if (!roleEl.querySelector(".interrupted-tag")) {
      const tag = document.createElement("span");
      tag.className = "interrupted-tag";
      tag.textContent = "interrupted";
      roleEl.appendChild(tag);
    }
  }

  function updateUserPartial(data) {
    // Partials stream while the user is still speaking; the final user
    // transcript is reused by the canonical `transcript` message.
    if (!liveUserNode) liveUserNode = createMessageNode("user", true);
    messageBody(liveUserNode).textContent = data.text || "";
    if (data.is_final) liveUserNode.classList.remove("msg-partial");
    scrollTranscript();
  }

  function updateTranscript(data) {
    const isUser = data.role === "user";

    if (isUser && liveUserNode) {
      const key = `user:${data.epoch}`;
      const node = liveUserNode;
      liveUserNode = null;
      node.classList.remove("msg-partial");
      messageBody(node).textContent = data.text || "";
      transcriptNodes.set(key, node);
      if (data.interrupted) markInterrupted(node);
      scrollTranscript();
      return;
    }

    const key = `${isUser ? "user" : "assistant"}:${data.epoch}`;
    let node = transcriptNodes.get(key);
    if (!node) {
      node = createMessageNode(isUser ? "user" : "assistant", false);
      transcriptNodes.set(key, node);
    }

    const body = messageBody(node);
    if (data.is_delta) body.textContent += data.text || "";
    // An empty interrupted reply means the user cut in before any of it was heard
    else body.textContent = data.text || (data.interrupted ? "…" : "");

    if (data.interrupted) markInterrupted(node);
    scrollTranscript();
  }

  // ---------------------------------------------------------------------------
  // HUD: latency + stats
  // ---------------------------------------------------------------------------

  function setBar(barId, valueId, ms) {
    const bar = $(barId);
    const value = $(valueId);
    if (typeof ms !== "number" || !Number.isFinite(ms)) {
      bar.style.width = "0%";
      value.textContent = "—";
      return;
    }
    value.textContent = `${ms.toFixed(1)} ms`;
    const pct = Math.max(ms > 0 ? 1.5 : 0, Math.min(100, (ms / WATERFALL_MAX_MS) * 100));
    bar.style.width = `${pct}%`;
  }

  function statEntry(metrics, name) {
    const metric = metrics && metrics[name];
    if (!metric || !Number(metric.count)) return { count: 0, metric: null };
    return { count: Number(metric.count), metric };
  }

  function setStat(id, entry, field, colorize) {
    const el = $(id);
    const value = entry.metric ? entry.metric[field] : null;
    const valid = typeof value === "number" && Number.isFinite(value);
    el.textContent = valid ? `${value.toFixed(1)} ms` : "—";
    if (colorize) {
      el.classList.toggle("is-ok", valid && value < TTFAB_TARGET_MS);
      el.classList.toggle("is-warn", valid && value >= TTFAB_TARGET_MS);
    }
  }

  function formatSplit(label, entry) {
    const value = entry.metric ? entry.metric.p50 : null;
    if (!entry.count || typeof value !== "number" || !Number.isFinite(value)) {
      return `${label} P50 — · n = ${entry.count}`;
    }
    return `${label} P50 ${value.toFixed(1)} ms · n = ${entry.count}`;
  }

  function updateLatencyHud(data) {
    setBar("wf-vad", "val-vad", data.vad_ms);
    setBar("wf-eou", "val-eou", data.eou_ms);
    setBar("wf-vlm", "val-vlm", data.vlm_ttft_ms);
    setBar("wf-opener", "val-opener", data.opener_ms);
    setBar("wf-tts", "val-tts", data.tts_ttfa_ms);
    setBar("wf-ttfab", "val-ttfab", data.ttfab_ms);

    const ttfab = data.ttfab_ms;
    const hasTtfab = typeof ttfab === "number" && Number.isFinite(ttfab);
    valTtfab.classList.toggle("is-ok", hasTtfab && ttfab < TTFAB_TARGET_MS);
    valTtfab.classList.toggle("is-warn", hasTtfab && ttfab >= TTFAB_TARGET_MS);

    waterfallImageTag.classList.toggle("hidden", !data.image_attached);
    waterfallThinkingTag.classList.toggle("hidden", !data.thinking);

    const metrics = data.summary && data.summary.metrics;
    const ttfabEntry = statEntry(metrics, "ttfab_ms");
    const bargeEntry = statEntry(metrics, "barge_in_cutoff_ms");
    const textEntry = statEntry(metrics, "ttfab_text_ms");
    const imageEntry = statEntry(metrics, "ttfab_image_ms");
    const thinkingEntry = statEntry(metrics, "ttfab_thinking_ms");

    statTtfabN.textContent = `n = ${ttfabEntry.count}`;
    setStat("stat-ttfab-p50", ttfabEntry, "p50", true);
    setStat("stat-ttfab-p90", ttfabEntry, "p90");
    setStat("stat-ttfab-p95", ttfabEntry, "p95");
    statTtfabText.textContent = formatSplit("Voice-only", textEntry);
    statTtfabImage.textContent = formatSplit("With image", imageEntry);
    statTtfabThinking.textContent = formatSplit("Thinking", thinkingEntry);
    statTtfabThinking.classList.toggle("hidden", !thinkingEntry.count);

    statBargeN.textContent = `n = ${bargeEntry.count}`;
    setStat("stat-barge-p50", bargeEntry, "p50");
    setStat("stat-barge-p95", bargeEntry, "p95");
  }

  // ---------------------------------------------------------------------------
  // Connect / teardown
  // ---------------------------------------------------------------------------

  async function connect() {
    if (connected || connecting || !backendReady) return;
    connecting = true;
    refreshConnectButton();
    // The source cannot change mid-connect; setConnectedUI restores it on failure/disconnect.
    sourceSelect.disabled = true;
    videoFileInput.disabled = true;
    setConnBadge("CONNECTING", "connecting");

    try {
      await acquireMedia();
      await setupPlayback();
      await setupCapture();

      if (transportSelect.value === "webrtc") await connectWebRTC();
      else await connectWebSocket();

      setConnectedUI(true);
      setConnBadge(`LIVE · ${transportSelect.value === "webrtc" ? "WEBRTC" : "WS"}`, "live");

      sendJsonControl({ type: "set_barge_in_sensitivity", mode: bargeInSelect.value });
      sendJsonControl({ type: "set_speaker_safe", enabled: Boolean(speakerSafeToggle.checked) });
      sendJsonControl({ type: "set_thinking_level", level: thinkingSelect.value });
      sendJsonControl({ type: "set_overlay", geometry: document.visibilityState === "visible" });
      startVideoFramePump();
      sendJsonControl({ type: "start_interview" }); // agent greets automatically
      if (settingsDetails.open) settingsDetails.open = false;
    } catch (err) {
      console.error("Connection failed:", err);
      await teardown();
      setConnectedUI(false);
      setAgentStatePill("IDLE");
      setConnBadge("ERROR", "error");
    } finally {
      connecting = false;
      refreshConnectButton();
    }
  }

  async function teardown() {
    if (videoTimer) {
      clearInterval(videoTimer);
      videoTimer = null;
    }
    if (ws) {
      ws.onclose = null;
      ws.onmessage = null;
      ws.close();
      ws = null;
    }
    if (rtcDataChannel) {
      rtcDataChannel.onclose = null;
      rtcDataChannel.onmessage = null;
      rtcDataChannel.close();
      rtcDataChannel = null;
    }
    if (rtcPc) {
      rtcPc.onconnectionstatechange = null;
      rtcPc.close();
      rtcPc = null;
    }
    if (captureNode) {
      captureNode.port.onmessage = null;
      try { captureNode.disconnect(); } catch (_) {}
      captureNode = null;
    }
    if (fileAudioSource) {
      try { fileAudioSource.disconnect(); } catch (_) {}
    }
    // The clip's graph is kept for the page (its media element source cannot be re-created);
    // the mic graph is per session.
    if (captureCtx && captureCtx !== fileAudioCtx) {
      await captureCtx.close().catch(() => {});
    }
    captureCtx = null;
    if (playbackNode) {
      playbackNode.port.onmessage = null;
      try { playbackNode.disconnect(); } catch (_) {}
      playbackNode = null;
    }
    playbackMixDest = null;
    if (playbackCtx) {
      await playbackCtx.close().catch(() => {});
      playbackCtx = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    webcamVideo.srcObject = null;
    cancelFilePause();
    if (selectedSource() === SOURCE_FILE && videoFileUrl) {
      // Leave the clip as a silent preview; the next Connect restarts it from the top.
      webcamVideo.pause();
      webcamVideo.muted = true;
      try {
        webcamVideo.currentTime = 0;
      } catch (_) {}
      videoStage.classList.add("has-video");
    } else {
      // Never leave the clip reachable from the camera element: srcObject=null would fall back
      // to a stale src attribute. The blob URL is kept for a later switch to the file source.
      webcamVideo.removeAttribute("src");
      webcamVideo.load();
      videoStage.classList.remove("has-video");
    }
    faceCtx.clearRect(0, 0, faceOverlay.width, faceOverlay.height);

    trackerTarget = null;
    trackerSmooth = null;
    lastMicDomAt = 0;
    lastVadDomAt = 0;
    lastFaceDomAt = 0;
    micMeterFill.style.width = "0%";
    micRmsText.textContent = "0.000";

    window.AgentAvatarHooks.onAgentRms(0);
    window.AgentAvatarHooks.onFaceState(null);
    resetFaceHud();
  }

  async function disconnect() {
    await teardown();
    setConnectedUI(false);
    setAgentStatePill("IDLE");
    setConnBadge(backendReady ? "READY" : "OFFLINE", backendReady ? "ready" : "");
  }

  // ---------------------------------------------------------------------------
  // Visualizers (face overlay + VAD sparkline)
  // ---------------------------------------------------------------------------

  function renderVisualizers(now) {
    if (trackerSmooth && lastFreshFaceAt && now - lastFreshFaceAt > OVERLAY_CLEAR_MS) {
      // No fresh pose for a while: clear the canvas instead of leaving a stale box on live video.
      trackerTarget = null;
      trackerSmooth = null;
    }
    stepFaceTrackerSmoothing();
    if (trackerSmooth) drawFaceOverlay(trackerSmooth, now);
    else faceCtx.clearRect(0, 0, faceOverlay.width, faceOverlay.height);

    const vw = vadCanvas.width;
    const vh = vadCanvas.height;
    vadCtx.clearRect(0, 0, vw, vh);

    vadCtx.strokeStyle = "#1b1b20";
    vadCtx.lineWidth = 1;
    vadCtx.beginPath();
    vadCtx.moveTo(0, vh * 0.5 + 0.5);
    vadCtx.lineTo(vw, vh * 0.5 + 0.5);
    vadCtx.stroke();

    const barW = vw / vadHistory.length;
    for (let i = 0; i < vadHistory.length; i++) {
      const prob = vadHistory[i];
      const barH = Math.max(1, prob * (vh - 10));
      vadCtx.fillStyle = prob >= 0.5 ? "#7aa2ff" : "#34343c";
      vadCtx.fillRect(i * barW, vh - barH - 2, Math.max(1, barW - 1), barH);
    }

    requestAnimationFrame(renderVisualizers);
  }
  requestAnimationFrame(renderVisualizers);

  // ---------------------------------------------------------------------------
  // Events
  // ---------------------------------------------------------------------------

  applySourceMode(); // camera source and hidden file controls on load

  btnConnect.addEventListener("click", () => {
    if (connected) disconnect();
    else connect();
  });

  btnMute.addEventListener("click", () => {
    if (!connected) return;
    muted = !muted;
    btnMute.textContent = muted ? "Unmute" : "Mute";
    btnMute.classList.toggle("is-active", muted);
    if (captureNode) captureNode.port.postMessage({ type: "set_muted", muted });
  });

  btnClearLog.addEventListener("click", () => {
    transcriptLog.replaceChildren();
    transcriptNodes.clear();
    liveUserNode = null;
  });

  sourceSelect.addEventListener("change", applySourceMode);

  videoFileInput.addEventListener("change", previewVideoFile);

  pauseFileToggle.addEventListener("change", () => {
    if (!pauseFileToggle.checked) resumeFileNow();
    else if (currentAgentState === "AGENT_SPEAKING") pauseFileForAgent();
  });

  bargeInSelect.addEventListener("change", () => {
    if (connected) sendJsonControl({ type: "set_barge_in_sensitivity", mode: bargeInSelect.value });
  });

  thinkingSelect.addEventListener("change", () => {
    if (connected) sendJsonControl({ type: "set_thinking_level", level: thinkingSelect.value });
  });

  speakerSafeToggle.addEventListener("change", () => {
    if (connected) {
      sendJsonControl({
        type: "set_speaker_safe",
        enabled: Boolean(speakerSafeToggle.checked),
      });
    }
  });

  textTurnForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = textPromptInput.value.trim();
    if (!text || !connected) return;
    textPromptInput.value = "";
    sendJsonControl({ type: "text_turn", text, epoch: activeEpoch });
  });

  document.addEventListener("click", (event) => {
    if (settingsDetails.open && !settingsDetails.contains(event.target)) {
      settingsDetails.open = false;
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && settingsDetails.open) settingsDetails.open = false;
  });

  document.addEventListener("visibilitychange", () => {
    // A hidden camera panel needs no landmark geometry: keep face_state to the scalar chips.
    if (connected) {
      sendJsonControl({ type: "set_overlay", geometry: document.visibilityState === "visible" });
    }
  });
})();
