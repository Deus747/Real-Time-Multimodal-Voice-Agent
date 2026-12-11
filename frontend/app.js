/**
 * Real-Time Multimodal Voice Agent Frontend Controller.
 * - Supports primary WebRTC (aiortc + RTCDataChannel) and Binary WebSocket fallback.
 * - Manages 16kHz capture AudioWorklet + 24kHz playback AudioWorklet (epoch guard & flush).
 * - Exposes window.AgentAvatarHooks for Wave 3 interactive 2D Avatar integration.
 */
(() => {
  "use strict";

  const MSG_AUDIO_IN = 0x01;
  const MSG_VIDEO_IN = 0x02;
  const MSG_AUDIO_OUT = 0x11;

  // DOM Elements
  const btnConnect = document.getElementById("btn-connect");
  const btnStartInterview = document.getElementById("btn-start-interview");
  const autoGreetToggle = document.getElementById("auto-greet-toggle");
  const btnMute = document.getElementById("btn-mute");
  const btnBargeIn = document.getElementById("btn-barge-in");
  const btnClearLog = document.getElementById("btn-clear-log");
  const transportSelect = document.getElementById("transport-select");
  const engineSelect = document.getElementById("engine-select");
  const bargeInSelect = document.getElementById("barge-in-select");
  const speakerSafeToggle = document.getElementById("speaker-safe-toggle");
  const deepseekReadyBadge = document.getElementById("deepseek-ready-badge");
  const connBadge = document.getElementById("conn-badge");
  const connDot = document.getElementById("connection-dot");
  const micMeterFill = document.getElementById("mic-meter-fill");
  const micRmsText = document.getElementById("mic-rms-text");

  const webcamVideo = document.getElementById("webcam-video");
  const faceOverlay = document.getElementById("face-overlay");
  const faceCtx = faceOverlay.getContext("2d");

  const vadCanvas = document.getElementById("vad-canvas");
  const vadCtx = vadCanvas.getContext("2d");

  const transcriptLog = document.getElementById("transcript-log");
  const textTurnForm = document.getElementById("text-turn-form");
  const textPromptInput = document.getElementById("text-prompt-input");

  const cloudDrawer = document.getElementById("cloud-drawer");
  const btnCloudDrawer = document.getElementById("btn-cloud-drawer");
  const btnCloseCloud = document.getElementById("btn-close-cloud");
  const btnSaveCloud = document.getElementById("btn-save-cloud");
  const cloudKeyPill = document.getElementById("cloud-key-pill");
  const cloudBaseUrlInput = document.getElementById("cloud-base-url");
  const cloudModelInput = document.getElementById("cloud-model");
  const cloudReasoningSelect = document.getElementById("cloud-reasoning-effort");
  const cloudVoiceSelect = document.getElementById("cloud-voice-select");
  const cloudApiKeyInput = document.getElementById("cloud-api-key");
  const cloudVisionToggle = document.getElementById("cloud-vision-enabled");

  // State
  let connected = false;
  let connecting = false;
  let muted = false;
  let activeEpoch = 0;
  let currentPlayedMs = 0;
  let currentAgentRms = 0;
  let currentAgentState = "IDLE";
  let currentFaceState = null;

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
  let videoSendCanvas = document.createElement("canvas");
  let videoSendCtx = videoSendCanvas.getContext("2d");

  const vadHistory = new Array(120).fill(0);
  const transcriptNodes = new Map(); // epoch -> DOM element
  let userSelectedEngine = false;
  let trackerTarget = null;
  let trackerSmooth = null;
  let lastRmsDomAt = 0;
  let lastVadDomAt = 0;
  let lastFaceDomAt = 0;
  let lastMicDomAt = 0;
  const DOM_THROTTLE_MS = 66; // ~15Hz DOM updates keep 60fps Canvas crisp

  // Global Wave 3 Avatar Hooks
  const avatarListeners = {
    onAgentRms: [],
    onFaceState: [],
    onAgentState: [],
  };

  window.AgentAvatarHooks = {
    onAgentRms(rms) {
      currentAgentRms = rms;
      avatarListeners.onAgentRms.forEach((fn) => fn(rms));
    },
    onFaceState(faceState) {
      currentFaceState = faceState;
      avatarListeners.onFaceState.forEach((fn) => fn(faceState));
    },
    onAgentState(state) {
      currentAgentState = state;
      avatarListeners.onAgentState.forEach((fn) => fn(state));
    },
    subscribe(hookName, fn) {
      if (avatarListeners[hookName]) {
        avatarListeners[hookName].push(fn);
      }
    },
  };

  window.AgentRecorderBridge = {
    getSnapshot() {
      return {
        connected,
        engine: engineSelect ? engineSelect.value : "simulation",
        bargeInMode: bargeInSelect ? bargeInSelect.value : "balanced",
        activeEpoch,
        agentState: currentAgentState,
        agentRms: currentAgentRms,
        faceState: currentFaceState,
        micStream: mediaStream,
        playbackMixStream: playbackMixDest ? playbackMixDest.stream : null,
      };
    },
  };

  function setConnectionUI(isConnected, label) {
    connected = isConnected;
    connBadge.textContent = label;
    connBadge.className = `pill ${isConnected ? "pill-ok" : "pill-muted"}`;
    connDot.classList.toggle("connected", isConnected);
    btnConnect.textContent = isConnected ? "Disconnect" : "Connect";
    if (btnStartInterview) btnStartInterview.disabled = !isConnected;
    btnMute.disabled = !isConnected;
    btnBargeIn.disabled = !isConnected;
  }

  function sendJsonControl(payload) {
    const raw = JSON.stringify(payload);
    if (rtcDataChannel && rtcDataChannel.readyState === "open") {
      rtcDataChannel.send(raw);
    } else if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(raw);
    }
  }

  function sendBinaryFrame(typeByte, epoch, payloadBytes) {
    const buf = new Uint8Array(5 + payloadBytes.byteLength);
    buf[0] = typeByte;
    const view = new DataView(buf.buffer);
    view.setUint32(1, epoch, true);
    buf.set(new Uint8Array(payloadBytes), 5);

    if (rtcDataChannel && rtcDataChannel.readyState === "open") {
      rtcDataChannel.send(buf.buffer);
    } else if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(buf.buffer);
    }
  }

  async function setupAudioWorklets() {
    playbackCtx = new AudioContext({ latencyHint: "interactive" });
    await playbackCtx.audioWorklet.addModule("/worklets/playback-processor.js");
    playbackNode = new AudioWorkletNode(playbackCtx, "playback-processor");
    playbackNode.connect(playbackCtx.destination);
    if (typeof playbackCtx.createMediaStreamDestination === "function") {
      playbackMixDest = playbackCtx.createMediaStreamDestination();
      playbackNode.connect(playbackMixDest);
    }
    playbackNode.port.postMessage({ type: "set_epoch", epoch: activeEpoch });

    playbackNode.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "rms") {
        currentPlayedMs = msg.playedMs;
        window.AgentAvatarHooks.onAgentRms(msg.rms);
        const now = performance.now();
        if (now - lastRmsDomAt >= DOM_THROTTLE_MS) {
          lastRmsDomAt = now;
          document.getElementById("rms-badge").textContent = `RMS: ${msg.rms.toFixed(2)}`;
          document.getElementById("played-ms-badge").textContent = `Played: ${Math.round(msg.playedMs)} ms`;
        }
      } else if (msg.type === "ack") {
        currentPlayedMs = msg.playedMs;
        sendJsonControl({ type: "playback_ack", epoch: msg.epoch, played_ms: msg.playedMs });
      } else if (msg.type === "flushed") {
        currentPlayedMs = msg.playedMs;
      }
    };

    if (mediaStream) {
      captureCtx = new AudioContext();
      await captureCtx.audioWorklet.addModule("/worklets/capture-processor.js");
      const src = captureCtx.createMediaStreamSource(mediaStream);
      captureNode = new AudioWorkletNode(captureCtx, "capture-processor");
      src.connect(captureNode);
      captureNode.port.onmessage = (ev) => {
        if (ev.data && ev.data.type === "audio_frame") {
          const buf = ev.data.pcm16;
          const now = performance.now();
          if (micMeterFill && now - lastMicDomAt >= 50) {
            lastMicDomAt = now;
            const samples = new Int16Array(buf);
            let sumSq = 0;
            for (let i = 0; i < samples.length; i += 2) {
              const s = samples[i] / 32768.0;
              sumSq += s * s;
            }
            const rms = samples.length > 0 ? Math.sqrt(sumSq / Math.ceil(samples.length / 2)) : 0;
            const pct = Math.min(100, Math.round(rms * 420));
            micMeterFill.style.width = `${pct}%`;
            if (micRmsText) micRmsText.textContent = rms.toFixed(3);
          }
          sendBinaryFrame(MSG_AUDIO_IN, activeEpoch, buf);
        }
      };
    }
  }

  function startVideoFramePump() {
    videoSendCanvas.width = 384;
    videoSendCanvas.height = 384;
    let videoEncodingBusy = false;
    videoTimer = setInterval(() => {
      if (!connected || videoEncodingBusy || !webcamVideo.videoWidth) return;
      videoEncodingBusy = true;
      videoSendCtx.drawImage(webcamVideo, 0, 0, 384, 384);
      videoSendCanvas.toBlob(
        (blob) => {
          if (!blob || !connected) {
            videoEncodingBusy = false;
            return;
          }
          blob.arrayBuffer().then((arr) => {
            sendBinaryFrame(MSG_VIDEO_IN, activeEpoch, arr);
            videoEncodingBusy = false;
          }).catch(() => {
            videoEncodingBusy = false;
          });
        },
        "image/jpeg",
        0.68
      );
    }, 220); // ~4.5fps async JPEG pump keeps 60fps canvas & avatar stutter-free
  }

  async function connectWebSocket() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/stream?profile=${encodeURIComponent(engineSelect.value)}`;
    ws = new WebSocket(url);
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

    const dcReady = new Promise((resolve) => {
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
        profile: engineSelect.value,
      }),
    });
    if (!resp.ok) {
      throw new Error(`WebRTC offer failed (${resp.status}); switch to WebSocket fallback`);
    }
    const answer = await resp.json();
    await rtcPc.setRemoteDescription(new RTCSessionDescription(answer));
    await dcReady;
  }

  function handleServerMessage(event) {
    if (event.data instanceof ArrayBuffer) {
      const view = new DataView(event.data);
      if (view.byteLength < 13) return;
      const msgType = view.getUint8(0);
      if (msgType === MSG_AUDIO_OUT) {
        const epoch = view.getUint32(1, true);
        if (epoch !== activeEpoch) {
          // Drop stale zombie audio packet immediately
          return;
        }
        const pcmBytes = event.data.slice(13);
        if (playbackNode) {
          playbackNode.port.postMessage(
            { type: "audio_chunk", epoch, pcm24k: pcmBytes },
            [pcmBytes]
          );
        }
      }
      return;
    }

    try {
      const data = JSON.parse(event.data);
      routeJsonMessage(data);
    } catch (_) {
      // Ignore malformed JSON
    }
  }

  function routeJsonMessage(data) {
    switch (data.type) {
      case "epoch_sync":
        if (typeof data.epoch === "number" && data.epoch !== activeEpoch) {
          activeEpoch = data.epoch;
          document.getElementById("epoch-badge").textContent = `Epoch: ${activeEpoch}`;
          if (playbackNode) {
            playbackNode.port.postMessage({ type: "set_epoch", epoch: activeEpoch });
          }
        }
        break;

      case "vad":
        updateVadHud(data);
        break;

      case "face_state":
        updateFaceHud(data);
        break;

      case "speaker_id":
        document.getElementById("speaker-badge").textContent =
          `Speaker: ${data.status} (${Number(data.score || 0).toFixed(2)})`;
        break;

      case "keyframe":
        updateKeyframeStrip(data);
        break;

      case "transcript":
        updateTranscript(data);
        break;

      case "user_transcript":
        updateTranscript({
          role: "user",
          epoch: data.epoch || activeEpoch,
          text: data.text || "",
          is_delta: false,
          interrupted: false,
        });
        break;

      case "stream_end":
        if (playbackNode) {
          playbackNode.port.postMessage({ type: "stream_end", epoch: data.epoch });
        }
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
    }
  }

  function setAgentStatePill(state) {
    const el = document.getElementById("agent-state-pill");
    el.textContent = state;
    const cls =
      state === "AGENT_SPEAKING"
        ? "pill-ok"
        : state === "BARGE_IN"
        ? "pill-danger"
        : state === "USER_SPEAKING"
        ? "pill-accent"
        : "pill-muted";
    el.className = `pill ${cls}`;
    window.AgentAvatarHooks.onAgentState(state);
  }

  function updateVadHud(data) {
    const prob = Number(data.probability || 0);
    vadHistory.push(prob);
    if (vadHistory.length > 120) vadHistory.shift();

    const now = performance.now();
    if (now - lastVadDomAt < DOM_THROTTLE_MS) return;
    lastVadDomAt = now;

    document.getElementById("kpi-vad-prob").textContent = prob.toFixed(2);
    const pill = document.getElementById("vad-state-pill");
    pill.textContent = data.state || "IDLE";
    pill.className = `pill ${data.is_speech ? "pill-accent" : "pill-muted"}`;
  }

  function updateFaceHud(data) {
    trackerTarget = data;
    window.AgentAvatarHooks.onFaceState(data);

    const now = performance.now();
    if (now - lastFaceDomAt < DOM_THROTTLE_MS) return;
    lastFaceDomAt = now;

    const present = Boolean(data.face_present);
    const badge = document.getElementById("face-present-badge");
    badge.textContent = present ? "FACE LOCKED" : "NO FACE";
    badge.className = `pill ${present ? "pill-ok" : "pill-muted"}`;

    document.getElementById("gaze-badge").textContent = `Gaze: ${data.gaze_direction || "user_away"}`;
    document.getElementById("mouth-badge").textContent = `Mouth: ${data.mouth_state || "mouth_closed"}`;
    document.getElementById("pose-yaw").textContent = `${Number(data.yaw || 0).toFixed(1)}°`;
    document.getElementById("pose-pitch").textContent = `${Number(data.pitch || 0).toFixed(1)}°`;
    document.getElementById("pose-roll").textContent = `${Number(data.roll || 0).toFixed(1)}°`;
    document.getElementById("pose-mar").textContent =
      `${Number(data.mar || 0).toFixed(2)} / ${Number(data.jaw_open || 0).toFixed(2)}`;
  }

  function lerpVal(a, b, t) {
    return a + (b - a) * t;
  }

  function lerpPt(a, b, t) {
    if (!a) return b ? [b[0], b[1]] : null;
    if (!b) return [a[0], a[1]];
    return [lerpVal(a[0], b[0], t), lerpVal(a[1], b[1], t)];
  }

  function lerpBox(a, b, t) {
    if (!a) return b ? [...b] : null;
    if (!b) return [...a];
    return [lerpVal(a[0], b[0], t), lerpVal(a[1], b[1], t), lerpVal(a[2], b[2], t), lerpVal(a[3], b[3], t)];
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

    // Match CSS object-fit: cover cropping if camera native aspect differs from 4:3 canvas
    const vw = webcamVideo.videoWidth;
    const vh = webcamVideo.videoHeight;
    if (vw > 0 && vh > 0) {
      const videoAspect = vw / vh;
      const canvasAspect = cw / ch;
      if (Math.abs(videoAspect - canvasAspect) > 0.02) {
        if (videoAspect > canvasAspect) {
          const scale = videoAspect / canvasAspect;
          u = (u - 0.5) * scale + 0.5;
        } else {
          const scale = canvasAspect / videoAspect;
          v = (v - 0.5) * scale + 0.5;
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

    const mirrored = getComputedStyle(webcamVideo).transform !== "none";

    if (!data.face_present) {
      // Rose searching reticles when face is absent
      if (mediaStream) {
        faceCtx.save();
        faceCtx.strokeStyle = "rgba(251, 113, 133, 0.75)";
        faceCtx.lineWidth = 2;
        const pad = 42;
        const len = 24;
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
        faceCtx.fillStyle = "rgba(251, 113, 133, 0.9)";
        faceCtx.font = "600 12px Consolas, monospace";
        faceCtx.fillText("SCANNING FACE...", pad + 8, pad + 18);
        faceCtx.restore();
      }
      return;
    }

    const mouthActive = data.mouth_state === "actively_speaking" || data.mouth_state === "mouth_open";
    const lookingAtCam = data.gaze_direction === "looking_at_camera";
    const primaryColor = mouthActive ? "#34d399" : lookingAtCam ? "#38bdf8" : "#fbbf24";

    faceCtx.save();

    // 1) Subtle key facial landmark dots
    if (Array.isArray(data.landmarks_subset) && data.landmarks_subset.length > 0) {
      faceCtx.fillStyle = "rgba(148, 163, 184, 0.55)";
      data.landmarks_subset.forEach((pt) => {
        const [x, y] = mapTrackerPoint(pt[0], pt[1], mirrored);
        faceCtx.beginPath();
        faceCtx.arc(x, y, 1.8, 0, Math.PI * 2);
        faceCtx.fill();
      });
    }

    // 2) Corner-bracket bounding box locked to bbox
    if (Array.isArray(data.bbox) && data.bbox.length === 4) {
      const [xA, yA] = mapTrackerPoint(data.bbox[0], data.bbox[1], mirrored);
      const [xB, yB] = mapTrackerPoint(data.bbox[2], data.bbox[3], mirrored);
      const x1 = Math.min(xA, xB) - 10;
      const y1 = Math.min(yA, yB) - 12;
      const x2 = Math.max(xA, xB) + 10;
      const y2 = Math.max(yA, yB) + 10;
      const bLen = Math.max(14, Math.min(28, (x2 - x1) * 0.16));

      faceCtx.strokeStyle = primaryColor;
      faceCtx.shadowColor = primaryColor;
      faceCtx.shadowBlur = 8;
      faceCtx.lineWidth = 2.5;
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

      // Mini HUD tag on top-left corner of face box
      faceCtx.font = "600 11px Consolas, monospace";
      const tagText = mouthActive ? "SPEAKING" : lookingAtCam ? "GAZE LOCK" : "AWAY";
      faceCtx.fillStyle = "rgba(8, 12, 20, 0.78)";
      faceCtx.fillRect(x1, Math.max(4, y1 - 18), 76, 15);
      faceCtx.fillStyle = primaryColor;
      faceCtx.fillText(tagText, x1 + 5, Math.max(15, y1 - 7));
    }

    // 3) Eye & iris tracking crosshairs
    const drawEyeCrosshair = (eyePt, irisPt) => {
      if (!eyePt && !irisPt) return;
      const target = irisPt || eyePt;
      const [ix, iy] = mapTrackerPoint(target[0], target[1], mirrored);
      if (eyePt) {
        const [ex, ey] = mapTrackerPoint(eyePt[0], eyePt[1], mirrored);
        faceCtx.strokeStyle = "rgba(56, 189, 248, 0.65)";
        faceCtx.lineWidth = 1.25;
        faceCtx.beginPath();
        faceCtx.arc(ex, ey, 10, 0, Math.PI * 2);
        faceCtx.stroke();
      }
      faceCtx.strokeStyle = "#38bdf8";
      faceCtx.lineWidth = 1.5;
      faceCtx.beginPath();
      faceCtx.moveTo(ix - 5, iy);
      faceCtx.lineTo(ix + 5, iy);
      faceCtx.moveTo(ix, iy - 5);
      faceCtx.lineTo(ix, iy + 5);
      faceCtx.stroke();
      faceCtx.fillStyle = "#e0f2fe";
      faceCtx.beginPath();
      faceCtx.arc(ix, iy, 2, 0, Math.PI * 2);
      faceCtx.fill();
    };
    drawEyeCrosshair(data.left_eye, data.left_iris);
    drawEyeCrosshair(data.right_eye, data.right_iris);

    // 4) Live 3D head-pose / gaze direction vector arrow projecting from nose_tip
    const anchor = data.nose_tip || [0.5, 0.5];
    const [nx, ny] = mapTrackerPoint(anchor[0], anchor[1], mirrored);
    const yawSign = mirrored ? -1 : 1;
    const dx = Math.sin((Number(data.yaw || 0) * yawSign * Math.PI) / 180) * 68;
    const dy = -Math.sin((Number(data.pitch || 0) * Math.PI) / 180) * 68;
    const tx = nx + dx;
    const ty = ny + dy;

    faceCtx.strokeStyle = primaryColor;
    faceCtx.lineWidth = 2.2;
    faceCtx.beginPath();
    faceCtx.moveTo(nx, ny);
    faceCtx.lineTo(tx, ty);
    faceCtx.stroke();

    const ang = Math.atan2(ty - ny, tx - nx);
    if (Math.hypot(dx, dy) > 6) {
      faceCtx.fillStyle = primaryColor;
      faceCtx.beginPath();
      faceCtx.moveTo(tx, ty);
      faceCtx.lineTo(tx - 8 * Math.cos(ang - 0.45), ty - 8 * Math.sin(ang - 0.45));
      faceCtx.lineTo(tx - 8 * Math.cos(ang + 0.45), ty - 8 * Math.sin(ang + 0.45));
      faceCtx.closePath();
      faceCtx.fill();
    }

    // 5) Live lip polygon + mouth bounding box + jaw-open meter bar
    const pulse = mouthActive ? 0.65 + 0.35 * Math.sin((now || 0) * 0.015) : 0.7;
    const mouthColor = mouthActive ? `rgba(52, 211, 153, ${pulse})` : "rgba(100, 116, 139, 0.75)";

    if (Array.isArray(data.mouth_points) && data.mouth_points.length >= 3) {
      faceCtx.strokeStyle = mouthColor;
      faceCtx.lineWidth = mouthActive ? 2 : 1.3;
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
      faceCtx.lineWidth = 1.25;
      faceCtx.strokeRect(mx1, my1, mw, mh);

      // Vertical jaw_open meter bar next to mouth box
      const barX = mx1 + mw + 5;
      const barH = Math.max(18, mh);
      const jawFill = Math.max(0, Math.min(1, Number(data.jaw_open || 0) * 1.8));
      faceCtx.fillStyle = "rgba(15, 23, 42, 0.85)";
      faceCtx.fillRect(barX, my1, 4, barH);
      faceCtx.fillStyle = mouthActive ? "#34d399" : "#64748b";
      const fillH = jawFill * barH;
      faceCtx.fillRect(barX, my1 + barH - fillH, 4, fillH);
    }

    faceCtx.restore();
  }

  function updateKeyframeStrip(data) {
    document.getElementById("kpi-drop-pct").textContent = `${Number(data.drop_rate_pct || 0).toFixed(1)}%`;
    document.getElementById("kpi-token-savings").textContent = `${Number(data.token_savings_pct || 0).toFixed(1)}%`;
    document.getElementById("visual-savings-pill").textContent =
      `Tokens Saved: ${Number(data.token_savings_pct || 0).toFixed(1)}%`;
    document.getElementById("kpi-frames-ratio").textContent =
      `${data.frames_kept || 0} / ${data.frames_received || 0}`;

    if (data.jpeg_b64) {
      const strip = document.getElementById("keyframe-strip");
      const empty = strip.querySelector(".empty-state");
      if (empty) empty.remove();

      const item = document.createElement("div");
      item.className = "keyframe-item";
      const img = document.createElement("img");
      img.src = `data:image/jpeg;base64,${data.jpeg_b64}`;
      const cap = document.createElement("span");
      cap.textContent = `#${data.frame_id} dH:${data.dhash_distance}`;
      item.appendChild(img);
      item.appendChild(cap);
      strip.prepend(item);
      while (strip.children.length > 5) {
        strip.removeChild(strip.lastChild);
      }
    }
  }

  function updateTranscript(data) {
    const key = `${data.role}:${data.epoch}`;
    let node = transcriptNodes.get(key);
    if (!node) {
      node = document.createElement("div");
      node.className = `msg ${data.role === "user" ? "msg-user" : "msg-assistant"}`;
      const roleEl = document.createElement("div");
      roleEl.className = "msg-role";
      roleEl.textContent = `${data.role} · epoch ${data.epoch}`;
      const bodyEl = document.createElement("div");
      bodyEl.className = "msg-body";
      node.appendChild(roleEl);
      node.appendChild(bodyEl);
      transcriptLog.appendChild(node);
      transcriptNodes.set(key, node);
    }

    const bodyEl = node.querySelector(".msg-body");
    if (data.is_delta) {
      bodyEl.textContent += data.text || "";
    } else {
      bodyEl.textContent = data.text || "";
    }

    if (data.interrupted) {
      node.classList.add("msg-interrupted");
    }
    transcriptLog.scrollTop = transcriptLog.scrollHeight;
  }

  function handleServerBargeIn(data) {
    if (typeof data.epoch === "number" && data.epoch > activeEpoch) {
      activeEpoch = data.epoch;
      document.getElementById("epoch-badge").textContent = `Epoch: ${activeEpoch}`;
      if (playbackNode) {
        playbackNode.port.postMessage({ type: "flush", epoch: activeEpoch });
      }
    }
    if (typeof data.suppressed_false_barge_in === "number") {
      document.getElementById("kpi-suppressed").textContent = String(data.suppressed_false_barge_in);
    }
    if (typeof data.cutoff_latency_ms === "number" && data.stage === 1) {
      document.getElementById("kpi-last-cutoff").textContent = `${data.cutoff_latency_ms.toFixed(1)} ms`;
    }
    setAgentStatePill("BARGE_IN");
  }

  function updateLatencyHud(data) {
    const setBar = (barId, valId, ms, maxMs) => {
      if (typeof ms !== "number") return;
      document.getElementById(valId).textContent = `${ms.toFixed(1)} ms`;
      const pct = Math.max(2, Math.min(100, (ms / maxMs) * 100));
      document.getElementById(barId).style.width = `${pct}%`;
    };
    setBar("wf-vad", "val-vad", data.vad_ms, 50);
    setBar("wf-eou", "val-eou", data.eou_ms, 150);
    setBar("wf-vlm", "val-vlm", data.vlm_ttft_ms, 350);
    setBar("wf-tts", "val-tts", data.tts_ttfa_ms, 300);
    setBar("wf-ttfab", "val-ttfab", data.ttfab_ms, 600);

    const metrics = data.summary && data.summary.metrics;
    if (metrics) {
      if (metrics.ttfab_ms) {
        document.getElementById("kpi-ttfab-p").textContent =
          `${metrics.ttfab_ms.p50.toFixed(1)} / ${metrics.ttfab_ms.p95.toFixed(1)} ms`;
      }
      if (metrics.barge_in_cutoff_ms) {
        document.getElementById("kpi-barge-p").textContent =
          `${metrics.barge_in_cutoff_ms.p50.toFixed(1)} / ${metrics.barge_in_cutoff_ms.p95.toFixed(1)} ms`;
      }
    }
  }

  function triggerClientBargeIn() {
    const prevEpoch = activeEpoch;
    activeEpoch += 1;
    document.getElementById("epoch-badge").textContent = `Epoch: ${activeEpoch}`;
    if (playbackNode) {
      playbackNode.port.postMessage({ type: "flush", epoch: activeEpoch });
    }
    sendJsonControl({
      type: "barge_in",
      epoch: prevEpoch,
      new_epoch: activeEpoch,
      played_ms: currentPlayedMs,
    });
    setAgentStatePill("BARGE_IN");
  }

  function updateCloudUI(cloudInfo) {
    if (!cloudInfo) return;
    if (cloudInfo.base_url && cloudBaseUrlInput) {
      cloudBaseUrlInput.value = cloudInfo.base_url;
    }
    if (cloudInfo.model && cloudModelInput) {
      cloudModelInput.value = cloudInfo.model;
    }
    if (cloudInfo.reasoning_effort && cloudReasoningSelect) {
      cloudReasoningSelect.value = cloudInfo.reasoning_effort;
    }
    if (typeof cloudInfo.vision_enabled === "boolean" && cloudVisionToggle) {
      cloudVisionToggle.checked = cloudInfo.vision_enabled;
    }
    if (cloudVoiceSelect && cloudInfo.tts_backend) {
      const val =
        cloudInfo.tts_backend === "piper"
          ? "piper:en_US-ryan-medium"
          : `kokoro:${cloudInfo.tts_voice || "am_michael"}`;
      const hasVoiceOpt = Array.from(cloudVoiceSelect.options).some((o) => o.value === val);
      if (hasVoiceOpt) cloudVoiceSelect.value = val;
    }
    if (deepseekReadyBadge) {
      const configured = Boolean(cloudInfo.api_key_set);
      deepseekReadyBadge.classList.toggle("hidden", !configured);
      deepseekReadyBadge.className = `pill ${configured ? "pill-ok" : "pill-muted hidden"}`;
    }
    if (cloudKeyPill) {
      const configured = Boolean(cloudInfo.api_key_set);
      cloudKeyPill.textContent = configured ? "Key Configured ✓" : "Not Configured";
      cloudKeyPill.className = `pill ${configured ? "pill-ok" : "pill-muted"}`;
    }
  }

  async function syncActiveEngineFromServer() {
    try {
      const resp = await fetch("/api/health");
      if (!resp.ok) return;
      const data = await resp.json();
      if (data && data.cloud_api) {
        updateCloudUI(data.cloud_api);
      }
      if (data && data.active_profile) {
        const mappedProfile =
          data.active_profile === "cloud_api" ? "deepseek_v4" : data.active_profile;
        const hasOption = Array.from(engineSelect.options).some(
          (opt) => opt.value === mappedProfile
        );
        if (hasOption) {
          engineSelect.value = mappedProfile;
        }
        connBadge.title = `Active backend profile: ${mappedProfile}`;
        if (!connected) {
          connBadge.textContent = `READY (${mappedProfile.toUpperCase()})`;
        }
      }
    } catch (_) {
      // Ignore transient offline health probe error
    }
  }

  async function connect() {
    if (connecting || connected) return;
    connecting = true;
    setConnectionUI(false, "CONNECTING...");
    if (!userSelectedEngine) {
      await syncActiveEngineFromServer();
    }
    try {
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            sampleRate: 16000,
          },
          video: {
            width: { ideal: 640 },
            height: { ideal: 480 },
            frameRate: { ideal: 15 },
          },
        });
        webcamVideo.srcObject = mediaStream;
      } catch (_) {
        // Allow headless / no-camera text-turn testing gracefully
        mediaStream = null;
      }

      await setupAudioWorklets();
      if (transportSelect.value === "webrtc") {
        await connectWebRTC();
      } else {
        await connectWebSocket();
      }
      setConnectionUI(true, `LIVE (${transportSelect.value.toUpperCase()})`);
      if (bargeInSelect) {
        sendJsonControl({ type: "set_barge_in_sensitivity", mode: bargeInSelect.value });
      }
      if (speakerSafeToggle && speakerSafeToggle.checked) {
        sendJsonControl({ type: "set_speaker_safe", enabled: true });
      }
      if (mediaStream) {
        startVideoFramePump();
      }
      if (autoGreetToggle && autoGreetToggle.checked) {
        sendJsonControl({ type: "start_interview" });
      }
    } catch (err) {
      console.error(err);
      await disconnect();
      connBadge.textContent = "ERROR";
      connBadge.className = "pill pill-danger";
    } finally {
      connecting = false;
    }
  }

  async function disconnect() {
    connected = false;
    muted = false;
    btnMute.textContent = "Mute Mic";
    trackerTarget = null;
    trackerSmooth = null;
    lastRmsDomAt = 0;
    lastVadDomAt = 0;
    lastFaceDomAt = 0;
    lastMicDomAt = 0;
    if (micMeterFill) micMeterFill.style.width = "0%";
    if (micRmsText) micRmsText.textContent = "0.000";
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
    if (captureCtx) {
      await captureCtx.close();
      captureCtx = null;
    }
    if (playbackNode) {
      playbackNode.port.onmessage = null;
      try { playbackNode.disconnect(); } catch (_) {}
      playbackNode = null;
    }
    playbackMixDest = null;
    if (playbackCtx) {
      await playbackCtx.close();
      playbackCtx = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    webcamVideo.srcObject = null;
    setConnectionUI(false, "DISCONNECTED");
    setAgentStatePill("IDLE");
  }

  // Render Loop for VAD Waveform & Smooth 60fps Face Tracker (Avatar rendering is driven by avatar.js)
  function renderVisualizers(now) {
    stepFaceTrackerSmoothing();
    if (trackerSmooth) {
      drawFaceOverlay(trackerSmooth, now || performance.now());
    }

    // VAD Waveform
    const vw = vadCanvas.width;
    const vh = vadCanvas.height;
    vadCtx.clearRect(0, 0, vw, vh);
    vadCtx.strokeStyle = "#1e2d48";
    vadCtx.beginPath();
    vadCtx.moveTo(0, vh * 0.5);
    vadCtx.lineTo(vw, vh * 0.5);
    vadCtx.stroke();

    const barW = vw / vadHistory.length;
    vadHistory.forEach((p, idx) => {
      const barH = Math.max(2, p * (vh - 14));
      vadCtx.fillStyle = p >= 0.5 ? "#38bdf8" : "#475569";
      vadCtx.fillRect(idx * barW, vh - barH - 4, Math.max(2, barW - 1), barH);
    });

    requestAnimationFrame(renderVisualizers);
  }
  requestAnimationFrame(renderVisualizers);

  // Event Listeners
  btnConnect.addEventListener("click", () => {
    if (connected) disconnect();
    else connect();
  });

  btnMute.addEventListener("click", () => {
    muted = !muted;
    btnMute.textContent = muted ? "Unmute Mic" : "Mute Mic";
    if (captureNode) {
      captureNode.port.postMessage({ type: "set_muted", muted });
    }
  });

  btnBargeIn.addEventListener("click", triggerClientBargeIn);

  btnClearLog.addEventListener("click", () => {
    transcriptLog.innerHTML = "";
    transcriptNodes.clear();
  });

  engineSelect.addEventListener("change", async () => {
    userSelectedEngine = true;
    const profile = engineSelect.value;
    if ((profile === "deepseek_v4" || profile === "cloud_api") && cloudDrawer) {
      cloudDrawer.classList.remove("hidden");
    }
    if (connected) {
      sendJsonControl({ type: "set_engine", profile });
    } else {
      await fetch("/api/config/engine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile }),
      }).catch(() => {});
      connBadge.textContent = `READY (${profile.toUpperCase()})`;
    }
  });

  if (btnStartInterview) {
    btnStartInterview.addEventListener("click", () => {
      if (connected) {
        sendJsonControl({ type: "start_interview" });
      }
    });
  }

  if (bargeInSelect) {
    bargeInSelect.addEventListener("change", () => {
      if (connected) {
        sendJsonControl({ type: "set_barge_in_sensitivity", mode: bargeInSelect.value });
      }
    });
  }

  if (speakerSafeToggle) {
    speakerSafeToggle.addEventListener("change", () => {
      if (connected) {
        sendJsonControl({ type: "set_speaker_safe", enabled: Boolean(speakerSafeToggle.checked) });
      }
    });
  }

  if (btnCloudDrawer && cloudDrawer) {
    btnCloudDrawer.addEventListener("click", () => {
      cloudDrawer.classList.toggle("hidden");
    });
  }

  if (btnCloseCloud && cloudDrawer) {
    btnCloseCloud.addEventListener("click", () => {
      cloudDrawer.classList.add("hidden");
    });
  }

  if (btnSaveCloud) {
    btnSaveCloud.addEventListener("click", async () => {
      const voiceParts = cloudVoiceSelect
        ? cloudVoiceSelect.value.split(":")
        : ["kokoro", "am_michael"];
      const payload = {
        base_url: cloudBaseUrlInput ? cloudBaseUrlInput.value.trim() : undefined,
        model: cloudModelInput ? cloudModelInput.value.trim() : undefined,
        reasoning_effort: cloudReasoningSelect ? cloudReasoningSelect.value : "none",
        vision_enabled: cloudVisionToggle ? Boolean(cloudVisionToggle.checked) : true,
        tts_backend: voiceParts[0] || "kokoro",
        tts_voice: voiceParts[1] || "am_michael",
        activate: true,
      };
      const rawKey = cloudApiKeyInput ? cloudApiKeyInput.value.trim() : "";
      if (rawKey) {
        payload.api_key = rawKey;
      }
      try {
        const resp = await fetch("/api/config/cloud", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (resp.ok) {
          const data = await resp.json();
          updateCloudUI(data.cloud_api);
          userSelectedEngine = true;
          const activeProf =
            data.active_profile === "cloud_api" ? "deepseek_v4" : data.active_profile || "deepseek_v4";
          engineSelect.value = activeProf;
          if (cloudApiKeyInput) cloudApiKeyInput.value = "";
          if (!connected) {
            connBadge.textContent = `READY (${activeProf.toUpperCase()})`;
          }
        }
      } catch (_) {
        // Ignore network error
      }
    });
  }

  syncActiveEngineFromServer();

  textTurnForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = textPromptInput.value.trim();
    if (!text || !connected) return;
    textPromptInput.value = "";
    sendJsonControl({ type: "text_turn", text, epoch: activeEpoch });
  });
})();
