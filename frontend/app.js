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
  const btnMute = document.getElementById("btn-mute");
  const btnBargeIn = document.getElementById("btn-barge-in");
  const btnClearLog = document.getElementById("btn-clear-log");
  const transportSelect = document.getElementById("transport-select");
  const engineSelect = document.getElementById("engine-select");
  const connBadge = document.getElementById("conn-badge");
  const connDot = document.getElementById("connection-dot");

  const webcamVideo = document.getElementById("webcam-video");
  const faceOverlay = document.getElementById("face-overlay");
  const faceCtx = faceOverlay.getContext("2d");

  const vadCanvas = document.getElementById("vad-canvas");
  const vadCtx = vadCanvas.getContext("2d");

  const transcriptLog = document.getElementById("transcript-log");
  const textTurnForm = document.getElementById("text-turn-form");
  const textPromptInput = document.getElementById("text-prompt-input");

  // State
  let connected = false;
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
  let videoTimer = null;
  let videoSendCanvas = document.createElement("canvas");
  let videoSendCtx = videoSendCanvas.getContext("2d");

  const vadHistory = new Array(120).fill(0);
  const transcriptNodes = new Map(); // epoch -> DOM element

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

  function setConnectionUI(isConnected, label) {
    connected = isConnected;
    connBadge.textContent = label;
    connBadge.className = `pill ${isConnected ? "pill-ok" : "pill-muted"}`;
    connDot.classList.toggle("connected", isConnected);
    btnConnect.textContent = isConnected ? "Disconnect" : "Connect";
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
    playbackCtx = new AudioContext({ sampleRate: 24000 });
    await playbackCtx.audioWorklet.addModule("/worklets/playback-processor.js");
    playbackNode = new AudioWorkletNode(playbackCtx, "playback-processor");
    playbackNode.connect(playbackCtx.destination);
    playbackNode.port.postMessage({ type: "set_epoch", epoch: activeEpoch });

    playbackNode.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg) return;
      if (msg.type === "rms") {
        document.getElementById("rms-badge").textContent = `RMS: ${msg.rms.toFixed(2)}`;
        document.getElementById("played-ms-badge").textContent = `Played: ${Math.round(msg.playedMs)} ms`;
        currentPlayedMs = msg.playedMs;
        window.AgentAvatarHooks.onAgentRms(msg.rms);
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
          sendBinaryFrame(MSG_AUDIO_IN, activeEpoch, ev.data.pcm16);
        }
      };
    }
  }

  function startVideoFramePump() {
    videoSendCanvas.width = 384;
    videoSendCanvas.height = 384;
    videoTimer = setInterval(() => {
      if (!connected || !webcamVideo.videoWidth) return;
      videoSendCtx.drawImage(webcamVideo, 0, 0, 384, 384);
      videoSendCanvas.toBlob(
        (blob) => {
          if (!blob || !connected) return;
          blob.arrayBuffer().then((arr) => {
            sendBinaryFrame(MSG_VIDEO_IN, activeEpoch, arr);
          });
        },
        "image/jpeg",
        0.8
      );
    }, 66); // ~15fps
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

    document.getElementById("kpi-vad-prob").textContent = prob.toFixed(2);
    const pill = document.getElementById("vad-state-pill");
    pill.textContent = data.state || "IDLE";
    pill.className = `pill ${data.is_speech ? "pill-accent" : "pill-muted"}`;
  }

  function updateFaceHud(data) {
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

    drawFaceOverlay(data);
    window.AgentAvatarHooks.onFaceState(data);
  }

  function drawFaceOverlay(data) {
    faceCtx.clearRect(0, 0, faceOverlay.width, faceOverlay.height);
    if (!data.face_present) return;

    const cx = faceOverlay.width / 2;
    const cy = faceOverlay.height / 2;
    const dx = Math.sin((Number(data.yaw || 0) * Math.PI) / 180) * 90;
    const dy = -Math.sin((Number(data.pitch || 0) * Math.PI) / 180) * 90;

    faceCtx.strokeStyle = "#38bdf8";
    faceCtx.lineWidth = 3;
    faceCtx.beginPath();
    faceCtx.arc(cx, cy, 78, 0, Math.PI * 2);
    faceCtx.stroke();

    faceCtx.beginPath();
    faceCtx.moveTo(cx, cy);
    faceCtx.lineTo(cx + dx, cy + dy);
    faceCtx.strokeStyle = "#22c55e";
    faceCtx.lineWidth = 3;
    faceCtx.stroke();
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

  async function connect() {
    setConnectionUI(false, "CONNECTING...");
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
      if (mediaStream) {
        startVideoFramePump();
      }
    } catch (err) {
      console.error(err);
      await disconnect();
      connBadge.textContent = "ERROR";
      connBadge.className = "pill pill-danger";
    }
  }

  async function disconnect() {
    connected = false;
    if (videoTimer) {
      clearInterval(videoTimer);
      videoTimer = null;
    }
    if (ws) {
      ws.close();
      ws = null;
    }
    if (rtcDataChannel) {
      rtcDataChannel.close();
      rtcDataChannel = null;
    }
    if (rtcPc) {
      rtcPc.close();
      rtcPc = null;
    }
    if (captureCtx) {
      await captureCtx.close();
      captureCtx = null;
    }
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

  // Render Loop for VAD Waveform (Avatar rendering is driven by avatar.js)
  function renderVisualizers() {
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
    const profile = engineSelect.value;
    if (connected) {
      sendJsonControl({ type: "set_engine", profile });
    } else {
      await fetch("/api/config/engine", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile }),
      }).catch(() => {});
    }
  });

  textTurnForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const text = textPromptInput.value.trim();
    if (!text || !connected) return;
    textPromptInput.value = "";
    sendJsonControl({ type: "text_turn", text, epoch: activeEpoch });
  });
})();
