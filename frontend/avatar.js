/**
 * 60 FPS HTML5 Canvas 2D Interactive Avatar Rig.
 * Uses 6 pixel-aligned portraits with independent feathered region compositing
 * for eyes (gaze + blinks) and mouth (spring-damped RMS lip-sync).
 */
(() => {
  "use strict";

  const canvas = document.getElementById("avatar-canvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  const eyesBadge = document.getElementById("avatar-eyes-badge");
  const mouthBadge = document.getElementById("avatar-mouth-badge");
  const testBtn = document.getElementById("btn-test-avatar");

  const ASSET_BASE = "/assets/avatar";
  const ASSET_KEYS = [
    "neutral",
    "blink",
    "mouth_mid",
    "mouth_open",
    "eyes_left",
    "eyes_right",
  ];

  const SRC_SIZE = 512;
  const images = {};
  let loadedCount = 0;

  ASSET_KEYS.forEach((key) => {
    const img = new Image();
    img.onload = () => {
      loadedCount += 1;
    };
    img.src = `${ASSET_BASE}/${key}.jpg?v=2`;
    images[key] = img;
  });

  // Offscreen compositing buffers (512x512)
  const compCanvas = document.createElement("canvas");
  compCanvas.width = SRC_SIZE;
  compCanvas.height = SRC_SIZE;
  const compCtx = compCanvas.getContext("2d");

  const patchCanvas = document.createElement("canvas");
  patchCanvas.width = SRC_SIZE;
  patchCanvas.height = SRC_SIZE;
  const patchCtx = patchCanvas.getContext("2d");

  // Pre-build feathered elliptical alpha masks on offscreen canvases
  function createEllipticalMask(cxRatio, cyRatio, rxRatio, ryRatio, innerStop = 0.55) {
    const m = document.createElement("canvas");
    m.width = SRC_SIZE;
    m.height = SRC_SIZE;
    const mctx = m.getContext("2d");
    const cx = SRC_SIZE * cxRatio;
    const cy = SRC_SIZE * cyRatio;
    const rx = SRC_SIZE * rxRatio;
    const ry = SRC_SIZE * ryRatio;

    mctx.save();
    mctx.translate(cx, cy);
    mctx.scale(1, ry / rx);
    const grad = mctx.createRadialGradient(0, 0, rx * innerStop, 0, 0, rx);
    grad.addColorStop(0, "rgba(255,255,255,1)");
    grad.addColorStop(1, "rgba(255,255,255,0)");
    mctx.fillStyle = grad;
    mctx.beginPath();
    mctx.arc(0, 0, rx, 0, Math.PI * 2);
    mctx.fill();
    mctx.restore();
    return m;
  }

  // Calibrated Male Technical Interviewer regions:
  // Eye Band: center (0.50, 0.382), radii (rx=0.175, ry=0.055)
  const eyeMask = createEllipticalMask(0.5, 0.382, 0.175, 0.055, 0.52);
  // Mouth Band: center (0.50, 0.545), radii (rx=0.115, ry=0.060)
  const mouthMask = createEllipticalMask(0.5, 0.545, 0.115, 0.06, 0.48);

  function compositeMaskedRegion(img, maskCanvas, alpha) {
    if (!img || !img.complete || img.naturalWidth === 0 || alpha <= 0.01) return;
    patchCtx.clearRect(0, 0, SRC_SIZE, SRC_SIZE);
    patchCtx.globalCompositeOperation = "source-over";
    patchCtx.drawImage(img, 0, 0, SRC_SIZE, SRC_SIZE);
    patchCtx.globalCompositeOperation = "destination-in";
    patchCtx.drawImage(maskCanvas, 0, 0);

    compCtx.save();
    compCtx.globalAlpha = Math.max(0, Math.min(1, alpha));
    compCtx.drawImage(patchCanvas, 0, 0);
    compCtx.restore();
  }

  // Avatar animation state
  const state = {
    agentState: "IDLE",
    liveRms: 0,
    smoothRms: 0,
    targetGaze: 0, // -1 left, 0 center, +1 right
    currentGaze: 0,
    targetTiltDeg: 0,
    currentTiltDeg: 0,
    nextBlinkAt: performance.now() + 3400,
    blinkStartAt: -1,
    blinkDurationMs: 150,
    nextSaccadeAt: performance.now() + 4200,
    saccadeOffset: 0,
    bargeInFlashUntil: 0,
    demoStartAt: -1,
    demoDurationMs: 4000,
  };

  function triggerBlink(now) {
    if (state.blinkStartAt < 0) {
      state.blinkStartAt = now;
    }
  }

  // Subscribe to global AgentAvatarHooks
  if (window.AgentAvatarHooks && typeof window.AgentAvatarHooks.subscribe === "function") {
    window.AgentAvatarHooks.subscribe("onAgentRms", (rms) => {
      state.liveRms = Number(rms) || 0;
    });

    window.AgentAvatarHooks.subscribe("onAgentState", (nextState) => {
      const prev = state.agentState;
      state.agentState = nextState || "IDLE";
      if (state.agentState === "BARGE_IN" && prev !== "BARGE_IN") {
        // Immediate <150ms mouth snap-closed + reactive blink + crimson aura flash
        state.liveRms = 0;
        state.smoothRms = 0;
        state.bargeInFlashUntil = performance.now() + 380;
        triggerBlink(performance.now());
      } else if (state.agentState === "IDLE") {
        state.liveRms = 0;
      }
    });

    window.AgentAvatarHooks.subscribe("onFaceState", (face) => {
      if (!face || !face.face_present) {
        state.targetGaze = 0;
        state.targetTiltDeg = 0;
        return;
      }
      const gazeDir = face.gaze_direction || "looking_at_camera";
      const yaw = Number(face.yaw || 0);
      const roll = Number(face.roll || 0);

      if (gazeDir === "looking_left" || yaw < -10) {
        state.targetGaze = -Math.min(1, Math.max(0.55, Math.abs(yaw) / 25));
      } else if (gazeDir === "looking_right" || yaw > 10) {
        state.targetGaze = Math.min(1, Math.max(0.55, Math.abs(yaw) / 25));
      } else {
        state.targetGaze = Math.max(-0.35, Math.min(0.35, yaw / 30));
      }
      state.targetTiltDeg = Math.max(-3.5, Math.min(3.5, roll * 0.12 + yaw * 0.05));
    });
  }

  if (testBtn) {
    testBtn.addEventListener("click", () => {
      state.demoStartAt = performance.now();
      triggerBlink(state.demoStartAt + 1100);
    });
  }

  function computeDemoOverrides(now) {
    if (state.demoStartAt < 0) return null;
    const elapsed = now - state.demoStartAt;
    if (elapsed >= state.demoDurationMs) {
      state.demoStartAt = -1;
      return null;
    }
    const sec = elapsed / 1000.0;
    let gaze = 0;
    if (sec < 1.2) {
      gaze = -Math.sin((sec / 1.2) * Math.PI * 0.5);
    } else if (sec < 2.6) {
      const t = (sec - 1.2) / 1.4;
      gaze = -1 + 2 * t;
    } else {
      const t = (sec - 2.6) / 1.4;
      gaze = 1 - t;
    }
    const syllable = Math.abs(Math.sin(sec * 11.5)) * 0.24 + Math.abs(Math.sin(sec * 5.2)) * 0.1;
    const fadeTail = sec > 3.4 ? Math.max(0, (4.0 - sec) / 0.6) : 1.0;
    if (Math.abs(sec - 3.1) < 0.02) {
      triggerBlink(now);
    }
    return {
      gaze,
      rms: syllable * fadeTail,
      tiltDeg: gaze * 2.2,
      agentState: "AGENT_SPEAKING",
    };
  }

  function renderFallbackOrb(cx, cy, radius, rms, activeState, now) {
    const pulse = radius * 0.72 + rms * 28;
    const grad = ctx.createRadialGradient(cx, cy, 10, cx, cy, pulse + 30);
    grad.addColorStop(0, activeState === "BARGE_IN" ? "rgba(239,68,68,0.85)" : "rgba(56,189,248,0.85)");
    grad.addColorStop(0.6, "rgba(129,140,248,0.3)");
    grad.addColorStop(1, "rgba(8,12,20,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(cx, cy, pulse + 30, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#e6eefc";
    const mh = 4 + rms * 24;
    ctx.beginPath();
    ctx.roundRect(cx - 24, cy + 10 - mh / 2, 48, mh, 7);
    ctx.fill();
  }

  function drawFrame(now) {
    const w = canvas.width;
    const h = canvas.height;
    const cx = w / 2;
    const cy = h / 2;
    const frameRadius = Math.min(w, h) * 0.445;

    const demo = computeDemoOverrides(now);
    const activeState = demo ? demo.agentState : state.agentState;
    const targetRms = demo ? demo.rms : state.liveRms;
    const targetGaze = demo ? demo.gaze : state.targetGaze;
    const targetTilt = demo ? demo.tiltDeg : state.targetTiltDeg;

    // Spring-damped RMS smoothing (fast attack, natural decay, instant cutoff on barge-in)
    if (activeState === "BARGE_IN") {
      state.smoothRms = 0;
    } else {
      const alpha = targetRms > state.smoothRms ? 0.45 : 0.22;
      state.smoothRms += (targetRms - state.smoothRms) * alpha;
    }

    // Idle micro-saccade when centered
    if (!demo && now >= state.nextSaccadeAt) {
      state.saccadeOffset = Math.abs(targetGaze) < 0.1 ? (Math.random() - 0.5) * 0.45 : 0;
      state.nextSaccadeAt = now + 3500 + Math.random() * 2500;
    }
    const desiredGaze = Math.max(-1, Math.min(1, targetGaze + (demo ? 0 : state.saccadeOffset)));
    state.currentGaze += (desiredGaze - state.currentGaze) * 0.16;
    state.currentTiltDeg += (targetTilt - state.currentTiltDeg) * 0.12;

    // Natural blink scheduler (3.0 - 5.5s)
    if (now >= state.nextBlinkAt) {
      triggerBlink(now);
      state.nextBlinkAt = now + 3000 + Math.random() * 2500;
    }
    let blinkAlpha = 0;
    if (state.blinkStartAt >= 0) {
      const bElapsed = now - state.blinkStartAt;
      if (bElapsed >= state.blinkDurationMs) {
        state.blinkStartAt = -1;
      } else {
        const phase = bElapsed / state.blinkDurationMs;
        blinkAlpha = Math.sin(phase * Math.PI);
      }
    }

    // Syllable modulation during speech so sustained energy looks lively
    let effectiveRms = state.smoothRms;
    if (effectiveRms > 0.03 && activeState === "AGENT_SPEAKING") {
      const mod = 0.85 + 0.15 * Math.sin(now * 0.022);
      effectiveRms = Math.min(1, effectiveRms * mod);
    }

    // Compute mouth blend weights
    let mouthMidAlpha = 0;
    let mouthOpenAlpha = 0;
    let mouthLabel = "Closed";
    if (effectiveRms > 0.18) {
      const t = Math.min(1, (effectiveRms - 0.18) / 0.18);
      mouthMidAlpha = Math.max(0, 1 - t);
      mouthOpenAlpha = t;
      mouthLabel = "Open";
    } else if (effectiveRms > 0.04) {
      mouthMidAlpha = (effectiveRms - 0.04) / 0.14;
      mouthLabel = "Mid";
    }

    let eyeLabel = "Center";
    if (blinkAlpha > 0.45) {
      eyeLabel = "Blink";
    } else if (state.currentGaze < -0.22) {
      eyeLabel = "Left";
    } else if (state.currentGaze > 0.22) {
      eyeLabel = "Right";
    }

    if (eyesBadge) eyesBadge.textContent = `Eyes: ${eyeLabel}`;
    if (mouthBadge) mouthBadge.textContent = `Mouth: ${mouthLabel}`;

    ctx.clearRect(0, 0, w, h);

    // Aura glow behind portrait
    const isBargeFlash = now < state.bargeInFlashUntil || activeState === "BARGE_IN";
    const auraColor = isBargeFlash
      ? "rgba(239, 68, 68, 0.55)"
      : activeState === "AGENT_SPEAKING"
      ? `rgba(34, 197, 94, ${0.28 + effectiveRms * 0.45})`
      : activeState === "USER_SPEAKING"
      ? "rgba(56, 189, 248, 0.42)"
      : "rgba(56, 189, 248, 0.16)";

    const auraGrad = ctx.createRadialGradient(
      cx,
      cy,
      frameRadius * 0.72,
      cx,
      cy,
      frameRadius + 24 + effectiveRms * 12
    );
    auraGrad.addColorStop(0, auraColor);
    auraGrad.addColorStop(1, "rgba(8, 12, 20, 0)");
    ctx.fillStyle = auraGrad;
    ctx.beginPath();
    ctx.arc(cx, cy, frameRadius + 24 + effectiveRms * 12, 0, Math.PI * 2);
    ctx.fill();

    if (loadedCount < ASSET_KEYS.length || !images.neutral.complete) {
      renderFallbackOrb(cx, cy, frameRadius, effectiveRms, activeState, now);
    } else {
      // 1) Composite base + independent eye & mouth regions onto 512x512 offscreen canvas
      compCtx.clearRect(0, 0, SRC_SIZE, SRC_SIZE);
      compCtx.globalAlpha = 1;
      compCtx.drawImage(images.neutral, 0, 0, SRC_SIZE, SRC_SIZE);

      // Eyes: horizontal gaze first, then blink overlay
      if (state.currentGaze < -0.02) {
        compositeMaskedRegion(images.eyes_left, eyeMask, Math.min(1, -state.currentGaze));
      } else if (state.currentGaze > 0.02) {
        compositeMaskedRegion(images.eyes_right, eyeMask, Math.min(1, state.currentGaze));
      }
      if (blinkAlpha > 0.01) {
        compositeMaskedRegion(images.blink, eyeMask, blinkAlpha);
      }

      // Mouth: independent spring-damped lip-sync
      if (mouthMidAlpha > 0.01) {
        compositeMaskedRegion(images.mouth_mid, mouthMask, mouthMidAlpha);
      }
      if (mouthOpenAlpha > 0.01) {
        compositeMaskedRegion(images.mouth_open, mouthMask, mouthOpenAlpha);
      }

      // 2) Draw composited portrait clipped inside circular HUD frame with gentle breathing bob & tilt
      const bobY = Math.sin(now * 0.0018) * 1.6 + effectiveRms * Math.sin(now * 0.015) * 1.4;
      const tiltRad = (state.currentTiltDeg * Math.PI) / 180;

      ctx.save();
      ctx.beginPath();
      ctx.arc(cx, cy, frameRadius, 0, Math.PI * 2);
      ctx.clip();

      ctx.translate(cx, cy + bobY);
      ctx.rotate(tiltRad);
      const drawSize = frameRadius * 2.08;
      ctx.drawImage(compCanvas, -drawSize / 2, -drawSize / 2, drawSize, drawSize);
      ctx.restore();
    }

    // Crisp outer state ring
    ctx.save();
    ctx.lineWidth = isBargeFlash ? 3.5 : 2.5;
    ctx.strokeStyle = isBargeFlash
      ? "#f87171"
      : activeState === "AGENT_SPEAKING"
      ? "#4ade80"
      : activeState === "USER_SPEAKING"
      ? "#38bdf8"
      : "#1e2d48";
    ctx.beginPath();
    ctx.arc(cx, cy, frameRadius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    requestAnimationFrame(drawFrame);
  }

  window.AvatarRigActive = true;
  requestAnimationFrame(drawFrame);
})();
