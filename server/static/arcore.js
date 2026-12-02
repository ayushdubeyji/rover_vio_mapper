"use strict";

(() => {
  const CLOCK_SYNC_INTERVAL_MS = 3000;
  const DEPTH_INTERVAL_MS = 500;
  const MAX_SYNC_SAMPLES = 16;

  const els = {
    xrCanvas: document.getElementById("xrCanvas"),
    overlayRoot: document.getElementById("overlayRoot"),
    wsPill: document.getElementById("wsPill"),
    trackPill: document.getElementById("trackPill"),
    orientPill: document.getElementById("orientPill"),
    hzVal: document.getElementById("hzVal"),
    syncVal: document.getElementById("syncVal"),
    battVal: document.getElementById("battVal"),
    depthVal: document.getElementById("depthVal"),
    posX: document.getElementById("posX"),
    posY: document.getElementById("posY"),
    posZ: document.getElementById("posZ"),
    statusMsg: document.getElementById("statusMsg"),
    depthToggle: document.getElementById("depthToggle"),
    presetSelect: document.getElementById("presetSelect"),
    lockLandscapeBtn: document.getElementById("lockLandscapeBtn"),
    arBtn: document.getElementById("arBtn"),
    zeroHomeBtn: document.getElementById("zeroHomeBtn"),
  };

  const state = {
    ws: null,
    wsConnected: false,
    reconnectDelayMs: 500,
    reconnectTimer: null,
    clockSyncTimer: null,

    syncSamples: [],
    clockOffsetMs: 0,
    lastRttMs: 0,
    clockSynced: false,

    xrSession: null,
    xrRefSpace: null,
    gl: null,
    wakeLock: null,

    seq: 0,
    trackingState: "idle",
    depthSupported: false,
    lastDepthSendMs: 0,
    batteryPct: null,

    fpsTimes: [],
    poseHz: 0,
    mountPreset: "landscape_upright_forward",
  };

  function getScreenAngleDeg() {
    if (window.screen && window.screen.orientation && typeof window.screen.orientation.angle === "number") {
      return window.screen.orientation.angle;
    }
    if (typeof window.orientation === "number") {
      return ((window.orientation % 360) + 360) % 360;
    }
    return window.innerWidth >= window.innerHeight ? 90 : 0;
  }

  function updateOrientationHud() {
    const ang = getScreenAngleDeg();
    const isLand = window.innerWidth >= window.innerHeight || ang === 90 || ang === 270;
    if (els.orientPill) {
      setPill(els.orientPill, isLand ? `LAND ${ang}°` : `PORT ${ang}°`, isLand ? "ok" : "warn");
    }
  }

  async function tryLockLandscape() {
    try {
      if (document.documentElement && document.documentElement.requestFullscreen && !document.fullscreenElement) {
        await document.documentElement.requestFullscreen();
      }
    } catch (_errFs) {
      // Optional fullscreen
    }
    try {
      if (window.screen && window.screen.orientation && typeof window.screen.orientation.lock === "function") {
        await window.screen.orientation.lock("landscape");
      }
    } catch (_errLock) {
      // Non-fatal on browsers disallowing orientation lock
    }
    updateOrientationHud();
  }

  async function syncMountPreset(preset) {
    state.mountPreset = preset || "landscape_upright_forward";
    try {
      const resp = await fetch("/api/phone_preset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset: state.mountPreset }),
      });
      if (resp.ok) {
        setStatus(`Mount preset active: ${state.mountPreset}`);
      }
    } catch (_err) {
      // Sent inline with pose frames anyway
    }
  }

  function nowEpochMs() {
    if (typeof performance !== "undefined" && typeof performance.timeOrigin === "number") {
      return performance.timeOrigin + performance.now();
    }
    return Date.now();
  }

  function setStatus(text) {
    els.statusMsg.textContent = text;
  }

  function setPill(el, text, kind) {
    el.className = "pill" + (kind ? ` pill-${kind}` : "");
    el.innerHTML = `<span class="dot"></span> ${text}`;
  }

  function updateHudConnection() {
    setPill(els.wsPill, state.wsConnected ? "WS: LIVE" : "WS: RETRY", state.wsConnected ? "ok" : "err");
    const st = state.trackingState;
    const kind = st === "tracking" ? "ok" : st === "limited" || st === "initializing" ? "warn" : st === "lost" ? "err" : "";
    setPill(els.trackPill, `AR: ${st}`, kind);
  }

  // ---- Battery Monitor ----
  async function initBattery() {
    if (!navigator.getBattery) {
      els.battVal.textContent = "N/A";
      return;
    }
    try {
      const batt = await navigator.getBattery();
      const refresh = () => {
        state.batteryPct = Math.round(batt.level * 100);
        els.battVal.textContent = `${state.batteryPct}%${batt.charging ? "+" : ""}`;
      };
      refresh();
      batt.addEventListener("levelchange", refresh);
      batt.addEventListener("chargingchange", refresh);
    } catch (_err) {
      els.battVal.textContent = "N/A";
    }
  }

  // ---- Screen Wake Lock ----
  async function requestWakeLock() {
    if (!("wakeLock" in navigator) || !navigator.wakeLock) return;
    try {
      if (state.wakeLock && !state.wakeLock.released) return;
      state.wakeLock = await navigator.wakeLock.request("screen");
    } catch (_err) {
      // Ignore if rejected on background tab / battery saver
    }
  }

  async function releaseWakeLock() {
    if (state.wakeLock) {
      try {
        await state.wakeLock.release();
      } catch (_err) {
        // Ignore
      }
      state.wakeLock = null;
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && state.xrSession) {
      requestWakeLock();
    }
  });

  // ---- NTP Clock Sync ----
  function sendClockSync() {
    if (!state.ws || state.ws.readyState !== WebSocket.OPEN) return;
    state.ws.send(JSON.stringify({
      type: "clock_sync",
      t0_client_ms: nowEpochMs(),
    }));
  }

  function handleClockSyncAck(msg) {
    const t3 = nowEpochMs();
    const t0 = Number(msg.t0_client_ms);
    const t1 = Number(msg.t1_server_ms);
    const t2 = Number(msg.t2_server_ms);
    if (![t0, t1, t2].every(Number.isFinite)) return;

    const rtt = Math.max(0, (t3 - t0) - (t2 - t1));
    const offset = ((t1 - t0) + (t2 - t3)) * 0.5;
    state.syncSamples.push({ rtt, offset });
    if (state.syncSamples.length > MAX_SYNC_SAMPLES) {
      state.syncSamples.shift();
    }

    let minRtt = Infinity;
    for (const s of state.syncSamples) {
      if (s.rtt < minRtt) minRtt = s.rtt;
    }
    const cutoff = minRtt * 1.5 + 1.0;
    const best = state.syncSamples.filter((s) => s.rtt <= cutoff);
    const avgOffset = best.reduce((acc, s) => acc + s.offset, 0) / best.length;

    state.lastRttMs = minRtt;
    state.clockOffsetMs = avgOffset;
    state.clockSynced = true;
    els.syncVal.textContent = `${minRtt.toFixed(0)}ms / ${avgOffset >= 0 ? "+" : ""}${avgOffset.toFixed(1)}`;
  }

  // ---- WebSocket Auto-Reconnect ----
  function connectWebSocket() {
    if (state.reconnectTimer) {
      clearTimeout(state.reconnectTimer);
      state.reconnectTimer = null;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${window.location.host}/ws/arcore`;

    let ws;
    try {
      ws = new WebSocket(url);
    } catch (_err) {
      scheduleReconnect();
      return;
    }

    state.ws = ws;
    ws.addEventListener("open", () => {
      state.wsConnected = true;
      state.reconnectDelayMs = 500;
      updateHudConnection();
      sendClockSync();
      if (state.clockSyncTimer) clearInterval(state.clockSyncTimer);
      state.clockSyncTimer = setInterval(sendClockSync, CLOCK_SYNC_INTERVAL_MS);
    });

    ws.addEventListener("message", (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "clock_sync_ack") {
          handleClockSyncAck(msg);
        } else if (msg.type === "zero_home_ack") {
          setStatus(msg.applied ? "Zero Home applied." : "Zero Home queued until tracking.");
        }
      } catch (_err) {
        // Ignore malformed packets
      }
    });

    ws.addEventListener("close", () => {
      state.wsConnected = false;
      if (state.clockSyncTimer) {
        clearInterval(state.clockSyncTimer);
        state.clockSyncTimer = null;
      }
      updateHudConnection();
      scheduleReconnect();
    });

    ws.addEventListener("error", () => {
      state.wsConnected = false;
      updateHudConnection();
    });
  }

  function scheduleReconnect() {
    if (state.reconnectTimer) return;
    const delay = state.reconnectDelayMs;
    state.reconnectDelayMs = Math.min(5000, Math.round(delay * 1.5));
    state.reconnectTimer = setTimeout(() => {
      state.reconnectTimer = null;
      connectWebSocket();
    }, delay);
  }

  function sendJson(obj) {
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      state.ws.send(JSON.stringify(obj));
      return true;
    }
    return false;
  }

  // ---- WebXR ARCore Session (with Depth Fallback) ----
  async function requestArSessionWithFallback() {
    if (!navigator.xr) {
      throw new Error("WebXR navigator.xr unavailable (use HTTPS or localhost via adb reverse).");
    }
    const supported = await navigator.xr.isSessionSupported("immersive-ar");
    if (!supported) {
      throw new Error("immersive-ar not supported on this browser/device.");
    }

    // Primary attempt: local + optional depth-sensing + dom-overlay
    try {
      const session = await navigator.xr.requestSession("immersive-ar", {
        requiredFeatures: ["local"],
        optionalFeatures: ["depth-sensing", "dom-overlay"],
        depthSensing: {
          usagePreference: ["cpu-optimized"],
          dataFormatPreference: ["luminance-alpha", "float32"],
        },
        domOverlay: { root: els.overlayRoot },
      });
      return session;
    } catch (_errDepth) {
      // Mandatory graceful fallback without depth-sensing so ARCore NEVER fails on phones without depth API
      try {
        const session = await navigator.xr.requestSession("immersive-ar", {
          requiredFeatures: ["local"],
          optionalFeatures: ["dom-overlay"],
          domOverlay: { root: els.overlayRoot },
        });
        return session;
      } catch (_errOverlay) {
        return await navigator.xr.requestSession("immersive-ar", {
          requiredFeatures: ["local"],
        });
      }
    }
  }

  function updatePoseRate() {
    const now = performance.now();
    state.fpsTimes.push(now);
    const cutoff = now - 2000;
    while (state.fpsTimes.length > 0 && state.fpsTimes[0] < cutoff) {
      state.fpsTimes.shift();
    }
    if (state.fpsTimes.length >= 2) {
      const span = Math.max(0.25, (now - state.fpsTimes[0]) * 0.001);
      state.poseHz = (state.fpsTimes.length - 1) / span;
    } else {
      state.poseHz = 0;
    }
    els.hzVal.textContent = `${state.poseHz.toFixed(1)} Hz`;
  }

  function maybeSendSparseDepth(frame, pose, tClientMs) {
    if (!els.depthToggle.checked || !state.depthSupported) return;
    if (typeof frame.getDepthInformation !== "function") return;
    const nowPerf = performance.now();
    if (nowPerf - state.lastDepthSendMs < DEPTH_INTERVAL_MS) return;
    if (!pose.views || pose.views.length === 0) return;

    try {
      const depthInfo = frame.getDepthInformation(pose.views[0]);
      if (!depthInfo || !depthInfo.width || !depthInfo.height) return;
      state.lastDepthSendMs = nowPerf;

      const srcW = depthInfo.width;
      const srcH = depthInfo.height;
      const dstW = Math.min(16, srcW);
      const dstH = Math.min(12, srcH);
      const depthM = [];

      for (let r = 0; r < dstH; r++) {
        const ny = (r + 0.5) / dstH;
        for (let c = 0; c < dstW; c++) {
          const nx = (c + 0.5) / dstW;
          let d = 0;
          if (typeof depthInfo.getDepthInMeters === "function") {
            d = depthInfo.getDepthInMeters(nx, ny);
          }
          depthM.push(Number.isFinite(d) ? Number(d.toFixed(3)) : 0);
        }
      }

      sendJson({
        type: "depth",
        t_client_ms: tClientMs,
        width: dstW,
        height: dstH,
        raw_value_to_meters: Number(depthInfo.rawValueToMeters || 0.001),
        depth_m: depthM,
      });
    } catch (_err) {
      // Depth optional; never interrupt pose tracking
    }
  }

  function onXRFrame(_xrTime, frame) {
    const session = frame.session;
    if (!session || session !== state.xrSession) return;
    session.requestAnimationFrame(onXRFrame);

    if (state.gl) {
      const layer = session.renderState.baseLayer;
      if (layer) {
        state.gl.bindFramebuffer(state.gl.FRAMEBUFFER, layer.framebuffer);
        state.gl.clearColor(0, 0, 0, 0);
        state.gl.clear(state.gl.COLOR_BUFFER_BIT);
      }
    }

    const tClientMs = nowEpochMs();
    const pose = state.xrRefSpace ? frame.getViewerPose(state.xrRefSpace) : null;

    if (!pose) {
      state.trackingState = state.seq === 0 ? "initializing" : "lost";
      updateHudConnection();
      return;
    }

    state.trackingState = pose.emulatedPosition ? "limited" : "tracking";
    updateHudConnection();
    updatePoseRate();

    const p = pose.transform.position;
    const q = pose.transform.orientation;
    els.posX.textContent = p.x.toFixed(3);
    els.posY.textContent = p.y.toFixed(3);
    els.posZ.textContent = p.z.toFixed(3);

    state.seq += 1;
    const tServerS = state.clockSynced ? (tClientMs + state.clockOffsetMs) * 0.001 : null;

    sendJson({
      type: "pose",
      seq: state.seq,
      t_client_ms: tClientMs,
      t_server_s: tServerS,
      tracking_state: state.trackingState,
      frame: "arcore_opengl",
      position: { x: p.x, y: p.y, z: p.z },
      orientation: { x: q.x, y: q.y, z: q.z, w: q.w },
      battery_pct: state.batteryPct,
      depth_supported: state.depthSupported,
      screen_angle_deg: getScreenAngleDeg(),
      mount_preset: state.mountPreset,
    });

    maybeSendSparseDepth(frame, pose, tClientMs);
  }

  async function startArSession() {
    els.arBtn.disabled = true;
    setStatus("Locking landscape & starting ARCore WebXR...");
    await tryLockLandscape();
    try {
      const session = await requestArSessionWithFallback();
      state.xrSession = session;
      state.depthSupported = Boolean(session.depthUsage);
      els.depthVal.textContent = state.depthSupported ? "2 Hz ready" : "pose-only";

      const gl = els.xrCanvas.getContext("webgl2", { xrCompatible: true, alpha: true })
        || els.xrCanvas.getContext("webgl", { xrCompatible: true, alpha: true });
      if (!gl) {
        throw new Error("WebGL context creation failed.");
      }
      state.gl = gl;
      await gl.makeXRCompatible();
      await session.updateRenderState({
        baseLayer: new XRWebGLLayer(session, gl),
      });

      state.xrRefSpace = await session.requestReferenceSpace("local");
      await requestWakeLock();

      session.addEventListener("end", handleSessionEnded);
      state.trackingState = "initializing";
      updateHudConnection();

      els.arBtn.textContent = "Stop ARCore";
      els.arBtn.className = "btn-danger";
      els.arBtn.disabled = false;
      setStatus("ARCore active. Streaming 6-DOF pose.");
      session.requestAnimationFrame(onXRFrame);
    } catch (err) {
      state.xrSession = null;
      state.trackingState = "idle";
      updateHudConnection();
      els.arBtn.textContent = "Start ARCore";
      els.arBtn.className = "btn-primary";
      els.arBtn.disabled = false;
      setStatus(`ARCore start failed: ${err.message}`);
    }
  }

  async function stopArSession() {
    if (state.xrSession) {
      try {
        await state.xrSession.end();
      } catch (_err) {
        handleSessionEnded();
      }
    }
  }

  function handleSessionEnded() {
    state.xrSession = null;
    state.xrRefSpace = null;
    state.trackingState = "idle";
    state.poseHz = 0;
    state.fpsTimes = [];
    els.hzVal.textContent = "0.0 Hz";
    updateHudConnection();
    releaseWakeLock();
    els.arBtn.textContent = "Start ARCore";
    els.arBtn.className = "btn-primary";
    els.arBtn.disabled = false;
    setStatus("ARCore session stopped.");
  }

  async function triggerZeroHome() {
    const sent = sendJson({ type: "zero_home", origin_x_m: 0.0, origin_y_m: 0.0 });
    if (sent) {
      setStatus("Zero Home sent over WebSocket.");
      return;
    }
    try {
      const resp = await fetch("/api/zero_home", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ type: "zero_home", origin_x_m: 0.0, origin_y_m: 0.0 }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      setStatus("Zero Home applied via REST.");
    } catch (err) {
      setStatus(`Zero Home failed: ${err.message}`);
    }
  }

  function init() {
    initBattery();
    connectWebSocket();
    updateHudConnection();
    updateOrientationHud();

    window.addEventListener("orientationchange", updateOrientationHud);
    window.addEventListener("resize", updateOrientationHud);

    if (els.presetSelect) {
      state.mountPreset = els.presetSelect.value || "landscape_upright_forward";
      els.presetSelect.addEventListener("change", () => syncMountPreset(els.presetSelect.value));
    }
    if (els.lockLandscapeBtn) {
      els.lockLandscapeBtn.addEventListener("click", tryLockLandscape);
    }

    els.arBtn.addEventListener("click", () => {
      if (state.xrSession) {
        stopArSession();
      } else {
        startArSession();
      }
    });

    els.zeroHomeBtn.addEventListener("click", triggerZeroHome);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
