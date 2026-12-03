"use strict";

(() => {
  const LOCKED_RESOLUTION_M = 0.02;
  const MIN_RESOLUTION_GUARD_M = 0.01;
  const MAX_OMEGA_Z_RADPS = 0.65;
  const TOF_MIN_MM = 80;
  const TOF_MAX_MM = 3500;
  const US_MIN_MM = 40;
  const US_MAX_MM = 2500;
  const US_CONE_HALF_RAD = (6.0 * Math.PI) / 180;

  const ROVER_PROFILES = {
    "2wd": {
      label: "2WD (0.21×0.17 m)",
      holonomic: false,
      length_m: 0.21,
      width_m: 0.17,
      footprint: [
        [0.105, 0.085],
        [0.105, -0.085],
        [-0.105, -0.085],
        [-0.105, 0.085],
      ],
      frontUsX: 0.105,
      rearUsX: -0.105,
      tofX: 0.090,
    },
    mecanum: {
      label: "Mecanum (0.26×0.22 m)",
      holonomic: true,
      length_m: 0.26,
      width_m: 0.22,
      footprint: [
        [0.13, 0.11],
        [0.13, -0.11],
        [-0.13, -0.11],
        [-0.13, 0.11],
      ],
      frontUsX: 0.125,
      rearUsX: -0.125,
      tofX: 0.11,
    },
  };

  const els = {
    wsStatusPill: document.getElementById("wsStatusPill"),
    arcoreStatusPill: document.getElementById("arcoreStatusPill"),
    tofStatusPill: document.getElementById("tofStatusPill"),
    profile2wdBtn: document.getElementById("profile2wdBtn"),
    profileMecanumBtn: document.getElementById("profileMecanumBtn"),
    zeroHomeBtn: document.getElementById("zeroHomeBtn"),
    resetMapBtn: document.getElementById("resetMapBtn"),

    modePanBtn: document.getElementById("modePanBtn"),
    modeDrawBtn: document.getElementById("modeDrawBtn"),
    modeEraseBtn: document.getElementById("modeEraseBtn"),
    clearWallsBtn: document.getElementById("clearWallsBtn"),
    wallWidthSelect: document.getElementById("wallWidthSelect"),
    zoomInBtn: document.getElementById("zoomInBtn"),
    zoomOutBtn: document.getElementById("zoomOutBtn"),
    fitMapBtn: document.getElementById("fitMapBtn"),
    followRoverBtn: document.getElementById("followRoverBtn"),

    canvasStage: document.getElementById("canvasStage"),
    gridCanvas: document.getElementById("gridCanvas"),
    cursorHud: document.getElementById("cursorHud"),
    mapInfoHud: document.getElementById("mapInfoHud"),
    scaleBarHud: document.getElementById("scaleBarHud"),

    activeProfileLabel: document.getElementById("activeProfileLabel"),
    arcoreHzVal: document.getElementById("arcoreHzVal"),
    tofHzVal: document.getElementById("tofHzVal"),
    clockOffsetVal: document.getElementById("clockOffsetVal"),
    acceptedFramesVal: document.getElementById("acceptedFramesVal"),
    pointCount3dVal: document.getElementById("pointCount3dVal"),
    virtualWallCountVal: document.getElementById("virtualWallCountVal"),
    rejBlurVal: document.getElementById("rejBlurVal"),
    rejAgeVal: document.getElementById("rejAgeVal"),
    rejTrackingVal: document.getElementById("rejTrackingVal"),
    omegaZVal: document.getElementById("omegaZVal"),
    omegaZBar: document.getElementById("omegaZBar"),

    poseXVal: document.getElementById("poseXVal"),
    poseYVal: document.getElementById("poseYVal"),
    poseZVal: document.getElementById("poseZVal"),
    poseRollVal: document.getElementById("poseRollVal"),
    posePitchVal: document.getElementById("posePitchVal"),
    poseYawVal: document.getElementById("poseYawVal"),

    statFreeVal: document.getElementById("statFreeVal"),
    statOccVal: document.getElementById("statOccVal"),
    statUnkVal: document.getElementById("statUnkVal"),

    tofCanvas: document.getElementById("tofCanvas"),
    tofHoverVal: document.getElementById("tofHoverVal"),
    frontUsCard: document.getElementById("frontUsCard"),
    frontUsVal: document.getElementById("frontUsVal"),
    frontUsSub: document.getElementById("frontUsSub"),
    frontUsBar: document.getElementById("frontUsBar"),
    rearUsCard: document.getElementById("rearUsCard"),
    rearUsVal: document.getElementById("rearUsVal"),
    rearUsSub: document.getElementById("rearUsSub"),
    rearUsBar: document.getElementById("rearUsBar"),

    exportForm: document.getElementById("exportForm"),
    mapNameInput: document.getElementById("mapNameInput"),
    exportOverlaySelect: document.getElementById("exportOverlaySelect"),
    includeWallsChk: document.getElementById("includeWallsChk"),
    exportPlyChk: document.getElementById("exportPlyChk"),
    exportBtn: document.getElementById("exportBtn"),
    actionToast: document.getElementById("actionToast"),
    exportResults: document.getElementById("exportResults"),
    exportSummaryText: document.getElementById("exportSummaryText"),
    exportLinks: document.getElementById("exportLinks"),
  };

  const state = {
    ws: null,
    wsConnected: false,
    wsReconnectDelayMs: 500,
    wsReconnectTimer: null,

    roverProfile: "2wd",
    resolution: LOCKED_RESOLUTION_M,
    arcoreConnected: false,
    arcoreTrackingState: "disconnected",
    arcoreHz: 0,
    arcoreClockOffsetMs: 0,
    tofConnected: false,
    tofHz: 0,
    tofAcceptedFrames: 0,
    tofRejectedBlur: 0,
    tofRejectedAge: 0,
    tofRejectedTracking: 0,

    pose: {
      x: 0,
      y: 0,
      z: 0,
      rollDeg: 0,
      pitchDeg: 0,
      yawDeg: 0,
    },
    omegaZ: 0,
    frontUsMm: null,
    rearUsMm: null,
    tofGridMm: [],
    tofStatus: [],
    trajectory: [],
    pointCount3d: 0,
    virtualWallCount: 0,
    mapStats: { occupied: 0, free: 0, unknown: 0, virtual_wall_cells: 0 },

    map: {
      widthPx: 0,
      heightPx: 0,
      resolution: LOCKED_RESOLUTION_M,
      originX: -6.0,
      originY: -6.0,
      data: [],
      virtualWalls: null,
      dirty: false,
    },

    offscreenCanvas: document.createElement("canvas"),
    offscreenCtx: null,
    offscreenImageData: null,

    camera: {
      xM: 0,
      yM: 0,
      pxPerM: 75,
      followRover: false,
      autoFitted: false,
    },

    editor: {
      mode: "pan", // "pan" | "draw" | "erase"
      widthM: 0.06,
      isDragging: false,
      dragPanning: false,
      activePointerId: null,
      lastScreenX: 0,
      lastScreenY: 0,
      strokeStartWorld: null,
      strokeLastWorld: null,
      strokeMoved: false,
      pendingStrokes: [],
      cursorWorld: { x: 0, y: 0 },
      spaceHeld: false,
    },

    tofHoverCell: null,
    renderScheduled: false,
  };

  state.offscreenCtx = state.offscreenCanvas.getContext("2d");

  function setToast(message, tone = "info") {
    els.actionToast.textContent = message;
    els.actionToast.className = "toast-bar" + (tone === "ok" ? " ok" : tone === "err" ? " err" : "");
  }

  function setPill(el, label, variant) {
    el.className = `pill pill-${variant}`;
    el.innerHTML = `<span class="dot"></span> ${escapeHtml(label)}`;
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function getProfileSpec(profileName) {
    return ROVER_PROFILES[profileName] || ROVER_PROFILES["2wd"];
  }

  function validateResolutionGuard(res) {
    const num = Number(res);
    if (!Number.isFinite(num) || num < MIN_RESOLUTION_GUARD_M) {
      throw new Error(`Resolution ${res} m/px rejected (< ${MIN_RESOLUTION_GUARD_M.toFixed(2)} m/px guard)`);
    }
    return num;
  }

  // ---- Coordinate conversions (World Y-up <-> Screen CSS pixels) ----
  function getCanvasCssSize() {
    const rect = els.gridCanvas.getBoundingClientRect();
    return {
      width: Math.max(1, rect.width),
      height: Math.max(1, rect.height),
    };
  }

  function worldToScreen(wx, wy, viewW, viewH) {
    return {
      sx: viewW * 0.5 + (wx - state.camera.xM) * state.camera.pxPerM,
      sy: viewH * 0.5 - (wy - state.camera.yM) * state.camera.pxPerM,
    };
  }

  function screenToWorld(sx, sy, viewW, viewH) {
    return {
      wx: state.camera.xM + (sx - viewW * 0.5) / state.camera.pxPerM,
      wy: state.camera.yM - (sy - viewH * 0.5) / state.camera.pxPerM,
    };
  }

  function scheduleRender() {
    if (state.renderScheduled) return;
    state.renderScheduled = true;
    requestAnimationFrame(() => {
      state.renderScheduled = false;
      renderGridCanvas();
      renderTofHeatmap();
    });
  }

  // ---- Offscreen Occupancy Grid Rasterization ----
  function rebuildOffscreenMapIfNeeded() {
    const m = state.map;
    if (!m.dirty || m.widthPx <= 0 || m.heightPx <= 0) return;
    m.dirty = false;

    const w = m.widthPx;
    const h = m.heightPx;
    if (state.offscreenCanvas.width !== w || state.offscreenCanvas.height !== h || !state.offscreenImageData) {
      state.offscreenCanvas.width = w;
      state.offscreenCanvas.height = h;
      state.offscreenImageData = state.offscreenCtx.createImageData(w, h);
    }

    const img = state.offscreenImageData.data;
    const data = m.data;
    const vw = m.virtualWalls;
    const hasFlatVwMask = Array.isArray(vw) && vw.length === w * h && typeof vw[0] !== "object";

    for (let row = 0; row < h; row++) {
      // Grid row 0 = y_min; offscreen image row 0 = y_max (world Y-up matching Nav2 PGM export)
      const imgRow = h - 1 - row;
      const srcRowOffset = row * w;
      const dstRowOffset = imgRow * w;

      for (let col = 0; col < w; col++) {
        const srcIdx = srcRowOffset + col;
        const dstPx = (dstRowOffset + col) * 4;
        const val = srcIdx < data.length ? data[srcIdx] : -1;

        let r = 26;
        let g = 34;
        let b = 50;

        if (val < 0 || val === 205) {
          // Unknown (-1)
          r = 26;
          g = 34;
          b = 50;
        } else if (val <= 19) {
          // Free space (0..19%)
          r = 226;
          g = 232;
          b = 240;
        } else if (val === 254) {
          // Trinary free fallback
          r = 226;
          g = 232;
          b = 240;
        } else if (val >= 65 && val <= 100) {
          // Occupied wall (65..100%)
          r = 9;
          g = 14;
          b = 24;
        } else {
          // Intermediate probability (20..64%)
          const t = Math.max(0, Math.min(1, (val - 19) / 46));
          r = Math.round(210 - t * 170);
          g = Math.round(218 - t * 172);
          b = Math.round(228 - t * 168);
        }

        if (hasFlatVwMask && vw[srcIdx]) {
          // Vivid rose virtual wall overlay
          r = 244;
          g = 63;
          b = 94;
        }

        img[dstPx] = r;
        img[dstPx + 1] = g;
        img[dstPx + 2] = b;
        img[dstPx + 3] = 255;
      }
    }

    // Handle sparse virtual_walls formats if provided as cell indices or [col, row] pairs
    if (Array.isArray(vw) && !hasFlatVwMask) {
      for (let i = 0; i < vw.length; i++) {
        const entry = vw[i];
        let col = -1;
        let row = -1;
        if (typeof entry === "number" && Number.isInteger(entry)) {
          col = entry % w;
          row = Math.floor(entry / w);
        } else if (Array.isArray(entry) && entry.length >= 2) {
          col = entry[0] | 0;
          row = entry[1] | 0;
        }
        if (col >= 0 && col < w && row >= 0 && row < h) {
          const imgRow = h - 1 - row;
          const dstPx = (imgRow * w + col) * 4;
          img[dstPx] = 244;
          img[dstPx + 1] = 63;
          img[dstPx + 2] = 94;
          img[dstPx + 3] = 255;
        }
      }
    }

    state.offscreenCtx.putImageData(state.offscreenImageData, 0, 0);
  }

  // ---- Main 2D Occupancy Grid Canvas Rendering ----
  function syncGridCanvasSize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const { width, height } = getCanvasCssSize();
    const targetW = Math.max(1, Math.round(width * dpr));
    const targetH = Math.max(1, Math.round(height * dpr));
    if (els.gridCanvas.width !== targetW || els.gridCanvas.height !== targetH) {
      els.gridCanvas.width = targetW;
      els.gridCanvas.height = targetH;
    }
    return { dpr, viewW: width, viewH: height };
  }

  function chooseGridStepM(pxPerM) {
    if (pxPerM >= 180) return { major: 0.5, minor: 0.1 };
    if (pxPerM >= 60) return { major: 1.0, minor: 0.2 };
    if (pxPerM >= 25) return { major: 2.0, minor: 0.5 };
    return { major: 5.0, minor: 1.0 };
  }

  function renderGridCanvas() {
    const { dpr, viewW, viewH } = syncGridCanvasSize();
    const ctx = els.gridCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = "#0e1520";
    ctx.fillRect(0, 0, viewW, viewH);

    // Draw Occupancy Grid image (World Y-up)
    rebuildOffscreenMapIfNeeded();
    const m = state.map;
    if (m.widthPx > 0 && m.heightPx > 0) {
      const worldW = m.widthPx * m.resolution;
      const worldH = m.heightPx * m.resolution;
      const topLeft = worldToScreen(m.originX, m.originY + worldH, viewW, viewH);
      const drawW = worldW * state.camera.pxPerM;
      const drawH = worldH * state.camera.pxPerM;

      ctx.save();
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(state.offscreenCanvas, topLeft.sx, topLeft.sy, drawW, drawH);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.lineWidth = 1;
      ctx.strokeRect(topLeft.sx, topLeft.sy, drawW, drawH);
      ctx.restore();
    }

    // World Grid Lines & Axis Labels
    const topLeftWorld = screenToWorld(0, 0, viewW, viewH);
    const botRightWorld = screenToWorld(viewW, viewH, viewW, viewH);
    const minX = Math.min(topLeftWorld.wx, botRightWorld.wx);
    const maxX = Math.max(topLeftWorld.wx, botRightWorld.wx);
    const minY = Math.min(topLeftWorld.wy, botRightWorld.wy);
    const maxY = Math.max(topLeftWorld.wy, botRightWorld.wy);

    const { major, minor } = chooseGridStepM(state.camera.pxPerM);

    // Minor grid
    if (minor * state.camera.pxPerM >= 10) {
      ctx.beginPath();
      ctx.strokeStyle = "rgba(100, 116, 139, 0.14)";
      ctx.lineWidth = 1;
      const xStart = Math.floor(minX / minor) * minor;
      for (let x = xStart; x <= maxX; x += minor) {
        const sx = worldToScreen(x, 0, viewW, viewH).sx;
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, viewH);
      }
      const yStart = Math.floor(minY / minor) * minor;
      for (let y = yStart; y <= maxY; y += minor) {
        const sy = worldToScreen(0, y, viewW, viewH).sy;
        ctx.moveTo(0, sy);
        ctx.lineTo(viewW, sy);
      }
      ctx.stroke();
    }

    // Major grid
    ctx.beginPath();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
    ctx.lineWidth = 1;
    const mxStart = Math.floor(minX / major) * major;
    for (let x = mxStart; x <= maxX; x += major) {
      const sx = worldToScreen(x, 0, viewW, viewH).sx;
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, viewH);
    }
    const myStart = Math.floor(minY / major) * major;
    for (let y = myStart; y <= maxY; y += major) {
      const sy = worldToScreen(0, y, viewW, viewH).sy;
      ctx.moveTo(0, sy);
      ctx.lineTo(viewW, sy);
    }
    ctx.stroke();

    // World origin axes (0, 0)
    const originScr = worldToScreen(0, 0, viewW, viewH);
    ctx.save();
    ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(originScr.sx, 0);
    ctx.lineTo(originScr.sx, viewH);
    ctx.moveTo(0, originScr.sy);
    ctx.lineTo(viewW, originScr.sy);
    ctx.stroke();
    // Origin axis triad (+X red, +Y green)
    const triadLen = 22;
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ef4444";
    ctx.beginPath();
    ctx.moveTo(originScr.sx, originScr.sy);
    ctx.lineTo(originScr.sx + triadLen, originScr.sy);
    ctx.stroke();
    ctx.strokeStyle = "#22c55e";
    ctx.beginPath();
    ctx.moveTo(originScr.sx, originScr.sy);
    ctx.lineTo(originScr.sx, originScr.sy - triadLen);
    ctx.stroke();
    ctx.restore();

    // Virtual wall stroke objects (if server sends vector list or optimistic strokes are pending)
    if (Array.isArray(m.virtualWalls)) {
      for (let i = 0; i < m.virtualWalls.length; i++) {
        const s = m.virtualWalls[i];
        if (s && typeof s === "object" && !Array.isArray(s) && typeof s.x0_m === "number") {
          drawWorldStroke(ctx, s, viewW, viewH, s.action === "erase");
        }
      }
    }
    for (let i = 0; i < state.editor.pendingStrokes.length; i++) {
      const s = state.editor.pendingStrokes[i];
      drawWorldStroke(ctx, s, viewW, viewH, s.action === "erase");
    }

    // Active brush preview while dragging
    if (state.editor.isDragging && !state.editor.dragPanning && state.editor.strokeStartWorld && state.editor.strokeLastWorld) {
      drawWorldStroke(
        ctx,
        {
          x0_m: state.editor.strokeStartWorld.wx,
          y0_m: state.editor.strokeStartWorld.wy,
          x1_m: state.editor.strokeLastWorld.wx,
          y1_m: state.editor.strokeLastWorld.wy,
          width_m: state.editor.widthM,
        },
        viewW,
        viewH,
        state.editor.mode === "erase",
        true
      );
    }

    // Trajectory Path
    const traj = state.trajectory;
    if (Array.isArray(traj) && traj.length >= 2) {
      ctx.save();
      ctx.beginPath();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      for (let i = 0; i < traj.length; i++) {
        const pt = traj[i];
        const px = Array.isArray(pt) ? pt[0] : pt.x;
        const py = Array.isArray(pt) ? pt[1] : pt.y;
        if (typeof px !== "number" || typeof py !== "number") continue;
        const scr = worldToScreen(px, py, viewW, viewH);
        if (i === 0) ctx.moveTo(scr.sx, scr.sy);
        else ctx.lineTo(scr.sx, scr.sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    // Rover Footprint, Heading Arrow, & 0° Front / 180° Rear Ultrasonic Range Arcs
    drawRoverAndUltrasonics(ctx, viewW, viewH);

    // Update scale bar HUD
    updateScaleBarHud(major);
  }

  function drawWorldStroke(ctx, stroke, viewW, viewH, isErase = false, isPreview = false) {
    const p0 = worldToScreen(stroke.x0_m, stroke.y0_m, viewW, viewH);
    const p1 = worldToScreen(stroke.x1_m, stroke.y1_m, viewW, viewH);
    const pxWidth = Math.max(2, (stroke.width_m || state.editor.widthM) * state.camera.pxPerM);
    ctx.save();
    ctx.lineCap = "round";
    ctx.lineWidth = pxWidth;
    if (isErase) {
      ctx.strokeStyle = isPreview ? "rgba(226, 232, 240, 0.7)" : "rgba(226, 232, 240, 0.45)";
      ctx.setLineDash([5, 5]);
    } else {
      ctx.strokeStyle = isPreview ? "rgba(251, 113, 133, 0.9)" : "rgba(244, 63, 94, 0.85)";
    }
    ctx.beginPath();
    ctx.moveTo(p0.sx, p0.sy);
    ctx.lineTo(p1.sx, p1.sy);
    ctx.stroke();
    ctx.restore();
  }

  function drawRoverAndUltrasonics(ctx, viewW, viewH) {
    const spec = getProfileSpec(state.roverProfile);
    const roverScr = worldToScreen(state.pose.x, state.pose.y, viewW, viewH);
    const yawRad = (state.pose.yawDeg * Math.PI) / 180;
    const ppm = state.camera.pxPerM;

    ctx.save();
    ctx.translate(roverScr.sx, roverScr.sy);
    // World Y-up: +yaw rotates CCW, which is -yawRad on HTML5 canvas (+Y down)
    ctx.rotate(-yawRad);

    // 1. Ultrasonic Range Arcs (0° Front and 180° Rear)
    drawUltrasonicArc(ctx, spec.frontUsX * ppm, 0, 0, state.frontUsMm, ppm, "F");
    drawUltrasonicArc(ctx, spec.rearUsX * ppm, 0, Math.PI, state.rearUsMm, ppm, "R");

    // 2. Rover Footprint Polygon
    ctx.beginPath();
    spec.footprint.forEach(([bx, by], idx) => {
      const cx = bx * ppm;
      const cy = -by * ppm;
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    ctx.fillStyle = spec.holonomic ? "rgba(168, 85, 247, 0.25)" : "rgba(56, 189, 248, 0.24)";
    ctx.fill();
    ctx.strokeStyle = spec.holonomic ? "#c084fc" : "#38bdf8";
    ctx.lineWidth = 2;
    ctx.stroke();

    // 3. Wheel / Sensor Markers so 2WD vs Mecanum is visually unmistakable
    const halfL = spec.length_m * 0.5 * ppm;
    const halfW = spec.width_m * 0.5 * ppm;
    if (spec.holonomic) {
      // 4 Mecanum wheels
      const wheelPositions = [
        [halfL * 0.65, halfW * 0.95],
        [halfL * 0.65, -halfW * 0.95],
        [-halfL * 0.65, halfW * 0.95],
        [-halfL * 0.65, -halfW * 0.95],
      ];
      ctx.fillStyle = "#e9d5ff";
      for (const [wx, wy] of wheelPositions) {
        ctx.fillRect(wx - 4, wy - 2.5, 8, 5);
      }
    } else {
      // 2WD differential rear-mid drive wheels + front caster
      ctx.fillStyle = "#bae6fd";
      ctx.fillRect(-halfL * 0.35 - 5, halfW * 0.95 - 2.5, 10, 5);
      ctx.fillRect(-halfL * 0.35 - 5, -halfW * 0.95 - 2.5, 10, 5);
      ctx.beginPath();
      ctx.arc(halfL * 0.72, 0, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // Front ToF mount indicator
    ctx.fillStyle = "#fbbf24";
    ctx.fillRect(spec.tofX * ppm - 2, -3, 4, 6);

    // 4. Heading Arrow (+X body forward)
    const arrowLen = Math.max(20, spec.length_m * 0.95 * ppm);
    ctx.strokeStyle = "#facc15";
    ctx.fillStyle = "#facc15";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(arrowLen, 0);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(arrowLen + 6, 0);
    ctx.lineTo(arrowLen - 3, -4.5);
    ctx.lineTo(arrowLen - 3, 4.5);
    ctx.closePath();
    ctx.fill();

    ctx.restore();
  }

  function drawUltrasonicArc(ctx, originPxX, originPxY, dirAngleRad, distMm, ppm, tag) {
    if (typeof distMm !== "number" || !Number.isFinite(distMm) || distMm < US_MIN_MM || distMm > US_MAX_MM) {
      return;
    }
    const distM = distMm / 1000.0;
    const radiusPx = distM * ppm;
    const isClose = distMm < 200;
    const strokeCol = isClose ? "rgba(239, 68, 68, 0.95)" : "rgba(34, 197, 94, 0.85)";
    const fillCol = isClose ? "rgba(239, 68, 68, 0.16)" : "rgba(34, 197, 94, 0.13)";

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(originPxX, originPxY);
    ctx.arc(originPxX, originPxY, radiusPx, dirAngleRad - US_CONE_HALF_RAD, dirAngleRad + US_CONE_HALF_RAD);
    ctx.closePath();
    ctx.fillStyle = fillCol;
    ctx.fill();

    ctx.beginPath();
    ctx.arc(originPxX, originPxY, radiusPx, dirAngleRad - US_CONE_HALF_RAD, dirAngleRad + US_CONE_HALF_RAD);
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Label at arc midpoint
    if (radiusPx >= 18) {
      const lx = originPxX + Math.cos(dirAngleRad) * (radiusPx + 10);
      const ly = originPxY + Math.sin(dirAngleRad) * (radiusPx + 10);
      ctx.fillStyle = isClose ? "#fca5a5" : "#86efac";
      ctx.font = "600 10px ui-monospace, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(`${tag}:${Math.round(distMm)}mm`, lx, ly);
    }
    ctx.restore();
  }

  function updateScaleBarHud(majorM) {
    const px = majorM * state.camera.pxPerM;
    els.scaleBarHud.textContent = `${majorM.toFixed(2)} m (${Math.round(px)} px)`;
    els.scaleBarHud.style.minWidth = `${Math.max(56, Math.min(180, Math.round(px)))}px`;
  }

  // ---- 8x8 VL53L5CX Depth Heatmap Canvas ----
  function tofDistanceColor(distMm) {
    const t = Math.max(0, Math.min(1, (distMm - TOF_MIN_MM) / (TOF_MAX_MM - TOF_MIN_MM)));
    // 0.0 (near): #ef4444 -> 0.3: #f59e0b -> 0.65: #22c55e -> 1.0 (far): #0ea5e9
    let r, g, b;
    if (t < 0.33) {
      const k = t / 0.33;
      r = Math.round(239 + (245 - 239) * k);
      g = Math.round(68 + (158 - 68) * k);
      b = Math.round(68 + (11 - 68) * k);
    } else if (t < 0.66) {
      const k = (t - 0.33) / 0.33;
      r = Math.round(245 + (34 - 245) * k);
      g = Math.round(158 + (197 - 158) * k);
      b = Math.round(11 + (94 - 11) * k);
    } else {
      const k = (t - 0.66) / 0.34;
      r = Math.round(34 + (14 - 34) * k);
      g = Math.round(197 + (165 - 197) * k);
      b = Math.round(94 + (233 - 94) * k);
    }
    return `rgb(${r}, ${g}, ${b})`;
  }

  function renderTofHeatmap() {
    const canvas = els.tofCanvas;
    const ctx = canvas.getContext("2d");
    const size = 192;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== size * dpr || canvas.height !== size * dpr) {
      canvas.width = size * dpr;
      canvas.height = size * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0a0f17";
    ctx.fillRect(0, 0, size, size);

    const gridMm = state.tofGridMm;
    const statusArr = state.tofStatus;
    const dim = gridMm.length === 16 ? 4 : 8;
    const cellPx = size / dim;

    for (let r = 0; r < dim; r++) {
      for (let c = 0; c < dim; c++) {
        const idx = r * dim + c;
        const mm = idx < gridMm.length ? Number(gridMm[idx]) : NaN;
        const st = idx < statusArr.length ? Number(statusArr[idx]) : -1;
        const isValidStatus = st === 5 || st === 9;
        const isInRange = Number.isFinite(mm) && mm >= TOF_MIN_MM && mm <= TOF_MAX_MM;
        const valid = isValidStatus && isInRange;

        const x = c * cellPx;
        const y = r * cellPx;

        if (valid) {
          ctx.fillStyle = tofDistanceColor(mm);
          ctx.fillRect(x + 1, y + 1, cellPx - 2, cellPx - 2);
          // Highlight valid status 5 or 9 border
          ctx.strokeStyle = st === 5 ? "rgba(255, 255, 255, 0.72)" : "rgba(186, 230, 253, 0.65)";
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 1.5, y + 1.5, cellPx - 3, cellPx - 3);

          ctx.fillStyle = "#06101b";
          ctx.font = dim === 8 ? "700 8px ui-monospace, monospace" : "700 11px ui-monospace, monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          const txt = mm >= 1000 ? (mm / 1000).toFixed(1) : String(Math.round(mm));
          ctx.fillText(txt, x + cellPx * 0.5, y + cellPx * 0.5);
        } else {
          ctx.fillStyle = "#141d2b";
          ctx.fillRect(x + 1, y + 1, cellPx - 2, cellPx - 2);
          ctx.strokeStyle = "rgba(100, 116, 139, 0.28)";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(x + 2, y + cellPx - 2);
          ctx.lineTo(x + cellPx - 2, y + 2);
          ctx.stroke();

          if (gridMm.length > 0) {
            ctx.fillStyle = "#64748b";
            ctx.font = dim === 8 ? "600 7px ui-monospace, monospace" : "600 10px ui-monospace, monospace";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(st >= 0 ? `s${st}` : "--", x + cellPx * 0.5, y + cellPx * 0.5);
          }
        }
      }
    }

    if (state.tofHoverCell) {
      const { r, c } = state.tofHoverCell;
      if (r >= 0 && r < dim && c >= 0 && c < dim) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2;
        ctx.strokeRect(c * cellPx + 1, r * cellPx + 1, cellPx - 2, cellPx - 2);
      }
    }
  }

  // ---- UI Telemetry Sync ----
  function updateTelemetryUi() {
    // Status pills
    if (state.wsConnected) {
      setPill(els.wsStatusPill, "WS: LIVE", "connected");
    } else {
      setPill(els.wsStatusPill, "WS: RECONNECTING", "disconnected");
    }

    const arState = (state.arcoreTrackingState || "disconnected").toLowerCase();
    if (state.arcoreConnected && arState !== "disconnected") {
      const arVariant =
        arState === "tracking"
          ? "tracking"
          : arState === "limited" || arState === "initializing"
          ? "limited"
          : "lost";
      setPill(els.arcoreStatusPill, `ARCore: ${arState}`, arVariant);
      els.arcoreHzVal.textContent = `${state.arcoreHz.toFixed(1)} Hz`;
    } else if (state.onboardPoseConnected) {
      setPill(els.arcoreStatusPill, "POSE: ONBOARD SLAM (NO CAM)", "tracking");
      els.arcoreHzVal.textContent = `${state.onboardPoseHz.toFixed(1)} Hz (ENC+IMU)`;
    } else {
      setPill(els.arcoreStatusPill, "ARCore: disconnected", "disconnected");
      els.arcoreHzVal.textContent = `${state.arcoreHz.toFixed(1)} Hz`;
    }

    setPill(els.tofStatusPill, state.tofConnected ? "ToF: ONLINE" : "ToF: OFFLINE", state.tofConnected ? "connected" : "disconnected");

    // Profile buttons
    els.profile2wdBtn.classList.toggle("active", state.roverProfile === "2wd");
    els.profileMecanumBtn.classList.toggle("active", state.roverProfile === "mecanum");
    els.activeProfileLabel.textContent = `Profile: ${getProfileSpec(state.roverProfile).label}`;

    // Rates & counters
    els.tofHzVal.textContent = `${state.tofHz.toFixed(1)} Hz`;
    els.clockOffsetVal.textContent = `${state.arcoreClockOffsetMs.toFixed(1)} ms`;
    els.acceptedFramesVal.textContent = String(state.tofAcceptedFrames);
    els.pointCount3dVal.textContent = state.pointCount3d.toLocaleString();
    els.virtualWallCountVal.textContent = String(state.virtualWallCount);
    els.rejBlurVal.textContent = String(state.tofRejectedBlur);
    els.rejAgeVal.textContent = String(state.tofRejectedAge);
    els.rejTrackingVal.textContent = String(state.tofRejectedTracking);

    // |omega_z| meter (0 .. 1.0 rad/s, threshold at 0.65)
    const absOmega = Math.abs(state.omegaZ);
    const pct = Math.max(0, Math.min(100, (absOmega / 1.0) * 100));
    els.omegaZVal.textContent = `${absOmega.toFixed(3)} / ${MAX_OMEGA_Z_RADPS.toFixed(3)} rad/s`;
    els.omegaZBar.style.width = `${pct.toFixed(1)}%`;
    els.omegaZBar.style.backgroundColor =
      absOmega > MAX_OMEGA_Z_RADPS ? "#ef4444" : absOmega > MAX_OMEGA_Z_RADPS * 0.75 ? "#f59e0b" : "#22c55e";

    // Pose
    els.poseXVal.textContent = state.pose.x.toFixed(3);
    els.poseYVal.textContent = state.pose.y.toFixed(3);
    els.poseZVal.textContent = state.pose.z.toFixed(3);
    els.poseRollVal.textContent = state.pose.rollDeg.toFixed(1);
    els.posePitchVal.textContent = state.pose.pitchDeg.toFixed(1);
    els.poseYawVal.textContent = state.pose.yawDeg.toFixed(1);

    // Map stats
    const st = state.mapStats || {};
    els.statFreeVal.textContent = Number(st.free || 0).toLocaleString();
    els.statOccVal.textContent = Number(st.occupied || 0).toLocaleString();
    els.statUnkVal.textContent = Number(st.unknown || 0).toLocaleString();

    // Map info HUD
    if (state.map.widthPx > 0 && state.map.heightPx > 0) {
      els.mapInfoHud.textContent = `Grid: ${state.map.widthPx}×${mHeightLabel()} px @ ${state.map.resolution.toFixed(2)} m/px | Y-Up Nav2`;
    }

    // Ultrasonic cards
    updateUltrasonicCard(els.frontUsCard, els.frontUsVal, els.frontUsSub, els.frontUsBar, state.frontUsMm, "5-10cm low obstacle guard");
    updateUltrasonicCard(els.rearUsCard, els.rearUsVal, els.rearUsSub, els.rearUsBar, state.rearUsMm, "Reverse clearance guard");
  }

  function mHeightLabel() {
    return state.map.heightPx;
  }

  function updateUltrasonicCard(cardEl, valEl, subEl, barEl, distMm, defaultSub) {
    if (typeof distMm !== "number" || !Number.isFinite(distMm) || distMm <= 0) {
      valEl.textContent = "-- mm";
      subEl.textContent = defaultSub;
      barEl.style.width = "0%";
      cardEl.classList.remove("alert");
      return;
    }
    const clamped = Math.max(0, Math.min(US_MAX_MM, distMm));
    const pct = (clamped / US_MAX_MM) * 100;
    const isClose = distMm < 200;
    valEl.textContent = `${Math.round(distMm)} mm (${(distMm / 1000).toFixed(2)} m)`;
    subEl.textContent = isClose ? "LOW OBSTACLE ALERT (< 200 mm)" : defaultSub;
    barEl.style.width = `${pct.toFixed(1)}%`;
    barEl.style.backgroundColor = isClose ? "#ef4444" : "#22c55e";
    cardEl.classList.toggle("alert", isClose);
  }

  function updateCursorHud() {
    const wx = state.editor.cursorWorld.x;
    const wy = state.editor.cursorWorld.y;
    const res = state.map.resolution || LOCKED_RESOLUTION_M;
    const col = Math.floor((wx - state.map.originX) / res);
    const row = Math.floor((wy - state.map.originY) / res);
    els.cursorHud.textContent = `World: (${wx.toFixed(2)}, ${wy.toFixed(2)}) m | Cell: (${col}, ${row}) | Zoom: ${Math.round(state.camera.pxPerM)} px/m`;
  }

  // ---- Incoming Server Messages ----
  function handleStateFrame(msg) {
    if (msg.rover_profile === "2wd" || msg.rover_profile === "mecanum") {
      state.roverProfile = msg.rover_profile;
    }
    if (typeof msg.resolution === "number" && msg.resolution >= MIN_RESOLUTION_GUARD_M) {
      state.resolution = msg.resolution;
    }
    state.arcoreConnected = Boolean(msg.arcore_connected);
    state.arcoreTrackingState = msg.arcore_tracking_state || "disconnected";
    state.arcoreHz = Number(msg.arcore_hz || 0);
    state.arcoreClockOffsetMs = Number(msg.arcore_clock_offset_ms || 0);
    state.poseSource = msg.pose_source || "none";
    state.onboardPoseConnected = Boolean(msg.onboard_pose_connected);
    state.onboardPoseHz = Number(msg.onboard_pose_hz || 0);
    state.tofConnected = Boolean(msg.tof_connected);
    state.tofHz = Number(msg.tof_hz || 0);
    state.tofAcceptedFrames = Number(msg.tof_accepted_frames || 0);
    state.tofRejectedBlur = Number(msg.tof_rejected_blur || 0);
    state.tofRejectedAge = Number(msg.tof_rejected_age || 0);
    state.tofRejectedTracking = Number(msg.tof_rejected_tracking || 0);

    state.pose.x = Number(msg.pose_x_m || 0);
    state.pose.y = Number(msg.pose_y_m || 0);
    state.pose.z = Number(msg.pose_z_m || 0);
    state.pose.rollDeg = Number(msg.pose_roll_deg || 0);
    state.pose.pitchDeg = Number(msg.pose_pitch_deg || 0);
    state.pose.yawDeg = Number(msg.pose_yaw_deg || 0);
    state.omegaZ = Number(msg.omega_z_radps || 0);

    state.frontUsMm = msg.front_us_mm === null || msg.front_us_mm === undefined ? null : Number(msg.front_us_mm);
    state.rearUsMm = msg.rear_us_mm === null || msg.rear_us_mm === undefined ? null : Number(msg.rear_us_mm);

    if (Array.isArray(msg.tof_grid_mm)) state.tofGridMm = msg.tof_grid_mm;
    if (Array.isArray(msg.tof_status)) state.tofStatus = msg.tof_status;
    if (Array.isArray(msg.trajectory)) state.trajectory = msg.trajectory;

    state.pointCount3d = Number(msg.point_count_3d || 0);
    state.virtualWallCount = Number(msg.virtual_wall_count || 0);
    if (msg.map_stats && typeof msg.map_stats === "object") {
      state.mapStats = msg.map_stats;
    }

    if (typeof msg.map_width_px === "number" && msg.map_width_px > 0 && state.map.widthPx === 0) {
      state.map.widthPx = msg.map_width_px;
      state.map.heightPx = Number(msg.map_height_px || 0);
      state.map.originX = Number(msg.map_origin_x_m ?? state.map.originX);
      state.map.originY = Number(msg.map_origin_y_m ?? state.map.originY);
    }

    if (state.camera.followRover) {
      state.camera.xM = state.pose.x;
      state.camera.yM = state.pose.y;
    }

    updateTelemetryUi();
    scheduleRender();
  }

  function handleMapUpdate(msg) {
    if (!msg || typeof msg.width_px !== "number" || typeof msg.height_px !== "number") return;
    if (typeof msg.resolution === "number" && msg.resolution < MIN_RESOLUTION_GUARD_M) {
      setToast(`Rejected server map resolution ${msg.resolution} < 0.01 m/px`, "err");
      return;
    }

    state.map.widthPx = msg.width_px;
    state.map.heightPx = msg.height_px;
    state.map.resolution = Number(msg.resolution || LOCKED_RESOLUTION_M);
    state.map.originX = Number(msg.origin_x_m ?? -6.0);
    state.map.originY = Number(msg.origin_y_m ?? -6.0);
    state.map.data = Array.isArray(msg.data) ? msg.data : [];
    state.map.virtualWalls = msg.virtual_walls ?? null;
    state.map.dirty = true;
    state.editor.pendingStrokes = [];

    if (!state.camera.autoFitted && state.map.widthPx > 0 && state.map.heightPx > 0) {
      fitMapToViewport();
      state.camera.autoFitted = true;
    }

    updateTelemetryUi();
    scheduleRender();
  }

  // ---- WebSocket & REST API ----
  function connectWebSocket() {
    if (state.wsReconnectTimer) {
      clearTimeout(state.wsReconnectTimer);
      state.wsReconnectTimer = null;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/ui`;

    let ws;
    try {
      ws = new WebSocket(wsUrl);
    } catch (_err) {
      scheduleReconnect();
      return;
    }

    state.ws = ws;
    ws.addEventListener("open", () => {
      state.wsConnected = true;
      state.wsReconnectDelayMs = 500;
      updateTelemetryUi();
      fetchInitialMap();
    });

    ws.addEventListener("message", (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "state") {
          handleStateFrame(msg);
        } else if (msg.type === "map") {
          handleMapUpdate(msg);
        }
      } catch (_err) {
        // Ignore malformed frames silently
      }
    });

    ws.addEventListener("close", () => {
      state.wsConnected = false;
      updateTelemetryUi();
      scheduleReconnect();
    });

    ws.addEventListener("error", () => {
      state.wsConnected = false;
      updateTelemetryUi();
    });
  }

  function scheduleReconnect() {
    if (state.wsReconnectTimer) return;
    const delay = state.wsReconnectDelayMs;
    state.wsReconnectDelayMs = Math.min(5000, Math.round(delay * 1.5));
    state.wsReconnectTimer = setTimeout(() => {
      state.wsReconnectTimer = null;
      connectWebSocket();
    }, delay);
  }

  async function apiPost(path, payload) {
    const resp = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    });
    const text = await resp.text();
    let json = {};
    try {
      json = text ? JSON.parse(text) : {};
    } catch (_err) {
      json = { detail: text };
    }
    if (!resp.ok) {
      throw new Error(json.detail || `HTTP ${resp.status}`);
    }
    return json;
  }

  async function fetchInitialMap() {
    try {
      const resp = await fetch("/api/map");
      if (!resp.ok) return;
      const json = await resp.json();
      handleMapUpdate(json);
    } catch (_err) {
      // Server may still be starting; WS push will deliver grid
    }
  }

  // ---- Actions ----
  async function sendVirtualWallStroke(stroke) {
    const payload = {
      type: "virtual_wall",
      action: stroke.action,
      x0_m: Number(stroke.x0_m.toFixed(4)),
      y0_m: Number(stroke.y0_m.toFixed(4)),
      x1_m: Number(stroke.x1_m.toFixed(4)),
      y1_m: Number(stroke.y1_m.toFixed(4)),
      width_m: Number(stroke.width_m.toFixed(3)),
    };
    if (stroke.action !== "clear") {
      state.editor.pendingStrokes.push(payload);
      scheduleRender();
    }
    try {
      const res = await apiPost("/api/virtual_wall", payload);
      if (typeof res.virtual_wall_count === "number") {
        state.virtualWallCount = res.virtual_wall_count;
        updateTelemetryUi();
      }
      if (res.map) {
        handleMapUpdate(res.map);
      } else {
        fetchInitialMap();
      }
      if (stroke.action === "clear") {
        state.editor.pendingStrokes = [];
        setToast("Cleared all virtual walls.", "ok");
      }
    } catch (err) {
      setToast(`Virtual wall failed: ${err.message}`, "err");
    }
  }

  async function switchProfile(profile) {
    try {
      await apiPost("/api/profile", { rover_profile: profile });
      state.roverProfile = profile;
      updateTelemetryUi();
      scheduleRender();
      setToast(`Switched rover profile to ${profile}.`, "ok");
    } catch (err) {
      setToast(`Profile switch failed: ${err.message}`, "err");
    }
  }

  async function triggerZeroHome() {
    try {
      await apiPost("/api/zero_home", { type: "zero_home", origin_x_m: 0.0, origin_y_m: 0.0 });
      setToast("Zeroed home pose to (0.00, 0.00, 0°).", "ok");
      fetchInitialMap();
    } catch (err) {
      setToast(`Zero home failed: ${err.message}`, "err");
    }
  }

  async function triggerResetMap() {
    try {
      await apiPost("/api/reset_map", {});
      state.editor.pendingStrokes = [];
      state.trajectory = [];
      setToast("Map and 3D point cloud reset.", "ok");
      fetchInitialMap();
    } catch (err) {
      setToast(`Reset map failed: ${err.message}`, "err");
    }
  }

  function resolveDownloadUrl(rawPath) {
    if (!rawPath) return null;
    const norm = String(rawPath).replace(/\\/g, "/");
    if (norm.startsWith("http://") || norm.startsWith("https://") || norm.startsWith("/")) {
      return norm;
    }
    const idx = norm.lastIndexOf("/exports/");
    if (idx >= 0) {
      return norm.slice(idx);
    }
    if (norm.startsWith("exports/")) {
      return "/" + norm;
    }
    const base = norm.split("/").pop();
    return `/exports/${encodeURIComponent(base)}`;
  }

  function renderExportResult(res) {
    els.exportResults.classList.add("visible");
    els.exportSummaryText.textContent =
      `Exported "${res.map_name}" (${res.width_px}×${res.height_px} @ ${Number(res.resolution).toFixed(2)} m/px) — ` +
      `Occ: ${res.occupied_cells}, Free: ${res.free_cells}, Unk: ${res.unknown_cells}, 3D Pts: ${res.point_count_3d}`;

    const items = [
      { label: ".pgm", path: res.pgm_path },
      { label: ".yaml", path: res.yaml_path },
      { label: ".ply", path: res.ply_path },
      { label: "2wd_costmap.yaml", path: res.overlay_2wd_path },
      { label: "mecanum_costmap.yaml", path: res.overlay_mecanum_path },
    ];

    els.exportLinks.innerHTML = "";
    for (const item of items) {
      if (!item.path) continue;
      const url = resolveDownloadUrl(item.path);
      const a = document.createElement("a");
      a.className = "export-link";
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener";
      a.download = String(item.path).replace(/\\/g, "/").split("/").pop() || "";
      a.textContent = item.label;
      a.title = item.path;
      els.exportLinks.appendChild(a);
    }
  }

  async function handleExportSubmit(evt) {
    evt.preventDefault();
    const mapName = els.mapNameInput.value.trim() || "room_map";
    try {
      const resolution = validateResolutionGuard(LOCKED_RESOLUTION_M);
      els.exportBtn.disabled = true;
      setToast("Exporting Nav2 map, 3D PLY, and costmap overlays...");
      const res = await apiPost("/api/export", {
        type: "export_map",
        map_name: mapName,
        resolution,
        include_virtual_walls: els.includeWallsChk.checked,
        export_ply: els.exportPlyChk.checked,
        rover_profile: els.exportOverlaySelect.value,
      });
      renderExportResult(res);
      setToast(`Exported ${res.map_name} successfully.`, "ok");
    } catch (err) {
      setToast(`Export failed: ${err.message}`, "err");
    } finally {
      els.exportBtn.disabled = false;
    }
  }

  // ---- Camera & Brush Controls ----
  function setEditorMode(mode) {
    state.editor.mode = mode;
    els.modePanBtn.classList.toggle("active-mode", mode === "pan");
    els.modeDrawBtn.classList.toggle("active-mode", mode === "draw");
    els.modeEraseBtn.classList.toggle("active-mode", mode === "erase");
    els.gridCanvas.classList.toggle("mode-draw", mode === "draw");
    els.gridCanvas.classList.toggle("mode-erase", mode === "erase");
  }

  function zoomAtScreenPoint(factor, sx, sy) {
    const { width: viewW, height: viewH } = getCanvasCssSize();
    const before = screenToWorld(sx, sy, viewW, viewH);
    const nextPpm = Math.max(12, Math.min(600, state.camera.pxPerM * factor));
    state.camera.pxPerM = nextPpm;
    const after = screenToWorld(sx, sy, viewW, viewH);
    state.camera.xM += before.wx - after.wx;
    state.camera.yM += before.wy - after.wy;
    updateCursorHud();
    scheduleRender();
  }

  function fitMapToViewport() {
    const { width: viewW, height: viewH } = getCanvasCssSize();
    const m = state.map;
    if (m.widthPx > 0 && m.heightPx > 0) {
      const worldW = m.widthPx * m.resolution;
      const worldH = m.heightPx * m.resolution;
      state.camera.xM = m.originX + worldW * 0.5;
      state.camera.yM = m.originY + worldH * 0.5;
      const fitScale = Math.min((viewW * 0.9) / worldW, (viewH * 0.9) / worldH);
      state.camera.pxPerM = Math.max(12, Math.min(300, fitScale));
    } else {
      state.camera.xM = 0;
      state.camera.yM = 0;
      state.camera.pxPerM = 75;
    }
    state.camera.followRover = false;
    els.followRoverBtn.textContent = "Follow: OFF";
    els.followRoverBtn.classList.remove("active-mode");
    updateCursorHud();
    scheduleRender();
  }

  function getPointerLocalPos(evt) {
    const rect = els.gridCanvas.getBoundingClientRect();
    return {
      sx: evt.clientX - rect.left,
      sy: evt.clientY - rect.top,
      viewW: Math.max(1, rect.width),
      viewH: Math.max(1, rect.height),
    };
  }

  function bindCanvasInteractions() {
    const canvas = els.gridCanvas;

    canvas.addEventListener("contextmenu", (evt) => evt.preventDefault());

    canvas.addEventListener("pointerdown", (evt) => {
      const { sx, sy, viewW, viewH } = getPointerLocalPos(evt);
      const world = screenToWorld(sx, sy, viewW, viewH);
      state.editor.cursorWorld = { x: world.wx, y: world.wy };
      state.editor.isDragging = true;
      state.editor.activePointerId = evt.pointerId;
      state.editor.lastScreenX = sx;
      state.editor.lastScreenY = sy;

      const forcePan = evt.button === 1 || evt.button === 2 || state.editor.spaceHeld || state.editor.mode === "pan";
      state.editor.dragPanning = forcePan;

      if (forcePan) {
        canvas.classList.add("dragging");
        if (state.camera.followRover) {
          state.camera.followRover = false;
          els.followRoverBtn.textContent = "Follow: OFF";
          els.followRoverBtn.classList.remove("active-mode");
        }
      } else {
        state.editor.strokeStartWorld = world;
        state.editor.strokeLastWorld = world;
        state.editor.strokeMoved = false;
      }

      if (canvas.setPointerCapture) {
        try {
          canvas.setPointerCapture(evt.pointerId);
        } catch (_err) {
          // Ignore synthetic event without active pointer
        }
      }
      updateCursorHud();
      scheduleRender();
    });

    canvas.addEventListener("pointermove", (evt) => {
      const { sx, sy, viewW, viewH } = getPointerLocalPos(evt);
      const world = screenToWorld(sx, sy, viewW, viewH);
      state.editor.cursorWorld = { x: world.wx, y: world.wy };
      updateCursorHud();

      if (!state.editor.isDragging) return;

      if (state.editor.dragPanning) {
        const dx = sx - state.editor.lastScreenX;
        const dy = sy - state.editor.lastScreenY;
        state.editor.lastScreenX = sx;
        state.editor.lastScreenY = sy;
        state.camera.xM -= dx / state.camera.pxPerM;
        state.camera.yM += dy / state.camera.pxPerM;
        scheduleRender();
      } else if (state.editor.strokeStartWorld) {
        const dx = world.wx - state.editor.strokeStartWorld.wx;
        const dy = world.wy - state.editor.strokeStartWorld.wy;
        const dist = Math.hypot(dx, dy);
        state.editor.strokeLastWorld = world;
        if (dist >= 0.06) {
          state.editor.strokeMoved = true;
          const start = state.editor.strokeStartWorld;
          state.editor.strokeStartWorld = world;
          sendVirtualWallStroke({
            action: state.editor.mode === "erase" ? "erase" : "draw",
            x0_m: start.wx,
            y0_m: start.wy,
            x1_m: world.wx,
            y1_m: world.wy,
            width_m: state.editor.widthM,
          });
        } else {
          scheduleRender();
        }
      }
    });

    function finishDrag(evt) {
      if (!state.editor.isDragging) return;
      if (!state.editor.dragPanning && state.editor.strokeStartWorld) {
        const start = state.editor.strokeStartWorld;
        const end = state.editor.strokeLastWorld || start;
        const dist = Math.hypot(end.wx - start.wx, end.wy - start.wy);
        if (!state.editor.strokeMoved || dist >= 0.005) {
          sendVirtualWallStroke({
            action: state.editor.mode === "erase" ? "erase" : "draw",
            x0_m: start.wx,
            y0_m: start.wy,
            x1_m: end.wx,
            y1_m: end.wy,
            width_m: state.editor.widthM,
          });
        }
      }
      state.editor.isDragging = false;
      state.editor.dragPanning = false;
      state.editor.strokeStartWorld = null;
      state.editor.strokeLastWorld = null;
      state.editor.strokeMoved = false;
      canvas.classList.remove("dragging");
      if (evt && canvas.releasePointerCapture && state.editor.activePointerId !== null) {
        try {
          canvas.releasePointerCapture(state.editor.activePointerId);
        } catch (_err) {
          // Ignore
        }
      }
      state.editor.activePointerId = null;
      scheduleRender();
    }

    canvas.addEventListener("pointerup", finishDrag);
    canvas.addEventListener("pointercancel", finishDrag);

    canvas.addEventListener(
      "wheel",
      (evt) => {
        evt.preventDefault();
        const { sx, sy } = getPointerLocalPos(evt);
        const factor = evt.deltaY < 0 ? 1.15 : 1 / 1.15;
        zoomAtScreenPoint(factor, sx, sy);
      },
      { passive: false }
    );

    // 8x8 ToF Heatmap hover inspection
    els.tofCanvas.addEventListener("mousemove", (evt) => {
      const rect = els.tofCanvas.getBoundingClientRect();
      const dim = state.tofGridMm.length === 16 ? 4 : 8;
      const c = Math.max(0, Math.min(dim - 1, Math.floor(((evt.clientX - rect.left) / rect.width) * dim)));
      const r = Math.max(0, Math.min(dim - 1, Math.floor(((evt.clientY - rect.top) / rect.height) * dim)));
      state.tofHoverCell = { r, c };
      const idx = r * dim + c;
      const mm = idx < state.tofGridMm.length ? Number(state.tofGridMm[idx]) : NaN;
      const st = idx < state.tofStatus.length ? Number(state.tofStatus[idx]) : -1;
      const mmLabel = Number.isFinite(mm) ? `${Math.round(mm)}mm` : "--";
      els.tofHoverVal.textContent = `[${r},${c}] ${mmLabel} (s${st})`;
      renderTofHeatmap();
    });

    els.tofCanvas.addEventListener("mouseleave", () => {
      state.tofHoverCell = null;
      els.tofHoverVal.textContent = "Hover zone";
      renderTofHeatmap();
    });

    window.addEventListener("keydown", (evt) => {
      if (evt.code === "Space" && document.activeElement === document.body) {
        state.editor.spaceHeld = true;
      }
    });
    window.addEventListener("keyup", (evt) => {
      if (evt.code === "Space") {
        state.editor.spaceHeld = false;
      }
    });
  }

  function bindUiEvents() {
    els.profile2wdBtn.addEventListener("click", () => switchProfile("2wd"));
    els.profileMecanumBtn.addEventListener("click", () => switchProfile("mecanum"));
    els.zeroHomeBtn.addEventListener("click", triggerZeroHome);
    els.resetMapBtn.addEventListener("click", triggerResetMap);

    els.modePanBtn.addEventListener("click", () => setEditorMode("pan"));
    els.modeDrawBtn.addEventListener("click", () => setEditorMode("draw"));
    els.modeEraseBtn.addEventListener("click", () => setEditorMode("erase"));

    els.clearWallsBtn.addEventListener("click", () => {
      sendVirtualWallStroke({
        action: "clear",
        x0_m: 0,
        y0_m: 0,
        x1_m: 0,
        y1_m: 0,
        width_m: state.editor.widthM,
      });
    });

    els.wallWidthSelect.addEventListener("change", () => {
      const w = Number(els.wallWidthSelect.value);
      if (Number.isFinite(w) && w >= 0.02 && w <= 0.5) {
        state.editor.widthM = w;
      }
    });

    els.zoomInBtn.addEventListener("click", () => {
      const { width, height } = getCanvasCssSize();
      zoomAtScreenPoint(1.25, width * 0.5, height * 0.5);
    });

    els.zoomOutBtn.addEventListener("click", () => {
      const { width, height } = getCanvasCssSize();
      zoomAtScreenPoint(1 / 1.25, width * 0.5, height * 0.5);
    });

    els.fitMapBtn.addEventListener("click", fitMapToViewport);

    els.followRoverBtn.addEventListener("click", () => {
      state.camera.followRover = !state.camera.followRover;
      els.followRoverBtn.textContent = state.camera.followRover ? "Follow: ON" : "Follow: OFF";
      els.followRoverBtn.classList.toggle("active-mode", state.camera.followRover);
      if (state.camera.followRover) {
        state.camera.xM = state.pose.x;
        state.camera.yM = state.pose.y;
        scheduleRender();
      }
    });

    els.exportForm.addEventListener("submit", handleExportSubmit);

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => scheduleRender());
      ro.observe(els.canvasStage);
    } else {
      window.addEventListener("resize", () => scheduleRender());
    }
  }

  function init() {
    bindUiEvents();
    bindCanvasInteractions();
    updateTelemetryUi();
    updateCursorHud();
    scheduleRender();
    fetchInitialMap();
    connectWebSocket();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
