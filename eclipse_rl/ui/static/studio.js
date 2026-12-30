/**
 * EclipseRL v3.1 — Reward & State Setter Studio Frontend Controller
 * Pure Vanilla JS + HiDPI Canvas2D (Per-Tick Chart, Share Chart, 3D/2D State Arena Preview).
 * Zero external CDN dependencies. 100% English UI.
 */
(function (global) {
  "use strict";

  // ---------------------------------------------------------------------------
  // Constants & Color Palette
  // ---------------------------------------------------------------------------
  const SERIES_COLORS = [
    "#38bdf8", // cyan
    "#818cf8", // indigo
    "#34d399", // emerald
    "#fbbf24", // amber
    "#fb7185", // rose
    "#fb923c", // orange
    "#2dd4bf", // teal
    "#c084fc", // purple
    "#a3e635", // lime
    "#f472b6", // pink
  ];

  const CATEGORY_LABELS = {
    core: "Core",
    ball: "Ball",
    player: "Player",
    combat: "Combat",
    modes: "Extra Modes",
  };

  const DEFAULT_BOUNDS = {
    half_x: 4096,
    half_y: 5120,
    ceil_z: 2044,
    goal_half_x: 893,
    goal_z: 642,
    ball_radius: 92.75,
  };

  const CUSTOM_RANGE_GROUPS = [
    { label: "Ball X (uu)", minKey: "ball_x_min", maxKey: "ball_x_max", lo: -4000, hi: 4000, step: 50 },
    { label: "Ball Y (uu)", minKey: "ball_y_min", maxKey: "ball_y_max", lo: -5000, hi: 5000, step: 50 },
    { label: "Ball Z (uu)", minKey: "ball_z_min", maxKey: "ball_z_max", lo: 93, hi: 1950, step: 25 },
    { label: "Ball Speed (uu/s)", minKey: "ball_speed_min", maxKey: "ball_speed_max", lo: 0, hi: 4000, step: 50 },
    { label: "Blue Car X (uu)", minKey: "car_blue_x_min", maxKey: "car_blue_x_max", lo: -3950, hi: 3950, step: 50 },
    { label: "Blue Car Y (uu)", minKey: "car_blue_y_min", maxKey: "car_blue_y_max", lo: -4950, hi: 4950, step: 50 },
    { label: "Blue Car Z (uu)", minKey: "car_blue_z_min", maxKey: "car_blue_z_max", lo: 17, hi: 1900, step: 25 },
    { label: "Orange Car X (uu)", minKey: "car_orange_x_min", maxKey: "car_orange_x_max", lo: -3950, hi: 3950, step: 50 },
    { label: "Orange Car Y (uu)", minKey: "car_orange_y_min", maxKey: "car_orange_y_max", lo: -4950, hi: 4950, step: 50 },
    { label: "Orange Car Z (uu)", minKey: "car_orange_z_min", maxKey: "car_orange_z_max", lo: 17, hi: 1900, step: 25 },
    { label: "Car Speed (uu/s)", minKey: "car_speed_min", maxKey: "car_speed_max", lo: 0, hi: 2300, step: 50 },
    { label: "Car Boost (0-100)", minKey: "car_boost_min", maxKey: "car_boost_max", lo: 0, hi: 100, step: 5 },
  ];

  const CUSTOM_PAIR_KEYS = new Set();
  CUSTOM_RANGE_GROUPS.forEach((g) => {
    CUSTOM_PAIR_KEYS.add(g.minKey);
    CUSTOM_PAIR_KEYS.add(g.maxKey);
  });

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  let uidCounter = 1;
  function nextUid() {
    uidCounter += 1;
    return "c_" + uidCounter + "_" + Math.random().toString(36).slice(2, 6);
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function deepClone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function escapeHtml(str) {
    return String(str === null || str === undefined ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, digits) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "--";
    const d = digits === undefined ? 2 : digits;
    return Number(v).toFixed(d);
  }

  function fmtSigned(v, digits) {
    if (v === null || v === undefined || !Number.isFinite(Number(v))) return "--";
    const n = Number(v);
    const d = digits === undefined ? 3 : digits;
    return (n >= 0 ? "+" : "") + n.toFixed(d);
  }

  function slugify(name) {
    return (
      String(name || "recipe")
        .toLowerCase()
        .replace(/[^a-z0-9_-]+/g, "_")
        .replace(/^_+|_+$/g, "") || "recipe"
    );
  }

  function showToast(msg, type) {
    if (global.EclipseApp && typeof global.EclipseApp.showToast === "function") {
      global.EclipseApp.showToast(msg, type);
      return;
    }
    const container = $("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = "toast " + (type || "info");
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => el.remove(), 3400);
  }

  async function apiFetch(url, options) {
    if (global.EclipseApp && typeof global.EclipseApp.apiFetch === "function") {
      return global.EclipseApp.apiFetch(url, options);
    }
    const opts = Object.assign({ headers: {} }, options || {});
    if (opts.body && typeof opts.body === "object" && !(opts.body instanceof FormData)) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(url, opts);
    if (!resp.ok) {
      let msg = "HTTP " + resp.status;
      try {
        const j = await resp.json();
        if (j && (j.error || j.detail || j.message)) msg = j.error || j.detail || j.message;
      } catch (_) {}
      throw new Error(msg);
    }
    return resp.json();
  }

  function downloadJson(filename, data) {
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function getCompColor(index) {
    return SERIES_COLORS[index % SERIES_COLORS.length];
  }

  // ---------------------------------------------------------------------------
  // HiDPI Canvas2D: Per-Tick Reward Component Chart
  // ---------------------------------------------------------------------------
  class RewardTickChart {
    constructor(canvas, legendEl) {
      this.canvas = canvas;
      this.ctx = canvas ? canvas.getContext("2d") : null;
      this.legendEl = legendEl;
      this.width = 0;
      this.height = 0;
      this.ticks = [];
      this.series = []; // [{ key, label, color, values, isTotal }]
      this.events = []; // [{ tick, label }]
      this.hiddenKeys = new Set();
      this.hoverIdx = -1;

      if (this.canvas) {
        this.canvas.addEventListener("mousemove", (e) => this._onMove(e));
        this.canvas.addEventListener("mouseleave", () => {
          if (this.hoverIdx !== -1) {
            this.hoverIdx = -1;
            this.render();
          }
        });
        if (typeof ResizeObserver !== "undefined") {
          this._ro = new ResizeObserver(() => this.resize());
          this._ro.observe(this.canvas.parentElement || this.canvas);
        }
        this.resize();
      }
    }

    setResult(ticks, seriesList, events) {
      this.ticks = Array.isArray(ticks) ? ticks : [];
      this.series = Array.isArray(seriesList) ? seriesList : [];
      this.events = Array.isArray(events) ? events : [];
      this.hoverIdx = -1;
      this._renderLegend();
      this.render();
    }

    resize() {
      if (!this.canvas || !this.ctx) return;
      const parent = this.canvas.parentElement;
      const rect = parent ? parent.getBoundingClientRect() : this.canvas.getBoundingClientRect();
      const w = Math.floor(rect.width);
      const h = Math.floor(rect.height);
      if (w <= 0 || h <= 0) return;
      const dpr = Math.min(global.devicePixelRatio || 1, 2.5);
      this.width = w;
      this.height = h;
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.render();
    }

    _renderLegend() {
      if (!this.legendEl) return;
      this.legendEl.innerHTML = "";
      this.series.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "legend-item" + (this.hiddenKeys.has(s.key) ? " muted" : "");
        btn.innerHTML =
          '<span class="legend-swatch" style="background:' +
          s.color +
          '"></span><span>' +
          escapeHtml(s.label) +
          "</span>";
        btn.addEventListener("click", () => {
          if (this.hiddenKeys.has(s.key)) this.hiddenKeys.delete(s.key);
          else this.hiddenKeys.add(s.key);
          btn.classList.toggle("muted", this.hiddenKeys.has(s.key));
          this.render();
        });
        this.legendEl.appendChild(btn);
      });
    }

    _getPlot() {
      const left = 48;
      const right = Math.max(left + 10, this.width - 14);
      const top = 20;
      const bottom = Math.max(top + 10, this.height - 22);
      return { left, right, top, bottom, width: right - left, height: bottom - top };
    }

    _onMove(e) {
      if (!this.ticks.length) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const plot = this._getPlot();
      if (mx < plot.left || mx > plot.right) {
        if (this.hoverIdx !== -1) {
          this.hoverIdx = -1;
          this.render();
        }
        return;
      }
      const frac = (mx - plot.left) / Math.max(1, plot.width);
      const idx = clamp(Math.round(frac * (this.ticks.length - 1)), 0, this.ticks.length - 1);
      if (idx !== this.hoverIdx) {
        this.hoverIdx = idx;
        this.render();
      }
    }

    render() {
      if (!this.ctx || this.width <= 0 || this.height <= 0) return;
      const ctx = this.ctx;
      const w = this.width;
      const h = this.height;
      ctx.clearRect(0, 0, w, h);

      const plot = this._getPlot();
      ctx.fillStyle = "rgba(6, 10, 18, 0.72)";
      ctx.fillRect(plot.left, plot.top, plot.width, plot.height);

      const visible = this.series.filter((s) => !this.hiddenKeys.has(s.key));
      if (!this.ticks.length || !visible.length) {
        ctx.fillStyle = "#64748b";
        ctx.font = '500 12px "Inter", system-ui, sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("Add enabled reward components to run live scenario test", plot.left + plot.width / 2, plot.top + plot.height / 2);
        return;
      }

      let minV = 0;
      let maxV = 0;
      visible.forEach((s) => {
        for (let i = 0; i < s.values.length; i++) {
          const v = Number(s.values[i]);
          if (Number.isFinite(v)) {
            if (v < minV) minV = v;
            if (v > maxV) maxV = v;
          }
        }
      });
      if (Math.abs(maxV - minV) < 1e-6) {
        minV -= 0.5;
        maxV += 0.5;
      } else {
        const pad = (maxV - minV) * 0.12;
        minV -= pad;
        maxV += pad;
      }

      const n = this.ticks.length;
      const xFor = (i) => (n <= 1 ? plot.left + plot.width * 0.5 : plot.left + (i / (n - 1)) * plot.width);
      const yFor = (v) => plot.bottom - ((v - minV) / (maxV - minV)) * plot.height;

      // Grid lines & Y-axis labels
      ctx.strokeStyle = "rgba(30, 41, 59, 0.75)";
      ctx.lineWidth = 1;
      ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const rows = 4;
      for (let r = 0; r <= rows; r++) {
        const frac = r / rows;
        const y = Math.round(plot.top + frac * plot.height) + 0.5;
        const val = maxV - frac * (maxV - minV);
        ctx.beginPath();
        ctx.moveTo(plot.left, y);
        ctx.lineTo(plot.right, y);
        ctx.stroke();
        ctx.fillText(Math.abs(val) >= 10 ? val.toFixed(1) : val.toFixed(2), plot.left - 6, y);
      }

      // Zero baseline
      if (minV < 0 && maxV > 0) {
        const zy = Math.round(yFor(0)) + 0.5;
        ctx.save();
        ctx.strokeStyle = "rgba(148, 163, 184, 0.42)";
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(plot.left, zy);
        ctx.lineTo(plot.right, zy);
        ctx.stroke();
        ctx.restore();
      }

      // Scenario Event Markers
      if (this.events.length) {
        ctx.save();
        ctx.font = '600 9.5px "JetBrains Mono", ui-monospace, monospace';
        this.events.forEach((ev) => {
          const tickIdx = this.ticks.indexOf(ev.tick);
          const idx = tickIdx >= 0 ? tickIdx : clamp(Number(ev.tick) || 0, 0, n - 1);
          const ex = Math.round(xFor(idx)) + 0.5;
          ctx.strokeStyle = "rgba(251, 191, 36, 0.35)";
          ctx.setLineDash([2, 3]);
          ctx.beginPath();
          ctx.moveTo(ex, plot.top);
          ctx.lineTo(ex, plot.bottom);
          ctx.stroke();
          ctx.setLineDash([]);

          const lbl = String(ev.label || "").slice(0, 14);
          if (lbl) {
            ctx.fillStyle = "#fbbf24";
            ctx.textAlign = ex > plot.right - 55 ? "right" : "left";
            ctx.textBaseline = "bottom";
            ctx.fillText(lbl, ex + (ex > plot.right - 55 ? -3 : 3), plot.top - 4);
          }
        });
        ctx.restore();
      }

      // X-axis tick labels
      ctx.fillStyle = "#64748b";
      ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const xSteps = Math.min(6, n);
      for (let t = 0; t < xSteps; t++) {
        const idx = xSteps === 1 ? 0 : Math.round((t / (xSteps - 1)) * (n - 1));
        ctx.fillText("t" + this.ticks[idx], xFor(idx), plot.bottom + 5);
      }

      // Draw series lines (components first, total on top)
      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.left, plot.top - 2, plot.width, plot.height + 4);
      ctx.clip();

      const ordered = visible.slice().sort((a, b) => (a.isTotal ? 1 : 0) - (b.isTotal ? 1 : 0));
      ordered.forEach((s) => {
        ctx.beginPath();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.isTotal ? 2.4 : 1.6;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        if (s.isTotal) {
          ctx.shadowColor = "rgba(248, 250, 252, 0.25)";
          ctx.shadowBlur = 4;
        } else {
          ctx.shadowBlur = 0;
        }
        let started = false;
        for (let i = 0; i < n; i++) {
          const v = Number(s.values[i]);
          if (!Number.isFinite(v)) continue;
          const x = xFor(i);
          const y = yFor(v);
          if (!started) {
            ctx.moveTo(x, y);
            started = true;
          } else {
            ctx.lineTo(x, y);
          }
        }
        ctx.stroke();
      });
      ctx.restore();

      // Hover Crosshair & Tooltip
      if (this.hoverIdx >= 0 && this.hoverIdx < n) {
        const hx = Math.round(xFor(this.hoverIdx)) + 0.5;
        ctx.save();
        ctx.strokeStyle = "rgba(148, 163, 184, 0.5)";
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx, plot.top);
        ctx.lineTo(hx, plot.bottom);
        ctx.stroke();
        ctx.setLineDash([]);

        const rowsData = [];
        visible.forEach((s) => {
          const v = Number(s.values[this.hoverIdx]);
          if (!Number.isFinite(v)) return;
          const hy = yFor(v);
          ctx.beginPath();
          ctx.arc(hx, hy, s.isTotal ? 4 : 3, 0, Math.PI * 2);
          ctx.fillStyle = "#090d16";
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = s.color;
          ctx.stroke();
          rowsData.push({ label: s.label, color: s.color, val: fmtSigned(v, 3) });
        });

        if (rowsData.length) {
          const header = "Tick " + this.ticks[this.hoverIdx];
          ctx.font = '600 10.5px "JetBrains Mono", ui-monospace, monospace';
          let boxW = ctx.measureText(header).width + 20;
          rowsData.forEach((r) => {
            const lw = ctx.measureText(r.label + "  " + r.val).width + 30;
            if (lw > boxW) boxW = lw;
          });
          const boxH = 24 + rowsData.length * 16;
          let bx = hx + 10;
          if (bx + boxW > plot.right) bx = hx - boxW - 10;
          if (bx < plot.left) bx = plot.left + 4;
          const by = plot.top + 4;

          ctx.fillStyle = "rgba(9, 13, 22, 0.94)";
          ctx.strokeStyle = "#334155";
          ctx.lineWidth = 1;
          ctx.fillRect(bx, by, boxW, boxH);
          ctx.strokeRect(bx, by, boxW, boxH);

          ctx.fillStyle = "#94a3b8";
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          ctx.fillText(header, bx + 8, by + 6);

          rowsData.forEach((r, idx) => {
            const ry = by + 22 + idx * 16;
            ctx.fillStyle = r.color;
            ctx.fillRect(bx + 8, ry + 2, 7, 7);
            ctx.fillStyle = "#cbd5e1";
            ctx.textAlign = "left";
            ctx.fillText(r.label, bx + 19, ry);
            ctx.fillStyle = "#f8fafc";
            ctx.textAlign = "right";
            ctx.fillText(r.val, bx + boxW - 8, ry);
          });
        }
        ctx.restore();
      }
    }
  }

  // ---------------------------------------------------------------------------
  // HiDPI Canvas2D: Contribution Share Horizontal Bar Chart
  // ---------------------------------------------------------------------------
  class RewardShareChart {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas ? canvas.getContext("2d") : null;
      this.width = 0;
      this.height = 0;
      this.items = []; // [{ id, label, share, total, color }]

      if (this.canvas) {
        if (typeof ResizeObserver !== "undefined") {
          this._ro = new ResizeObserver(() => this.resize());
          this._ro.observe(this.canvas.parentElement || this.canvas);
        }
        this.resize();
      }
    }

    setItems(items) {
      this.items = Array.isArray(items) ? items : [];
      this.render();
    }

    resize() {
      if (!this.canvas || !this.ctx) return;
      const parent = this.canvas.parentElement;
      const rect = parent ? parent.getBoundingClientRect() : this.canvas.getBoundingClientRect();
      const w = Math.floor(rect.width);
      const h = Math.floor(rect.height);
      if (w <= 0 || h <= 0) return;
      const dpr = Math.min(global.devicePixelRatio || 1, 2.5);
      this.width = w;
      this.height = h;
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.render();
    }

    render() {
      if (!this.ctx || this.width <= 0 || this.height <= 0) return;
      const ctx = this.ctx;
      const w = this.width;
      const h = this.height;
      ctx.clearRect(0, 0, w, h);

      if (!this.items.length) {
        ctx.fillStyle = "#64748b";
        ctx.font = '500 12px "Inter", system-ui, sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("No active reward contribution data yet", w / 2, h / 2);
        return;
      }

      const maxRows = Math.min(this.items.length, 7);
      const padTop = 10;
      const padBottom = 10;
      const padLeft = 108;
      const padRight = 98;
      const availH = Math.max(20, h - padTop - padBottom);
      const rowH = Math.min(26, availH / maxRows);
      const barH = Math.max(9, Math.min(14, rowH - 8));
      const barMaxW = Math.max(30, w - padLeft - padRight);

      for (let i = 0; i < maxRows; i++) {
        const it = this.items[i];
        const share = clamp(Number(it.share) || 0, 0, 100);
        const cy = padTop + i * rowH + rowH * 0.5;
        const barY = cy - barH * 0.5;
        const isDominant = share >= 60 && this.items.length > 1;

        // Label
        ctx.font = '600 11px "Inter", system-ui, sans-serif';
        ctx.fillStyle = isDominant ? "#fde68a" : "#cbd5e1";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        const lbl = it.label.length > 14 ? it.label.slice(0, 13) + "…" : it.label;
        ctx.fillText(lbl, padLeft - 8, cy);

        // Track
        ctx.fillStyle = "#162033";
        ctx.fillRect(padLeft, barY, barMaxW, barH);

        // Fill
        const fillW = Math.max(share > 0 ? 2 : 0, (share / 100) * barMaxW);
        ctx.fillStyle = isDominant ? "#fbbf24" : it.color || "#38bdf8";
        ctx.fillRect(padLeft, barY, fillW, barH);

        // Value text: "42.1% (+1.23)"
        ctx.font = '600 10.5px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillStyle = isDominant ? "#fbbf24" : "#f1f5f9";
        ctx.textAlign = "left";
        ctx.fillText(share.toFixed(1) + "%  " + fmtSigned(it.total, 2), padLeft + barMaxW + 7, cy);
      }
    }
  }

  // ---------------------------------------------------------------------------
  // HiDPI Canvas2D: Interactive 3D / Top-Down State Setter Arena Preview
  // ---------------------------------------------------------------------------
  class StateArenaPreview {
    constructor(canvas, callbacks) {
      this.canvas = canvas;
      this.ctx = canvas ? canvas.getContext("2d") : null;
      this.cb = callbacks || {};
      this.bounds = Object.assign({}, DEFAULT_BOUNDS);
      this.width = 0;
      this.height = 0;

      // View state
      this.viewMode = "3d"; // "3d" | "2d"
      this.placeMode = "none"; // "none" | "ball" | "car"
      this.cloudMode = false;
      this.samples = [];
      this.zoneBox = null; // optional CustomScenario bounding ranges to draw

      // 3D Orbit Camera
      this.yaw = 0.68;
      this.pitch = 0.56;
      this.dist = 9200;
      this.fovDeg = 46;

      // Cached camera basis for 3D raycasting
      this._cam = null;
      this._dragging = false;
      this._lastX = 0;
      this._lastY = 0;
      this._hoverWorld = null;

      if (this.canvas) {
        this._attachEvents();
        if (typeof ResizeObserver !== "undefined") {
          this._ro = new ResizeObserver(() => this.resize());
          this._ro.observe(this.canvas.parentElement || this.canvas);
        }
        this.resize();
      }
    }

    setBounds(b) {
      if (b && typeof b === "object") {
        this.bounds = Object.assign({}, DEFAULT_BOUNDS, b);
        this.render();
      }
    }

    setSamples(samples, cloudMode) {
      this.samples = Array.isArray(samples) ? samples : [];
      if (cloudMode !== undefined) this.cloudMode = Boolean(cloudMode);
      this.render();
    }

    setCloudMode(on) {
      this.cloudMode = Boolean(on);
      this.render();
    }

    setViewMode(mode) {
      this.viewMode = mode === "2d" ? "2d" : "3d";
      this.render();
    }

    setPlaceMode(mode) {
      this.placeMode = mode === "ball" || mode === "car" ? mode : "none";
      if (this.canvas) {
        this.canvas.classList.toggle("place-mode", this.placeMode !== "none");
      }
      this.render();
    }

    setZoneBox(params) {
      this.zoneBox = params || null;
      this.render();
    }

    resetCamera() {
      this.yaw = 0.68;
      this.pitch = 0.56;
      this.dist = 9200;
      this.render();
    }

    resize() {
      if (!this.canvas || !this.ctx) return;
      const parent = this.canvas.parentElement;
      const rect = parent ? parent.getBoundingClientRect() : this.canvas.getBoundingClientRect();
      const w = Math.floor(rect.width);
      const h = Math.floor(rect.height);
      if (w <= 0 || h <= 0) return;
      const dpr = Math.min(global.devicePixelRatio || 1, 2.5);
      this.width = w;
      this.height = h;
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.render();
    }

    _attachEvents() {
      const c = this.canvas;
      c.addEventListener("mousedown", (e) => {
        if (this.placeMode !== "none") {
          const rect = c.getBoundingClientRect();
          const pt = this._screenToFloor(e.clientX - rect.left, e.clientY - rect.top);
          if (pt && typeof this.cb.onPlace === "function") {
            this.cb.onPlace(this.placeMode, pt[0], pt[1]);
          }
          return;
        }
        if (this.viewMode !== "3d") return;
        this._dragging = true;
        this._lastX = e.clientX;
        this._lastY = e.clientY;
      });

      window.addEventListener("mousemove", (e) => {
        if (this._dragging) {
          const dx = e.clientX - this._lastX;
          const dy = e.clientY - this._lastY;
          this._lastX = e.clientX;
          this._lastY = e.clientY;
          this.yaw -= dx * 0.008;
          this.pitch = clamp(this.pitch + dy * 0.007, 0.14, 1.48);
          this.render();
        }
      });

      window.addEventListener("mouseup", () => {
        this._dragging = false;
      });

      c.addEventListener("mousemove", (e) => {
        if (this._dragging) return;
        const rect = c.getBoundingClientRect();
        const pt = this._screenToFloor(e.clientX - rect.left, e.clientY - rect.top);
        this._hoverWorld = pt;
        if (typeof this.cb.onHover === "function") {
          this.cb.onHover(pt, this.placeMode);
        }
        if (this.placeMode !== "none") {
          this.render();
        }
      });

      c.addEventListener("mouseleave", () => {
        this._hoverWorld = null;
        if (typeof this.cb.onHover === "function") {
          this.cb.onHover(null, this.placeMode);
        }
        if (this.placeMode !== "none") this.render();
      });

      c.addEventListener(
        "wheel",
        (e) => {
          if (this.viewMode !== "3d") return;
          e.preventDefault();
          this.dist = clamp(this.dist * (e.deltaY > 0 ? 1.09 : 0.92), 3800, 16500);
          this.render();
        },
        { passive: false }
      );

      c.addEventListener("dblclick", () => {
        if (this.placeMode === "none") this.resetCamera();
      });
    }

    _computeCamera() {
      const target = [0, 0, 180];
      const cp = Math.cos(this.pitch);
      const sp = Math.sin(this.pitch);
      const eye = [
        target[0] + this.dist * cp * Math.cos(this.yaw),
        target[1] + this.dist * cp * Math.sin(this.yaw),
        target[2] + this.dist * sp,
      ];

      // Forward vector eye -> target
      let fx = target[0] - eye[0];
      let fy = target[1] - eye[1];
      let fz = target[2] - eye[2];
      const fl = Math.hypot(fx, fy, fz) || 1;
      fx /= fl;
      fy /= fl;
      fz /= fl;

      // Right = fwd x worldUp(0,0,1)
      let rx = fy;
      let ry = -fx;
      let rz = 0;
      const rl = Math.hypot(rx, ry, rz) || 1;
      rx /= rl;
      ry /= rl;
      rz /= rl;

      // Up = right x fwd
      const ux = ry * fz - rz * fy;
      const uy = rz * fx - rx * fz;
      const uz = rx * fy - ry * fx;

      const fovRad = (this.fovDeg * Math.PI) / 180;
      const focal = (this.height * 0.5) / Math.tan(fovRad * 0.5);
      return { eye, fwd: [fx, fy, fz], right: [rx, ry, rz], up: [ux, uy, uz], focal };
    }

    _project(p) {
      if (this.viewMode === "2d") {
        const pad = 26;
        const hx = this.bounds.half_x;
        const hy = this.bounds.half_y + 700;
        const scale = Math.min((this.width - pad * 2) / (hy * 2), (this.height - pad * 2) / (hx * 2));
        // Horizontal axis = Y (Blue left -Y, Orange right +Y), Vertical = -X
        const sx = this.width * 0.5 + p[1] * scale;
        const sy = this.height * 0.5 - p[0] * scale;
        return { x: sx, y: sy, depth: 5000 - (p[2] || 0), scale: scale };
      }

      const cam = this._cam;
      const dx = p[0] - cam.eye[0];
      const dy = p[1] - cam.eye[1];
      const dz = (p[2] || 0) - cam.eye[2];
      const cx = dx * cam.right[0] + dy * cam.right[1] + dz * cam.right[2];
      const cy = dx * cam.up[0] + dy * cam.up[1] + dz * cam.up[2];
      const cz = dx * cam.fwd[0] + dy * cam.fwd[1] + dz * cam.fwd[2];
      if (cz <= 60) return null;
      const inv = cam.focal / cz;
      return {
        x: this.width * 0.5 + cx * inv,
        y: this.height * 0.5 - cy * inv,
        depth: cz,
        scale: inv,
      };
    }

    _screenToFloor(sx, sy) {
      const hx = this.bounds.half_x - 120;
      const hy = this.bounds.half_y - 120;
      if (this.viewMode === "2d") {
        const pad = 26;
        const scale = Math.min(
          (this.width - pad * 2) / ((this.bounds.half_y + 700) * 2),
          (this.height - pad * 2) / (this.bounds.half_x * 2)
        );
        const wy = (sx - this.width * 0.5) / scale;
        const wx = -(sy - this.height * 0.5) / scale;
        return [clamp(Math.round(wx), -hx, hx), clamp(Math.round(wy), -hy, hy)];
      }
      if (!this._cam) this._cam = this._computeCamera();
      const cam = this._cam;
      const nx = (sx - this.width * 0.5) / cam.focal;
      const ny = -(sy - this.height * 0.5) / cam.focal;
      const dir = [
        cam.fwd[0] + nx * cam.right[0] + ny * cam.up[0],
        cam.fwd[1] + nx * cam.right[1] + ny * cam.up[1],
        cam.fwd[2] + nx * cam.right[2] + ny * cam.up[2],
      ];
      if (Math.abs(dir[2]) < 1e-5) return null;
      const t = -cam.eye[2] / dir[2];
      if (t <= 0) return null;
      const wx = cam.eye[0] + dir[0] * t;
      const wy = cam.eye[1] + dir[1] * t;
      return [clamp(Math.round(wx), -hx, hx), clamp(Math.round(wy), -hy, hy)];
    }

    _drawPoly3D(pts, fillStyle, strokeStyle, lineWidth, dashed) {
      const ctx = this.ctx;
      const proj = [];
      for (let i = 0; i < pts.length; i++) {
        const p = this._project(pts[i]);
        if (!p) return;
        proj.push(p);
      }
      ctx.save();
      if (dashed) ctx.setLineDash(dashed);
      ctx.beginPath();
      ctx.moveTo(proj[0].x, proj[0].y);
      for (let i = 1; i < proj.length; i++) ctx.lineTo(proj[i].x, proj[i].y);
      ctx.closePath();
      if (fillStyle) {
        ctx.fillStyle = fillStyle;
        ctx.fill();
      }
      if (strokeStyle) {
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth || 1;
        ctx.stroke();
      }
      ctx.restore();
    }

    _drawLine3D(a, b, strokeStyle, lineWidth, dashed) {
      const pa = this._project(a);
      const pb = this._project(b);
      if (!pa || !pb) return;
      const ctx = this.ctx;
      ctx.save();
      if (dashed) ctx.setLineDash(dashed);
      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth || 1;
      ctx.stroke();
      ctx.restore();
    }

    _drawArrow3D(origin, vec, color, lineWidth, headPx) {
      const p0 = this._project(origin);
      const tip = [origin[0] + vec[0], origin[1] + vec[1], origin[2] + vec[2]];
      const p1 = this._project(tip);
      if (!p0 || !p1) return;
      const dx = p1.x - p0.x;
      const dy = p1.y - p0.y;
      const len = Math.hypot(dx, dy);
      if (len < 2) return;

      const ctx = this.ctx;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = lineWidth || 2;
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(p0.x, p0.y);
      ctx.lineTo(p1.x, p1.y);
      ctx.stroke();

      const ux = dx / len;
      const uy = dy / len;
      const hs = headPx || 6;
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p1.x - ux * hs - uy * hs * 0.55, p1.y - uy * hs + ux * hs * 0.55);
      ctx.lineTo(p1.x - ux * hs + uy * hs * 0.55, p1.y - uy * hs - ux * hs * 0.55);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    _drawArena() {
      const hx = this.bounds.half_x;
      const hy = this.bounds.half_y;
      const cz = this.bounds.ceil_z;
      const ch = 1152;
      const gx = this.bounds.goal_half_x || 893;
      const gz = this.bounds.goal_z || 642;
      const gd = 760;

      const ring = [
        [-hx + ch, -hy, 0],
        [hx - ch, -hy, 0],
        [hx, -hy + ch, 0],
        [hx, hy - ch, 0],
        [hx - ch, hy, 0],
        [-hx + ch, hy, 0],
        [-hx, hy - ch, 0],
        [-hx, -hy + ch, 0],
      ];

      // Pitch floor
      this._drawPoly3D(ring, "#0a1324", "rgba(56, 189, 248, 0.35)", 1.4);

      // Subtle Blue (-Y) & Orange (+Y) half tint
      this._drawPoly3D(
        [
          [-hx + ch, -hy, 0],
          [hx - ch, -hy, 0],
          [hx, -hy + ch, 0],
          [hx, 0, 0],
          [-hx, 0, 0],
          [-hx, -hy + ch, 0],
        ],
        "rgba(56, 189, 248, 0.055)",
        null
      );
      this._drawPoly3D(
        [
          [-hx, 0, 0],
          [hx, 0, 0],
          [hx, hy - ch, 0],
          [hx - ch, hy, 0],
          [-hx + ch, hy, 0],
          [-hx, hy - ch, 0],
        ],
        "rgba(251, 146, 60, 0.055)",
        null
      );

      // Tactical floor grid
      for (let x = -3072; x <= 3072; x += 1024) {
        this._drawLine3D([x, -hy + 250, 0], [x, hy - 250, 0], "rgba(148, 163, 184, 0.09)", 1);
      }
      for (let y = -4096; y <= 4096; y += 1024) {
        this._drawLine3D([-hx + 250, y, 0], [hx - 250, y, 0], "rgba(148, 163, 184, 0.09)", 1);
      }

      // Midfield line & center circle
      this._drawLine3D([-hx, 0, 1], [hx, 0, 1], "rgba(226, 232, 240, 0.28)", 1.4);
      const circle = [];
      for (let i = 0; i < 28; i++) {
        const a = (i / 28) * Math.PI * 2;
        circle.push([Math.cos(a) * 1024, Math.sin(a) * 1024, 1]);
      }
      this._drawPoly3D(circle, null, "rgba(226, 232, 240, 0.22)", 1.2);

      // Goal boxes (Blue at -Y, Orange at +Y)
      const drawGoal = (sign, stroke, fill) => {
        const y0 = sign * hy;
        const y1 = sign * (hy + gd);
        this._drawPoly3D(
          [
            [-gx, y0, 0],
            [gx, y0, 0],
            [gx, y1, 0],
            [-gx, y1, 0],
          ],
          fill,
          stroke,
          1.4
        );
        if (this.viewMode === "3d") {
          this._drawPoly3D(
            [
              [-gx, y0, 0],
              [gx, y0, 0],
              [gx, y0, gz],
              [-gx, y0, gz],
            ],
            null,
            stroke,
            1.8
          );
          this._drawPoly3D(
            [
              [-gx, y0, gz],
              [gx, y0, gz],
              [gx, y1, gz],
              [-gx, y1, gz],
            ],
            null,
            stroke,
            1.1
          );
          this._drawLine3D([-gx, y1, 0], [-gx, y1, gz], stroke, 1);
          this._drawLine3D([gx, y1, 0], [gx, y1, gz], stroke, 1);
        }
      };
      drawGoal(-1, "rgba(56, 189, 248, 0.8)", "rgba(56, 189, 248, 0.16)");
      drawGoal(1, "rgba(251, 146, 60, 0.8)", "rgba(251, 146, 60, 0.16)");

      // 3D Ceiling & corner wall edges
      if (this.viewMode === "3d") {
        const topRing = ring.map((p) => [p[0], p[1], cz]);
        this._drawPoly3D(topRing, null, "rgba(148, 163, 184, 0.16)", 1);
        for (let i = 0; i < ring.length; i++) {
          this._drawLine3D(ring[i], topRing[i], "rgba(148, 163, 184, 0.15)", 1);
        }
      }

      // Draw active CustomScenario spawn zones if present
      if (this.zoneBox) {
        const z = this.zoneBox;
        const drawRect = (x0, x1, y0, y1, fill, stroke) => {
          if (![x0, x1, y0, y1].every((v) => Number.isFinite(Number(v)))) return;
          const ax = Math.min(Number(x0), Number(x1));
          const bx = Math.max(Number(x0), Number(x1));
          const ay = Math.min(Number(y0), Number(y1));
          const by = Math.max(Number(y0), Number(y1));
          const pad = 65;
          this._drawPoly3D(
            [
              [ax - pad, ay - pad, 4],
              [bx + pad, ay - pad, 4],
              [bx + pad, by + pad, 4],
              [ax - pad, by + pad, 4],
            ],
            fill,
            stroke,
            1.3,
            [4, 3]
          );
        };
        drawRect(z.ball_x_min, z.ball_x_max, z.ball_y_min, z.ball_y_max, "rgba(251, 191, 36, 0.08)", "rgba(251, 191, 36, 0.55)");
        drawRect(z.car_blue_x_min, z.car_blue_x_max, z.car_blue_y_min, z.car_blue_y_max, "rgba(56, 189, 248, 0.08)", "rgba(56, 189, 248, 0.5)");
        drawRect(z.car_orange_x_min, z.car_orange_x_max, z.car_orange_y_min, z.car_orange_y_max, "rgba(251, 146, 60, 0.08)", "rgba(251, 146, 60, 0.5)");
      }
    }

    _drawSampleEntities(sample, alpha, isPrimary) {
      if (!sample) return;
      const ctx = this.ctx;
      const drawables = [];

      // Collect cars
      const cars = Array.isArray(sample.cars) ? sample.cars : [];
      cars.forEach((car, idx) => {
        const pos = Array.isArray(car.pos) ? car.pos : [0, 0, 17];
        const p = this._project(pos);
        if (!p) return;
        drawables.push({
          depth: p.depth,
          draw: () => this._drawCar(car, idx, alpha, isPrimary),
        });
      });

      // Collect ball
      if (sample.ball && Array.isArray(sample.ball.pos)) {
        const p = this._project(sample.ball.pos);
        if (p) {
          drawables.push({
            depth: p.depth,
            draw: () => this._drawBall(sample.ball, alpha, isPrimary),
          });
        }
      }

      // Painter's order (far -> near)
      drawables.sort((a, b) => b.depth - a.depth);
      ctx.save();
      ctx.globalAlpha = alpha;
      drawables.forEach((d) => d.draw());
      ctx.restore();
    }

    _drawBall(ball, alpha, isPrimary) {
      const pos = ball.pos || [0, 0, 93];
      const vel = ball.vel || [0, 0, 0];
      const p = this._project(pos);
      if (!p) return;
      const ctx = this.ctx;

      // Ground shadow & altitude line
      if (pos[2] > 115 && this.viewMode === "3d") {
        const ground = this._project([pos[0], pos[1], 2]);
        if (ground) {
          ctx.save();
          ctx.strokeStyle = "rgba(248, 250, 252, 0.28)";
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(ground.x, ground.y);
          ctx.lineTo(p.x, p.y);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = "rgba(0, 0, 0, 0.45)";
          ctx.beginPath();
          ctx.ellipse(ground.x, ground.y, Math.max(4, 110 * ground.scale), Math.max(2.5, 65 * ground.scale), 0, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }
      }

      // Velocity arrow
      const speed = Math.hypot(vel[0] || 0, vel[1] || 0, vel[2] || 0);
      if (speed > 40) {
        const scale = isPrimary ? 0.45 : 0.3;
        this._drawArrow3D(pos, [vel[0] * scale, vel[1] * scale, vel[2] * scale], "#fbbf24", isPrimary ? 2.2 : 1.3, isPrimary ? 7 : 4);
      }

      // Ball sphere
      const r = clamp((this.bounds.ball_radius || 93) * p.scale * (isPrimary ? 1.55 : 1.1), isPrimary ? 6.5 : 4, 20);
      const grad = ctx.createRadialGradient(p.x - r * 0.3, p.y - r * 0.3, r * 0.15, p.x, p.y, r);
      grad.addColorStop(0, "#ffffff");
      grad.addColorStop(0.55, "#e2e8f0");
      grad.addColorStop(1, "#64748b");

      ctx.beginPath();
      ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.lineWidth = isPrimary ? 1.6 : 1;
      ctx.strokeStyle = isPrimary ? "#fbbf24" : "rgba(251, 191, 36, 0.7)";
      ctx.stroke();
    }

    _drawCar(car, idx, alpha, isPrimary) {
      const pos = car.pos || [0, 0, 17];
      const vel = car.vel || [0, 0, 0];
      const yaw = Number(car.yaw) || 0;
      const team = Number(car.team) === 1 ? 1 : 0;
      const boost = clamp(Number(car.boost || 0), 0, 100);
      const color = team === 0 ? "#38bdf8" : "#fb923c";
      const fill = team === 0 ? "rgba(56, 189, 248, 0.88)" : "rgba(251, 146, 60, 0.88)";

      const p = this._project(pos);
      if (!p) return;
      const ctx = this.ctx;

      // Airborne drop line
      if (pos[2] > 60 && this.viewMode === "3d") {
        this._drawLine3D([pos[0], pos[1], 2], pos, team === 0 ? "rgba(56,189,248,0.35)" : "rgba(251,146,60,0.35)", 1, [2, 3]);
      }

      // Oriented car footprint polygon (arrow/wedge chassis in world space)
      const cos = Math.cos(yaw);
      const sin = Math.sin(yaw);
      const L = isPrimary ? 160 : 120;
      const W = isPrimary ? 90 : 68;
      const toW = (lx, ly, lz) => [pos[0] + lx * cos - ly * sin, pos[1] + lx * sin + ly * cos, pos[2] + (lz || 0)];

      const hull = [
        toW(L, 0, 12),        // nose
        toW(-L * 0.75, W, 12), // rear-left
        toW(-L * 0.5, 0, 12),  // rear notch
        toW(-L * 0.75, -W, 12),// rear-right
      ];

      // Boost ring on primary sample
      if (isPrimary) {
        const ringR = clamp(150 * p.scale, 10, 22);
        ctx.save();
        ctx.beginPath();
        ctx.arc(p.x, p.y, ringR, -Math.PI / 2, -Math.PI / 2 + (boost / 100) * Math.PI * 2);
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 2.2;
        ctx.stroke();
        ctx.restore();
      }

      this._drawPoly3D(hull, fill, "#f8fafc", isPrimary ? 1.3 : 0.8);

      // Heading arrow
      if (isPrimary) {
        this._drawArrow3D(pos, [cos * 390, sin * 390, 0], color, 1.8, 5.5);
      }

      // Velocity vector if moving
      const spd = Math.hypot(vel[0] || 0, vel[1] || 0, vel[2] || 0);
      if (isPrimary && spd > 120) {
        this._drawArrow3D(pos, [vel[0] * 0.32, vel[1] * 0.32, vel[2] * 0.32], "#34d399", 1.5, 5);
      }

      // Car tag
      if (isPrimary) {
        ctx.font = '700 9.5px "JetBrains Mono", ui-monospace, monospace';
        ctx.fillStyle = "#f8fafc";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText((team === 0 ? "B" : "O") + (car.id !== undefined ? car.id : idx), p.x, p.y - 12);
      }
    }

    render() {
      if (!this.ctx || this.width <= 0 || this.height <= 0) return;
      const ctx = this.ctx;
      ctx.clearRect(0, 0, this.width, this.height);

      this._cam = this.viewMode === "3d" ? this._computeCamera() : null;
      this._drawArena();

      if (this.samples.length) {
        if (this.cloudMode && this.samples.length > 1) {
          for (let i = 1; i < this.samples.length; i++) {
            this._drawSampleEntities(this.samples[i], 0.34, false);
          }
          this._drawSampleEntities(this.samples[0], 1.0, true);
        } else {
          this._drawSampleEntities(this.samples[0], 1.0, true);
        }
      }

      // Hover target crosshair in Click-to-Place mode
      if (this.placeMode !== "none" && this._hoverWorld) {
        const hp = this._project([this._hoverWorld[0], this._hoverWorld[1], 10]);
        if (hp) {
          const color = this.placeMode === "ball" ? "#fbbf24" : "#38bdf8";
          ctx.save();
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.arc(hp.x, hp.y, 10, 0, Math.PI * 2);
          ctx.moveTo(hp.x - 15, hp.y);
          ctx.lineTo(hp.x + 15, hp.y);
          ctx.moveTo(hp.x, hp.y - 15);
          ctx.lineTo(hp.x, hp.y + 15);
          ctx.stroke();
          ctx.restore();
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Studio Application State
  // ---------------------------------------------------------------------------
  const studio = {
    initialized: false,
    subTab: "reward",
    catalog: {
      rewards: [],
      scenarios: [],
      state_setters: [],
      arena_bounds: Object.assign({}, DEFAULT_BOUNDS),
    },
    rewardMap: new Map(),
    stateSetterMap: new Map(),

    // Reward Studio State
    rewardPool: [],
    rewardFilter: "all",
    rewardSearch: "",
    rewardPaletteCat: "all",
    loadedRewardPresetId: null,
    rewardRecipe: {
      name: "Starter Balanced 2v2",
      description: "",
      category: "Saved",
      tags: [],
      mode: "soccar",
      components: [],
    },
    scenarioId: "shot_and_goal",
    rewardTeamSize: 2,
    rewardTestTimer: null,
    lastRewardTest: null,
    tickChart: null,
    shareChart: null,

    // State Setter Studio State
    statePool: [],
    stateFilter: "all",
    stateSearch: "",
    loadedStatePresetId: null,
    stateRecipe: {
      name: "2v2 Mixed Curriculum",
      description: "",
      category: "Saved",
      tags: [],
      team_size: 2,
      components: [],
    },
    selectedCustomUid: null,
    stateTeamSize: 2,
    cloudMode: false,
    stateSampleTimer: null,
    lastStateSample: null,
    arenaPreview: null,
  };

  // ---------------------------------------------------------------------------
  // Catalog & Pool Bootstrap
  // ---------------------------------------------------------------------------
  async function loadCatalogAndPools() {
    const badge = $("studio-catalog-badge");
    try {
      const [catRes, rPoolRes, sPoolRes] = await Promise.all([
        apiFetch("/api/studio/catalog"),
        apiFetch("/api/studio/rewards/pool"),
        apiFetch("/api/studio/states/pool"),
      ]);

      studio.catalog = {
        rewards: Array.isArray(catRes.rewards) ? catRes.rewards : [],
        scenarios: Array.isArray(catRes.scenarios) ? catRes.scenarios : [],
        state_setters: Array.isArray(catRes.state_setters) ? catRes.state_setters : [],
        arena_bounds: Object.assign({}, DEFAULT_BOUNDS, catRes.arena_bounds || {}),
      };

      studio.rewardMap.clear();
      studio.catalog.rewards.forEach((r) => studio.rewardMap.set(r.id, r));
      studio.stateSetterMap.clear();
      studio.catalog.state_setters.forEach((s) => studio.stateSetterMap.set(s.id, s));

      studio.rewardPool = Array.isArray(rPoolRes.presets) ? rPoolRes.presets : [];
      studio.statePool = Array.isArray(sPoolRes.presets) ? sPoolRes.presets : [];

      if (studio.arenaPreview) {
        studio.arenaPreview.setBounds(studio.catalog.arena_bounds);
      }

      if (badge) {
        badge.textContent =
          studio.catalog.rewards.length + " Rewards · " + studio.catalog.state_setters.length + " Setters";
        badge.className = "badge badge-emerald";
      }

      renderRewardScenarioPills();
      renderRewardPaletteCategories();
      renderRewardPalette();
      renderRewardPool();

      renderStatePalette();
      renderStatePool();

      // Auto-load first built-in presets on initial open so the Studio is immediately alive!
      if (!studio.rewardRecipe.components.length && studio.rewardPool.length) {
        loadRewardPreset(studio.rewardPool[0], true);
      } else {
        renderRewardComponents();
        scheduleRewardTest(true);
      }

      if (!studio.stateRecipe.components.length && studio.statePool.length) {
        loadStatePreset(studio.statePool[0], true);
      } else {
        renderStateComponents();
        scheduleStateSample(true);
      }
    } catch (err) {
      if (badge) {
        badge.textContent = "Catalog Offline";
        badge.className = "badge badge-rose";
      }
      showToast("Failed to load Studio catalog: " + err.message, "error");
    }
  }

  // ---------------------------------------------------------------------------
  // Sub-Tab Switching
  // ---------------------------------------------------------------------------
  function switchSubTab(sub) {
    studio.subTab = sub === "state" ? "state" : "reward";
    document.querySelectorAll("#studio-subtab-pills .seg-btn").forEach((btn) => {
      const match = btn.getAttribute("data-studio-subtab") === studio.subTab;
      btn.classList.toggle("active", match);
      btn.setAttribute("aria-selected", match ? "true" : "false");
    });
    const rPanel = $("studio-panel-reward");
    const sPanel = $("studio-panel-state");
    if (rPanel) rPanel.classList.toggle("active", studio.subTab === "reward");
    if (sPanel) sPanel.classList.toggle("active", studio.subTab === "state");

    const hint = $("studio-header-hint");
    if (hint) {
      hint.textContent =
        studio.subTab === "reward"
          ? "Build weighted rewards from real EclipseRL components, test live scenarios & verify Blue/Orange symmetry."
          : "Compose weighted reset mixtures, place custom ball/car spawns on the 3D arena & inspect 10x sample clouds.";
    }

    requestAnimationFrame(() => {
      if (studio.subTab === "reward") {
        if (studio.tickChart) studio.tickChart.resize();
        if (studio.shareChart) studio.shareChart.resize();
      } else {
        if (studio.arenaPreview) studio.arenaPreview.resize();
      }
    });
  }

  // ---------------------------------------------------------------------------
  // REWARD STUDIO: Pool, Palette, Creator, Live Tester, Codegen
  // ---------------------------------------------------------------------------
  function matchesRewardFilter(preset, filter) {
    if (filter === "all") return true;
    if (filter === "saved") return !preset.builtin;
    const cat = String(preset.category || "").toLowerCase();
    const tags = Array.isArray(preset.tags) ? preset.tags.map((t) => String(t).toLowerCase()) : [];
    if (filter === "extra_modes") {
      return cat === "extra modes" || cat === "extra_modes" || cat === "modes" || tags.includes("extra modes");
    }
    return cat === filter || tags.includes(filter);
  }

  function renderRewardPool() {
    const list = $("rs-pool-list");
    if (!list) return;
    const q = studio.rewardSearch.trim().toLowerCase();
    const filtered = studio.rewardPool.filter((p) => {
      if (!matchesRewardFilter(p, studio.rewardFilter)) return false;
      if (!q) return true;
      const hay = [
        p.name || "",
        p.description || "",
        p.category || "",
        p.mode || "",
        ...(Array.isArray(p.tags) ? p.tags : []),
        ...(Array.isArray(p.components) ? p.components.map((c) => c.id) : []),
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });

    if (!filtered.length) {
      list.innerHTML = '<div class="studio-empty-state">No reward presets match your filter.</div>';
      return;
    }

    list.innerHTML = filtered
      .map((p) => {
        const compCount = Array.isArray(p.components) ? p.components.length : 0;
        const isLoaded = studio.loadedRewardPresetId === p.id;
        const tags = Array.isArray(p.tags) ? p.tags.slice(0, 3) : [];
        const badgeCls = p.builtin ? "badge-cyan" : "badge-emerald";
        const badgeTxt = p.builtin ? p.category || "Built-in" : "Saved";

        return (
          '<article class="studio-preset-card' +
          (isLoaded ? " loaded" : "") +
          '" data-preset-id="' +
          escapeHtml(p.id) +
          '">' +
          '<div class="studio-preset-top">' +
          '<h4 class="studio-preset-title">' +
          escapeHtml(p.name) +
          "</h4>" +
          '<span class="badge ' +
          badgeCls +
          '">' +
          escapeHtml(badgeTxt) +
          "</span>" +
          "</div>" +
          (p.description ? '<p class="studio-preset-desc">' + escapeHtml(p.description) + "</p>" : "") +
          '<div class="studio-preset-meta">' +
          '<span class="studio-tag">' +
          compCount +
          " comp" +
          (compCount === 1 ? "" : "s") +
          "</span>" +
          (p.mode && p.mode !== "soccar" ? '<span class="studio-tag">' + escapeHtml(p.mode) + "</span>" : "") +
          tags.map((t) => '<span class="studio-tag">' + escapeHtml(t) + "</span>").join("") +
          "</div>" +
          '<div class="studio-preset-actions">' +
          '<button type="button" class="chip-btn primary" data-rs-act="load">Load</button>' +
          '<button type="button" class="chip-btn" data-rs-act="mix">+ Mix</button>' +
          '<button type="button" class="chip-btn" data-rs-act="export">Export JSON</button>' +
          (!p.builtin ? '<button type="button" class="chip-btn danger" data-rs-act="delete">Delete</button>' : "") +
          "</div>" +
          "</article>"
        );
      })
      .join("");

    list.querySelectorAll("[data-rs-act]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const card = btn.closest("[data-preset-id]");
        const pid = card ? card.getAttribute("data-preset-id") : "";
        const preset = studio.rewardPool.find((x) => x.id === pid);
        if (!preset) return;
        const act = btn.getAttribute("data-rs-act");
        if (act === "load") loadRewardPreset(preset, false);
        else if (act === "mix") mixRewardPreset(preset);
        else if (act === "export") downloadJson(slugify(preset.name) + "_reward.json", preset);
        else if (act === "delete") deleteRewardPreset(preset);
      });
    });
  }

  function renderRewardPaletteCategories() {
    const wrap = $("rs-palette-cats");
    if (!wrap) return;
    const cats = ["all", "core", "ball", "player", "combat", "modes"];
    wrap.innerHTML = cats
      .map(
        (c) =>
          '<button type="button" class="chip-btn' +
          (studio.rewardPaletteCat === c ? " active" : "") +
          '" data-cat="' +
          c +
          '">' +
          (c === "all" ? "All" : CATEGORY_LABELS[c] || c) +
          "</button>"
      )
      .join("");

    wrap.querySelectorAll("[data-cat]").forEach((btn) => {
      btn.addEventListener("click", () => {
        studio.rewardPaletteCat = btn.getAttribute("data-cat") || "all";
        wrap.querySelectorAll("[data-cat]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderRewardPalette();
      });
    });
  }

  function renderRewardPalette() {
    const el = $("rs-palette");
    if (!el) return;
    const activeIds = new Set(studio.rewardRecipe.components.map((c) => c.id));
    const items = studio.catalog.rewards.filter(
      (r) => studio.rewardPaletteCat === "all" || r.category === studio.rewardPaletteCat
    );
    if (!items.length) {
      el.innerHTML = '<span class="studio-muted-note">No rewards in this category.</span>';
      return;
    }

    el.innerHTML = items
      .map(
        (r) =>
          '<button type="button" class="studio-add-chip' +
          (activeIds.has(r.id) ? " in-recipe" : "") +
          '" data-add-reward="' +
          escapeHtml(r.id) +
          '" title="' +
          escapeHtml(r.description || r.name) +
          '">' +
          '<span class="chip-plus">+</span>' +
          "<span>" +
          escapeHtml(r.name) +
          "</span>" +
          "</button>"
      )
      .join("");

    el.querySelectorAll("[data-add-reward]").forEach((btn) => {
      btn.addEventListener("click", () => {
        addRewardComponent(btn.getAttribute("data-add-reward"));
      });
    });
  }

  function defaultParamsForMeta(meta) {
    const params = {};
    if (meta && Array.isArray(meta.params)) {
      meta.params.forEach((p) => {
        params[p.name] = p.default;
      });
    }
    return params;
  }

  function addRewardComponent(compId) {
    const meta = studio.rewardMap.get(compId);
    if (!meta) return;
    studio.rewardRecipe.components.push({
      uid: nextUid(),
      id: meta.id,
      enabled: true,
      weight: Number(meta.default_weight !== undefined ? meta.default_weight : 1.0),
      params: defaultParamsForMeta(meta),
    });
    renderRewardPalette();
    renderRewardComponents();
    scheduleRewardTest(false);
  }

  function loadRewardPreset(preset, silent) {
    studio.loadedRewardPresetId = preset.id || null;
    studio.rewardRecipe = {
      name: preset.name || "Custom Reward Recipe",
      description: preset.description || "",
      category: preset.builtin ? "Saved" : preset.category || "Saved",
      tags: Array.isArray(preset.tags) ? preset.tags.slice() : [],
      mode: preset.mode || "soccar",
      components: (Array.isArray(preset.components) ? preset.components : []).map((c) => {
        const meta = studio.rewardMap.get(c.id);
        return {
          uid: nextUid(),
          id: c.id,
          enabled: c.enabled !== false,
          weight: Number(c.weight !== undefined ? c.weight : meta ? meta.default_weight : 1.0),
          params: Object.assign(defaultParamsForMeta(meta), c.params || {}),
        };
      }),
    };
    const nameInput = $("rs-recipe-name");
    if (nameInput) nameInput.value = studio.rewardRecipe.name;
    renderRewardPool();
    renderRewardPalette();
    renderRewardComponents();
    scheduleRewardTest(true);
    if (!silent) showToast("Loaded reward preset: " + studio.rewardRecipe.name, "info");
  }

  function mixRewardPreset(preset) {
    const incoming = Array.isArray(preset.components) ? preset.components : [];
    let added = 0;
    let blended = 0;
    incoming.forEach((inc) => {
      const existing = studio.rewardRecipe.components.find((c) => c.id === inc.id);
      if (existing) {
        existing.weight = Number(((existing.weight + Number(inc.weight || 0)) * 0.5).toFixed(3));
        existing.enabled = true;
        blended += 1;
      } else {
        const meta = studio.rewardMap.get(inc.id);
        studio.rewardRecipe.components.push({
          uid: nextUid(),
          id: inc.id,
          enabled: inc.enabled !== false,
          weight: Number(inc.weight !== undefined ? inc.weight : meta ? meta.default_weight : 1.0),
          params: Object.assign(defaultParamsForMeta(meta), inc.params || {}),
        });
        added += 1;
      }
    });
    renderRewardPalette();
    renderRewardComponents();
    scheduleRewardTest(false);
    showToast("Mixed '" + preset.name + "' (+" + added + " added, " + blended + " blended)", "success");
  }

  function buildRewardPayload() {
    const name = ($("rs-recipe-name") ? $("rs-recipe-name").value : studio.rewardRecipe.name).trim() || "Custom Reward Recipe";
    studio.rewardRecipe.name = name;
    return {
      name: name,
      description: studio.rewardRecipe.description || "",
      category: "Saved",
      tags: Array.isArray(studio.rewardRecipe.tags) ? studio.rewardRecipe.tags : [],
      mode: studio.rewardRecipe.mode || "soccar",
      components: studio.rewardRecipe.components.map((c) => ({
        id: c.id,
        enabled: Boolean(c.enabled),
        weight: Number(c.weight),
        params: Object.assign({}, c.params || {}),
      })),
    };
  }

  function updateRewardWeightBadges() {
    const comps = studio.rewardRecipe.components;
    let absSum = 0;
    let activeCount = 0;
    comps.forEach((c) => {
      if (c.enabled) {
        absSum += Math.abs(Number(c.weight) || 0);
        activeCount += 1;
      }
    });
    if ($("rs-active-count")) $("rs-active-count").textContent = String(activeCount);
    if ($("rs-weight-sum")) $("rs-weight-sum").textContent = "\u03A3|w| = " + absSum.toFixed(2);

    comps.forEach((c) => {
      const badge = document.querySelector('[data-rs-pct="' + c.uid + '"]');
      if (badge) {
        const pct = c.enabled && absSum > 1e-9 ? (Math.abs(Number(c.weight) || 0) / absSum) * 100 : 0;
        badge.textContent = pct.toFixed(0) + "%";
      }
    });
  }

  function renderParamControlHtml(prefix, uid, paramDef, val) {
    const pName = paramDef.name;
    const label = paramDef.label || pName;
    const pType = paramDef.type || "float";
    const keyAttr = 'data-param-uid="' + escapeHtml(uid) + '" data-param-name="' + escapeHtml(pName) + '"';

    if (pType === "bool") {
      return (
        '<div class="studio-param-item">' +
        '<label class="inline-check">' +
        '<input type="checkbox" ' +
        keyAttr +
        ' data-param-type="bool"' +
        (val ? " checked" : "") +
        ">" +
        "<span>" +
        escapeHtml(label) +
        "</span>" +
        "</label>" +
        "</div>"
      );
    }

    if (pType === "choice" && Array.isArray(paramDef.choices)) {
      return (
        '<div class="studio-param-item">' +
        '<div class="studio-param-label"><span>' +
        escapeHtml(label) +
        "</span></div>" +
        '<select class="select-control select-sm" ' +
        keyAttr +
        ' data-param-type="choice">' +
        paramDef.choices
          .map(
            (ch) =>
              '<option value="' +
              escapeHtml(ch) +
              '"' +
              (String(val) === String(ch) ? " selected" : "") +
              ">" +
              escapeHtml(ch) +
              "</option>"
          )
          .join("") +
        "</select>" +
        "</div>"
      );
    }

    const min = paramDef.min !== undefined && paramDef.min !== null ? paramDef.min : 0;
    const max = paramDef.max !== undefined && paramDef.max !== null ? paramDef.max : 100;
    const step = paramDef.step !== undefined && paramDef.step !== null ? paramDef.step : pType === "int" ? 1 : 0.1;
    const numVal = Number(val !== undefined ? val : paramDef.default || 0);

    return (
      '<div class="studio-param-item">' +
      '<div class="studio-param-label"><span>' +
      escapeHtml(label) +
      '</span><span class="mono-stat" data-param-readout="' +
      escapeHtml(uid + "_" + pName) +
      '">' +
      (pType === "int" ? Math.round(numVal) : Number(numVal).toFixed(2)) +
      "</span></div>" +
      '<input type="range" class="range-slider" ' +
      keyAttr +
      ' data-param-type="' +
      escapeHtml(pType) +
      '" min="' +
      min +
      '" max="' +
      max +
      '" step="' +
      step +
      '" value="' +
      numVal +
      '">' +
      "</div>"
    );
  }

  function renderRewardComponents() {
    const list = $("rs-components-list");
    if (!list) return;
    const comps = studio.rewardRecipe.components;

    if (!comps.length) {
      list.innerHTML =
        '<div class="studio-empty-state">Click any reward chip above or load a preset from the Reward Pool to begin.</div>';
      updateRewardWeightBadges();
      return;
    }

    list.innerHTML = comps
      .map((c, idx) => {
        const meta = studio.rewardMap.get(c.id) || {
          id: c.id,
          name: c.id,
          category: "core",
          description: "",
          min_weight: -10,
          max_weight: 25,
          step: 0.1,
          params: [],
        };
        const color = getCompColor(idx);
        const minW = meta.min_weight !== undefined ? meta.min_weight : -10;
        const maxW = meta.max_weight !== undefined ? meta.max_weight : 25;
        const stepW = meta.step !== undefined ? meta.step : 0.1;
        const params = Array.isArray(meta.params) ? meta.params : [];

        return (
          '<article class="studio-comp-card' +
          (c.enabled ? "" : " disabled") +
          '" data-uid="' +
          escapeHtml(c.uid) +
          '" style="border-left-color:' +
          color +
          '">' +
          '<div class="studio-comp-head">' +
          '<div class="studio-comp-left">' +
          '<input type="checkbox" class="switch-input" data-rs-toggle="' +
          escapeHtml(c.uid) +
          '"' +
          (c.enabled ? " checked" : "") +
          ' aria-label="Toggle ' +
          escapeHtml(meta.name) +
          '">' +
          '<div class="studio-comp-title-wrap">' +
          '<span class="studio-comp-name" title="' +
          escapeHtml(meta.description || "") +
          '">' +
          escapeHtml(meta.name) +
          ' <span class="studio-tag">' +
          escapeHtml(CATEGORY_LABELS[meta.category] || meta.category || "core") +
          "</span></span>" +
          (meta.description
            ? '<span class="studio-comp-desc" title="' +
              escapeHtml(meta.description) +
              '">' +
              escapeHtml(meta.description) +
              "</span>"
            : "") +
          "</div>" +
          "</div>" +
          '<div class="studio-comp-right">' +
          '<span class="studio-pct-badge" data-rs-pct="' +
          escapeHtml(c.uid) +
          '">0%</span>' +
          '<button type="button" class="studio-del-btn" data-rs-del="' +
          escapeHtml(c.uid) +
          '" title="Remove component" aria-label="Remove component">&times;</button>' +
          "</div>" +
          "</div>" +
          '<div class="studio-weight-row">' +
          '<input type="range" class="range-slider" data-rs-range="' +
          escapeHtml(c.uid) +
          '" min="' +
          minW +
          '" max="' +
          maxW +
          '" step="' +
          stepW +
          '" value="' +
          clamp(Number(c.weight), minW, maxW) +
          '">' +
          '<input type="number" class="num-input" data-rs-num="' +
          escapeHtml(c.uid) +
          '" step="' +
          stepW +
          '" value="' +
          Number(c.weight) +
          '">' +
          "</div>" +
          (params.length
            ? '<details class="studio-params-details">' +
              '<summary class="studio-params-summary">Parameters (' +
              params.length +
              ")</summary>" +
              '<div class="studio-params-grid">' +
              params.map((p) => renderParamControlHtml("rs", c.uid, p, c.params ? c.params[p.name] : p.default)).join("") +
              "</div></details>"
            : "") +
          "</article>"
        );
      })
      .join("");

    // Bind toggles
    list.querySelectorAll("[data-rs-toggle]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const uid = inp.getAttribute("data-rs-toggle");
        const comp = comps.find((x) => x.uid === uid);
        if (!comp) return;
        comp.enabled = inp.checked;
        const card = inp.closest(".studio-comp-card");
        if (card) card.classList.toggle("disabled", !comp.enabled);
        updateRewardWeightBadges();
        scheduleRewardTest(false);
      });
    });

    // Bind delete
    list.querySelectorAll("[data-rs-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const uid = btn.getAttribute("data-rs-del");
        studio.rewardRecipe.components = studio.rewardRecipe.components.filter((x) => x.uid !== uid);
        renderRewardPalette();
        renderRewardComponents();
        scheduleRewardTest(false);
      });
    });

    // Bind weight sliders & number boxes
    list.querySelectorAll("[data-rs-range]").forEach((rng) => {
      rng.addEventListener("input", () => {
        const uid = rng.getAttribute("data-rs-range");
        const comp = comps.find((x) => x.uid === uid);
        if (!comp) return;
        const v = parseFloat(rng.value);
        if (Number.isFinite(v)) {
          comp.weight = v;
          const numEl = list.querySelector('[data-rs-num="' + uid + '"]');
          if (numEl) numEl.value = v;
          updateRewardWeightBadges();
          scheduleRewardTest(false);
        }
      });
    });

    list.querySelectorAll("[data-rs-num]").forEach((num) => {
      num.addEventListener("input", () => {
        const uid = num.getAttribute("data-rs-num");
        const comp = comps.find((x) => x.uid === uid);
        if (!comp) return;
        const v = parseFloat(num.value);
        if (Number.isFinite(v)) {
          comp.weight = v;
          const rngEl = list.querySelector('[data-rs-range="' + uid + '"]');
          if (rngEl) rngEl.value = clamp(v, parseFloat(rngEl.min), parseFloat(rngEl.max));
          updateRewardWeightBadges();
          scheduleRewardTest(false);
        }
      });
    });

    // Bind parameter controls
    list.querySelectorAll("[data-param-uid]").forEach((el) => {
      const handler = () => {
        const uid = el.getAttribute("data-param-uid");
        const pname = el.getAttribute("data-param-name");
        const ptype = el.getAttribute("data-param-type");
        const comp = comps.find((x) => x.uid === uid);
        if (!comp) return;
        if (!comp.params) comp.params = {};
        if (ptype === "bool") {
          comp.params[pname] = Boolean(el.checked);
        } else if (ptype === "choice") {
          comp.params[pname] = el.value;
        } else if (ptype === "int") {
          comp.params[pname] = parseInt(el.value, 10) || 0;
        } else {
          comp.params[pname] = parseFloat(el.value) || 0;
        }
        const readout = list.querySelector('[data-param-readout="' + uid + "_" + pname + '"]');
        if (readout) {
          readout.textContent = ptype === "int" ? String(comp.params[pname]) : Number(comp.params[pname]).toFixed(2);
        }
        scheduleRewardTest(false);
      };
      el.addEventListener("input", handler);
      el.addEventListener("change", handler);
    });

    updateRewardWeightBadges();
  }

  function renderRewardScenarioPills() {
    const wrap = $("rs-scenario-pills");
    if (!wrap) return;
    if (studio.catalog.scenarios.length) {
      wrap.innerHTML = studio.catalog.scenarios
        .map(
          (sc) =>
            '<button type="button" class="chip-btn' +
            (sc.id === studio.scenarioId ? " active" : "") +
            '" data-scenario="' +
            escapeHtml(sc.id) +
            '" title="' +
            escapeHtml(sc.description || sc.name) +
            '">' +
            escapeHtml(sc.name) +
            "</button>"
        )
        .join("");
    }
    wrap.querySelectorAll("[data-scenario]").forEach((btn) => {
      btn.addEventListener("click", () => {
        studio.scenarioId = btn.getAttribute("data-scenario") || "shot_and_goal";
        wrap.querySelectorAll("[data-scenario]").forEach((b) => {
          b.classList.toggle("active", b.getAttribute("data-scenario") === studio.scenarioId);
        });
        runRewardTest();
      });
    });
  }

  function scheduleRewardTest(immediate) {
    clearTimeout(studio.rewardTestTimer);
    if (immediate) {
      runRewardTest();
      return;
    }
    if ($("rs-test-status")) $("rs-test-status").textContent = "Updating...";
    studio.rewardTestTimer = setTimeout(() => runRewardTest(), 250);
  }

  async function runRewardTest() {
    const statusEl = $("rs-test-status");
    const recipe = buildRewardPayload();
    const enabled = recipe.components.filter((c) => c.enabled);

    if (!enabled.length) {
      if (statusEl) statusEl.textContent = "No enabled components";
      if (studio.tickChart) studio.tickChart.setResult([], [], []);
      if (studio.shareChart) studio.shareChart.setItems([]);
      if ($("rs-sym-badge")) {
        $("rs-sym-badge").textContent = "N/A";
        $("rs-sym-badge").className = "badge badge-slate";
      }
      if ($("rs-sym-diff")) $("rs-sym-diff").textContent = "--";
      if ($("rs-blue-total")) $("rs-blue-total").textContent = "--";
      if ($("rs-orange-total")) $("rs-orange-total").textContent = "--";
      if ($("rs-warnings-box")) $("rs-warnings-box").classList.add("hidden");
      return;
    }

    if (statusEl) statusEl.textContent = "Evaluating...";
    try {
      const res = await apiFetch("/api/studio/rewards/test", {
        method: "POST",
        body: {
          recipe: recipe,
          scenario_id: studio.scenarioId,
          team_size: studio.rewardTeamSize,
        },
      });
      studio.lastRewardTest = res;
      renderRewardTestResult(res);
    } catch (err) {
      if (statusEl) statusEl.textContent = "Error";
      showToast("Reward test failed: " + err.message, "error");
    }
  }

  function renderRewardTestResult(res) {
    const ticks = Array.isArray(res.ticks) ? res.ticks : [];
    const seriesObj = res.series || {};
    const totals = res.totals || {};
    const shares = res.shares || {};
    const events = Array.isArray(res.events) ? res.events : [];

    // Status & Totals
    if ($("rs-test-status")) {
      $("rs-test-status").textContent = ticks.length + " ticks · " + studio.rewardTeamSize + "v" + studio.rewardTeamSize;
    }
    if ($("rs-blue-total")) $("rs-blue-total").textContent = fmtSigned(res.blue_total, 3);
    if ($("rs-orange-total")) $("rs-orange-total").textContent = fmtSigned(res.orange_total, 3);

    // Blue/Orange Symmetry Check Badge
    const symBadge = $("rs-sym-badge");
    const symDiff = $("rs-sym-diff");
    if (symBadge) {
      if (res.symmetry_ok) {
        symBadge.textContent = "PASS";
        symBadge.className = "badge badge-emerald";
      } else {
        symBadge.textContent = "MISMATCH";
        symBadge.className = "badge badge-rose";
      }
    }
    if (symDiff) {
      const d = Number(res.max_symmetry_diff);
      symDiff.textContent = Number.isFinite(d) ? "\u0394 " + d.toExponential(1) : "--";
    }

    // Warnings / Diagnostics List
    const warnBox = $("rs-warnings-box");
    const warnList = $("rs-warnings-list");
    const warnings = Array.isArray(res.warnings) ? res.warnings : [];
    if (warnBox && warnList) {
      if (warnings.length) {
        warnBox.classList.remove("hidden");
        warnList.innerHTML = warnings
          .map((w) => {
            const msg = typeof w === "string" ? w : w.message || w.code || "Warning";
            const lvl = typeof w === "object" && w.level ? w.level : "warn";
            const prefix = lvl === "error" ? "[ERR] " : lvl === "info" ? "[INFO] " : "[WARN] ";
            return "<li>" + escapeHtml(prefix + msg) + "</li>";
          })
          .join("");
      } else {
        warnBox.classList.add("hidden");
        warnList.innerHTML = "";
      }
    }

    // Build consistent color mapping matching Creator component order
    const colorById = new Map();
    studio.rewardRecipe.components.forEach((c, idx) => {
      if (!colorById.has(c.id)) colorById.set(c.id, getCompColor(idx));
    });

    const chartSeries = [];
    const compKeys = Object.keys(seriesObj).filter((k) => k !== "total");
    compKeys.forEach((k, idx) => {
      const meta = studio.rewardMap.get(k);
      chartSeries.push({
        key: k,
        label: meta ? meta.name : k,
        color: colorById.get(k) || getCompColor(idx),
        values: seriesObj[k] || [],
        isTotal: false,
      });
    });
    if (Array.isArray(seriesObj.total)) {
      chartSeries.unshift({
        key: "total",
        label: "Total",
        color: "#f8fafc",
        values: seriesObj.total,
        isTotal: true,
      });
    }
    if (studio.tickChart) {
      studio.tickChart.setResult(ticks, chartSeries, events);
    }

    // Contribution Share Bar Chart
    const shareItems = compKeys
      .map((k, idx) => {
        const meta = studio.rewardMap.get(k);
        return {
          id: k,
          label: meta ? meta.name : k,
          share: Number(shares[k] || 0),
          total: Number(totals[k] || 0),
          color: colorById.get(k) || getCompColor(idx),
        };
      })
      .sort((a, b) => b.share - a.share);

    if (studio.shareChart) {
      studio.shareChart.setItems(shareItems);
    }
    if ($("rs-share-meta")) {
      $("rs-share-meta").textContent = "Net " + fmtSigned(totals.total !== undefined ? totals.total : res.blue_total, 2);
    }
  }

  async function saveRewardToPool() {
    const payload = buildRewardPayload();
    if (!payload.components.length) {
      showToast("Add at least one reward component before saving.", "warn");
      return;
    }
    try {
      const res = await apiFetch("/api/studio/rewards/pool", {
        method: "POST",
        body: payload,
      });
      const poolRes = await apiFetch("/api/studio/rewards/pool");
      studio.rewardPool = Array.isArray(poolRes.presets) ? poolRes.presets : [];
      if (res.preset && res.preset.id) studio.loadedRewardPresetId = res.preset.id;
      renderRewardPool();
      showToast("Saved reward preset '" + payload.name + "' to Pool!", "success");
    } catch (err) {
      showToast("Failed to save reward preset: " + err.message, "error");
    }
  }

  async function deleteRewardPreset(preset) {
    if (!preset || preset.builtin) return;
    try {
      await apiFetch("/api/studio/rewards/pool/" + encodeURIComponent(preset.id), { method: "DELETE" });
      studio.rewardPool = studio.rewardPool.filter((p) => p.id !== preset.id);
      if (studio.loadedRewardPresetId === preset.id) studio.loadedRewardPresetId = null;
      renderRewardPool();
      showToast("Deleted reward preset: " + preset.name, "info");
    } catch (err) {
      showToast("Delete failed: " + err.message, "error");
    }
  }

  async function openRewardCodegen() {
    const payload = buildRewardPayload();
    try {
      const res = await apiFetch("/api/studio/rewards/codegen", {
        method: "POST",
        body: { recipe: payload },
      });
      showCodeModal(
        "Reward Python Code — " + payload.name,
        res.valid_syntax ? "Verified valid Python syntax (AST passed)" : "Generated Python snippet",
        res.code || "# No code generated"
      );
    } catch (err) {
      showToast("Code generation failed: " + err.message, "error");
    }
  }

  async function useRewardInLaunchTab() {
    const payload = buildRewardPayload();
    if (!payload.components.length) {
      showToast("Add at least one reward component first.", "warn");
      return;
    }
    try {
      const res = await apiFetch("/api/studio/export_recipe", {
        method: "POST",
        body: { kind: "reward", name: payload.name, recipe: payload },
      });
      const outPath = res.relative_path || res.path || "";
      if (global.EclipseApp && typeof global.EclipseApp.setLaunchRecipe === "function") {
        global.EclipseApp.setLaunchRecipe("reward", outPath);
      }
      showToast("Exported reward recipe to " + outPath + " and linked in Launch Tab!", "success");
    } catch (err) {
      showToast("Export failed: " + err.message, "error");
    }
  }

  // ---------------------------------------------------------------------------
  // STATE SETTER STUDIO: Pool, Palette, Creator, 3D/2D Sampler, Codegen
  // ---------------------------------------------------------------------------
  function renderStatePool() {
    const list = $("ss-pool-list");
    if (!list) return;
    const q = studio.stateSearch.trim().toLowerCase();
    const filtered = studio.statePool.filter((p) => {
      if (studio.stateFilter === "builtin" && !p.builtin) return false;
      if (studio.stateFilter === "saved" && p.builtin) return false;
      if (!q) return true;
      const hay = [
        p.name || "",
        p.description || "",
        p.category || "",
        ...(Array.isArray(p.tags) ? p.tags : []),
        ...(Array.isArray(p.components) ? p.components.map((c) => c.id) : []),
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });

    if (!filtered.length) {
      list.innerHTML = '<div class="studio-empty-state">No state presets match your filter.</div>';
      return;
    }

    list.innerHTML = filtered
      .map((p) => {
        const compCount = Array.isArray(p.components) ? p.components.length : 0;
        const isLoaded = studio.loadedStatePresetId === p.id;
        const tags = Array.isArray(p.tags) ? p.tags.slice(0, 3) : [];
        return (
          '<article class="studio-preset-card' +
          (isLoaded ? " loaded" : "") +
          '" data-state-preset-id="' +
          escapeHtml(p.id) +
          '">' +
          '<div class="studio-preset-top">' +
          '<h4 class="studio-preset-title">' +
          escapeHtml(p.name) +
          "</h4>" +
          '<span class="badge ' +
          (p.builtin ? "badge-cyan" : "badge-emerald") +
          '">' +
          escapeHtml(p.builtin ? p.category || "Built-in" : "Saved") +
          "</span>" +
          "</div>" +
          (p.description ? '<p class="studio-preset-desc">' + escapeHtml(p.description) + "</p>" : "") +
          '<div class="studio-preset-meta">' +
          '<span class="studio-tag">' +
          compCount +
          " setter" +
          (compCount === 1 ? "" : "s") +
          "</span>" +
          (p.team_size ? '<span class="studio-tag">' + p.team_size + "v" + p.team_size + "</span>" : "") +
          tags.map((t) => '<span class="studio-tag">' + escapeHtml(t) + "</span>").join("") +
          "</div>" +
          '<div class="studio-preset-actions">' +
          '<button type="button" class="chip-btn primary" data-ss-act="load">Load</button>' +
          '<button type="button" class="chip-btn" data-ss-act="export">Export JSON</button>' +
          (!p.builtin ? '<button type="button" class="chip-btn danger" data-ss-act="delete">Delete</button>' : "") +
          "</div>" +
          "</article>"
        );
      })
      .join("");

    list.querySelectorAll("[data-ss-act]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const card = btn.closest("[data-state-preset-id]");
        const pid = card ? card.getAttribute("data-state-preset-id") : "";
        const preset = studio.statePool.find((x) => x.id === pid);
        if (!preset) return;
        const act = btn.getAttribute("data-ss-act");
        if (act === "load") loadStatePreset(preset, false);
        else if (act === "export") downloadJson(slugify(preset.name) + "_state.json", preset);
        else if (act === "delete") deleteStatePreset(preset);
      });
    });
  }

  function renderStatePalette() {
    const el = $("ss-palette");
    if (!el) return;
    const activeIds = new Set(studio.stateRecipe.components.map((c) => c.id));
    if (!studio.catalog.state_setters.length) {
      el.innerHTML = '<span class="studio-muted-note">No state setters available.</span>';
      return;
    }

    el.innerHTML = studio.catalog.state_setters
      .map(
        (s) =>
          '<button type="button" class="studio-add-chip' +
          (activeIds.has(s.id) ? " in-recipe" : "") +
          '" data-add-state="' +
          escapeHtml(s.id) +
          '" title="' +
          escapeHtml(s.description || s.name) +
          '">' +
          '<span class="chip-plus">+</span>' +
          "<span>" +
          escapeHtml(s.name) +
          "</span>" +
          "</button>"
      )
      .join("");

    el.querySelectorAll("[data-add-state]").forEach((btn) => {
      btn.addEventListener("click", () => addStateComponent(btn.getAttribute("data-add-state")));
    });
  }

  function addStateComponent(setterId) {
    const meta = studio.stateSetterMap.get(setterId);
    if (!meta) return;
    const uid = nextUid();
    studio.stateRecipe.components.push({
      uid: uid,
      id: meta.id,
      enabled: true,
      weight: Number(meta.default_weight !== undefined ? meta.default_weight : 1.0),
      params: defaultParamsForMeta(meta),
    });
    if (meta.id === "custom") {
      studio.selectedCustomUid = uid;
    }
    renderStatePalette();
    renderStateComponents();
    syncCustomZoneOverlay();
    scheduleStateSample(false);
  }

  function loadStatePreset(preset, silent) {
    studio.loadedStatePresetId = preset.id || null;
    studio.stateRecipe = {
      name: preset.name || "Custom State Recipe",
      description: preset.description || "",
      category: preset.builtin ? "Saved" : preset.category || "Saved",
      tags: Array.isArray(preset.tags) ? preset.tags.slice() : [],
      team_size: Number(preset.team_size || studio.stateTeamSize || 2),
      components: (Array.isArray(preset.components) ? preset.components : []).map((c) => {
        const meta = studio.stateSetterMap.get(c.id);
        return {
          uid: nextUid(),
          id: c.id,
          enabled: c.enabled !== false,
          weight: Number(c.weight !== undefined ? c.weight : meta ? meta.default_weight : 1.0),
          params: Object.assign(defaultParamsForMeta(meta), c.params || {}),
        };
      }),
    };

    const firstCustom = studio.stateRecipe.components.find((c) => c.id === "custom");
    studio.selectedCustomUid = firstCustom ? firstCustom.uid : null;

    if ($("ss-recipe-name")) $("ss-recipe-name").value = studio.stateRecipe.name;
    if ($("ss-test-team-size") && preset.team_size) {
      studio.stateTeamSize = Number(preset.team_size);
      $("ss-test-team-size").value = String(studio.stateTeamSize);
    }

    renderStatePool();
    renderStatePalette();
    renderStateComponents();
    syncCustomZoneOverlay();
    scheduleStateSample(true);
    if (!silent) showToast("Loaded state preset: " + studio.stateRecipe.name, "info");
  }

  function buildStatePayload() {
    const name = ($("ss-recipe-name") ? $("ss-recipe-name").value : studio.stateRecipe.name).trim() || "Custom State Recipe";
    studio.stateRecipe.name = name;
    return {
      name: name,
      description: studio.stateRecipe.description || "",
      category: "Saved",
      tags: Array.isArray(studio.stateRecipe.tags) ? studio.stateRecipe.tags : [],
      team_size: studio.stateTeamSize,
      components: studio.stateRecipe.components.map((c) => ({
        id: c.id,
        enabled: Boolean(c.enabled),
        weight: Math.max(0, Number(c.weight) || 0),
        params: Object.assign({}, c.params || {}),
      })),
    };
  }

  function updateStateMixVisuals() {
    const comps = studio.stateRecipe.components;
    let totalW = 0;
    let activeCount = 0;
    comps.forEach((c) => {
      if (c.enabled && Number(c.weight) > 0) {
        totalW += Number(c.weight);
        activeCount += 1;
      }
    });

    if ($("ss-active-count")) $("ss-active-count").textContent = String(activeCount);
    const bar = $("ss-mix-bar");
    const legendParts = [];
    if (bar) bar.innerHTML = "";

    comps.forEach((c, idx) => {
      const pct = c.enabled && totalW > 1e-9 ? (Number(c.weight) / totalW) * 100 : 0;
      const badge = document.querySelector('[data-ss-pct="' + c.uid + '"]');
      if (badge) badge.textContent = pct.toFixed(0) + "%";

      if (pct > 0 && bar) {
        const meta = studio.stateSetterMap.get(c.id);
        const seg = document.createElement("div");
        seg.className = "starts-seg";
        seg.style.width = pct.toFixed(2) + "%";
        seg.style.background = getCompColor(idx);
        seg.title = (meta ? meta.name : c.id) + ": " + pct.toFixed(1) + "%";
        bar.appendChild(seg);
        legendParts.push(Math.round(pct) + "% " + (meta ? meta.name : c.id));
      }
    });

    if ($("ss-mix-legend")) {
      $("ss-mix-legend").textContent = legendParts.length ? legendParts.slice(0, 3).join(" / ") : "No active components";
    }
  }

  function syncCustomZoneOverlay() {
    if (!studio.arenaPreview) return;
    let customComp = studio.stateRecipe.components.find((c) => c.uid === studio.selectedCustomUid && c.id === "custom");
    if (!customComp) {
      customComp = studio.stateRecipe.components.find((c) => c.id === "custom" && c.enabled);
      if (customComp) studio.selectedCustomUid = customComp.uid;
    }
    studio.arenaPreview.setZoneBox(customComp && customComp.enabled ? customComp.params : null);
  }

  function renderCustomParamsHtml(comp, meta) {
    const params = comp.params || {};
    const paramDefs = Array.isArray(meta.params) ? meta.params : [];
    const defMap = new Map(paramDefs.map((p) => [p.name, p]));
    let html = "";

    // Interactive Click-to-Place helper buttons + Team Size selector on the CustomScenario card
    html +=
      '<div class="studio-param-item full-span">' +
      '<div class="studio-place-bar">' +
      '<button type="button" class="chip-btn" data-ss-pick-ball="' +
      escapeHtml(comp.uid) +
      '">Click Field: Place Ball</button>' +
      '<button type="button" class="chip-btn" data-ss-pick-car="' +
      escapeHtml(comp.uid) +
      '">Click Field: Place Car</button>' +
      '<label class="mini-field"><span>Team</span>' +
      '<select class="select-control select-sm" data-ss-card-team="' +
      escapeHtml(comp.uid) +
      '">' +
      '<option value="1"' + (studio.stateTeamSize === 1 ? " selected" : "") + '>1v1</option>' +
      '<option value="2"' + (studio.stateTeamSize === 2 ? " selected" : "") + '>2v2</option>' +
      '<option value="3"' + (studio.stateTeamSize === 3 ? " selected" : "") + '>3v3</option>' +
      "</select></label>" +
      "</div>" +
      "</div>";

    // Paired min..max range groups
    CUSTOM_RANGE_GROUPS.forEach((g) => {
      if (!defMap.has(g.minKey) && !defMap.has(g.maxKey) && params[g.minKey] === undefined) return;
      const vMin = Number(params[g.minKey] !== undefined ? params[g.minKey] : defMap.get(g.minKey)?.default ?? g.lo);
      const vMax = Number(params[g.maxKey] !== undefined ? params[g.maxKey] : defMap.get(g.maxKey)?.default ?? g.hi);
      html +=
        '<div class="studio-param-item">' +
        '<div class="studio-param-label"><span>' +
        escapeHtml(g.label) +
        "</span></div>" +
        '<div class="studio-range-pair">' +
        '<input type="number" class="num-input" data-ss-param-uid="' +
        escapeHtml(comp.uid) +
        '" data-ss-param-name="' +
        escapeHtml(g.minKey) +
        '" data-ss-param-type="float" step="' +
        g.step +
        '" value="' +
        Math.round(vMin) +
        '" aria-label="' +
        escapeHtml(g.label + " min") +
        '">' +
        '<span class="studio-range-sep">to</span>' +
        '<input type="number" class="num-input" data-ss-param-uid="' +
        escapeHtml(comp.uid) +
        '" data-ss-param-name="' +
        escapeHtml(g.maxKey) +
        '" data-ss-param-type="float" step="' +
        g.step +
        '" value="' +
        Math.round(vMax) +
        '" aria-label="' +
        escapeHtml(g.label + " max") +
        '">' +
        "</div>" +
        "</div>";
    });

    // Remaining non-paired params (car_yaw_spread, face_ball, mirror_teams, etc.)
    paramDefs.forEach((pd) => {
      if (CUSTOM_PAIR_KEYS.has(pd.name)) return;
      const val = params[pd.name] !== undefined ? params[pd.name] : pd.default;
      if (pd.type === "bool") {
        html +=
          '<div class="studio-param-item">' +
          '<label class="inline-check">' +
          '<input type="checkbox" data-ss-param-uid="' +
          escapeHtml(comp.uid) +
          '" data-ss-param-name="' +
          escapeHtml(pd.name) +
          '" data-ss-param-type="bool"' +
          (val ? " checked" : "") +
          ">" +
          "<span>" +
          escapeHtml(pd.label || pd.name) +
          "</span>" +
          "</label>" +
          "</div>";
      } else {
        const min = pd.min !== undefined ? pd.min : 0;
        const max = pd.max !== undefined ? pd.max : 3.14;
        const step = pd.step !== undefined ? pd.step : 0.05;
        html +=
          '<div class="studio-param-item">' +
          '<div class="studio-param-label"><span>' +
          escapeHtml(pd.label || pd.name) +
          '</span><span class="mono-stat" data-ss-readout="' +
          escapeHtml(comp.uid + "_" + pd.name) +
          '">' +
          Number(val).toFixed(2) +
          "</span></div>" +
          '<input type="range" class="range-slider" data-ss-param-uid="' +
          escapeHtml(comp.uid) +
          '" data-ss-param-name="' +
          escapeHtml(pd.name) +
          '" data-ss-param-type="' +
          escapeHtml(pd.type || "float") +
          '" min="' +
          min +
          '" max="' +
          max +
          '" step="' +
          step +
          '" value="' +
          Number(val) +
          '">' +
          "</div>";
      }
    });

    return html;
  }

  function renderStateComponents() {
    const list = $("ss-components-list");
    if (!list) return;
    const comps = studio.stateRecipe.components;

    if (!comps.length) {
      list.innerHTML =
        '<div class="studio-empty-state">Add a state setter component above or load a preset from the State Pool.</div>';
      updateStateMixVisuals();
      syncCustomZoneOverlay();
      return;
    }

    list.innerHTML = comps
      .map((c, idx) => {
        const meta = studio.stateSetterMap.get(c.id) || {
          id: c.id,
          name: c.id,
          description: "",
          params: [],
        };
        const color = getCompColor(idx);
        const isCustom = c.id === "custom";
        const isTarget = isCustom && studio.selectedCustomUid === c.uid;
        const paramDefs = Array.isArray(meta.params) ? meta.params : [];

        return (
          '<article class="studio-comp-card' +
          (c.enabled ? "" : " disabled") +
          (isTarget ? " selected-target" : "") +
          '" data-ss-uid="' +
          escapeHtml(c.uid) +
          '" style="border-left-color:' +
          color +
          '">' +
          '<div class="studio-comp-head">' +
          '<div class="studio-comp-left">' +
          '<input type="checkbox" class="switch-input" data-ss-toggle="' +
          escapeHtml(c.uid) +
          '"' +
          (c.enabled ? " checked" : "") +
          ' aria-label="Toggle ' +
          escapeHtml(meta.name) +
          '">' +
          '<div class="studio-comp-title-wrap">' +
          '<span class="studio-comp-name" title="' +
          escapeHtml(meta.description || "") +
          '">' +
          escapeHtml(meta.name) +
          (isCustom ? ' <span class="badge badge-amber">Interactive</span>' : "") +
          "</span>" +
          (meta.description ? '<span class="studio-comp-desc">' + escapeHtml(meta.description) + "</span>" : "") +
          "</div>" +
          "</div>" +
          '<div class="studio-comp-right">' +
          '<span class="studio-pct-badge" data-ss-pct="' +
          escapeHtml(c.uid) +
          '">0%</span>' +
          '<button type="button" class="studio-del-btn" data-ss-del="' +
          escapeHtml(c.uid) +
          '" title="Remove state setter">&times;</button>' +
          "</div>" +
          "</div>" +
          '<div class="studio-weight-row">' +
          '<input type="range" class="range-slider" data-ss-range="' +
          escapeHtml(c.uid) +
          '" min="0" max="100" step="1" value="' +
          clamp(Number(c.weight), 0, 100) +
          '">' +
          '<input type="number" class="num-input" data-ss-num="' +
          escapeHtml(c.uid) +
          '" min="0" step="1" value="' +
          Number(c.weight) +
          '">' +
          "</div>" +
          (isCustom || paramDefs.length
            ? '<details class="studio-params-details"' +
              (isCustom ? " open" : "") +
              ">" +
              '<summary class="studio-params-summary">' +
              (isCustom ? "Spawn Ranges & Field Placement" : "Parameters (" + paramDefs.length + ")") +
              "</summary>" +
              '<div class="studio-params-grid">' +
              (isCustom
                ? renderCustomParamsHtml(c, meta)
                : paramDefs
                    .map((pd) => renderParamControlHtml("ss", c.uid, pd, c.params ? c.params[pd.name] : pd.default))
                    .join("")) +
              "</div></details>"
            : "") +
          "</article>"
        );
      })
      .join("");

    // Bind toggles
    list.querySelectorAll("[data-ss-toggle]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const uid = inp.getAttribute("data-ss-toggle");
        const comp = comps.find((x) => x.uid === uid);
        if (!comp) return;
        comp.enabled = inp.checked;
        const card = inp.closest(".studio-comp-card");
        if (card) card.classList.toggle("disabled", !comp.enabled);
        updateStateMixVisuals();
        syncCustomZoneOverlay();
        scheduleStateSample(false);
      });
    });

    // Bind delete
    list.querySelectorAll("[data-ss-del]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const uid = btn.getAttribute("data-ss-del");
        studio.stateRecipe.components = studio.stateRecipe.components.filter((x) => x.uid !== uid);
        if (studio.selectedCustomUid === uid) {
          const nextCustom = studio.stateRecipe.components.find((x) => x.id === "custom");
          studio.selectedCustomUid = nextCustom ? nextCustom.uid : null;
        }
        renderStatePalette();
        renderStateComponents();
        syncCustomZoneOverlay();
        scheduleStateSample(false);
      });
    });

    // Bind weight sliders & inputs
    list.querySelectorAll("[data-ss-range]").forEach((rng) => {
      rng.addEventListener("input", () => {
        const uid = rng.getAttribute("data-ss-range");
        const comp = comps.find((x) => x.uid === uid);
        if (!comp) return;
        const v = Math.max(0, parseFloat(rng.value) || 0);
        comp.weight = v;
        const num = list.querySelector('[data-ss-num="' + uid + '"]');
        if (num) num.value = v;
        updateStateMixVisuals();
        scheduleStateSample(false);
      });
    });

    list.querySelectorAll("[data-ss-num]").forEach((num) => {
      num.addEventListener("input", () => {
        const uid = num.getAttribute("data-ss-num");
        const comp = comps.find((x) => x.uid === uid);
        if (!comp) return;
        const v = Math.max(0, parseFloat(num.value) || 0);
        comp.weight = v;
        const rng = list.querySelector('[data-ss-range="' + uid + '"]');
        if (rng) rng.value = clamp(v, 0, 100);
        updateStateMixVisuals();
        scheduleStateSample(false);
      });
    });

    // Bind CustomScenario params & generic state params
    const bindParamEl = (el, uidAttr, nameAttr, typeAttr) => {
      const handler = () => {
        const uid = el.getAttribute(uidAttr);
        const pname = el.getAttribute(nameAttr);
        const ptype = el.getAttribute(typeAttr);
        const comp = comps.find((x) => x.uid === uid);
        if (!comp) return;
        if (!comp.params) comp.params = {};
        if (ptype === "bool") comp.params[pname] = Boolean(el.checked);
        else if (ptype === "choice") comp.params[pname] = el.value;
        else if (ptype === "int") comp.params[pname] = parseInt(el.value, 10) || 0;
        else comp.params[pname] = parseFloat(el.value) || 0;

        if (comp.id === "custom") studio.selectedCustomUid = comp.uid;
        const ro = list.querySelector('[data-ss-readout="' + uid + "_" + pname + '"]') ||
          list.querySelector('[data-param-readout="' + uid + "_" + pname + '"]');
        if (ro) ro.textContent = ptype === "int" ? String(comp.params[pname]) : Number(comp.params[pname]).toFixed(2);
        syncCustomZoneOverlay();
        scheduleStateSample(false);
      };
      el.addEventListener("input", handler);
      el.addEventListener("change", handler);
    };

    list.querySelectorAll("[data-ss-param-uid]").forEach((el) => {
      bindParamEl(el, "data-ss-param-uid", "data-ss-param-name", "data-ss-param-type");
    });
    list.querySelectorAll("[data-param-uid]").forEach((el) => {
      bindParamEl(el, "data-param-uid", "data-param-name", "data-param-type");
    });

    // Click-to-place shortcuts on CustomScenario cards
    list.querySelectorAll("[data-ss-pick-ball]").forEach((btn) => {
      btn.addEventListener("click", () => {
        studio.selectedCustomUid = btn.getAttribute("data-ss-pick-ball");
        setPlaceMode("ball");
        syncCustomZoneOverlay();
        showToast("Click anywhere on the 3D/2D field preview to move Ball spawn center.", "info");
      });
    });
    list.querySelectorAll("[data-ss-pick-car]").forEach((btn) => {
      btn.addEventListener("click", () => {
        studio.selectedCustomUid = btn.getAttribute("data-ss-pick-car");
        setPlaceMode("car");
        syncCustomZoneOverlay();
        showToast("Click anywhere on the 3D/2D field preview to move Car spawn center.", "info");
      });
    });

    // Team size selector inside CustomScenario card (synced with tester dropdown)
    list.querySelectorAll("[data-ss-card-team]").forEach((sel) => {
      sel.addEventListener("change", () => {
        const ts = parseInt(sel.value, 10) || 2;
        studio.stateTeamSize = ts;
        studio.stateRecipe.team_size = ts;
        if ($("ss-test-team-size")) $("ss-test-team-size").value = String(ts);
        list.querySelectorAll("[data-ss-card-team]").forEach((other) => {
          if (other !== sel) other.value = String(ts);
        });
        sampleStateRecipe(false);
      });
    });

    updateStateMixVisuals();
    syncCustomZoneOverlay();
  }

  function setPlaceMode(mode) {
    document.querySelectorAll("#ss-place-pills .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-place") === mode);
    });
    if (studio.arenaPreview) studio.arenaPreview.setPlaceMode(mode);
  }

  function handleFieldClickPlace(mode, wx, wy) {
    let comp = studio.stateRecipe.components.find((c) => c.uid === studio.selectedCustomUid && c.id === "custom");
    if (!comp) comp = studio.stateRecipe.components.find((c) => c.id === "custom");
    if (!comp) {
      // Auto-add a CustomScenario component if the user clicks to place when none exists yet
      addStateComponent("custom");
      comp = studio.stateRecipe.components.find((c) => c.id === "custom");
      if (!comp) return;
    }
    comp.enabled = true;
    studio.selectedCustomUid = comp.uid;
    const p = comp.params || (comp.params = {});
    const hx = (studio.catalog.arena_bounds.half_x || 4096) - 180;
    const hy = (studio.catalog.arena_bounds.half_y || 5120) - 180;

    const recenter = (minK, maxK, center, limit, defaultHalf) => {
      const curMin = Number(p[minK]);
      const curMax = Number(p[maxK]);
      const half =
        Number.isFinite(curMin) && Number.isFinite(curMax) ? Math.max(0, Math.abs(curMax - curMin) * 0.5) : defaultHalf;
      p[minK] = Math.round(clamp(center - half, -limit, limit));
      p[maxK] = Math.round(clamp(center + half, -limit, limit));
    };

    if (mode === "ball") {
      recenter("ball_x_min", "ball_x_max", wx, hx, 250);
      recenter("ball_y_min", "ball_y_max", wy, hy, 250);
      showToast("Moved Ball spawn center to (" + Math.round(wx) + ", " + Math.round(wy) + ")", "success");
    } else if (mode === "car") {
      const mirror = Boolean(p.mirror_teams);
      if (mirror || wy <= 0) {
        recenter("car_blue_x_min", "car_blue_x_max", wx, hx, 350);
        recenter("car_blue_y_min", "car_blue_y_max", wy, hy, 350);
        if (mirror) {
          recenter("car_orange_x_min", "car_orange_x_max", -wx, hx, 350);
          recenter("car_orange_y_min", "car_orange_y_max", -wy, hy, 350);
        }
        showToast("Moved Blue Car spawn center to (" + Math.round(wx) + ", " + Math.round(wy) + ")", "success");
      } else {
        recenter("car_orange_x_min", "car_orange_x_max", wx, hx, 350);
        recenter("car_orange_y_min", "car_orange_y_max", wy, hy, 350);
        showToast("Moved Orange Car spawn center to (" + Math.round(wx) + ", " + Math.round(wy) + ")", "success");
      }
    }

    renderStateComponents();
    syncCustomZoneOverlay();
    sampleStateRecipe(false);
  }

  function scheduleStateSample(immediate) {
    clearTimeout(studio.stateSampleTimer);
    if (immediate) {
      sampleStateRecipe(false);
      return;
    }
    studio.stateSampleTimer = setTimeout(() => sampleStateRecipe(false), 260);
  }

  async function sampleStateRecipe(newSeed) {
    const recipe = buildStatePayload();
    const active = recipe.components.filter((c) => c.enabled && Number(c.weight) > 0);
    if (!active.length) {
      if (studio.arenaPreview) studio.arenaPreview.setSamples([], studio.cloudMode);
      if ($("ss-sample-source")) $("ss-sample-source").textContent = "No active setters";
      return;
    }

    const seed = newSeed ? Math.floor(Math.random() * 1e9) : null;
    try {
      const res = await apiFetch("/api/studio/states/sample", {
        method: "POST",
        body: {
          recipe: recipe,
          count: 10,
          team_size: studio.stateTeamSize,
          seed: seed,
        },
      });
      studio.lastStateSample = res;
      renderStateSampleResult(res);
    } catch (err) {
      showToast("State sampling failed: " + err.message, "error");
    }
  }

  function renderStateSampleResult(res) {
    const samples = Array.isArray(res.samples) ? res.samples : [];
    const summary = res.summary || {};

    if (studio.arenaPreview) {
      studio.arenaPreview.setSamples(samples, studio.cloudMode);
    }

    // HUD Readouts
    const primary = samples[0] || null;
    if ($("ss-sample-source")) {
      if (studio.cloudMode && samples.length > 1) {
        $("ss-sample-source").textContent = "10x Cloud (" + samples.length + " states)";
      } else if (primary) {
        const meta = studio.stateSetterMap.get(primary.source_component);
        $("ss-sample-source").textContent = "Source: " + (meta ? meta.name : primary.source_component || "state");
      } else {
        $("ss-sample-source").textContent = "No samples";
      }
    }

    if (primary && primary.ball) {
      const bp = primary.ball.pos || [0, 0, 0];
      const bv = primary.ball.vel || [0, 0, 0];
      const spd = Math.round(Math.hypot(bv[0] || 0, bv[1] || 0, bv[2] || 0));
      if ($("ss-ball-readout")) {
        $("ss-ball-readout").textContent =
          "Ball: (" + Math.round(bp[0]) + ", " + Math.round(bp[1]) + ", " + Math.round(bp[2]) + ") · " + spd + " uu/s";
      }
      if ($("ss-cars-readout")) {
        const cars = Array.isArray(primary.cars) ? primary.cars : [];
        $("ss-cars-readout").textContent = "Cars: " + cars.length + " (" + studio.stateTeamSize + "v" + studio.stateTeamSize + ")";
      }
    }

    // Sanity Check Badges (Bounds / Wall-Clip / Overlap)
    const setBadge = (id, count, okText, badText) => {
      const el = $(id);
      if (!el) return;
      const n = Number(count || 0);
      if (n === 0) {
        el.textContent = okText;
        el.className = "badge badge-emerald";
      } else {
        el.textContent = badText + " (" + n + ")";
        el.className = "badge badge-rose";
      }
    };

    setBadge("ss-badge-bounds", summary.out_of_bounds, "OK", "OUT");
    setBadge("ss-badge-wall", summary.wall_clip, "CLEAR", "CLIP");
    const overlapCount = Number(summary.car_overlap || 0) + Number(summary.ball_overlap || 0);
    setBadge("ss-badge-overlap", overlapCount, "CLEAR", "OVERLAP");

    // Aggregate warnings across samples (deduplicated for crisp display)
    const allWarnings = [];
    const seen = new Set();
    samples.forEach((s) => {
      (Array.isArray(s.warnings) ? s.warnings : []).forEach((w) => {
        const msg = typeof w === "string" ? w : w.message || w.code || "Warning";
        if (!seen.has(msg)) {
          seen.add(msg);
          allWarnings.push("Sample #" + (s.index !== undefined ? s.index + 1 : 1) + ": " + msg);
        }
      });
    });

    const warnBox = $("ss-warnings-box");
    const warnList = $("ss-warnings-list");
    if (warnBox && warnList) {
      if (allWarnings.length) {
        warnBox.classList.remove("hidden");
        warnList.innerHTML = allWarnings
          .slice(0, 6)
          .map((m) => "<li>" + escapeHtml(m) + "</li>")
          .join("");
      } else {
        warnBox.classList.add("hidden");
        warnList.innerHTML = "";
      }
    }
  }

  async function saveStateToPool() {
    const payload = buildStatePayload();
    if (!payload.components.length) {
      showToast("Add at least one state setter component before saving.", "warn");
      return;
    }
    try {
      const res = await apiFetch("/api/studio/states/pool", {
        method: "POST",
        body: payload,
      });
      const poolRes = await apiFetch("/api/studio/states/pool");
      studio.statePool = Array.isArray(poolRes.presets) ? poolRes.presets : [];
      if (res.preset && res.preset.id) studio.loadedStatePresetId = res.preset.id;
      renderStatePool();
      showToast("Saved state preset '" + payload.name + "' to Pool!", "success");
    } catch (err) {
      showToast("Failed to save state preset: " + err.message, "error");
    }
  }

  async function deleteStatePreset(preset) {
    if (!preset || preset.builtin) return;
    try {
      await apiFetch("/api/studio/states/pool/" + encodeURIComponent(preset.id), { method: "DELETE" });
      studio.statePool = studio.statePool.filter((p) => p.id !== preset.id);
      if (studio.loadedStatePresetId === preset.id) studio.loadedStatePresetId = null;
      renderStatePool();
      showToast("Deleted state preset: " + preset.name, "info");
    } catch (err) {
      showToast("Delete failed: " + err.message, "error");
    }
  }

  async function openStateCodegen() {
    const payload = buildStatePayload();
    try {
      const res = await apiFetch("/api/studio/states/codegen", {
        method: "POST",
        body: { recipe: payload },
      });
      showCodeModal(
        "State Setter Python Code — " + payload.name,
        res.valid_syntax ? "Verified valid Python syntax (AST passed)" : "Generated Python snippet",
        res.code || "# No code generated"
      );
    } catch (err) {
      showToast("Code generation failed: " + err.message, "error");
    }
  }

  async function useStateInLaunchTab() {
    const payload = buildStatePayload();
    if (!payload.components.length) {
      showToast("Add at least one state setter component first.", "warn");
      return;
    }
    try {
      const res = await apiFetch("/api/studio/export_recipe", {
        method: "POST",
        body: { kind: "state", name: payload.name, recipe: payload },
      });
      const outPath = res.relative_path || res.path || "";
      if (global.EclipseApp && typeof global.EclipseApp.setLaunchRecipe === "function") {
        global.EclipseApp.setLaunchRecipe("state", outPath);
      }
      showToast("Exported state recipe to " + outPath + " and linked in Launch Tab!", "success");
    } catch (err) {
      showToast("Export failed: " + err.message, "error");
    }
  }

  // ---------------------------------------------------------------------------
  // JSON File Import Helpers
  // ---------------------------------------------------------------------------
  function handleJsonFileImport(file, kind) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result || "{}"));
        if (!parsed || !Array.isArray(parsed.components)) {
          throw new Error("JSON must contain a 'components' array.");
        }
        if (kind === "reward") {
          loadRewardPreset(parsed, true);
          showToast("Imported reward recipe: " + (parsed.name || file.name), "success");
        } else {
          loadStatePreset(parsed, true);
          showToast("Imported state recipe: " + (parsed.name || file.name), "success");
        }
      } catch (err) {
        showToast("Invalid recipe JSON: " + err.message, "error");
      }
    };
    reader.readAsText(file);
  }

  // ---------------------------------------------------------------------------
  // Python Code Modal
  // ---------------------------------------------------------------------------
  function showCodeModal(title, subtitle, code) {
    const modal = $("studio-code-modal");
    if (!modal) return;
    if ($("studio-code-modal-title")) $("studio-code-modal-title").textContent = title;
    if ($("studio-code-modal-subtitle")) $("studio-code-modal-subtitle").textContent = subtitle;
    if ($("studio-code-content")) $("studio-code-content").textContent = code;
    modal.classList.remove("hidden");
  }

  function closeCodeModal() {
    const modal = $("studio-code-modal");
    if (modal) modal.classList.add("hidden");
  }

  // ---------------------------------------------------------------------------
  // Event Wiring & Bootstrap
  // ---------------------------------------------------------------------------
  function bindEvents() {
    // Sub-tab switcher
    document.querySelectorAll("#studio-subtab-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchSubTab(btn.getAttribute("data-studio-subtab")));
    });

    // Reward Pool search & filter pills
    const rsSearch = $("rs-pool-search");
    if (rsSearch) {
      rsSearch.addEventListener("input", () => {
        studio.rewardSearch = rsSearch.value;
        renderRewardPool();
      });
    }
    document.querySelectorAll("#rs-pool-filters [data-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        studio.rewardFilter = btn.getAttribute("data-filter") || "all";
        document.querySelectorAll("#rs-pool-filters [data-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderRewardPool();
      });
    });

    // Reward Pool Import JSON
    const rsImportBtn = $("rs-btn-import");
    const rsImportFile = $("rs-import-file");
    if (rsImportBtn && rsImportFile) {
      rsImportBtn.addEventListener("click", () => rsImportFile.click());
      rsImportFile.addEventListener("change", () => {
        handleJsonFileImport(rsImportFile.files[0], "reward");
        rsImportFile.value = "";
      });
    }

    // Reward Action Bar
    if ($("rs-btn-save")) $("rs-btn-save").addEventListener("click", saveRewardToPool);
    if ($("rs-btn-codegen")) $("rs-btn-codegen").addEventListener("click", openRewardCodegen);
    if ($("rs-btn-export-json")) {
      $("rs-btn-export-json").addEventListener("click", () => {
        const p = buildRewardPayload();
        downloadJson(slugify(p.name) + "_reward.json", p);
      });
    }
    if ($("rs-btn-use-launch")) $("rs-btn-use-launch").addEventListener("click", useRewardInLaunchTab);
    if ($("rs-btn-clear")) {
      $("rs-btn-clear").addEventListener("click", () => {
        studio.rewardRecipe.components = [];
        studio.loadedRewardPresetId = null;
        renderRewardPool();
        renderRewardPalette();
        renderRewardComponents();
        scheduleRewardTest(true);
      });
    }

    // Reward Tester Controls
    if ($("rs-btn-run-test")) $("rs-btn-run-test").addEventListener("click", () => runRewardTest());
    const rsTeamSel = $("rs-test-team-size");
    if (rsTeamSel) {
      rsTeamSel.addEventListener("change", () => {
        studio.rewardTeamSize = parseInt(rsTeamSel.value, 10) || 2;
        runRewardTest();
      });
    }

    // State Pool search & filters
    const ssSearch = $("ss-pool-search");
    if (ssSearch) {
      ssSearch.addEventListener("input", () => {
        studio.stateSearch = ssSearch.value;
        renderStatePool();
      });
    }
    document.querySelectorAll("#ss-pool-filters [data-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        studio.stateFilter = btn.getAttribute("data-filter") || "all";
        document.querySelectorAll("#ss-pool-filters [data-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderStatePool();
      });
    });

    // State Pool Import JSON
    const ssImportBtn = $("ss-btn-import");
    const ssImportFile = $("ss-import-file");
    if (ssImportBtn && ssImportFile) {
      ssImportBtn.addEventListener("click", () => ssImportFile.click());
      ssImportFile.addEventListener("change", () => {
        handleJsonFileImport(ssImportFile.files[0], "state");
        ssImportFile.value = "";
      });
    }

    // State Action Bar
    if ($("ss-btn-save")) $("ss-btn-save").addEventListener("click", saveStateToPool);
    if ($("ss-btn-codegen")) $("ss-btn-codegen").addEventListener("click", openStateCodegen);
    if ($("ss-btn-export-json")) {
      $("ss-btn-export-json").addEventListener("click", () => {
        const p = buildStatePayload();
        downloadJson(slugify(p.name) + "_state.json", p);
      });
    }
    if ($("ss-btn-use-launch")) $("ss-btn-use-launch").addEventListener("click", useStateInLaunchTab);
    if ($("ss-btn-clear")) {
      $("ss-btn-clear").addEventListener("click", () => {
        studio.stateRecipe.components = [];
        studio.loadedStatePresetId = null;
        studio.selectedCustomUid = null;
        renderStatePool();
        renderStatePalette();
        renderStateComponents();
        if (studio.arenaPreview) studio.arenaPreview.setSamples([], studio.cloudMode);
      });
    }

    // State Tester Controls
    if ($("ss-btn-sample")) $("ss-btn-sample").addEventListener("click", () => sampleStateRecipe(true));
    const ssTeamSel = $("ss-test-team-size");
    if (ssTeamSel) {
      ssTeamSel.addEventListener("change", () => {
        studio.stateTeamSize = parseInt(ssTeamSel.value, 10) || 2;
        sampleStateRecipe(false);
      });
    }
    const cloudToggle = $("ss-cloud-toggle");
    if (cloudToggle) {
      cloudToggle.addEventListener("change", () => {
        studio.cloudMode = cloudToggle.checked;
        if (studio.lastStateSample) {
          renderStateSampleResult(studio.lastStateSample);
        } else if (studio.arenaPreview) {
          studio.arenaPreview.setCloudMode(studio.cloudMode);
        }
      });
    }
    document.querySelectorAll("#ss-view-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const v = btn.getAttribute("data-view") || "3d";
        document.querySelectorAll("#ss-view-pills .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        if (studio.arenaPreview) studio.arenaPreview.setViewMode(v);
      });
    });
    document.querySelectorAll("#ss-place-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setPlaceMode(btn.getAttribute("data-place") || "none");
      });
    });

    // Code Modal
    if ($("studio-code-close")) $("studio-code-close").addEventListener("click", closeCodeModal);
    const modal = $("studio-code-modal");
    if (modal) {
      modal.addEventListener("click", (e) => {
        if (e.target === modal) closeCodeModal();
      });
    }
    if ($("studio-code-copy")) {
      $("studio-code-copy").addEventListener("click", async () => {
        const code = ($("studio-code-content") && $("studio-code-content").textContent) || "";
        try {
          await navigator.clipboard.writeText(code);
          showToast("Python code copied to clipboard!", "success");
        } catch (_) {
          showToast("Clipboard copy unavailable in this browser context.", "warn");
        }
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeCodeModal();
    });
  }

  function initStudio() {
    if (studio.initialized) return;
    if (!$("tab-studio")) return;
    studio.initialized = true;

    studio.tickChart = new RewardTickChart($("rs-tick-chart"), $("rs-tick-legend"));
    studio.shareChart = new RewardShareChart($("rs-share-chart"));
    studio.arenaPreview = new StateArenaPreview($("ss-arena-canvas"), {
      onPlace: (mode, wx, wy) => handleFieldClickPlace(mode, wx, wy),
      onHover: (pt, mode) => {
        const coordsEl = $("ss-hover-coords");
        if (!coordsEl) return;
        if (pt && mode !== "none") {
          coordsEl.textContent = "Click to place " + mode.toUpperCase() + " @ (" + pt[0] + ", " + pt[1] + ")";
        } else if (pt) {
          coordsEl.textContent = "X: " + pt[0] + " · Y: " + pt[1];
        } else {
          coordsEl.textContent = "Drag to rotate · Dbl-click reset";
        }
      },
    });

    bindEvents();
    loadCatalogAndPools();
  }

  global.EclipseStudio = {
    switchSubTab,
    onTabVisible() {
      if (!studio.initialized) initStudio();
      requestAnimationFrame(() => {
        if (studio.tickChart) studio.tickChart.resize();
        if (studio.shareChart) studio.shareChart.resize();
        if (studio.arenaPreview) studio.arenaPreview.resize();
      });
    },
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initStudio);
  } else {
    initStudio();
  }
})(window);
