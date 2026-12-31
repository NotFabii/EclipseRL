/**
 * EclipseRL v3.0 — Zero-Dependency HiDPI Canvas2D Telemetry Chart Engine
 * Supports dual Y-axes, area gradients, interactive crosshair tooltips,
 * clickable series legends, downsampling, and graceful empty states.
 */
(function (global) {
  "use strict";

  const PALETTE = [
    "#38bdf8", // cyan
    "#818cf8", // indigo
    "#34d399", // emerald
    "#fbbf24", // amber
    "#fb7185", // rose
    "#fb923c", // orange
    "#2dd4bf", // teal
    "#c084fc", // purple
  ];

  function formatAxisNum(val, suffix) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "--";
    const abs = Math.abs(val);
    let str;
    if (abs >= 1e9) str = (val / 1e9).toFixed(2) + "B";
    else if (abs >= 1e6) str = (val / 1e6).toFixed(abs >= 1e7 ? 1 : 2) + "M";
    else if (abs >= 1e3) str = (val / 1e3).toFixed(abs >= 1e4 ? 0 : 1) + "k";
    else if (abs === 0) str = "0";
    else if (abs < 0.01) str = val.toExponential(1);
    else if (abs < 1) str = val.toFixed(3);
    else if (abs < 10) str = val.toFixed(2);
    else str = val.toFixed(1);
    return suffix ? str + suffix : str;
  }

  function hexToRgba(hex, alpha) {
    if (!hex || hex[0] !== "#") return "rgba(56,189,248," + alpha + ")";
    let h = hex.slice(1);
    if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
    const num = parseInt(h, 16);
    const r = (num >> 16) & 255;
    const g = (num >> 8) & 255;
    const b = num & 255;
    return "rgba(" + r + "," + g + "," + b + "," + alpha + ")";
  }

  class EclipseChart {
    /**
     * @param {HTMLCanvasElement} canvas
     * @param {Object} options
     */
    constructor(canvas, options) {
      this.canvas = canvas;
      this.ctx = canvas ? canvas.getContext("2d") : null;
      this.options = Object.assign(
        {
          legendEl: null,
          emptyText: "Waiting for telemetry data...",
          xLabel: "Step",
          xFormatter: (v) => formatAxisNum(v, ""),
          leftSuffix: "",
          rightSuffix: "",
          series: [],
        },
        options || {}
      );

      this.data = [];
      this.hiddenKeys = new Set();
      this.hoverIndex = -1;
      this.hoverMouse = null;
      this._width = 0;
      this._height = 0;
      this._rafPending = false;

      this._onMouseMove = this._handleMouseMove.bind(this);
      this._onMouseLeave = this._handleMouseLeave.bind(this);

      if (this.canvas) {
        this.canvas.addEventListener("mousemove", this._onMouseMove);
        this.canvas.addEventListener("mouseleave", this._onMouseLeave);
        if (typeof ResizeObserver !== "undefined") {
          this._ro = new ResizeObserver(() => this.resize());
          this._ro.observe(this.canvas.parentElement || this.canvas);
        }
        this.resize();
      }
      this._renderLegend();
    }

    setSeries(seriesDefs) {
      this.options.series = (seriesDefs || []).map((s, idx) =>
        Object.assign(
          {
            key: "s" + idx,
            label: s.key || "Series " + (idx + 1),
            color: PALETTE[idx % PALETTE.length],
            axis: "left",
            fill: idx === 0,
            dashed: false,
            suffix: "",
            digits: null,
          },
          s
        )
      );
      this._renderLegend();
      this.scheduleRender();
    }

    setData(points) {
      this.data = Array.isArray(points) ? points : [];
      if (this.hoverIndex >= this.data.length) {
        this.hoverIndex = -1;
      }
      this.scheduleRender();
    }

    resize() {
      if (!this.canvas || !this.ctx) return;
      const parent = this.canvas.parentElement;
      const rect = parent ? parent.getBoundingClientRect() : this.canvas.getBoundingClientRect();
      const w = Math.max(0, Math.floor(rect.width));
      const h = Math.max(0, Math.floor(rect.height));
      if (w === 0 || h === 0) return;

      const dpr = Math.min(global.devicePixelRatio || 1, 2.5);
      this._width = w;
      this._height = h;
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.render();
    }

    scheduleRender() {
      if (this._rafPending) return;
      this._rafPending = true;
      global.requestAnimationFrame(() => {
        this._rafPending = false;
        this.render();
      });
    }

    _renderLegend() {
      const el = this.options.legendEl;
      if (!el) return;
      el.innerHTML = "";
      this.options.series.forEach((s) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "legend-item" + (this.hiddenKeys.has(s.key) ? " muted" : "");
        btn.innerHTML =
          '<span class="legend-swatch" style="background:' +
          s.color +
          '"></span><span>' +
          s.label +
          "</span>";
        btn.addEventListener("click", () => {
          if (this.hiddenKeys.has(s.key)) this.hiddenKeys.delete(s.key);
          else this.hiddenKeys.add(s.key);
          btn.classList.toggle("muted", this.hiddenKeys.has(s.key));
          this.scheduleRender();
        });
        el.appendChild(btn);
      });
    }

    _getSampledData() {
      const n = this.data.length;
      const maxPts = 420;
      if (n <= maxPts) return this.data;
      const step = (n - 1) / (maxPts - 1);
      const out = [];
      for (let i = 0; i < maxPts; i++) {
        out.push(this.data[Math.round(i * step)]);
      }
      return out;
    }

    _getPlotRect(hasRightAxis) {
      const padLeft = 52;
      const padRight = hasRightAxis ? 52 : 16;
      const padTop = 14;
      const padBottom = 26;
      return {
        left: padLeft,
        right: Math.max(padLeft + 10, this._width - padRight),
        top: padTop,
        bottom: Math.max(padTop + 10, this._height - padBottom),
        width: Math.max(10, this._width - padLeft - padRight),
        height: Math.max(10, this._height - padTop - padBottom),
      };
    }

    _handleMouseMove(evt) {
      if (!this.canvas || !this.data.length) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = evt.clientX - rect.left;
      const my = evt.clientY - rect.top;
      const activeSeries = this.options.series.filter((s) => !this.hiddenKeys.has(s.key));
      const hasRight = activeSeries.some((s) => s.axis === "right");
      const plot = this._getPlotRect(hasRight);

      if (mx < plot.left || mx > plot.right || my < plot.top || my > plot.bottom) {
        if (this.hoverIndex !== -1) {
          this.hoverIndex = -1;
          this.hoverMouse = null;
          this.scheduleRender();
        }
        return;
      }

      const sampled = this._getSampledData();
      if (!sampled.length) return;
      const frac = (mx - plot.left) / plot.width;
      const idx = Math.max(0, Math.min(sampled.length - 1, Math.round(frac * (sampled.length - 1))));
      this.hoverIndex = idx;
      this.hoverMouse = { x: mx, y: my };
      this.scheduleRender();
    }

    _handleMouseLeave() {
      if (this.hoverIndex !== -1) {
        this.hoverIndex = -1;
        this.hoverMouse = null;
        this.scheduleRender();
      }
    }

    _computeExtent(points, seriesList) {
      let min = Infinity;
      let max = -Infinity;
      for (let i = 0; i < points.length; i++) {
        const pt = points[i];
        for (let j = 0; j < seriesList.length; j++) {
          const v = pt[seriesList[j].key];
          if (typeof v === "number" && Number.isFinite(v)) {
            if (v < min) min = v;
            if (v > max) max = v;
          }
        }
      }
      if (!Number.isFinite(min) || !Number.isFinite(max)) {
        return { min: 0, max: 1 };
      }
      if (Math.abs(max - min) < 1e-9) {
        const pad = Math.abs(max) > 1e-6 ? Math.abs(max) * 0.15 : 1.0;
        return { min: min - pad, max: max + pad };
      }
      const span = max - min;
      return { min: min - span * 0.08, max: max + span * 0.08 };
    }

    render() {
      if (!this.ctx || this._width === 0 || this._height === 0) return;
      const ctx = this.ctx;
      const w = this._width;
      const h = this._height;

      ctx.clearRect(0, 0, w, h);

      const sampled = this._getSampledData();
      const activeSeries = this.options.series.filter((s) => !this.hiddenKeys.has(s.key));
      const leftSeries = activeSeries.filter((s) => s.axis !== "right");
      const rightSeries = activeSeries.filter((s) => s.axis === "right");
      const hasRight = rightSeries.length > 0;
      const plot = this._getPlotRect(hasRight);

      // Subtle plot frame background
      ctx.fillStyle = "rgba(9, 13, 22, 0.45)";
      ctx.fillRect(plot.left, plot.top, plot.width, plot.height);

      // Horizontal grid lines
      const gridRows = 4;
      ctx.strokeStyle = "rgba(30, 41, 59, 0.85)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let i = 0; i <= gridRows; i++) {
        const y = Math.round(plot.top + (plot.height * i) / gridRows) + 0.5;
        ctx.moveTo(plot.left, y);
        ctx.lineTo(plot.right, y);
      }
      ctx.stroke();

      // Empty state
      if (!sampled.length || !activeSeries.length) {
        ctx.fillStyle = "#64748b";
        ctx.font = '500 12px "Inter", system-ui, sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(this.options.emptyText, plot.left + plot.width / 2, plot.top + plot.height / 2);
        return;
      }

      const leftExt = this._computeExtent(sampled, leftSeries.length ? leftSeries : activeSeries);
      const rightExt = hasRight ? this._computeExtent(sampled, rightSeries) : null;

      const xFor = (i) => {
        if (sampled.length === 1) return plot.left + plot.width * 0.5;
        return plot.left + (i / (sampled.length - 1)) * plot.width;
      };
      const yFor = (val, ext) => {
        const t = (val - ext.min) / (ext.max - ext.min);
        return plot.bottom - Math.max(0, Math.min(1, t)) * plot.height;
      };

      // Left Y-axis labels
      ctx.font = '500 10.5px "JetBrains Mono", ui-monospace, monospace';
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (let i = 0; i <= gridRows; i++) {
        const frac = 1 - i / gridRows;
        const val = leftExt.min + frac * (leftExt.max - leftExt.min);
        const y = plot.top + (plot.height * i) / gridRows;
        ctx.fillText(formatAxisNum(val, this.options.leftSuffix), plot.left - 7, y);
      }

      // Right Y-axis labels
      if (hasRight && rightExt) {
        ctx.textAlign = "left";
        ctx.fillStyle = "#64748b";
        for (let i = 0; i <= gridRows; i++) {
          const frac = 1 - i / gridRows;
          const val = rightExt.min + frac * (rightExt.max - rightExt.min);
          const y = plot.top + (plot.height * i) / gridRows;
          ctx.fillText(formatAxisNum(val, this.options.rightSuffix), plot.right + 7, y);
        }
      }

      // X-axis labels
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillStyle = "#64748b";
      const xTicks = Math.min(5, sampled.length);
      for (let t = 0; t < xTicks; t++) {
        const idx = xTicks === 1 ? 0 : Math.round((t / (xTicks - 1)) * (sampled.length - 1));
        const x = xFor(idx);
        const xVal = sampled[idx].x !== undefined ? sampled[idx].x : idx;
        ctx.fillText(this.options.xFormatter(xVal), x, plot.bottom + 7);
      }

      // Draw each series
      ctx.save();
      ctx.beginPath();
      ctx.rect(plot.left, plot.top - 2, plot.width, plot.height + 4);
      ctx.clip();

      activeSeries.forEach((s) => {
        const ext = s.axis === "right" && rightExt ? rightExt : leftExt;
        const coords = [];
        for (let i = 0; i < sampled.length; i++) {
          const v = sampled[i][s.key];
          if (typeof v === "number" && Number.isFinite(v)) {
            coords.push({ x: xFor(i), y: yFor(v, ext) });
          }
        }
        if (!coords.length) return;

        // Area fill beneath primary series
        if (s.fill && coords.length > 1) {
          const grad = ctx.createLinearGradient(0, plot.top, 0, plot.bottom);
          grad.addColorStop(0, hexToRgba(s.color, 0.22));
          grad.addColorStop(1, hexToRgba(s.color, 0.0));
          ctx.beginPath();
          ctx.moveTo(coords[0].x, plot.bottom);
          for (let i = 0; i < coords.length; i++) {
            ctx.lineTo(coords[i].x, coords[i].y);
          }
          ctx.lineTo(coords[coords.length - 1].x, plot.bottom);
          ctx.closePath();
          ctx.fillStyle = grad;
          ctx.fill();
        }

        // Line stroke
        ctx.beginPath();
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.fill ? 2.1 : 1.75;
        ctx.lineJoin = "round";
        ctx.lineCap = "round";
        if (s.dashed) ctx.setLineDash([4, 3]);
        else ctx.setLineDash([]);

        if (coords.length === 1) {
          ctx.arc(coords[0].x, coords[0].y, 3, 0, Math.PI * 2);
          ctx.fillStyle = s.color;
          ctx.fill();
        } else {
          ctx.moveTo(coords[0].x, coords[0].y);
          for (let i = 1; i < coords.length; i++) {
            ctx.lineTo(coords[i].x, coords[i].y);
          }
          ctx.stroke();
        }
        ctx.setLineDash([]);
      });
      ctx.restore();

      // Interactive Hover Crosshair & Tooltip
      if (this.hoverIndex >= 0 && this.hoverIndex < sampled.length) {
        const pt = sampled[this.hoverIndex];
        const hx = xFor(this.hoverIndex);

        ctx.save();
        ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(hx + 0.5, plot.top);
        ctx.lineTo(hx + 0.5, plot.bottom);
        ctx.stroke();
        ctx.setLineDash([]);

        // Highlight points
        const rows = [];
        activeSeries.forEach((s) => {
          const v = pt[s.key];
          if (typeof v !== "number" || !Number.isFinite(v)) return;
          const ext = s.axis === "right" && rightExt ? rightExt : leftExt;
          const hy = yFor(v, ext);
          ctx.beginPath();
          ctx.arc(hx, hy, 4, 0, Math.PI * 2);
          ctx.fillStyle = "#090d16";
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = s.color;
          ctx.stroke();

          const formatted =
            s.digits !== null && s.digits !== undefined
              ? v.toFixed(s.digits) + (s.suffix || "")
              : formatAxisNum(v, s.suffix || "");
          rows.push({ label: s.label, color: s.color, value: formatted });
        });

        // Draw Tooltip Card
        if (rows.length) {
          const headerText =
            this.options.xLabel + ": " + this.options.xFormatter(pt.x !== undefined ? pt.x : this.hoverIndex);
          ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
          let boxW = ctx.measureText(headerText).width + 20;
          rows.forEach((r) => {
            const lineW = ctx.measureText(r.label + "  " + r.value).width + 32;
            if (lineW > boxW) boxW = lineW;
          });
          const boxH = 26 + rows.length * 17;
          let bx = hx + 12;
          if (bx + boxW > plot.right) bx = hx - boxW - 12;
          if (bx < plot.left) bx = plot.left + 4;
          const by = plot.top + 6;

          ctx.fillStyle = "rgba(9, 13, 22, 0.94)";
          ctx.strokeStyle = "#334155";
          ctx.lineWidth = 1;
          ctx.beginPath();
          if (typeof ctx.roundRect === "function") {
            ctx.roundRect(bx, by, boxW, boxH, 7);
          } else {
            ctx.rect(bx, by, boxW, boxH);
          }
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = "#94a3b8";
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          ctx.fillText(headerText, bx + 10, by + 7);

          rows.forEach((r, idx) => {
            const ry = by + 25 + idx * 17;
            ctx.fillStyle = r.color;
            ctx.fillRect(bx + 10, ry + 3, 7, 7);
            ctx.fillStyle = "#cbd5e1";
            ctx.textAlign = "left";
            ctx.fillText(r.label, bx + 22, ry);
            ctx.fillStyle = "#f8fafc";
            ctx.textAlign = "right";
            ctx.fillText(r.value, bx + boxW - 10, ry);
          });
        }
        ctx.restore();
      }
    }

    destroy() {
      if (this._ro) this._ro.disconnect();
      if (this.canvas) {
        this.canvas.removeEventListener("mousemove", this._onMouseMove);
        this.canvas.removeEventListener("mouseleave", this._onMouseLeave);
      }
    }
  }

  /**
   * EclipseRadarChart — Zero-Dependency HiDPI Canvas2D 8-Axis Skill Radar
   * Compares Checkpoint A (Cyan) vs Checkpoint B (Orange) on 0..100 normalized skill axes.
   */
  class EclipseRadarChart {
    constructor(canvas, options) {
      this.canvas = canvas;
      this.ctx = canvas ? canvas.getContext("2d") : null;
      this.options = Object.assign(
        {
          axes: [
            { key: "kickoff_win_rate", label: "Kickoff" },
            { key: "aerial_touch_rate", label: "Aerials" },
            { key: "avg_shot_speed_kph", label: "Shot Speed" },
            { key: "save_rate", label: "Saves" },
            { key: "boost_efficiency", label: "Boost Eff." },
            { key: "demo_rate", label: "Demos" },
            { key: "supersonic_pct", label: "Supersonic" },
            { key: "goal_share", label: "Goal Share" },
          ],
          colorA: "#38bdf8",
          colorB: "#fb923c",
          labelA: "Checkpoint A",
          labelB: "Checkpoint B",
          emptyText: "Select two checkpoints and click Compare",
        },
        options || {}
      );
      this.scoresA = null;
      this.scoresB = null;
      this._width = 0;
      this._height = 0;
      this._rafPending = false;
      this.hoverAxis = -1;

      this._onMouseMove = this._handleMouseMove.bind(this);
      this._onMouseLeave = this._handleMouseLeave.bind(this);

      if (this.canvas) {
        this.canvas.addEventListener("mousemove", this._onMouseMove);
        this.canvas.addEventListener("mouseleave", this._onMouseLeave);
        if (typeof ResizeObserver !== "undefined") {
          this._ro = new ResizeObserver(() => this.resize());
          this._ro.observe(this.canvas.parentElement || this.canvas);
        }
        this.resize();
      }
    }

    setComparison(scoresA, scoresB, meta) {
      this.scoresA = scoresA && typeof scoresA === "object" ? scoresA : null;
      this.scoresB = scoresB && typeof scoresB === "object" ? scoresB : null;
      if (meta && meta.labelA) this.options.labelA = meta.labelA;
      if (meta && meta.labelB) this.options.labelB = meta.labelB;
      if (meta && Array.isArray(meta.axes) && meta.axes.length >= 3) {
        this.options.axes = meta.axes;
      }
      this.scheduleRender();
    }

    resize() {
      if (!this.canvas || !this.ctx) return;
      const parent = this.canvas.parentElement;
      const rect = parent ? parent.getBoundingClientRect() : this.canvas.getBoundingClientRect();
      const w = Math.max(0, Math.floor(rect.width));
      const h = Math.max(0, Math.floor(rect.height));
      if (w === 0 || h === 0) return;

      const dpr = Math.min(global.devicePixelRatio || 1, 2.5);
      this._width = w;
      this._height = h;
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.render();
    }

    scheduleRender() {
      if (this._rafPending) return;
      this._rafPending = true;
      global.requestAnimationFrame(() => {
        this._rafPending = false;
        this.render();
      });
    }

    _handleMouseMove(evt) {
      if (!this.canvas || (!this.scoresA && !this.scoresB)) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = evt.clientX - rect.left;
      const my = evt.clientY - rect.top;
      const cx = this._width / 2;
      const cy = this._height / 2;
      const dx = mx - cx;
      const dy = my - cy;
      const dist = Math.hypot(dx, dy);
      const radius = Math.max(30, Math.min(this._width, this._height) * 0.35);
      if (dist > radius + 36) {
        if (this.hoverAxis !== -1) {
          this.hoverAxis = -1;
          this.scheduleRender();
        }
        return;
      }
      const n = this.options.axes.length;
      let angle = Math.atan2(dy, dx) + Math.PI / 2;
      if (angle < 0) angle += Math.PI * 2;
      const idx = Math.round((angle / (Math.PI * 2)) * n) % n;
      if (idx !== this.hoverAxis) {
        this.hoverAxis = idx;
        this.scheduleRender();
      }
    }

    _handleMouseLeave() {
      if (this.hoverAxis !== -1) {
        this.hoverAxis = -1;
        this.scheduleRender();
      }
    }

    _valFor(scores, axis) {
      if (!scores) return null;
      const raw = scores[axis.key] !== undefined ? scores[axis.key] : scores[axis.label];
      if (raw === null || raw === undefined) return null;
      const v = Number(raw);
      return Number.isFinite(v) ? Math.max(0, Math.min(100, v)) : null;
    }

    render() {
      if (!this.ctx || this._width === 0 || this._height === 0) return;
      const ctx = this.ctx;
      const w = this._width;
      const h = this._height;
      const axes = this.options.axes;
      const n = axes.length;
      const cx = w / 2;
      const cy = h / 2 + 2;
      const radius = Math.max(36, Math.min(w * 0.34, h * 0.36));

      ctx.clearRect(0, 0, w, h);

      // Concentric octagonal grid rings (25, 50, 75, 100)
      const rings = [0.25, 0.5, 0.75, 1.0];
      rings.forEach((rFrac, rIdx) => {
        const r = radius * rFrac;
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const ang = -Math.PI / 2 + (i / n) * Math.PI * 2;
          const x = cx + Math.cos(ang) * r;
          const y = cy + Math.sin(ang) * r;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.strokeStyle = rIdx === rings.length - 1 ? "rgba(100, 116, 139, 0.55)" : "rgba(51, 65, 85, 0.65)";
        ctx.lineWidth = rIdx === rings.length - 1 ? 1.25 : 1;
        ctx.stroke();

        // Ring numeric tick on top axis
        ctx.fillStyle = "#64748b";
        ctx.font = '500 9.5px "JetBrains Mono", ui-monospace, monospace';
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(String(Math.round(rFrac * 100)), cx + 4, cy - r + 2);
      });

      // Radial spokes & axis labels
      for (let i = 0; i < n; i++) {
        const ang = -Math.PI / 2 + (i / n) * Math.PI * 2;
        const ex = cx + Math.cos(ang) * radius;
        const ey = cy + Math.sin(ang) * radius;

        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(ex, ey);
        ctx.strokeStyle = i === this.hoverAxis ? "rgba(56, 189, 248, 0.7)" : "rgba(51, 65, 85, 0.6)";
        ctx.lineWidth = i === this.hoverAxis ? 1.5 : 1;
        ctx.stroke();

        // Axis label
        const lx = cx + Math.cos(ang) * (radius + 17);
        const ly = cy + Math.sin(ang) * (radius + 15);
        const cos = Math.cos(ang);
        ctx.textAlign = Math.abs(cos) < 0.2 ? "center" : cos > 0 ? "left" : "right";
        ctx.textBaseline = Math.abs(Math.sin(ang)) > 0.85 ? (Math.sin(ang) > 0 ? "top" : "bottom") : "middle";
        ctx.font = (i === this.hoverAxis ? "700 " : "600 ") + '11px "Inter", system-ui, sans-serif';
        ctx.fillStyle = i === this.hoverAxis ? "#f8fafc" : "#cbd5e1";
        ctx.fillText(axes[i].label, lx, ly);
      }

      const hasA = this.scoresA && Object.keys(this.scoresA).length > 0;
      const hasB = this.scoresB && Object.keys(this.scoresB).length > 0;

      if (!hasA && !hasB) {
        ctx.fillStyle = "#94a3b8";
        ctx.font = '500 11.5px "Inter", system-ui, sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(this.options.emptyText, cx, cy);
        return;
      }

      const drawPolygon = (scores, color) => {
        if (!scores) return;
        const pts = [];
        for (let i = 0; i < n; i++) {
          const val = this._valFor(scores, axes[i]);
          const frac = val === null ? 0 : val / 100;
          const ang = -Math.PI / 2 + (i / n) * Math.PI * 2;
          pts.push({
            x: cx + Math.cos(ang) * radius * frac,
            y: cy + Math.sin(ang) * radius * frac,
            val,
          });
        }
        ctx.beginPath();
        pts.forEach((p, idx) => {
          if (idx === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        });
        ctx.closePath();
        ctx.fillStyle = hexToRgba(color, 0.22);
        ctx.fill();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2;
        ctx.stroke();

        pts.forEach((p, idx) => {
          ctx.beginPath();
          ctx.arc(p.x, p.y, idx === this.hoverAxis ? 5 : 3.4, 0, Math.PI * 2);
          ctx.fillStyle = "#090d16";
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = color;
          ctx.stroke();
        });
      };

      if (hasA) drawPolygon(this.scoresA, this.options.colorA);
      if (hasB) drawPolygon(this.scoresB, this.options.colorB);

      // Hover tooltip for active axis
      if (this.hoverAxis >= 0 && this.hoverAxis < n) {
        const ax = axes[this.hoverAxis];
        const va = this._valFor(this.scoresA, ax);
        const vb = this._valFor(this.scoresB, ax);
        const lines = [ax.label];
        if (va !== null) lines.push("A: " + va.toFixed(1));
        if (vb !== null) lines.push("B: " + vb.toFixed(1));
        if (va !== null && vb !== null) {
          const d = vb - va;
          lines.push("Δ: " + (d >= 0 ? "+" : "") + d.toFixed(1));
        }

        ctx.font = '600 10.5px "JetBrains Mono", ui-monospace, monospace';
        const boxW = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 18;
        const boxH = 12 + lines.length * 15;
        const bx = 10;
        const by = 10;

        ctx.fillStyle = "rgba(9, 13, 22, 0.94)";
        ctx.strokeStyle = "#334155";
        ctx.lineWidth = 1;
        ctx.beginPath();
        if (typeof ctx.roundRect === "function") ctx.roundRect(bx, by, boxW, boxH, 6);
        else ctx.rect(bx, by, boxW, boxH);
        ctx.fill();
        ctx.stroke();

        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        lines.forEach((line, idx) => {
          ctx.fillStyle =
            idx === 0 ? "#f8fafc" : idx === 1 ? this.options.colorA : idx === 2 ? this.options.colorB : "#34d399";
          ctx.fillText(line, bx + 9, by + 7 + idx * 15);
        });
      }
    }

    destroy() {
      if (this._ro) this._ro.disconnect();
      if (this.canvas) {
        this.canvas.removeEventListener("mousemove", this._onMouseMove);
        this.canvas.removeEventListener("mouseleave", this._onMouseLeave);
      }
    }
  }

  global.EclipseChart = EclipseChart;
  global.EclipseRadarChart = EclipseRadarChart;
  global.EclipseChartUtils = {
    PALETTE,
    formatAxisNum,
  };
})(window);
