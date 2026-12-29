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

  global.EclipseChart = EclipseChart;
  global.EclipseChartUtils = {
    PALETTE,
    formatAxisNum,
  };
})(window);
