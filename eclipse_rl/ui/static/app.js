/**
 * EclipseRL v3.0 — Web Control Panel SPA Controller
 * Pure Vanilla JS, Zero External CDN Dependencies.
 */
(function (global) {
  "use strict";

  // ---------------------------------------------------------------------------
  // Constants & Rumble Powerup Lookup
  // ---------------------------------------------------------------------------
  const RUMBLE_POWERUPS = {
    0: null,
    1: "Spikes",
    2: "Plunger",
    3: "Haymaker",
    4: "Boot",
    5: "Magnetizer",
    6: "Grappling Hook",
    7: "Disruptor",
    8: "Freezer",
    9: "Power Hitter",
    10: "Swapper",
    11: "Tornado",
  };

  const STARTS_COLORS = {
    air: "#38bdf8",
    wall: "#818cf8",
    shot: "#34d399",
    dribble: "#fbbf24",
    random: "#fb7185",
    kickoff: "#334155",
  };

  const REWARD_PRESETS = {
    balanced: { goal: 10.0, touch: 1.0, vel_to_ball: 0.2, ball_to_goal: 0.5, face_ball: 0.0 },
    offense: { goal: 15.0, touch: 1.2, vel_to_ball: 0.15, ball_to_goal: 1.1, face_ball: 0.05 },
    sparse: { goal: 20.0, touch: 0.2, vel_to_ball: 0.0, ball_to_goal: 0.1, face_ball: 0.0 },
  };

  // ---------------------------------------------------------------------------
  // Application State
  // ---------------------------------------------------------------------------
  const state = {
    activeTab: "dashboard",
    health: null,
    gpuVramCapMb: 8192,
    runs: [],
    selectedRunId: null,
    metricsHistory: [],
    logs: [],
    checkpoints: [],
    league: { elo_history: [], matchups: [], checkpoints: [] },

    // SSE connections
    runSSE: null,
    arenaSSE: null,
    arenaSourceMode: "live", // "live" | "playback"
    arenaStreamMode: "idle", // "idle" | "preview" | "run" | "live3d"
    arenaLiveRunId: null,
    arenaMode: "soccar",
    arenaCam: "orbital",
    arenaCarIdx: 0,
    arenaBackend: "",
    arenaFrameTimes: [],
    viewer: null,

    // Launch Config State
    config: {
      script: "train",
      mode: "soccar",
      teamPreset: "1",
      archPreset: "mlp",
      optimizer: "muon",
    },

    // Timers
    healthTimer: null,
    estimateTimer: null,
    benchTimer: null,
    charts: {},
  };

  // ---------------------------------------------------------------------------
  // DOM Helpers & Formatting
  // ---------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  function fmtInt(n) {
    if (n === null || n === undefined || !Number.isFinite(Number(n))) return "--";
    return Math.round(Number(n)).toLocaleString("en-US");
  }

  function fmtCompact(n) {
    if (n === null || n === undefined || !Number.isFinite(Number(n))) return "--";
    const v = Number(n);
    const a = Math.abs(v);
    if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
    if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (a >= 1e3) return (v / 1e3).toFixed(1) + "k";
    return Math.round(v).toString();
  }

  function fmtFixed(n, d) {
    if (n === null || n === undefined || !Number.isFinite(Number(n))) return "--";
    return Number(n).toFixed(d);
  }

  function fmtClock(sec) {
    if (sec === null || sec === undefined || !Number.isFinite(Number(sec))) return "0:00";
    const s = Math.max(0, Math.floor(Number(sec)));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m + ":" + (r < 10 ? "0" : "") + r;
  }

  function fmtDate(ts) {
    if (!ts) return "--";
    try {
      const d = typeof ts === "number" ? new Date(ts > 1e12 ? ts : ts * 1000) : new Date(ts);
      if (Number.isNaN(d.getTime())) return String(ts);
      return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    } catch (_) {
      return "--";
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(message, type) {
    const container = $("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = "toast " + (type || "info");
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 3600);
  }

  async function apiFetch(url, options) {
    const opts = Object.assign({ headers: {} }, options || {});
    if (opts.body && typeof opts.body === "object" && !(opts.body instanceof FormData)) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(url, opts);
    if (!resp.ok) {
      let msg = "HTTP " + resp.status;
      try {
        const data = await resp.json();
        if (data && (data.error || data.detail || data.message)) {
          msg = data.error || data.detail || data.message;
        }
      } catch (_) {
        // ignore JSON parse failure on error body
      }
      throw new Error(msg);
    }
    const ct = resp.headers.get("content-type") || "";
    if (ct.includes("application/json")) {
      return resp.json();
    }
    return resp;
  }

  function setConnState(mode, text) {
    const pill = $("conn-pill");
    const label = $("conn-text");
    if (pill) pill.setAttribute("data-state", mode);
    if (label) label.textContent = text;
  }

  // ---------------------------------------------------------------------------
  // Navigation & Tabs
  // ---------------------------------------------------------------------------
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      const isMatch = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("active", isMatch);
      btn.setAttribute("aria-selected", isMatch ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === "tab-" + tabName);
    });

    // Ensure hidden canvases resize crisply once visible
    requestAnimationFrame(() => {
      Object.values(state.charts).forEach((ch) => {
        if (ch && typeof ch.resize === "function") ch.resize();
      });
      if (tabName === "arena" && state.viewer && typeof state.viewer.resize === "function") {
        state.viewer.resize();
      }
      if (tabName === "studio" && global.EclipseStudio && typeof global.EclipseStudio.onTabVisible === "function") {
        global.EclipseStudio.onTabVisible();
      }
    });

    if (tabName === "league" && state.selectedRunId) {
      refreshLeagueAndCheckpoints(state.selectedRunId);
    } else if (tabName === "benchmarks") {
      pollBenchmarkStatus(false);
    }
  }

  function initNavigation() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.getAttribute("data-tab");
        if (tab) switchTab(tab);
      });
    });

    const btnNew = $("btn-dash-new-run");
    if (btnNew) btnNew.addEventListener("click", () => switchTab("launch"));
    const btnArena = $("btn-dash-open-arena");
    if (btnArena) btnArena.addEventListener("click", () => switchTab("arena"));

    // Keyboard shortcuts 1-6 when not typing
    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) {
        return;
      }
      const map = { "1": "dashboard", "2": "launch", "3": "arena", "4": "league", "5": "benchmarks", "6": "studio" };
      if (map[e.key]) {
        switchTab(map[e.key]);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Health & Live GPU Telemetry
  // ---------------------------------------------------------------------------
  function updateGpuUi(gpu) {
    if (!gpu || typeof gpu !== "object") return;
    const name = gpu.name || "CPU / No CUDA GPU";
    const totalMb = Number(gpu.vram_total_mb || 0);
    const usedMb = Number(gpu.vram_used_mb || 0);
    const util = gpu.util_pct !== undefined && gpu.util_pct !== null ? Math.round(Number(gpu.util_pct)) : null;
    const temp = gpu.temp_c !== undefined && gpu.temp_c !== null ? Math.round(Number(gpu.temp_c)) : null;

    if (totalMb > 0) state.gpuVramCapMb = totalMb;

    const pct = totalMb > 0 ? Math.min(100, Math.max(0, (usedMb / totalMb) * 100)) : 0;
    const usedGb = (usedMb / 1024).toFixed(1);
    const totalGb = (totalMb / 1024).toFixed(1);

    if ($("gpu-name")) $("gpu-name").textContent = name;
    if ($("gpu-cuda-badge")) $("gpu-cuda-badge").classList.toggle("hidden", !gpu.cuda);
    const fill = $("gpu-vram-fill");
    if (fill) {
      fill.style.width = pct.toFixed(1) + "%";
      fill.classList.toggle("warn", pct >= 75 && pct < 92);
      fill.classList.toggle("crit", pct >= 92);
    }
    if ($("gpu-vram-text")) {
      $("gpu-vram-text").textContent = totalMb > 0 ? usedGb + " / " + totalGb + " GB" : "N/A";
    }
    if ($("gpu-util")) $("gpu-util").textContent = util !== null ? util + "%" : "--%";
    if ($("gpu-temp")) $("gpu-temp").textContent = temp !== null ? temp + "°C" : "--°C";

    // Also mirror onto Dashboard KPI #6
    if ($("kpi-gpu")) {
      $("kpi-gpu").textContent = totalMb > 0 ? usedGb + " / " + totalGb + "G" : "CPU";
    }
    if ($("kpi-gpu-util-badge")) {
      $("kpi-gpu-util-badge").textContent = util !== null ? util + "% util" : "idle";
    }
    if ($("kpi-gpu-sub")) {
      $("kpi-gpu-sub").textContent =
        "Temp: " + (temp !== null ? temp + "°C" : "--") + " · " + (totalMb > 0 ? Math.round(pct) + "% VRAM" : "No GPU");
    }
  }

  async function pollHealth() {
    try {
      const data = await apiFetch("/api/health");
      state.health = data;
      if (data.version && $("app-version")) {
        $("app-version").textContent = "v" + String(data.version).replace(/^v/, "");
      }
      if (data.gpu) updateGpuUi(data.gpu);

      // Prefill default meshes path once if empty
      const meshesEl = $("cfg-meshes");
      if (meshesEl && !meshesEl.value && data.default_meshes) {
        meshesEl.value = data.default_meshes;
        scheduleEstimate();
      }

      if (state.runSSE && state.runSSE.readyState === 1) {
        setConnState("live", "Live SSE");
      } else {
        setConnState("online", "Connected");
      }
    } catch (_) {
      setConnState("offline", "Offline");
    }
  }

  // ---------------------------------------------------------------------------
  // Charts Initialization
  // ---------------------------------------------------------------------------
  function initCharts() {
    if (!global.EclipseChart) return;

    state.charts.sps = new global.EclipseChart($("chart-sps"), {
      legendEl: $("legend-sps"),
      emptyText: "No SPS telemetry yet — start or select a run",
      leftSuffix: "",
      rightSuffix: "ms",
      series: [
        { key: "sps", label: "SPS", color: "#38bdf8", axis: "left", fill: true, digits: 0 },
        { key: "rollout_ms", label: "Rollout ms", color: "#818cf8", axis: "right", fill: false, suffix: "ms", digits: 1 },
        { key: "update_ms", label: "Update ms", color: "#fbbf24", axis: "right", fill: false, suffix: "ms", digits: 1 },
      ],
    });

    state.charts.reward = new global.EclipseChart($("chart-reward"), {
      legendEl: $("legend-reward"),
      emptyText: "No reward telemetry yet",
      series: [
        { key: "reward", label: "Mean Reward", color: "#34d399", axis: "left", fill: true, digits: 4 },
      ],
    });

    state.charts.entropy = new global.EclipseChart($("chart-entropy"), {
      legendEl: $("legend-entropy"),
      emptyText: "No policy entropy / KL data yet",
      series: [
        { key: "entropy", label: "Entropy", color: "#818cf8", axis: "left", fill: true, digits: 3 },
        { key: "kl", label: "Approx KL", color: "#fb7185", axis: "right", fill: false, digits: 5 },
      ],
    });

    state.charts.critic = new global.EclipseChart($("chart-critic"), {
      legendEl: $("legend-critic"),
      emptyText: "No critic EV / grad norm data yet",
      series: [
        { key: "ev", label: "Critic EV", color: "#34d399", axis: "left", fill: true, digits: 3 },
        { key: "grad_norm", label: "Grad Norm", color: "#fbbf24", axis: "right", fill: false, digits: 3 },
      ],
    });

    state.charts.elo = new global.EclipseChart($("chart-elo"), {
      legendEl: $("legend-elo"),
      emptyText: "No Bradley-Terry league Elo ratings recorded yet",
      series: [
        { key: "elo", label: "Bradley-Terry Elo", color: "#38bdf8", axis: "left", fill: true, digits: 1 },
      ],
    });

    if (global.EclipseRadarChart && $("chart-skill-radar")) {
      state.charts.skillRadar = new global.EclipseRadarChart($("chart-skill-radar"), {
        emptyText: "Select Checkpoint A & B and click Compare",
      });
    }
  }

  function updateLearnerHealthUi(hist) {
    const badge = $("health-status-badge");
    const sigEl = $("diag-signal-share");
    const sigTag = $("diag-signal-tag");
    const sigBar = $("diag-signal-bar");
    const bcritEl = $("diag-b-crit");
    const snrEl = $("diag-grad-snr");
    const wnormEl = $("diag-weight-norm");
    const dormEl = $("diag-dormant");
    const lrKlEl = $("diag-lr-kl");
    const lrKlSub = $("diag-lr-kl-sub");
    const eventsEl = $("diag-tuner-events");

    if (!sigEl) return;

    const resetAll = () => {
      sigEl.textContent = "\u2014";
      if (sigTag) sigTag.textContent = "\u2014";
      if (sigBar) sigBar.style.width = "0%";
      if (bcritEl) bcritEl.textContent = "\u2014";
      if (snrEl) snrEl.textContent = "\u2014";
      if (wnormEl) wnormEl.textContent = "\u2014";
      if (dormEl) dormEl.textContent = "\u2014";
      if (lrKlEl) lrKlEl.textContent = "\u2014";
      if (lrKlSub) lrKlSub.textContent = "Adaptive optimizer state";
      if (badge) {
        badge.textContent = "Awaiting v3.2 Telemetry";
        badge.className = "badge badge-slate";
      }
      if (eventsEl) {
        eventsEl.innerHTML = '<span class="tuner-event-empty">No auto-tuner events recorded yet.</span>';
      }
    };

    if (!Array.isArray(hist) || !hist.length) {
      resetAll();
      return;
    }

    // Find latest valid values across recent records
    const findLatest = (keys) => {
      for (let i = hist.length - 1; i >= Math.max(0, hist.length - 25); i--) {
        const rec = hist[i];
        if (!rec) continue;
        for (let k = 0; k < keys.length; k++) {
          const val = rec[keys[k]];
          if (val !== undefined && val !== null && val !== "" && Number.isFinite(Number(val))) {
            return Number(val);
          }
        }
      }
      return null;
    };

    const sigShare = findLatest(["signal_share_pct"]);
    const bCrit = findLatest(["b_crit", "b_simple"]);
    const gradSnr = findLatest(["grad_snr"]);
    const weightNorm = findLatest(["weight_norm"]);
    let dormantPct = findLatest(["dormant_neurons_pct"]);
    if (dormantPct === null) {
      const df = findLatest(["dormant_frac"]);
      if (df !== null) dormantPct = df <= 1.0 ? df * 100.0 : df;
    }
    const activeLr = findLatest(["lr"]);
    const activeKl = findLatest(["kl", "approx_kl"]);

    // Collect recent auto-tuner events
    const collectedEvents = [];
    for (let i = Math.max(0, hist.length - 60); i < hist.length; i++) {
      const evs = hist[i] && (hist[i].tuner_events || hist[i].auto_tuner_events);
      if (Array.isArray(evs)) {
        evs.forEach((ev) => collectedEvents.push({ step: hist[i].step, ev }));
      }
    }

    const hasAnyV32 =
      sigShare !== null ||
      bCrit !== null ||
      gradSnr !== null ||
      weightNorm !== null ||
      dormantPct !== null ||
      collectedEvents.length > 0;

    if (sigShare !== null) {
      const clamped = Math.max(0, Math.min(100, sigShare));
      sigEl.textContent = clamped.toFixed(1) + "%";
      if (sigBar) sigBar.style.width = clamped.toFixed(1) + "%";
      if (sigTag) sigTag.textContent = clamped >= 35 ? "Strong" : clamped >= 15 ? "Moderate" : "Noisy";
    } else {
      sigEl.textContent = "\u2014";
      if (sigBar) sigBar.style.width = "0%";
      if (sigTag) sigTag.textContent = "n/a";
    }

    if (bcritEl) bcritEl.textContent = bCrit !== null ? fmtCompact(bCrit) : "\u2014";
    if (snrEl) snrEl.textContent = gradSnr !== null ? fmtFixed(gradSnr, 3) : "\u2014";
    if (wnormEl) wnormEl.textContent = weightNorm !== null ? fmtFixed(weightNorm, 2) : "\u2014";
    if (dormEl) dormEl.textContent = dormantPct !== null ? fmtFixed(dormantPct, 1) + "%" : "\u2014";

    if (lrKlEl) {
      const lrStr = activeLr !== null ? activeLr.toExponential(1) : "\u2014";
      const klStr = activeKl !== null ? fmtFixed(activeKl, 4) : "\u2014";
      lrKlEl.textContent = activeLr !== null || activeKl !== null ? lrStr + " / " + klStr : "\u2014";
    }
    if (lrKlSub) {
      lrKlSub.textContent = activeLr !== null ? "LR " + activeLr.toPrecision(3) + " · Approx KL" : "Adaptive optimizer state";
    }

    if (badge) {
      if (!hasAnyV32) {
        badge.textContent = "Legacy Run (No GNS)";
        badge.className = "badge badge-slate";
      } else if (activeKl !== null && activeKl > 0.05) {
        badge.textContent = "High KL Drift";
        badge.className = "badge badge-rose";
      } else if (sigShare !== null && sigShare < 15) {
        badge.textContent = "Low Signal Share";
        badge.className = "badge badge-amber";
      } else if (dormantPct !== null && dormantPct > 25) {
        badge.textContent = "Dormant Units High";
        badge.className = "badge badge-amber";
      } else {
        badge.textContent = "Healthy";
        badge.className = "badge badge-emerald";
      }
    }

    if (eventsEl) {
      if (!collectedEvents.length) {
        eventsEl.innerHTML = '<span class="tuner-event-empty">No auto-tuner events recorded yet.</span>';
      } else {
        const recent = collectedEvents.slice(-8).reverse();
        eventsEl.innerHTML = recent
          .map((item) => {
            const ev = item.ev;
            const text =
              typeof ev === "string"
                ? ev
                : (ev.kind || ev.action || ev.event || "tune") +
                  (ev.reason ? ": " + ev.reason : "") +
                  (ev.lr !== undefined ? " (lr=" + Number(ev.lr).toExponential(1) + ")" : "");
            const stepTag = item.step !== undefined ? fmtCompact(item.step) : "";
            return (
              '<span class="tuner-event-pill">' +
              (stepTag ? '<span class="mono-stat">' + escapeHtml(stepTag) + "</span> " : "") +
              escapeHtml(text) +
              "</span>"
            );
          })
          .join("");
      }
    }
  }

  function updateDashboardFromMetrics() {
    const hist = state.metricsHistory;
    if (!hist.length) {
      $("kpi-sps").textContent = "--";
      $("kpi-sps-sub").textContent = "Peak: --";
      $("kpi-steps").textContent = "--";
      $("kpi-steps-sub").textContent = "Iter --";
      $("kpi-timing").textContent = "-- / --";
      $("kpi-ev").textContent = "--";
      $("kpi-ev-sub").textContent = "Value Loss: --";
      $("kpi-entropy").textContent = "--";
      $("kpi-kl-badge").textContent = "KL --";
      $("kpi-entropy-sub").textContent = "Policy Loss: --";
      if (state.charts.sps) state.charts.sps.setData([]);
      if (state.charts.reward) state.charts.reward.setData([]);
      if (state.charts.entropy) state.charts.entropy.setData([]);
      if (state.charts.critic) state.charts.critic.setData([]);
      updateLearnerHealthUi([]);
      if (global.EclipseGamerMode && typeof global.EclipseGamerMode.updateLiveSps === "function") {
        global.EclipseGamerMode.updateLiveSps(null);
      }
      return;
    }

    const latest = hist[hist.length - 1];
    let peakSps = 0;
    const rewardPartKeys = new Set();

    const spsPts = [];
    const rewPts = [];
    const entPts = [];
    const critPts = [];

    for (let i = 0; i < hist.length; i++) {
      const m = hist[i];
      const step = Number(m.step !== undefined ? m.step : i);
      const sps = Number(m.sps || 0);
      if (sps > peakSps) peakSps = sps;

      spsPts.push({
        x: step,
        sps: m.sps !== undefined ? Number(m.sps) : null,
        rollout_ms: m.rollout_ms !== undefined ? Number(m.rollout_ms) : null,
        update_ms: m.update_ms !== undefined ? Number(m.update_ms) : null,
      });

      const rPt = {
        x: step,
        reward: m.reward !== undefined ? Number(m.reward) : null,
      };
      if (m.reward_parts && typeof m.reward_parts === "object") {
        Object.keys(m.reward_parts).forEach((k) => {
          const val = Number(m.reward_parts[k]);
          if (Number.isFinite(val)) {
            rewardPartKeys.add(k);
            rPt["part_" + k] = val;
          }
        });
      }
      rewPts.push(rPt);

      entPts.push({
        x: step,
        entropy: m.entropy !== undefined ? Number(m.entropy) : null,
        kl: m.kl !== undefined ? Number(m.kl) : null,
      });

      critPts.push({
        x: step,
        ev: m.ev !== undefined ? Number(m.ev) : null,
        grad_norm: m.grad_norm !== undefined ? Number(m.grad_norm) : null,
      });
    }

    // Update KPI cards
    $("kpi-sps").textContent = fmtInt(latest.sps);
    $("kpi-sps-sub").textContent = "Peak: " + fmtInt(peakSps) + " sps";
    $("kpi-steps").textContent = fmtCompact(latest.step);
    $("kpi-steps-sub").textContent = "Point #" + hist.length + (latest.iteration ? " · Iter " + latest.iteration : "");

    const rMs = Number(latest.rollout_ms || 0);
    const uMs = Number(latest.update_ms || 0);
    $("kpi-timing").textContent = fmtFixed(rMs, 1) + " / " + fmtFixed(uMs, 1);
    const sumMs = rMs + uMs;
    const rPct = sumMs > 0 ? (rMs / sumMs) * 100 : 50;
    $("kpi-rollout-bar").style.width = rPct.toFixed(1) + "%";
    $("kpi-update-bar").style.width = (100 - rPct).toFixed(1) + "%";

    $("kpi-ev").textContent = fmtFixed(latest.ev, 3);
    $("kpi-ev-sub").textContent = "Value Loss: " + fmtFixed(latest.value_loss, 4);

    $("kpi-entropy").textContent = fmtFixed(latest.entropy, 3);
    $("kpi-kl-badge").textContent = "KL " + fmtFixed(latest.kl, 4);
    $("kpi-entropy-sub").textContent = "Policy Loss: " + fmtFixed(latest.policy_loss, 4);

    // Update reward chart dynamic series when reward_parts appear
    if (state.charts.reward) {
      const partColors = ["#38bdf8", "#818cf8", "#fbbf24", "#fb7185", "#fb923c", "#c084fc"];
      const desiredSeries = [{ key: "reward", label: "Total", color: "#34d399", axis: "left", fill: true, digits: 4 }];
      Array.from(rewardPartKeys)
        .slice(0, 6)
        .forEach((k, idx) => {
          desiredSeries.push({
            key: "part_" + k,
            label: k,
            color: partColors[idx % partColors.length],
            axis: "left",
            fill: false,
            digits: 4,
          });
        });
      if (state.charts.reward.options.series.length !== desiredSeries.length) {
        state.charts.reward.setSeries(desiredSeries);
      }
      state.charts.reward.setData(rewPts);
    }

    if (state.charts.sps) state.charts.sps.setData(spsPts);
    if (state.charts.entropy) state.charts.entropy.setData(entPts);
    if (state.charts.critic) state.charts.critic.setData(critPts);
    updateLearnerHealthUi(hist);
    if (global.EclipseGamerMode && typeof global.EclipseGamerMode.updateLiveSps === "function") {
      global.EclipseGamerMode.updateLiveSps(latest.sps);
    }
  }

  // ---------------------------------------------------------------------------
  // Runs Management & SSE Telemetry Stream
  // ---------------------------------------------------------------------------
  function renderRunSelector() {
    const sel = $("run-selector");
    if (!sel) return;
    const prev = state.selectedRunId;
    sel.innerHTML = "";

    if (!state.runs.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No training runs found";
      sel.appendChild(opt);
      updateSelectedRunBanner(null);
      return;
    }

    state.runs.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.id;
      const statusTag = r.status === "running" ? "● LIVE" : (r.status || "saved").toUpperCase();
      opt.textContent = (r.name || r.id) + " [" + statusTag + "]";
      sel.appendChild(opt);
    });

    const target = state.runs.find((r) => r.id === prev) ? prev : state.runs[0].id;
    sel.value = target;
    if (target && target !== prev) {
      selectRun(target);
    } else {
      updateSelectedRunBanner(state.runs.find((r) => r.id === target) || null);
    }
    syncArenaLiveRunSelect();
  }

  function syncArenaLiveRunSelect() {
    const liveSel = $("arena-live-run-select");
    if (!liveSel) return;
    const prev = liveSel.value || state.arenaLiveRunId;
    liveSel.innerHTML = "";
    if (!state.runs.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No active runs";
      liveSel.appendChild(opt);
      return;
    }
    // Place running runs first
    const sorted = state.runs.slice().sort((a, b) => {
      const ar = a.status === "running" ? 0 : 1;
      const br = b.status === "running" ? 0 : 1;
      return ar - br;
    });
    sorted.forEach((r) => {
      const opt = document.createElement("option");
      opt.value = r.id;
      const statusTag = r.status === "running" ? "● RUNNING" : (r.status || "saved").toUpperCase();
      opt.textContent = (r.name || r.id) + " [" + statusTag + "]";
      liveSel.appendChild(opt);
    });
    if (prev && sorted.some((r) => r.id === prev)) {
      liveSel.value = prev;
    } else if (state.selectedRunId && sorted.some((r) => r.id === state.selectedRunId)) {
      liveSel.value = state.selectedRunId;
    } else {
      liveSel.value = sorted[0].id;
    }
  }

  function updateSelectedRunBanner(run) {
    const statusBadge = $("dash-run-status");
    const title = $("dash-run-title");
    const meta = $("dash-run-meta");
    const stopBtn = $("btn-stop-run");
    const modeBadge = $("kpi-mode-badge");
    const leagueBadge = $("league-run-badge");

    if (!run) {
      if (statusBadge) {
        statusBadge.textContent = "IDLE";
        statusBadge.className = "badge badge-slate";
      }
      if (title) title.textContent = "No Training Run Selected";
      if (meta) meta.textContent = "Launch a new run in Launch & Config or refresh existing runs.";
      if (stopBtn) stopBtn.classList.add("hidden");
      if (leagueBadge) leagueBadge.textContent = "No run selected";
      return;
    }

    const isRunning = run.status === "running";
    if (statusBadge) {
      statusBadge.textContent = (run.status || "saved").toUpperCase();
      statusBadge.className =
        "badge " + (isRunning ? "badge-emerald" : run.status === "failed" ? "badge-rose" : "badge-slate");
    }
    if (title) title.textContent = run.name || run.id;
    if (meta) {
      const parts = [];
      if (run.mode) parts.push("Mode: " + run.mode);
      if (run.steps) parts.push("Steps: " + fmtCompact(run.steps));
      if (run.sps) parts.push(fmtInt(run.sps) + " SPS");
      if (run.started_at) parts.push("Started: " + fmtDate(run.started_at));
      meta.textContent = parts.length ? parts.join(" · ") : "Run ID: " + run.id;
    }
    if (modeBadge && run.mode) modeBadge.textContent = run.mode;
    if (stopBtn) stopBtn.classList.toggle("hidden", !isRunning);
    if (leagueBadge) leagueBadge.textContent = run.name || run.id;
  }

  async function refreshRuns(silent) {
    try {
      const data = await apiFetch("/api/runs");
      state.runs = Array.isArray(data.runs) ? data.runs : [];
      renderRunSelector();
    } catch (err) {
      if (!silent) showToast("Could not load runs: " + err.message, "warn");
    }
  }

  function closeRunStream() {
    if (state.runSSE) {
      state.runSSE.close();
      state.runSSE = null;
    }
  }

  async function selectRun(runId) {
    state.selectedRunId = runId || null;
    closeRunStream();
    state.metricsHistory = [];
    state.logs = [];
    renderLogs();
    updateDashboardFromMetrics();

    const run = state.runs.find((r) => r.id === runId) || null;
    updateSelectedRunBanner(run);
    if (!runId) return;

    // Fetch initial metrics, logs, checkpoints, league in parallel
    const enc = encodeURIComponent(runId);
    const [metricsRes, logsRes] = await Promise.allSettled([
      apiFetch("/api/runs/" + enc + "/metrics"),
      apiFetch("/api/runs/" + enc + "/logs"),
    ]);

    if (metricsRes.status === "fulfilled" && metricsRes.value) {
      const h = metricsRes.value.history || metricsRes.value.metrics || [];
      state.metricsHistory = Array.isArray(h) ? h : [];
      updateDashboardFromMetrics();
    }

    if (logsRes.status === "fulfilled" && logsRes.value) {
      state.logs = Array.isArray(logsRes.value.lines) ? logsRes.value.lines.slice(-1000) : [];
      renderLogs();
    }

    refreshLeagueAndCheckpoints(runId);
    openRunStream(runId);
  }

  function openRunStream(runId) {
    closeRunStream();
    if (typeof EventSource === "undefined" || !runId) return;

    const url = "/api/runs/" + encodeURIComponent(runId) + "/stream";
    const es = new EventSource(url);
    state.runSSE = es;

    es.onopen = () => {
      setConnState("live", "Live SSE");
    };

    es.onmessage = (evt) => {
      if (!evt.data) return;
      try {
        const msg = JSON.parse(evt.data);
        const type = msg.type;
        const payload = msg.payload !== undefined ? msg.payload : msg;

        if (type === "metrics" && payload) {
          state.metricsHistory.push(payload);
          if (state.metricsHistory.length > 4000) {
            state.metricsHistory = state.metricsHistory.slice(-3000);
          }
          updateDashboardFromMetrics();
        } else if (type === "log" && payload !== undefined) {
          const line = typeof payload === "string" ? payload : payload.line || JSON.stringify(payload);
          state.logs.push(line);
          if (state.logs.length > 2000) state.logs.shift();
          appendLogLine(line);
        } else if (type === "gpu" && payload) {
          updateGpuUi(payload);
        } else if (type === "status" && payload) {
          const r = state.runs.find((x) => x.id === runId);
          if (r && payload.status) {
            r.status = payload.status;
            updateSelectedRunBanner(r);
          }
        }
      } catch (_) {
        // Ignore malformed SSE heartbeats
      }
    };

    es.onerror = () => {
      if (state.health) setConnState("online", "Connected");
    };
  }

  async function stopActiveRun() {
    if (!state.selectedRunId) return;
    const btn = $("btn-stop-run");
    if (btn) btn.disabled = true;
    try {
      await apiFetch("/api/runs/" + encodeURIComponent(state.selectedRunId) + "/stop", { method: "POST" });
      showToast("Stop signal sent to run " + state.selectedRunId, "warn");
      await refreshRuns(true);
    } catch (err) {
      showToast("Failed to stop run: " + err.message, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------
  // Live Hyperparameter Tuning
  // ---------------------------------------------------------------------------
  function bindSliderPair(rangeId, numId, toNum, toRange) {
    const r = $(rangeId);
    const n = $(numId);
    if (!r || !n) return;
    r.addEventListener("input", () => {
      const val = toNum ? toNum(parseFloat(r.value)) : parseFloat(r.value);
      n.value = val;
    });
    n.addEventListener("input", () => {
      const val = parseFloat(n.value);
      if (Number.isFinite(val)) {
        r.value = toRange ? toRange(val) : val;
      }
    });
  }

  function initLiveTuning() {
    // Log-scale LR slider: 10^val
    bindSliderPair(
      "tune-lr-range",
      "tune-lr-num",
      (exp) => Number(Math.pow(10, exp).toPrecision(3)),
      (lr) => (lr > 0 ? Math.log10(lr) : -4)
    );
    bindSliderPair("tune-ent-range", "tune-ent-num");
    bindSliderPair("tune-target-ent-range", "tune-target-ent-num");
    bindSliderPair("tune-w-goal-range", "tune-w-goal-num");
    bindSliderPair("tune-w-touch-range", "tune-w-touch-num");
    bindSliderPair("tune-w-vel-range", "tune-w-vel-num");
    bindSliderPair("tune-w-btg-range", "tune-w-btg-num");
    bindSliderPair("tune-w-face-range", "tune-w-face-num");

    const teCheck = $("tune-target-ent-enable");
    if (teCheck) {
      teCheck.addEventListener("change", () => {
        const on = teCheck.checked;
        $("tune-target-ent-num").disabled = !on;
        $("tune-target-ent-range").disabled = !on;
      });
    }

    document.querySelectorAll("[data-reward-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = REWARD_PRESETS[btn.getAttribute("data-reward-preset")];
        if (!p) return;
        const setPair = (rid, nid, v) => {
          if ($(rid)) $(rid).value = v;
          if ($(nid)) $(nid).value = v;
        };
        setPair("tune-w-goal-range", "tune-w-goal-num", p.goal);
        setPair("tune-w-touch-range", "tune-w-touch-num", p.touch);
        setPair("tune-w-vel-range", "tune-w-vel-num", p.vel_to_ball);
        setPair("tune-w-btg-range", "tune-w-btg-num", p.ball_to_goal);
        setPair("tune-w-face-range", "tune-w-face-num", p.face_ball);
        showToast("Loaded '" + btn.textContent + "' reward weights (click Apply Live to send)", "info");
      });
    });

    const applyBtn = $("btn-apply-tune");
    if (applyBtn) {
      applyBtn.addEventListener("click", applyLiveTuning);
    }
  }

  async function applyLiveTuning() {
    if (!state.selectedRunId) {
      showToast("Select or start a training run first to apply live tuning.", "warn");
      return;
    }

    const payload = {
      lr: parseFloat($("tune-lr-num").value),
      ent_coef: parseFloat($("tune-ent-num").value),
      reward_weights: {
        goal: parseFloat($("tune-w-goal-num").value),
        touch: parseFloat($("tune-w-touch-num").value),
        vel_to_ball: parseFloat($("tune-w-vel-num").value),
        ball_to_goal: parseFloat($("tune-w-btg-num").value),
        face_ball: parseFloat($("tune-w-face-num").value),
      },
    };
    if ($("tune-target-ent-enable").checked) {
      payload.target_entropy = parseFloat($("tune-target-ent-num").value);
    }

    const btn = $("btn-apply-tune");
    btn.disabled = true;
    try {
      await apiFetch("/api/runs/" + encodeURIComponent(state.selectedRunId) + "/tune", {
        method: "POST",
        body: payload,
      });
      const now = new Date().toLocaleTimeString();
      $("tune-last-applied").textContent = "Applied live at " + now;
      $("tune-status-badge").textContent = "Synced";
      showToast("Live tuning applied to " + state.selectedRunId + "!", "success");
    } catch (err) {
      showToast("Live tune failed: " + err.message, "error");
    } finally {
      btn.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------
  // Launch & Config Builder + Live /api/estimate Gauge
  // ---------------------------------------------------------------------------
  function collectLaunchConfig() {
    const teamPreset = state.config.teamPreset;
    let teamSize = 1;
    let nBlue = 1;
    let nCars = 2;
    if (teamPreset === "custom") {
      nBlue = Math.max(1, parseInt($("cfg-n-blue").value, 10) || 1);
      nCars = Math.max(nBlue + 1, parseInt($("cfg-n-cars").value, 10) || nBlue * 2);
      teamSize = nBlue;
    } else {
      teamSize = parseInt(teamPreset, 10) || 1;
      nBlue = teamSize;
      nCars = teamSize * 2;
    }

    const arch = state.config.archPreset;
    const residual = arch === "res-swiglu";
    const attentionDim = arch === "attention" ? 128 : 0;
    const recurrent = arch === "gru";

    const starts = {
      air: (parseInt($("start-air").value, 10) || 0) / 100,
      wall: (parseInt($("start-wall").value, 10) || 0) / 100,
      shot: (parseInt($("start-shot").value, 10) || 0) / 100,
      dribble: (parseInt($("start-dribble").value, 10) || 0) / 100,
      random: (parseInt($("start-random").value, 10) || 0) / 100,
    };

    const mutators = {
      gravity: parseFloat($("mut-gravity").value) || 1.0,
      ball_size: parseFloat($("mut-ball-size").value) || 1.0,
      bounciness: parseFloat($("mut-bounciness").value) || 1.0,
      infinite_boost: Boolean($("mut-inf-boost").checked),
      demo_mode: $("mut-demo-mode").value || "default",
    };

    const arenaPath = ($("cfg-arena") ? $("cfg-arena").value : "").trim();
    const matchLengthRaw = $("cfg-match-length") ? parseFloat($("cfg-match-length").value) : 0;
    const matchLength = Number.isFinite(matchLengthRaw) && matchLengthRaw > 0 ? matchLengthRaw : 0;
    const modeObs = Boolean($("cfg-mode-obs") && $("cfg-mode-obs").checked);
    const bcAnchor = ($("cfg-bc-anchor") ? $("cfg-bc-anchor").value : "").trim();
    const bcKlRaw = $("cfg-bc-kl-coef") ? parseFloat($("cfg-bc-kl-coef").value) : 0;
    const bcKlCoef = bcAnchor && Number.isFinite(bcKlRaw) && bcKlRaw > 0 ? bcKlRaw : null;
    const starterPreset = $("cfg-starter-preset") ? $("cfg-starter-preset").value : "balanced";
    const rewardRecipe = ($("cfg-reward-recipe") ? $("cfg-reward-recipe").value : "").trim();
    const stateRecipe = ($("cfg-state-recipe") ? $("cfg-state-recipe").value : "").trim();

    return {
      script: state.config.script || "train",
      starter_preset: starterPreset,
      mode: state.config.mode,
      arena: arenaPath,
      match_length: matchLength,
      mode_obs: modeObs,
      bc_anchor: bcAnchor,
      bc_kl_coef: bcKlCoef,
      reward_recipe: rewardRecipe,
      state_recipe: stateRecipe,
      team_size: teamSize,
      n_blue: nBlue,
      n_cars: nCars,
      sims: parseInt($("cfg-sims").value, 10) || 2048,
      batch_size: parseInt($("cfg-batch").value, 10) || 100000,
      minibatch_size: parseInt($("cfg-minibatch").value, 10) || 12500,
      iterations: parseInt($("cfg-iterations").value, 10) || 5000,
      hidden: parseInt($("cfg-hidden").value, 10) || 512,
      shared_layers: parseInt($("cfg-shared-layers").value, 10) || 0,
      activation: $("cfg-activation").value || "silu",
      norm: $("cfg-norm").value || "rmsnorm",
      residual: residual,
      attention_dim: attentionDim,
      recurrent: recurrent,
      optimizer: state.config.optimizer,
      fp8: Boolean($("cfg-fp8").checked),
      play_ahead: Boolean($("cfg-play-ahead").checked),
      mask_actions: Boolean($("cfg-mask-actions").checked),
      ema: $("cfg-ema").checked ? 0.995 : 0.0,
      mutators: mutators,
      starts: starts,
      meshes_path: ($("cfg-meshes").value || "").trim(),
    };
  }

  function updateStartsBar() {
    const keys = ["air", "wall", "shot", "dribble", "random"];
    let sum = 0;
    const vals = {};
    keys.forEach((k) => {
      const v = parseInt($("start-" + k).value, 10) || 0;
      vals[k] = v;
      sum += v;
      const lbl = $("start-" + k + "-val");
      if (lbl) lbl.textContent = v + "%";
    });

    const kickoff = Math.max(0, 100 - sum);
    const badge = $("starts-kickoff-badge");
    if (badge) {
      badge.textContent = sum > 100 ? "Total > 100% (" + sum + "%)" : "Kickoffs: " + kickoff + "%";
      badge.className = "badge " + (sum > 100 ? "badge-rose" : "badge-cyan");
    }

    const bar = $("starts-visual-bar");
    if (!bar) return;
    const norm = Math.max(100, sum);
    bar.innerHTML = "";
    keys.forEach((k) => {
      if (vals[k] <= 0) return;
      const seg = document.createElement("div");
      seg.className = "starts-seg";
      seg.style.width = ((vals[k] / norm) * 100).toFixed(2) + "%";
      seg.style.background = STARTS_COLORS[k];
      seg.title = k + ": " + vals[k] + "%";
      bar.appendChild(seg);
    });
    if (kickoff > 0) {
      const kSeg = document.createElement("div");
      kSeg.className = "starts-seg";
      kSeg.style.width = ((kickoff / norm) * 100).toFixed(2) + "%";
      kSeg.style.background = STARTS_COLORS.kickoff;
      kSeg.title = "kickoff: " + kickoff + "%";
      bar.appendChild(kSeg);
    }
  }

  function updateMutatorBadge() {
    const g = parseFloat($("mut-gravity").value) || 1.0;
    const b = parseFloat($("mut-ball-size").value) || 1.0;
    const r = parseFloat($("mut-bounciness").value) || 1.0;
    const inf = $("mut-inf-boost").checked;
    const demo = $("mut-demo-mode").value;

    $("mut-gravity-val").textContent = g.toFixed(2) + "x";
    $("mut-ball-size-val").textContent = b.toFixed(2) + "x";
    $("mut-bounciness-val").textContent = r.toFixed(2) + "x";

    const isModified = Math.abs(g - 1) > 0.01 || Math.abs(b - 1) > 0.01 || Math.abs(r - 1) > 0.01 || inf || demo !== "default";
    const badge = $("mutators-badge");
    if (badge) {
      badge.textContent = isModified ? "Custom" : "Default";
      badge.className = "badge " + (isModified ? "badge-amber" : "badge-slate");
    }
  }

  function applyEstimateUi(est) {
    const totalMb = Number(est.vram_total_mb || 0);
    const simMb = Number(est.vram_sim_mb || 0);
    const modMb = Number(est.vram_model_mb || 0);
    const capMb = Math.max(1024, state.gpuVramCapMb || 8192);
    const ratio = Math.min(1, Math.max(0, totalMb / capMb));

    const arc = $("vram-gauge-arc");
    const arcLen = 270.18;
    if (arc) {
      arc.style.strokeDashoffset = (arcLen * (1 - ratio)).toFixed(2);
      arc.classList.toggle("warn", ratio >= 0.72 && ratio < 0.92);
      arc.classList.toggle("crit", ratio >= 0.92);
    }

    $("est-vram-total").textContent = Math.round(totalMb).toLocaleString("en-US") + " MB";
    $("est-vram-cap").textContent = "of " + Math.round(capMb).toLocaleString("en-US") + " MB GPU VRAM";
    $("est-params").textContent = fmtCompact(est.params);
    $("est-vram-sim").textContent = Math.round(simMb) + " MB";
    $("est-vram-model").textContent = Math.round(modMb) + " MB";

    if (est.cli_command) {
      $("est-cli").textContent = est.cli_command;
    }

    const warnBox = $("est-warnings");
    const warnings = Array.isArray(est.warnings) ? est.warnings : [];
    if (warnings.length) {
      warnBox.classList.remove("hidden");
      warnBox.innerHTML = warnings.map((w) => "<div>⚠ " + escapeHtml(w) + "</div>").join("");
    } else {
      warnBox.classList.add("hidden");
      warnBox.innerHTML = "";
    }
    $("est-status-pill").textContent = "Synced";
    $("est-status-pill").className = "badge badge-emerald";
  }

  function localFallbackEstimate(cfg) {
    const h = cfg.hidden || 512;
    const layers = cfg.shared_layers > 0 ? 5 - cfg.shared_layers : 6;
    const params = Math.round(h * h * layers * (cfg.activation === "swiglu" ? 1.5 : 1.0) + h * 260);
    const vramSim = (cfg.sims * cfg.n_cars * 0.018);
    const vramMod = (params * (cfg.fp8 ? 8 : 16)) / (1024 * 1024) + (cfg.batch_size * 0.0022);
    const startsList = Object.entries(cfg.starts)
      .filter(([, v]) => v > 0)
      .map(([k, v]) => k + "=" + v.toFixed(2))
      .join(",");
    const entry = cfg.script === "starter_bot" ? "python examples/starter_bot.py" : "python examples/train.py";
    const cli = [
      entry,
      "--meshes " + (cfg.meshes_path || "<meshes_dir>"),
      cfg.script === "starter_bot" && cfg.starter_preset && cfg.starter_preset !== "balanced" ? "--preset " + cfg.starter_preset : "",
      cfg.mode !== "soccar" ? "--mode " + cfg.mode : "",
      cfg.arena ? "--arena " + cfg.arena : "",
      cfg.match_length > 0 ? "--match-length " + cfg.match_length : "",
      cfg.mode_obs ? "--mode-obs" : "",
      cfg.bc_anchor ? "--bc-anchor " + cfg.bc_anchor : "",
      cfg.bc_anchor && cfg.bc_kl_coef > 0 ? "--bc-kl-coef " + cfg.bc_kl_coef : "",
      cfg.reward_recipe ? "--reward-recipe " + cfg.reward_recipe : "",
      cfg.state_recipe ? "--state-recipe " + cfg.state_recipe : "",
      "--modes " + cfg.team_size,
      "--sims " + cfg.sims,
      "--batch " + cfg.batch_size,
      "--minibatch " + cfg.minibatch_size,
      cfg.script !== "starter_bot" ? "--activation " + cfg.activation : "",
      cfg.script !== "starter_bot" ? "--norm " + cfg.norm : "",
      cfg.script !== "starter_bot" ? "--optimizer " + cfg.optimizer : "",
      cfg.script !== "starter_bot" && cfg.residual ? "--residual" : "",
      cfg.script !== "starter_bot" && cfg.attention_dim > 0 ? "--attention-dim " + cfg.attention_dim : "",
      cfg.script !== "starter_bot" && cfg.fp8 ? "--fp8" : "",
      cfg.script !== "starter_bot" && cfg.play_ahead ? "--play-ahead" : "",
      cfg.script !== "starter_bot" && cfg.mask_actions ? "--mask-actions" : "",
      cfg.script !== "starter_bot" && cfg.ema > 0 ? "--ema " + cfg.ema : "",
      startsList ? "--starts " + startsList : "",
    ]
      .filter(Boolean)
      .join(" ");
    return {
      params,
      vram_sim_mb: vramSim,
      vram_model_mb: vramMod,
      vram_total_mb: vramSim + vramMod,
      cli_command: cli,
      warnings: ["Offline estimate (server unreachable)"],
    };
  }

  function scheduleEstimate() {
    if ($("est-status-pill")) {
      $("est-status-pill").textContent = "Estimating...";
      $("est-status-pill").className = "badge badge-amber";
    }
    clearTimeout(state.estimateTimer);
    state.estimateTimer = setTimeout(async () => {
      const cfg = collectLaunchConfig();
      try {
        const res = await apiFetch("/api/estimate", { method: "POST", body: cfg });
        applyEstimateUi(res);
      } catch (_) {
        applyEstimateUi(localFallbackEstimate(cfg));
      }
    }, 180);
  }

  function updateV31LaunchIndicators() {
    const isCustom = state.config.mode === "custom";
    const arenaField = $("cfg-arena-field");
    const reqBadge = $("cfg-arena-req-badge");
    if (arenaField) arenaField.classList.toggle("highlight-custom", isCustom);
    if (reqBadge) {
      reqBadge.classList.toggle("hidden", !isCustom);
      reqBadge.className = "badge " + (isCustom ? "badge-cyan" : "badge-slate") + (isCustom ? "" : " hidden");
    }

    const bcPath = ($("cfg-bc-anchor") ? $("cfg-bc-anchor").value : "").trim();
    const bcBadge = $("bc-anchor-badge");
    if (bcBadge) {
      bcBadge.textContent = bcPath ? "Active" : "Disabled";
      bcBadge.className = "badge " + (bcPath ? "badge-emerald" : "badge-slate");
    }

    const rewRec = ($("cfg-reward-recipe") ? $("cfg-reward-recipe").value : "").trim();
    const stRec = ($("cfg-state-recipe") ? $("cfg-state-recipe").value : "").trim();
    const recBadge = $("studio-recipes-badge");
    if (recBadge) {
      const count = (rewRec ? 1 : 0) + (stRec ? 1 : 0);
      recBadge.textContent = count === 2 ? "Reward + State" : rewRec ? "Custom Reward" : stRec ? "Custom State" : "Default";
      recBadge.className = "badge " + (count > 0 ? "badge-cyan" : "badge-slate");
    }
  }

  function initLaunchConfig() {
    // Training script selector (train.py vs starter_bot.py)
    document.querySelectorAll("#cfg-script-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#cfg-script-pills .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const script = btn.getAttribute("data-script") || "train";
        state.config.script = script;
        const presetWrap = $("cfg-starter-preset-wrap");
        if (presetWrap) presetWrap.classList.toggle("hidden", script !== "starter_bot");
        scheduleEstimate();
      });
    });

    // Mode pills
    document.querySelectorAll("#cfg-mode-pills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#cfg-mode-pills .pill-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.config.mode = btn.getAttribute("data-mode") || "soccar";
        updateV31LaunchIndicators();
        scheduleEstimate();
      });
    });

    // Team size pills
    document.querySelectorAll("#cfg-team-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#cfg-team-pills .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const val = btn.getAttribute("data-team") || "1";
        state.config.teamPreset = val;
        $("cfg-custom-team-wrap").classList.toggle("hidden", val !== "custom");
        scheduleEstimate();
      });
    });

    // Architecture preset pills
    document.querySelectorAll("#cfg-arch-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#cfg-arch-pills .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const arch = btn.getAttribute("data-arch") || "mlp";
        state.config.archPreset = arch;
        if (arch === "res-swiglu") {
          $("cfg-activation").value = "swiglu";
          $("cfg-norm").value = "rmsnorm";
        } else if (arch === "mlp") {
          $("cfg-activation").value = "silu";
        } else if (arch === "attention") {
          $("cfg-norm").value = "layernorm";
        }
        scheduleEstimate();
      });
    });

    // Optimizer pills
    document.querySelectorAll("#cfg-opt-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#cfg-opt-pills .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.config.optimizer = btn.getAttribute("data-opt") || "muon";
        scheduleEstimate();
      });
    });

    // All numeric / select / checkbox config controls trigger debounced estimate
    [
      "cfg-meshes", "cfg-arena", "cfg-match-length", "cfg-mode-obs",
      "cfg-starter-preset", "cfg-bc-anchor", "cfg-bc-kl-coef",
      "cfg-reward-recipe", "cfg-state-recipe",
      "cfg-n-blue", "cfg-n-cars", "cfg-sims", "cfg-batch",
      "cfg-minibatch", "cfg-iterations", "cfg-hidden", "cfg-shared-layers",
      "cfg-activation", "cfg-norm", "cfg-fp8", "cfg-play-ahead",
      "cfg-mask-actions", "cfg-ema",
    ].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("input", () => {
          updateV31LaunchIndicators();
          scheduleEstimate();
        });
        el.addEventListener("change", () => {
          updateV31LaunchIndicators();
          scheduleEstimate();
        });
      }
    });

    // Mutators
    ["mut-gravity", "mut-ball-size", "mut-bounciness", "mut-inf-boost", "mut-demo-mode"].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("input", () => {
          updateMutatorBadge();
          scheduleEstimate();
        });
        el.addEventListener("change", () => {
          updateMutatorBadge();
          scheduleEstimate();
        });
      }
    });

    // Start situation sliders
    ["start-air", "start-wall", "start-shot", "start-dribble", "start-random"].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("input", () => {
          updateStartsBar();
          scheduleEstimate();
        });
      }
    });

    // Copy CLI command
    const copyBtn = $("btn-copy-cli");
    if (copyBtn) {
      copyBtn.addEventListener("click", async () => {
        const text = $("est-cli").textContent || "";
        try {
          await navigator.clipboard.writeText(text);
          copyBtn.textContent = "Copied!";
          setTimeout(() => (copyBtn.textContent = "Copy"), 1500);
          showToast("CLI command copied to clipboard", "success");
        } catch (_) {
          showToast("Copy unavailable in this browser context", "warn");
        }
      });
    }

    // Start Training button
    const startBtn = $("btn-start-training");
    if (startBtn) {
      startBtn.addEventListener("click", startTrainingRun);
    }

    // Quick "Open in Studio" buttons from Launch tab
    const openRewStudio = $("btn-open-reward-studio");
    if (openRewStudio) {
      openRewStudio.addEventListener("click", () => {
        switchTab("studio");
        if (global.EclipseStudio && typeof global.EclipseStudio.switchSubTab === "function") {
          global.EclipseStudio.switchSubTab("reward");
        }
      });
    }
    const openStateStudio = $("btn-open-state-studio");
    if (openStateStudio) {
      openStateStudio.addEventListener("click", () => {
        switchTab("studio");
        if (global.EclipseStudio && typeof global.EclipseStudio.switchSubTab === "function") {
          global.EclipseStudio.switchSubTab("state");
        }
      });
    }

    updateMutatorBadge();
    updateStartsBar();
    updateV31LaunchIndicators();
  }

  async function startTrainingRun() {
    const cfg = collectLaunchConfig();
    const runName = ($("cfg-name").value || "eclipse-v3-run").trim();
    const btn = $("btn-start-training");
    btn.disabled = true;
    try {
      const res = await apiFetch("/api/runs/start", {
        method: "POST",
        body: {
          name: runName,
          config: cfg,
          meshes_path: cfg.meshes_path,
        },
      });
      showToast("Started training run: " + (res.id || runName), "success");
      await refreshRuns(true);
      if (res.id) {
        const sel = $("run-selector");
        if (sel) sel.value = res.id;
        await selectRun(res.id);
      }
      switchTab("dashboard");
    } catch (err) {
      showToast("Failed to start training: " + err.message, "error");
    } finally {
      btn.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------
  // 3D Arena Viewer & Telemetry HUD
  // ---------------------------------------------------------------------------
  function initArenaViewer() {
    const canvas = $("arena-canvas");
    const fallback = $("arena-fallback");

    if (canvas && typeof global.EclipseArenaViewer === "function") {
      try {
        state.viewer = new global.EclipseArenaViewer(canvas, { cameraMode: state.arenaCam });
        if (typeof state.viewer.setMode === "function") {
          state.viewer.setMode(state.arenaMode);
        }
        if (fallback) fallback.classList.add("hidden");
      } catch (err) {
        console.warn("EclipseArenaViewer init failed:", err);
        if (fallback) fallback.classList.remove("hidden");
      }
    } else if (fallback) {
      fallback.classList.remove("hidden");
    }

    // Source Mode Switch: Live Training vs Checkpoint Playback
    document.querySelectorAll("#arena-source-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const srcMode = btn.getAttribute("data-arena-source") || "live";
        setArenaSourceMode(srcMode);
      });
    });

    const btnLiveConnect = $("btn-live3d-connect");
    if (btnLiveConnect) {
      btnLiveConnect.addEventListener("click", () => {
        const liveSel = $("arena-live-run-select");
        const targetRun = (liveSel && liveSel.value) || state.selectedRunId;
        connectLive3d(targetRun);
      });
    }
    const btnLiveDisconnect = $("btn-live3d-disconnect");
    if (btnLiveDisconnect) {
      btnLiveDisconnect.addEventListener("click", () => {
        disconnectLive3d(true);
      });
    }
    const liveRunSel = $("arena-live-run-select");
    if (liveRunSel) {
      liveRunSel.addEventListener("change", () => {
        if (state.arenaStreamMode === "live3d" && liveRunSel.value) {
          connectLive3d(liveRunSel.value);
        }
      });
    }

    // Mode pills
    document.querySelectorAll("#arena-mode-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#arena-mode-pills .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.arenaMode = btn.getAttribute("data-arena-mode") || "soccar";
        if (state.viewer && typeof state.viewer.setMode === "function") {
          state.viewer.setMode(state.arenaMode);
        }
        $("hud-mode-tag").textContent = state.arenaMode.toUpperCase();
        updateModeHudVisibility(state.arenaMode);
        if (state.arenaStreamMode === "preview") {
          startArenaPreview();
        }
      });
    });

    // Camera mode pills
    document.querySelectorAll("#arena-cam-pills .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#arena-cam-pills .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.arenaCam = btn.getAttribute("data-cam") || "orbital";
        $("arena-car-select").classList.toggle("hidden", state.arenaCam !== "follow");
        if (state.viewer && typeof state.viewer.setCameraMode === "function") {
          state.viewer.setCameraMode(state.arenaCam, state.arenaCarIdx);
        }
      });
    });

    const carSel = $("arena-car-select");
    if (carSel) {
      carSel.addEventListener("change", () => {
        state.arenaCarIdx = parseInt(carSel.value, 10) || 0;
        if (state.viewer && typeof state.viewer.setCameraMode === "function") {
          state.viewer.setCameraMode(state.arenaCam, state.arenaCarIdx);
        }
      });
    }

    $("btn-preview-start").addEventListener("click", startArenaPreview);
    $("btn-preview-stop").addEventListener("click", stopArenaPreview);
    $("btn-arena-attach").addEventListener("click", attachArenaToRun);

    setArenaSourceMode("live");

    window.addEventListener("resize", () => {
      if (state.viewer && typeof state.viewer.resize === "function") {
        state.viewer.resize();
      }
    });
  }

  function setArenaSourceMode(srcMode) {
    const mode = srcMode === "playback" ? "playback" : "live";
    state.arenaSourceMode = mode;
    document.querySelectorAll("#arena-source-pills .seg-btn").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-arena-source") === mode);
    });
    const liveCtrl = $("arena-live-controls");
    const pbCtrl = $("arena-playback-controls");
    if (liveCtrl) liveCtrl.classList.toggle("hidden", mode !== "live");
    if (pbCtrl) pbCtrl.classList.toggle("hidden", mode !== "playback");

    if (mode === "live") {
      if (state.arenaStreamMode === "preview") {
        stopArenaPreview();
      }
      syncArenaLiveRunSelect();
    } else {
      if (state.arenaStreamMode === "live3d") {
        disconnectLive3d(false);
      }
    }
  }

  function setLive3dBadge(text, badgeClass) {
    const b = $("live3d-badge");
    if (!b) return;
    b.textContent = text;
    b.className = "badge " + (badgeClass || "badge-slate");
  }

  function connectLive3d(runId) {
    if (!runId) {
      showToast("Select or start a training run to watch Live Training 3D.", "warn");
      return;
    }
    closeArenaStream();
    state.arenaLiveRunId = runId;
    const url = "/api/runs/" + encodeURIComponent(runId) + "/live3d";
    setLive3dBadge("Waiting", "badge-amber");
    if ($("btn-live3d-disconnect")) $("btn-live3d-disconnect").classList.remove("hidden");
    if ($("hud-live-badge")) $("hud-live-badge").classList.remove("hidden");
    openArenaSSE(url, "live3d", "Live: " + runId);
    showToast("Connected to Live Arena 0 stream for " + runId, "success");
  }

  function disconnectLive3d(notify) {
    closeArenaStream();
    state.arenaLiveRunId = null;
    if (state.viewer && typeof state.viewer.resetToAttract === "function") {
      state.viewer.resetToAttract();
    }
    if (notify) {
      showToast("Disconnected from Live Training 3D stream", "info");
    }
  }

  function updateModeHudVisibility(mode) {
    $("hud-dropshot").classList.toggle("hidden", mode !== "dropshot");
    $("hud-heatseeker").classList.toggle("hidden", mode !== "heatseeker");
  }

  function closeArenaStream() {
    if (state.arenaSSE) {
      state.arenaSSE.close();
      state.arenaSSE = null;
    }
    state.arenaFrameTimes = [];
    state.arenaStreamMode = "idle";
    $("btn-preview-stop").classList.add("hidden");
    if ($("btn-live3d-disconnect")) $("btn-live3d-disconnect").classList.add("hidden");
    if ($("hud-live-badge")) $("hud-live-badge").classList.add("hidden");
    if ($("hud-overtime-badge")) $("hud-overtime-badge").classList.add("hidden");
    setLive3dBadge("Offline", "badge-slate");
    $("arena-live-indicator").classList.add("hidden");
    $("hud-stream-source").textContent = "Idle (Attract)";
    $("hud-stream-hz").textContent = "0 Hz";
    $("hud-stream-dot").style.background = "#64748b";
  }

  async function startArenaPreview() {
    closeArenaStream();
    const teamSize = parseInt($("arena-team-size").value, 10) || 2;
    const cfg = collectLaunchConfig();
    try {
      const res = await apiFetch("/api/preview/start", {
        method: "POST",
        body: {
          mode: state.arenaMode,
          team_size: teamSize,
          mutators: cfg.mutators,
          meshes_path: cfg.meshes_path,
        },
      });
      state.arenaBackend = res.backend || "live";
      openArenaSSE("/api/preview/stream", "preview", "Preview (" + state.arenaBackend.toUpperCase() + ")");
      $("btn-preview-stop").classList.remove("hidden");
      showToast("Live 3D preview started (" + state.arenaMode + ")", "success");
    } catch (err) {
      showToast("Failed to start preview: " + err.message, "error");
    }
  }

  async function stopArenaPreview() {
    closeArenaStream();
    try {
      await apiFetch("/api/preview/stop", { method: "POST" });
      showToast("3D preview stopped", "info");
    } catch (_) {
      // ignore if already stopped
    }
  }

  function attachArenaToRun() {
    if (!state.selectedRunId) {
      showToast("Select an active training run first.", "warn");
      return;
    }
    closeArenaStream();
    const url = "/api/runs/" + encodeURIComponent(state.selectedRunId) + "/arena_stream";
    openArenaSSE(url, "run", "Run: " + state.selectedRunId);
    showToast("Attached 3D Arena to run " + state.selectedRunId, "success");
  }

  function openArenaSSE(url, mode, label) {
    if (typeof EventSource === "undefined") return;
    state.arenaStreamMode = mode;
    const es = new EventSource(url);
    state.arenaSSE = es;

    $("hud-stream-source").textContent = label;
    $("hud-stream-dot").style.background = "#34d399";
    $("arena-live-indicator").classList.remove("hidden");

    es.onmessage = (evt) => {
      if (!evt.data) return;
      try {
        const frame = JSON.parse(evt.data);
        if (state.arenaStreamMode === "live3d") {
          setLive3dBadge("Live", "badge-emerald");
        }
        ingestArenaFrame(frame);
      } catch (_) {
        // ignore heartbeat comments
      }
    };

    es.onerror = () => {
      $("hud-stream-dot").style.background = "#fbbf24";
      if (state.arenaStreamMode === "live3d") {
        const run = state.runs.find((r) => r.id === state.arenaLiveRunId);
        if (run && (run.status === "stopped" || run.status === "completed" || run.status === "failed")) {
          es.close();
          state.arenaSSE = null;
          setLive3dBadge(run.status.toUpperCase(), "badge-slate");
        } else {
          setLive3dBadge("Reconnecting", "badge-amber");
        }
      }
    };
  }

  function ingestArenaFrame(frame) {
    if (!frame || typeof frame !== "object") return;

    // Push into 3D viewer
    if (state.viewer && typeof state.viewer.pushFrame === "function") {
      if (frame.mode && frame.mode !== state.arenaMode && typeof state.viewer.setMode === "function") {
        state.arenaMode = frame.mode;
        state.viewer.setMode(frame.mode);
      }
      state.viewer.pushFrame(frame);
    }

    // Track incoming SSE Hz
    const now = performance.now();
    state.arenaFrameTimes.push(now);
    while (state.arenaFrameTimes.length && now - state.arenaFrameTimes[0] > 1500) {
      state.arenaFrameTimes.shift();
    }
    const hz = Math.round((state.arenaFrameTimes.length / 1.5));
    $("hud-stream-hz").textContent = hz + " Hz";

    // Step counter (v3.1 live3d frames)
    if (frame.step !== undefined && frame.step !== null) {
      const stepLabel = "Step " + fmtInt(frame.step);
      if ($("live3d-step-pill")) $("live3d-step-pill").textContent = stepLabel;
      if ($("hud-live-step")) $("hud-live-step").textContent = stepLabel;
    }

    // Update HUD scoreboard (supports both [b,o] and blue_score/orange_score)
    const blueScore = frame.blue_score !== undefined ? frame.blue_score : (Array.isArray(frame.score) ? frame.score[0] : 0);
    const orangeScore = frame.orange_score !== undefined ? frame.orange_score : (Array.isArray(frame.score) ? frame.score[1] : 0);
    $("hud-score-blue").textContent = blueScore !== undefined ? blueScore : 0;
    $("hud-score-orange").textContent = orangeScore !== undefined ? orangeScore : 0;

    // Clock: prefer match time_remaining when present, else simulation time t
    const clockSec = (frame.time_remaining !== undefined && frame.time_remaining !== null && Number.isFinite(Number(frame.time_remaining)))
      ? Number(frame.time_remaining)
      : frame.t;
    $("hud-clock").textContent = fmtClock(clockSec);
    if ($("hud-overtime-badge")) {
      $("hud-overtime-badge").classList.toggle("hidden", !frame.is_overtime);
    }

    const modeStr = (frame.mode || state.arenaMode || "soccar").toLowerCase();
    $("hud-mode-tag").textContent = modeStr.toUpperCase();
    updateModeHudVisibility(modeStr);

    // Dropshot tile damage HUD
    if (modeStr === "dropshot") {
      const tiles = Array.isArray(frame.dropshot_tiles) ? frame.dropshot_tiles : (Array.isArray(frame.tiles) ? frame.tiles : []);
      const half = Math.floor(tiles.length / 2);
      let bDmg = 0, bPit = 0, oDmg = 0, oPit = 0;
      for (let i = 0; i < tiles.length; i++) {
        const v = tiles[i];
        if (i < half) {
          if (v === 1) bDmg++;
          else if (v >= 2) bPit++;
        } else {
          if (v === 1) oDmg++;
          else if (v >= 2) oPit++;
        }
      }
      $("hud-ds-blue-dmg").textContent = bDmg;
      $("hud-ds-blue-pit").textContent = bPit;
      $("hud-ds-orange-dmg").textContent = oDmg;
      $("hud-ds-orange-pit").textContent = oPit;
      const charge = frame.ball && frame.ball.charge !== undefined ? frame.ball.charge : (frame.ball_charge || 0);
      $("hud-ds-charge").textContent = charge;
    }

    // Heatseeker HUD
    if (modeStr === "heatseeker") {
      const bv = Array.isArray(frame.ball_vel) ? frame.ball_vel : (frame.ball && frame.ball.vel ? frame.ball.vel : [0, 0, 0]);
      const spd = Math.round(Math.hypot(bv[0] || 0, bv[1] || 0, bv[2] || 0));
      const tt = frame.ball && frame.ball.target_team !== undefined ? frame.ball.target_team : frame.target_team;
      $("hud-hs-target").textContent = tt === 0 ? "Blue Goal" : tt === 1 ? "Orange Goal" : "Neutral";
      $("hud-hs-speed").textContent = spd + " uu/s";
    }

    // Per-car telemetry cards
    const cars = Array.isArray(frame.cars) ? frame.cars : [];
    renderCarHud(cars, modeStr);
  }

  function renderCarHud(cars, modeStr) {
    const blueCol = $("hud-cars-blue");
    const orangeCol = $("hud-cars-orange");
    if (!blueCol || !orangeCol) return;

    // Sync car follow selector options if count changed
    const carSel = $("arena-car-select");
    if (carSel && cars.length && carSel.options.length !== cars.length) {
      carSel.innerHTML = "";
      cars.forEach((c, idx) => {
        const opt = document.createElement("option");
        opt.value = String(idx);
        opt.textContent = "Car " + (c.id !== undefined ? c.id : idx) + (c.team === 0 ? " (Blue)" : " (Orange)");
        carSel.appendChild(opt);
      });
    }

    let blueHtml = "";
    let orangeHtml = "";

    cars.forEach((c, idx) => {
      const isOrange = Number(c.team) === 1;
      const vel = Array.isArray(c.vel) ? c.vel : [0, 0, 0];
      const speed = Math.round(Math.hypot(vel[0] || 0, vel[1] || 0, vel[2] || 0));
      const boost = Math.max(0, Math.min(100, Math.round(Number(c.boost || 0))));
      const pName = RUMBLE_POWERUPS[Number(c.powerup || 0)];

      let badges = "";
      if (c.demoed) {
        badges += '<span class="badge badge-rose">DEMOED</span>';
      } else if (c.on_ground === false) {
        badges += '<span class="badge badge-indigo">AIR</span>';
      }
      if (modeStr === "rumble" && pName) {
        badges +=
          '<span class="hud-powerup' +
          (c.powerup_active ? " active" : "") +
          '">⚡ ' +
          escapeHtml(pName) +
          "</span>";
      }

      const cardHtml =
        '<div class="hud-car-card' +
        (isOrange ? " orange" : "") +
        (c.demoed ? " demoed" : "") +
        '">' +
        '<div class="hud-car-top">' +
        '<span class="hud-car-name">' +
        (isOrange ? "ORA " : "BLU ") +
        "#" +
        (c.id !== undefined ? c.id : idx) +
        "</span>" +
        '<span class="hud-car-speed' +
        (c.supersonic ? " supersonic" : "") +
        '">' +
        speed +
        " uu/s" +
        (c.supersonic ? " ⚡" : "") +
        "</span>" +
        "</div>" +
        '<div class="hud-boost-row">' +
        '<div class="hud-boost-track"><div class="hud-boost-fill" style="width:' +
        boost +
        '%"></div></div>' +
        '<span class="hud-boost-num">' +
        boost +
        "</span>" +
        "</div>" +
        (badges ? '<div class="hud-car-badges">' + badges + "</div>" : "") +
        "</div>";

      if (isOrange) orangeHtml += cardHtml;
      else blueHtml += cardHtml;
    });

    blueCol.innerHTML = blueHtml;
    orangeCol.innerHTML = orangeHtml;
  }

  // ---------------------------------------------------------------------------
  // League & Checkpoints + 1-Click RLBot v5 Export (.zip)
  // ---------------------------------------------------------------------------
  async function refreshLeagueAndCheckpoints(runId) {
    if (!runId) return;
    const enc = encodeURIComponent(runId);
    const [ckptRes, leagueRes] = await Promise.allSettled([
      apiFetch("/api/runs/" + enc + "/checkpoints"),
      apiFetch("/api/runs/" + enc + "/league"),
    ]);

    if (ckptRes.status === "fulfilled" && ckptRes.value) {
      state.checkpoints = Array.isArray(ckptRes.value.checkpoints) ? ckptRes.value.checkpoints : [];
    } else {
      state.checkpoints = [];
    }

    if (leagueRes.status === "fulfilled" && leagueRes.value) {
      state.league = leagueRes.value;
    } else {
      state.league = { elo_history: [], matchups: [], checkpoints: [] };
    }

    renderLeagueUi();
  }

  function renderLeagueUi() {
    // Elo progression chart
    const eloHist = Array.isArray(state.league.elo_history) ? state.league.elo_history : [];
    const pts = eloHist.map((p, idx) => ({
      x: p.step !== undefined ? Number(p.step) : idx,
      elo: Number(p.elo !== undefined ? p.elo : p.rating || 1000),
    }));
    if (state.charts.elo) state.charts.elo.setData(pts);

    // Summary tiles
    let peakElo = null;
    let peakName = "No Elo ratings yet";
    let totalSizeMb = 0;

    state.checkpoints.forEach((c) => {
      totalSizeMb += Number(c.size_mb || 0);
      if (c.elo !== null && c.elo !== undefined && Number.isFinite(Number(c.elo))) {
        if (peakElo === null || Number(c.elo) > peakElo) {
          peakElo = Number(c.elo);
          peakName = c.name || "Checkpoint";
        }
      }
    });
    if (peakElo === null && pts.length) {
      const top = pts.reduce((a, b) => (b.elo > a.elo ? b : a), pts[0]);
      peakElo = top.elo;
      peakName = "Step " + fmtCompact(top.x);
    }

    $("league-peak-elo").textContent = peakElo !== null ? Math.round(peakElo) : "--";
    $("league-peak-name").textContent = peakName;
    $("league-ckpt-count").textContent = String(state.checkpoints.length);
    $("league-total-size").textContent = totalSizeMb.toFixed(1) + " MB total";
    const matchups = Array.isArray(state.league.matchups) ? state.league.matchups : [];
    $("league-matchup-count").textContent = String(matchups.length);

    // Sync Checkpoint Diff datalist options & helpful defaults
    syncDiffCheckpointOptions();

    // Checkpoints table
    const tbody = $("checkpoints-tbody");
    if (!tbody) return;
    if (!state.checkpoints.length) {
      tbody.innerHTML =
        '<tr class="empty-row"><td colspan="7">No checkpoints found for this run yet.</td></tr>';
      return;
    }

    tbody.innerHTML = state.checkpoints
      .map((c) => {
        const name = c.name || c.path || "checkpoint.pt";
        const step = c.step !== undefined && c.step !== null ? fmtCompact(c.step) : "--";
        const size = c.size_mb !== undefined && c.size_mb !== null ? Number(c.size_mb).toFixed(2) + " MB" : "--";
        const elo = c.elo !== null && c.elo !== undefined ? Math.round(Number(c.elo)) : "--";

        let evalStr = "--";
        if (c.eval && typeof c.eval === "object") {
          const wr = c.eval.winrate !== undefined ? c.eval.winrate : c.eval.win_rate;
          if (wr !== undefined && wr !== null) {
            const pct = Number(wr) <= 1 ? Number(wr) * 100 : Number(wr);
            evalStr = pct.toFixed(1) + "% WR";
          } else {
            evalStr = Object.entries(c.eval)
              .slice(0, 2)
              .map(([k, v]) => k + ": " + v)
              .join(", ");
          }
        }

        const ckptKey = encodeURIComponent(c.path || c.name || "");
        return (
          "<tr>" +
          '<td class="mono">' + escapeHtml(name) + "</td>" +
          '<td class="mono">' + escapeHtml(step) + "</td>" +
          '<td class="mono">' + escapeHtml(size) + "</td>" +
          '<td class="mono">' + escapeHtml(fmtDate(c.mtime)) + "</td>" +
          '<td class="mono accent-cyan">' + escapeHtml(String(elo)) + "</td>" +
          '<td class="mono">' + escapeHtml(evalStr) + "</td>" +
          '<td class="text-right">' +
          '<button type="button" class="btn btn-primary btn-sm btn-export-rlbot" data-ckpt="' +
          ckptKey +
          '" data-name="' +
          escapeHtml(name) +
          '">Export RLBot v5 (.zip)</button>' +
          "</td>" +
          "</tr>"
        );
      })
      .join("");

    tbody.querySelectorAll(".btn-export-rlbot").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ckpt = decodeURIComponent(btn.getAttribute("data-ckpt") || "");
        const label = btn.getAttribute("data-name") || "bot";
        exportRlbotCheckpoint(ckpt, label, btn);
      });
    });
  }

  async function exportRlbotCheckpoint(checkpoint, label, btnEl) {
    if (!state.selectedRunId) return;
    const origText = btnEl.textContent;
    btnEl.disabled = true;
    btnEl.textContent = "Exporting...";
    try {
      const resp = await fetch("/api/runs/" + encodeURIComponent(state.selectedRunId) + "/export_rlbot", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ checkpoint: checkpoint }),
      });
      if (!resp.ok) {
        let errMsg = "HTTP " + resp.status;
        try {
          const j = await resp.json();
          if (j.error || j.detail) errMsg = j.error || j.detail;
        } catch (_) {}
        throw new Error(errMsg);
      }
      const blob = await resp.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const safeName = label.replace(/\.[^/.]+$/, "").replace(/[^a-zA-Z0-9_-]+/g, "_");
      a.download = "rlbot_v5_" + safeName + ".zip";
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast("RLBot v5 bundle downloaded: " + a.download, "success");
    } catch (err) {
      showToast("Export failed: " + err.message, "error");
    } finally {
      btnEl.disabled = false;
      btnEl.textContent = origText;
    }
  }

  // ---------------------------------------------------------------------------
  // Benchmarks & Live Log Console
  // ---------------------------------------------------------------------------
  function classifyLogLine(line) {
    const lower = String(line).toLowerCase();
    if (lower.includes("error") || lower.includes("traceback") || lower.includes("exception") || lower.includes("nan")) {
      return "error";
    }
    if (lower.includes("warn")) return "warn";
    if (lower.includes("sps ") || lower.includes("it ") || lower.includes("steps ")) return "metric";
    if (lower.includes("saved") || lower.includes("done")) return "success";
    return "";
  }

  function renderLogs() {
    const el = $("log-console");
    if (!el) return;
    const filter = ($("log-filter").value || "").trim().toLowerCase();
    const lines = filter ? state.logs.filter((l) => String(l).toLowerCase().includes(filter)) : state.logs;

    if (!lines.length) {
      el.innerHTML =
        '<div class="log-empty">' +
        (state.logs.length ? "No log lines match current filter." : "No log output yet. Start or select a training run to stream live logs.") +
        "</div>";
      return;
    }

    el.innerHTML = lines
      .map((l) => '<div class="log-line ' + classifyLogLine(l) + '">' + escapeHtml(l) + "</div>")
      .join("");
    if ($("log-autoscroll").checked) {
      el.scrollTop = el.scrollHeight;
    }
  }

  function appendLogLine(line) {
    const el = $("log-console");
    if (!el) return;
    const filter = ($("log-filter").value || "").trim().toLowerCase();
    if (filter && !String(line).toLowerCase().includes(filter)) return;

    const empty = el.querySelector(".log-empty");
    if (empty) empty.remove();

    const div = document.createElement("div");
    div.className = "log-line " + classifyLogLine(line);
    div.textContent = line;
    el.appendChild(div);

    while (el.children.length > 1500) {
      el.firstChild.remove();
    }
    if ($("log-autoscroll").checked) {
      el.scrollTop = el.scrollHeight;
    }
  }

  async function startBenchmark() {
    const btn = $("btn-bench-start");
    btn.disabled = true;
    try {
      await apiFetch("/api/benchmark/start", {
        method: "POST",
        body: {
          mode: $("bench-mode").value,
          team_size: parseInt($("bench-team").value, 10) || 1,
          sims: parseInt($("bench-sims").value, 10) || 2048,
          meshes_path: ($("cfg-meshes").value || "").trim(),
        },
      });
      showToast("GPU benchmark started", "info");
      pollBenchmarkStatus(true);
    } catch (err) {
      showToast("Benchmark start failed: " + err.message, "error");
      btn.disabled = false;
    }
  }

  async function pollBenchmarkStatus(scheduleNext) {
    clearTimeout(state.benchTimer);
    try {
      const data = await apiFetch("/api/benchmark/status");
      renderBenchmarkStatus(data);
      const running = data.status === "running" || data.running === true;
      $("btn-bench-start").disabled = running;
      if (running || scheduleNext) {
        if (running) {
          state.benchTimer = setTimeout(() => pollBenchmarkStatus(true), 1200);
        }
      }
    } catch (_) {
      $("btn-bench-start").disabled = false;
    }
  }

  function renderBenchmarkStatus(data) {
    if (!data || typeof data !== "object") return;
    const running = data.status === "running" || data.running === true;
    const badge = $("bench-status-badge");
    badge.textContent = (data.status || (running ? "running" : "idle")).toUpperCase();
    badge.className = "badge " + (running ? "badge-cyan" : data.status === "error" ? "badge-rose" : "badge-emerald");

    $("bench-progress").classList.toggle("hidden", !running);
    if (data.message && $("bench-progress-text")) {
      $("bench-progress-text").textContent = data.message;
    }

    const results = Array.isArray(data.results) ? data.results : data.result ? [data.result] : [];
    const tbody = $("bench-tbody");
    if (!tbody) return;
    if (!results.length) return;

    tbody.innerHTML = results
      .map((r) => {
        const label = r.label || r.name || (r.mode ? r.mode + " (" + (r.sims || "") + " sims)" : "GPU Bench");
        const sps = r.sps !== undefined ? fmtInt(r.sps) : "--";
        const simMs = r.sim_ms !== undefined ? fmtFixed(r.sim_ms, 2) + " ms" : r.rollout_ms !== undefined ? fmtFixed(r.rollout_ms, 2) + " ms" : "--";
        const updMs = r.update_ms !== undefined ? fmtFixed(r.update_ms, 2) + " ms" : "--";
        const vram = r.vram_mb !== undefined ? Math.round(r.vram_mb) + " MB" : "--";
        const notes = r.notes || r.device || "";
        return (
          "<tr>" +
          '<td class="mono">' + escapeHtml(label) + "</td>" +
          '<td class="mono accent-cyan">' + escapeHtml(sps) + "</td>" +
          '<td class="mono">' + escapeHtml(simMs) + "</td>" +
          '<td class="mono">' + escapeHtml(updMs) + "</td>" +
          '<td class="mono">' + escapeHtml(vram) + "</td>" +
          "<td>" + escapeHtml(notes) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  function initBenchmarksAndLogs() {
    $("btn-bench-start").addEventListener("click", startBenchmark);
    $("log-filter").addEventListener("input", renderLogs);
    $("btn-log-clear").addEventListener("click", () => {
      state.logs = [];
      renderLogs();
    });
    $("btn-log-copy").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(state.logs.join("\n"));
        showToast("Copied " + state.logs.length + " log lines", "success");
      } catch (_) {
        showToast("Clipboard copy unavailable", "warn");
      }
    });
    $("btn-refresh-league").addEventListener("click", () => {
      if (state.selectedRunId) refreshLeagueAndCheckpoints(state.selectedRunId);
    });
    const compareBtn = $("btn-compare-ckpts");
    if (compareBtn) {
      compareBtn.addEventListener("click", runCheckpointComparison);
    }
  }

  // ---------------------------------------------------------------------------
  // v3.2 8-Axis Skill Radar & Checkpoint Diff
  // ---------------------------------------------------------------------------
  const DEFAULT_RADAR_AXES = [
    { key: "kickoff_win_rate", label: "Kickoff" },
    { key: "aerial_touch_rate", label: "Aerials" },
    { key: "avg_shot_speed_kph", label: "Shot Speed" },
    { key: "save_rate", label: "Saves" },
    { key: "boost_efficiency", label: "Boost Eff." },
    { key: "demo_rate", label: "Demos" },
    { key: "supersonic_pct", label: "Supersonic" },
    { key: "goal_share", label: "Goal Share" },
  ];

  function syncDiffCheckpointOptions() {
    const dl = $("diff-ckpt-options");
    const inA = $("diff-ckpt-a");
    const inB = $("diff-ckpt-b");
    if (!dl) return;
    dl.innerHTML = "";
    state.checkpoints.forEach((c) => {
      const opt = document.createElement("option");
      opt.value = c.path || c.name || "";
      if (c.name) opt.label = c.name;
      dl.appendChild(opt);
    });
    if (inA && inB && state.checkpoints.length >= 2 && !inA.value && !inB.value) {
      inA.value = state.checkpoints[state.checkpoints.length - 1].path || state.checkpoints[state.checkpoints.length - 1].name || "";
      inB.value = state.checkpoints[0].path || state.checkpoints[0].name || "";
    }
  }

  function renderCheckpointDiffResult(res) {
    const badge = $("diff-status-badge");
    const agrEl = $("diff-agreement");
    const klEl = $("diff-kl");
    const gsEl = $("diff-goal-share");
    const tbody = $("diff-axes-tbody");
    const lblA = $("radar-label-a");
    const lblB = $("radar-label-b");

    const axes = Array.isArray(res.axes) && res.axes.length ? res.axes : DEFAULT_RADAR_AXES;
    const scoresA =
      (res.scores_a && Object.keys(res.scores_a).length ? res.scores_a : null) ||
      (res.radar_a && res.radar_a.radar_scores_0_100) ||
      {};
    const scoresB =
      (res.scores_b && Object.keys(res.scores_b).length ? res.scores_b : null) ||
      (res.radar_b && res.radar_b.radar_scores_0_100) ||
      {};
    const deltas = res.radar_deltas || res.deltas || {};

    if (lblA) lblA.textContent = res.name_a || res.ckpt_a || "Checkpoint A";
    if (lblB) lblB.textContent = res.name_b || res.ckpt_b || "Checkpoint B";

    if (agrEl) {
      agrEl.textContent =
        res.action_agreement_pct !== null && res.action_agreement_pct !== undefined
          ? Number(res.action_agreement_pct).toFixed(1) + "%"
          : "\u2014";
    }
    if (klEl) {
      klEl.textContent =
        res.mean_policy_kl !== null && res.mean_policy_kl !== undefined
          ? Number(res.mean_policy_kl).toFixed(4)
          : "\u2014";
    }
    if (gsEl) {
      if (res.goal_share_a !== null && res.goal_share_a !== undefined) {
        const pct = Number(res.goal_share_a) <= 1 ? Number(res.goal_share_a) * 100 : Number(res.goal_share_a);
        const scorePart =
          res.goals_a !== null && res.goals_a !== undefined && res.goals_b !== null && res.goals_b !== undefined
            ? " (" + res.goals_a + "-" + res.goals_b + ")"
            : "";
        gsEl.textContent = pct.toFixed(1) + "%" + scorePart;
      } else {
        gsEl.textContent = "\u2014";
      }
    }

    if (state.charts.skillRadar) {
      state.charts.skillRadar.setComparison(scoresA, scoresB, {
        labelA: res.ckpt_a || "Checkpoint A",
        labelB: res.ckpt_b || "Checkpoint B",
        axes,
      });
    }

    if (badge) {
      if (res.available === false) {
        badge.textContent = "Analytics Unavailable";
        badge.className = "badge badge-amber";
      } else {
        badge.textContent = "Compared";
        badge.className = "badge badge-emerald";
      }
    }

    if (!tbody) return;
    if (!Object.keys(scoresA).length && !Object.keys(scoresB).length) {
      tbody.innerHTML =
        '<tr class="empty-row"><td colspan="4">' +
        escapeHtml(res.message || "No skill radar scores returned for these checkpoints.") +
        "</td></tr>";
      return;
    }

    tbody.innerHTML = axes
      .map((ax) => {
        const va = scoresA[ax.key];
        const vb = scoresB[ax.key];
        const d = deltas[ax.key] !== undefined ? Number(deltas[ax.key]) : va !== undefined && vb !== undefined ? Number(vb) - Number(va) : null;
        const dClass = d === null ? "" : d > 0.05 ? "diff-delta-pos" : d < -0.05 ? "diff-delta-neg" : "";
        const dStr = d === null ? "\u2014" : (d >= 0 ? "+" : "") + d.toFixed(1);
        return (
          "<tr>" +
          "<td>" + escapeHtml(ax.label) + "</td>" +
          '<td class="text-right mono accent-cyan">' + (va !== undefined ? Number(va).toFixed(1) : "\u2014") + "</td>" +
          '<td class="text-right mono accent-orange">' + (vb !== undefined ? Number(vb).toFixed(1) : "\u2014") + "</td>" +
          '<td class="text-right mono ' + dClass + '">' + escapeHtml(dStr) + "</td>" +
          "</tr>"
        );
      })
      .join("");
  }

  async function runCheckpointComparison() {
    const ckptA = ($("diff-ckpt-a") ? $("diff-ckpt-a").value : "").trim();
    const ckptB = ($("diff-ckpt-b") ? $("diff-ckpt-b").value : "").trim();
    if (!ckptA || !ckptB) {
      showToast("Enter or select both Checkpoint A and Checkpoint B paths.", "warn");
      return;
    }
    const btn = $("btn-compare-ckpts");
    const badge = $("diff-status-badge");
    if (btn) btn.disabled = true;
    if (badge) {
      badge.textContent = "Comparing...";
      badge.className = "badge badge-cyan";
    }
    try {
      const res = await apiFetch("/api/analytics/compare", {
        method: "POST",
        body: {
          ckpt_a: ckptA,
          ckpt_b: ckptB,
          run_id: state.selectedRunId || undefined,
        },
      });
      renderCheckpointDiffResult(res);
      if (res.available === false) {
        showToast(res.message || "Analytics engine unavailable", "warn");
      } else {
        showToast("Compared " + (res.ckpt_a || "A") + " vs " + (res.ckpt_b || "B"), "success");
      }
    } catch (err) {
      if (badge) {
        badge.textContent = "Error";
        badge.className = "badge badge-rose";
      }
      showToast("Comparison failed: " + err.message, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  // ---------------------------------------------------------------------------
  // Bootstrap
  // ---------------------------------------------------------------------------
  async function bootstrap() {
    initNavigation();
    initCharts();
    initLiveTuning();
    initLaunchConfig();
    initArenaViewer();
    initBenchmarksAndLogs();

    $("run-selector").addEventListener("change", (e) => {
      selectRun(e.target.value);
    });
    $("btn-refresh-runs").addEventListener("click", () => refreshRuns(false));
    $("btn-stop-run").addEventListener("click", stopActiveRun);

    // Clean teardown on page unload
    window.addEventListener("beforeunload", () => {
      closeRunStream();
      closeArenaStream();
      if (state.viewer && typeof state.viewer.destroy === "function") {
        state.viewer.destroy();
      }
    });

    await pollHealth();
    await refreshRuns(true);
    scheduleEstimate();

    // Poll GPU health every 3 seconds
    state.healthTimer = setInterval(pollHealth, 3000);
  }

  global.EclipseApp = {
    switchTab,
    showToast,
    apiFetch,
    updateLearnerHealthUi,
    renderCheckpointDiffResult,
    setLaunchRecipe(kind, recipePath) {
      const targetId = kind === "state" ? "cfg-state-recipe" : "cfg-reward-recipe";
      const el = $(targetId);
      if (el) {
        el.value = recipePath || "";
        updateV31LaunchIndicators();
        scheduleEstimate();
      }
      switchTab("launch");
    },
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootstrap);
  } else {
    bootstrap();
  }
})(window);
