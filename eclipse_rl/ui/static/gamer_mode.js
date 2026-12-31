/**
 * EclipseRL v3.2 — Theme Switcher, Live Custom CSS Manager & Secret MLG RGB Gamer Mode
 * Zero External CDNs. 0 KB of gamer WebP assets loaded until Gamer Mode is activated!
 */
(function (global) {
  "use strict";

  const STORAGE_THEME = "eclipse_ui_theme";
  const STORAGE_CUSTOM_CSS = "eclipse_ui_custom_css";
  const STORAGE_GAMER_UNLOCKED = "eclipse_ui_gamer_unlocked";
  const STORAGE_GAMER_ACTIVE = "eclipse_ui_gamer_active";

  const KONAMI_SEQ = [
    "arrowup",
    "arrowup",
    "arrowdown",
    "arrowdown",
    "arrowleft",
    "arrowright",
    "arrowleft",
    "arrowright",
    "b",
    "a",
  ];

  const CSS_VARS = [
    { name: "--bg", label: "Page Background", def: "#090d16" },
    { name: "--surface", label: "Card Surface", def: "#111827" },
    { name: "--surface-2", label: "Elevated Bar", def: "#0d1422" },
    { name: "--border", label: "Border", def: "#1e293b" },
    { name: "--accent", label: "Primary Accent", def: "#38bdf8" },
    { name: "--accent-2", label: "Secondary Accent", def: "#818cf8" },
    { name: "--text", label: "Primary Text", def: "#f1f5f9" },
    { name: "--text-dim", label: "Muted Text", def: "#94a3b8" },
    { name: "--ok", label: "Success / Healthy", def: "#34d399" },
    { name: "--warn", label: "Warning", def: "#fbbf24" },
    { name: "--err", label: "Error / Danger", def: "#fb7185" },
  ];

  const VALID_THEMES = new Set(["default", "midnight", "high-contrast", "cyber-cyan"]);

  const $ = (id) => document.getElementById(id);

  function safeGetStorage(key) {
    try {
      return global.localStorage.getItem(key);
    } catch (_) {
      return null;
    }
  }

  function safeSetStorage(key, val) {
    try {
      if (val === null || val === undefined) global.localStorage.removeItem(key);
      else global.localStorage.setItem(key, String(val));
    } catch (_) {
      // Ignore storage quota/privacy restrictions
    }
  }

  function toast(msg, type) {
    if (global.EclipseApp && typeof global.EclipseApp.showToast === "function") {
      global.EclipseApp.showToast(msg, type || "info");
    }
  }

  function parseQueryFlags() {
    const params = new URLSearchParams(global.location.search || "");
    const nocss = params.get("nocss") === "1" || params.get("nocss") === "true";
    const rgb =
      params.get("rgb") === "1" ||
      params.get("rgb") === "true" ||
      params.get("gamer") === "1" ||
      params.get("gamer") === "true";
    return { nocss, rgb };
  }

  // ---------------------------------------------------------------------------
  // State
  // ---------------------------------------------------------------------------
  const flags = parseQueryFlags();
  let currentTheme = "default";
  let gamerActive = false;
  let gamerUnlocked = safeGetStorage(STORAGE_GAMER_UNLOCKED) === "1";
  let konamiPos = 0;
  let logoClickTimes = [];
  let liveSpsValue = null;
  let synthRafId = null;
  let synthResizeHandler = null;

  // ---------------------------------------------------------------------------
  // Style Injection Helpers
  // ---------------------------------------------------------------------------
  function ensureStyleTag(id) {
    let el = $(id);
    if (!el) {
      el = document.createElement("style");
      el.id = id;
      document.head.appendChild(el);
    }
    return el;
  }

  function applyCustomCss(cssText) {
    if (flags.nocss) return;
    const tag = ensureStyleTag("eclipse-custom-css");
    tag.textContent = String(cssText || "");
  }

  function applyServerCss(cssText) {
    if (flags.nocss) return;
    const tag = ensureStyleTag("eclipse-server-css");
    tag.textContent = String(cssText || "");
  }

  async function fetchServerCustomCss() {
    if (flags.nocss) return;
    try {
      const resp = await fetch("/api/custom-css", { cache: "no-store" });
      if (!resp.ok) return;
      const css = await resp.text();
      applyServerCss(css);
      const badge = $("server-css-badge");
      if (badge) {
        const active = resp.headers.get("X-Eclipse-Custom-CSS") === "1" || Boolean(css.trim());
        badge.classList.toggle("hidden", !active);
      }
    } catch (_) {
      // Optional endpoint; ignore if offline
    }
  }

  function applyTheme(themeId, persist) {
    const clean = VALID_THEMES.has(themeId) ? themeId : "default";
    currentTheme = clean;
    if (flags.nocss) {
      document.documentElement.removeAttribute("data-theme");
    } else if (clean === "default") {
      document.documentElement.removeAttribute("data-theme");
    } else {
      document.documentElement.setAttribute("data-theme", clean);
    }
    const sel = $("theme-select");
    if (sel) sel.value = clean;
    document.querySelectorAll(".theme-swatch-card").forEach((card) => {
      card.classList.toggle("active", card.getAttribute("data-theme-pick") === clean);
    });
    if (persist !== false) {
      safeSetStorage(STORAGE_THEME, clean);
    }
  }

  // ---------------------------------------------------------------------------
  // Animated Synthwave Wallpaper Canvas (Moving 3D Grid + Stars + Lightning!)
  // Runs ONLY while body.rgb-gamer-mode is active; 0% CPU/GPU when disabled.
  // ---------------------------------------------------------------------------
  function startSynthwaveCanvas() {
    stopSynthwaveCanvas();
    const canvas = document.createElement("canvas");
    canvas.id = "gamer-synthwave-bg";
    canvas.className = "gamer-synthwave-bg";
    canvas.setAttribute("aria-hidden", "true");
    document.body.insertBefore(canvas, document.body.firstChild);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let w = 0;
    let h = 0;
    const stars = [];
    for (let i = 0; i < 85; i++) {
      stars.push({
        x: Math.random(),
        y: Math.random() * 0.64,
        r: 0.7 + Math.random() * 1.9,
        vx: -0.004 - Math.random() * 0.012,
        phase: Math.random() * Math.PI * 2,
        hue: i % 3 === 0 ? "#00f5ff" : i % 3 === 1 ? "#ff2bd6" : "#ffffff",
      });
    }

    const bolts = [
      { side: "left", next: 0.8, life: 0, dur: 0.45, pts: [], color: "#c084fc" },
      { side: "right", next: 2.1, life: 0, dur: 0.45, pts: [], color: "#00f5ff" },
    ];

    function genBolt(side) {
      const pts = [];
      const baseX = side === "left" ? w * (0.02 + Math.random() * 0.06) : w * (0.92 + Math.random() * 0.06);
      let x = baseX;
      let y = 0;
      const steps = 11;
      for (let i = 0; i <= steps; i++) {
        pts.push([x, y]);
        x += (Math.random() - 0.5) * 44;
        y = (h * 0.78 * (i + 1)) / steps;
      }
      return pts;
    }

    function resize() {
      const dpr = Math.min(global.devicePixelRatio || 1, 1.5);
      w = global.innerWidth || 1280;
      h = global.innerHeight || 720;
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    resize();
    synthResizeHandler = resize;
    global.addEventListener("resize", resize);

    let lastTs = performance.now();
    let elapsed = 0;

    function drawFrame(now) {
      if (!gamerActive) return;
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTs) / 1000));
      lastTs = now;
      elapsed += dt;

      ctx.clearRect(0, 0, w, h);

      const horizonY = h * 0.64;

      // 1. Intense pulsing hyper-neon synthwave aurora & disco sweep
      const pulse = 0.5 + 0.5 * Math.sin(elapsed * 2.4);
      const aurora = ctx.createRadialGradient(
        w * (0.5 + 0.18 * Math.sin(elapsed * 0.9)),
        horizonY,
        10,
        w * 0.5,
        horizonY,
        Math.max(w, h) * 0.72
      );
      aurora.addColorStop(0, "rgba(255, 0, 200, " + (0.48 + 0.16 * pulse).toFixed(3) + ")");
      aurora.addColorStop(0.28, "rgba(168, 0, 255, " + (0.34 + 0.1 * pulse).toFixed(3) + ")");
      aurora.addColorStop(0.55, "rgba(0, 255, 255, " + (0.20 + 0.08 * (1 - pulse)).toFixed(3) + ")");
      aurora.addColorStop(0.8, "rgba(57, 255, 20, 0.10)");
      aurora.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = aurora;
      ctx.fillRect(0, 0, w, h);

      // 1b. Classic Outrun Segmented Neon Retro Sun on the horizon!
      const sunR = Math.min(w, h) * 0.19;
      const sunX = w * 0.5;
      const sunY = horizonY - sunR * 0.18;
      ctx.save();
      ctx.beginPath();
      ctx.arc(sunX, sunY, sunR, 0, Math.PI * 2);
      ctx.clip();
      const sunGrad = ctx.createLinearGradient(sunX, sunY - sunR, sunX, sunY + sunR);
      sunGrad.addColorStop(0, "rgba(255, 245, 0, 0.85)");
      sunGrad.addColorStop(0.35, "rgba(255, 110, 0, 0.82)");
      sunGrad.addColorStop(0.7, "rgba(255, 0, 140, 0.80)");
      sunGrad.addColorStop(1, "rgba(160, 0, 255, 0.75)");
      ctx.fillStyle = sunGrad;
      ctx.fillRect(sunX - sunR, sunY - sunR, sunR * 2, sunR * 2);
      // Animated retro horizontal scan slices through lower sun
      ctx.globalCompositeOperation = "destination-out";
      const sliceOffset = (elapsed * 18) % 14;
      for (let sy = sunY - sunR * 0.05 + sliceOffset; sy < sunY + sunR; sy += 14) {
        const frac = Math.max(0, (sy - (sunY - sunR * 0.05)) / (sunR * 1.05));
        ctx.fillStyle = "rgba(0,0,0,1)";
        ctx.fillRect(sunX - sunR, sy, sunR * 2, 1.5 + frac * 6.5);
      }
      ctx.restore();

      // 1c. Sweeping Rave Laser Beams from bottom corners!
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      const laserColors = ["#00ffff", "#ff00cc", "#39ff14", "#ffe600"];
      for (let l = 0; l < 4; l++) {
        const fromLeft = l % 2 === 0;
        const ox = fromLeft ? 0 : w;
        const oy = h * 0.92;
        const angle = fromLeft
          ? -0.25 - 0.55 * (0.5 + 0.5 * Math.sin(elapsed * (1.1 + l * 0.35) + l * 1.7))
          : Math.PI + 0.25 + 0.55 * (0.5 + 0.5 * Math.cos(elapsed * (1.0 + l * 0.3) + l * 1.3));
        const len = Math.max(w, h) * 1.2;
        const grad = ctx.createLinearGradient(ox, oy, ox + Math.cos(angle) * len, oy + Math.sin(angle) * len);
        grad.addColorStop(0, laserColors[l]);
        grad.addColorStop(0.5, laserColors[l] + "44");
        grad.addColorStop(1, "rgba(0,0,0,0)");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 4;
        ctx.globalAlpha = 0.26;
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox + Math.cos(angle) * len, oy + Math.sin(angle) * len);
        ctx.stroke();
      }
      ctx.restore();

      // 2. Fast twinkling hyper-colored neon starfield
      for (let i = 0; i < stars.length; i++) {
        const s = stars[i];
        s.x += s.vx * dt * 2.2;
        if (s.x < 0) s.x += 1;
        const tw = 0.4 + 0.6 * (0.5 + 0.5 * Math.sin(elapsed * 5.0 + s.phase));
        ctx.globalAlpha = tw;
        ctx.fillStyle = s.hue;
        ctx.shadowColor = s.hue;
        ctx.shadowBlur = 8;
        ctx.beginPath();
        ctx.arc(s.x * w, s.y * h, s.r * 1.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.shadowBlur = 0;
      ctx.globalAlpha = 1;

      // 3. Blazing Double-Neon Outrun Horizon Beam
      const hGrad = ctx.createLinearGradient(0, horizonY - 26, 0, horizonY + 28);
      hGrad.addColorStop(0, "rgba(255, 0, 200, 0)");
      hGrad.addColorStop(0.45, "rgba(255, 0, 200, 0.85)");
      hGrad.addColorStop(0.55, "rgba(255, 255, 255, 0.92)");
      hGrad.addColorStop(0.68, "rgba(0, 255, 255, 0.82)");
      hGrad.addColorStop(1, "rgba(0, 255, 255, 0)");
      ctx.fillStyle = hGrad;
      ctx.fillRect(0, horizonY - 26, w, 54);

      // 4. High-Speed Glowing 3D Perspective Synthwave Grid (bottom 36%)
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, horizonY, w, h - horizonY);
      ctx.clip();

      const floorGrad = ctx.createLinearGradient(0, horizonY, 0, h);
      floorGrad.addColorStop(0, "rgba(55, 0, 95, 0.68)");
      floorGrad.addColorStop(0.5, "rgba(18, 0, 48, 0.72)");
      floorGrad.addColorStop(1, "rgba(6, 2, 24, 0.82)");
      ctx.fillStyle = floorGrad;
      ctx.fillRect(0, horizonY, w, h - horizonY);

      const vpX = w * 0.5;
      const gridH = h - horizonY;

      // Vertical perspective spokes radiating from vanishing point with rainbow hue shift!
      const hueShift = (elapsed * 60) % 360;
      const numCols = 24;
      for (let i = -numCols; i <= numCols; i++) {
        const spread = (i / numCols) * w * 2.25;
        ctx.lineWidth = i % 2 === 0 ? 2.0 : 1.5;
        ctx.strokeStyle =
          i % 3 === 0
            ? "hsla(" + ((185 + hueShift * 0.4) % 360) + ", 100%, 58%, 0.78)"
            : i % 3 === 1
            ? "hsla(" + ((315 + hueShift * 0.4) % 360) + ", 100%, 58%, 0.72)"
            : "hsla(" + ((115 + hueShift * 0.4) % 360) + ", 100%, 55%, 0.52)";
        ctx.beginPath();
        ctx.moveTo(vpX + spread * 0.05, horizonY);
        ctx.lineTo(vpX + spread, h + 10);
        ctx.stroke();
      }

      // Horizontal lines rushing fast toward the camera!
      const speed = 0.75;
      const numRows = 16;
      const scroll = (elapsed * speed) % 1;
      for (let r = 0; r < numRows; r++) {
        const t = (r + scroll) / numRows;
        const y = horizonY + Math.pow(t, 2.2) * gridH;
        const alpha = Math.min(0.98, 0.25 + t * 0.82);
        ctx.strokeStyle =
          r % 2 === 0
            ? "rgba(255, 0, 220, " + alpha.toFixed(3) + ")"
            : "rgba(0, 255, 255, " + alpha.toFixed(3) + ")";
        ctx.lineWidth = 1.4 + t * 2.2;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
      }
      ctx.restore();

      // 5. Frequent Hyper-Bright Electric Lightning Flashes on Left & Right Edges
      for (let b = 0; b < bolts.length; b++) {
        const bolt = bolts[b];
        if (bolt.life > 0) {
          bolt.life -= dt;
          const a = Math.max(0, bolt.life / bolt.dur);
          ctx.save();
          ctx.strokeStyle = bolt.color;
          ctx.shadowColor = bolt.color;
          ctx.shadowBlur = 32;
          ctx.globalAlpha = a;
          ctx.lineWidth = 4.6;
          ctx.beginPath();
          bolt.pts.forEach((p, idx) => {
            if (idx === 0) ctx.moveTo(p[0], p[1]);
            else ctx.lineTo(p[0], p[1]);
          });
          ctx.stroke();
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.8;
          ctx.stroke();
          ctx.restore();
        } else {
          bolt.next -= dt;
          if (bolt.next <= 0) {
            bolt.pts = genBolt(bolt.side);
            bolt.dur = 0.34 + Math.random() * 0.28;
            bolt.life = bolt.dur;
            bolt.next = 0.7 + Math.random() * 1.4;
            const palette = ["#ff00dd", "#00ffff", "#39ff14", "#ffe600"];
            bolt.color = palette[Math.floor(Math.random() * palette.length)];
          }
        }
      }

      synthRafId = global.requestAnimationFrame(drawFrame);
    }

    synthRafId = global.requestAnimationFrame(drawFrame);
  }

  function stopSynthwaveCanvas() {
    if (synthRafId !== null) {
      global.cancelAnimationFrame(synthRafId);
      synthRafId = null;
    }
    if (synthResizeHandler) {
      global.removeEventListener("resize", synthResizeHandler);
      synthResizeHandler = null;
    }
    const existing = $("gamer-synthwave-bg");
    if (existing) existing.remove();
  }

  // ---------------------------------------------------------------------------
  // Secret MLG RGB Gamer Mode (0 KB WebP assets loaded until activated!)
  // ---------------------------------------------------------------------------
  function buildGamerOverlayDom() {
    if ($("gamer-mode-overlay")) return;

    startSynthwaveCanvas();

    // 1. Topbar Nyan Cat + Seamless Animated Pixel-Stepped Wavy Rainbow Trail
    const nyanSlot = $("gamer-nyan-slot");
    if (nyanSlot && !nyanSlot.querySelector(".gamer-nyan-track")) {
      const track = document.createElement("div");
      track.className = "gamer-nyan-track";
      track.setAttribute("aria-hidden", "true");
      track.innerHTML =
        '<div class="gamer-nyan-wave-wrap">' +
        '  <div class="gamer-nyan-wave-scroll"></div>' +
        "</div>" +
        '<img class="gamer-nyan-img" src="gamer/nyan_cat.webp" alt="" decoding="async">' +
        '<span class="gamer-spark s1">&#10022;</span>' +
        '<span class="gamer-spark s2">&#10022;</span>' +
        '<span class="gamer-spark s3">&#10022;</span>' +
        '<span class="gamer-spark s4">&#10022;</span>';
      nyanSlot.appendChild(track);
      nyanSlot.classList.remove("hidden");
    }

    // 2. Fixed Edge Stickers & Bottom-Right RGB Doge Layer (pointer-events: none!)
    const overlay = document.createElement("div");
    overlay.id = "gamer-mode-overlay";
    overlay.className = "gamer-mode-overlay";
    overlay.setAttribute("aria-hidden", "true");
    overlay.innerHTML =
      // Left edge stickers
      '<div class="gamer-sticker gamer-mlg-badge">' +
      '  <svg viewBox="0 0 112 46" class="gamer-mlg-svg" xmlns="http://www.w3.org/2000/svg">' +
      '    <defs><linearGradient id="mlgBg" x1="0" y1="0" x2="1" y2="0">' +
      '      <stop offset="0%" stop-color="#1d4ed8"/><stop offset="52%" stop-color="#1e3a8a"/>' +
      '      <stop offset="52%" stop-color="#dc2626"/><stop offset="100%" stop-color="#b91c1c"/>' +
      '    </linearGradient></defs>' +
      '    <rect x="2" y="2" width="108" height="42" rx="8" fill="url(#mlgBg)" stroke="#f8fafc" stroke-width="3"/>' +
      '    <text x="56" y="31" text-anchor="middle" fill="#ffffff" font-family="Impact, Arial Black, sans-serif" font-size="25" font-weight="900" letter-spacing="2">MLG</text>' +
      '  </svg>' +
      "</div>" +
      '<img class="gamer-sticker gamer-shades-left" src="gamer/pixel_shades.webp" alt="" decoding="async">' +
      '<img class="gamer-sticker gamer-dew-left" src="gamer/mlg_dew.webp" alt="" decoding="async">' +
      '<img class="gamer-sticker gamer-flame-left" src="gamer/pixel_flame.webp" alt="" decoding="async">' +
      // Right edge stickers
      '<img class="gamer-sticker gamer-chip-right" src="gamer/nacho_chip.webp" alt="" decoding="async">' +
      '<div class="gamer-sticker gamer-hitmarker-right">' +
      '  <svg viewBox="0 0 72 72" class="gamer-hitmarker-svg" xmlns="http://www.w3.org/2000/svg">' +
      '    <circle cx="36" cy="36" r="24" fill="none" stroke="#39ff14" stroke-width="3" opacity="0.9"/>' +
      '    <line x1="36" y1="4" x2="36" y2="20" stroke="#39ff14" stroke-width="3.2" stroke-linecap="round"/>' +
      '    <line x1="36" y1="52" x2="36" y2="68" stroke="#39ff14" stroke-width="3.2" stroke-linecap="round"/>' +
      '    <line x1="4" y1="36" x2="20" y2="36" stroke="#39ff14" stroke-width="3.2" stroke-linecap="round"/>' +
      '    <line x1="52" y1="36" x2="68" y2="36" stroke="#39ff14" stroke-width="3.2" stroke-linecap="round"/>' +
      '    <path d="M22 22 L30 30 M50 22 L42 30 M22 50 L30 42 M50 50 L42 42" stroke="#f8fafc" stroke-width="3.5" stroke-linecap="round"/>' +
      '  </svg>' +
      "</div>" +
      '<img class="gamer-sticker gamer-shades-right" src="gamer/pixel_shades.webp" alt="" decoding="async">' +
      '<img class="gamer-sticker gamer-flame-right" src="gamer/pixel_flame.webp" alt="" decoding="async">' +
      // Bottom-right RGB Doge + Comic-Sans callouts
      '<div class="gamer-doge-corner">' +
      '  <span class="doge-callout doge-c1">wow</span>' +
      '  <span class="doge-callout doge-c2">such reward</span>' +
      '  <span class="doge-callout doge-c3" id="doge-callout-train">much train</span>' +
      '  <span class="doge-callout doge-c4" id="doge-callout-gpu">very gpu</span>' +
      '  <img class="gamer-doge-img" src="gamer/doge_rgb.webp" alt="" decoding="async">' +
      "</div>";

    document.body.appendChild(overlay);
    refreshDogeLiveCallout();
  }

  function removeGamerOverlayDom() {
    stopSynthwaveCanvas();
    const overlay = $("gamer-mode-overlay");
    if (overlay) overlay.remove();
    const nyanSlot = $("gamer-nyan-slot");
    if (nyanSlot) {
      nyanSlot.innerHTML = "";
      nyanSlot.classList.add("hidden");
    }
  }

  function refreshDogeLiveCallout() {
    const trainEl = $("doge-callout-train");
    const gpuEl = $("doge-callout-gpu");
    if (!trainEl || !gpuEl) return;
    if (liveSpsValue !== null && Number.isFinite(liveSpsValue) && liveSpsValue > 0) {
      const k = liveSpsValue >= 1000 ? (liveSpsValue / 1000).toFixed(1) + "k" : Math.round(liveSpsValue);
      trainEl.textContent = "much " + k + " sps";
      trainEl.classList.add("sps-pulse");
      gpuEl.textContent = "very gpu";
    } else {
      trainEl.textContent = "much train";
      trainEl.classList.remove("sps-pulse");
      gpuEl.textContent = "very gpu";
    }
  }

  function syncSecretModalOption() {
    const secretBox = $("gamer-secret-section");
    if (secretBox) {
      secretBox.classList.toggle("hidden", !gamerUnlocked);
    }
    const toggleBtn = $("btn-toggle-gamer-modal");
    if (toggleBtn) {
      toggleBtn.textContent = gamerActive ? "Disable RGB Gamer Mode" : "Enable RGB Gamer Mode";
    }
  }

  function enableGamerMode(options) {
    if (flags.nocss) {
      toast("Safe mode (?nocss=1) is active — Gamer Mode disabled.", "warn");
      return;
    }
    const opts = options || {};
    gamerUnlocked = true;
    gamerActive = true;
    safeSetStorage(STORAGE_GAMER_UNLOCKED, "1");
    safeSetStorage(STORAGE_GAMER_ACTIVE, "1");

    document.body.classList.add("rgb-gamer-mode");
    buildGamerOverlayDom();

    const exitPill = $("btn-exit-gamer-mode");
    if (exitPill) exitPill.classList.remove("hidden");
    syncSecretModalOption();

    if (!opts.silent) {
      toast("MLG RGB GAMER MODE UNLOCKED! Press 'Exit Gamer Mode' anytime.", "success");
    }
  }

  function disableGamerMode(silent) {
    gamerActive = false;
    safeSetStorage(STORAGE_GAMER_ACTIVE, "0");
    document.body.classList.remove("rgb-gamer-mode");
    removeGamerOverlayDom();

    const exitPill = $("btn-exit-gamer-mode");
    if (exitPill) exitPill.classList.add("hidden");
    syncSecretModalOption();

    if (!silent) {
      toast("Exited RGB Gamer Mode", "info");
    }
  }

  // ---------------------------------------------------------------------------
  // Hidden Unlock Triggers (Konami Code & 7x Brand Logo Click)
  // ---------------------------------------------------------------------------
  function initUnlockTriggers() {
    // 1. Konami Code listener
    document.addEventListener("keydown", (e) => {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const key = String(e.key || "").toLowerCase();
      if (key === KONAMI_SEQ[konamiPos]) {
        konamiPos += 1;
        if (konamiPos >= KONAMI_SEQ.length) {
          konamiPos = 0;
          if (gamerActive) disableGamerMode(false);
          else enableGamerMode({ silent: false });
        }
      } else {
        konamiPos = key === KONAMI_SEQ[0] ? 1 : 0;
      }
    });

    // 2. Brand logo 7x quick clicks
    const brand = document.querySelector(".brand");
    if (brand) {
      brand.style.cursor = "pointer";
      brand.addEventListener("click", () => {
        const now = Date.now();
        logoClickTimes = logoClickTimes.filter((t) => now - t < 2600);
        logoClickTimes.push(now);
        const count = logoClickTimes.length;
        if (count === 5 || count === 6) {
          brand.classList.remove("brand-spark");
          // Trigger CSS reflow for repeat spark
          void brand.offsetWidth;
          brand.classList.add("brand-spark");
          toast(count === 5 ? "..." : "Almost there...", "info");
        } else if (count >= 7) {
          logoClickTimes = [];
          brand.classList.remove("brand-spark");
          if (gamerActive) disableGamerMode(false);
          else enableGamerMode({ silent: false });
        }
      });
    }

    // Exit pill button
    const exitBtn = $("btn-exit-gamer-mode");
    if (exitBtn) {
      exitBtn.addEventListener("click", () => disableGamerMode(false));
    }
  }

  // ---------------------------------------------------------------------------
  // Theme & Custom CSS Modal / Drawer
  // ---------------------------------------------------------------------------
  function openThemeModal() {
    const modal = $("theme-css-modal");
    if (!modal) return;
    modal.classList.remove("hidden");
    syncSecretModalOption();
  }

  function closeThemeModal() {
    const modal = $("theme-css-modal");
    if (!modal) return;
    modal.classList.add("hidden");
  }

  function renderCssVarsCheatSheet() {
    const grid = $("css-vars-cheatsheet");
    if (!grid) return;
    grid.innerHTML = "";
    CSS_VARS.forEach((v) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "css-var-chip";
      btn.title = "Click to insert " + v.name + " into Custom CSS editor";
      btn.innerHTML =
        '<span class="css-var-dot" style="background:var(' +
        v.name +
        ", " +
        v.def +
        ')"></span>' +
        "<code>" +
        v.name +
        "</code>" +
        '<span class="css-var-label">' +
        v.label +
        "</span>";
      btn.addEventListener("click", () => {
        const editor = $("custom-css-editor");
        if (!editor) return;
        const snippet = ":root {\n  " + v.name + ": " + v.def + ";\n}\n";
        const cur = editor.value || "";
        editor.value = cur ? cur.trimEnd() + "\n" + snippet : snippet;
        editor.dispatchEvent(new Event("input"));
        editor.focus();
      });
      grid.appendChild(btn);
    });
  }

  function initThemeModal() {
    const openBtn = $("btn-theme-css");
    const closeBtn = $("theme-css-close");
    const backdrop = $("theme-css-modal");
    const themeSel = $("theme-select");
    const editor = $("custom-css-editor");
    const resetBtn = $("btn-css-reset");
    const downloadBtn = $("btn-css-download");
    const loadBtn = $("btn-css-load");
    const fileInput = $("css-file-input");
    const secretToggle = $("btn-toggle-gamer-modal");

    if (openBtn) openBtn.addEventListener("click", openThemeModal);
    if (closeBtn) closeBtn.addEventListener("click", closeThemeModal);
    if (backdrop) {
      backdrop.addEventListener("click", (e) => {
        if (e.target === backdrop) closeThemeModal();
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && backdrop && !backdrop.classList.contains("hidden")) {
        closeThemeModal();
      }
    });

    if (themeSel) {
      themeSel.addEventListener("change", () => {
        applyTheme(themeSel.value, true);
        toast("Theme switched to " + themeSel.options[themeSel.selectedIndex].text, "info");
      });
    }

    document.querySelectorAll(".theme-swatch-card").forEach((card) => {
      card.addEventListener("click", () => {
        const picked = card.getAttribute("data-theme-pick") || "default";
        applyTheme(picked, true);
      });
    });

    if (editor) {
      const savedCss = safeGetStorage(STORAGE_CUSTOM_CSS) || "";
      editor.value = savedCss;
      if (!flags.nocss && savedCss) {
        applyCustomCss(savedCss);
      }
      editor.addEventListener("input", () => {
        const val = editor.value;
        safeSetStorage(STORAGE_CUSTOM_CSS, val);
        if (flags.nocss) {
          toast("Saved CSS, but Safe Mode (?nocss=1) is currently active.", "warn");
        } else {
          applyCustomCss(val);
        }
      });
    }

    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        if (editor) editor.value = "";
        safeSetStorage(STORAGE_CUSTOM_CSS, "");
        applyCustomCss("");
        toast("Custom CSS cleared", "info");
      });
    }

    if (downloadBtn) {
      downloadBtn.addEventListener("click", () => {
        const css = (editor && editor.value) || "/* EclipseRL v3.2 Custom Theme */\n:root {\n  --accent: #38bdf8;\n}\n";
        const blob = new Blob([css], { type: "text/css;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "eclipse-rl-custom.css";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        toast("Downloaded eclipse-rl-custom.css", "success");
      });
    }

    if (loadBtn && fileInput) {
      loadBtn.addEventListener("click", () => fileInput.click());
      fileInput.addEventListener("change", () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) return;
        const reader = new FileReader();
        reader.onload = () => {
          const text = typeof reader.result === "string" ? reader.result : "";
          if (editor) editor.value = text;
          safeSetStorage(STORAGE_CUSTOM_CSS, text);
          applyCustomCss(text);
          toast("Loaded Custom CSS from " + file.name, "success");
        };
        reader.readAsText(file);
        fileInput.value = "";
      });
    }

    if (secretToggle) {
      secretToggle.addEventListener("click", () => {
        if (gamerActive) disableGamerMode(false);
        else enableGamerMode({ silent: false });
      });
    }

    renderCssVarsCheatSheet();
  }

  // ---------------------------------------------------------------------------
  // Bootstrap
  // ---------------------------------------------------------------------------
  function init() {
    // Safe Mode (?nocss=1) escape hatch
    const banner = $("nocss-banner");
    if (flags.nocss) {
      if (banner) banner.classList.remove("hidden");
      const exitSafe = $("btn-exit-nocss");
      if (exitSafe) {
        exitSafe.addEventListener("click", () => {
          const url = new URL(global.location.href);
          url.searchParams.delete("nocss");
          global.location.href = url.toString();
        });
      }
    } else if (banner) {
      banner.classList.add("hidden");
    }

    // Restore theme
    const savedTheme = safeGetStorage(STORAGE_THEME) || "default";
    applyTheme(savedTheme, false);

    initThemeModal();
    initUnlockTriggers();
    fetchServerCustomCss();

    // Activate Gamer Mode if URL has ?rgb=1 or ?gamer=1 (unless ?nocss=1)
    if (!flags.nocss) {
      if (flags.rgb) {
        enableGamerMode({ silent: true });
      } else if (safeGetStorage(STORAGE_GAMER_ACTIVE) === "1" && gamerUnlocked) {
        enableGamerMode({ silent: true });
      }
    }
  }

  global.EclipseGamerMode = {
    applyTheme,
    enableGamerMode,
    disableGamerMode,
    openThemeModal,
    closeThemeModal,
    isGamerModeActive: () => gamerActive,
    isSafeMode: () => flags.nocss,
    updateLiveSps(sps) {
      liveSpsValue = sps !== null && sps !== undefined && Number.isFinite(Number(sps)) ? Number(sps) : null;
      if (gamerActive) refreshDogeLiveCallout();
    },
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})(window);
