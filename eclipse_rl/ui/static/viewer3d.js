/*
 * EclipseRL v3.0 — Interactive Offline 3D Arena Viewer (viewer3d.js)
 * Zero external dependencies. Custom 60 FPS perspective 3D Canvas2D engine with
 * Sutherland-Hodgman near-plane clipping, painter's depth sorting, smooth ~20Hz->60Hz
 * frame interpolation, orbital/ball/top/follow cameras, and full visual support for all
 * 6 Rocket League modes: soccar, heatseeker, hoops, snowday, dropshot, rumble.
 *
 * Public API: window.EclipseArenaViewer
 */
(function (global) {
  "use strict";

  // ---------------------------------------------------------------------------
  // Constants & Arena Specifications (Rocket League Unreal Units)
  // ---------------------------------------------------------------------------
  const VALID_MODES = ["soccar", "heatseeker", "hoops", "snowday", "dropshot", "rumble", "custom"];
  const VALID_CAMERAS = ["orbital", "ball", "top", "follow"];

  // Exact 34 Rocket League boost pad coordinates from eclipse_rl/sim.py (big 6 first)
  const SOCCAR_PADS = [
    [-3584, 0, 73], [3584, 0, 73], [-3072, 4096, 73], [3072, 4096, 73], [-3072, -4096, 73], [3072, -4096, 73],
    [0, -4240, 70], [-1792, -4184, 70], [1792, -4184, 70], [-940, -3308, 70], [940, -3308, 70],
    [0, -2816, 70], [-3584, -2484, 70], [3584, -2484, 70], [-1788, -2302, 70], [1788, -2302, 70],
    [-2048, -1036, 70], [0, -1024, 70], [2048, -1036, 70], [-1024, 0, 70], [1024, 0, 70],
    [-2048, 1036, 70], [0, 1024, 70], [2048, 1036, 70], [-1788, 2302, 70], [1788, 2302, 70],
    [-3584, 2484, 70], [3584, 2484, 70], [0, 2816, 70], [-940, 3308, 70], [940, 3308, 70],
    [-1792, 4184, 70], [1792, 4184, 70], [0, 4240, 70]
  ];

  // Hoops 20-pad layout (6 big + 14 small) inside [-2966, 2966] x [-3581, 3581]
  const HOOPS_PADS = [
    [-2432, 0, 73], [2432, 0, 73], [-2176, 2944, 73], [2176, 2944, 73], [-2176, -2944, 73], [2176, -2944, 73],
    [0, -2816, 70], [-1536, -2304, 70], [1536, -2304, 70], [-768, -1536, 70], [768, -1536, 70],
    [-1536, -512, 70], [1536, -512, 70], [0, 0, 70],
    [-1536, 512, 70], [1536, 512, 70], [-768, 1536, 70], [768, 1536, 70],
    [-1536, 2304, 70], [1536, 2304, 70]
  ];

  // Rumble powerup metadata (IDs 1..11 matching sim-modes)
  const RUMBLE_POWERUPS = {
    0: null,
    1:  { key: "spikes",       short: "SPK", name: "Spikes",       color: "#f59e0b", icon: "\u2739" },
    2:  { key: "plunger",      short: "PLG", name: "Plunger",      color: "#ef4444", icon: "\u25CE" },
    3:  { key: "haymaker",     short: "HAY", name: "Haymaker",     color: "#f97316", icon: "\u270A" },
    4:  { key: "boot",         short: "BOT", name: "Boot",         color: "#eab308", icon: "\u26A1" },
    5:  { key: "magnet",       short: "MAG", name: "Magnet",       color: "#38bdf8", icon: "\u2229" },
    6:  { key: "grapple",      short: "GRP", name: "Grapple",      color: "#22c55e", icon: "\u2693" },
    7:  { key: "disruptor",    short: "DIS", name: "Disruptor",    color: "#ec4899", icon: "\u2622" },
    8:  { key: "freezer",      short: "FRZ", name: "Freezer",      color: "#67e8f9", icon: "\u2744" },
    9:  { key: "power_hitter", short: "PWR", name: "Power Hitter", color: "#fbbf24", icon: "\u2605" },
    10: { key: "swapper",      short: "SWP", name: "Swapper",      color: "#a855f7", icon: "\u21C4" },
    11: { key: "tornado",      short: "TRN", name: "Tornado",      color: "#94a3b8", icon: "\u25CC" }
  };

  const TEAM_COLORS = {
    0: {
      primary: "#38bdf8",
      bright: "#7dd3fc",
      dark: "#0369a1",
      deep: "#082f49",
      glow: "rgba(56, 189, 248, 0.55)",
      soft: "rgba(56, 189, 248, 0.14)",
      label: "B"
    },
    1: {
      primary: "#fb923c",
      bright: "#fdba74",
      dark: "#c2410c",
      deep: "#431407",
      glow: "rgba(251, 146, 60, 0.55)",
      soft: "rgba(251, 146, 60, 0.14)",
      label: "O"
    }
  };

  // Precomputed 140 Dropshot hex tiles (70 Blue -Y, 70 Orange +Y)
  // Row counts from center outward: 13, 12, 11, 10, 9, 8, 7 => sum = 70 per half, 140 total
  const DROPSHOT_HEX_R = 395;
  const DROPSHOT_TILES = (function buildDropshotHexGrid() {
    const tiles = [];
    const R = DROPSHOT_HEX_R;
    const dx = Math.sqrt(3) * R; // horizontal spacing (~684 uu)
    const dy = 1.5 * R;          // vertical row spacing (~592.5 uu)
    const rowCounts = [13, 12, 11, 10, 9, 8, 7];

    // Helper to build pointy-top hex vertices centered at (cx, cy)
    function makeHexVerts(cx, cy, radius) {
      const verts = [];
      for (let k = 0; k < 6; k++) {
        const a = (Math.PI / 180) * (60 * k - 30);
        verts.push([cx + Math.cos(a) * radius, cy + Math.sin(a) * radius, 0]);
      }
      return verts;
    }

    // Blue half: indices 0..69 (Y < 0)
    for (let r = 0; r < rowCounts.length; r++) {
      const count = rowCounts[r];
      const y = -(0.55 * R + r * dy);
      const startX = -((count - 1) * dx) * 0.5;
      for (let c = 0; c < count; c++) {
        const x = startX + c * dx;
        tiles.push({
          index: tiles.length,
          team: 0,
          cx: x,
          cy: y,
          verts: makeHexVerts(x, y, R * 0.94),
          innerVerts: makeHexVerts(x, y, R * 0.72)
        });
      }
    }
    // Orange half: indices 70..139 (Y > 0)
    for (let r = 0; r < rowCounts.length; r++) {
      const count = rowCounts[r];
      const y = +(0.55 * R + r * dy);
      const startX = -((count - 1) * dx) * 0.5;
      for (let c = 0; c < count; c++) {
        const x = startX + c * dx;
        tiles.push({
          index: tiles.length,
          team: 1,
          cx: x,
          cy: y,
          verts: makeHexVerts(x, y, R * 0.94),
          innerVerts: makeHexVerts(x, y, R * 0.72)
        });
      }
    }
    return tiles;
  })();

  // True 6-sided hexagonal perimeter for Dropshot arena (wrapping all 140 hex tiles cleanly)
  const DROPSHOT_WALL_RING = (function buildDropshotWall() {
    const rx = 5250;
    const ry = 4600;
    return [
      [-rx * 0.5, -ry],
      [ rx * 0.5, -ry],
      [ rx,         0],
      [ rx * 0.5,  ry],
      [-rx * 0.5,  ry],
      [-rx,         0]
    ];
  })();

  // ---------------------------------------------------------------------------
  // 3D Vector Math Helpers
  // ---------------------------------------------------------------------------
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function v3Sub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  }

  function v3Add(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  }

  function v3Scale(a, s) {
    return [a[0] * s, a[1] * s, a[2] * s];
  }

  function v3Dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function v3Cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]
    ];
  }

  function v3Len(a) {
    return Math.hypot(a[0], a[1], a[2]);
  }

  function v3Norm(a, fallback) {
    const l = Math.hypot(a[0], a[1], a[2]);
    if (l < 1e-6) return fallback ? [fallback[0], fallback[1], fallback[2]] : [0, 1, 0];
    return [a[0] / l, a[1] / l, a[2] / l];
  }

  function v3Lerp(a, b, t) {
    return [
      a[0] + (b[0] - a[0]) * t,
      a[1] + (b[1] - a[1]) * t,
      a[2] + (b[2] - a[2]) * t
    ];
  }

  function orthonormalBasis(fwdRaw, upRaw, fallbackFwd) {
    const fwd = v3Norm(fwdRaw || fallbackFwd || [0, 1, 0], fallbackFwd || [0, 1, 0]);
    let up = v3Norm(upRaw || [0, 0, 1], [0, 0, 1]);
    // Remove component along fwd
    const d = v3Dot(up, fwd);
    up = [up[0] - fwd[0] * d, up[1] - fwd[1] * d, up[2] - fwd[2] * d];
    if (v3Len(up) < 1e-4) {
      up = Math.abs(fwd[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
      const d2 = v3Dot(up, fwd);
      up = v3Norm([up[0] - fwd[0] * d2, up[1] - fwd[1] * d2, up[2] - fwd[2] * d2], [0, 0, 1]);
    } else {
      up = v3Norm(up, [0, 0, 1]);
    }
    const right = v3Norm(v3Cross(fwd, up), [1, 0, 0]);
    return { fwd, right, up };
  }

  function rotToFwdUp(rot, fallbackFwd) {
    if (!rot) return null;
    // 3x3 nested rotation matrix [[r00,r01,r02], ...]
    if (Array.isArray(rot) && rot.length === 3 && Array.isArray(rot[0])) {
      const fwd = [Number(rot[0][0]) || 0, Number(rot[1][0]) || 0, Number(rot[2][0]) || 0];
      const up = [Number(rot[0][2]) || 0, Number(rot[1][2]) || 0, Number(rot[2][2]) || 0];
      return { fwd: v3Norm(fwd, fallbackFwd), up: v3Norm(up, [0, 0, 1]) };
    }
    if (!Array.isArray(rot)) return null;
    if (rot.length === 9) {
      // Row-major 3x3 rotation matrix: col 0 = fwd, col 2 = up
      const fwd = [Number(rot[0]) || 0, Number(rot[3]) || 0, Number(rot[6]) || 0];
      const up = [Number(rot[2]) || 0, Number(rot[5]) || 0, Number(rot[8]) || 0];
      return { fwd: v3Norm(fwd, fallbackFwd), up: v3Norm(up, [0, 0, 1]) };
    }
    if (rot.length === 4) {
      // Quaternion [x, y, z, w]
      const qx = Number(rot[0]) || 0;
      const qy = Number(rot[1]) || 0;
      const qz = Number(rot[2]) || 0;
      const qw = Number(rot[3]) || 1;
      const fwd = [
        1 - 2 * (qy * qy + qz * qz),
        2 * (qx * qy + qw * qz),
        2 * (qx * qz - qw * qy)
      ];
      const up = [
        2 * (qx * qz + qw * qy),
        2 * (qy * qz - qw * qx),
        1 - 2 * (qx * qx + qy * qy)
      ];
      return { fwd: v3Norm(fwd, fallbackFwd), up: v3Norm(up, [0, 0, 1]) };
    }
    if (rot.length >= 3) {
      // Rocket League Euler angles [pitch, yaw, roll] in radians
      const cp = Math.cos(Number(rot[0]) || 0);
      const sp = Math.sin(Number(rot[0]) || 0);
      const cy = Math.cos(Number(rot[1]) || 0);
      const sy = Math.sin(Number(rot[1]) || 0);
      const cr = Math.cos(Number(rot[2]) || 0);
      const sr = Math.sin(Number(rot[2]) || 0);
      const fwd = [cp * cy, cp * sy, sp];
      const up = [-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr];
      return { fwd: v3Norm(fwd, fallbackFwd), up: v3Norm(up, [0, 0, 1]) };
    }
    return null;
  }

  function normalizeMode(m) {
    if (typeof m !== "string") return "soccar";
    const s = m.trim().toLowerCase();
    return VALID_MODES.indexOf(s) !== -1 ? s : "soccar";
  }

  function normalizeCameraMode(m) {
    if (typeof m !== "string") return "orbital";
    const s = m.trim().toLowerCase();
    if (s === "orbit" || s === "orbital" || s === "free") return "orbital";
    if (s === "ball" || s === "ballcam" || s === "ball_cam") return "ball";
    if (s === "top" || s === "top-down" || s === "topdown" || s === "overhead") return "top";
    if (s === "follow" || s === "car" || s === "car_follow" || s === "chase") return "follow";
    return VALID_CAMERAS.indexOf(s) !== -1 ? s : "orbital";
  }

  // ---------------------------------------------------------------------------
  // Arena Geometry Presets
  // ---------------------------------------------------------------------------
  function getArenaBounds(mode) {
    if (mode === "hoops") {
      return {
        halfX: 2966,
        halfY: 3581,
        height: 1820,
        chamfer: 820,
        goalHalfX: 0,
        goalHeight: 0,
        goalDepth: 0
      };
    }
    if (mode === "dropshot") {
      return {
        halfX: 4720,
        halfY: 4920,
        height: 2020,
        chamfer: 2265,
        goalHalfX: 0,
        goalHeight: 0,
        goalDepth: 0
      };
    }
    return {
      halfX: 4096,
      halfY: 5120,
      height: 2044,
      chamfer: 1152,
      goalHalfX: 893,
      goalHeight: 642,
      goalDepth: 880
    };
  }

  function getOctagonRing(bounds) {
    const x = bounds.halfX;
    const y = bounds.halfY;
    const c = bounds.chamfer;
    return [
      [-x + c, -y],
      [x - c, -y],
      [x, -y + c],
      [x, y - c],
      [x - c, y],
      [-x + c, y],
      [-x, y - c],
      [-x, -y + c]
    ];
  }

  // ---------------------------------------------------------------------------
  // Local 3D Car Mesh (Sculpted Octane-style low-poly chassis)
  // Dimensions in UU: length ~144, width ~94, height ~44
  // ---------------------------------------------------------------------------
  const CAR_LOCAL_VERTS = [
    // Lower hull (0..3 bottom, 4..7 beltline)
    [-46, -70, -14], // 0: rear-left-bottom
    [ 46, -70, -14], // 1: rear-right-bottom
    [ 42,  74, -12], // 2: front-right-bottom
    [-42,  74, -12], // 3: front-left-bottom

    [-47, -68,  10], // 4: rear-left-belt
    [ 47, -68,  10], // 5: rear-right-belt
    [ 40,  72,   4], // 6: front-right-nose
    [-40,  72,   4], // 7: front-left-nose

    // Cabin / cockpit roof (8..11)
    [-33, -38,  30], // 8: roof-rear-left
    [ 33, -38,  30], // 9: roof-rear-right
    [ 29,  16,  28], // 10: roof-front-right
    [-29,  16,  28], // 11: roof-front-left

    // Rear spoiler wing (12..15)
    [-46, -74,  28], // 12: wing-left-back
    [ 46, -74,  28], // 13: wing-right-back
    [ 46, -58,  26], // 14: wing-right-front
    [-46, -58,  26]  // 15: wing-left-front
  ];

  // Faces with outward winding (right-handed: (v1-v0) x (v2-v0) points outward)
  const CAR_LOCAL_FACES = [
    // Lower body sides & hood
    { idx: [0, 4, 7, 3], kind: "side", shade: 0.78 },
    { idx: [1, 2, 6, 5], kind: "side", shade: 0.78 },
    { idx: [3, 7, 6, 2], kind: "front", shade: 0.92 },
    { idx: [0, 1, 5, 4], kind: "rear", shade: 0.62 },
    { idx: [7, 11, 10, 6], kind: "hood", shade: 1.05 }, // sloped hood
    { idx: [4, 5, 9, 8], kind: "deck", shade: 0.85 },   // rear deck
    // Cockpit glass & roof
    { idx: [11, 8, 9, 10], kind: "roof", shade: 1.12 },
    { idx: [7, 4, 8, 11], kind: "glass", shade: 0.85 },
    { idx: [5, 6, 10, 9], kind: "glass", shade: 0.85 },
    { idx: [6, 7, 11, 10], kind: "windshield", shade: 0.95 },
    // Spoiler wing (double-sided)
    { idx: [12, 13, 14, 15], kind: "wing", shade: 1.15, doubleSided: true }
  ];

  // ---------------------------------------------------------------------------
  // Built-in Idle Attract-Mode Synthesizer (Adapts to ALL 6 modes!)
  // ---------------------------------------------------------------------------
  function generateAttractFrame(mode, t) {
    const bounds = getArenaBounds(mode);
    const frame = {
      t: t,
      mode: mode,
      score: [2, 1],
      ball: { pos: [0, 0, 120], vel: [0, 0, 0], charge: 0, target_team: 0 },
      cars: [],
      pads: new Array(34).fill(1),
      tiles: null
    };

    // Animate a few boost pads flickering off/on
    for (let i = 0; i < 34; i++) {
      frame.pads[i] = ((Math.floor(t * 0.45 + i * 1.7) % 9) === 0) ? 0 : 1;
    }

    if (mode === "heatseeker") {
      // Dramatic homing curve between Blue (-Y) and Orange (+Y) goals
      const period = 4.2;
      const phase = (t % period) / period; // 0..1
      const goingToOrange = phase < 0.5;
      const u = goingToOrange ? phase * 2 : (phase - 0.5) * 2;
      const y = lerp(goingToOrange ? -4300 : 4300, goingToOrange ? 4300 : -4300, u);
      const curveSign = Math.floor(t / period) % 2 === 0 ? 1 : -1;
      const x = Math.sin(u * Math.PI) * 2200 * curveSign * (goingToOrange ? 1 : -1);
      const z = 140 + Math.sin(u * Math.PI) * 1150;
      const vy = (goingToOrange ? 1 : -1) * (2400 + u * 2100);
      const vx = Math.cos(u * Math.PI) * 1900 * curveSign;
      const vz = Math.cos(u * Math.PI) * 900;
      frame.ball = {
        pos: [x, y, z],
        vel: [vx, vy, vz],
        charge: 0,
        target_team: goingToOrange ? 1 : 0
      };
    } else if (mode === "hoops") {
      // High arcing swish shots over the glowing hoops rims
      const period = 5.0;
      const phase = (t % period) / period;
      const toOrange = phase < 0.5;
      const u = toOrange ? phase * 2 : (phase - 0.5) * 2;
      const yStart = toOrange ? -1600 : 1600;
      const yEnd = toOrange ? 3180 : -3180;
      const y = lerp(yStart, yEnd, u);
      const x = Math.sin(u * Math.PI * 1.1) * 1100 * (toOrange ? 1 : -1);
      const z = 140 + Math.sin(u * Math.PI) * 1320 + (u > 0.78 ? (1 - (u - 0.78) / 0.22) * 260 : 0);
      frame.ball = {
        pos: [x, y, Math.max(105, z)],
        vel: [Math.cos(u * Math.PI) * 900, (toOrange ? 1 : -1) * 1850, Math.cos(u * Math.PI) * 1200],
        charge: 0,
        target_team: toOrange ? 1 : 0
      };
    } else if (mode === "snowday") {
      // Fast flat gliding puck carving around the icy rink corners
      const w = t * 0.85;
      const px = Math.sin(w * 1.3) * 2750;
      const py = Math.cos(w * 0.9) * 3700;
      const vx = Math.cos(w * 1.3) * 2750 * 0.85 * 1.3;
      const vy = -Math.sin(w * 0.9) * 3700 * 0.85 * 0.9;
      frame.ball = {
        pos: [px, py, 32],
        vel: [vx, vy, 0],
        charge: 0,
        target_team: 0
      };
    } else if (mode === "dropshot") {
      // Charged ball slamming down onto the 140 hex floor tiles
      const bounceFreq = 1.65;
      const bouncePhase = (t * bounceFreq) % 1;
      const z = 110 + 4 * bouncePhase * (1 - bouncePhase) * 1280;
      const w = t * 0.65;
      const bx = Math.sin(w * 1.4) * 2600;
      const by = Math.cos(w * 0.95) * 3000;
      const charge = Math.floor(t * 0.5) % 3; // cycles 0 -> 1 -> 2
      frame.ball = {
        pos: [bx, by, z],
        vel: [Math.cos(w * 1.4) * 1400, -Math.sin(w * 0.95) * 1500, (0.5 - bouncePhase) * 2600],
        charge: charge,
        target_team: by >= 0 ? 1 : 0
      };
      // Dynamic hex tile damage state (140 tiles)
      const tiles = new Array(140).fill(0);
      for (let i = 0; i < 140; i++) {
        const tile = DROPSHOT_TILES[i];
        const wave = Math.sin(tile.cx * 0.0011 + t * 0.35) * Math.cos(tile.cy * 0.0011 - t * 0.25);
        const distBall = Math.hypot(tile.cx - bx, tile.cy - by);
        if (distBall < 620 && bouncePhase < 0.22) {
          tiles[i] = 2;
        } else if (wave > 0.68) {
          tiles[i] = 2;
        } else if (wave > 0.34) {
          tiles[i] = 1;
        }
      }
      frame.tiles = tiles;
    } else {
      // Soccar & Rumble: sweeping figure-8 aerial rallies
      const w = t * 0.72;
      const bx = Math.sin(w * 1.35) * 2550;
      const by = Math.sin(w * 0.78) * 3400;
      const bounce = Math.abs(Math.sin(t * 1.35));
      const bz = 95 + bounce * 980;
      frame.ball = {
        pos: [bx, by, bz],
        vel: [Math.cos(w * 1.35) * 1950, Math.cos(w * 0.78) * 1800, Math.cos(t * 1.35) * 900],
        charge: 0,
        target_team: 0
      };
    }

    // 4 dynamic 2v2 cars chasing/supporting the ball
    const carDefs = [
      { id: 0, team: 0, orbitR: 1350, speed: 1.05, phase: 0.0,  powerup: 5 }, // Magnet
      { id: 1, team: 0, orbitR: 2100, speed: 0.82, phase: 2.1,  powerup: 1 }, // Spikes
      { id: 2, team: 1, orbitR: 1450, speed: 0.98, phase: 3.2,  powerup: 2 }, // Plunger
      { id: 3, team: 1, orbitR: 2250, speed: 0.78, phase: 5.0,  powerup: 11 } // Tornado
    ];
    const scaleX = bounds.halfX / 4096;
    const scaleY = bounds.halfY / 5120;

    for (let i = 0; i < carDefs.length; i++) {
      const cd = carDefs[i];
      const ang = t * cd.speed + cd.phase;
      const targetX = frame.ball.pos[0] * 0.45 + Math.cos(ang) * cd.orbitR * scaleX;
      const targetY = frame.ball.pos[1] * 0.45 + Math.sin(ang) * cd.orbitR * scaleY + (cd.team === 0 ? -700 : 700) * scaleY;
      const cx = clamp(targetX, -bounds.halfX * 0.82, bounds.halfX * 0.82);
      const cy = clamp(targetY, -bounds.halfY * 0.82, bounds.halfY * 0.82);

      // Next-step estimate for smooth tangent forward vector
      const ang2 = (t + 0.04) * cd.speed + cd.phase;
      const nx = clamp(frame.ball.pos[0] * 0.45 + Math.cos(ang2) * cd.orbitR * scaleX, -bounds.halfX * 0.82, bounds.halfX * 0.82);
      const ny = clamp(frame.ball.pos[1] * 0.45 + Math.sin(ang2) * cd.orbitR * scaleY + (cd.team === 0 ? -700 : 700) * scaleY, -bounds.halfY * 0.82, bounds.halfY * 0.82);

      // Occasional stylish jump/aerial for lead cars
      const aerialCycle = ((t * 0.42 + i * 1.37) % 1);
      const jumping = (i === 0 || i === 2) && aerialCycle < 0.28;
      const cz = jumping ? 20 + Math.sin((aerialCycle / 0.28) * Math.PI) * 520 : 18;
      const vz = jumping ? Math.cos((aerialCycle / 0.28) * Math.PI) * 650 : 0;

      const vx = (nx - cx) / 0.04;
      const vy = (ny - cy) / 0.04;
      const spd = Math.hypot(vx, vy, vz);
      const fwd = v3Norm([vx, vy, jumping ? vz * 0.45 : 0], [0, cd.team === 0 ? 1 : -1, 0]);
      const up = jumping
        ? v3Norm([-fwd[2] * fwd[0], -fwd[2] * fwd[1], 1], [0, 0, 1])
        : [0, 0, 1];

      const boostVal = 20 + 78 * (0.5 + 0.5 * Math.sin(t * 0.9 + i * 1.9));
      const powerupActive = mode === "rumble" && ((Math.floor(t * 0.5 + i) % 3) === 0);

      frame.cars.push({
        id: cd.id,
        team: cd.team,
        pos: [cx, cy, cz],
        vel: [vx, vy, vz],
        fwd: fwd,
        up: up,
        boost: boostVal,
        on_ground: !jumping,
        supersonic: spd > 1900 || (i % 2 === 0 && Math.sin(t * 1.2 + i) > 0.35),
        demoed: false,
        powerup: mode === "rumble" ? cd.powerup : 0,
        powerup_active: powerupActive
      });
    }

    return frame;
  }

  // ---------------------------------------------------------------------------
  // Main Class: EclipseArenaViewer
  // ---------------------------------------------------------------------------
  class EclipseArenaViewer {
    constructor(canvasElement, options) {
      const opts = options && typeof options === "object" ? options : {};
      if (typeof canvasElement === "string") {
        this.canvas = document.querySelector(canvasElement);
      } else {
        this.canvas = canvasElement;
      }
      if (!this.canvas) {
        throw new Error("EclipseArenaViewer requires a valid canvas element");
      }

      this.ctx = this.canvas.getContext("2d", { alpha: false });
      this.mode = normalizeMode(opts.mode || "soccar");
      this.cameraMode = normalizeCameraMode(opts.cameraMode || "orbital");
      this.carIndex = Math.max(0, Number(opts.carIndex) || 0);

      // Dimensions & HiDPI
      this.width = 0;
      this.height = 0;
      this.dpr = 1;

      // Frame interpolation state
      this._hasLiveFrames = false;
      this._prevFrame = null;
      this._currFrame = null;
      this._prevRecvMs = 0;
      this._currRecvMs = 0;
      this._frameIntervalMs = 50; // ~20 Hz nominal
      this._lastScore = [0, 0];
      this._goalFlash = { active: false, team: 0, startMs: 0 };

      // Visual trails & transient effects
      this._ballTrail = [];       // [{pos:[x,y,z], speed, team, charge}]
      this._carTrails = new Map(); // carId -> [{pos, team, supersonic}]
      this._demoBursts = [];      // [{pos, team, startMs}]
      this._carPrevDemoed = new Map();
      this._carPrevBoost = new Map();

      // Orbital camera spherical params
      this._orbitYaw = 0.64;
      this._orbitPitch = 0.44;
      this._orbitDist = 8200;
      this._orbitTargetYaw = this._orbitYaw;
      this._orbitTargetPitch = this._orbitPitch;
      this._orbitTargetDist = this._orbitDist;
      this._userInteracted = false;

      // Smoothed camera world state
      this._camEye = [5600, -5200, 3800];
      this._camTarget = [0, 0, 200];
      this._camUp = [0, 0, 1];
      this._camFovDeg = 48;

      // Pointer drag state
      this._dragging = false;
      this._dragLastX = 0;
      this._dragLastY = 0;

      // Timing & lifecycle
      this._destroyed = false;
      this._rafId = null;
      this._lastTickMs = performance.now();
      this._startMs = this._lastTickMs;
      this._fpsSmoothed = 60;

      // Bind listeners
      this._onMouseDown = this._handleMouseDown.bind(this);
      this._onMouseMove = this._handleMouseMove.bind(this);
      this._onMouseUp = this._handleMouseUp.bind(this);
      this._onWheel = this._handleWheel.bind(this);
      this._onDblClick = this._handleDblClick.bind(this);
      this._onTouchStart = this._handleTouchStart.bind(this);
      this._onTouchMove = this._handleTouchMove.bind(this);
      this._onTouchEnd = this._handleTouchEnd.bind(this);
      this._onWindowResize = () => this.resize();
      this._onContextMenu = (e) => e.preventDefault();

      this._attachListeners();
      this.resize();
      this._snapCameraToMode();
      this._startLoop();
    }

    // -------------------------------------------------------------------------
    // Public API
    // -------------------------------------------------------------------------
    pushFrame(arenaFrame) {
      if (this._destroyed || !arenaFrame || typeof arenaFrame !== "object") return;
      const now = performance.now();
      const normalized = this._sanitizeFrame(arenaFrame);

      // Sync mode if specified by incoming frame
      if (arenaFrame.mode) {
        const nextMode = normalizeMode(arenaFrame.mode);
        if (nextMode !== this.mode) {
          this.mode = nextMode;
          this._clearTrails();
        }
      }

      if (!this._hasLiveFrames) {
        this._hasLiveFrames = true;
        this._clearTrails();
        this._prevFrame = normalized;
        this._currFrame = normalized;
        this._prevRecvMs = now - 50;
        this._currRecvMs = now;
        this._lastScore = [normalized.score[0], normalized.score[1]];
      } else {
        // Detect goal score changes for subtle goal-flash ring
        if (normalized.score[0] > this._lastScore[0]) {
          this._goalFlash = { active: true, team: 0, startMs: now };
        } else if (normalized.score[1] > this._lastScore[1]) {
          this._goalFlash = { active: true, team: 1, startMs: now };
        }
        this._lastScore = [normalized.score[0], normalized.score[1]];

        const dtMs = now - this._currRecvMs;
        if (dtMs > 8 && dtMs < 500) {
          this._frameIntervalMs = lerp(this._frameIntervalMs, dtMs, 0.25);
        }

        // Detect teleport / kickoff reset (huge ball jump) -> snap cleanly
        const ballJump = v3Len(v3Sub(normalized.ball.pos, this._currFrame.ball.pos));
        if (ballJump > 1400) {
          this._prevFrame = normalized;
          this._ballTrail.length = 0;
          this._carTrails.clear();
        } else {
          this._prevFrame = this._currFrame;
        }
        this._prevRecvMs = this._currRecvMs;
        this._currFrame = normalized;
        this._currRecvMs = now;
      }

      // Detect demo transitions for shockwave ring
      for (let i = 0; i < normalized.cars.length; i++) {
        const c = normalized.cars[i];
        const wasDemoed = this._carPrevDemoed.get(c.id) || false;
        if (c.demoed && !wasDemoed) {
          this._demoBursts.push({
            pos: [c.pos[0], c.pos[1], Math.max(40, c.pos[2])],
            team: c.team,
            startMs: now
          });
        }
        this._carPrevDemoed.set(c.id, !!c.demoed);
      }
    }

    setCameraMode(mode, carIndex) {
      this.cameraMode = normalizeCameraMode(mode);
      if (carIndex !== undefined && carIndex !== null) {
        this.carIndex = Math.max(0, Number(carIndex) || 0);
      }
      if (this.canvas && !this._dragging) {
        this.canvas.style.cursor = (this.cameraMode === "orbital" || this.cameraMode === "ball") ? "grab" : "default";
      }
    }

    resetToAttract() {
      this._hasLiveFrames = false;
      this._prevFrame = null;
      this._currFrame = null;
      this._clearTrails();
    }

    setMode(modeString) {
      const next = normalizeMode(modeString);
      if (next !== this.mode) {
        this.mode = next;
        this._clearTrails();
        // Gently adjust orbital distance to fit smaller hoops court vs full stadium
        if (next === "hoops") {
          this._orbitTargetDist = clamp(this._orbitTargetDist, 4200, 6800);
        } else if (this._orbitTargetDist < 6200) {
          this._orbitTargetDist = 8200;
        }
      }
    }

    resize() {
      if (this._destroyed || !this.canvas) return;
      const parent = this.canvas.parentElement;
      const rect = this.canvas.getBoundingClientRect();
      let cssW = Math.round(rect.width || this.canvas.clientWidth || (parent ? parent.clientWidth : 0));
      let cssH = Math.round(rect.height || this.canvas.clientHeight || (parent ? parent.clientHeight : 0));
      if (cssW <= 0 || cssH <= 0) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const pixelW = Math.max(1, Math.round(cssW * dpr));
      const pixelH = Math.max(1, Math.round(cssH * dpr));

      if (this.canvas.width !== pixelW || this.canvas.height !== pixelH || this.dpr !== dpr) {
        this.canvas.width = pixelW;
        this.canvas.height = pixelH;
        this.width = cssW;
        this.height = cssH;
        this.dpr = dpr;
      }
    }

    destroy() {
      if (this._destroyed) return;
      this._destroyed = true;
      if (this._rafId !== null) {
        cancelAnimationFrame(this._rafId);
        this._rafId = null;
      }
      this._detachListeners();
      this._ballTrail.length = 0;
      this._carTrails.clear();
      this._demoBursts.length = 0;
    }

    // -------------------------------------------------------------------------
    // Input Listeners
    // -------------------------------------------------------------------------
    _attachListeners() {
      const c = this.canvas;
      c.style.cursor = "grab";
      c.addEventListener("mousedown", this._onMouseDown);
      window.addEventListener("mousemove", this._onMouseMove);
      window.addEventListener("mouseup", this._onMouseUp);
      c.addEventListener("wheel", this._onWheel, { passive: false });
      c.addEventListener("dblclick", this._onDblClick);
      c.addEventListener("contextmenu", this._onContextMenu);
      c.addEventListener("touchstart", this._onTouchStart, { passive: false });
      window.addEventListener("touchmove", this._onTouchMove, { passive: false });
      window.addEventListener("touchend", this._onTouchEnd);
      window.addEventListener("resize", this._onWindowResize);

      if (typeof ResizeObserver !== "undefined") {
        this._resizeObserver = new ResizeObserver(() => this.resize());
        this._resizeObserver.observe(c);
        if (c.parentElement) this._resizeObserver.observe(c.parentElement);
      }
    }

    _detachListeners() {
      const c = this.canvas;
      if (c) {
        c.removeEventListener("mousedown", this._onMouseDown);
        c.removeEventListener("wheel", this._onWheel);
        c.removeEventListener("dblclick", this._onDblClick);
        c.removeEventListener("contextmenu", this._onContextMenu);
        c.removeEventListener("touchstart", this._onTouchStart);
      }
      window.removeEventListener("mousemove", this._onMouseMove);
      window.removeEventListener("mouseup", this._onMouseUp);
      window.removeEventListener("touchmove", this._onTouchMove);
      window.removeEventListener("touchend", this._onTouchEnd);
      window.removeEventListener("resize", this._onWindowResize);
      if (this._resizeObserver) {
        this._resizeObserver.disconnect();
        this._resizeObserver = null;
      }
    }

    _handleMouseDown(e) {
      if (this._destroyed) return;
      if (e.button !== 0 && e.button !== 2) return;
      this._dragging = true;
      this._userInteracted = true;
      this._dragLastX = e.clientX;
      this._dragLastY = e.clientY;
      this.canvas.style.cursor = "grabbing";
    }

    _handleMouseMove(e) {
      if (!this._dragging || this._destroyed) return;
      const dx = e.clientX - this._dragLastX;
      const dy = e.clientY - this._dragLastY;
      this._dragLastX = e.clientX;
      this._dragLastY = e.clientY;
      this._orbitTargetYaw -= dx * 0.0068;
      this._orbitTargetPitch = clamp(this._orbitTargetPitch + dy * 0.0058, 0.08, 1.48);
    }

    _handleMouseUp() {
      if (!this._dragging) return;
      this._dragging = false;
      if (this.canvas) this.canvas.style.cursor = "grab";
    }

    _handleWheel(e) {
      if (this._destroyed) return;
      e.preventDefault();
      this._userInteracted = true;
      const factor = Math.exp(clamp(e.deltaY, -300, 300) * 0.0012);
      this._orbitTargetDist = clamp(this._orbitTargetDist * factor, 2200, 15800);
    }

    _handleDblClick() {
      this._orbitTargetYaw = 0.64;
      this._orbitTargetPitch = 0.44;
      this._orbitTargetDist = this.mode === "hoops" ? 5800 : 8200;
    }

    _handleTouchStart(e) {
      if (this._destroyed || e.touches.length !== 1) return;
      e.preventDefault();
      this._dragging = true;
      this._userInteracted = true;
      this._dragLastX = e.touches[0].clientX;
      this._dragLastY = e.touches[0].clientY;
    }

    _handleTouchMove(e) {
      if (!this._dragging || this._destroyed || e.touches.length !== 1) return;
      e.preventDefault();
      const dx = e.touches[0].clientX - this._dragLastX;
      const dy = e.touches[0].clientY - this._dragLastY;
      this._dragLastX = e.touches[0].clientX;
      this._dragLastY = e.touches[0].clientY;
      this._orbitTargetYaw -= dx * 0.0075;
      this._orbitTargetPitch = clamp(this._orbitTargetPitch + dy * 0.0065, 0.08, 1.48);
    }

    _handleTouchEnd() {
      this._dragging = false;
    }

    // -------------------------------------------------------------------------
    // Frame Sanitization & 60 FPS Interpolation
    // -------------------------------------------------------------------------
    _sanitizeFrame(raw) {
      const ballRaw = raw.ball || {};
      const bPosSrc = Array.isArray(raw.ball_pos) && raw.ball_pos.length >= 3 ? raw.ball_pos : ballRaw.pos;
      const bVelSrc = Array.isArray(raw.ball_vel) && raw.ball_vel.length >= 3 ? raw.ball_vel : ballRaw.vel;
      const bPos = Array.isArray(bPosSrc) && bPosSrc.length >= 3
        ? [Number(bPosSrc[0]) || 0, Number(bPosSrc[1]) || 0, Number(bPosSrc[2]) || 0]
        : [0, 0, 93];
      const bVel = Array.isArray(bVelSrc) && bVelSrc.length >= 3
        ? [Number(bVelSrc[0]) || 0, Number(bVelSrc[1]) || 0, Number(bVelSrc[2]) || 0]
        : [0, 0, 0];

      const carsRaw = Array.isArray(raw.cars) ? raw.cars : [];
      const cars = new Array(carsRaw.length);
      for (let i = 0; i < carsRaw.length; i++) {
        const c = carsRaw[i] || {};
        const team = c.team ? 1 : 0;
        const pos = Array.isArray(c.pos) && c.pos.length >= 3
          ? [Number(c.pos[0]) || 0, Number(c.pos[1]) || 0, Number(c.pos[2]) || 0]
          : [0, team === 0 ? -1500 : 1500, 17];
        const vel = Array.isArray(c.vel) && c.vel.length >= 3
          ? [Number(c.vel[0]) || 0, Number(c.vel[1]) || 0, Number(c.vel[2]) || 0]
          : [0, 0, 0];
        const defaultFwd = v3Len(vel) > 50 ? v3Norm(vel) : [0, team === 0 ? 1 : -1, 0];
        const rotBasis = (!Array.isArray(c.fwd) || !Array.isArray(c.up)) && c.rot
          ? rotToFwdUp(c.rot, defaultFwd)
          : null;
        const fwd = Array.isArray(c.fwd) && c.fwd.length >= 3
          ? [Number(c.fwd[0]) || 0, Number(c.fwd[1]) || 0, Number(c.fwd[2]) || 0]
          : (rotBasis ? rotBasis.fwd : defaultFwd);
        const up = Array.isArray(c.up) && c.up.length >= 3
          ? [Number(c.up[0]) || 0, Number(c.up[1]) || 0, Number(c.up[2]) || 0]
          : (rotBasis ? rotBasis.up : [0, 0, 1]);
        const id = c.id !== undefined && c.id !== null ? c.id : i;
        cars[i] = {
          id: id,
          team: team,
          pos: pos,
          vel: vel,
          fwd: fwd,
          up: up,
          boost: clamp(Number(c.boost) || 0, 0, 100),
          on_ground: c.on_ground !== undefined ? Boolean(c.on_ground) : (pos[2] < 45),
          supersonic: Boolean(c.supersonic),
          demoed: Boolean(c.demoed),
          powerup: clamp(Math.round(Number(c.powerup) || 0), 0, 11),
          powerup_active: Boolean(c.powerup_active)
        };
      }

      let score;
      if (Array.isArray(raw.score) && raw.score.length >= 2) {
        score = [Number(raw.score[0]) || 0, Number(raw.score[1]) || 0];
      } else if (raw.blue_score !== undefined || raw.orange_score !== undefined) {
        score = [Number(raw.blue_score) || 0, Number(raw.orange_score) || 0];
      } else {
        score = [0, 0];
      }

      const tilesSrc = Array.isArray(raw.dropshot_tiles) ? raw.dropshot_tiles : (Array.isArray(raw.tiles) ? raw.tiles : null);

      return {
        t: Number(raw.t) || 0,
        step: raw.step !== undefined && raw.step !== null ? Number(raw.step) : null,
        time_remaining: raw.time_remaining !== undefined && raw.time_remaining !== null ? Number(raw.time_remaining) : null,
        is_overtime: Boolean(raw.is_overtime),
        mode: raw.mode ? normalizeMode(raw.mode) : this.mode,
        score: score,
        ball: {
          pos: bPos,
          vel: bVel,
          charge: clamp(Math.round(Number(ballRaw.charge !== undefined ? ballRaw.charge : raw.ball_charge) || 0), 0, 2),
          target_team: (ballRaw.target_team !== undefined ? ballRaw.target_team : raw.target_team) ? 1 : 0
        },
        cars: cars,
        pads: Array.isArray(raw.pads) ? raw.pads : null,
        tiles: tilesSrc
      };
    }

    _getInterpolatedFrame(nowMs) {
      if (!this._hasLiveFrames || !this._currFrame) {
        return generateAttractFrame(this.mode, (nowMs - this._startMs) * 0.001);
      }
      const prev = this._prevFrame || this._currFrame;
      const curr = this._currFrame;
      const interval = clamp(this._frameIntervalMs, 16, 150);
      const elapsed = nowMs - this._currRecvMs;
      // Alpha in [0, 1] blends prev -> curr; mild capped extrapolation up to 1.25 smooths jitter
      const alpha = clamp(elapsed / interval, 0, 1.25);
      const blend = Math.min(alpha, 1.0);
      const extrapSec = alpha > 1.0 ? ((alpha - 1.0) * interval * 0.001) : 0;

      // Interpolate ball
      let bPos = v3Lerp(prev.ball.pos, curr.ball.pos, blend);
      if (extrapSec > 0) {
        bPos = [
          bPos[0] + curr.ball.vel[0] * extrapSec,
          bPos[1] + curr.ball.vel[1] * extrapSec,
          Math.max(40, bPos[2] + curr.ball.vel[2] * extrapSec)
        ];
      }
      const bVel = v3Lerp(prev.ball.vel, curr.ball.vel, blend);

      // Map prev cars by id
      const prevMap = new Map();
      for (let i = 0; i < prev.cars.length; i++) {
        prevMap.set(prev.cars[i].id, prev.cars[i]);
      }

      const cars = new Array(curr.cars.length);
      for (let i = 0; i < curr.cars.length; i++) {
        const cc = curr.cars[i];
        const pc = prevMap.get(cc.id) || cc;
        const jumpDist = v3Len(v3Sub(cc.pos, pc.pos));
        const useSnap = jumpDist > 900 || cc.demoed !== pc.demoed;

        let cPos = useSnap ? [cc.pos[0], cc.pos[1], cc.pos[2]] : v3Lerp(pc.pos, cc.pos, blend);
        if (!useSnap && extrapSec > 0 && !cc.demoed) {
          cPos = [
            cPos[0] + cc.vel[0] * extrapSec,
            cPos[1] + cc.vel[1] * extrapSec,
            Math.max(12, cPos[2] + cc.vel[2] * extrapSec)
          ];
        }
        const cVel = useSnap ? cc.vel : v3Lerp(pc.vel, cc.vel, blend);
        const cFwd = useSnap ? cc.fwd : v3Norm(v3Lerp(pc.fwd, cc.fwd, blend), cc.fwd);
        const cUp = useSnap ? cc.up : v3Norm(v3Lerp(pc.up, cc.up, blend), cc.up);
        const cBoost = useSnap ? cc.boost : lerp(pc.boost, cc.boost, blend);

        // Detect active boosting from boost depletion or supersonic
        const prevB = this._carPrevBoost.get(cc.id);
        const isBoosting = !cc.demoed && (
          cc.supersonic ||
          (prevB !== undefined && prevB - cc.boost > 0.15 && cc.boost > 0.1)
        );
        this._carPrevBoost.set(cc.id, cc.boost);

        cars[i] = {
          id: cc.id,
          team: cc.team,
          pos: cPos,
          vel: cVel,
          fwd: cFwd,
          up: cUp,
          boost: cBoost,
          on_ground: cc.on_ground,
          supersonic: cc.supersonic,
          boosting: isBoosting,
          demoed: cc.demoed,
          powerup: cc.powerup,
          powerup_active: cc.powerup_active
        };
      }

      return {
        t: lerp(prev.t, curr.t, blend),
        mode: this.mode,
        score: curr.score,
        ball: {
          pos: bPos,
          vel: bVel,
          charge: curr.ball.charge,
          target_team: curr.ball.target_team
        },
        cars: cars,
        pads: curr.pads,
        tiles: curr.tiles
      };
    }

    _clearTrails() {
      this._ballTrail.length = 0;
      this._carTrails.clear();
      this._demoBursts.length = 0;
    }

    // -------------------------------------------------------------------------
    // Camera Update & 3D Projection Math
    // -------------------------------------------------------------------------
    _snapCameraToMode() {
      const dist = this.mode === "hoops" ? 5800 : 8200;
      this._orbitDist = dist;
      this._orbitTargetDist = dist;
      const cosP = Math.cos(this._orbitPitch);
      this._camEye = [
        Math.cos(this._orbitYaw) * cosP * dist,
        Math.sin(this._orbitYaw) * cosP * dist,
        Math.sin(this._orbitPitch) * dist + 220
      ];
      this._camTarget = [0, 0, 220];
      this._camUp = [0, 0, 1];
    }

    _updateCamera(frame, dt) {
      const smooth = 1 - Math.exp(-7.5 * dt);
      const orbitSmooth = 1 - Math.exp(-12.0 * dt);

      // Gentle idle showcase rotation only in attract mode before user touches mouse
      if (!this._hasLiveFrames && !this._userInteracted && this.cameraMode === "orbital") {
        this._orbitTargetYaw += dt * 0.14;
      }

      this._orbitYaw = lerp(this._orbitYaw, this._orbitTargetYaw, orbitSmooth);
      this._orbitPitch = lerp(this._orbitPitch, this._orbitTargetPitch, orbitSmooth);
      this._orbitDist = lerp(this._orbitDist, this._orbitTargetDist, orbitSmooth);

      let desiredEye, desiredTarget, desiredUp = [0, 0, 1];
      const bounds = getArenaBounds(this.mode);
      const bPos = frame.ball.pos;

      if (this.cameraMode === "top") {
        // Overhead tactical view: Blue (-Y) on left, Orange (+Y) on right so 16:9 fills cleanly!
        const topHeight = this.mode === "hoops" ? 8400 : 11400;
        desiredEye = [80, 0, topHeight];
        desiredTarget = [0, 0, 0];
        desiredUp = [-1, 0, 0]; // +Y points right, -Y points left, -X points up
      } else if (this.cameraMode === "ball") {
        // Dynamic ball-tracking broadcast camera (mouse drag still adjusts viewing angle!)
        const dist = clamp(this._orbitDist * 0.48, 1800, 5600);
        const pitch = clamp(this._orbitPitch, 0.18, 1.15);
        const cosP = Math.cos(pitch);
        desiredTarget = [bPos[0] * 0.85, bPos[1] * 0.85, Math.max(120, bPos[2] * 0.85)];
        desiredEye = [
          clamp(desiredTarget[0] + Math.cos(this._orbitYaw) * cosP * dist, -bounds.halfX * 1.45, bounds.halfX * 1.45),
          clamp(desiredTarget[1] + Math.sin(this._orbitYaw) * cosP * dist, -bounds.halfY * 1.45, bounds.halfY * 1.45),
          Math.max(420, desiredTarget[2] + Math.sin(pitch) * dist)
        ];
      } else if (this.cameraMode === "follow" && frame.cars.length > 0) {
        const idx = clamp(this.carIndex, 0, frame.cars.length - 1);
        const car = frame.cars[idx];
        // Blend car forward and car-to-ball vector for classic RL ball-cam chase feel
        const toBall = v3Sub(bPos, car.pos);
        const distBall = v3Len(toBall);
        const flatFwd = v3Norm([car.fwd[0], car.fwd[1], 0], [0, car.team === 0 ? 1 : -1, 0]);
        const lookDir = distBall > 220
          ? v3Norm(v3Lerp(flatFwd, v3Norm([toBall[0], toBall[1], 0], flatFwd), 0.72), flatFwd)
          : flatFwd;
        desiredEye = [
          car.pos[0] - lookDir[0] * 1180,
          car.pos[1] - lookDir[1] * 1180,
          Math.max(240, car.pos[2] + 380)
        ];
        desiredTarget = [
          lerp(car.pos[0] + lookDir[0] * 550, bPos[0], 0.55),
          lerp(car.pos[1] + lookDir[1] * 550, bPos[1], 0.55),
          lerp(car.pos[2] + 120, bPos[2], 0.55)
        ];
      } else {
        // Default: Orbital stadium view
        const cosP = Math.cos(this._orbitPitch);
        desiredTarget = [0, 0, 220];
        desiredEye = [
          Math.cos(this._orbitYaw) * cosP * this._orbitDist,
          Math.sin(this._orbitYaw) * cosP * this._orbitDist,
          Math.sin(this._orbitPitch) * this._orbitDist + 220
        ];
      }

      this._camEye = v3Lerp(this._camEye, desiredEye, smooth);
      this._camTarget = v3Lerp(this._camTarget, desiredTarget, smooth);
      this._camUp = v3Norm(v3Lerp(this._camUp, desiredUp, smooth), [0, 0, 1]);
    }

    _buildCameraTransform() {
      const fwd = v3Norm(v3Sub(this._camTarget, this._camEye), [0, 1, 0]);
      let right = v3Cross(fwd, this._camUp);
      if (v3Len(right) < 1e-4) {
        right = v3Cross(fwd, [0, 1, 0]);
      }
      right = v3Norm(right, [1, 0, 0]);
      const up = v3Norm(v3Cross(right, fwd), [0, 0, 1]);

      const fovRad = (this._camFovDeg * Math.PI) / 180;
      const focal = (this.height * 0.5) / Math.tan(fovRad * 0.5);
      return {
        eye: this._camEye,
        fwd: fwd,
        right: right,
        up: up,
        focal: focal,
        cx: this.width * 0.5,
        cy: this.height * 0.5,
        near: 80
      };
    }

    // Transform world point to camera space: [camX (right), camY (up), camZ (depth forward)]
    _toCam(cam, p) {
      const dx = p[0] - cam.eye[0];
      const dy = p[1] - cam.eye[1];
      const dz = p[2] - cam.eye[2];
      return [
        dx * cam.right[0] + dy * cam.right[1] + dz * cam.right[2],
        dx * cam.up[0] + dy * cam.up[1] + dz * cam.up[2],
        dx * cam.fwd[0] + dy * cam.fwd[1] + dz * cam.fwd[2]
      ];
    }

    _projectCamPoint(cam, cp) {
      const invZ = cam.focal / cp[2];
      return [
        cam.cx + cp[0] * invZ,
        cam.cy - cp[1] * invZ,
        cp[2]
      ];
    }

    _projectWorld(cam, p) {
      const cp = this._toCam(cam, p);
      if (cp[2] <= cam.near) return null;
      return this._projectCamPoint(cam, cp);
    }

    // Sutherland-Hodgman near-plane clipping (z >= near) -> returns array of [sx, sy, depth]
    _projectPolygon(cam, worldPts) {
      const n = worldPts.length;
      if (n < 3) return null;
      const camPts = new Array(n);
      let anyInside = false;
      for (let i = 0; i < n; i++) {
        const cp = this._toCam(cam, worldPts[i]);
        camPts[i] = cp;
        if (cp[2] >= cam.near) anyInside = true;
      }
      if (!anyInside) return null;

      const near = cam.near;
      const clipped = [];
      for (let i = 0; i < n; i++) {
        const a = camPts[i];
        const b = camPts[(i + 1) % n];
        const aIn = a[2] >= near;
        const bIn = b[2] >= near;
        if (aIn && bIn) {
          clipped.push(b);
        } else if (aIn && !bIn) {
          const t = (near - a[2]) / (b[2] - a[2]);
          clipped.push([lerp(a[0], b[0], t), lerp(a[1], b[1], t), near]);
        } else if (!aIn && bIn) {
          const t = (near - a[2]) / (b[2] - a[2]);
          clipped.push([lerp(a[0], b[0], t), lerp(a[1], b[1], t), near]);
          clipped.push(b);
        }
      }
      if (clipped.length < 3) return null;

      const out = new Array(clipped.length);
      for (let i = 0; i < clipped.length; i++) {
        out[i] = this._projectCamPoint(cam, clipped[i]);
      }
      return out;
    }

    // Near-plane clipped line segment -> returns [p0, p1] in screen coords or null
    _projectSegment(cam, aWorld, bWorld) {
      let a = this._toCam(cam, aWorld);
      let b = this._toCam(cam, bWorld);
      const near = cam.near;
      const aIn = a[2] >= near;
      const bIn = b[2] >= near;
      if (!aIn && !bIn) return null;
      if (!aIn) {
        const t = (near - a[2]) / (b[2] - a[2]);
        a = [lerp(a[0], b[0], t), lerp(a[1], b[1], t), near];
      } else if (!bIn) {
        const t = (near - a[2]) / (b[2] - a[2]);
        b = [lerp(a[0], b[0], t), lerp(a[1], b[1], t), near];
      }
      return [this._projectCamPoint(cam, a), this._projectCamPoint(cam, b)];
    }

    // -------------------------------------------------------------------------
    // Drawing Primitives
    // -------------------------------------------------------------------------
    _drawPoly(ctx, pts, fill, stroke, lineWidth) {
      if (!pts || pts.length < 3) return;
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < pts.length; i++) {
        ctx.lineTo(pts[i][0], pts[i][1]);
      }
      ctx.closePath();
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lineWidth || 1;
        ctx.stroke();
      }
    }

    _drawLine3D(ctx, cam, a, b, stroke, lineWidth, dash) {
      const seg = this._projectSegment(cam, a, b);
      if (!seg) return;
      ctx.beginPath();
      if (dash) ctx.setLineDash(dash);
      ctx.moveTo(seg[0][0], seg[0][1]);
      ctx.lineTo(seg[1][0], seg[1][1]);
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth || 1;
      ctx.stroke();
      if (dash) ctx.setLineDash([]);
    }

    _drawCircle3D(ctx, cam, cx, cy, cz, radius, segments, stroke, fill, lineWidth) {
      const worldPts = new Array(segments);
      for (let i = 0; i < segments; i++) {
        const a = (i / segments) * Math.PI * 2;
        worldPts[i] = [cx + Math.cos(a) * radius, cy + Math.sin(a) * radius, cz];
      }
      const proj = this._projectPolygon(cam, worldPts);
      this._drawPoly(ctx, proj, fill, stroke, lineWidth);
    }

    // -------------------------------------------------------------------------
    // Update Trails & Particle Effects
    // -------------------------------------------------------------------------
    _updateTrails(frame, nowMs) {
      const bPos = frame.ball.pos;
      const bSpd = v3Len(frame.ball.vel);

      // Append to ball trail
      const maxBallPts = this.mode === "heatseeker" ? 38 : 24;
      const lastB = this._ballTrail.length > 0 ? this._ballTrail[this._ballTrail.length - 1] : null;
      if (!lastB || v3Len(v3Sub(bPos, lastB.pos)) > 28) {
        this._ballTrail.push({
          pos: [bPos[0], bPos[1], bPos[2]],
          speed: bSpd,
          targetTeam: frame.ball.target_team,
          charge: frame.ball.charge
        });
        if (this._ballTrail.length > maxBallPts) {
          this._ballTrail.shift();
        }
      }

      // Append to car boost trails
      const activeIds = new Set();
      for (let i = 0; i < frame.cars.length; i++) {
        const c = frame.cars[i];
        activeIds.add(c.id);
        let tr = this._carTrails.get(c.id);
        if (!tr) {
          tr = [];
          this._carTrails.set(c.id, tr);
        }
        const spd = v3Len(c.vel);
        const emit = !c.demoed && (c.supersonic || c.boosting || spd > 1650);
        if (emit) {
          const basis = orthonormalBasis(c.fwd, c.up);
          const nozzle = [
            c.pos[0] - basis.fwd[0] * 72,
            c.pos[1] - basis.fwd[1] * 72,
            c.pos[2] - basis.fwd[2] * 72 + 4
          ];
          tr.push({ pos: nozzle, team: c.team, supersonic: c.supersonic, timeMs: nowMs });
          if (tr.length > 18) tr.shift();
        } else if (tr.length > 0) {
          tr.shift();
        }
      }

      // Prune stale car trails & expired demo bursts
      for (const id of this._carTrails.keys()) {
        if (!activeIds.has(id)) this._carTrails.delete(id);
      }
      for (let i = this._demoBursts.length - 1; i >= 0; i--) {
        if (nowMs - this._demoBursts[i].startMs > 1200) {
          this._demoBursts.splice(i, 1);
        }
      }
    }

    // -------------------------------------------------------------------------
    // Main Render Pipeline
    // -------------------------------------------------------------------------
    _startLoop() {
      const tick = (nowMs) => {
        if (this._destroyed) return;
        this._rafId = requestAnimationFrame(tick);

        // Auto-sync canvas size if container resized or became visible
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width > 0 && rect.height > 0) {
          if (Math.round(rect.width) !== this.width || Math.round(rect.height) !== this.height) {
            this.resize();
          }
        }
        if (this.width <= 0 || this.height <= 0) return;

        const dt = clamp((nowMs - this._lastTickMs) * 0.001, 0.001, 0.06);
        this._lastTickMs = nowMs;
        this._fpsSmoothed = lerp(this._fpsSmoothed, 1 / dt, 0.08);

        const frame = this._getInterpolatedFrame(nowMs);
        this._updateTrails(frame, nowMs);
        this._updateCamera(frame, dt);
        this._render(frame, nowMs);
      };
      this._rafId = requestAnimationFrame(tick);
    }

    _render(frame, nowMs) {
      const ctx = this.ctx;
      const w = this.width;
      const h = this.height;

      ctx.save();
      ctx.scale(this.dpr, this.dpr);

      // 1. Deep stadium backdrop
      this._renderBackdrop(ctx, w, h, nowMs);

      const cam = this._buildCameraTransform();
      const bounds = getArenaBounds(this.mode);

      // 2. Arena floor + mode-specific pitch / ice / hoops hardwood / 140 dropshot hex tiles
      this._renderArenaFloor(ctx, cam, bounds, frame, nowMs);

      // 3. Soft ground shadows & ball altitude target ring + small boost pads on floor
      this._renderGroundOverlays(ctx, cam, bounds, frame, nowMs);

      // 4. Depth-sorted 3D scene pass: walls, goals/hoops, big boost pads, trails, cars, ball/puck, demo rings
      const drawQueue = [];
      this._enqueueWalls(drawQueue, cam, bounds);
      if (this.mode === "hoops") {
        this._enqueueHoopsGoals(drawQueue, cam, bounds, nowMs);
      } else if (this.mode !== "dropshot") {
        this._enqueueSoccarGoals(drawQueue, cam, bounds, frame, nowMs);
      }
      this._enqueueBigBoostPads(drawQueue, cam, frame, nowMs);
      this._enqueueBallTrail(drawQueue, cam, frame);
      this._enqueueCarTrails(drawQueue, cam);
      this._enqueueCars(drawQueue, cam, frame, nowMs);
      this._enqueueBallOrPuck(drawQueue, cam, frame, nowMs);
      this._enqueueDemoBursts(drawQueue, cam, nowMs);

      // Sort strictly back-to-front (largest camZ first)
      drawQueue.sort((a, b) => b.depth - a.depth);
      for (let i = 0; i < drawQueue.length; i++) {
        drawQueue[i].draw(ctx);
      }

      // 5. Crisp floating HUD tags (mini car boost bars, IDs, Rumble powerups)
      this._renderFloatingTags(ctx, cam, frame);

      // 6. Subtle bottom-right interaction / demo status badge
      this._renderCornerHint(ctx, w, h);

      ctx.restore();
    }

    // -------------------------------------------------------------------------
    // Pass 1: Backdrop
    // -------------------------------------------------------------------------
    _renderBackdrop(ctx, w, h, nowMs) {
      const bgGrad = ctx.createRadialGradient(w * 0.5, h * 0.45, Math.min(w, h) * 0.08, w * 0.5, h * 0.5, Math.max(w, h) * 0.78);
      if (this.mode === "snowday") {
        bgGrad.addColorStop(0, "#0e1d30");
        bgGrad.addColorStop(0.55, "#09111f");
        bgGrad.addColorStop(1, "#050810");
      } else if (this.mode === "dropshot") {
        bgGrad.addColorStop(0, "#121327");
        bgGrad.addColorStop(0.55, "#090d18");
        bgGrad.addColorStop(1, "#05070e");
      } else if (this.mode === "custom") {
        bgGrad.addColorStop(0, "#0a222b");
        bgGrad.addColorStop(0.55, "#08121c");
        bgGrad.addColorStop(1, "#04070d");
      } else {
        bgGrad.addColorStop(0, "#0f172a");
        bgGrad.addColorStop(0.55, "#090d16");
        bgGrad.addColorStop(1, "#04070d");
      }
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, w, h);

      // Subtle goal flash aura when a goal is scored
      if (this._goalFlash.active) {
        const age = (nowMs - this._goalFlash.startMs) / 900;
        if (age >= 1) {
          this._goalFlash.active = false;
        } else {
          const alpha = (1 - age) * 0.22;
          const col = this._goalFlash.team === 0
            ? `rgba(56, 189, 248, ${alpha.toFixed(3)})`
            : `rgba(251, 146, 60, ${alpha.toFixed(3)})`;
          ctx.fillStyle = col;
          ctx.fillRect(0, 0, w, h);
        }
      }
    }

    // -------------------------------------------------------------------------
    // Pass 2: Arena Floor & Mode Markings
    // -------------------------------------------------------------------------
    _renderArenaFloor(ctx, cam, bounds, frame, nowMs) {
      const ring2D = this.mode === "dropshot" ? DROPSHOT_WALL_RING : getOctagonRing(bounds);
      const floor3D = ring2D.map(p => [p[0], p[1], 0]);
      const floorProj = this._projectPolygon(cam, floor3D);

      if (this.mode === "snowday") {
        // Frosted ice-blue pitch
        this._drawPoly(ctx, floorProj, "#10253a", "rgba(125, 211, 252, 0.35)", 1.5);
        this._renderSnowdayMarkings(ctx, cam, bounds);
      } else if (this.mode === "hoops") {
        // Sleek dark hardwood-styled futuristic court
        this._drawPoly(ctx, floorProj, "#131726", "rgba(251, 146, 60, 0.28)", 1.5);
        this._renderHoopsMarkings(ctx, cam, bounds);
      } else if (this.mode === "dropshot") {
        // Deep pit backdrop under hex tiles
        this._drawPoly(ctx, floorProj, "#060912", "rgba(129, 140, 248, 0.32)", 1.5);
        this._renderDropshotTiles(ctx, cam, frame, nowMs);
      } else if (this.mode === "custom") {
        // Custom workshop blueprint arena floor
        this._drawPoly(ctx, floorProj, "#091b22", "rgba(45, 212, 191, 0.38)", 1.6);
        this._renderCustomMarkings(ctx, cam, bounds);
      } else {
        // Soccar / Heatseeker / Rumble dark tactical stadium turf
        this._drawPoly(ctx, floorProj, "#0d1526", "rgba(56, 189, 248, 0.24)", 1.5);
        this._renderSoccarMarkings(ctx, cam, bounds);
      }
    }

    _renderCustomMarkings(ctx, cam, bounds) {
      const hx = bounds.halfX;
      const hy = bounds.halfY;

      // High-contrast workshop blueprint grid
      const majorGrid = "rgba(45, 212, 191, 0.16)";
      const minorGrid = "rgba(56, 189, 248, 0.065)";
      for (let y = -4608; y <= 4608; y += 512) {
        const xSpan = Math.min(hx, hx + hy - bounds.chamfer - Math.abs(y));
        if (xSpan > 100) {
          this._drawLine3D(ctx, cam, [-xSpan, y, 0], [xSpan, y, 0], y % 1024 === 0 ? majorGrid : minorGrid, y % 1024 === 0 ? 1.2 : 0.8);
        }
      }
      for (let x = -3584; x <= 3584; x += 512) {
        const ySpan = Math.min(hy, hx + hy - bounds.chamfer - Math.abs(x));
        if (ySpan > 100) {
          this._drawLine3D(ctx, cam, [x, -ySpan, 0], [x, ySpan, 0], x % 1024 === 0 ? majorGrid : minorGrid, x % 1024 === 0 ? 1.2 : 0.8);
        }
      }

      // Glowing teal center axis and concentric workshop rings
      this._drawLine3D(ctx, cam, [-hx, 0, 1], [hx, 0, 1], "rgba(45, 212, 191, 0.45)", 2.0);
      this._drawCircle3D(ctx, cam, 0, 0, 1, 1150, 36, "rgba(45, 212, 191, 0.35)", "rgba(45, 212, 191, 0.04)", 1.5);
      this._drawCircle3D(ctx, cam, 0, 0, 1, 520, 24, "rgba(56, 189, 248, 0.32)", null, 1.2);
      this._drawCircle3D(ctx, cam, 0, 0, 1, 130, 16, "rgba(45, 212, 191, 0.65)", "rgba(45, 212, 191, 0.2)", 1.2);

      // End-zone goal lines
      this._drawLine3D(ctx, cam, [-bounds.goalHalfX, -hy, 2], [bounds.goalHalfX, -hy, 2], "#38bdf8", 2.8);
      this._drawLine3D(ctx, cam, [-bounds.goalHalfX, hy, 2], [bounds.goalHalfX, hy, 2], "#fb923c", 2.8);
    }

    _renderSoccarMarkings(ctx, cam, bounds) {
      const hx = bounds.halfX;
      const hy = bounds.halfY;

      // Subtle team half-field color washes
      const blueHalf = this._projectPolygon(cam, [
        [-hx + bounds.chamfer, -hy, 0], [hx - bounds.chamfer, -hy, 0],
        [hx, -hy + bounds.chamfer, 0], [hx, 0, 0], [-hx, 0, 0], [-hx, -hy + bounds.chamfer, 0]
      ]);
      this._drawPoly(ctx, blueHalf, "rgba(56, 189, 248, 0.045)", null);

      const orangeHalf = this._projectPolygon(cam, [
        [-hx, 0, 0], [hx, 0, 0], [hx, hy - bounds.chamfer, 0],
        [hx - bounds.chamfer, hy, 0], [-hx + bounds.chamfer, hy, 0], [-hx, hy - bounds.chamfer, 0]
      ]);
      this._drawPoly(ctx, orangeHalf, "rgba(251, 146, 60, 0.045)", null);

      // Tactical grid lines
      const gridColor = "rgba(148, 163, 184, 0.085)";
      for (let y = -4096; y <= 4096; y += 1024) {
        const xSpan = Math.min(hx, hx + hy - bounds.chamfer - Math.abs(y));
        if (xSpan > 100) {
          this._drawLine3D(ctx, cam, [-xSpan, y, 0], [xSpan, y, 0], gridColor, 1);
        }
      }
      for (let x = -3072; x <= 3072; x += 1024) {
        const ySpan = Math.min(hy, hx + hy - bounds.chamfer - Math.abs(x));
        if (ySpan > 100) {
          this._drawLine3D(ctx, cam, [x, -ySpan, 0], [x, ySpan, 0], gridColor, 1);
        }
      }

      // Center line & center circle
      const lineCol = "rgba(226, 232, 240, 0.24)";
      this._drawLine3D(ctx, cam, [-hx, 0, 1], [hx, 0, 1], lineCol, 1.8);
      this._drawCircle3D(ctx, cam, 0, 0, 1, 960, 36, lineCol, "rgba(129, 140, 248, 0.04)", 1.6);
      this._drawCircle3D(ctx, cam, 0, 0, 1, 140, 16, "rgba(226, 232, 240, 0.35)", "rgba(226, 232, 240, 0.14)", 1);

      // Blue (-Y) & Orange (+Y) penalty boxes + inner goal boxes
      const boxes = [
        { sign: -1, col: "rgba(56, 189, 248, 0.32)", fill: "rgba(56, 189, 248, 0.05)" },
        { sign:  1, col: "rgba(251, 146, 60, 0.32)", fill: "rgba(251, 146, 60, 0.05)" }
      ];
      for (let i = 0; i < boxes.length; i++) {
        const b = boxes[i];
        const yWall = b.sign * hy;
        const yPen = b.sign * (hy - 1720);
        const yGoal = b.sign * (hy - 720);
        const penPoly = this._projectPolygon(cam, [
          [-2048, yWall, 1], [2048, yWall, 1], [2048, yPen, 1], [-2048, yPen, 1]
        ]);
        this._drawPoly(ctx, penPoly, b.fill, b.col, 1.4);

        const goalBoxPoly = this._projectPolygon(cam, [
          [-1120, yWall, 1], [1120, yWall, 1], [1120, yGoal, 1], [-1120, yGoal, 1]
        ]);
        this._drawPoly(ctx, goalBoxPoly, null, b.col, 1.2);

        // Glowing goal line threshold
        this._drawLine3D(ctx, cam, [-bounds.goalHalfX, yWall, 2], [bounds.goalHalfX, yWall, 2],
          b.sign < 0 ? "#38bdf8" : "#fb923c", 2.8);
      }
    }

    _renderSnowdayMarkings(ctx, cam, bounds) {
      const hx = bounds.halfX;
      const hy = bounds.halfY;

      // Subtle frosted diagonal ice sheen strips
      for (let i = -3; i <= 3; i++) {
        const y0 = i * 1200;
        const poly = this._projectPolygon(cam, [
          [-hx * 0.72, clamp(y0 - 240, -hy + 400, hy - 400), 0],
          [hx * 0.72, clamp(y0 + 180, -hy + 400, hy - 400), 0],
          [hx * 0.72, clamp(y0 + 460, -hy + 400, hy - 400), 0],
          [-hx * 0.72, clamp(y0 + 40, -hy + 400, hy - 400), 0]
        ]);
        this._drawPoly(ctx, poly, "rgba(186, 230, 253, 0.032)", null);
      }

      // Red center line & hockey blue lines
      this._drawLine3D(ctx, cam, [-hx, 0, 1], [hx, 0, 1], "rgba(251, 113, 133, 0.42)", 2.2);
      this._drawLine3D(ctx, cam, [-hx, -1720, 1], [hx, -1720, 1], "rgba(56, 189, 248, 0.36)", 2.0);
      this._drawLine3D(ctx, cam, [-hx, 1720, 1], [hx, 1720, 1], "rgba(56, 189, 248, 0.36)", 2.0);

      // Center faceoff circle + 4 zone faceoff circles
      this._drawCircle3D(ctx, cam, 0, 0, 1, 920, 32, "rgba(251, 113, 133, 0.36)", "rgba(186, 230, 253, 0.05)", 1.5);
      const faceoffs = [[-2048, -3200], [2048, -3200], [-2048, 3200], [2048, 3200]];
      for (let i = 0; i < faceoffs.length; i++) {
        this._drawCircle3D(ctx, cam, faceoffs[i][0], faceoffs[i][1], 1, 620, 22, "rgba(125, 211, 252, 0.25)", null, 1.2);
        this._drawCircle3D(ctx, cam, faceoffs[i][0], faceoffs[i][1], 1, 80, 10, "rgba(251, 113, 133, 0.45)", "rgba(251, 113, 133, 0.22)", 1);
      }

      // Goal creases
      this._drawCircle3D(ctx, cam, 0, -hy + 120, 1, 960, 24, "rgba(56, 189, 248, 0.42)", "rgba(56, 189, 248, 0.1)", 1.4);
      this._drawCircle3D(ctx, cam, 0, hy - 120, 1, 960, 24, "rgba(251, 146, 60, 0.42)", "rgba(251, 146, 60, 0.1)", 1.4);
    }

    _renderHoopsMarkings(ctx, cam, bounds) {
      const hx = bounds.halfX;
      const hy = bounds.halfY;

      // Subtle court wood plank lines
      for (let x = -2400; x <= 2400; x += 600) {
        this._drawLine3D(ctx, cam, [x, -hy + 420, 0], [x, hy - 420, 0], "rgba(251, 191, 36, 0.055)", 1);
      }

      // Half-court line & tip-off circle
      this._drawLine3D(ctx, cam, [-hx, 0, 1], [hx, 0, 1], "rgba(248, 250, 252, 0.28)", 1.8);
      this._drawCircle3D(ctx, cam, 0, 0, 1, 760, 32, "rgba(251, 191, 36, 0.35)", "rgba(251, 191, 36, 0.06)", 1.6);

      // Paint keys & 3-point arcs at Blue (-Y) and Orange (+Y)
      const sides = [
        { sign: -1, col: "rgba(56, 189, 248, 0.36)", fill: "rgba(56, 189, 248, 0.08)" },
        { sign:  1, col: "rgba(251, 146, 60, 0.36)", fill: "rgba(251, 146, 60, 0.08)" }
      ];
      for (let s = 0; s < sides.length; s++) {
        const side = sides[s];
        const yEnd = side.sign * hy;
        const yKey = side.sign * (hy - 1550);
        const keyPoly = this._projectPolygon(cam, [
          [-1050, yEnd, 1], [1050, yEnd, 1], [1050, yKey, 1], [-1050, yKey, 1]
        ]);
        this._drawPoly(ctx, keyPoly, side.fill, side.col, 1.5);
        this._drawCircle3D(ctx, cam, 0, side.sign * 3160, 1, 2150, 28, side.col, null, 1.3);
      }
    }

    _renderDropshotTiles(ctx, cam, frame, nowMs) {
      const tileStates = frame.tiles;
      const pulse = 0.72 + 0.28 * Math.sin(nowMs * 0.005);

      for (let i = 0; i < DROPSHOT_TILES.length; i++) {
        const tile = DROPSHOT_TILES[i];
        const dmg = (tileStates && i < tileStates.length) ? (Number(tileStates[i]) || 0) : 0;
        const proj = this._projectPolygon(cam, tile.verts);
        if (!proj) continue;

        const isBlue = tile.team === 0;
        if (dmg === 0) {
          // Intact dark slate hex tile with subtle team edge tint
          const fill = isBlue ? "#101a2e" : "#1c1622";
          const stroke = isBlue ? "rgba(56, 189, 248, 0.28)" : "rgba(251, 146, 60, 0.28)";
          this._drawPoly(ctx, proj, fill, stroke, 1.1);
        } else if (dmg === 1) {
          // Cracked glowing tile!
          const fill = isBlue
            ? `rgba(56, 189, 248, ${(0.28 * pulse).toFixed(3)})`
            : `rgba(251, 146, 60, ${(0.30 * pulse).toFixed(3)})`;
          const stroke = isBlue ? "#38bdf8" : "#fb923c";
          this._drawPoly(ctx, proj, fill, stroke, 1.5);

          // Internal glowing crack lines
          const inner = this._projectPolygon(cam, tile.innerVerts);
          if (inner && inner.length >= 6) {
            ctx.beginPath();
            ctx.moveTo(inner[0][0], inner[0][1]);
            ctx.lineTo(inner[3][0], inner[3][1]);
            ctx.moveTo(inner[1][0], inner[1][1]);
            ctx.lineTo(inner[4][0], inner[4][1]);
            ctx.strokeStyle = isBlue ? "rgba(186, 230, 253, 0.72)" : "rgba(254, 215, 170, 0.75)";
            ctx.lineWidth = 1.1;
            ctx.stroke();
          }
        } else {
          // Broken dark abyss pit!
          const stroke = isBlue ? "rgba(56, 189, 248, 0.85)" : "rgba(251, 146, 60, 0.85)";
          this._drawPoly(ctx, proj, "#03050a", stroke, 1.8);
          const inner = this._projectPolygon(cam, tile.innerVerts);
          if (inner) {
            this._drawPoly(ctx, inner, "#010205", isBlue ? "rgba(56, 189, 248, 0.25)" : "rgba(251, 146, 60, 0.25)", 0.9);
          }
        }
      }

      // Glowing center dividing line between Blue & Orange hex halves
      this._drawLine3D(ctx, cam, [-5180, 0, 2], [5180, 0, 2], "rgba(226, 232, 240, 0.5)", 2.2);
    }

    // -------------------------------------------------------------------------
    // Pass 3: Ground Shadows, Ball Projection Ring & Small Floor Boost Pads
    // -------------------------------------------------------------------------
    _renderGroundOverlays(ctx, cam, bounds, frame, nowMs) {
      // Small boost pads (not used in dropshot)
      if (this.mode !== "dropshot") {
        const padCoords = this.mode === "hoops" ? HOOPS_PADS : SOCCAR_PADS;
        const padsArr = frame.pads;
        for (let i = 6; i < padCoords.length; i++) {
          const p = padCoords[i];
          const active = !padsArr || i >= padsArr.length ? 1 : (padsArr[i] ? 1 : 0);
          if (active) {
            this._drawCircle3D(ctx, cam, p[0], p[1], 2, 118, 12, "rgba(251, 191, 36, 0.88)", "rgba(251, 191, 36, 0.26)", 1.3);
            this._drawCircle3D(ctx, cam, p[0], p[1], 4, 48, 8, null, "#fde68a", 0);
          } else {
            this._drawCircle3D(ctx, cam, p[0], p[1], 2, 108, 12, "rgba(100, 116, 139, 0.35)", "rgba(15, 23, 42, 0.45)", 1.0);
          }
        }
        // Big boost pad floor pedestals (indices 0..5)
        for (let i = 0; i < 6 && i < padCoords.length; i++) {
          const p = padCoords[i];
          const active = !padsArr || i >= padsArr.length ? 1 : (padsArr[i] ? 1 : 0);
          this._drawCircle3D(
            ctx, cam, p[0], p[1], 2, 175, 16,
            active ? "rgba(251, 191, 36, 0.9)" : "rgba(100, 116, 139, 0.35)",
            active ? "rgba(251, 191, 36, 0.16)" : "rgba(15, 23, 42, 0.5)",
            1.6
          );
        }
      }

      // Soft car ground shadows
      for (let i = 0; i < frame.cars.length; i++) {
        const c = frame.cars[i];
        if (c.demoed) continue;
        const hFrac = clamp(c.pos[2] / 1200, 0, 1);
        const rad = lerp(88, 42, hFrac);
        const alpha = lerp(0.52, 0.14, hFrac);
        this._drawCircle3D(ctx, cam, c.pos[0], c.pos[1], 2, rad, 14, null, `rgba(2, 6, 14, ${alpha.toFixed(3)})`, 0);

        // Subtle aerial drop indicator if car is high in the air
        if (c.pos[2] > 170) {
          const tCol = TEAM_COLORS[c.team];
          this._drawCircle3D(ctx, cam, c.pos[0], c.pos[1], 3, 56, 12, tCol.glow, null, 1.0);
          this._drawLine3D(ctx, cam, [c.pos[0], c.pos[1], 4], [c.pos[0], c.pos[1], c.pos[2] - 25],
            c.team === 0 ? "rgba(56, 189, 248, 0.25)" : "rgba(251, 146, 60, 0.25)", 1.0, [4, 4]);
        }
      }

      // Ball / Puck soft shadow + critical aerial height ground projection ring
      const bp = frame.ball.pos;
      const bH = clamp((bp[2] - 90) / 1500, 0, 1);
      const shadowRad = this.mode === "snowday" ? 124 : lerp(108, 52, bH);
      const shadowAlpha = lerp(0.62, 0.18, bH);
      this._drawCircle3D(ctx, cam, bp[0], bp[1], 2, shadowRad, 18, null, `rgba(2, 6, 14, ${shadowAlpha.toFixed(3)})`, 0);

      // Ground projection ring (critical for reading aerial height!)
      let ringStroke = "rgba(248, 250, 252, 0.65)";
      if (this.mode === "heatseeker") {
        ringStroke = frame.ball.target_team === 1 ? "rgba(251, 146, 60, 0.85)" : "rgba(56, 189, 248, 0.85)";
      } else if (this.mode === "dropshot" && frame.ball.charge > 0) {
        ringStroke = frame.ball.charge === 2 ? "rgba(192, 132, 252, 0.9)" : "rgba(56, 189, 248, 0.85)";
      }
      const outerR = lerp(122, 260, bH);
      const innerR = lerp(96, 54, bH);
      this._drawCircle3D(ctx, cam, bp[0], bp[1], 3, outerR, 24, ringStroke, null, 1.5);
      if (bp[2] > 145) {
        this._drawCircle3D(ctx, cam, bp[0], bp[1], 3, innerR, 18, "rgba(255, 255, 255, 0.45)", null, 1.0);
        // Vertical altitude stem line
        this._drawLine3D(ctx, cam, [bp[0], bp[1], 4], [bp[0], bp[1], bp[2] - 92],
          "rgba(248, 250, 252, 0.28)", 1.2, [5, 5]);
      }

      // Unused parameter guard (nowMs used for subtle ring pulse if heatseeker)
      if (this.mode === "heatseeker") {
        const pulseR = outerR + 30 + 25 * Math.sin(nowMs * 0.012);
        this._drawCircle3D(ctx, cam, bp[0], bp[1], 3, pulseR, 20, "rgba(168, 85, 247, 0.35)", null, 1.1);
      }
    }

    // -------------------------------------------------------------------------
    // Pass 4 Queue Builders: Walls, Goals, Hoops, Big Pads, Trails, Cars, Ball
    // -------------------------------------------------------------------------
    _enqueueWalls(queue, cam, bounds) {
      const ring = this.mode === "dropshot" ? DROPSHOT_WALL_RING : getOctagonRing(bounds);
      const H = bounds.height;
      const n = ring.length;

      for (let i = 0; i < n; i++) {
        const a = ring[i];
        const b = ring[(i + 1) % n];
        const mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, H * 0.35];
        const midCam = this._toCam(cam, mid);
        if (midCam[2] <= cam.near) continue;

        // Check whether wall faces camera (far wall) vs faces away (near wall)
        // Outward normal of CCW ring segment (a -> b) is (dy, -dx, 0)
        const dx = b[0] - a[0];
        const dy = b[1] - a[1];
        const outN = v3Norm([dy, -dx, 0]);
        const toCam = v3Sub(cam.eye, mid);
        const isFrontWall = v3Dot(outN, toCam) > 0;

        // Subtle team-tinted glow along Blue (-Y) vs Orange (+Y) walls
        const avgY = (a[1] + b[1]) * 0.5;
        const isBlueEnd = avgY < -bounds.halfY * 0.25;
        const isOrangeEnd = avgY > bounds.halfY * 0.25;
        const trimColor = isBlueEnd
          ? (isFrontWall ? "rgba(56, 189, 248, 0.22)" : "rgba(56, 189, 248, 0.52)")
          : isOrangeEnd
            ? (isFrontWall ? "rgba(251, 146, 60, 0.22)" : "rgba(251, 146, 60, 0.52)")
            : (isFrontWall ? "rgba(148, 163, 184, 0.14)" : "rgba(148, 163, 184, 0.34)");

        const wallFill = isFrontWall
          ? null
          : (this.mode === "snowday" ? "rgba(14, 34, 54, 0.26)" : "rgba(15, 23, 42, 0.28)");

        // Check if this segment is an end wall containing a recessed goal cutout
        const isGoalWall = bounds.goalHalfX > 0 && Math.abs(a[1] - b[1]) < 1 && Math.abs(Math.abs(a[1]) - bounds.halfY) < 1;
        const wallVerts = [
          [a[0], a[1], 0],
          [b[0], b[1], 0],
          [b[0], b[1], H],
          [a[0], a[1], H]
        ];

        queue.push({
          depth: midCam[2] + (isFrontWall ? -600 : 400),
          draw: (ctx) => {
            if (wallFill) {
              if (isGoalWall) {
                const gx = bounds.goalHalfX;
                const gz = bounds.goalHeight;
                const wy = a[1];
                const xMin = Math.min(a[0], b[0]);
                const xMax = Math.max(a[0], b[0]);
                // Left wall panel, right wall panel, and above-crossbar header panel
                this._drawPoly(ctx, this._projectPolygon(cam, [[xMin, wy, 0], [-gx, wy, 0], [-gx, wy, H], [xMin, wy, H]]), wallFill, null);
                this._drawPoly(ctx, this._projectPolygon(cam, [[gx, wy, 0], [xMax, wy, 0], [xMax, wy, H], [gx, wy, H]]), wallFill, null);
                this._drawPoly(ctx, this._projectPolygon(cam, [[-gx, wy, gz], [gx, wy, gz], [gx, wy, H], [-gx, wy, H]]), wallFill, null);
              } else {
                const poly = this._projectPolygon(cam, wallVerts);
                this._drawPoly(ctx, poly, wallFill, null);
              }
            }
            // Lower neon rail, mid glass rail, ceiling rail
            if (isGoalWall) {
              const gx = bounds.goalHalfX;
              const wy = a[1];
              const xMin = Math.min(a[0], b[0]);
              const xMax = Math.max(a[0], b[0]);
              this._drawLine3D(ctx, cam, [xMin, wy, 0], [-gx, wy, 0], trimColor, isFrontWall ? 1.0 : 1.8);
              this._drawLine3D(ctx, cam, [gx, wy, 0], [xMax, wy, 0], trimColor, isFrontWall ? 1.0 : 1.8);
            } else {
              this._drawLine3D(ctx, cam, [a[0], a[1], 0], [b[0], b[1], 0], trimColor, isFrontWall ? 1.0 : 1.8);
            }
            if (!isFrontWall) {
              this._drawLine3D(ctx, cam, [a[0], a[1], H * 0.45], [b[0], b[1], H * 0.45],
                "rgba(148, 163, 184, 0.12)", 1.0);
              this._drawLine3D(ctx, cam, [a[0], a[1], H], [b[0], b[1], H],
                "rgba(148, 163, 184, 0.18)", 1.1);
              // Vertical corner pillar
              this._drawLine3D(ctx, cam, [a[0], a[1], 0], [a[0], a[1], H],
                "rgba(148, 163, 184, 0.16)", 1.0);
            } else {
              // Very subtle top outline on front walls so spatial depth stays readable without blocking view
              this._drawLine3D(ctx, cam, [a[0], a[1], H], [b[0], b[1], H],
                "rgba(148, 163, 184, 0.08)", 0.9);
            }
          }
        });
      }
    }

    _enqueueSoccarGoals(queue, cam, bounds, frame, nowMs) {
      const gx = bounds.goalHalfX;
      const gz = bounds.goalHeight;
      const gd = bounds.goalDepth;
      const hy = bounds.halfY;

      const goals = [
        { sign: -1, team: 0, color: "#38bdf8", glow: "rgba(56, 189, 248, 0.22)", net: "rgba(56, 189, 248, 0.16)" },
        { sign:  1, team: 1, color: "#fb923c", glow: "rgba(251, 146, 60, 0.22)", net: "rgba(251, 146, 60, 0.16)" }
      ];

      for (let g = 0; g < goals.length; g++) {
        const gl = goals[g];
        const y0 = gl.sign * hy;
        const y1 = gl.sign * (hy + gd);
        const center = [0, (y0 + y1) * 0.5, gz * 0.5];
        const cCam = this._toCam(cam, center);
        if (cCam[2] <= cam.near) continue;

        const isHeatseekerTarget = this.mode === "heatseeker" && frame.ball.target_team === gl.team;
        const pulse = isHeatseekerTarget ? (0.7 + 0.3 * Math.sin(nowMs * 0.012)) : 1.0;

        queue.push({
          depth: cCam[2],
          draw: (ctx) => {
            // Goal box back, top, and side panels
            const backPoly = this._projectPolygon(cam, [
              [-gx, y1, 0], [gx, y1, 0], [gx, y1, gz], [-gx, y1, gz]
            ]);
            const leftPoly = this._projectPolygon(cam, [
              [-gx, y0, 0], [-gx, y1, 0], [-gx, y1, gz], [-gx, y0, gz]
            ]);
            const rightPoly = this._projectPolygon(cam, [
              [gx, y0, 0], [gx, y1, 0], [gx, y1, gz], [gx, y0, gz]
            ]);
            const topPoly = this._projectPolygon(cam, [
              [-gx, y0, gz], [gx, y0, gz], [gx, y1, gz], [-gx, y1, gz]
            ]);
            const floorPoly = this._projectPolygon(cam, [
              [-gx, y0, 1], [gx, y0, 1], [gx, y1, 1], [-gx, y1, 1]
            ]);

            this._drawPoly(ctx, floorPoly, gl.glow, null);
            this._drawPoly(ctx, backPoly, gl.net, gl.color, 1.3);
            this._drawPoly(ctx, leftPoly, gl.net, gl.color, 1.1);
            this._drawPoly(ctx, rightPoly, gl.net, gl.color, 1.1);
            this._drawPoly(ctx, topPoly, gl.net, gl.color, 1.1);

            // Subtle net mesh vertical bars on back wall
            for (let x = -gx + 300; x < gx; x += 300) {
              this._drawLine3D(ctx, cam, [x, y1, 0], [x, y1, gz], "rgba(255, 255, 255, 0.12)", 0.8);
            }
            this._drawLine3D(ctx, cam, [-gx, y1, gz * 0.5], [gx, y1, gz * 0.5], "rgba(255, 255, 255, 0.12)", 0.8);

            // Bright glowing neon goalpost frame (posts + crossbar)
            ctx.save();
            ctx.shadowColor = gl.color;
            ctx.shadowBlur = isHeatseekerTarget ? 18 * pulse : 10;
            this._drawLine3D(ctx, cam, [-gx, y0, 0], [-gx, y0, gz], gl.color, 3.2);
            this._drawLine3D(ctx, cam, [gx, y0, 0], [gx, y0, gz], gl.color, 3.2);
            this._drawLine3D(ctx, cam, [-gx, y0, gz], [gx, y0, gz], gl.color, 3.5);
            ctx.restore();
          }
        });
      }
    }

    _enqueueHoopsGoals(queue, cam, bounds, nowMs) {
      const hy = bounds.halfY;
      const rimZ = 365;
      const rimR = 710;
      const rimYOffset = hy - 560; // ~3021

      const hoops = [
        { sign: -1, color: "#38bdf8", glow: "rgba(56, 189, 248, 0.24)", net: "rgba(125, 211, 252, 0.35)" },
        { sign:  1, color: "#fb923c", glow: "rgba(251, 146, 60, 0.24)", net: "rgba(253, 186, 116, 0.35)" }
      ];

      for (let h = 0; h < hoops.length; h++) {
        const hp = hoops[h];
        const cy = hp.sign * rimYOffset;
        const backY = hp.sign * (hy - 30);
        const cCam = this._toCam(cam, [0, cy, rimZ]);
        if (cCam[2] <= cam.near) continue;

        queue.push({
          depth: cCam[2],
          draw: (ctx) => {
            // Raised translucent 3D Backboard on end wall
            const bbPoly = this._projectPolygon(cam, [
              [-1180, backY, 340], [1180, backY, 340], [1180, backY, 1280], [-1180, backY, 1280]
            ]);
            this._drawPoly(ctx, bbPoly, "rgba(15, 23, 42, 0.45)", hp.color, 2.2);

            // Shooter's inner square on backboard
            const sqPoly = this._projectPolygon(cam, [
              [-520, backY, 440], [520, backY, 440], [520, backY, 920], [-520, backY, 920]
            ]);
            this._drawPoly(ctx, sqPoly, hp.glow, hp.color, 1.5);

            // Vertical net strands from glowing rim down to floor ramp
            const netSegs = 16;
            for (let k = 0; k < netSegs; k++) {
              const a = (k / netSegs) * Math.PI * 2;
              const rx = Math.cos(a) * rimR;
              const ry = cy + Math.sin(a) * rimR;
              const bx = Math.cos(a) * (rimR * 0.78);
              const by = cy + Math.sin(a) * (rimR * 0.78);
              this._drawLine3D(ctx, cam, [rx, ry, rimZ], [bx, by, 4], hp.net, 1.1);
            }
            // Mid net ring
            this._drawCircle3D(ctx, cam, 0, cy, rimZ * 0.5, rimR * 0.88, 22, hp.net, null, 1.0);

            // Glowing thick 3D Hoop Rim
            const pulse = 0.85 + 0.15 * Math.sin(nowMs * 0.006 + h);
            ctx.save();
            ctx.shadowColor = hp.color;
            ctx.shadowBlur = 14 * pulse;
            this._drawCircle3D(ctx, cam, 0, cy, rimZ, rimR, 28, hp.color, hp.glow, 3.4);
            ctx.restore();
          }
        });
      }
    }

    _enqueueBigBoostPads(queue, cam, frame, nowMs) {
      if (this.mode === "dropshot") return;
      const padCoords = this.mode === "hoops" ? HOOPS_PADS : SOCCAR_PADS;
      const padsArr = frame.pads;
      const bob = Math.sin(nowMs * 0.005) * 14;

      for (let i = 0; i < 6 && i < padCoords.length; i++) {
        const active = !padsArr || i >= padsArr.length ? 1 : (padsArr[i] ? 1 : 0);
        if (!active) continue;
        const p = padCoords[i];
        const worldPos = [p[0], p[1], p[2] + 38 + bob];
        const cp = this._toCam(cam, worldPos);
        if (cp[2] <= cam.near) continue;
        const sp = this._projectCamPoint(cam, cp);
        const r = clamp((58 * cam.focal) / cp[2], 3.5, 22);

        queue.push({
          depth: cp[2],
          draw: (ctx) => {
            const g = ctx.createRadialGradient(sp[0] - r * 0.25, sp[1] - r * 0.25, r * 0.1, sp[0], sp[1], r * 1.9);
            g.addColorStop(0, "#fef9c3");
            g.addColorStop(0.35, "#fbbf24");
            g.addColorStop(0.75, "rgba(245, 158, 11, 0.35)");
            g.addColorStop(1, "rgba(245, 158, 11, 0)");
            ctx.fillStyle = g;
            ctx.beginPath();
            ctx.arc(sp[0], sp[1], r * 1.9, 0, Math.PI * 2);
            ctx.fill();
          }
        });
      }
    }

    _enqueueBallTrail(queue, cam, frame) {
      const tr = this._ballTrail;
      if (tr.length < 2) return;

      for (let i = 1; i < tr.length; i++) {
        const a = tr[i - 1];
        const b = tr[i];
        const t = i / tr.length; // 0 (oldest) -> 1 (newest)
        const mid = v3Lerp(a.pos, b.pos, 0.5);
        const cp = this._toCam(cam, mid);
        if (cp[2] <= cam.near) continue;

        const seg = this._projectSegment(cam, a.pos, b.pos);
        if (!seg) continue;

        const spdFactor = clamp((b.speed - 450) / 3600, 0.12, 1.0);
        let strokeColor;
        let widthMult = 1.0;

        if (this.mode === "heatseeker") {
          // Vivid homing trail reacting to target_team and speed!
          const intense = clamp((b.speed - 1200) / 3000, 0.2, 1.0);
          widthMult = 1.55 + intense * 1.1;
          if (b.targetTeam === 1) {
            // Orange -> fiery magenta/purple
            strokeColor = t > 0.55
              ? `rgba(251, 146, 60, ${(t * 0.92).toFixed(3)})`
              : `rgba(192, 38, 211, ${(t * 0.82).toFixed(3)})`;
          } else {
            // Cyan -> electric purple
            strokeColor = t > 0.55
              ? `rgba(56, 189, 248, ${(t * 0.92).toFixed(3)})`
              : `rgba(168, 85, 247, ${(t * 0.82).toFixed(3)})`;
          }
        } else if (this.mode === "dropshot") {
          const ch = frame.ball.charge;
          widthMult = 1.0 + ch * 0.5;
          if (ch === 2) {
            strokeColor = `rgba(192, 132, 252, ${(t * 0.88).toFixed(3)})`;
          } else if (ch === 1) {
            strokeColor = `rgba(56, 189, 248, ${(t * 0.78).toFixed(3)})`;
          } else {
            strokeColor = `rgba(203, 213, 225, ${(t * 0.45 * spdFactor).toFixed(3)})`;
          }
        } else if (this.mode === "snowday") {
          strokeColor = `rgba(186, 230, 253, ${(t * 0.52 * spdFactor).toFixed(3)})`;
          widthMult = 1.15;
        } else if (this.mode === "hoops") {
          strokeColor = `rgba(251, 191, 36, ${(t * 0.72 * spdFactor).toFixed(3)})`;
          widthMult = 1.1;
        } else {
          strokeColor = `rgba(226, 232, 240, ${(t * 0.58 * spdFactor).toFixed(3)})`;
        }

        const baseW = clamp((62 * cam.focal) / cp[2], 1.2, 18) * t * widthMult;
        queue.push({
          depth: cp[2] + 5,
          draw: (ctx) => {
            ctx.beginPath();
            ctx.moveTo(seg[0][0], seg[0][1]);
            ctx.lineTo(seg[1][0], seg[1][1]);
            ctx.strokeStyle = strokeColor;
            ctx.lineWidth = Math.max(1.0, baseW);
            ctx.lineCap = "round";
            ctx.stroke();
          }
        });
      }
    }

    _enqueueCarTrails(queue, cam) {
      this._carTrails.forEach((tr) => {
        if (tr.length < 2) return;
        for (let i = 1; i < tr.length; i++) {
          const a = tr[i - 1];
          const b = tr[i];
          const t = i / tr.length;
          const mid = v3Lerp(a.pos, b.pos, 0.5);
          const cp = this._toCam(cam, mid);
          if (cp[2] <= cam.near) continue;
          const seg = this._projectSegment(cam, a.pos, b.pos);
          if (!seg) continue;

          const col = b.team === 0
            ? (b.supersonic ? `rgba(125, 211, 252, ${(t * 0.85).toFixed(3)})` : `rgba(56, 189, 248, ${(t * 0.58).toFixed(3)})`)
            : (b.supersonic ? `rgba(253, 224, 71, ${(t * 0.88).toFixed(3)})` : `rgba(251, 146, 60, ${(t * 0.62).toFixed(3)})`);
          const w = clamp((34 * cam.focal) / cp[2], 1.2, 11) * t * (b.supersonic ? 1.35 : 0.95);

          queue.push({
            depth: cp[2] + 10,
            draw: (ctx) => {
              ctx.beginPath();
              ctx.moveTo(seg[0][0], seg[0][1]);
              ctx.lineTo(seg[1][0], seg[1][1]);
              ctx.strokeStyle = col;
              ctx.lineWidth = w;
              ctx.lineCap = "round";
              ctx.stroke();
            }
          });
        }
      });
    }

    _enqueueCars(queue, cam, frame, nowMs) {
      for (let i = 0; i < frame.cars.length; i++) {
        const car = frame.cars[i];
        if (car.demoed) {
          // Draw pulsing demoed marker ring if currently demoed
          const cp = this._toCam(cam, [car.pos[0], car.pos[1], Math.max(40, car.pos[2])]);
          if (cp[2] > cam.near) {
            queue.push({
              depth: cp[2],
              draw: (ctx) => {
                const pulse = 0.5 + 0.5 * Math.sin(nowMs * 0.015);
                this._drawCircle3D(ctx, cam, car.pos[0], car.pos[1], Math.max(20, car.pos[2]),
                  150 + pulse * 60, 18, `rgba(251, 113, 133, ${(0.8 - pulse * 0.35).toFixed(3)})`,
                  "rgba(251, 113, 133, 0.14)", 2.2);
              }
            });
          }
          continue;
        }

        const cp = this._toCam(cam, car.pos);
        if (cp[2] <= cam.near) continue;

        const basis = orthonormalBasis(car.fwd, car.up, [0, car.team === 0 ? 1 : -1, 0]);
        const tc = TEAM_COLORS[car.team];

        // Transform local vertices to world space
        const worldVerts = new Array(CAR_LOCAL_VERTS.length);
        for (let v = 0; v < CAR_LOCAL_VERTS.length; v++) {
          const lv = CAR_LOCAL_VERTS[v]; // [right, fwd, up]
          worldVerts[v] = [
            car.pos[0] + basis.right[0] * lv[0] + basis.fwd[0] * lv[1] + basis.up[0] * lv[2],
            car.pos[1] + basis.right[1] * lv[0] + basis.fwd[1] * lv[1] + basis.up[1] * lv[2],
            car.pos[2] + basis.right[2] * lv[0] + basis.fwd[2] * lv[1] + basis.up[2] * lv[2]
          ];
        }

        // Prepare depth-sorted visible faces of this car
        const faces = [];
        const lightDir = v3Norm([0.35, -0.25, 0.9]);
        for (let f = 0; f < CAR_LOCAL_FACES.length; f++) {
          const fd = CAR_LOCAL_FACES[f];
          const p0 = worldVerts[fd.idx[0]];
          const p1 = worldVerts[fd.idx[1]];
          const p2 = worldVerts[fd.idx[2]];
          const p3 = worldVerts[fd.idx[3]];

          const normal = v3Norm(v3Cross(v3Sub(p1, p0), v3Sub(p2, p0)));
          const faceCenter = [
            (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25,
            (p0[1] + p1[1] + p2[1] + p3[1]) * 0.25,
            (p0[2] + p1[2] + p2[2] + p3[2]) * 0.25
          ];
          const toCam = v3Sub(cam.eye, faceCenter);
          if (!fd.doubleSided && v3Dot(normal, toCam) < -0.02) continue;

          const fCam = this._toCam(cam, faceCenter);
          const proj = this._projectPolygon(cam, [p0, p1, p2, p3]);
          if (!proj) continue;

          const ndl = clamp(Math.abs(v3Dot(normal, lightDir)) * 0.55 + 0.45, 0.35, 1.0) * fd.shade;
          let fill;
          if (fd.kind === "glass" || fd.kind === "windshield") {
            fill = fd.kind === "windshield" ? "#1e293b" : "#0f172a";
          } else if (fd.kind === "wing") {
            fill = tc.bright;
          } else if (fd.kind === "rear") {
            fill = tc.deep;
          } else if (ndl > 0.95) {
            fill = tc.bright;
          } else if (ndl > 0.72) {
            fill = tc.primary;
          } else {
            fill = tc.dark;
          }
          faces.push({ depth: fCam[2], proj: proj, fill: fill, kind: fd.kind });
        }
        faces.sort((a, b) => b.depth - a.depth);

        // Headlight & booster world points
        const hlLeft = this._projectWorld(cam, v3Lerp(worldVerts[3], worldVerts[7], 0.55));
        const hlRight = this._projectWorld(cam, v3Lerp(worldVerts[2], worldVerts[6], 0.55));
        const thruster = this._projectWorld(cam, v3Lerp(worldVerts[0], worldVerts[5], 0.5));
        const flameTip = this._projectWorld(cam, [
          car.pos[0] - basis.fwd[0] * (car.supersonic ? 155 : 115),
          car.pos[1] - basis.fwd[1] * (car.supersonic ? 155 : 115),
          car.pos[2] - basis.fwd[2] * (car.supersonic ? 155 : 115) + 4
        ]);

        // Rumble active powerup visual aura
        const pu = (this.mode === "rumble" && car.powerup > 0) ? RUMBLE_POWERUPS[car.powerup] : null;
        const puActive = Boolean(pu && car.powerup_active);

        queue.push({
          depth: cp[2],
          draw: (ctx) => {
            // Active Rumble powerup visual aura behind/around car
            if (puActive) {
              this._drawRumbleAura(ctx, cam, car, frame.ball.pos, pu, nowMs);
            }

            // Car chassis polygons
            for (let k = 0; k < faces.length; k++) {
              const fc = faces[k];
              const edgeCol = (fc.kind === "glass" || fc.kind === "windshield")
                ? "rgba(148, 163, 184, 0.5)"
                : "rgba(255, 255, 255, 0.22)";
              this._drawPoly(ctx, fc.proj, fc.fill, edgeCol, 0.9);
            }

            // Crisp glowing headlights
            const hlR = clamp((14 * cam.focal) / cp[2], 1.5, 5.5);
            ctx.fillStyle = "#f8fafc";
            if (hlLeft) {
              ctx.beginPath();
              ctx.arc(hlLeft[0], hlLeft[1], hlR, 0, Math.PI * 2);
              ctx.fill();
            }
            if (hlRight) {
              ctx.beginPath();
              ctx.arc(hlRight[0], hlRight[1], hlR, 0, Math.PI * 2);
              ctx.fill();
            }

            // Glowing rear boost flame when boosting or supersonic
            if ((car.boosting || car.supersonic) && thruster && flameTip) {
              const flameW = clamp((28 * cam.focal) / cp[2], 2.5, 11);
              ctx.save();
              ctx.strokeStyle = car.supersonic ? "#fef08a" : tc.bright;
              ctx.shadowColor = tc.primary;
              ctx.shadowBlur = 12;
              ctx.lineWidth = flameW;
              ctx.lineCap = "round";
              ctx.beginPath();
              ctx.moveTo(thruster[0], thruster[1]);
              ctx.lineTo(flameTip[0], flameTip[1]);
              ctx.stroke();
              ctx.restore();
            }
          }
        });
      }
    }

    _drawRumbleAura(ctx, cam, car, ballPos, pu, nowMs) {
      const pulse = 0.5 + 0.5 * Math.sin(nowMs * 0.014);
      const r = 135 + pulse * 35;

      // Base glowing aura ring around car
      ctx.save();
      ctx.shadowColor = pu.color;
      ctx.shadowBlur = 14;
      this._drawCircle3D(ctx, cam, car.pos[0], car.pos[1], car.pos[2] + 15, r, 20, pu.color, null, 2.2);

      // Powerup-specific 3D FX
      if (pu.key === "plunger" || pu.key === "grapple") {
        // Tether cable from car to ball
        this._drawLine3D(ctx, cam, [car.pos[0], car.pos[1], car.pos[2] + 24], ballPos, pu.color, 2.5, [6, 4]);
      } else if (pu.key === "magnet") {
        // Concentric magnetic rings
        this._drawCircle3D(ctx, cam, car.pos[0], car.pos[1], car.pos[2] + 18, r * 1.45, 22, "rgba(56, 189, 248, 0.55)", null, 1.5);
        this._drawLine3D(ctx, cam, [car.pos[0], car.pos[1], car.pos[2] + 18], ballPos, "rgba(56, 189, 248, 0.45)", 1.5, [4, 6]);
      } else if (pu.key === "tornado") {
        // Swirling rising vortex rings
        for (let k = 1; k <= 3; k++) {
          const zOff = k * 95 + (nowMs * 0.25) % 45;
          const vRad = 90 + k * 55;
          this._drawCircle3D(ctx, cam, car.pos[0], car.pos[1], car.pos[2] + zOff, vRad, 18, "rgba(148, 163, 184, 0.65)", null, 1.6);
        }
      } else if (pu.key === "spikes") {
        // Radial spike prongs
        for (let k = 0; k < 8; k++) {
          const a = (k / 8) * Math.PI * 2 + nowMs * 0.002;
          const p0 = [car.pos[0] + Math.cos(a) * 80, car.pos[1] + Math.sin(a) * 80, car.pos[2] + 22];
          const p1 = [car.pos[0] + Math.cos(a) * 145, car.pos[1] + Math.sin(a) * 145, car.pos[2] + 46];
          this._drawLine3D(ctx, cam, p0, p1, "#fbbf24", 2.2);
        }
      }
      ctx.restore();
    }

    _enqueueBallOrPuck(queue, cam, frame, nowMs) {
      const bp = frame.ball.pos;
      const cp = this._toCam(cam, bp);
      if (cp[2] <= cam.near) return;

      if (this.mode === "snowday") {
        // Flat dark 3D cylinder puck instead of sphere!
        const puckR = 118;
        const puckH = 56;
        const segs = 22;
        const topPts = [];
        const botPts = [];
        for (let i = 0; i < segs; i++) {
          const a = (i / segs) * Math.PI * 2;
          const x = bp[0] + Math.cos(a) * puckR;
          const y = bp[1] + Math.sin(a) * puckR;
          botPts.push([x, y, Math.max(2, bp[2] - puckH * 0.5)]);
          topPts.push([x, y, bp[2] + puckH * 0.5]);
        }

        queue.push({
          depth: cp[2],
          draw: (ctx) => {
            // Side wall quads
            for (let i = 0; i < segs; i++) {
              const j = (i + 1) % segs;
              const quad = this._projectPolygon(cam, [botPts[i], botPts[j], topPts[j], topPts[i]]);
              if (quad) {
                this._drawPoly(ctx, quad, i % 2 === 0 ? "#111827" : "#182235", "rgba(148, 163, 184, 0.2)", 0.7);
              }
            }
            // Top face of puck + crisp ice rim specular ring
            const topProj = this._projectPolygon(cam, topPts);
            this._drawPoly(ctx, topProj, "#1e293b", "#7dd3fc", 1.8);
            this._drawCircle3D(ctx, cam, bp[0], bp[1], bp[2] + puckH * 0.5 + 1, puckR * 0.62, 16,
              "rgba(186, 230, 253, 0.45)", "#0f172a", 1.1);
          }
        });
        return;
      }

      // Shaded 3D Sphere (soccar, heatseeker, hoops, dropshot, rumble)
      const sp = this._projectCamPoint(cam, cp);
      const ballRadius = this.mode === "hoops" ? 96.4 : 92.8;
      const screenR = clamp((ballRadius * cam.focal) / cp[2], 4, 95);
      const spd = v3Len(frame.ball.vel);

      queue.push({
        depth: cp[2],
        draw: (ctx) => {
          const x = sp[0];
          const y = sp[1];
          const r = screenR;

          // Mode-specific outer halo glow
          if (this.mode === "heatseeker") {
            const intense = clamp((spd - 1000) / 3000, 0.3, 1.0);
            const haloCol = frame.ball.target_team === 1
              ? `rgba(251, 146, 60, ${(0.55 * intense).toFixed(3)})`
              : `rgba(56, 189, 248, ${(0.55 * intense).toFixed(3)})`;
            const halo = ctx.createRadialGradient(x, y, r * 0.6, x, y, r * (2.2 + intense * 0.9));
            halo.addColorStop(0, haloCol);
            halo.addColorStop(0.5, "rgba(168, 85, 247, 0.28)");
            halo.addColorStop(1, "rgba(168, 85, 247, 0)");
            ctx.fillStyle = halo;
            ctx.beginPath();
            ctx.arc(x, y, r * 3.1, 0, Math.PI * 2);
            ctx.fill();
          } else if (this.mode === "dropshot") {
            const ch = frame.ball.charge;
            const pulse = 0.8 + 0.2 * Math.sin(nowMs * 0.015);
            const haloR = r * (1.5 + ch * 0.85) * pulse;
            const c0 = ch === 2 ? "rgba(192, 132, 252, 0.72)" : ch === 1 ? "rgba(56, 189, 248, 0.58)" : "rgba(148, 163, 184, 0.22)";
            const halo = ctx.createRadialGradient(x, y, r * 0.5, x, y, haloR);
            halo.addColorStop(0, c0);
            halo.addColorStop(1, "rgba(0,0,0,0)");
            ctx.fillStyle = halo;
            ctx.beginPath();
            ctx.arc(x, y, haloR, 0, Math.PI * 2);
            ctx.fill();
          }

          // Main 3D shaded sphere body
          const grad = ctx.createRadialGradient(x - r * 0.34, y - r * 0.34, r * 0.08, x, y, r);
          if (this.mode === "hoops") {
            // Basketball orange-amber tone
            grad.addColorStop(0, "#fed7aa");
            grad.addColorStop(0.4, "#f97316");
            grad.addColorStop(0.85, "#9a3412");
            grad.addColorStop(1, "#431407");
          } else if (this.mode === "heatseeker") {
            const hot = frame.ball.target_team === 1 ? "#fb923c" : "#38bdf8";
            grad.addColorStop(0, "#ffffff");
            grad.addColorStop(0.35, hot);
            grad.addColorStop(0.75, "#7e22ce");
            grad.addColorStop(1, "#1e1b4b");
          } else if (this.mode === "dropshot") {
            const ch = frame.ball.charge;
            grad.addColorStop(0, "#ffffff");
            grad.addColorStop(0.35, ch === 2 ? "#e879f9" : ch === 1 ? "#38bdf8" : "#cbd5e1");
            grad.addColorStop(0.8, ch === 2 ? "#7e22ce" : ch === 1 ? "#0369a1" : "#475569");
            grad.addColorStop(1, "#0f172a");
          } else {
            // Classic sleek futuristic soccer sphere
            grad.addColorStop(0, "#ffffff");
            grad.addColorStop(0.32, "#e2e8f0");
            grad.addColorStop(0.72, "#64748b");
            grad.addColorStop(1, "#1e293b");
          }

          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.fillStyle = grad;
          ctx.fill();

          // Subtle rotating geodesic seam lines so ball reads as a 3D rolling sphere
          if (r > 6) {
            ctx.save();
            ctx.beginPath();
            ctx.arc(x, y, r, 0, Math.PI * 2);
            ctx.clip();
            const spin = (nowMs * 0.002 + (bp[0] + bp[1]) * 0.003) % (Math.PI * 2);
            ctx.strokeStyle = this.mode === "hoops" ? "rgba(28, 25, 23, 0.55)" : "rgba(15, 23, 42, 0.36)";
            ctx.lineWidth = Math.max(0.8, r * 0.08);
            ctx.beginPath();
            ctx.ellipse(x, y, r * Math.abs(Math.cos(spin)), r, 0.35, 0, Math.PI * 2);
            ctx.stroke();
            ctx.beginPath();
            ctx.ellipse(x, y, r, r * Math.abs(Math.sin(spin * 0.7)), -0.35, 0, Math.PI * 2);
            ctx.stroke();
            ctx.restore();
          }

          // Crisp specular rim outline
          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
          ctx.lineWidth = 1.1;
          ctx.stroke();
        }
      });
    }

    _enqueueDemoBursts(queue, cam, nowMs) {
      for (let i = 0; i < this._demoBursts.length; i++) {
        const d = this._demoBursts[i];
        const age = clamp((nowMs - d.startMs) / 1200, 0, 1);
        const cp = this._toCam(cam, d.pos);
        if (cp[2] <= cam.near) continue;
        const sp = this._projectCamPoint(cam, cp);

        queue.push({
          depth: cp[2] - 20,
          draw: (ctx) => {
            const alpha = (1 - age);
            const ringR = 110 + age * 460;
            this._drawCircle3D(ctx, cam, d.pos[0], d.pos[1], d.pos[2], ringR, 24,
              `rgba(251, 146, 60, ${(alpha * 0.95).toFixed(3)})`,
              `rgba(251, 113, 133, ${(alpha * 0.22).toFixed(3)})`, 3.0 * alpha + 1);
            this._drawCircle3D(ctx, cam, d.pos[0], d.pos[1], d.pos[2] + 35, ringR * 0.65, 20,
              `rgba(254, 240, 138, ${(alpha * 0.9).toFixed(3)})`, null, 2.0);

            // Fiery core radial flash
            const coreR = clamp((210 * (1 - age * 0.6) * cam.focal) / cp[2], 8, 90);
            const g = ctx.createRadialGradient(sp[0], sp[1], 1, sp[0], sp[1], coreR);
            g.addColorStop(0, `rgba(254, 249, 195, ${(alpha * 0.9).toFixed(3)})`);
            g.addColorStop(0.4, `rgba(251, 146, 60, ${(alpha * 0.65).toFixed(3)})`);
            g.addColorStop(1, "rgba(239, 68, 68, 0)");
            ctx.fillStyle = g;
            ctx.beginPath();
            ctx.arc(sp[0], sp[1], coreR, 0, Math.PI * 2);
            ctx.fill();
          }
        });
      }
    }

    // -------------------------------------------------------------------------
    // Pass 5: Crisp World-Anchored Floating Car Tags (Boost Bar, ID, Rumble Badge)
    // -------------------------------------------------------------------------
    _renderFloatingTags(ctx, cam, frame) {
      const items = [];
      for (let i = 0; i < frame.cars.length; i++) {
        const car = frame.cars[i];
        const anchor = [car.pos[0], car.pos[1], car.pos[2] + 108];
        const sp = this._projectWorld(cam, anchor);
        if (!sp) continue;
        // Skip off-screen tags
        if (sp[0] < -60 || sp[0] > this.width + 60 || sp[1] < -60 || sp[1] > this.height + 60) continue;
        items.push({ car, x: sp[0], y: sp[1], depth: sp[2] });
      }
      // Draw far tags first so closer cars' tags read cleanly on top
      items.sort((a, b) => b.depth - a.depth);

      ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
      ctx.textBaseline = "middle";

      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        const car = it.car;
        const tc = TEAM_COLORS[car.team];
        const tagW = 54;
        const tagH = 20;
        const rx = Math.round(it.x - tagW * 0.5);
        const ry = Math.round(it.y - tagH);

        // Rumble powerup badge above the boost pill
        if (this.mode === "rumble" && car.powerup > 0 && !car.demoed) {
          const pu = RUMBLE_POWERUPS[car.powerup];
          if (pu) {
            const bw = 54;
            const bh = 16;
            const bx = Math.round(it.x - bw * 0.5);
            const by = ry - bh - 4;
            ctx.fillStyle = car.powerup_active ? pu.color : "rgba(15, 23, 42, 0.88)";
            this._roundRect(ctx, bx, by, bw, bh, 4);
            ctx.fill();
            ctx.strokeStyle = pu.color;
            ctx.lineWidth = car.powerup_active ? 1.5 : 1.0;
            ctx.stroke();

            ctx.fillStyle = car.powerup_active ? "#090d16" : pu.color;
            ctx.textAlign = "center";
            ctx.fillText(`${pu.icon} ${pu.short}`, it.x, by + bh * 0.5 + 0.5);
          }
        }

        // Main mini car tag + boost bar
        ctx.fillStyle = "rgba(9, 13, 22, 0.82)";
        this._roundRect(ctx, rx, ry, tagW, tagH, 4);
        ctx.fill();
        ctx.strokeStyle = car.demoed ? "rgba(251, 113, 133, 0.75)" : tc.glow;
        ctx.lineWidth = 1;
        ctx.stroke();

        // Car ID & boost number
        ctx.textAlign = "left";
        ctx.fillStyle = car.demoed ? "#fb7185" : tc.bright;
        ctx.fillText(`${tc.label}${car.id}`, rx + 4, ry + 7);

        ctx.textAlign = "right";
        ctx.fillStyle = car.demoed ? "#fb7185" : "#e2e8f0";
        ctx.fillText(car.demoed ? "DEMO" : `${Math.round(car.boost)}`, rx + tagW - 4, ry + 7);

        // Mini boost bar track & fill
        const barX = rx + 4;
        const barY = ry + 13.5;
        const barW = tagW - 8;
        const barH = 3.5;
        ctx.fillStyle = "rgba(30, 41, 59, 0.9)";
        ctx.fillRect(barX, barY, barW, barH);
        if (!car.demoed && car.boost > 0) {
          ctx.fillStyle = car.supersonic ? "#fde047" : (car.boost > 25 ? "#fbbf24" : "#f87171");
          ctx.fillRect(barX, barY, barW * (car.boost / 100), barH);
        }
      }
      ctx.textAlign = "left";
    }

    _roundRect(ctx, x, y, w, h, r) {
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.lineTo(x + w - r, y);
      ctx.quadraticCurveTo(x + w, y, x + w, y + r);
      ctx.lineTo(x + w, y + h - r);
      ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
      ctx.lineTo(x + r, y + h);
      ctx.quadraticCurveTo(x, y + h, x, y + h - r);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.closePath();
    }

    // -------------------------------------------------------------------------
    // Pass 6: Unobtrusive Bottom-Right Corner Hint
    // -------------------------------------------------------------------------
    _renderCornerHint(ctx, w, h) {
      const label = this._hasLiveFrames
        ? (this.cameraMode === "orbital" || this.cameraMode === "ball"
            ? "Drag to orbit \u00B7 Scroll to zoom \u00B7 Dbl-click reset"
            : `Camera: ${this.cameraMode.toUpperCase()}`)
        : "ATTRACT PREVIEW \u00B7 Drag to orbit \u00B7 Scroll to zoom";

      ctx.font = "500 10.5px ui-sans-serif, system-ui, -apple-system, sans-serif";
      const tw = ctx.measureText(label).width;
      const pw = tw + 18;
      const ph = 22;
      const px = w - pw - 12;
      const py = h - ph - 10;

      ctx.fillStyle = "rgba(9, 13, 22, 0.64)";
      this._roundRect(ctx, px, py, pw, ph, 6);
      ctx.fill();
      ctx.strokeStyle = this._hasLiveFrames ? "rgba(51, 65, 85, 0.6)" : "rgba(56, 189, 248, 0.35)";
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = this._hasLiveFrames ? "rgba(148, 163, 184, 0.85)" : "rgba(125, 211, 252, 0.9)";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, px + 9, py + ph * 0.5);
    }
  }

  // Expose globally
  global.EclipseArenaViewer = EclipseArenaViewer;
})(typeof window !== "undefined" ? window : globalThis);
