"""Run manager, GPU telemetry, parameter/VRAM estimator, 20 Hz arena preview engine, and benchmarks.

Zero external dependencies beyond Python stdlib + PyTorch / NumPy / EclipseRL.
"""
from __future__ import annotations

import collections
import csv
import inspect
import io
import json
import math
import os
import queue
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..rlbot_export import export_rlbot
from ..sim import PAD_POSITIONS, Mutators, Sim
from .live_bridge import LiveBridge, normalize_metrics_record, read_live_frame, state_to_arena_frame

VERSION = "3.2.0"
MODES = ["soccar", "heatseeker", "hoops", "snowday", "dropshot", "rumble"]
ALL_MODES = [*MODES, "custom"]
STARTER_PRESETS = ("fast", "balanced", "long")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PAD_COORDS = PAD_POSITIONS.tolist()  # 34 [x, y, z]

# Regex for parsing standard examples/train.py stdout lines as fallback metrics
_TRAIN_LINE_RE = re.compile(
    r"it\s+(?P<it>\d+)\s+steps\s+(?P<steps>[\d,]+)\s+sps\s+(?P<sps>[\d,]+)\s+"
    r"rew\s+(?P<reward>[+-]?[\d.]+).*?ent\s+(?P<entropy>[+-]?[\d.]+)\s+"
    r"vloss\s+(?P<value_loss>[+-]?[\d.]+)\s+clip\s+(?P<clip_frac>[+-]?[\d.]+)"
    r"(?:.*?\[collect\s+(?P<collect_s>[\d.]+)s\s+update\s+(?P<update_s>[\d.]+)s\])?"
)

_CKPT_STEP_RE = re.compile(r"(\d+)")

# --------------------------------------------------------------------------- GPU telemetry
_gpu_cache_lock = threading.Lock()
_gpu_cache_ts = 0.0
_gpu_cache_val: dict[str, Any] | None = None


def get_gpu_stats(force_refresh: bool = False) -> dict[str, Any]:
    """Return GPU name, VRAM (total/used MB), utilization %, temperature C, and CUDA flag."""
    global _gpu_cache_ts, _gpu_cache_val
    now = time.monotonic()
    with _gpu_cache_lock:
        if not force_refresh and _gpu_cache_val is not None and (now - _gpu_cache_ts) < 1.5:
            return dict(_gpu_cache_val)

    cuda_ok = bool(torch.cuda.is_available())
    result: dict[str, Any] = {
        "name": "CPU",
        "vram_total_mb": 0,
        "vram_used_mb": 0,
        "util_pct": 0,
        "temp_c": 0,
        "cuda": cuda_ok,
    }

    if cuda_ok:
        try:
            result["name"] = str(torch.cuda.get_device_name(0))
            free_b, total_b = torch.cuda.mem_get_info(0)
            result["vram_total_mb"] = int(round(total_b / (1024 * 1024)))
            result["vram_used_mb"] = int(round((total_b - free_b) / (1024 * 1024)))
        except Exception:
            pass

    # Query nvidia-smi for live utilization, temperature, and system-wide VRAM usage
    try:
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": 2.0,
            "check": False,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            **kwargs,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            if len(parts) >= 5:
                result["name"] = parts[0] or result["name"]
                result["vram_total_mb"] = int(float(parts[1]))
                result["vram_used_mb"] = int(float(parts[2]))
                result["util_pct"] = int(float(parts[3]))
                result["temp_c"] = int(float(parts[4]))
    except Exception:
        pass

    with _gpu_cache_lock:
        _gpu_cache_val = dict(result)
        _gpu_cache_ts = now
    return result


# --------------------------------------------------------------------------- Config & VRAM estimator
def _parse_hidden(raw: Any) -> list[int]:
    if raw is None:
        return [256, 256, 256]
    if isinstance(raw, int):
        return [max(16, int(raw))] * 3
    if isinstance(raw, str):
        nums = [int(x.strip()) for x in raw.split(",") if x.strip().isdigit()]
        return nums if nums else [256, 256, 256]
    if isinstance(raw, (list, tuple)):
        nums = [max(16, int(x)) for x in raw if x is not None]
        return nums if nums else [256, 256, 256]
    return [256, 256, 256]


def _mlp_params(d_in: int, d_out: int | None, hidden: list[int], activation: str, norm: str, residual: bool) -> int:
    total = 0
    d = d_in
    act = activation.lower()
    nm = norm.lower()
    for h in hidden:
        if act == "swiglu":
            is_res = bool(residual and d == h)
            # gate_up: Linear(d, 2*h)
            total += d * (2 * h) + (2 * h)
            if is_res:
                # pre_norm + down: Linear(h, h)
                total += h * h + h
                if nm == "layernorm":
                    total += 2 * d
                elif nm == "rmsnorm":
                    total += d
            else:
                if nm == "layernorm":
                    total += 2 * h
                elif nm == "rmsnorm":
                    total += h
        elif residual and d == h:
            total += h * h + h
            if nm == "layernorm":
                total += 2 * h
            elif nm == "rmsnorm":
                total += h
        else:
            total += d * h + h
            if nm == "layernorm":
                total += 2 * h
            elif nm == "rmsnorm":
                total += h
        d = h
    if d_out is not None:
        total += d * d_out + d_out
    return total


def estimate_config(cfg: dict[str, Any], default_meshes: str = "") -> dict[str, Any]:
    """Estimate exact parameter count, GPU VRAM breakdown, CLI command, and config warnings."""
    cfg = cfg or {}
    mode = str(cfg.get("mode", "soccar")).lower()
    team_size = max(1, int(cfg.get("team_size", 1)))
    n_blue = int(cfg.get("n_blue", team_size))
    n_cars = int(cfg.get("n_cars", max(2 * team_size, n_blue + team_size)))
    if "n_blue" not in cfg and "n_cars" not in cfg:
        n_blue = team_size
        n_cars = 2 * team_size
    elif "n_cars" not in cfg:
        n_cars = max(n_blue + 1, 2 * team_size)
    max_team = max(3, team_size, n_blue, max(1, n_cars - n_blue))

    sims = max(1, int(cfg.get("sims", 2048)))
    batch_size = max(1, int(cfg.get("batch_size", 100_000)))
    minibatch_size = max(1, int(cfg.get("minibatch_size", 12_500)))
    hidden = _parse_hidden(cfg.get("hidden", [256, 256, 256]))
    shared_layers = int(cfg.get("shared_layers", 0))
    activation = str(cfg.get("activation", "relu")).lower()
    norm = str(cfg.get("norm", "none")).lower()
    residual = bool(cfg.get("residual", False))
    attention_dim = max(0, int(cfg.get("attention_dim", 0)))
    attention_heads = max(1, int(cfg.get("attention_heads", 4)))
    optimizer = str(cfg.get("optimizer", "adam")).lower()
    fp8 = bool(cfg.get("fp8", False))
    recurrent = bool(cfg.get("recurrent", False))
    play_ahead = bool(cfg.get("play_ahead", False))
    ext_obs = bool(cfg.get("ext_obs", False))
    mask_actions = bool(cfg.get("mask_actions", False))
    ema = float(cfg.get("ema", 0.0) or 0.0)
    tick_skip = max(1, int(cfg.get("tick_skip", 8)))
    n_actions = int(cfg.get("n_actions", 90))
    meshes = str(cfg.get("meshes_path") or cfg.get("meshes") or default_meshes or "path/to/meshes")
    out_dir = str(cfg.get("out") or f"runs/{mode}_{team_size}v{team_size}")

    # v3.1 options
    script_kind, starter_preset = _resolve_script_kind(cfg)
    arena_dir = str(cfg.get("arena") or cfg.get("custom_arena") or cfg.get("arena_path") or "").strip()
    match_length = _parse_positive_float(cfg.get("match_length"))
    mode_obs = bool(cfg.get("mode_obs", False))
    bc_anchor = str(cfg.get("bc_anchor") or "").strip()
    bc_kl_coef = _parse_positive_float(cfg.get("bc_kl_coef"))
    reward_recipe = str(cfg.get("reward_recipe") or "").strip()
    state_recipe = str(cfg.get("state_recipe") or "").strip()

    warnings: list[str] = []
    if mode not in ALL_MODES:
        warnings.append(f"Unknown mode '{mode}'; expected one of {', '.join(ALL_MODES)}.")
    if mode == "custom" and not arena_dir:
        warnings.append("Custom mode selected without a Custom Map Folder (--arena).")
    if shared_layers < 0 or shared_layers > len(hidden):
        warnings.append(f"shared_layers ({shared_layers}) must be between 0 and {len(hidden)}; clamped for estimate.")
        shared_layers_clamped = max(0, min(shared_layers, len(hidden)))
    else:
        shared_layers_clamped = shared_layers
    if attention_dim > 0 and attention_dim % attention_heads != 0:
        warnings.append(f"attention_dim ({attention_dim}) must be divisible by attention_heads ({attention_heads}).")
    if minibatch_size > batch_size:
        warnings.append(f"minibatch_size ({minibatch_size:,}) exceeds batch_size ({batch_size:,}).")

    # Observation size (DefaultObs: 19 per car, ExtObs: 26 per car)
    car_dim = 26 if ext_obs else 19
    obs_size = 9 + 8 + 34 + car_dim * (2 * max_team)

    # Exact parameter count matching ActorCritic
    params = 0
    if attention_dim > 0:
        D = attention_dim
        # self_proj, ball_proj, car_proj, big_pad_proj, small_pad_proj
        params += (17 + car_dim) * D + D
        params += 9 * D + D
        params += (car_dim + 1) * D + D
        params += 6 * D + D
        params += 28 * D + D
        # q_norm, kv_norm, out_norm (RMSNorm)
        params += D + D + (2 * D)
        # q_proj (no bias), kv_proj (no bias), o_proj (bias)
        params += D * D + D * (2 * D) + D * D + D
        stem_in = 2 * D
    else:
        stem_in = obs_size

    params += _mlp_params(stem_in, None, hidden[:shared_layers_clamped], activation, norm, residual)
    head_in = hidden[shared_layers_clamped - 1] if shared_layers_clamped > 0 else stem_in

    if recurrent:
        gru_h = hidden[shared_layers_clamped] if shared_layers_clamped < len(hidden) else hidden[-1]
        # Single-layer GRU: 3 * (head_in * gru_h + gru_h * gru_h + 2 * gru_h)
        params += 3 * (head_in * gru_h + gru_h * gru_h + 2 * gru_h)
        head_in = gru_h

    params += _mlp_params(head_in, n_actions, hidden[shared_layers_clamped:], activation, norm, residual)
    params += _mlp_params(head_in, 1, hidden[shared_layers_clamped:], activation, norm, residual)

    # VRAM estimation (MB)
    # Simulator: collision mesh BVH (~18 MB) + per-sim CUDA SoA state + contact buffers + exported tensors
    state_floats = 9 + n_cars * (42 if ext_obs else 22) + 34
    per_sim_kb = 4.2 + 0.85 * n_cars + (0.25 if mode == "dropshot" else 0.0)
    sim_state_mb = (sims * per_sim_kb) / 1024.0
    env_tensors_mb = (sims * (state_floats * 3 + n_cars * obs_size) * 4) / (1024.0 * 1024.0)
    vram_sim_mb = round(24.0 + sim_state_mb + env_tensors_mb, 2)

    # Model + optimizer + rollout buffers + minibatch activations
    # Weights (FP32) + Gradients (FP32) + Actor copy (FP32/BF16) + Optimizer state (Adam=2x, Muon=1.2x) + optional EMA
    opt_mult = 2.0 if optimizer in ("adam", "adamw") else 1.25
    ema_mult = 1.0 if ema > 0 else 0.0
    weight_bytes = params * 4 * (2.0 + 0.5 + opt_mult + ema_mult)
    if fp8:
        weight_bytes *= 0.82

    # Rollout buffers: obs + act + logp + val + rew + done + adv + ret
    slot_mult = 2 if play_ahead else 1
    rollout_bytes = slot_mult * batch_size * (obs_size * 4 + 32)
    if recurrent:
        rollout_bytes += slot_mult * batch_size * hidden[-1] * 4

    # Minibatch activations (forward + backward intermediates)
    act_dtype_bytes = 1.5 if fp8 else 2.0
    max_w = max(hidden + ([attention_dim * 2] if attention_dim > 0 else []))
    act_bytes = minibatch_size * (obs_size + len(hidden) * max_w * 3 + n_actions * 2) * act_dtype_bytes
    cuda_context_mb = 180.0

    vram_model_mb = round(cuda_context_mb + (weight_bytes + rollout_bytes + act_bytes) / (1024.0 * 1024.0), 2)
    vram_total_mb = round(vram_sim_mb + vram_model_mb, 2)

    gpu = get_gpu_stats()
    if gpu.get("cuda") and gpu.get("vram_total_mb", 0) > 0:
        avail = gpu["vram_total_mb"]
        if vram_total_mb > avail * 0.92:
            warnings.append(
                f"Estimated VRAM ({vram_total_mb:,.0f} MB) is close to or exceeds GPU VRAM ({avail:,} MB); "
                "consider lowering --sims, --batch, or --minibatch."
            )
    if play_ahead:
        warnings.append("play_ahead doubles rollout buffer VRAM for dual-stream overlap.")

    # Build CLI command
    entry_script = "examples/starter_bot.py" if script_kind == "starter_bot" else "examples/train.py"
    cmd = [
        "python", entry_script,
        "--meshes", meshes,
        "--sims", str(sims),
        "--modes", str(team_size),
        "--tick-skip", str(tick_skip),
        "--batch", str(batch_size),
        "--minibatch", str(minibatch_size),
        "--out", out_dir,
    ]
    if script_kind == "starter_bot":
        if starter_preset and starter_preset != "balanced":
            cmd += ["--preset", starter_preset]
    if mode != "soccar":
        cmd += ["--mode", mode]
    if arena_dir:
        cmd += ["--arena", arena_dir]
    if match_length is not None and match_length > 0.0:
        cmd += ["--match-length", _format_num(match_length)]
    if mode_obs:
        cmd.append("--mode-obs")
    if bc_anchor:
        cmd += ["--bc-anchor", bc_anchor]
        if bc_kl_coef is not None and bc_kl_coef > 0.0:
            cmd += ["--bc-kl-coef", _format_num(bc_kl_coef)]
    if script_kind != "starter_bot":
        if shared_layers_clamped > 0:
            cmd += ["--shared-layers", str(shared_layers_clamped)]
        if activation != "relu":
            cmd += ["--activation", activation]
        if norm != "none":
            cmd += ["--norm", norm]
        if residual:
            cmd.append("--residual")
        if attention_dim > 0:
            cmd += ["--attention-dim", str(attention_dim), "--attention-heads", str(attention_heads)]
        if optimizer != "adam":
            cmd += ["--optimizer", "muon" if optimizer == "muon" else "adam"]
        if cfg.get("target_entropy") is not None and str(cfg.get("target_entropy")) != "":
            cmd += ["--target-entropy", str(cfg["target_entropy"])]
        if mask_actions:
            cmd.append("--mask-actions")
        if play_ahead:
            cmd.append("--play-ahead")
        if ext_obs:
            cmd.append("--ext-obs")
        if fp8:
            cmd.append("--fp8")
        if ema > 0:
            cmd += ["--ema", str(ema)]
    starts_str = _format_starts(cfg.get("starts"))
    if starts_str:
        cmd += ["--starts", starts_str]
    if reward_recipe:
        cmd += ["--reward-recipe", reward_recipe]
    if state_recipe:
        cmd += ["--state-recipe", state_recipe]

    cli_command = " ".join(
        f'"{tok}"' if (" " in tok and not tok.startswith('"')) else tok
        for tok in cmd
    )

    return {
        "params": int(params),
        "vram_sim_mb": float(vram_sim_mb),
        "vram_model_mb": float(vram_model_mb),
        "vram_total_mb": float(vram_total_mb),
        "cli_command": cli_command,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- 20 Hz Preview Arena Engine
def _sim_supports_mode() -> bool:
    try:
        sig = inspect.signature(Sim.__init__)
        return "mode" in sig.parameters
    except Exception:
        return False


def _sim_dll_exists() -> bool:
    lib_name = "eclipse_sim.dll" if sys.platform == "win32" else "libeclipse_sim.so"
    return (_REPO_ROOT / "eclipse_rl" / "lib" / lib_name).is_file()


def _heuristic_controls_torch(state: Any, n_cars: int, device: torch.device, mode: str = "soccar") -> torch.Tensor:
    """Simple chase-the-ball controller so real GPU Sim previews look lively and dynamic."""
    ch = 9 if mode == "rumble" else 8
    ctl = torch.zeros(1, n_cars, ch, device=device, dtype=torch.float32)
    bpos = state.ball_pos[0]  # [3]
    cpos = state.car_pos[0]   # [C, 3]
    cfwd = state.car_forward[0]  # [C, 3]
    to_ball = bpos.unsqueeze(0) - cpos  # [C, 3]
    dist_xy = torch.linalg.norm(to_ball[:, :2], dim=-1).clamp_min(1.0)
    dir_x = to_ball[:, 0] / dist_xy
    dir_y = to_ball[:, 1] / dist_xy
    fwd_x, fwd_y = cfwd[:, 0], cfwd[:, 1]
    dot = (fwd_x * dir_x + fwd_y * dir_y).clamp(-1.0, 1.0)
    cross_z = fwd_x * dir_y - fwd_y * dir_x

    ctl[0, :, 0] = torch.where(dot > -0.2, torch.ones_like(dot), -torch.ones_like(dot))  # throttle
    ctl[0, :, 1] = (cross_z * 2.5).clamp(-1.0, 1.0)                                      # steer
    ctl[0, :, 3] = ctl[0, :, 1]                                                          # yaw
    ctl[0, :, 6] = ((dot > 0.75) & (dist_xy > 600.0)).float()                            # boost
    ctl[0, :, 5] = ((dist_xy < 320.0) & (bpos[2] > 180.0) & (state.on_ground[0] > 0.5)).float()  # jump
    if ch == 9 and getattr(state, "powerup", None) is not None:
        has_pu = state.powerup[0] > 0
        ctl[0, :, 8] = (has_pu & (dist_xy < 1800.0)).float()
    return ctl


_DEMO_MODE_MAP = {
    "default": 0,
    "normal": 0,
    "0": 0,
    "on_contact": 1,
    "contact": 1,
    "1": 1,
    "disabled": 2,
    "off": 2,
    "none": 2,
    "2": 2,
}


def _format_num(val: float) -> str:
    """Format a float cleanly for CLI flags (e.g. 300.0 -> '300', 0.1 -> '0.1')."""
    fv = float(val)
    if fv.is_integer():
        return str(int(fv))
    return f"{fv:g}"


def _parse_positive_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v) or v <= 0.0:
        return None
    return v


def _resolve_script_kind(cfg: dict[str, Any]) -> tuple[str, str]:
    """Return ``('starter_bot' | 'train', starter_preset)`` from config."""
    raw_script = str(cfg.get("script") or cfg.get("trainer") or "train").strip().lower()
    preset = str(cfg.get("starter_preset") or cfg.get("preset") or "balanced").strip().lower()
    if preset not in STARTER_PRESETS:
        preset = "balanced"
    if "starter" in raw_script:
        return "starter_bot", preset
    return "train", preset


def _format_starts(raw: Any) -> str:
    """Format starts config (dict or string) into CLI format `air=0.15,wall=0.1`."""
    if not raw:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, dict):
        parts: list[str] = []
        for k, v in raw.items():
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > 0.0 and not (math.isnan(fv) or math.isinf(fv)):
                parts.append(f"{k}={fv:g}")
        return ",".join(parts)
    return str(raw).strip()


def _parse_demo_mode(val: Any) -> int:
    if val is None:
        return 0
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return max(0, min(2, int(val)))
    key = str(val).strip().lower()
    if key in _DEMO_MODE_MAP:
        return _DEMO_MODE_MAP[key]
    try:
        return max(0, min(2, int(float(key))))
    except ValueError:
        return 0


def _parse_gravity(val: Any, default_uu: float = -650.0) -> float:
    """Accept either multiplier (0 < g <= 10 -> -650 * g) or raw uu/s^2 (negative or 0)."""
    if val is None or val == "":
        return default_uu
    g = float(val)
    if math.isnan(g) or math.isinf(g):
        return default_uu
    if 0.0 < g <= 10.0:
        return default_uu * g
    return g


def _is_default_mutators(mutators: dict[str, Any] | None) -> bool:
    """Return True if mutators is empty or contains only stock default settings."""
    if not mutators:
        return True
    if bool(mutators.get("infinite_boost", False)):
        return False
    if _parse_demo_mode(mutators.get("demo_mode", 0)) != 0:
        return False
    if "gravity" in mutators and mutators["gravity"] is not None:
        if abs(_parse_gravity(mutators["gravity"]) - (-650.0)) > 1e-3:
            return False
    if "ball_size" in mutators and mutators["ball_size"] is not None:
        if abs(float(mutators["ball_size"]) - 1.0) > 1e-3:
            return False
    if "ball_radius" in mutators and mutators["ball_radius"] is not None:
        if abs(float(mutators["ball_radius"]) - 92.75) > 0.5:
            return False
    if "bounciness" in mutators and mutators["bounciness"] is not None:
        if abs(float(mutators["bounciness"]) - 1.0) > 1e-3:
            return False
    if "ball_restitution" in mutators and mutators["ball_restitution"] is not None:
        if abs(float(mutators["ball_restitution"]) - 0.60) > 1e-3:
            return False
    for k, default_v in (("ball_max_speed", 6000.0), ("car_max_speed", 2300.0), ("boost_strength", 1.0), ("boost_recharge", 0.0)):
        if k in mutators and mutators[k] is not None:
            if abs(float(mutators[k]) - default_v) > 1e-3:
                return False
    return True


def _normalize_mutators_for_sim(mutators: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize frontend mutator payload (multipliers + string demo_mode) into raw simulator values."""
    if not mutators:
        return {}
    out: dict[str, Any] = {}
    if "gravity" in mutators and mutators["gravity"] is not None:
        out["gravity"] = _parse_gravity(mutators["gravity"])
    if "ball_radius" in mutators and mutators["ball_radius"] is not None:
        out["ball_radius"] = float(mutators["ball_radius"])
    elif "ball_size" in mutators and mutators["ball_size"] is not None:
        out["ball_radius"] = 92.75 * max(0.25, float(mutators["ball_size"]))
    if "ball_restitution" in mutators and mutators["ball_restitution"] is not None:
        out["ball_restitution"] = float(mutators["ball_restitution"])
    elif "bounciness" in mutators and mutators["bounciness"] is not None:
        out["ball_restitution"] = max(0.05, min(0.99, 0.60 * float(mutators["bounciness"])))
    if "infinite_boost" in mutators:
        out["infinite_boost"] = bool(mutators["infinite_boost"])
    if "demo_mode" in mutators:
        out["demo_mode"] = _parse_demo_mode(mutators["demo_mode"])
    for k in ("ball_max_speed", "car_max_speed", "boost_strength", "boost_recharge"):
        if k in mutators and mutators[k] is not None:
            out[k] = float(mutators[k])
    return out


class _ProceduralArena:
    """Self-contained 3D Rocket League physics fallback supporting all 6 modes + mutators."""

    def __init__(self, mode: str, team_size: int = 2, n_blue: int | None = None,
                 mutators: dict[str, Any] | None = None, seed: int = 42):
        self.mode = mode if mode in ALL_MODES else "soccar"
        self.mutators = dict(mutators or {})
        self.team_size = max(1, min(4, int(team_size)))
        self.n_blue = self.team_size if n_blue is None else max(1, int(n_blue))
        self.n_cars = max(self.n_blue + 1, 2 * self.team_size)
        self.rng = random.Random(seed)

        # Arena dimensions (Unreal Units)
        if self.mode == "hoops":
            self.half_x, self.half_y, self.ceil_z = 2966.0, 3581.0, 1820.0
            default_r, default_rest = 96.38, 0.75
        elif self.mode == "dropshot":
            self.half_x, self.half_y, self.ceil_z = 4600.0, 4400.0, 2020.0
            default_r, default_rest = 100.45, 0.62
        elif self.mode == "snowday":
            self.half_x, self.half_y, self.ceil_z = 4096.0, 5120.0, 2044.0
            default_r, default_rest = 114.0, 0.28
        else:
            self.half_x, self.half_y, self.ceil_z = 4096.0, 5120.0, 2044.0
            default_r, default_rest = 92.75, 0.60

        if self.mutators.get("ball_radius") is not None:
            self.ball_r = max(20.0, float(self.mutators["ball_radius"]))
        elif self.mutators.get("ball_size") is not None:
            self.ball_r = max(20.0, default_r * float(self.mutators["ball_size"]))
        else:
            self.ball_r = default_r

        if self.mutators.get("ball_restitution") is not None:
            self.restitution = max(0.05, min(0.99, float(self.mutators["ball_restitution"])))
        elif self.mutators.get("bounciness") is not None:
            self.restitution = max(0.05, min(0.99, default_rest * float(self.mutators["bounciness"])))
        else:
            self.restitution = default_rest

        self.gravity = _parse_gravity(self.mutators.get("gravity"), default_uu=-650.0)
        self.infinite_boost = bool(self.mutators.get("infinite_boost", False))
        self.demo_mode = _parse_demo_mode(self.mutators.get("demo_mode", 0))
        self.ball_max_speed = float(self.mutators.get("ball_max_speed", 6000.0))
        self.car_max_speed = float(self.mutators.get("car_max_speed", 2300.0))

        self.t = 0.0
        self.score = [0, 0]
        self.pad_timers = [0.0] * 34
        self.tiles = [0] * 140 if self.mode == "dropshot" else None
        self.ball_charge = 0
        self.target_team = 0
        self.heatseeker_speed = 1900.0
        self.reset_kickoff()

    def reset_kickoff(self) -> None:
        z0 = 26.0 if self.mode == "snowday" else self.ball_r + 1.0
        vz0 = 780.0 if self.mode == "hoops" else (240.0 if self.mode == "dropshot" else 0.0)
        self.ball_pos = [0.0, 0.0, z0]
        self.ball_vel = [self.rng.uniform(-40, 40), self.rng.uniform(-40, 40), vz0]
        self.ball_charge = 0
        self.target_team = self.rng.choice([0, 1]) if self.mode == "heatseeker" else 0
        self.heatseeker_speed = 1900.0
        if self.mode == "dropshot":
            self.tiles = [0] * 140

        self.cars: list[dict[str, Any]] = []
        blue_spawns = [(-1952, -2464), (1952, -2464), (0, -3840), (-256, -3000)]
        orange_spawns = [(1952, 2464), (-1952, 2464), (0, 3840), (256, 3000)]
        scale_x = self.half_x / 4096.0
        scale_y = self.half_y / 5120.0
        for i in range(self.n_cars):
            team = 0 if i < self.n_blue else 1
            slot = i if team == 0 else (i - self.n_blue)
            sx, sy = (blue_spawns if team == 0 else orange_spawns)[slot % 4]
            sx *= scale_x
            sy *= scale_y
            yaw = math.atan2(-sy, -sx)
            self.cars.append({
                "id": i,
                "team": team,
                "pos": [sx, sy, 17.0],
                "vel": [0.0, 0.0, 0.0],
                "yaw": yaw,
                "pitch": 0.0,
                "boost": 100.0 if self.infinite_boost else 33.0,
                "on_ground": True,
                "supersonic": False,
                "demoed": False,
                "demo_timer": 0.0,
                "powerup": 0,
                "powerup_timer": 4.0 + self.rng.uniform(0.0, 4.0) if self.mode == "rumble" else 0.0,
                "powerup_active": False,
                "active_timer": 0.0,
                "bias": self.rng.uniform(-220.0, 220.0),
            })

    def _damage_dropshot_tiles(self, bx: float, by: float) -> bool:
        """Damage Dropshot tiles near (bx, by) on opponent half. Returns True if ball fell in hole."""
        assert self.tiles is not None
        # Map 140 tiles onto a 10 rows x 14 cols hex-like grid covering [-half_x, half_x] x [-half_y, half_y]
        row = int((by + self.half_y) / (2.0 * self.half_y) * 10.0)
        col = int((bx + self.half_x) / (2.0 * self.half_x) * 14.0)
        row = max(0, min(9, row))
        col = max(0, min(13, col))
        idx = row * 14 + col
        if self.tiles[idx] >= 2:
            # Scored through broken floor! Blue half is y < 0 (rows 0..4), Orange half is y >= 0 (rows 5..9)
            if by >= 0.0:
                self.score[0] += 1
            else:
                self.score[1] += 1
            return True

        radius = 0 if self.ball_charge == 0 else (1 if self.ball_charge == 1 else 2)
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if abs(dr) + abs(dc) > radius + (1 if radius == 2 else 0):
                    continue
                rr, cc = row + dr, col + dc
                if 0 <= rr < 10 and 0 <= cc < 14:
                    # Only damage the half the ball landed on
                    if (by >= 0.0 and rr >= 5) or (by < 0.0 and rr < 5):
                        t_idx = rr * 14 + cc
                        if self.tiles[t_idx] < 2:
                            self.tiles[t_idx] += 1
        return False

    def step(self, dt: float = 0.05) -> dict[str, Any]:
        """Advance physics in 3 substeps (60 Hz) and return an ArenaFrame dict."""
        substeps = 3
        h = dt / substeps
        for _ in range(substeps):
            self._substep(h)
        return self.to_frame()

    def _substep(self, dt: float) -> None:
        self.t += dt

        # Update boost pad timers
        for p_idx in range(34):
            if self.pad_timers[p_idx] > 0.0:
                self.pad_timers[p_idx] = max(0.0, self.pad_timers[p_idx] - dt)

        # Ball physics
        bx, by, bz = self.ball_pos
        vx, vy, vz = self.ball_vel

        if self.mode == "heatseeker":
            goal_y = self.half_y if self.target_team == 1 else -self.half_y
            tx, ty, tz = 0.0, goal_y, 340.0
            dx, dy, dz = tx - bx, ty - by, tz - bz
            dist = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))
            homing = 2400.0
            vx += (dx / dist) * homing * dt
            vy += (dy / dist) * homing * dt
            vz += ((dz / dist) * homing + self.gravity * 0.15) * dt
            spd = math.sqrt(vx * vx + vy * vy + vz * vz)
            if spd > 1.0:
                scale = min(self.heatseeker_speed, self.ball_max_speed) / spd
                vx, vy, vz = vx * scale, vy * scale, vz * scale
        elif self.mode == "snowday":
            # Puck stays low on the ice with low drag
            vz += self.gravity * dt
            vx *= (1.0 - 0.12 * dt)
            vy *= (1.0 - 0.12 * dt)
        else:
            vz += self.gravity * dt
            vx *= (1.0 - 0.03 * dt)
            vy *= (1.0 - 0.03 * dt)
            vz *= (1.0 - 0.03 * dt)

        bx += vx * dt
        by += vy * dt
        bz += vz * dt

        # Floor & ceiling collisions
        floor_z = 24.0 if self.mode == "snowday" else self.ball_r
        if bz < floor_z:
            bz = floor_z
            if vz < -180.0 and self.mode == "dropshot":
                scored = self._damage_dropshot_tiles(bx, by)
                if scored:
                    self.reset_kickoff()
                    return
            vz = -vz * self.restitution
            if abs(vz) < 40.0:
                vz = 0.0
        elif bz > self.ceil_z - self.ball_r:
            bz = self.ceil_z - self.ball_r
            vz = -abs(vz) * self.restitution

        # Wall & goal checks
        if self.mode == "hoops":
            # Raised hoops rims near y = +/- 3000, z = 365, radius ~ 620
            for hoop_team, hy in ((0, -3000.0), (1, 3000.0)):
                r_dist = math.hypot(bx, by - hy)
                if r_dist < 540.0 and abs(bz - 365.0) < 95.0 and vz < -60.0:
                    if hoop_team == 1:
                        self.score[0] += 1
                    else:
                        self.score[1] += 1
                    self.reset_kickoff()
                    return
            if abs(bx) > self.half_x - self.ball_r:
                bx = math.copysign(self.half_x - self.ball_r, bx)
                vx = -vx * self.restitution
            if abs(by) > self.half_y - self.ball_r:
                by = math.copysign(self.half_y - self.ball_r, by)
                vy = -vy * self.restitution
        else:
            in_goal_mouth = (
                self.mode in ("soccar", "heatseeker", "snowday", "rumble")
                and abs(bx) < 893.0
                and bz < 642.0
            )
            if abs(bx) > self.half_x - self.ball_r:
                bx = math.copysign(self.half_x - self.ball_r, bx)
                vx = -vx * self.restitution
            if abs(by) > self.half_y - self.ball_r:
                if in_goal_mouth:
                    if abs(by) > self.half_y + 120.0:
                        if by > 0:
                            self.score[0] += 1
                        else:
                            self.score[1] += 1
                        self.reset_kickoff()
                        return
                else:
                    by = math.copysign(self.half_y - self.ball_r, by)
                    vy = -vy * self.restitution
                    if self.mode == "heatseeker":
                        self.target_team = 0 if by > 0 else 1
                        self.heatseeker_speed = min(self.ball_max_speed, self.heatseeker_speed + 180.0)

        # Speed clamp
        bspd = math.sqrt(vx * vx + vy * vy + vz * vz)
        if bspd > self.ball_max_speed:
            s = self.ball_max_speed / bspd
            vx, vy, vz = vx * s, vy * s, vz * s

        self.ball_pos = [bx, by, bz]
        self.ball_vel = [vx, vy, vz]

        # Update cars
        for car in self.cars:
            if car["demoed"]:
                car["demo_timer"] -= dt
                if car["demo_timer"] <= 0.0:
                    car["demoed"] = False
                    car["pos"] = [
                        self.rng.choice([-2200.0, 2200.0]) * (self.half_x / 4096.0),
                        (-3800.0 if car["team"] == 0 else 3800.0) * (self.half_y / 5120.0),
                        17.0,
                    ]
                    car["vel"] = [0.0, 0.0, 0.0]
                    car["boost"] = 100.0 if self.infinite_boost else 33.0
                continue

            # Rumble powerup charge & activation
            if self.mode == "rumble":
                if car["active_timer"] > 0.0:
                    car["active_timer"] -= dt
                    if car["active_timer"] <= 0.0:
                        car["powerup_active"] = False
                        car["powerup"] = 0
                        car["powerup_timer"] = 8.0
                elif car["powerup"] == 0:
                    car["powerup_timer"] -= dt
                    if car["powerup_timer"] <= 0.0:
                        car["powerup"] = self.rng.randint(1, 11)
                else:
                    # Trigger powerup when reasonably close to the ball
                    d_ball = math.hypot(bx - car["pos"][0], by - car["pos"][1])
                    if d_ball < 1400.0 and self.rng.random() < 0.04:
                        car["powerup_active"] = True
                        car["active_timer"] = 2.5
                        pu = car["powerup"]
                        if pu in (2, 3, 9):  # plunger / haymaker / power hitter impulse
                            dir_y = 1.0 if car["team"] == 0 else -1.0
                            self.ball_vel[1] += dir_y * 950.0
                            self.ball_vel[2] += 360.0
                        elif pu == 8:  # freezer
                            self.ball_vel = [0.0, 0.0, 0.0]

            cx, cy, cz = car["pos"]
            cvx, cvy, cvz = car["vel"]

            # Steer toward predicted ball offset so teammates spread naturally
            goal_dir = 1.0 if car["team"] == 0 else -1.0
            tx = bx + car["bias"] * 0.35
            ty = by - goal_dir * 110.0
            dx, dy = tx - cx, ty - cy
            desired_yaw = math.atan2(dy, dx)
            diff = (desired_yaw - car["yaw"] + math.pi) % (2.0 * math.pi) - math.pi
            car["yaw"] += max(-3.6 * dt, min(3.6 * dt, diff * 4.2 * dt))

            fx, fy = math.cos(car["yaw"]), math.sin(car["yaw"])
            dist = math.hypot(dx, dy)
            boosting = (car["boost"] > 1.0 or self.infinite_boost) and abs(diff) < 0.55 and dist > 450.0
            accel = 1850.0 + (990.0 if boosting else 0.0)
            if boosting and not self.infinite_boost:
                car["boost"] = max(0.0, car["boost"] - 33.3 * dt)

            cvx += fx * accel * dt
            cvy += fy * accel * dt
            # Lateral grip + drag
            fwd_spd = cvx * fx + cvy * fy
            lat_spd = -cvx * fy + cvy * fx
            lat_spd *= max(0.0, 1.0 - 7.0 * dt)
            fwd_spd *= max(0.0, 1.0 - 0.9 * dt)
            max_s = self.car_max_speed if boosting else min(1410.0, self.car_max_speed)
            if abs(fwd_spd) > max_s:
                fwd_spd = math.copysign(max_s, fwd_spd)
            cvx = fwd_spd * fx - lat_spd * fy
            cvy = fwd_spd * fy + lat_spd * fx

            # Hop when ball is slightly above car and close
            if car["on_ground"] and dist < 340.0 and 120.0 < bz < 520.0:
                cvz = 520.0
                car["on_ground"] = False
            if not car["on_ground"]:
                cvz += self.gravity * dt

            cx += cvx * dt
            cy += cvy * dt
            cz += cvz * dt

            if cz <= 17.0:
                cz = 17.0
                cvz = 0.0
                car["on_ground"] = True
            if abs(cx) > self.half_x - 80.0:
                cx = math.copysign(self.half_x - 80.0, cx)
                cvx *= -0.3
            if abs(cy) > self.half_y - 80.0:
                cy = math.copysign(self.half_y - 80.0, cy)
                cvy *= -0.3

            car["pos"] = [cx, cy, cz]
            car["vel"] = [cvx, cvy, cvz]
            car["pitch"] = max(-0.4, min(0.4, cvz / 1200.0)) if not car["on_ground"] else 0.0
            spd = math.hypot(cvx, cvy)
            car["supersonic"] = spd >= 2100.0

            # Boost pad pickups
            for p_idx, (px, py, _pz) in enumerate(_PAD_COORDS):
                if self.pad_timers[p_idx] > 0.0:
                    continue
                if abs(px) > self.half_x or abs(py) > self.half_y:
                    continue
                if math.hypot(cx - px, cy - py) < 165.0 and cz < 120.0:
                    is_big = p_idx < 6
                    if car["boost"] < 99.9 or self.infinite_boost:
                        car["boost"] = 100.0 if is_big else min(100.0, car["boost"] + 12.0)
                        self.pad_timers[p_idx] = 10.0 if is_big else 4.0

            # Car-ball collision
            cdx, cdy, cdz = self.ball_pos[0] - cx, self.ball_pos[1] - cy, self.ball_pos[2] - cz
            cdist = math.sqrt(cdx * cdx + cdy * cdy + cdz * cdz)
            hit_r = self.ball_r + 78.0
            if cdist < hit_r and cdist > 1e-3:
                nx, ny, nz = cdx / cdist, cdy / cdist, cdz / cdist
                self.ball_pos[0] = cx + nx * hit_r
                self.ball_pos[1] = cy + ny * hit_r
                self.ball_pos[2] = max(floor_z, cz + nz * hit_r)
                hit_power = 950.0 + 0.65 * spd
                self.ball_vel[0] = cvx * 0.8 + nx * hit_power
                self.ball_vel[1] = cvy * 0.8 + ny * hit_power + (240.0 if car["team"] == 0 else -240.0)
                if self.mode == "snowday":
                    self.ball_vel[2] = min(140.0, abs(nz) * 140.0)
                elif self.mode == "hoops":
                    self.ball_vel[2] = max(560.0, abs(nz) * hit_power + 320.0)
                else:
                    self.ball_vel[2] = max(220.0, nz * hit_power + 180.0)

                if self.mode == "dropshot":
                    self.ball_charge = min(2, self.ball_charge + 1)
                elif self.mode == "heatseeker":
                    self.target_team = 1 if car["team"] == 0 else 0
                    self.heatseeker_speed = min(self.ball_max_speed, self.heatseeker_speed + 240.0)

        # Car-car supersonic demolitions (unless demo_mode == 2 disabled)
        if self.demo_mode != 2:
            for i in range(len(self.cars)):
                a = self.cars[i]
                if a["demoed"]:
                    continue
                for j in range(i + 1, len(self.cars)):
                    b = self.cars[j]
                    if b["demoed"] or a["team"] == b["team"]:
                        continue
                    d = math.hypot(a["pos"][0] - b["pos"][0], a["pos"][1] - b["pos"][1])
                    if d < 120.0:
                        if self.demo_mode == 1 or a["supersonic"]:
                            b["demoed"] = True
                            b["demo_timer"] = 3.0
                        elif b["supersonic"]:
                            a["demoed"] = True
                            a["demo_timer"] = 3.0

    def to_frame(self) -> dict[str, Any]:
        cars_out = []
        for c in self.cars:
            cp, sp = math.cos(c["pitch"]), math.sin(c["pitch"])
            cy, sy = math.cos(c["yaw"]), math.sin(c["yaw"])
            fwd = [round(cp * cy, 4), round(cp * sy, 4), round(sp, 4)]
            up = [round(-sp * cy, 4), round(-sp * sy, 4), round(cp, 4)]
            cars_out.append({
                "id": int(c["id"]),
                "team": int(c["team"]),
                "pos": [round(float(x), 2) for x in c["pos"]],
                "vel": [round(float(x), 2) for x in c["vel"]],
                "fwd": fwd,
                "up": up,
                "boost": round(float(c["boost"]), 2),
                "on_ground": bool(c["on_ground"]),
                "supersonic": bool(c["supersonic"]),
                "demoed": bool(c["demoed"]),
                "powerup": int(c["powerup"]),
                "powerup_active": bool(c["powerup_active"]),
            })

        frame: dict[str, Any] = {
            "t": round(float(self.t), 3),
            "mode": self.mode,
            "score": [int(self.score[0]), int(self.score[1])],
            "ball": {
                "pos": [round(float(x), 2) for x in self.ball_pos],
                "vel": [round(float(x), 2) for x in self.ball_vel],
                "charge": int(self.ball_charge),
                "target_team": int(self.target_team),
            },
            "cars": cars_out,
            "pads": [0 if t > 0.0 else 1 for t in self.pad_timers],
        }
        if self.tiles is not None:
            frame["tiles"] = list(self.tiles)
        return frame


class PreviewManager:
    """Manages a single live 20 Hz 3D preview arena streamed over SSE."""

    def __init__(self, default_meshes: str = ""):
        self.default_meshes = default_meshes
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._preview_id: str | None = None
        self._mode: str = "soccar"
        self._backend: str = "fallback"
        self._latest_frame: dict[str, Any] | None = None
        self._subscribers: set[queue.Queue[dict[str, Any]]] = set()

    def _try_create_cuda_sim(
        self, mode: str, team_size: int, n_blue: int | None,
        mutators: dict[str, Any] | None, meshes_path: str
    ) -> Sim | None:
        if not torch.cuda.is_available():
            return None
        if not _sim_dll_exists():
            return None
        if not meshes_path or not os.path.isdir(meshes_path):
            return None

        if mode == "custom":
            return None
        supports_mode = _sim_supports_mode()
        has_custom_mutators = not _is_default_mutators(mutators)
        if mode != "soccar" and not supports_mode:
            return None
        if has_custom_mutators and not supports_mode:
            return None

        n_cars = (2 * team_size) if n_blue is None else max(n_blue + 1, 2 * team_size)
        try:
            kwargs: dict[str, Any] = {
                "n_sims": 1,
                "n_cars": n_cars,
                "tick_skip": 6,  # 120 Hz / 6 = 20 Hz!
                "seed": int(time.time()) & 0xFFFF,
            }
            if n_blue is not None:
                kwargs["n_blue"] = n_blue
            if supports_mode:
                kwargs["mode"] = mode
                if has_custom_mutators:
                    sig = inspect.signature(Sim.__init__)
                    if "mutators" in sig.parameters:
                        norm = _normalize_mutators_for_sim(mutators)
                        base = Mutators.for_mode(mode)
                        for k, v in norm.items():
                            if hasattr(base, k):
                                setattr(base, k, v)
                        kwargs["mutators"] = base
            return Sim(meshes_path, **kwargs)
        except Exception:
            return None

    def start(
        self,
        mode: str = "soccar",
        team_size: int = 2,
        mutators: dict[str, Any] | None = None,
        meshes_path: str | None = None,
        n_blue: int | None = None,
    ) -> dict[str, Any]:
        mode_clean = str(mode or "soccar").lower()
        if mode_clean not in ALL_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {ALL_MODES}")
        team_size = max(1, min(4, int(team_size or 2)))
        meshes = str(meshes_path or self.default_meshes or "")

        self.stop()

        preview_id = uuid.uuid4().hex[:10]
        sim = self._try_create_cuda_sim(mode_clean, team_size, n_blue, mutators, meshes)
        backend = "cuda" if sim is not None else "fallback"
        fallback = None if sim is not None else _ProceduralArena(
            mode=mode_clean, team_size=team_size, n_blue=n_blue, mutators=mutators,
            seed=int(time.time_ns()) & 0xFFFFFF,
        )

        # Produce an immediate first frame so subscribers don't wait 50ms
        if sim is not None:
            st = sim.reset()
            first_frame = state_to_arena_frame(st, mode=mode_clean, score=(0, 0), t=0.0, arena_idx=0)
        else:
            assert fallback is not None
            first_frame = fallback.to_frame()

        stop_evt = threading.Event()
        with self._lock:
            self._stop_evt = stop_evt
            self._preview_id = preview_id
            self._mode = mode_clean
            self._backend = backend
            self._latest_frame = first_frame
            self._broadcast_locked(first_frame)

        def _loop() -> None:
            score = [0, 0]
            t_sim = 0.0
            dt = 0.05  # 20 Hz
            try:
                while not stop_evt.is_set():
                    t0 = time.monotonic()
                    if sim is not None:
                        ctl = _heuristic_controls_torch(sim.view(), sim.n_cars, sim.device, mode=mode_clean)
                        goal = sim.step(ctl)
                        g = int(goal[0].item())
                        if g == 1:
                            score[0] += 1
                        elif g == 2:
                            score[1] += 1
                        t_sim += dt
                        st = sim.export()
                        frame = state_to_arena_frame(st, mode=mode_clean, score=score, t=t_sim, arena_idx=0)
                    else:
                        assert fallback is not None
                        frame = fallback.step(dt)
                    with self._lock:
                        if stop_evt.is_set():
                            break
                        self._latest_frame = frame
                        self._broadcast_locked(frame)
                    elapsed = time.monotonic() - t0
                    sleep_s = max(0.002, dt - elapsed)
                    stop_evt.wait(sleep_s)
            finally:
                if sim is not None:
                    try:
                        sim.close()
                    except Exception:
                        pass

        thread = threading.Thread(target=_loop, name=f"preview-{preview_id}", daemon=True)
        with self._lock:
            self._thread = thread
        thread.start()

        return {
            "preview_id": preview_id,
            "mode": mode_clean,
            "backend": backend,
        }

    def stop(self) -> dict[str, Any]:
        with self._lock:
            evt = self._stop_evt
            thread = self._thread
            had = self._preview_id is not None
            self._thread = None
            self._preview_id = None
        evt.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        return {"ok": True, "stopped": had}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._preview_id is not None,
                "preview_id": self._preview_id,
                "mode": self._mode,
                "backend": self._backend,
            }

    def subscribe(self) -> tuple[queue.Queue[dict[str, Any]], dict[str, Any] | None]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=4)
        with self._lock:
            self._subscribers.add(q)
            latest = self._latest_frame
        return q, latest

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def _broadcast_locked(self, frame: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(frame)
            except queue.Full:
                pass


# --------------------------------------------------------------------------- Run Manager
def _sanitize_run_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", (name or "run").strip()).strip("-.")
    return slug[:64] or "run"


def _validate_run_id(run_id: str) -> str:
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id or run_id in (".", ".."):
        raise ValueError(f"Invalid run id: {run_id!r}")
    return run_id


class _ManagedRun:
    def __init__(self, run_id: str, name: str, run_dir: Path, config: dict[str, Any],
                 proc: subprocess.Popen[str]):
        self.id = run_id
        self.name = name
        self.run_dir = run_dir
        self.config = config
        self.mode = str(config.get("mode", "soccar"))
        self.proc = proc
        self.pid = proc.pid
        self.started_at = time.time()
        self.status = "running"
        self.logs: collections.deque[str] = collections.deque(maxlen=2000)
        self.parsed_metrics: list[dict[str, Any]] = []
        self.latest_metrics: dict[str, Any] | None = None
        self.lock = threading.Lock()
        self.subscribers: set[queue.Queue[dict[str, Any]]] = set()

    def publish(self, event_type: str, payload: Any) -> None:
        ev = {"type": event_type, "payload": payload}
        with self.lock:
            subs = list(self.subscribers)
        for q in subs:
            if q.full():
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
            try:
                q.put_nowait(ev)
            except queue.Full:
                pass


class RunManager:
    """Discovers existing runs on disk and manages live training subprocesses."""

    def __init__(
        self,
        runs_dir: str | os.PathLike[str] = "runs",
        default_meshes: str = "",
        train_script: str | os.PathLike[str] | None = None,
    ):
        self.runs_dir = Path(runs_dir).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.default_meshes = default_meshes
        self.train_script = Path(train_script) if train_script else (_REPO_ROOT / "examples" / "train.py")
        self._lock = threading.Lock()
        self._managed: dict[str, _ManagedRun] = {}
        self._supported_train_flags = self._detect_train_flags()

    def _detect_train_flags(self) -> set[str]:
        """Inspect train script for supported --flags so we never pass unrecognized options."""
        flags: set[str] = set()
        try:
            src = self.train_script.read_text(encoding="utf-8")
            for m in re.finditer(r'add_argument\(\s*["\'](--[a-zA-Z0-9_-]+)["\']', src):
                flags.add(m.group(1))
        except OSError:
            pass
        return flags

    def _run_dir_for(self, run_id: str) -> Path:
        rid = _validate_run_id(run_id)
        path = (self.runs_dir / rid).resolve()
        try:
            path.relative_to(self.runs_dir)
        except ValueError as e:
            raise ValueError(f"Run path escapes runs_dir: {run_id!r}") from e
        return path

    def _read_json_safe(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def _read_metrics_from_dir(self, run_dir: Path) -> list[dict[str, Any]]:
        metrics_jsonl = run_dir / "metrics.jsonl"
        if metrics_jsonl.is_file():
            out: list[dict[str, Any]] = []
            try:
                with open(metrics_jsonl, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            raw = json.loads(line)
                            if isinstance(raw, dict):
                                out.append(normalize_metrics_record(raw.get("step"), raw))
                        except json.JSONDecodeError:
                            continue
                if out:
                    return out
            except OSError:
                pass

        log_csv = run_dir / "log.csv"
        if log_csv.is_file():
            out = []
            try:
                with open(log_csv, "r", newline="", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        out.append(normalize_metrics_record(None, row))
                return out
            except OSError:
                pass
        return []

    def _summarize_dir_run(self, run_dir: Path) -> dict[str, Any]:
        run_id = run_dir.name
        cfg = self._read_json_safe(run_dir / "config.json") or {}
        st = self._read_json_safe(run_dir / "status.json") or {}
        history = self._read_metrics_from_dir(run_dir)
        latest = history[-1] if history else None
        started_at = st.get("started_at")
        if started_at is None:
            try:
                started_at = run_dir.stat().st_mtime
            except OSError:
                started_at = 0.0
        status = str(st.get("status") or ("completed" if history else "idle"))
        return {
            "id": run_id,
            "name": str(st.get("name") or cfg.get("name") or run_id),
            "status": status,
            "mode": str(st.get("mode") or cfg.get("mode") or "soccar"),
            "steps": int(latest["step"]) if latest else int(st.get("steps", 0) or 0),
            "sps": float(latest["sps"]) if latest else float(st.get("sps", 0.0) or 0.0),
            "started_at": float(started_at),
            "config": cfg,
            "latest_metrics": latest,
        }

    def list_runs(self) -> list[dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        # Discover existing runs on disk
        if self.runs_dir.is_dir():
            for child in sorted(self.runs_dir.iterdir()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                markers = (
                    child / "status.json",
                    child / "config.json",
                    child / "metrics.jsonl",
                    child / "log.csv",
                    child / "train.log",
                )
                has_marker = any(m.is_file() for m in markers) or any(child.glob("*.pt"))
                if has_marker:
                    results[child.name] = self._summarize_dir_run(child)

        # Overlay live managed runs
        with self._lock:
            managed_list = list(self._managed.values())
        for mr in managed_list:
            rc = mr.proc.poll()
            with mr.lock:
                if rc is not None and mr.status == "running":
                    mr.status = "completed" if rc == 0 else "failed"
                status = mr.status
                latest = mr.latest_metrics
            disk_metrics = self._read_metrics_from_dir(mr.run_dir)
            if disk_metrics:
                latest = disk_metrics[-1]
            results[mr.id] = {
                "id": mr.id,
                "name": mr.name,
                "status": status,
                "mode": mr.mode,
                "steps": int(latest["step"]) if latest else 0,
                "sps": float(latest["sps"]) if latest else 0.0,
                "started_at": mr.started_at,
                "config": mr.config,
                "latest_metrics": latest,
            }

        return sorted(results.values(), key=lambda r: r.get("started_at", 0.0), reverse=True)

    def _build_train_cmd(self, run_dir: Path, config: dict[str, Any], meshes_path: str) -> list[str]:
        script_kind, starter_preset = _resolve_script_kind(config)
        if script_kind == "starter_bot":
            script_path = _REPO_ROOT / "examples" / "starter_bot.py"
            flags: set[str] = set()
        else:
            script_path = self.train_script
            flags = self._supported_train_flags

        cmd = [sys.executable, "-u", str(script_path)]

        def add(flag: str, val: Any = None, is_bool: bool = False, *, always_emit: bool = False) -> None:
            if not always_emit and flags and flag not in flags:
                return
            if is_bool:
                if val:
                    cmd.append(flag)
            elif val is not None and str(val) != "":
                cmd.extend([flag, str(val)])

        if meshes_path:
            add("--meshes", meshes_path)
        add("--out", str(run_dir))
        add("--sims", config.get("sims", 2048))
        add("--modes", config.get("team_size", config.get("modes", 1)))
        add("--tick-skip", config.get("tick_skip"))
        add("--batch", config.get("batch_size", config.get("batch")))
        add("--minibatch", config.get("minibatch_size", config.get("minibatch")))

        if script_kind == "starter_bot":
            if starter_preset and starter_preset != "balanced":
                add("--preset", starter_preset, always_emit=True)
        else:
            add("--shared-layers", config.get("shared_layers"))
            add("--activation", config.get("activation"))
            add("--norm", config.get("norm"))
            add("--residual", config.get("residual"), is_bool=True)
            add("--attention-dim", config.get("attention_dim"))
            add("--attention-heads", config.get("attention_heads"))
            add("--optimizer", config.get("optimizer"))
            add("--muon-lr", config.get("muon_lr"))
            add("--target-entropy", config.get("target_entropy"))
            add("--mask-actions", config.get("mask_actions"), is_bool=True)
            add("--play-ahead", config.get("play_ahead"), is_bool=True)
            add("--ext-obs", config.get("ext_obs"), is_bool=True)
            add("--latency", config.get("latency"))
            add("--ema", config.get("ema"))
            add("--fp8", config.get("fp8"), is_bool=True)

        add("--iterations", config.get("iterations"))
        add("--save-every", config.get("save_every"))
        add("--seed", config.get("seed"))
        add("--starts", _format_starts(config.get("starts")))

        # Non-default mode & v3.1 flags (only emitted when explicitly set / non-default)
        mode_val = str(config.get("mode") or "soccar").strip().lower()
        if mode_val and mode_val != "soccar":
            add("--mode", mode_val, always_emit=True)

        arena_dir = str(config.get("arena") or config.get("custom_arena") or config.get("arena_path") or "").strip()
        if arena_dir:
            add("--arena", arena_dir, always_emit=True)

        match_length = _parse_positive_float(config.get("match_length"))
        if match_length is not None and match_length > 0.0:
            add("--match-length", _format_num(match_length), always_emit=True)

        if bool(config.get("mode_obs", False)):
            add("--mode-obs", True, is_bool=True, always_emit=True)

        bc_anchor = str(config.get("bc_anchor") or "").strip()
        if bc_anchor:
            add("--bc-anchor", bc_anchor, always_emit=True)
            bc_kl_coef = _parse_positive_float(config.get("bc_kl_coef"))
            if bc_kl_coef is not None and bc_kl_coef > 0.0:
                add("--bc-kl-coef", _format_num(bc_kl_coef), always_emit=True)

        reward_recipe = str(config.get("reward_recipe") or "").strip()
        if reward_recipe:
            add("--reward-recipe", reward_recipe, always_emit=True)

        state_recipe = str(config.get("state_recipe") or "").strip()
        if state_recipe:
            add("--state-recipe", state_recipe, always_emit=True)

        if script_kind != "starter_bot":
            add("--live-bridge", True, is_bool=True)
        return cmd

    def start_run(self, name: str | None = None, config: dict[str, Any] | None = None,
                  meshes_path: str | None = None) -> dict[str, Any]:
        cfg = dict(config or {})
        display_name = str(name or cfg.get("name") or f"{cfg.get('mode', 'soccar')}-run")
        base_id = _sanitize_run_id(display_name)
        run_id = base_id
        if (self.runs_dir / run_id).exists() or run_id in self._managed:
            run_id = f"{base_id}-{int(time.time()) % 100000}-{uuid.uuid4().hex[:4]}"

        run_dir = self._run_dir_for(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        meshes = str(meshes_path or cfg.get("meshes_path") or self.default_meshes or "")

        cfg_saved = dict(cfg)
        cfg_saved.setdefault("name", display_name)
        cfg_saved.setdefault("mode", "soccar")
        if meshes:
            cfg_saved["meshes_path"] = meshes
        (run_dir / "config.json").write_text(json.dumps(cfg_saved, indent=2), encoding="utf-8")

        started_at = time.time()
        status_doc = {
            "id": run_id,
            "name": display_name,
            "status": "running",
            "mode": str(cfg_saved.get("mode", "soccar")),
            "started_at": started_at,
            "updated_at": started_at,
        }
        (run_dir / "status.json").write_text(json.dumps(status_doc, indent=2), encoding="utf-8")

        cmd = self._build_train_cmd(run_dir, cfg_saved, meshes)
        env = os.environ.copy()
        env["ECLIPSE_LIVE_BRIDGE_DIR"] = str(run_dir)
        env["ECLIPSE_RUN_ID"] = run_id
        env["PYTHONUNBUFFERED"] = "1"

        popen_kwargs: dict[str, Any] = {
            "cwd": str(_REPO_ROOT),
            "env": env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        proc = subprocess.Popen(cmd, **popen_kwargs)
        mr = _ManagedRun(run_id, display_name, run_dir, cfg_saved, proc)
        mr.started_at = started_at
        with self._lock:
            self._managed[run_id] = mr

        def _reader() -> None:
            log_path = run_dir / "train.log"
            try:
                with open(log_path, "a", encoding="utf-8", buffering=1) as log_fp:
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        line = raw_line.rstrip("\r\n")
                        log_fp.write(line + "\n")
                        with mr.lock:
                            mr.logs.append(line)
                        mr.publish("log", {"line": line, "ts": time.time()})

                        m = _TRAIN_LINE_RE.search(line)
                        if m:
                            info = {
                                "iteration": int(m.group("it")),
                                "step": int(m.group("steps").replace(",", "")),
                                "sps": float(m.group("sps").replace(",", "")),
                                "reward": float(m.group("reward")),
                                "entropy": float(m.group("entropy")),
                                "value_loss": float(m.group("value_loss")),
                                "clip_frac": float(m.group("clip_frac")),
                            }
                            if m.group("collect_s"):
                                info["collect_s"] = float(m.group("collect_s"))
                            if m.group("update_s"):
                                info["update_s"] = float(m.group("update_s"))
                            rec = normalize_metrics_record(info["step"], info)
                            with mr.lock:
                                mr.parsed_metrics.append(rec)
                                mr.latest_metrics = rec
                            mr.publish("metrics", rec)
            except Exception:
                pass
            finally:
                rc = proc.wait()
                with mr.lock:
                    if mr.status == "running":
                        mr.status = "completed" if rc == 0 else "failed"
                    final_status = mr.status
                status_doc["status"] = final_status
                status_doc["returncode"] = rc
                status_doc["updated_at"] = time.time()
                try:
                    (run_dir / "status.json").write_text(json.dumps(status_doc, indent=2), encoding="utf-8")
                except OSError:
                    pass
                mr.publish("status", {"id": run_id, "status": final_status, "returncode": rc})

        threading.Thread(target=_reader, name=f"run-reader-{run_id}", daemon=True).start()
        return {"id": run_id, "status": "running", "pid": proc.pid}

    def stop_run(self, run_id: str) -> dict[str, Any]:
        rid = _validate_run_id(run_id)
        with self._lock:
            mr = self._managed.get(rid)
        if mr is None:
            run_dir = self._run_dir_for(rid)
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Run {rid!r} not found")
            st_path = run_dir / "status.json"
            doc = self._read_json_safe(st_path) or {"id": rid}
            doc["status"] = "stopped"
            doc["updated_at"] = time.time()
            st_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
            return {"id": rid, "status": "stopped"}

        with mr.lock:
            mr.status = "stopped"
        if mr.proc.poll() is None:
            try:
                mr.proc.terminate()
                mr.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                mr.proc.kill()
                try:
                    mr.proc.wait(timeout=2.0)
                except Exception:
                    pass
            except Exception:
                pass

        st_path = mr.run_dir / "status.json"
        doc = self._read_json_safe(st_path) or {"id": rid, "name": mr.name}
        doc["status"] = "stopped"
        doc["updated_at"] = time.time()
        try:
            st_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        except OSError:
            pass
        mr.publish("status", {"id": rid, "status": "stopped"})
        return {"id": rid, "status": "stopped"}

    def tune_run(self, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        applied = LiveBridge.write_tune(run_dir, payload or {})
        with self._lock:
            mr = self._managed.get(run_id)
        if mr is not None:
            mr.publish("status", {"id": run_id, "tuned": applied})
        return {"ok": True, "applied": applied}

    def get_metrics(self, run_id: str) -> list[dict[str, Any]]:
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        disk = self._read_metrics_from_dir(run_dir)
        if disk:
            return disk
        with self._lock:
            mr = self._managed.get(run_id)
        if mr is not None:
            with mr.lock:
                return list(mr.parsed_metrics)
        return []

    def get_logs(self, run_id: str, limit: int = 500) -> list[str]:
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        with self._lock:
            mr = self._managed.get(run_id)
        if mr is not None:
            with mr.lock:
                if mr.logs:
                    return list(mr.logs)[-limit:]
        log_path = run_dir / "train.log"
        if log_path.is_file():
            try:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                return lines[-limit:]
            except OSError:
                return []
        return []

    def get_league(self, run_id: str) -> dict[str, Any]:
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        data = self._read_json_safe(run_dir / "league.json")
        if data is None:
            return {"elo_history": [], "matchups": [], "checkpoints": []}
        return {
            "elo_history": data.get("elo_history", []),
            "matchups": data.get("matchups", []),
            "checkpoints": data.get("checkpoints", []),
            **{k: v for k, v in data.items() if k not in ("elo_history", "matchups", "checkpoints")},
        }

    def get_checkpoints(self, run_id: str) -> list[dict[str, Any]]:
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")

        league = self.get_league(run_id)
        elo_by_name: dict[str, float] = {}
        eval_by_name: dict[str, dict[str, Any]] = {}
        for entry in league.get("checkpoints", []):
            if isinstance(entry, dict) and entry.get("name"):
                nm = str(entry["name"])
                if entry.get("elo") is not None:
                    elo_by_name[nm] = float(entry["elo"])
                if isinstance(entry.get("eval"), dict):
                    eval_by_name[nm] = entry["eval"]

        pts: list[Path] = []
        for pattern in ("*.pt", "checkpoints/*.pt"):
            pts.extend(run_dir.glob(pattern))

        seen: set[Path] = set()
        out: list[dict[str, Any]] = []
        for p in pts:
            rp = p.resolve()
            if rp in seen or not rp.is_file():
                continue
            seen.add(rp)
            st = rp.stat()
            m = _CKPT_STEP_RE.search(rp.stem)
            step = int(m.group(1)) if m else 0
            out.append({
                "name": rp.name,
                "path": str(rp),
                "step": step,
                "size_mb": round(st.st_size / (1024.0 * 1024.0), 3),
                "mtime": float(st.st_mtime),
                "elo": elo_by_name.get(rp.name),
                "eval": eval_by_name.get(rp.name),
            })

        out.sort(key=lambda c: (c["step"], c["mtime"]))
        return out

    def export_rlbot_zip(self, run_id: str, checkpoint: str, bot_name: str | None = None) -> tuple[str, bytes]:
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        if not checkpoint:
            raise ValueError("Missing 'checkpoint' field")

        # Resolve checkpoint safely within run_dir
        ckpt_candidate = Path(checkpoint)
        if not ckpt_candidate.is_absolute():
            ckpt_path = (run_dir / ckpt_candidate).resolve()
        else:
            ckpt_path = ckpt_candidate.resolve()
        try:
            ckpt_path.relative_to(run_dir)
        except ValueError as e:
            # Also allow matching by exact filename in run_dir/checkpoints
            alt = (run_dir / "checkpoints" / ckpt_candidate.name).resolve()
            if alt.is_file() and alt.parent.parent == run_dir:
                ckpt_path = alt
            else:
                raise ValueError("Checkpoint path must reside inside the run directory") from e

        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        name = bot_name or f"EclipseRL-{run_id}-{ckpt_path.stem}"
        with tempfile.TemporaryDirectory(prefix="eclipserl_export_") as tmp:
            out_folder = os.path.join(tmp, "bot")
            export_rlbot(str(ckpt_path), out_folder, name=name)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for root, _dirs, files in os.walk(out_folder):
                    for fn in sorted(files):
                        full = os.path.join(root, fn)
                        arc = os.path.relpath(full, out_folder)
                        zf.write(full, arcname=arc)
            zip_name = f"{_sanitize_run_id(run_id)}_{_sanitize_run_id(ckpt_path.stem)}_rlbot.zip"
            return zip_name, buf.getvalue()

    def get_run_arena_frame(self, run_id: str) -> dict[str, Any] | None:
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        return self._read_json_safe(run_dir / "arena_latest.json")

    def get_run_live3d_frame(self, run_id: str) -> dict[str, Any] | None:
        """Return the latest live 3D frame (``live_frame.json`` with ``arena_latest.json`` fallback)."""
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        frame = read_live_frame(run_dir)
        if frame is not None:
            return frame
        return self._read_json_safe(run_dir / "arena_latest.json")

    def get_run_status(self, run_id: str) -> str | None:
        """Return the current status string for ``run_id`` (``running``/``stopped``/``completed``/etc.)."""
        rid = _validate_run_id(run_id)
        with self._lock:
            mr = self._managed.get(rid)
        if mr is not None:
            rc = mr.proc.poll()
            with mr.lock:
                if rc is not None and mr.status == "running":
                    mr.status = "completed" if rc == 0 else "failed"
                return mr.status
        run_dir = self._run_dir_for(rid)
        if not run_dir.is_dir():
            return None
        st = self._read_json_safe(run_dir / "status.json")
        if st and st.get("status"):
            return str(st["status"])
        return None

    def subscribe_run(self, run_id: str) -> tuple[queue.Queue[dict[str, Any]] | None, Path]:
        run_dir = self._run_dir_for(run_id)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Run {run_id!r} not found")
        with self._lock:
            mr = self._managed.get(run_id)
        if mr is None:
            return None, run_dir
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        with mr.lock:
            mr.subscribers.add(q)
        return q, run_dir

    def unsubscribe_run(self, run_id: str, q: queue.Queue[dict[str, Any]] | None) -> None:
        if q is None:
            return
        with self._lock:
            mr = self._managed.get(run_id)
        if mr is not None:
            with mr.lock:
                mr.subscribers.discard(q)

    def shutdown(self) -> None:
        with self._lock:
            ids = list(self._managed.keys())
        for rid in ids:
            try:
                self.stop_run(rid)
            except Exception:
                pass


# --------------------------------------------------------------------------- Benchmark Manager
class BenchmarkManager:
    """Runs background GPU / simulator benchmarks and exposes status + structured results."""

    def __init__(self, default_meshes: str = ""):
        self.default_meshes = default_meshes
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "id": None,
            "status": "idle",
            "started_at": None,
            "finished_at": None,
            "progress": 0.0,
            "results": [],
            "output": [],
            "error": None,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "results": list(self._state["results"]),
                "output": list(self._state["output"]),
            }

    def start(self, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
        cfg = cfg or {}
        with self._lock:
            if self._state["status"] == "running":
                return self.status()
            bench_id = uuid.uuid4().hex[:8]
            self._state = {
                "id": bench_id,
                "status": "running",
                "started_at": time.time(),
                "finished_at": None,
                "progress": 0.05,
                "results": [],
                "output": [],
                "error": None,
            }

        meshes = str(cfg.get("meshes_path") or self.default_meshes or "")
        only = cfg.get("only")  # "sim" | "ppo" | None
        quick = bool(cfg.get("quick", True))

        def _worker() -> None:
            try:
                use_sim_bench = (
                    torch.cuda.is_available()
                    and _sim_dll_exists()
                    and bool(meshes)
                    and os.path.isdir(meshes)
                    and (_REPO_ROOT / "tools" / "benchmark.py").is_file()
                    and not cfg.get("force_micro", False)
                )
                if use_sim_bench:
                    self._run_tools_benchmark(meshes, only, quick)
                else:
                    self._run_pytorch_microbench()
                with self._lock:
                    self._state["status"] = "completed"
                    self._state["progress"] = 1.0
                    self._state["finished_at"] = time.time()
            except Exception as exc:
                with self._lock:
                    self._state["status"] = "failed"
                    self._state["error"] = str(exc)
                    self._state["finished_at"] = time.time()

        threading.Thread(target=_worker, name=f"bench-{bench_id}", daemon=True).start()
        return self.status()

    def _run_tools_benchmark(self, meshes: str, only: str | None, quick: bool) -> None:
        cmd = [sys.executable, "-u", str(_REPO_ROOT / "tools" / "benchmark.py"), "--meshes", meshes]
        if only in ("sim", "ppo"):
            cmd += ["--only", only]
        elif quick:
            cmd += ["--only", "sim"]
        if quick:
            cmd += ["--sims", "4096", "--modes", "1", "--seconds", "1.0"]

        kwargs: dict[str, Any] = {
            "cwd": str(_REPO_ROOT),
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(cmd, **kwargs)
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            with self._lock:
                self._state["output"].append(line)
                # Parse markdown table rows like: | 1v1 | 4,096 | 12.34M | 3.09M | 102,833 |
                if line.startswith("|") and not line.startswith("| Mode") and not line.startswith("|---"):
                    cols = [c.strip() for c in line.strip("|").split("|")]
                    if len(cols) >= 5:
                        def _parse_rate(s: str) -> float | None:
                            s2 = s.replace(",", "").strip()
                            mult = 1.0
                            if s2.endswith("M"):
                                mult, s2 = 1e6, s2[:-1]
                            elif s2.endswith("k"):
                                mult, s2 = 1e3, s2[:-1]
                            try:
                                return float(s2) * mult
                            except ValueError:
                                return None

                        def _parse_ms(s: str) -> float | None:
                            m_ms = re.search(r"([\d.]+)\s*ms", s)
                            return float(m_ms.group(1)) if m_ms else None

                        gpu_now = get_gpu_stats()
                        row: dict[str, Any] = {
                            "label": f"{cols[0]} ({cols[1]})",
                            "mode": cols[0],
                            "scale": cols[1],
                            "primary": cols[2],
                            "secondary": cols[3],
                            "extra": cols[4],
                            "vram_mb": gpu_now.get("vram_used_mb", 0),
                            "device": gpu_now.get("name", ""),
                        }
                        if _parse_ms(cols[3]) is not None:
                            # PPO table: | Mode | Agents | SPS | Rollout ms | Update ms |
                            row["sps"] = _parse_rate(cols[2])
                            row["rollout_ms"] = _parse_ms(cols[3])
                            row["update_ms"] = _parse_ms(cols[4])
                            row["notes"] = f"PPO ({cols[1]} agents)"
                        else:
                            # Sim table: | Mode | Arenas | Arena ticks/s | Agent steps/s | x real time |
                            row["sps"] = _parse_rate(cols[3])
                            row["notes"] = f"{cols[2]} ticks/s ({cols[4]}x RT)"
                        self._state["results"].append(row)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"tools/benchmark.py exited with code {rc}")

    def _run_pytorch_microbench(self) -> None:
        """Real PyTorch forward/backward policy throughput benchmark (works on CUDA or CPU)."""
        from ..ppo import ActorCritic

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        with self._lock:
            self._state["output"].append(f"Quick policy throughput benchmark on {dev_name} (PyTorch {torch.__version__})")

        configs = [
            ("MLP 256x3 (ReLU)", {"hidden": (256, 256, 256), "activation": "relu", "norm": "none"}),
            ("Res-SwiGLU 256x3 (RMSNorm)", {"hidden": (256, 256, 256), "activation": "swiglu", "norm": "rmsnorm", "residual": True}),
            ("EntityAttention D=64", {"hidden": (256, 256), "activation": "silu", "norm": "rmsnorm", "attention_dim": 64}),
        ]
        batch = 4096 if device.type == "cuda" else 512
        obs = torch.randn(batch, 165, device=device)

        for idx, (label, kw) in enumerate(configs):
            net = ActorCritic(165, 90, **kw).to(device).eval()
            with torch.no_grad():
                for _ in range(3):
                    net.logits_and_value(obs)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                iters = 20 if device.type == "cuda" else 8
                for _ in range(iters):
                    net.logits_and_value(obs)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = max(time.perf_counter() - t0, 1e-6)
            sps = (batch * iters) / dt
            ms = (dt / iters) * 1000.0
            n_params = sum(p.numel() for p in net.parameters())
            gpu_now = get_gpu_stats()
            row = {
                "label": label,
                "mode": "1v1-3v3",
                "scale": f"{batch:,} batch",
                "primary": f"{sps / 1e6:.2f}M inf/s" if sps >= 1e6 else f"{sps / 1e3:.0f}k inf/s",
                "secondary": f"{ms:.2f} ms",
                "extra": f"{n_params:,} params",
                "sps": round(sps, 1),
                "sim_ms": round(ms, 3),
                "vram_mb": gpu_now.get("vram_used_mb", 0),
                "device": dev_name,
                "notes": f"{n_params:,} params ({batch:,} batch)",
            }
            with self._lock:
                self._state["results"].append(row)
                self._state["output"].append(f"{label}: {row['primary']} ({row['secondary']}, {row['extra']})")
                self._state["progress"] = round((idx + 1) / len(configs), 2)
