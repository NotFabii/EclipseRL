"""Low-overhead file bridge between a training process and the EclipseRL Control Panel.

Designed for <0.1 ms overhead per training iteration:
- Appends metrics to ``<run_dir>/metrics.jsonl`` using a persistent buffered file handle.
- Rate-limits ``<run_dir>/arena_latest.json`` and ``<run_dir>/live_frame.json`` atomic snapshots
  (default 20 Hz) via ``time.monotonic()`` so GPU->CPU transfers and disk writes are skipped
  on iterations between frames.
- Polls ``<run_dir>/live_tune.json`` via a single ``os.stat().st_mtime_ns`` check and only parses JSON
  when the file actually changed.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any


def _sanitize_number(val: Any) -> Any:
    """Convert tensors/numpy scalars to clean JSON-safe Python numbers (no NaN/Inf)."""
    if hasattr(val, "item") and callable(val.item):
        try:
            val = val.item()
        except Exception:
            pass
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return val
    if isinstance(val, dict):
        return {str(k): _sanitize_number(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_number(v) for v in val]
    return val


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
    *,
    ignore_lock_error: bool = False,
    max_retries: int = 8,
    retry_delay: float = 0.002,
) -> bool:
    """Atomically write JSON to ``path`` using a sibling temp file and ``os.replace``.

    Retries briefly on Windows ``PermissionError`` when a concurrent reader (e.g. SSE poller)
    briefly holds the target file open. Returns ``True`` if written, ``False`` if skipped
    due to a lock/OS error when ``ignore_lock_error=True``.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        if ignore_lock_error:
            return False
        raise
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    data = json.dumps(_sanitize_number(payload), separators=(",", ":"), ensure_ascii=False)
    attempts = max(1, int(max_retries))
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
        for attempt in range(attempts):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                if attempt == attempts - 1:
                    if ignore_lock_error:
                        return False
                    raise
                if retry_delay > 0:
                    time.sleep(retry_delay * (attempt + 1))
            except OSError:
                if ignore_lock_error:
                    return False
                raise
        return False
    except OSError:
        if ignore_lock_error:
            return False
        raise
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def read_live_frame(run_dir: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Safely read ``<run_dir>/live_frame.json``.

    Returns the parsed frame dict, or ``None`` if the file does not exist yet or is
    temporarily locked / unreadable. Never raises on concurrent access.
    """
    path = Path(run_dir) / "live_frame.json"
    if not path.is_file():
        return None
    for attempt in range(3):
        try:
            raw = path.read_text(encoding="utf-8")
            if not raw.strip():
                return None
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except PermissionError:
            if attempt < 2:
                time.sleep(0.001)
            continue
        except (OSError, json.JSONDecodeError, ValueError):
            return None
    return None


def normalize_metrics_record(step: int | None, info: dict[str, Any]) -> dict[str, Any]:
    """Normalize a PPO ``train_iteration()`` dict or log row into the UI metrics schema."""
    def _f(key: str, default: float = 0.0, alt: str | None = None, scale: float = 1.0) -> float:
        raw = info.get(key)
        if raw is None and alt is not None:
            raw = info.get(alt)
        if raw is None or raw == "":
            return default
        try:
            v = float(raw) * scale
            return 0.0 if (math.isnan(v) or math.isinf(v)) else v
        except (TypeError, ValueError):
            return default

    resolved_step = step
    if resolved_step is None:
        raw_step = info.get("step", info.get("steps", info.get("iteration", 0)))
        try:
            resolved_step = int(float(raw_step))
        except (TypeError, ValueError):
            resolved_step = 0

    rollout_ms = _f("rollout_ms")
    if "rollout_ms" not in info and "collect_s" in info:
        rollout_ms = _f("collect_s", scale=1000.0)
    update_ms = _f("update_ms")
    if "update_ms" not in info and "update_s" in info:
        update_ms = _f("update_s", scale=1000.0)

    reward_parts: dict[str, float] = {}
    if isinstance(info.get("reward_parts"), dict):
        for k, v in info["reward_parts"].items():
            try:
                fv = float(v)
                if not (math.isnan(fv) or math.isinf(fv)):
                    reward_parts[str(k)] = fv
            except (TypeError, ValueError):
                pass
    for k, v in info.items():
        if isinstance(k, str) and (k.startswith("reward_share/") or k.startswith("reward/")):
            part_name = k.split("/", 1)[1]
            try:
                fv = float(v)
                if not (math.isnan(fv) or math.isinf(fv)):
                    reward_parts[part_name] = fv
            except (TypeError, ValueError):
                pass

    rec: dict[str, Any] = {
        "step": int(resolved_step),
        "sps": _f("sps"),
        "rollout_ms": round(rollout_ms, 3),
        "update_ms": round(update_ms, 3),
        "reward": _f("reward"),
        "entropy": _f("entropy"),
        "kl": _f("kl", alt="approx_kl"),
        "ev": _f("ev", alt="explained_variance"),
        "grad_norm": _f("grad_norm"),
        "policy_loss": _f("policy_loss"),
        "value_loss": _f("value_loss"),
        "reward_parts": reward_parts,
    }
    if "clip_frac" in info:
        rec["clip_frac"] = _f("clip_frac")
    if "iteration" in info:
        try:
            rec["iteration"] = int(float(info["iteration"]))
        except (TypeError, ValueError):
            pass
    if "lr" in info:
        rec["lr"] = _f("lr")
    if "critic_lr" in info:
        rec["critic_lr"] = _f("critic_lr")
    if "ent_coef" in info:
        rec["ent_coef"] = _f("ent_coef")
    for v32_key in (
        "signal_share_pct",
        "grad_snr",
        "b_crit",
        "b_simple",
        "weight_norm",
        "dormant_frac",
        "dormant_neurons_pct",
    ):
        if v32_key in info and info[v32_key] is not None and info[v32_key] != "":
            rec[v32_key] = _f(v32_key)
    if "b_crit" not in rec and "b_simple" in rec:
        rec["b_crit"] = rec["b_simple"]
    if "curriculum_stage" in info and info["curriculum_stage"] is not None:
        try:
            rec["curriculum_stage"] = int(info["curriculum_stage"])
        except (TypeError, ValueError):
            pass
    for ev_key in ("tuner_events", "auto_tuner_events"):
        ev = info.get(ev_key)
        if isinstance(ev, list):
            rec["tuner_events"] = _sanitize_number(ev[-20:])
            break
    return rec


def state_to_arena_frame(
    state: Any,
    mode: str = "soccar",
    score: tuple[int, int] | list[int] = (0, 0),
    t: float = 0.0,
    arena_idx: int = 0,
) -> dict[str, Any]:
    """Convert an EclipseRL ``State`` (GPU or CPU tensors) into an ``ArenaFrame`` dict.

    Only slices index ``arena_idx`` before copying to CPU, keeping transfer overhead tiny.
    """
    bpos = state.ball_pos[arena_idx].detach().float().cpu().tolist()
    bvel = state.ball_vel[arena_idx].detach().float().cpu().tolist()

    ball_charge = 0
    if hasattr(state, "ball_charge") and state.ball_charge is not None:
        ball_charge = int(state.ball_charge[arena_idx].item())
    target_team = 0
    if hasattr(state, "target_team") and state.target_team is not None:
        target_team = int(state.target_team[arena_idx].item())
    elif hasattr(state, "ball_target_team") and state.ball_target_team is not None:
        target_team = int(state.ball_target_team[arena_idx].item())

    cpos = state.car_pos[arena_idx].detach().float().cpu().tolist()
    cvel = state.car_vel[arena_idx].detach().float().cpu().tolist()
    cfwd = state.car_forward[arena_idx].detach().float().cpu().tolist()
    cup = state.car_up[arena_idx].detach().float().cpu().tolist()
    boost = state.boost[arena_idx].detach().float().cpu().tolist()
    on_ground = state.on_ground[arena_idx].detach().float().cpu().tolist()
    is_demoed = state.is_demoed[arena_idx].detach().float().cpu().tolist()
    team = state.team[arena_idx].detach().float().cpu().tolist()
    supersonic = state.supersonic[arena_idx].detach().float().cpu().tolist()

    powerups = None
    if hasattr(state, "powerup") and state.powerup is not None:
        powerups = state.powerup[arena_idx].detach().cpu().tolist()
    powerup_active = None
    if hasattr(state, "powerup_active") and state.powerup_active is not None:
        powerup_active = state.powerup_active[arena_idx].detach().cpu().tolist()

    n_cars = len(boost)
    cars = []
    for i in range(n_cars):
        cars.append({
            "id": i,
            "team": int(round(team[i])),
            "pos": [round(float(x), 2) for x in cpos[i]],
            "vel": [round(float(x), 2) for x in cvel[i]],
            "fwd": [round(float(x), 4) for x in cfwd[i]],
            "up": [round(float(x), 4) for x in cup[i]],
            "boost": round(float(boost[i]), 2),
            "on_ground": bool(on_ground[i] > 0.5),
            "supersonic": bool(supersonic[i] > 0.5),
            "demoed": bool(is_demoed[i] > 0.5),
            "powerup": int(powerups[i]) if powerups is not None else 0,
            "powerup_active": bool(powerup_active[i] > 0.5) if powerup_active is not None else False,
        })

    pads_raw = state.pads[arena_idx].detach().float().cpu().tolist()
    pads = [1 if p > 0.5 else 0 for p in pads_raw]

    frame: dict[str, Any] = {
        "t": round(float(t), 3),
        "mode": str(mode),
        "score": [int(score[0]), int(score[1])],
        "blue_score": int(score[0]),
        "orange_score": int(score[1]),
        "ball_pos": [round(float(x), 2) for x in bpos],
        "ball_vel": [round(float(x), 2) for x in bvel],
        "ball": {
            "pos": [round(float(x), 2) for x in bpos],
            "vel": [round(float(x), 2) for x in bvel],
            "charge": ball_charge,
            "target_team": target_team,
        },
        "cars": cars,
        "pads": pads,
    }
    if hasattr(state, "time_remaining") and state.time_remaining is not None:
        try:
            frame["time_remaining"] = round(float(state.time_remaining[arena_idx].item()), 2)
        except Exception:
            pass
    if hasattr(state, "is_overtime") and state.is_overtime is not None:
        try:
            frame["is_overtime"] = bool(state.is_overtime[arena_idx].item() > 0.5)
        except Exception:
            pass
    if hasattr(state, "tiles") and state.tiles is not None:
        tiles_raw = state.tiles[arena_idx].detach().cpu().tolist()
        tiles_int = [int(x) for x in tiles_raw]
        frame["tiles"] = tiles_int
        frame["dropshot_tiles"] = tiles_int
    return frame


class LiveBridge:
    """Fast, lock-free file bridge used inside training loops."""

    def __init__(self, run_dir: str | os.PathLike[str], arena_hz: float = 20.0, frame_hz: float | None = None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.arena_path = self.run_dir / "arena_latest.json"
        self.live_frame_path = self.run_dir / "live_frame.json"
        self.tune_path = self.run_dir / "live_tune.json"
        self.status_path = self.run_dir / "status.json"

        self._arena_interval = 1.0 / max(float(arena_hz), 1e-3)
        self._frame_interval = 1.0 / max(float(arena_hz if frame_hz is None else frame_hz), 1e-3)
        self._last_arena_t = 0.0
        self._last_frame_t: float | None = None
        self._start_mono = time.monotonic()
        self._last_tune_sig: tuple[int, int] | None = None
        self._metrics_fp = open(self.metrics_path, "a", encoding="utf-8", buffering=1)

    @staticmethod
    def write_tune(run_dir: str | os.PathLike[str], payload: dict[str, Any]) -> dict[str, Any]:
        """Atomically write ``live_tune.json`` in ``run_dir`` (called by the UI backend)."""
        target = Path(run_dir) / "live_tune.json"
        existing: dict[str, Any] = {}
        if target.exists():
            try:
                existing = json.loads(target.read_text(encoding="utf-8"))
            except Exception:
                existing = {}

        applied: dict[str, Any] = {}
        for key in ("lr", "ent_coef", "target_entropy"):
            if key in payload and payload[key] is not None:
                applied[key] = float(payload[key])
        if "reward_weights" in payload and isinstance(payload["reward_weights"], dict):
            rw = {str(k): float(v) for k, v in payload["reward_weights"].items() if v is not None}
            applied["reward_weights"] = rw

        # Also preserve any additional scalar keys if explicitly sent
        for key, val in payload.items():
            if key not in applied and key not in ("_seq", "_updated_at") and val is not None:
                if isinstance(val, (int, float, bool, str)):
                    applied[key] = val

        merged = dict(existing)
        if "reward_weights" in applied and isinstance(merged.get("reward_weights"), dict):
            rw_merged = dict(merged["reward_weights"])
            rw_merged.update(applied["reward_weights"])
            merged.update(applied)
            merged["reward_weights"] = rw_merged
        else:
            merged.update(applied)
        merged["_seq"] = int(existing.get("_seq", 0)) + 1
        merged["_updated_at"] = time.time()

        _atomic_write_json(target, merged)
        return applied

    def emit_metrics(self, step: int | None, info: dict[str, Any]) -> dict[str, Any]:
        """Append one normalized metrics record to ``metrics.jsonl`` (<0.1 ms)."""
        rec = normalize_metrics_record(step, info)
        line = json.dumps(rec, separators=(",", ":"), ensure_ascii=False)
        self._metrics_fp.write(line + "\n")
        return rec

    def should_emit_arena(self) -> bool:
        """Fast monotonic clock check to avoid unnecessary GPU->CPU copies."""
        return (time.monotonic() - self._last_arena_t) >= self._arena_interval

    def should_publish_frame(self) -> bool:
        """Fast monotonic clock check before building a live 3D frame snapshot."""
        if self._last_frame_t is None:
            return True
        return (time.monotonic() - self._last_frame_t) >= self._frame_interval

    def publish_frame(self, frame_dict: dict[str, Any], force: bool = False) -> bool:
        """Non-blocking, rate-limited atomic write of arena-0 3D snapshot to ``live_frame.json``.

        Throttled to ``frame_hz`` (default 20 Hz). Silently skips on Windows file-lock
        contention so the training loop never stalls or crashes.
        Returns ``True`` if a frame was written, ``False`` if throttled or skipped.
        """
        now = time.monotonic()
        if not force and self._last_frame_t is not None and (now - self._last_frame_t) < self._frame_interval:
            return False
        self._last_frame_t = now
        if not isinstance(frame_dict, dict):
            return False
        payload = dict(frame_dict)
        if "ts" not in payload or payload["ts"] is None:
            payload["ts"] = time.time()
        return _atomic_write_json(
            self.live_frame_path,
            payload,
            ignore_lock_error=True,
            max_retries=2,
            retry_delay=0.0005,
        )

    @staticmethod
    def read_live_frame(run_dir: str | os.PathLike[str]) -> dict[str, Any] | None:
        """Safely read the latest ``live_frame.json`` snapshot from ``run_dir``."""
        return read_live_frame(run_dir)

    def emit_arena(self, frame: dict[str, Any], force: bool = False) -> bool:
        """Rate-limited atomic write of an ``ArenaFrame`` snapshot."""
        now = time.monotonic()
        if not force and (now - self._last_arena_t) < self._arena_interval:
            return False
        self._last_arena_t = now
        _atomic_write_json(self.arena_path, frame, ignore_lock_error=True, max_retries=2, retry_delay=0.0005)
        return True

    def emit_arena_from_state(
        self,
        state: Any,
        mode: str = "soccar",
        score: tuple[int, int] | list[int] = (0, 0),
        t: float | None = None,
        arena_idx: int = 0,
        force: bool = False,
        step: int | None = None,
    ) -> bool:
        """Convert a Sim ``State`` to an ``ArenaFrame`` only when the rate limit allows."""
        now = time.monotonic()
        if not force and (now - self._last_arena_t) < self._arena_interval:
            return False
        self._last_arena_t = now
        elapsed = (now - self._start_mono) if t is None else float(t)
        frame = state_to_arena_frame(state, mode=mode, score=score, t=elapsed, arena_idx=arena_idx)
        if step is not None:
            frame["step"] = int(step)
        frame["ts"] = time.time()
        _atomic_write_json(self.arena_path, frame, ignore_lock_error=True, max_retries=2, retry_delay=0.0005)
        return True

    def poll_tune(self) -> dict[str, Any] | None:
        """Return updated tune parameters if ``live_tune.json`` changed since the last poll."""
        try:
            st = os.stat(self.tune_path)
        except FileNotFoundError:
            return None
        except OSError:
            return None
        sig = (st.st_mtime_ns, st.st_size)
        if sig == self._last_tune_sig:
            return None
        try:
            with open(self.tune_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None
        self._last_tune_sig = sig
        if not isinstance(data, dict):
            return None
        return {k: v for k, v in data.items() if not str(k).startswith("_")}

    def apply_tune(self, ppo: Any = None, reward_fn: Any = None) -> dict[str, Any] | None:
        """Poll ``live_tune.json`` and apply updates directly to a PPO learner / reward fn."""
        tune = self.poll_tune()
        if not tune:
            return None
        if ppo is not None:
            cfg = getattr(ppo, "cfg", None)
            if "lr" in tune and tune["lr"] is not None:
                new_lr = float(tune["lr"])
                if cfg is not None and hasattr(cfg, "lr"):
                    cfg.lr = new_lr
                opt = getattr(ppo, "opt", None)
                if opt is not None and hasattr(opt, "param_groups"):
                    for g in opt.param_groups:
                        if g.get("is_muon"):
                            continue
                        lr_val = g.get("lr")
                        if hasattr(lr_val, "fill_"):
                            lr_val.fill_(new_lr)
                        else:
                            g["lr"] = new_lr
                lr_tensor = getattr(ppo, "_lr", None)
                if lr_tensor is not None and hasattr(lr_tensor, "fill_"):
                    lr_tensor.fill_(new_lr)
            if "ent_coef" in tune and tune["ent_coef"] is not None and cfg is not None:
                cfg.ent_coef = float(tune["ent_coef"])
            if "target_entropy" in tune and cfg is not None:
                cfg.target_entropy = None if tune["target_entropy"] is None else float(tune["target_entropy"])

        if reward_fn is not None and isinstance(tune.get("reward_weights"), dict):
            rw = tune["reward_weights"]
            weights_obj = getattr(reward_fn, "weights", None)
            for k, v in rw.items():
                fv = float(v)
                if isinstance(weights_obj, dict):
                    weights_obj[k] = fv
                elif weights_obj is not None and hasattr(weights_obj, k):
                    setattr(weights_obj, k, fv)
                elif hasattr(reward_fn, k):
                    setattr(reward_fn, k, fv)
                elif hasattr(reward_fn, f"w_{k}"):
                    setattr(reward_fn, f"w_{k}", fv)
        return tune

    def set_status(self, status: str, **extra: Any) -> None:
        """Update ``status.json`` with the current run status and metadata."""
        existing: dict[str, Any] = {}
        if self.status_path.exists():
            try:
                existing = json.loads(self.status_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
        existing.update(extra)
        existing["status"] = status
        existing["updated_at"] = time.time()
        _atomic_write_json(self.status_path, existing)

    def close(self) -> None:
        if self._metrics_fp and not self._metrics_fp.closed:
            try:
                self._metrics_fp.flush()
                self._metrics_fp.close()
            except OSError:
                pass

    def __enter__(self) -> "LiveBridge":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
