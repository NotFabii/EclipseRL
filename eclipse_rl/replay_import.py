"""Real Rocket League replay importer for EclipseRL v3.2.

Imports Rocket League gameplay from:
1. ``boxcars`` / ``rrrocket`` parsed replay JSON files (``rrrocket -n <file.replay>``),
2. Raw ``.replay`` files via an optional ``rrrocket`` CLI subprocess, and
3. EclipseRL / RLBot 120 Hz ``.jsonl`` match recordings.

Provides smart event filtering (``all``, ``kickoff``, ``aerial``, ``goal_leadup``, ``save``,
``high_speed``) and two direct CPU-safe dataset builders:
- ``export_start_pool(...)`` -> ``.npz`` directly loadable by ``ReplayStartPool.load(...)``
- ``export_bc_dataset(...)`` -> ``.npz`` directly loadable by ``ReplayDataset.from_npz(...)``
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .bc import controls_to_action_indices
from .env import DefaultObs, ExtObs, LookupTableAction
from .sim import BALL_W, CAR_W, N_PADS, PAD_POSITIONS, State, StateExt

RRROCKET_INSTALL_URL = "https://github.com/nickbabcock/rrrocket"

VALID_FILTER_MODES: tuple[str, ...] = (
    "all",
    "kickoff",
    "aerial",
    "goal_leadup",
    "save",
    "high_speed",
)
VALID_OBS_KINDS: tuple[str, ...] = ("default", "ext")

# Standard Soccar arena constants (Unreal units)
SIDE_WALL_X = 4096.0
BACK_WALL_Y = 5120.0
CEILING_Z = 2044.0
GOAL_HALF_WIDTH = 892.755
GOAL_HEIGHT = 642.775
BALL_RADIUS = 91.25
CAR_GROUND_Z = 17.01
SUPERSONIC_SPEED = 2200.0
BIG_PAD_COOLDOWN = 10.0
SMALL_PAD_COOLDOWN = 4.0

_PAD_POS_NP = PAD_POSITIONS.detach().cpu().numpy().astype(np.float32)  # [34, 3]

_SKIP_STATE_NAMES = frozenset({
    "countdown",
    "goalscored",
    "postgoalscored",
    "replayplayback",
    "replay",
    "paused",
    "ended",
    "inactive",
    "finished",
    "podium",
    "waitingforplayers",
})


class RrrocketNotFoundError(FileNotFoundError):
    """Raised when a raw ``.replay`` file is passed but the ``rrrocket`` CLI is unavailable."""


# ------------------------------------------------------------------------------ data structures
@dataclass
class CarFrame:
    """Single car snapshot at one replay frame (Unreal units, seconds, radians)."""

    actor_id: int
    team: int  # 0 = blue, 1 = orange
    pos: np.ndarray  # float32 [3]
    vel: np.ndarray  # float32 [3]
    ang: np.ndarray  # float32 [3]
    forward: np.ndarray  # float32 [3]
    up: np.ndarray  # float32 [3]
    boost: float  # 0..100
    on_ground: bool
    has_flip: bool
    is_demoed: bool
    touched: bool
    supersonic: bool
    controls: np.ndarray  # float32 [8]: throttle, steer, pitch, yaw, roll, jump, boost, handbrake
    # Optional extended timers for ExtObs
    has_jumped: float = 0.0
    is_jumping: float = 0.0
    is_flipping: float = 0.0
    air_time_since_jump: float = 0.0
    jump_time: float = 0.0
    flip_time: float = 0.0
    handbrake_val: float = 0.0


@dataclass
class ReplayFrame:
    """Single active-play frame containing ball, ordered cars, and 34 boost pad states."""

    frame_index: int
    time: float
    delta: float
    ball_pos: np.ndarray  # float32 [3]
    ball_vel: np.ndarray  # float32 [3]
    ball_ang: np.ndarray  # float32 [3]
    cars: list[CarFrame]
    pads: np.ndarray  # float32 [34], 1.0 = available, 0.0 = unavailable
    pad_cooldowns: np.ndarray  # float32 [34], seconds remaining (0.0 = available)
    segment_id: int = 0


@dataclass
class ParsedReplay:
    """Normalized replay timeline parsed from boxcars JSON, ``.replay``, or ``.jsonl``."""

    source: str
    frames: list[ReplayFrame]
    goal_times: list[float] = field(default_factory=list)
    goal_frames: list[int] = field(default_factory=list)
    team_size: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------------------ math & orientation helpers
def quat_to_forward_up(x: float, y: float, z: float, w: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert a Rocket League / Unreal Engine unit quaternion ``(x, y, z, w)`` to ``(forward, up)``.

    Uses Unreal Engine's ``FQuat::RotateVector`` (local +X = forward, local +Z = up) and enforces
    finite unit orthonormal output vectors.
    """
    n2 = x * x + y * y + z * z + w * w
    if not math.isfinite(n2) or n2 < 1e-12:
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        )
    inv = 1.0 / math.sqrt(n2)
    x, y, z, w = x * inv, y * inv, z * inv, w * inv

    fwd = np.array([
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + w * z),
        2.0 * (x * z - w * y),
    ], dtype=np.float32)
    up = np.array([
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    ], dtype=np.float32)
    return _orthonormalize_forward_up(fwd, up)


def euler_to_forward_up(pitch: float, yaw: float, roll: float) -> tuple[np.ndarray, np.ndarray]:
    """Convert RLBot / Unreal Euler angles ``(pitch, yaw, roll)`` in radians to ``(forward, up)``."""
    if not (math.isfinite(pitch) and math.isfinite(yaw) and math.isfinite(roll)):
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        )
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    fwd = np.array([cp * cy, cp * sy, sp], dtype=np.float32)
    up = np.array([
        -cr * cy * sp - sr * sy,
        -cr * sy * sp + sr * cy,
        cp * cr,
    ], dtype=np.float32)
    return _orthonormalize_forward_up(fwd, up)


def _orthonormalize_forward_up(fwd: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fn = float(np.linalg.norm(fwd))
    if not math.isfinite(fn) or fn < 1e-6:
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        fwd = (fwd / fn).astype(np.float32)

    up = up - float(np.dot(up, fwd)) * fwd
    un = float(np.linalg.norm(up))
    if not math.isfinite(un) or un < 1e-6:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(fallback, fwd))) > 0.99:
            fallback = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        up = fallback - float(np.dot(fallback, fwd)) * fwd
        up = (up / float(np.linalg.norm(up))).astype(np.float32)
    else:
        up = (up / un).astype(np.float32)
    return fwd, up


def _vec3(v: Any, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if v is None:
        return np.array(default, dtype=np.float32)
    if isinstance(v, Mapping):
        return np.array([
            float(v.get("x", v.get("X", default[0]))),
            float(v.get("y", v.get("Y", default[1]))),
            float(v.get("z", v.get("Z", default[2]))),
        ], dtype=np.float32)
    if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= 3:
        return np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float32)
    return np.array(default, dtype=np.float32)


def _byte_to_axis(val: Any) -> float:
    """Decode Unreal replicated byte axis (0..255, center 128) or float axis (-1..1) to [-1, 1]."""
    if val is None:
        return 0.0
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    f = float(val)
    if not math.isfinite(f):
        return 0.0
    if isinstance(val, int) or f > 1.5 or f < -1.5:
        if abs(f - 128.0) < 0.5:
            return 0.0
        return float(max(-1.0, min(1.0, (f - 128.0) / 127.0)))
    return float(max(-1.0, min(1.0, f)))


def _replicated_active(val: Any) -> bool:
    """Decode ``TAGame.CarComponent_TA:ReplicatedActive`` (odd uint8 in boxcars or bool)."""
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        return (int(val) & 1) == 1
    return float(val) > 0.5


def _decode_boost_amount(val: Any) -> float:
    """Decode boost byte (0..255) or float (0..100) into [0.0, 100.0]."""
    if val is None:
        return 0.0
    if isinstance(val, Mapping):
        if "boost_amount" in val:
            return _decode_boost_amount(val["boost_amount"])
        if "amount" in val:
            return _decode_boost_amount(val["amount"])
    if isinstance(val, int) and not isinstance(val, bool):
        return float(max(0.0, min(100.0, val * (100.0 / 255.0))))
    f = float(val)
    if not math.isfinite(f):
        return 0.0
    if f > 100.5:
        return float(max(0.0, min(100.0, f * (100.0 / 255.0))))
    return float(max(0.0, min(100.0, f)))


def _decode_initial_rotation(rot: Any) -> tuple[np.ndarray, np.ndarray]:
    """Decode boxcars ``initial_trajectory.rotation`` (byte/int16 rotator or radians or quat)."""
    if not isinstance(rot, Mapping):
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        )
    if "w" in rot or "W" in rot:
        return quat_to_forward_up(
            float(rot.get("x", rot.get("X", 0.0))),
            float(rot.get("y", rot.get("Y", 0.0))),
            float(rot.get("z", rot.get("Z", 0.0))),
            float(rot.get("w", rot.get("W", 1.0))),
        )
    raw_p = rot.get("pitch", 0.0) or 0.0
    raw_y = rot.get("yaw", 0.0) or 0.0
    raw_r = rot.get("roll", 0.0) or 0.0

    def _to_rad(v: Any) -> float:
        f = float(v)
        if isinstance(v, int) and abs(f) > 2.0 * math.pi:
            # boxcars Int8Vector rotator uses [-128, 127] -> [-pi, pi], or uint16 [0, 65535]
            if abs(f) <= 256:
                return f * (math.pi / 128.0)
            return f * (math.pi / 32768.0)
        return f

    return euler_to_forward_up(_to_rad(raw_p), _to_rad(raw_y), _to_rad(raw_r))


def _unwrap_attr(attr: Any) -> tuple[str, Any]:
    """Unwrap a boxcars tagged-union attribute dict into ``(tag, value)``."""
    if isinstance(attr, Mapping) and len(attr) == 1:
        k, v = next(iter(attr.items()))
        if k in (
            "RigidBody", "Byte", "Boolean", "Int", "Int64", "Float", "String",
            "ActiveActor", "FlaggedByte", "FlaggedInt", "Enum", "ReplicatedBoost",
            "Pickup", "PickupNew", "PickupInfo", "Demolish", "DemolishExtended",
            "DemolishFx", "Vector", "Location", "Rotation", "QWord", "UniqueId",
            "GameServer", "PartyLeader", "Reservation", "TeamPaint", "CamSettings",
            "Explosion", "ExtendedExplosion", "Welded", "Title", "CustomDemolish",
        ):
            return k, v
    return "", attr


def _extract_actor_link(attr: Any) -> int | None:
    """Extract referenced actor id from an ``ActiveActor`` / ``FlaggedInt`` / ``Int`` attribute."""
    tag, val = _unwrap_attr(attr)
    if tag == "ActiveActor" and isinstance(val, Mapping):
        if val.get("active") is False:
            return -1
        aid = val.get("actor")
        return int(aid) if aid is not None else -1
    if tag in ("FlaggedInt", "FlaggedByte") and isinstance(val, (list, tuple)) and len(val) >= 2:
        return int(val[1]) if val[0] else -1
    if isinstance(val, Mapping) and "actor" in val:
        if val.get("active") is False:
            return -1
        return int(val["actor"])
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return int(val)
    return None


def _extract_scalar(attr: Any) -> Any:
    tag, val = _unwrap_attr(attr)
    if tag in ("FlaggedByte", "FlaggedInt") and isinstance(val, (list, tuple)) and len(val) >= 2:
        return val[1] if val[0] else None
    return val


def _nearest_pad_index(x: float, y: float, max_dist: float = 200.0) -> int | None:
    dx = _PAD_POS_NP[:, 0] - float(x)
    dy = _PAD_POS_NP[:, 1] - float(y)
    d2 = dx * dx + dy * dy
    idx = int(np.argmin(d2))
    if math.sqrt(float(d2[idx])) <= max_dist:
        return idx
    return None


# ------------------------------------------------------------------------------ arena validation
def is_valid_ball_state(
    pos: np.ndarray,
    vel: np.ndarray,
    ang: np.ndarray,
    *,
    strict_arena: bool = True,
) -> bool:
    """Validate that ball kinematics are finite and within Rocket League Soccar arena bounds."""
    if not (np.isfinite(pos).all() and np.isfinite(vel).all() and np.isfinite(ang).all()):
        return False
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    # Reject uninitialized origin ball (real ball rests around z ~= 92.75 uu)
    if abs(x) < 1e-3 and abs(y) < 1e-3 and z < 40.0:
        return False
    if z < -20.0 or z > CEILING_Z + 80.0:
        return False
    if abs(x) > SIDE_WALL_X + 120.0:
        return False
    y_limit = BACK_WALL_Y + 40.0 if strict_arena else BACK_WALL_Y + 250.0
    if abs(y) > y_limit:
        return False
    if float(np.linalg.norm(vel)) > 7000.0 or float(np.linalg.norm(ang)) > 20.0:
        return False
    return True


def is_valid_car_state(
    pos: np.ndarray,
    vel: np.ndarray,
    ang: np.ndarray,
    forward: np.ndarray,
    up: np.ndarray,
    *,
    strict_arena: bool = True,
) -> bool:
    """Validate that car kinematics are finite and inside arena bounds."""
    for arr in (pos, vel, ang, forward, up):
        if not np.isfinite(arr).all():
            return False
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    if z < -30.0 or z > CEILING_Z + 80.0:
        return False
    if abs(x) > SIDE_WALL_X + 150.0:
        return False
    y_limit = BACK_WALL_Y + 60.0 if strict_arena else BACK_WALL_Y + 950.0
    if abs(y) > y_limit:
        return False
    if float(np.linalg.norm(vel)) > 3000.0 or float(np.linalg.norm(ang)) > 20.0:
        return False
    return True


# ------------------------------------------------------------------------------ rrrocket subprocess
def find_rrrocket(rrrocket_path: str | os.PathLike | None = None) -> str | None:
    """Locate the ``rrrocket`` CLI executable if installed."""
    if rrrocket_path is not None:
        p = os.fspath(rrrocket_path)
        if os.path.isfile(p):
            return os.path.abspath(p)
        resolved = shutil.which(p)
        if resolved:
            return resolved
        return None
    env_p = os.environ.get("RRROCKET_PATH")
    if env_p and os.path.isfile(env_p):
        return os.path.abspath(env_p)
    for cand in ("rrrocket", "rrrocket.exe"):
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    return None


def _run_rrrocket(replay_path: str | os.PathLike, rrrocket_path: str | os.PathLike | None = None) -> dict[str, Any]:
    """Invoke ``rrrocket -n <file.replay>`` and parse the resulting JSON."""
    exe = find_rrrocket(rrrocket_path)
    if exe is None:
        extra = f" (checked --rrrocket={os.fspath(rrrocket_path)!r})" if rrrocket_path else ""
        raise RrrocketNotFoundError(
            f"Cannot parse raw Rocket League replay {os.fspath(replay_path)!r}: 'rrrocket' CLI not found{extra}.\n"
            f"Install rrrocket from {RRROCKET_INSTALL_URL} (e.g. `cargo install rrrocket` or download a release binary),\n"
            "then either add it to PATH, pass `--rrrocket <path>`, or pre-parse with `rrrocket -n match.replay > match.json`."
        )
    proc = subprocess.run(
        [exe, "-n", os.fspath(replay_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=180,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:400]
        raise RuntimeError(f"rrrocket failed (exit {proc.returncode}) on {os.fspath(replay_path)!r}: {err}")
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"rrrocket produced invalid JSON for {os.fspath(replay_path)!r}: {e}") from e


# ------------------------------------------------------------------------------ boxcars / rrrocket JSON parser
@dataclass
class _CarActorState:
    actor_id: int
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    ang: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    forward: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float32))
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float32))
    has_rb: bool = False
    hidden: bool = False
    is_demoed: bool = False
    pri_id: int | None = None
    team_override: int | None = None
    throttle: float = 0.0
    steer: float = 0.0
    pitch_explicit: float | None = None
    yaw_explicit: float | None = None
    roll_explicit: float | None = None
    handbrake: float = 0.0
    driving: bool | None = None
    boost: float = 33.33
    boosting: bool = False
    jumping: bool = False
    double_jumping: bool = False
    dodging: bool = False
    # Temporal tracking for ExtObs & inferred aerial controls
    prev_ang_local: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    has_jumped: float = 0.0
    air_time_since_jump: float = 0.0
    jump_time: float = 0.0
    flip_time: float = 0.0


def _world_to_local_ang(ang: np.ndarray, forward: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Project world angular velocity onto car local (forward=roll, right=pitch, up=yaw) axes."""
    right = np.cross(up, forward)
    rn = float(np.linalg.norm(right))
    if rn > 1e-6:
        right = right / rn
    return np.array([
        float(np.dot(ang, forward)),
        float(np.dot(ang, right)),
        float(np.dot(ang, up)),
    ], dtype=np.float32)


def _infer_car_controls(car: _CarActorState, on_ground: bool, dt: float) -> np.ndarray:
    """Build 8-dim EclipseRL control vector [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]."""
    throttle = float(car.throttle)
    steer = float(car.steer)
    jump = 1.0 if (car.jumping or car.double_jumping or car.dodging) else 0.0
    boost = 1.0 if car.boosting else 0.0
    handbrake = 1.0 if car.handbrake > 0.5 else 0.0

    ang_local = _world_to_local_ang(car.ang, car.forward, car.up)
    if on_ground:
        pitch = float(car.pitch_explicit) if car.pitch_explicit is not None else 0.0
        yaw = float(car.yaw_explicit) if car.yaw_explicit is not None else steer
        roll = float(car.roll_explicit) if car.roll_explicit is not None else 0.0
    else:
        inv_dt = 1.0 / max(dt, 1.0 / 120.0)
        d_ang = (ang_local - car.prev_ang_local) * inv_dt
        # Quantize angular acceleration hints into [-1, 1] when explicit aerial controls aren't replicated
        def _hint(accel: float, vel: float, thresh: float = 1.5) -> float:
            if abs(accel) >= thresh:
                return float(max(-1.0, min(1.0, accel / 6.0)))
            if abs(vel) >= 1.0:
                return float(max(-1.0, min(1.0, vel / 5.5)))
            return 0.0

        roll = float(car.roll_explicit) if car.roll_explicit is not None else _hint(float(d_ang[0]), float(ang_local[0]))
        pitch = float(car.pitch_explicit) if car.pitch_explicit is not None else _hint(float(d_ang[1]), float(ang_local[1]))
        yaw = float(car.yaw_explicit) if car.yaw_explicit is not None else (
            steer if abs(steer) > 0.05 else _hint(float(d_ang[2]), float(ang_local[2]))
        )

    car.prev_ang_local = ang_local
    return np.array([throttle, steer, pitch, yaw, roll, jump, boost, handbrake], dtype=np.float32)


def _classify_object(obj_name: str) -> str:
    low = obj_name.lower()
    if "gameevent" in low:
        return "gameevent"
    if "teams.team0" in low or low.endswith("team0"):
        return "team0"
    if "teams.team1" in low or low.endswith("team1"):
        return "team1"
    if "team_soccar" in low or "team_ta" in low or "teaminfo" in low:
        return "team"
    if "pri_ta" in low or "default__pri" in low:
        return "pri"
    if "vehiclepickup_boost" in low or "pickup_boost" in low:
        return "pad"
    if "carcomponent_boost" in low:
        return "boost"
    if "carcomponent_doublejump" in low:
        return "doublejump"
    if "carcomponent_dodge" in low:
        return "dodge"
    if "carcomponent_jump" in low:
        return "jump"
    if "carcomponent" in low:
        return "component_other"
    if "ball" in low and ("archetypes.ball" in low or "ball_default" in low or "ball_soccar" in low or "ball_ta" in low):
        return "ball"
    if "archetypes.car" in low or "car_default" in low or "tagame.car_ta" in low or low == "car_ta":
        return "car"
    return "other"


def parse_boxcars_json(data_or_path: str | os.PathLike | Mapping[str, Any]) -> ParsedReplay:
    """Parse a ``boxcars`` / ``rrrocket -n`` replay JSON dict or file path into a ``ParsedReplay``.

    Automatically resolves actor lifetimes, ball/car ``ReplicatedRBState`` kinematics, car
    controls (throttle, steer, handbrake, boost, jump/dodge), ``PRI_TA`` team assignment,
    boost pad cooldowns, and filters out countdown and goal-replay frames.
    """
    if isinstance(data_or_path, Mapping):
        data = data_or_path
        source = str(data.get("source", "<memory>"))
    else:
        source = os.fspath(data_or_path)
        with open(source, "r", encoding="utf-8") as f:
            data = json.load(f)

    props = data.get("properties") or {}
    objects: list[str] = list(data.get("objects") or [])
    names: list[str] = list(data.get("names") or [])

    net = data.get("network_frames")
    if isinstance(net, Mapping):
        raw_frames = net.get("frames") or []
    elif isinstance(net, list):
        raw_frames = net
    else:
        raw_frames = data.get("frames") or []

    # Header metadata: player name -> team fallback & goal frame numbers
    name_to_team: dict[str, int] = {}
    for ps in props.get("PlayerStats") or []:
        if isinstance(ps, Mapping) and "Name" in ps and "Team" in ps:
            name_to_team[str(ps["Name"])] = int(ps["Team"])

    header_goal_frames: set[int] = set()
    for g in props.get("Goals") or []:
        if isinstance(g, Mapping) and "frame" in g:
            header_goal_frames.add(int(g["frame"]))

    team_size_prop = props.get("TeamSize")
    team_size = int(team_size_prop) if team_size_prop is not None else None

    def _obj_name(entry: Mapping[str, Any]) -> str:
        if "object_name" in entry and entry["object_name"]:
            return str(entry["object_name"])
        if "name" in entry and isinstance(entry["name"], str):
            return entry["name"]
        if "property" in entry and isinstance(entry["property"], str):
            return entry["property"]
        oid = entry.get("object_id")
        if oid is not None and 0 <= int(oid) < len(objects):
            return objects[int(oid)]
        return ""

    # Live actor state
    actor_kind: dict[int, str] = {}
    ball_id: int | None = None
    ball_pos = np.zeros(3, dtype=np.float32)
    ball_vel = np.zeros(3, dtype=np.float32)
    ball_ang = np.zeros(3, dtype=np.float32)
    ball_has_rb = False
    ball_hidden = False

    cars: dict[int, _CarActorState] = {}
    pris: dict[int, dict[str, Any]] = {}  # pri_id -> {"team_actor": int|None, "team": int|None, "name": str|None}
    teams: dict[int, int] = {}  # team_actor_id -> 0 or 1
    comp_to_car: dict[int, int] = {}  # component_actor_id -> car_actor_id
    comp_kind: dict[int, str] = {}  # component_actor_id -> "boost"|"jump"|"doublejump"|"dodge"
    comp_pending_boost: dict[int, float] = {}
    comp_pending_active: dict[int, bool] = {}

    pad_actor_idx: dict[int, int] = {}  # actor_id -> 0..33
    pad_cooldowns = np.zeros(N_PADS, dtype=np.float32)

    # GameEvent state for countdown / goal-replay filtering
    round_active: bool | None = None
    match_ended = False
    countdown_remaining: int = 0
    game_state_name: str = ""
    in_post_goal_replay = False

    parsed_frames: list[ReplayFrame] = []
    goal_times: list[float] = []
    goal_frames: list[int] = []
    last_goal_time = -1e9
    segment_id = 0
    prev_emitted_idx = -2

    for f_idx, frame in enumerate(raw_frames):
        t = float(frame.get("time", f_idx / 30.0))
        dt = float(frame.get("delta", 1.0 / 30.0))
        if not math.isfinite(dt) or dt <= 0.0:
            dt = 1.0 / 30.0

        # Tick pad cooldowns down
        if np.any(pad_cooldowns > 0.0):
            pad_cooldowns = np.maximum(0.0, pad_cooldowns - dt).astype(np.float32)

        # Record header goal frame timestamp
        if f_idx in header_goal_frames:
            if t - last_goal_time > 1.0:
                goal_times.append(t)
                goal_frames.append(f_idx)
                last_goal_time = t
            in_post_goal_replay = True

        # 1) Deleted actors
        for del_entry in frame.get("deleted_actors") or ():
            aid = int(del_entry["actor_id"]) if isinstance(del_entry, Mapping) else int(del_entry)
            kind = actor_kind.pop(aid, None)
            if aid == ball_id:
                ball_id = None
                ball_has_rb = False
                ball_hidden = True
            elif aid in cars:
                del cars[aid]
            elif aid in comp_to_car:
                cid = comp_to_car.pop(aid)
                ck = comp_kind.pop(aid, None)
                if cid in cars:
                    if ck == "boost":
                        cars[cid].boosting = False
                    elif ck == "jump":
                        cars[cid].jumping = False
                    elif ck == "doublejump":
                        cars[cid].double_jumping = False
                    elif ck == "dodge":
                        cars[cid].dodging = False
            comp_pending_boost.pop(aid, None)
            comp_pending_active.pop(aid, None)
            pad_actor_idx.pop(aid, None)
            if kind == "pri":
                pris.pop(aid, None)

        # 2) New actors
        for new_a in frame.get("new_actors") or ():
            aid = int(new_a["actor_id"])
            oname = _obj_name(new_a)
            kind = _classify_object(oname)
            actor_kind[aid] = kind
            init = new_a.get("initial_trajectory") or {}
            init_loc = init.get("location")
            init_rot = init.get("rotation")

            if kind == "ball":
                ball_id = aid
                ball_hidden = False
                if init_loc is not None:
                    ball_pos = _vec3(init_loc)
                    ball_vel = np.zeros(3, dtype=np.float32)
                    ball_ang = np.zeros(3, dtype=np.float32)
                    ball_has_rb = True
                else:
                    ball_has_rb = False
                in_post_goal_replay = False
            elif kind == "car":
                car = _CarActorState(actor_id=aid)
                if init_loc is not None:
                    car.pos = _vec3(init_loc)
                    car.has_rb = True
                if init_rot is not None:
                    car.forward, car.up = _decode_initial_rotation(init_rot)
                cars[aid] = car
            elif kind in ("boost", "jump", "doublejump", "dodge"):
                comp_kind[aid] = kind
            elif kind == "pri":
                pris.setdefault(aid, {"team_actor": None, "team": None, "name": None})
            elif kind == "team0":
                teams[aid] = 0
            elif kind == "team1":
                teams[aid] = 1
            elif kind == "team":
                if aid not in teams:
                    teams[aid] = 0 if 0 not in teams.values() else 1
            elif kind == "pad" and init_loc is not None:
                pvec = _vec3(init_loc)
                pidx = _nearest_pad_index(float(pvec[0]), float(pvec[1]))
                if pidx is not None:
                    pad_actor_idx[aid] = pidx

        # 3) Updated actors
        for upd in frame.get("updated_actors") or ():
            aid = int(upd["actor_id"])
            aname = _obj_name(upd)
            alow = aname.lower()
            attr = upd.get("attribute")
            kind = actor_kind.get(aid, "other")

            # RigidBody state (ball or car)
            if "replicatedrbstate" in alow:
                _, rb = _unwrap_attr(attr)
                if isinstance(rb, Mapping):
                    loc = _vec3(rb.get("location"))
                    lin = _vec3(rb.get("linear_velocity"))
                    ang = _vec3(rb.get("angular_velocity"))
                    rot = rb.get("rotation")
                    if aid == ball_id or kind == "ball":
                        ball_id = aid
                        ball_pos, ball_vel, ball_ang = loc, lin, ang
                        ball_has_rb = True
                    elif aid in cars or kind == "car":
                        if aid not in cars:
                            cars[aid] = _CarActorState(actor_id=aid)
                        c = cars[aid]
                        c.pos, c.vel, c.ang = loc, lin, ang
                        if isinstance(rot, Mapping):
                            if "w" in rot or "W" in rot:
                                c.forward, c.up = quat_to_forward_up(
                                    float(rot.get("x", rot.get("X", 0.0))),
                                    float(rot.get("y", rot.get("Y", 0.0))),
                                    float(rot.get("z", rot.get("Z", 0.0))),
                                    float(rot.get("w", rot.get("W", 1.0))),
                                )
                            else:
                                c.forward, c.up = _decode_initial_rotation(rot)
                        c.has_rb = True
                        c.is_demoed = False
                continue

            if "bhidden" in alow:
                hidden_val = bool(_extract_scalar(attr))
                if aid == ball_id or kind == "ball":
                    ball_hidden = hidden_val
                elif aid in cars:
                    cars[aid].hidden = hidden_val
                continue

            # Car-specific attributes
            if aid in cars or kind == "car":
                c = cars.setdefault(aid, _CarActorState(actor_id=aid))
                if "replicatedthrottle" in alow:
                    c.throttle = _byte_to_axis(_extract_scalar(attr))
                elif "replicatedsteer" in alow:
                    c.steer = _byte_to_axis(_extract_scalar(attr))
                elif "replicatedpitch" in alow:
                    c.pitch_explicit = _byte_to_axis(_extract_scalar(attr))
                elif "replicatedyaw" in alow:
                    c.yaw_explicit = _byte_to_axis(_extract_scalar(attr))
                elif "replicatedroll" in alow:
                    c.roll_explicit = _byte_to_axis(_extract_scalar(attr))
                elif "breplicatedhandbrake" in alow or "handbrake" in alow:
                    c.handbrake = 1.0 if bool(_extract_scalar(attr)) else 0.0
                elif "bdriving" in alow:
                    c.driving = bool(_extract_scalar(attr))
                elif "playerreplicationinfo" in alow:
                    pid = _extract_actor_link(attr)
                    if pid is not None and pid >= 0:
                        c.pri_id = pid
                elif "replicateddemolish" in alow:
                    _, dval = _unwrap_attr(attr)
                    if isinstance(dval, Mapping):
                        victim = dval.get("victim")
                        if isinstance(victim, Mapping):
                            victim = victim.get("actor")
                        if victim is not None and int(victim) in cars:
                            cars[int(victim)].is_demoed = True
                    else:
                        c.is_demoed = True
                elif "team" in alow and "paint" not in alow:
                    tv = _extract_scalar(attr)
                    if isinstance(tv, (int, np.integer)) and int(tv) in (0, 1):
                        c.team_override = int(tv)
                continue

            # CarComponent attributes (Boost / Jump / DoubleJump / Dodge)
            if kind in ("boost", "jump", "doublejump", "dodge") or "carcomponent" in alow:
                if "carcomponent_ta:vehicle" in alow or alow.endswith(":vehicle"):
                    cid = _extract_actor_link(attr)
                    if cid is not None and cid >= 0:
                        comp_to_car[aid] = cid
                        if aid in comp_pending_boost and cid in cars:
                            cars[cid].boost = comp_pending_boost.pop(aid)
                        if aid in comp_pending_active and cid in cars:
                            act_flag = comp_pending_active.pop(aid)
                            ck = comp_kind.get(aid, kind)
                            if ck == "boost":
                                cars[cid].boosting = act_flag
                            elif ck == "jump":
                                cars[cid].jumping = act_flag
                            elif ck == "doublejump":
                                cars[cid].double_jumping = act_flag
                            elif ck == "dodge":
                                cars[cid].dodging = act_flag
                elif "replicatedboostamount" in alow or "replicatedboost" in alow:
                    bval = _decode_boost_amount(_extract_scalar(attr))
                    cid = comp_to_car.get(aid)
                    if cid is not None and cid in cars:
                        cars[cid].boost = bval
                    else:
                        comp_pending_boost[aid] = bval
                elif "replicatedactive" in alow:
                    act_flag = _replicated_active(_extract_scalar(attr))
                    cid = comp_to_car.get(aid)
                    ck = comp_kind.get(aid, kind)
                    if cid is not None and cid in cars:
                        if ck == "boost":
                            cars[cid].boosting = act_flag
                        elif ck == "jump":
                            cars[cid].jumping = act_flag
                        elif ck == "doublejump":
                            cars[cid].double_jumping = act_flag
                        elif ck == "dodge":
                            cars[cid].dodging = act_flag
                    else:
                        comp_pending_active[aid] = act_flag
                continue

            # PRI attributes
            if kind == "pri" or "playerreplicationinfo" in alow:
                p = pris.setdefault(aid, {"team_actor": None, "team": None, "name": None})
                if "playerreplicationinfo:team" in alow or alow.endswith(":team"):
                    tag, raw_v = _unwrap_attr(attr)
                    if tag == "ActiveActor" or (isinstance(raw_v, Mapping) and "actor" in raw_v):
                        tid = _extract_actor_link(attr)
                        if tid is not None and tid >= 0:
                            p["team_actor"] = tid
                    else:
                        sv = _extract_scalar(attr)
                        if isinstance(sv, (int, np.integer)) and int(sv) in (0, 1):
                            p["team"] = int(sv)
                elif "playername" in alow:
                    sv = _extract_scalar(attr)
                    if sv is not None:
                        p["name"] = str(sv)
                continue

            # Team actor attributes
            if kind in ("team", "team0", "team1") or "teaminfo" in alow:
                if "teamindex" in alow:
                    sv = _extract_scalar(attr)
                    if isinstance(sv, (int, np.integer)):
                        teams[aid] = int(sv)
                continue

            # Boost pad pickups
            if kind == "pad" or "replicatedpickupdata" in alow:
                pidx = pad_actor_idx.get(aid)
                if pidx is not None and "pickupdata" in alow:
                    _, pval = _unwrap_attr(attr)
                    picked = False
                    if isinstance(pval, Mapping):
                        pu = pval.get("picked_up")
                        inst = pval.get("instigator", -1)
                        picked = bool(pu) and (inst is None or int(inst) >= 0 or pu is True)
                    else:
                        picked = bool(pval)
                    if picked:
                        pad_cooldowns[pidx] = BIG_PAD_COOLDOWN if pidx < 6 else SMALL_PAD_COOLDOWN
                    else:
                        pad_cooldowns[pidx] = 0.0
                continue

            # GameEvent attributes (countdown / goal replay / round active)
            if kind == "gameevent" or "gameevent" in alow:
                if "broundactive" in alow:
                    round_active = bool(_extract_scalar(attr))
                    if round_active:
                        in_post_goal_replay = False
                elif "bmatchended" in alow:
                    match_ended = bool(_extract_scalar(attr))
                elif "replicatedgamestatetimeremaining" in alow:
                    sv = _extract_scalar(attr)
                    if sv is not None:
                        countdown_remaining = int(sv)
                elif "replicatedstatename" in alow:
                    sv = _extract_scalar(attr)
                    if isinstance(sv, (int, np.integer)) and 0 <= int(sv) < len(names):
                        game_state_name = names[int(sv)].strip().lower()
                    elif sv is not None:
                        game_state_name = str(sv).strip().lower()
                    if game_state_name == "active":
                        in_post_goal_replay = False
                continue

        # 4) Geometric goal detection fallback (if header Goals was empty)
        if (
            ball_has_rb
            and not ball_hidden
            and not in_post_goal_replay
            and abs(float(ball_pos[1])) > BACK_WALL_Y + BALL_RADIUS * 0.5
            and abs(float(ball_pos[0])) < GOAL_HALF_WIDTH + 100.0
            and float(ball_pos[2]) < GOAL_HEIGHT + 100.0
        ):
            if t - last_goal_time > 1.0:
                goal_times.append(t)
                goal_frames.append(f_idx)
                last_goal_time = t
            in_post_goal_replay = True

        # 5) Skip countdown, goal-replay, post-match, or missing-ball frames
        if match_ended or in_post_goal_replay:
            continue
        if countdown_remaining > 0:
            continue
        if round_active is False:
            continue
        if game_state_name and game_state_name in _SKIP_STATE_NAMES:
            continue
        if not ball_has_rb or ball_hidden:
            continue
        if not is_valid_ball_state(ball_pos, ball_vel, ball_ang, strict_arena=False):
            continue

        # 6) Assemble cars with resolved team assignments
        car_frames: list[CarFrame] = []
        for aid in sorted(cars):
            c = cars[aid]
            if not c.has_rb:
                continue
            # Resolve team (0=blue, 1=orange)
            team: int | None = c.team_override
            if team is None and c.pri_id is not None and c.pri_id in pris:
                pinfo = pris[c.pri_id]
                if pinfo["team"] in (0, 1):
                    team = int(pinfo["team"])
                elif pinfo["team_actor"] is not None and pinfo["team_actor"] in teams:
                    team = int(teams[pinfo["team_actor"]])
                elif pinfo["name"] and pinfo["name"] in name_to_team:
                    team = int(name_to_team[pinfo["name"]])
            if team not in (0, 1):
                continue

            if not is_valid_car_state(c.pos, c.vel, c.ang, c.forward, c.up, strict_arena=False):
                continue

            on_ground = (
                bool(c.driving)
                if c.driving is not None
                else (float(c.pos[2]) < 35.0 and abs(float(c.vel[2])) < 80.0 and float(c.up[2]) > 0.7)
            )
            if on_ground:
                c.has_jumped = 0.0
                c.air_time_since_jump = 0.0
                c.jump_time = 0.0
                c.flip_time = 0.0
            else:
                if c.jumping:
                    c.has_jumped = 1.0
                    c.jump_time = min(0.2, c.jump_time + dt)
                if c.has_jumped > 0.5:
                    c.air_time_since_jump = min(1.5, c.air_time_since_jump + dt)
                if c.dodging:
                    c.flip_time = min(0.65, c.flip_time + dt)

            has_flip = on_ground or (not c.double_jumping and not c.dodging and c.air_time_since_jump < 1.25)
            is_demoed = bool(c.is_demoed or c.hidden)
            speed = float(np.linalg.norm(c.vel))
            supersonic = speed >= SUPERSONIC_SPEED
            touched = float(np.linalg.norm(ball_pos - c.pos)) < 175.0
            ctl = _infer_car_controls(c, on_ground, dt)

            car_frames.append(CarFrame(
                actor_id=aid,
                team=team,
                pos=c.pos.copy(),
                vel=c.vel.copy(),
                ang=c.ang.copy(),
                forward=c.forward.copy(),
                up=c.up.copy(),
                boost=float(c.boost),
                on_ground=on_ground,
                has_flip=has_flip,
                is_demoed=is_demoed,
                touched=touched,
                supersonic=supersonic,
                controls=ctl,
                has_jumped=float(c.has_jumped),
                is_jumping=1.0 if c.jumping else 0.0,
                is_flipping=1.0 if c.dodging else 0.0,
                air_time_since_jump=float(c.air_time_since_jump),
                jump_time=float(c.jump_time),
                flip_time=float(c.flip_time),
                handbrake_val=float(c.handbrake),
            ))

        if not car_frames:
            continue

        # Sort deterministically: Blue (team=0) first, Orange (team=1) second, then by actor_id
        car_frames.sort(key=lambda cf: (cf.team, cf.actor_id))

        if prev_emitted_idx >= 0 and f_idx > prev_emitted_idx + 1:
            segment_id += 1
        prev_emitted_idx = f_idx

        pads_avail = (pad_cooldowns <= 0.0).astype(np.float32)
        parsed_frames.append(ReplayFrame(
            frame_index=f_idx,
            time=t,
            delta=dt,
            ball_pos=ball_pos.copy(),
            ball_vel=ball_vel.copy(),
            ball_ang=ball_ang.copy(),
            cars=car_frames,
            pads=pads_avail,
            pad_cooldowns=pad_cooldowns.copy(),
            segment_id=segment_id,
        ))

    return ParsedReplay(
        source=source,
        frames=parsed_frames,
        goal_times=sorted(goal_times),
        goal_frames=sorted(goal_frames),
        team_size=team_size,
        metadata={
            "format": "boxcars_json",
            "map_name": props.get("MapName"),
            "record_fps": props.get("RecordFPS"),
            "num_raw_frames": len(raw_frames),
        },
    )


# ------------------------------------------------------------------------------ JSONL recording parser
def _parse_jsonl_controls(raw: Any) -> np.ndarray:
    if raw is None:
        return np.zeros(8, dtype=np.float32)
    if isinstance(raw, Mapping):
        return np.array([
            float(raw.get("throttle", 0.0)),
            float(raw.get("steer", 0.0)),
            float(raw.get("pitch", 0.0)),
            float(raw.get("yaw", raw.get("steer", 0.0))),
            float(raw.get("roll", 0.0)),
            1.0 if raw.get("jump", False) else 0.0,
            1.0 if raw.get("boost", False) else 0.0,
            1.0 if raw.get("handbrake", False) else 0.0,
        ], dtype=np.float32)
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if arr.size >= 8:
        return arr[:8].copy()
    out = np.zeros(8, dtype=np.float32)
    out[:arr.size] = arr
    return out


def _parse_jsonl_orientation(car: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "forward" in car and "up" in car:
        return _orthonormalize_forward_up(_vec3(car["forward"]), _vec3(car["up"]))
    q = car.get("quat", car.get("quaternion"))
    if q is not None:
        if isinstance(q, Mapping):
            return quat_to_forward_up(
                float(q.get("x", 0.0)), float(q.get("y", 0.0)),
                float(q.get("z", 0.0)), float(q.get("w", 1.0)),
            )
        if isinstance(q, (list, tuple, np.ndarray)) and len(q) >= 4:
            return quat_to_forward_up(float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    rot = car.get("rot", car.get("rotation"))
    if rot is not None:
        if isinstance(rot, Mapping):
            if "w" in rot or "W" in rot:
                return quat_to_forward_up(
                    float(rot.get("x", rot.get("X", 0.0))),
                    float(rot.get("y", rot.get("Y", 0.0))),
                    float(rot.get("z", rot.get("Z", 0.0))),
                    float(rot.get("w", rot.get("W", 1.0))),
                )
            return euler_to_forward_up(
                float(rot.get("pitch", 0.0)),
                float(rot.get("yaw", 0.0)),
                float(rot.get("roll", 0.0)),
            )
        if isinstance(rot, (list, tuple, np.ndarray)) and len(rot) >= 3:
            return euler_to_forward_up(float(rot[0]), float(rot[1]), float(rot[2]))
    return (
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    )


def _parse_team(val: Any) -> int:
    if isinstance(val, str):
        return 0 if val.strip().lower() in ("0", "blue", "b") else 1
    return 0 if int(val) == 0 else 1


def parse_jsonl_recording(path: str | os.PathLike) -> ParsedReplay:
    """Parse an EclipseRL / RLBot 120 Hz ``.jsonl`` match recording into a ``ParsedReplay``."""
    source = os.fspath(path)
    frames: list[ReplayFrame] = []
    goal_times: list[float] = []
    goal_frames: list[int] = []
    prev_scores: tuple[int, int] | None = None
    last_goal_time = -1e9
    segment_id = 0
    prev_time: float | None = None
    prev_line_emitted = -2
    team_size: int | None = None

    with open(source, "r", encoding="utf-8") as f:
        for line_idx, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, Mapping):
                continue

            t = float(rec.get("time", rec.get("t", rec.get("game_seconds", line_idx / 120.0))))
            dt = float(rec.get("dt", rec.get("delta", (t - prev_time) if prev_time is not None else 1.0 / 120.0)))
            if not math.isfinite(dt) or dt <= 0.0:
                dt = 1.0 / 120.0
            prev_time = t

            # Goal detection from explicit flag or score increment
            goal_flag = bool(rec.get("goal", rec.get("goal_scored", False)))
            scores = rec.get("scores")
            cur_scores: tuple[int, int] | None = None
            if isinstance(scores, (list, tuple)) and len(scores) >= 2:
                cur_scores = (int(scores[0]), int(scores[1]))
            elif "blue_score" in rec or "orange_score" in rec:
                cur_scores = (int(rec.get("blue_score", 0)), int(rec.get("orange_score", 0)))
            if cur_scores is not None and prev_scores is not None and cur_scores != prev_scores:
                goal_flag = True
            if cur_scores is not None:
                prev_scores = cur_scores
            if goal_flag and t - last_goal_time > 1.0:
                goal_times.append(t)
                goal_frames.append(line_idx)
                last_goal_time = t

            # Skip countdown / goal-replay / paused frames
            phase = str(rec.get("match_phase", rec.get("phase", ""))).strip().lower()
            if phase and phase in _SKIP_STATE_NAMES:
                continue
            if rec.get("round_active") is False or rec.get("is_replay") is True or rec.get("is_countdown") is True:
                continue

            ball_raw = rec.get("ball")
            if not isinstance(ball_raw, Mapping):
                continue
            bp = _vec3(ball_raw.get("pos", ball_raw.get("location")))
            bv = _vec3(ball_raw.get("vel", ball_raw.get("velocity", ball_raw.get("linear_velocity"))))
            ba = _vec3(ball_raw.get("ang", ball_raw.get("ang_vel", ball_raw.get("angular_velocity"))))
            if not is_valid_ball_state(bp, bv, ba, strict_arena=False):
                continue

            # Also check geometric goal crossing
            if (
                abs(float(bp[1])) > BACK_WALL_Y + BALL_RADIUS * 0.5
                and abs(float(bp[0])) < GOAL_HALF_WIDTH + 100.0
                and float(bp[2]) < GOAL_HEIGHT + 100.0
                and t - last_goal_time > 1.0
            ):
                goal_times.append(t)
                goal_frames.append(line_idx)
                last_goal_time = t

            cars_raw = rec.get("cars", rec.get("players")) or []
            car_frames: list[CarFrame] = []
            for idx_c, c_raw in enumerate(cars_raw):
                if not isinstance(c_raw, Mapping):
                    continue
                cp = _vec3(c_raw.get("pos", c_raw.get("location")))
                cv = _vec3(c_raw.get("vel", c_raw.get("velocity", c_raw.get("linear_velocity"))))
                ca = _vec3(c_raw.get("ang", c_raw.get("ang_vel", c_raw.get("angular_velocity"))))
                fwd, up = _parse_jsonl_orientation(c_raw)
                if not is_valid_car_state(cp, cv, ca, fwd, up, strict_arena=False):
                    continue
                team = _parse_team(c_raw.get("team", idx_c % 2))
                boost = _decode_boost_amount(c_raw.get("boost", 33.33))
                og_raw = c_raw.get("on_ground", c_raw.get("has_wheel_contact"))
                on_ground = (
                    bool(og_raw)
                    if og_raw is not None
                    else (float(cp[2]) < 35.0 and abs(float(cv[2])) < 80.0 and float(up[2]) > 0.7)
                )
                hf_raw = c_raw.get("has_flip")
                has_flip = bool(hf_raw) if hf_raw is not None else on_ground
                is_demoed = bool(c_raw.get("is_demoed", c_raw.get("is_demolished", False)))
                touched = bool(c_raw.get("touched", c_raw.get("has_touched", float(np.linalg.norm(bp - cp)) < 175.0)))
                ss_raw = c_raw.get("supersonic", c_raw.get("is_supersonic"))
                supersonic = bool(ss_raw) if ss_raw is not None else (float(np.linalg.norm(cv)) >= SUPERSONIC_SPEED)
                ctl = _parse_jsonl_controls(c_raw.get("controls", c_raw.get("action", c_raw.get("input"))))
                car_frames.append(CarFrame(
                    actor_id=int(c_raw.get("id", c_raw.get("actor_id", idx_c))),
                    team=team,
                    pos=cp,
                    vel=cv,
                    ang=ca,
                    forward=fwd,
                    up=up,
                    boost=boost,
                    on_ground=on_ground,
                    has_flip=has_flip,
                    is_demoed=is_demoed,
                    touched=touched,
                    supersonic=supersonic,
                    controls=ctl,
                    has_jumped=float(c_raw.get("has_jumped", 0.0)),
                    is_jumping=float(c_raw.get("is_jumping", 1.0 if (not on_ground and ctl[5] > 0.5) else 0.0)),
                    is_flipping=float(c_raw.get("is_flipping", 0.0)),
                    air_time_since_jump=float(c_raw.get("air_time_since_jump", 0.0)),
                    jump_time=float(c_raw.get("jump_time", 0.0)),
                    flip_time=float(c_raw.get("flip_time", 0.0)),
                    handbrake_val=float(c_raw.get("handbrake_val", ctl[7])),
                ))

            if not car_frames:
                continue
            car_frames.sort(key=lambda cf: (cf.team, cf.actor_id))
            if team_size is None:
                nb = sum(1 for c in car_frames if c.team == 0)
                no = len(car_frames) - nb
                if nb == no and nb > 0:
                    team_size = nb

            # Boost pads
            pads_raw = rec.get("pads", rec.get("boost_pads"))
            pcd_raw = rec.get("pad_cooldowns")
            pads_arr = np.ones(N_PADS, dtype=np.float32)
            pcd_arr = np.zeros(N_PADS, dtype=np.float32)
            if pcd_raw is not None and len(pcd_raw) == N_PADS:
                pcd_arr = np.asarray(pcd_raw, dtype=np.float32).clip(0.0, 10.0)
                pads_arr = (pcd_arr <= 0.0).astype(np.float32)
            elif pads_raw is not None and len(pads_raw) == N_PADS:
                if isinstance(pads_raw[0], Mapping):
                    for i, pm in enumerate(pads_raw):
                        avail = bool(pm.get("is_active", pm.get("available", True)))
                        timer = float(pm.get("timer", pm.get("cooldown", 0.0 if avail else (10.0 if i < 6 else 4.0))))
                        pads_arr[i] = 1.0 if avail else 0.0
                        pcd_arr[i] = 0.0 if avail else max(0.0, timer)
                else:
                    pads_arr = (np.asarray(pads_raw, dtype=np.float32) > 0.5).astype(np.float32)
                    max_cd = np.where(np.arange(N_PADS) < 6, BIG_PAD_COOLDOWN, SMALL_PAD_COOLDOWN).astype(np.float32)
                    pcd_arr = (1.0 - pads_arr) * max_cd

            if prev_line_emitted >= 0 and line_idx > prev_line_emitted + 1:
                segment_id += 1
            prev_line_emitted = line_idx

            frames.append(ReplayFrame(
                frame_index=line_idx,
                time=t,
                delta=dt,
                ball_pos=bp,
                ball_vel=bv,
                ball_ang=ba,
                cars=car_frames,
                pads=pads_arr,
                pad_cooldowns=pcd_arr,
                segment_id=segment_id,
            ))

    return ParsedReplay(
        source=source,
        frames=frames,
        goal_times=sorted(goal_times),
        goal_frames=sorted(goal_frames),
        team_size=team_size,
        metadata={"format": "jsonl"},
    )


def parse_replay_file(path: str | os.PathLike, *, rrrocket_path: str | os.PathLike | None = None) -> ParsedReplay:
    """Parse a raw Rocket League ``.replay`` file by invoking ``rrrocket -n``."""
    data = _run_rrrocket(path, rrrocket_path=rrrocket_path)
    parsed = parse_boxcars_json(data)
    parsed.source = os.fspath(path)
    parsed.metadata["format"] = "replay"
    return parsed


def load_replay(path: str | os.PathLike, *, rrrocket_path: str | os.PathLike | None = None) -> ParsedReplay:
    """Auto-detect and parse a ``.json`` (boxcars/rrrocket), ``.replay``, or ``.jsonl``/``.ndjson`` file."""
    p = os.fspath(path)
    ext = os.path.splitext(p)[1].lower()
    if ext == ".json":
        return parse_boxcars_json(p)
    if ext == ".replay":
        return parse_replay_file(p, rrrocket_path=rrrocket_path)
    if ext in (".jsonl", ".ndjson"):
        return parse_jsonl_recording(p)
    raise ValueError(f"Unsupported replay file extension {ext!r} for {p!r}; expected .json, .replay, or .jsonl")


def discover_replay_files(
    replays_or_dir: str | os.PathLike | Sequence[str | os.PathLike],
) -> list[str]:
    """Resolve a file path, directory, or list of paths into sorted supported replay files."""
    supported = {".json", ".replay", ".jsonl", ".ndjson"}
    items = [replays_or_dir] if isinstance(replays_or_dir, (str, os.PathLike)) else list(replays_or_dir)
    found: list[str] = []
    for item in items:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Replay input path does not exist: {p}")
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in supported:
                    found.append(str(child))
        else:
            found.append(str(p))
    if not found:
        raise FileNotFoundError(f"No supported replay files (.json, .replay, .jsonl) found in {replays_or_dir!r}")
    return found


# ------------------------------------------------------------------------------ smart event filtering
def _normalize_filter_mode(filter_mode: str) -> str:
    mode = str(filter_mode).strip().lower()
    if mode not in VALID_FILTER_MODES:
        raise ValueError(f"Unknown filter_mode {filter_mode!r}; expected one of {VALID_FILTER_MODES}")
    return mode


def frame_event_tags(frame: ReplayFrame, *, goal_times: Sequence[float] = ()) -> dict[str, bool]:
    """Compute boolean event tags for a single ``ReplayFrame``."""
    bp = frame.ball_pos
    bv = frame.ball_vel
    ball_speed = float(np.linalg.norm(bv))

    # Kickoff: ball resting at midfield origin (matches replay_starts.auto_tag_states)
    kickoff = (
        abs(float(bp[0])) < 50.0
        and abs(float(bp[1])) < 50.0
        and float(bp[2]) < 130.0
        and ball_speed < 50.0
    )

    # Aerial: ball elevated at z >= 300 uu
    aerial = float(bp[2]) >= 300.0

    # High-speed play: ball speed >= 1500 uu/s
    high_speed = ball_speed >= 1500.0

    # Goal lead-up: last 3.0 seconds strictly before a goal
    t = frame.time
    goal_leadup = any(0.0 < (gt - t) <= 3.0 for gt in goal_times)

    # Save: ball heading toward own net near goal line
    def _heading_to_net(y_sign: float) -> bool:
        # y_sign = -1 for Blue net (-5120), +1 for Orange net (+5120)
        by = float(bp[1]) * y_sign
        bvy = float(bv[1]) * y_sign
        if by < 3000.0 or bvy <= 200.0 or abs(float(bp[0])) >= 2200.0:
            return False
        t_goal = max(0.0, min(3.0, (BACK_WALL_Y - by) / max(bvy, 1.0)))
        x_at_goal = abs(float(bp[0]) + float(bv[0]) * t_goal)
        target_team = 0 if y_sign < 0 else 1
        has_defender = any(
            (c.team == target_team) and (float(c.pos[1]) * y_sign > 2500.0) and (not c.is_demoed)
            for c in frame.cars
        )
        return has_defender or x_at_goal < 1400.0

    save = _heading_to_net(-1.0) or _heading_to_net(1.0)

    return {
        "all": True,
        "kickoff": kickoff,
        "aerial": aerial,
        "goal_leadup": goal_leadup,
        "save": save,
        "high_speed": high_speed,
    }


def frame_matches_filter(
    frame: ReplayFrame,
    filter_mode: str = "all",
    *,
    goal_times: Sequence[float] = (),
) -> bool:
    """Return True if ``frame`` matches ``filter_mode``."""
    mode = _normalize_filter_mode(filter_mode)
    if mode == "all":
        return True
    return frame_event_tags(frame, goal_times=goal_times)[mode]


# ------------------------------------------------------------------------------ state & observation builders
def frame_to_state_row(frame: ReplayFrame) -> np.ndarray:
    """Pack a ``ReplayFrame`` into one EclipseRL simulator state row ``[BALL_W + C * CAR_W + N_PADS]``."""
    c_count = len(frame.cars)
    row = np.zeros(BALL_W + c_count * CAR_W + N_PADS, dtype=np.float32)

    bp = frame.ball_pos.copy()
    bp[0] = float(np.clip(bp[0], -SIDE_WALL_X + BALL_RADIUS, SIDE_WALL_X - BALL_RADIUS))
    bp[1] = float(np.clip(bp[1], -BACK_WALL_Y + BALL_RADIUS, BACK_WALL_Y - BALL_RADIUS))
    bp[2] = float(np.clip(bp[2], BALL_RADIUS * 0.5, CEILING_Z - BALL_RADIUS))
    row[0:3] = bp
    row[3:6] = frame.ball_vel
    row[6:9] = frame.ball_ang

    for i, car in enumerate(frame.cars):
        off = BALL_W + i * CAR_W
        cp = car.pos.copy()
        cp[0] = float(np.clip(cp[0], -SIDE_WALL_X + 60.0, SIDE_WALL_X - 60.0))
        cp[1] = float(np.clip(cp[1], -BACK_WALL_Y + 60.0, BACK_WALL_Y - 60.0))
        cp[2] = float(np.clip(cp[2], 0.0, CEILING_Z - 40.0))
        row[off + 0:off + 3] = cp
        row[off + 3:off + 6] = car.vel
        row[off + 6:off + 9] = car.ang
        row[off + 9:off + 12] = car.forward
        row[off + 12:off + 15] = car.up
        row[off + 15] = float(np.clip(car.boost, 0.0, 100.0))
        row[off + 16] = 1.0 if car.on_ground else 0.0
        row[off + 17] = 1.0 if car.has_flip else 0.0
        row[off + 18] = 1.0 if car.is_demoed else 0.0
        row[off + 19] = float(car.team)
        row[off + 20] = 1.0 if car.touched else 0.0
        row[off + 21] = 1.0 if car.supersonic else 0.0

    row[BALL_W + c_count * CAR_W:] = frame.pads
    return row


def _frames_to_state_and_ext(frames: Sequence[ReplayFrame], obs_kind: str) -> tuple[State | StateExt, int]:
    """Convert a uniform-car-count batch of ``ReplayFrame``s into CPU ``State`` or ``StateExt``."""
    n = len(frames)
    c = len(frames[0].cars)
    n_blue = sum(1 for car in frames[0].cars if car.team == 0)

    raw = np.stack([frame_to_state_row(f) for f in frames], axis=0)
    raw_t = torch.from_numpy(raw)
    s_std = State.from_tensor(raw_t, c)
    if obs_kind == "default":
        return s_std, n_blue

    # Build StateExt with exact timers & continuous pad cooldowns
    has_jumped = np.zeros((n, c), dtype=np.float32)
    is_jumping = np.zeros((n, c), dtype=np.float32)
    is_flipping = np.zeros((n, c), dtype=np.float32)
    air_time = np.zeros((n, c), dtype=np.float32)
    jump_time = np.zeros((n, c), dtype=np.float32)
    flip_time = np.zeros((n, c), dtype=np.float32)
    handbrake_val = np.zeros((n, c), dtype=np.float32)
    pad_cd = np.zeros((n, N_PADS), dtype=np.float32)

    for i, f in enumerate(frames):
        pad_cd[i] = f.pad_cooldowns
        for j, car in enumerate(f.cars):
            has_jumped[i, j] = car.has_jumped
            is_jumping[i, j] = car.is_jumping
            is_flipping[i, j] = car.is_flipping
            air_time[i, j] = car.air_time_since_jump
            jump_time[i, j] = car.jump_time
            flip_time[i, j] = car.flip_time
            handbrake_val[i, j] = car.handbrake_val

    z_car = torch.zeros(n, c, dtype=torch.float32)
    s_ext = StateExt(
        ball_pos=s_std.ball_pos,
        ball_vel=s_std.ball_vel,
        ball_ang=s_std.ball_ang,
        car_pos=s_std.car_pos,
        car_vel=s_std.car_vel,
        car_ang=s_std.car_ang,
        car_forward=s_std.car_forward,
        car_up=s_std.car_up,
        boost=s_std.boost,
        on_ground=s_std.on_ground,
        has_flip=s_std.has_flip,
        is_demoed=s_std.is_demoed,
        team=s_std.team,
        touched=s_std.touched,
        supersonic=s_std.supersonic,
        pads=s_std.pads,
        has_jumped=torch.from_numpy(has_jumped),
        has_double_jumped=z_car,
        has_flipped=z_car,
        is_flipping=torch.from_numpy(is_flipping),
        is_jumping=torch.from_numpy(is_jumping),
        air_time_since_jump=torch.from_numpy(air_time),
        jump_time=torch.from_numpy(jump_time),
        flip_time=torch.from_numpy(flip_time),
        handbrake_val=torch.from_numpy(handbrake_val),
        supersonic_time=z_car,
        boosting_time=z_car,
        demo_respawn_timer=z_car,
        world_contact=s_std.on_ground,
        world_contact_normal=torch.zeros(n, c, 3, dtype=torch.float32),
        wheel_contacts_mask=s_std.on_ground * 15.0,
        flip_rel_torque=torch.zeros(n, c, 2, dtype=torch.float32),
        last_jump=z_car,
        pad_cooldowns=torch.from_numpy(pad_cd),
    )
    return s_ext, n_blue


# ------------------------------------------------------------------------------ direct output builders
def export_start_pool(
    replays_or_dir: str | os.PathLike | Sequence[str | os.PathLike],
    out_npz: str | os.PathLike,
    *,
    filter_mode: str = "all",
    team_size: int | None = None,
    stride: int = 10,
    max_states: int = 100_000,
    rrrocket_path: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Import replays and export an ``.npz`` state pool directly loadable by ``ReplayStartPool.load``.

    Args:
        replays_or_dir: Single file, directory, or list of replay files (``.json``, ``.replay``, ``.jsonl``).
        out_npz: Output ``.npz`` file path.
        filter_mode: One of ``'all'``, ``'kickoff'``, ``'aerial'``, ``'goal_leadup'``, ``'save'``, ``'high_speed'``.
        team_size: Optional required team size (1, 2, or 3 -> ``2 * team_size`` cars). Auto-inferred if ``None``.
        stride: Keep every ``stride``-th matching frame per replay (>= 1).
        max_states: Maximum number of states to export (>= 1).
        rrrocket_path: Optional path to the ``rrrocket`` executable when importing raw ``.replay`` files.

    Returns:
        Summary dictionary with ``out_npz``, ``n_states``, ``n_cars``, ``state_dim``, ``filter_mode``,
        ``tag_counts``, and ``files_processed``.
    """
    mode = _normalize_filter_mode(filter_mode)
    stride = max(1, int(stride))
    max_states = max(1, int(max_states))
    if team_size is not None and int(team_size) < 1:
        raise ValueError(f"team_size must be >= 1, got {team_size}")

    files = discover_replay_files(replays_or_dir)
    parsed_list = [load_replay(f, rrrocket_path=rrrocket_path) for f in files]

    # Determine uniform target (n_blue, n_orange) car layout
    if team_size is not None:
        target_counts = (int(team_size), int(team_size))
    else:
        count_hist: dict[tuple[int, int], int] = {}
        for pr in parsed_list:
            for fr in pr.frames:
                nb = sum(1 for c in fr.cars if c.team == 0)
                no = len(fr.cars) - nb
                if nb + no > 0:
                    count_hist[(nb, no)] = count_hist.get((nb, no), 0) + 1
        if not count_hist:
            raise ValueError("No valid active frames with cars found in input replays")
        # Prefer balanced counts (nb == no >= 1) with highest frequency; otherwise highest overall
        balanced = {k: v for k, v in count_hist.items() if k[0] == k[1] and k[0] > 0}
        pool_hist = balanced if balanced else count_hist
        target_counts = max(pool_hist.items(), key=lambda kv: kv[1])[0]

    target_nb, target_no = target_counts
    target_n_cars = target_nb + target_no

    state_rows: list[np.ndarray] = []
    tag_lists: dict[str, list[bool]] = {
        k: [] for k in VALID_FILTER_MODES if k != "all"
    }

    for pr in parsed_list:
        matched_in_replay = 0
        for fr in pr.frames:
            nb = sum(1 for c in fr.cars if c.team == 0)
            no = len(fr.cars) - nb
            if nb != target_nb or no != target_no:
                continue
            if not is_valid_ball_state(fr.ball_pos, fr.ball_vel, fr.ball_ang, strict_arena=True):
                continue
            if not all(
                is_valid_car_state(c.pos, c.vel, c.ang, c.forward, c.up, strict_arena=True)
                for c in fr.cars
            ):
                continue
            tags = frame_event_tags(fr, goal_times=pr.goal_times)
            if mode != "all" and not tags[mode]:
                continue
            if matched_in_replay % stride != 0:
                matched_in_replay += 1
                continue
            matched_in_replay += 1

            row = frame_to_state_row(fr)
            if not np.isfinite(row).all():
                continue
            state_rows.append(row)
            for k in tag_lists:
                tag_lists[k].append(bool(tags[k]))

            if len(state_rows) >= max_states:
                break
        if len(state_rows) >= max_states:
            break

    if not state_rows:
        raise ValueError(
            f"No valid states matched filter_mode={mode!r} (team_counts={target_nb}v{target_no}) "
            f"across {len(files)} file(s)"
        )

    states = np.stack(state_rows, axis=0).astype(np.float32)
    payload: dict[str, np.ndarray] = {"states": states}
    tag_counts: dict[str, int] = {"all": int(states.shape[0])}
    for k, vals in tag_lists.items():
        arr = np.asarray(vals, dtype=bool)
        payload[f"tag_{k}"] = arr
        tag_counts[k] = int(arr.sum())

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), **payload)

    return {
        "out_npz": str(out_path),
        "n_states": int(states.shape[0]),
        "n_cars": int(target_n_cars),
        "n_blue": int(target_nb),
        "n_orange": int(target_no),
        "state_dim": int(states.shape[1]),
        "filter_mode": mode,
        "tag_counts": tag_counts,
        "files_processed": len(files),
    }


def export_bc_dataset(
    replays_or_dir: str | os.PathLike | Sequence[str | os.PathLike],
    out_npz: str | os.PathLike,
    *,
    obs_kind: str = "default",
    max_team_size: int = 3,
    filter_mode: str = "all",
    stride: int = 2,
    max_samples: int = 500_000,
    rrrocket_path: str | os.PathLike | None = None,
) -> dict[str, Any]:
    """Import replays and export a CPU Behavioral Cloning ``.npz`` directly loadable by ``ReplayDataset.from_npz``.

    Computes exact CPU observations matching ``DefaultObs`` or ``ExtObs`` and maps each car's
    8-dim controls to the nearest ``LookupTableAction`` discrete index (``0..89``).

    Args:
        replays_or_dir: Single file, directory, or list of replay files (``.json``, ``.replay``, ``.jsonl``).
        out_npz: Output ``.npz`` file path.
        obs_kind: ``'default'`` (``DefaultObs``) or ``'ext'`` (``ExtObs``).
        max_team_size: Maximum cars per team for observation padding (default 3 -> 1v1/2v2/3v3).
        filter_mode: One of ``'all'``, ``'kickoff'``, ``'aerial'``, ``'goal_leadup'``, ``'save'``, ``'high_speed'``.
        stride: Frame stride per replay (>= 1).
        max_samples: Maximum number of per-car samples to export (>= 1).
        rrrocket_path: Optional path to the ``rrrocket`` executable when importing raw ``.replay`` files.

    Returns:
        Summary dictionary with ``out_npz``, ``n_samples``, ``obs_dim``, ``obs_kind``, ``filter_mode``,
        ``files_processed``.
    """
    mode = _normalize_filter_mode(filter_mode)
    kind = str(obs_kind).strip().lower()
    if kind not in VALID_OBS_KINDS:
        raise ValueError(f"Unknown obs_kind {obs_kind!r}; expected one of {VALID_OBS_KINDS}")
    max_team = int(max_team_size)
    if max_team < 1:
        raise ValueError(f"max_team_size must be >= 1, got {max_team_size}")
    stride = max(1, int(stride))
    max_samples = max(1, int(max_samples))

    files = discover_replay_files(replays_or_dir)
    obs_builder = (
        ExtObs(max_team_size=max_team, device="cpu")
        if kind == "ext"
        else DefaultObs(max_team_size=max_team, device="cpu")
    )
    action_parser = LookupTableAction(device="cpu")

    obs_chunks: list[np.ndarray] = []
    ctl_chunks: list[np.ndarray] = []
    done_chunks: list[np.ndarray] = []
    total_samples = 0

    for fpath in files:
        if total_samples >= max_samples:
            break
        pr = load_replay(fpath, rrrocket_path=rrrocket_path)
        if not pr.frames:
            continue

        # Track previous action per actor across active frames; reset on segment change
        prev_ctl_by_actor: dict[int, np.ndarray] = {}
        last_seg: int | None = None

        # Group contiguous frames with identical (n_blue, n_orange) for vectorized CPU obs building
        sel_frames: list[ReplayFrame] = []
        sel_prev_actions: list[np.ndarray] = []
        sel_cur_controls: list[np.ndarray] = []
        sel_active_masks: list[np.ndarray] = []
        sel_segments: list[int] = []

        matched_in_replay = 0
        for fr in pr.frames:
            if last_seg is not None and fr.segment_id != last_seg:
                prev_ctl_by_actor.clear()
            last_seg = fr.segment_id

            nb = sum(1 for c in fr.cars if c.team == 0)
            no = len(fr.cars) - nb
            if nb > max_team or no > max_team or (nb + no) == 0:
                continue

            cur_ctls = np.stack([c.controls for c in fr.cars], axis=0).astype(np.float32)  # [C, 8]
            prev_ctls = np.stack(
                [prev_ctl_by_actor.get(c.actor_id, np.zeros(8, dtype=np.float32)) for c in fr.cars],
                axis=0,
            ).astype(np.float32)

            # Always update previous controls along the timeline even for skipped stride/filter frames
            for c in fr.cars:
                prev_ctl_by_actor[c.actor_id] = c.controls.copy()

            if not frame_matches_filter(fr, mode, goal_times=pr.goal_times):
                continue
            if matched_in_replay % stride != 0:
                matched_in_replay += 1
                continue
            matched_in_replay += 1

            # Keep non-demoed cars as BC supervision targets
            active_mask = np.array([not c.is_demoed for c in fr.cars], dtype=bool)
            if not active_mask.any():
                continue

            sel_frames.append(fr)
            sel_prev_actions.append(prev_ctls)
            sel_cur_controls.append(cur_ctls)
            sel_active_masks.append(active_mask)
            sel_segments.append(fr.segment_id)

        if not sel_frames:
            continue

        # Process in uniform (n_blue, n_orange) runs
        run_start = 0
        while run_start < len(sel_frames) and total_samples < max_samples:
            f0 = sel_frames[run_start]
            nb0 = sum(1 for c in f0.cars if c.team == 0)
            c0 = len(f0.cars)
            run_end = run_start + 1
            while run_end < len(sel_frames):
                fr_e = sel_frames[run_end]
                nb_e = sum(1 for c in fr_e.cars if c.team == 0)
                if nb_e != nb0 or len(fr_e.cars) != c0:
                    break
                run_end += 1

            batch_frames = sel_frames[run_start:run_end]
            batch_prev = torch.from_numpy(np.stack(sel_prev_actions[run_start:run_end], axis=0))  # [T, C, 8]
            batch_cur = np.stack(sel_cur_controls[run_start:run_end], axis=0)  # [T, C, 8]
            batch_mask = np.stack(sel_active_masks[run_start:run_end], axis=0)  # [T, C]
            batch_segs = sel_segments[run_start:run_end]

            # Build per-step done flags (1.0 on last frame of a segment or end of replay)
            t_len = len(batch_frames)
            step_dones = np.zeros((t_len, c0), dtype=np.float32)
            for ti in range(t_len):
                is_last = (ti == t_len - 1) or (batch_segs[ti] != batch_segs[ti + 1])
                if is_last:
                    step_dones[ti, :] = 1.0

            state_obj, n_blue = _frames_to_state_and_ext(batch_frames, kind)
            with torch.no_grad():
                obs_flat = obs_builder(state_obj, batch_prev, n_blue=n_blue).cpu().numpy().astype(np.float32)

            flat_mask = batch_mask.reshape(-1)
            obs_sel = obs_flat[flat_mask]
            ctl_sel = batch_cur.reshape(-1, 8)[flat_mask]
            done_sel = step_dones.reshape(-1)[flat_mask]

            finite = np.isfinite(obs_sel).all(axis=1) & np.isfinite(ctl_sel).all(axis=1)
            obs_sel = obs_sel[finite]
            ctl_sel = ctl_sel[finite]
            done_sel = done_sel[finite]

            if obs_sel.shape[0] > 0:
                rem = max_samples - total_samples
                if obs_sel.shape[0] > rem:
                    obs_sel = obs_sel[:rem]
                    ctl_sel = ctl_sel[:rem]
                    done_sel = done_sel[:rem]
                obs_chunks.append(obs_sel)
                ctl_chunks.append(ctl_sel)
                done_chunks.append(done_sel)
                total_samples += int(obs_sel.shape[0])

            run_start = run_end

    if not obs_chunks:
        raise ValueError(f"No valid BC samples matched filter_mode={mode!r} across {len(files)} file(s)")

    obs_all = np.concatenate(obs_chunks, axis=0).astype(np.float32)
    ctl_all = np.concatenate(ctl_chunks, axis=0).astype(np.float32)
    dones_all = np.concatenate(done_chunks, axis=0).astype(np.float32)

    with torch.no_grad():
        actions_all = controls_to_action_indices(ctl_all, action_parser).cpu().numpy().astype(np.int64)

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        obs=obs_all,
        actions=actions_all,
        controls=ctl_all,
        dones=dones_all,
    )

    return {
        "out_npz": str(out_path),
        "n_samples": int(obs_all.shape[0]),
        "obs_dim": int(obs_all.shape[1]),
        "obs_kind": kind,
        "max_team_size": max_team,
        "filter_mode": mode,
        "files_processed": len(files),
    }


__all__ = [
    "RRROCKET_INSTALL_URL",
    "VALID_FILTER_MODES",
    "VALID_OBS_KINDS",
    "RrrocketNotFoundError",
    "CarFrame",
    "ReplayFrame",
    "ParsedReplay",
    "quat_to_forward_up",
    "euler_to_forward_up",
    "find_rrrocket",
    "is_valid_ball_state",
    "is_valid_car_state",
    "parse_boxcars_json",
    "parse_replay_file",
    "parse_jsonl_recording",
    "load_replay",
    "discover_replay_files",
    "frame_event_tags",
    "frame_matches_filter",
    "frame_to_state_row",
    "export_start_pool",
    "export_bc_dataset",
]
