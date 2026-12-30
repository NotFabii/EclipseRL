"""Python binding of the EclipseRL GPU simulator (ctypes, zero-copy torch tensors on the GPU)."""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass, field
import math

import torch

BALL_W = 9
CAR_W = 22
CAR_EXT_W = 42
PADS_W = 34
CTL_W = 8
N_PADS = 34
LIB_VERSION = 7     # esim_version() of the library this file belongs to

BODY_OCTANE = 0
BODY_DOMINUS = 1
BODY_PLANK = 2
BODY_BREAKOUT = 3
BODY_HYBRID = 4
BODY_MERC = 5

BODIES: dict[str, int] = {
    "octane": BODY_OCTANE,
    "dominus": BODY_DOMINUS,
    "plank": BODY_PLANK,
    "breakout": BODY_BREAKOUT,
    "hybrid": BODY_HYBRID,
    "merc": BODY_MERC,
}

MODE_SOCCAR = 0
MODE_HEATSEEKER = 1
MODE_HOOPS = 2
MODE_SNOWDAY = 3
MODE_DROPSHOT = 4
MODE_RUMBLE = 5
MODE_CUSTOM = 6

MODES: dict[str, int] = {
    "soccar": MODE_SOCCAR,
    "heatseeker": MODE_HEATSEEKER,
    "hoops": MODE_HOOPS,
    "snowday": MODE_SNOWDAY,
    "dropshot": MODE_DROPSHOT,
    "rumble": MODE_RUMBLE,
    "custom": MODE_CUSTOM,
}

DEMO_NORMAL = 0
DEMO_ON_CONTACT = 1
DEMO_DISABLED = 2

PWR_NONE = 0
PWR_SPIKES = 1
PWR_PLUNGER = 2
PWR_HAYMAKER = 3
PWR_BOOT = 4
PWR_MAGNET = 5
PWR_GRAPPLE = 6
PWR_DISRUPTOR = 7
PWR_FREEZER = 8
PWR_POWER_HITTER = 9
PWR_SWAPPER = 10
PWR_TORNADO = 11

POWERUPS: dict[int, str] = {
    PWR_NONE: "none",
    PWR_SPIKES: "spikes",
    PWR_PLUNGER: "plunger",
    PWR_HAYMAKER: "haymaker",
    PWR_BOOT: "boot",
    PWR_MAGNET: "magnet",
    PWR_GRAPPLE: "grapple",
    PWR_DISRUPTOR: "disruptor",
    PWR_FREEZER: "freezer",
    PWR_POWER_HITTER: "power_hitter",
    PWR_SWAPPER: "swapper",
    PWR_TORNADO: "tornado",
}

DROPSHOT_TILES = 140


def _build_dropshot_tile_positions() -> torch.Tensor:
    dx = 768.0
    dy = dx * math.sqrt(3.0) * 0.5
    row_counts = (13, 12, 11, 10, 9, 8, 7)
    pts = []
    for side in (0, 1):
        sgn = -1.0 if side == 0 else 1.0
        for r, cnt in enumerate(row_counts):
            cy = sgn * (r + 0.5) * dy
            for c in range(cnt):
                cx = (c - 0.5 * (cnt - 1)) * dx
                pts.append((cx, cy))
    return torch.tensor(pts, dtype=torch.float32)


DROPSHOT_TILE_POSITIONS = _build_dropshot_tile_positions()


class _EsimMutators(ctypes.Structure):
    _fields_ = [
        ("gravity", ctypes.c_float),
        ("ball_radius", ctypes.c_float),
        ("ball_restitution", ctypes.c_float),
        ("ball_max_speed", ctypes.c_float),
        ("boost_strength", ctypes.c_float),
        ("boost_recharge", ctypes.c_float),
        ("infinite_boost", ctypes.c_int32),
        ("demo_mode", ctypes.c_int32),
        ("car_max_speed", ctypes.c_float),
    ]


@dataclass
class Mutators:
    """Physics mutators supported across all game modes on GPU."""
    gravity: float = -650.0
    ball_radius: float = 91.24999
    ball_restitution: float = 0.6
    ball_max_speed: float = 6000.0
    boost_strength: float = 1.0
    boost_recharge: float = 0.0
    infinite_boost: bool = False
    demo_mode: int = DEMO_NORMAL        # 0=normal, 1=on_contact, 2=disabled
    car_max_speed: float = 2300.0

    @classmethod
    def for_mode(cls, mode: int | str) -> "Mutators":
        mid = _resolve_mode(mode)
        if mid == MODE_HOOPS:
            return cls(ball_radius=96.3831, ball_restitution=0.665)
        if mid == MODE_SNOWDAY:
            return cls(ball_radius=114.25, ball_restitution=0.1)
        if mid == MODE_DROPSHOT:
            return cls(ball_radius=100.2565, boost_recharge=10.0)
        return cls()

    def to_ctypes(self) -> _EsimMutators:
        return _EsimMutators(
            gravity=float(self.gravity),
            ball_radius=float(self.ball_radius),
            ball_restitution=float(self.ball_restitution),
            ball_max_speed=float(self.ball_max_speed),
            boost_strength=float(self.boost_strength),
            boost_recharge=float(self.boost_recharge),
            infinite_boost=1 if self.infinite_boost else 0,
            demo_mode=int(self.demo_mode),
            car_max_speed=float(self.car_max_speed),
        )


@dataclass
class SimConfig:
    """High-level configuration bundle for creating a Sim instance."""
    mode: str | int = "soccar"
    mutators: Mutators | None = None
    body: int | str = "octane"
    tick_skip: int = 8
    arena_path: str | None = None
    match_length_s: float = 0.0

# Boost pad positions in the order the simulator reports them (Unreal units). Big pads first.
PAD_POSITIONS = torch.tensor([
    (-3584, 0, 73), (3584, 0, 73), (-3072, 4096, 73), (3072, 4096, 73), (-3072, -4096, 73), (3072, -4096, 73),
    (0, -4240, 70), (-1792, -4184, 70), (1792, -4184, 70), (-940, -3308, 70), (940, -3308, 70),
    (0, -2816, 70), (-3584, -2484, 70), (3584, -2484, 70), (-1788, -2302, 70), (1788, -2302, 70),
    (-2048, -1036, 70), (0, -1024, 70), (2048, -1036, 70), (-1024, 0, 70), (1024, 0, 70),
    (-2048, 1036, 70), (0, 1024, 70), (2048, 1036, 70), (-1788, 2302, 70), (1788, 2302, 70),
    (-3584, 2484, 70), (3584, 2484, 70), (0, 2816, 70), (-940, 3308, 70), (940, 3308, 70),
    (-1792, 4184, 70), (1792, 4184, 70), (0, 4240, 70)], dtype=torch.float32)


def _load_library() -> ctypes.CDLL:
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")
    name = "eclipse_sim.dll" if sys.platform == "win32" else "libeclipse_sim.so"
    path = os.path.join(here, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found - build the simulator first (build.ps1 / build.sh)")
    lib = ctypes.CDLL(path)
    vp, i32, u32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
    lib.esim_last_error.restype = ctypes.c_char_p
    lib.esim_version.restype = i32
    lib.esim_arena_load.argtypes = [ctypes.c_char_p]
    lib.esim_arena_load.restype = vp
    lib.esim_arena_free.argtypes = [vp]
    lib.esim_create.argtypes = [vp, i32, i32, i32, u32]
    lib.esim_create.restype = vp
    if hasattr(lib, "esim_create_asym"):
        lib.esim_create_asym.argtypes = [vp, i32, i32, i32, i32, u32]
        lib.esim_create_asym.restype = vp
    lib.esim_free.argtypes = [vp]
    lib.esim_state_width.argtypes = [i32]
    lib.esim_state_width.restype = i32
    for fn in (lib.esim_reset, lib.esim_step, lib.esim_export):
        fn.restype = i32
    lib.esim_reset.argtypes = [vp, vp, vp]
    lib.esim_step.argtypes = [vp, vp, vp, vp]
    lib.esim_export.argtypes = [vp, vp, vp]
    if lib.esim_version() < LIB_VERSION:
        raise RuntimeError(f"{path} is from an older version - build the simulator again (build.ps1 / build.sh)")
    for fn in (lib.esim_set_body, lib.esim_set_state, lib.esim_transition, lib.esim_predict_ball):
        fn.restype = i32
    lib.esim_set_body.argtypes = [vp, i32]
    lib.esim_set_state.argtypes = [vp, vp, vp, vp]
    lib.esim_transition.argtypes = [vp, vp, vp, vp, vp, vp, i32, i32, vp]
    lib.esim_predict_ball.argtypes = [vp, vp, vp, i32, i32, vp]
    lib.esim_state_ext_width.argtypes = [i32]
    lib.esim_state_ext_width.restype = i32
    for fn in (lib.esim_export_ext, lib.esim_set_state_ext, lib.esim_step_latency, lib.esim_transition_latency):
        fn.restype = i32
    lib.esim_export_ext.argtypes = [vp, vp, vp]
    lib.esim_set_state_ext.argtypes = [vp, vp, vp, vp]
    lib.esim_step_latency.argtypes = [vp, vp, vp, i32, vp, vp]
    lib.esim_transition_latency.argtypes = [vp, vp, vp, i32, vp, vp, vp, vp, i32, i32, vp]
    for fn in (lib.esim_step_latency_freeze, lib.esim_predict_ball_live):
        fn.restype = i32
    lib.esim_step_latency_freeze.argtypes = [vp, vp, vp, i32, vp, vp, vp]
    lib.esim_predict_ball_live.argtypes = [vp, vp, vp, i32, i32, vp]
    if hasattr(lib, "esim_ppo_loss"):
        lib.esim_ppo_loss.restype = i32
        lib.esim_ppo_loss.argtypes = [vp, i32, vp, vp, vp, vp, vp, vp, i32, i32, i32, vp, vp, vp, vp]
    if hasattr(lib, "esim_sample_logits"):
        lib.esim_sample_logits.restype = i32
        lib.esim_sample_logits.argtypes = [vp, i32, vp, i32, i32, vp, vp, vp]
    if hasattr(lib, "esim_default_obs"):
        lib.esim_default_obs.restype = i32
        lib.esim_default_obs.argtypes = [vp, vp, vp, vp, i32, i32, i32, i32, vp, vp]
    if hasattr(lib, "esim_default_reward"):
        f32 = ctypes.c_float
        lib.esim_default_reward.restype = i32
        lib.esim_default_reward.argtypes = [vp, vp, i32, i32, i32, f32, f32, f32, f32, f32, vp, vp, vp]
    if hasattr(lib, "esim_rmsnorm_fwd"):
        f32 = ctypes.c_float
        lib.esim_rmsnorm_fwd.restype = i32
        lib.esim_rmsnorm_fwd.argtypes = [vp, i32, vp, f32, i32, i32, vp, vp, vp]
    if hasattr(lib, "esim_rmsnorm_bwd"):
        lib.esim_rmsnorm_bwd.restype = i32
        lib.esim_rmsnorm_bwd.argtypes = [vp, vp, i32, vp, vp, i32, i32, vp, vp, vp, vp]
    if hasattr(lib, "esim_arena_load_mode"):
        lib.esim_arena_load_mode.argtypes = [ctypes.c_char_p, i32]
        lib.esim_arena_load_mode.restype = vp
    if hasattr(lib, "esim_create_mode"):
        lib.esim_create_mode.argtypes = [vp, i32, i32, i32, i32, u32, i32, vp]
        lib.esim_create_mode.restype = vp
    if hasattr(lib, "esim_set_mutators"):
        lib.esim_set_mutators.argtypes = [vp, vp]
        lib.esim_set_mutators.restype = i32
    if hasattr(lib, "esim_set_use_item_buf"):
        lib.esim_set_use_item_buf.argtypes = [vp, vp]
        lib.esim_set_use_item_buf.restype = i32
    if hasattr(lib, "esim_export_mode_state"):
        lib.esim_export_mode_state.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp]
        lib.esim_export_mode_state.restype = i32
    if hasattr(lib, "esim_set_dropshot_state"):
        lib.esim_set_dropshot_state.argtypes = [vp, vp, vp, vp, vp, vp]
        lib.esim_set_dropshot_state.restype = i32
    if hasattr(lib, "esim_set_rumble_state"):
        lib.esim_set_rumble_state.argtypes = [vp, vp, vp, vp, vp, vp]
        lib.esim_set_rumble_state.restype = i32
    if hasattr(lib, "esim_arena_load_custom"):
        lib.esim_arena_load_custom.argtypes = [ctypes.c_char_p]
        lib.esim_arena_load_custom.restype = vp
    if hasattr(lib, "esim_arena_get_custom_info"):
        lib.esim_arena_get_custom_info.argtypes = [vp, vp, vp, vp, vp, vp, vp]
        lib.esim_arena_get_custom_info.restype = i32
    if hasattr(lib, "esim_set_match_length"):
        lib.esim_set_match_length.argtypes = [vp, ctypes.c_float]
        lib.esim_set_match_length.restype = i32
    if hasattr(lib, "esim_export_match_state"):
        lib.esim_export_match_state.argtypes = [vp, vp, vp, vp, vp, vp, vp]
        lib.esim_export_match_state.restype = i32
    if hasattr(lib, "esim_set_match_state"):
        lib.esim_set_match_state.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp]
        lib.esim_set_match_state.restype = i32
    return lib


_lib: ctypes.CDLL | None = None
_arenas: dict[tuple, int] = {}


def _get_lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        _lib = _load_library()
    return _lib


def _try_get_lib() -> ctypes.CDLL | None:
    try:
        return _get_lib()
    except Exception:
        return None


def has_fused_ppo() -> bool:
    lib = _try_get_lib()
    return bool(lib is not None and hasattr(lib, "esim_ppo_loss") and hasattr(lib, "esim_sample_logits"))


def has_fused_env() -> bool:
    lib = _try_get_lib()
    return bool(lib is not None and hasattr(lib, "esim_default_obs") and hasattr(lib, "esim_default_reward"))


def has_fused_rmsnorm() -> bool:
    lib = _try_get_lib()
    return bool(lib is not None and hasattr(lib, "esim_rmsnorm_fwd") and hasattr(lib, "esim_rmsnorm_bwd"))


def fused_ppo_loss(logits: torch.Tensor, act: torch.Tensor, logp_old: torch.Tensor, adv: torch.Tensor,
                   val: torch.Tensor, ret: torch.Tensor, hyper: torch.Tensor,
                   dlogits: torch.Tensor, dval: torch.Tensor, row_losses: torch.Tensor,
                   total_b: int = 0) -> None:
    """Single-pass CUDA discrete PPO loss + analytical backward into preallocated (dlogits, dval, row_losses)."""
    lib = _get_lib()
    B, A = logits.shape
    bf16 = 1 if logits.dtype == torch.bfloat16 else 0
    stream = ctypes.c_void_p(torch.cuda.current_stream(logits.device).cuda_stream)
    with torch.cuda.device(logits.device):
        _check(lib.esim_ppo_loss(
            ctypes.c_void_p(logits.data_ptr()), bf16,
            ctypes.c_void_p(act.data_ptr()), ctypes.c_void_p(logp_old.data_ptr()),
            ctypes.c_void_p(adv.data_ptr()), ctypes.c_void_p(val.data_ptr()),
            ctypes.c_void_p(ret.data_ptr()), ctypes.c_void_p(hyper.data_ptr()),
            B, A, int(total_b),
            ctypes.c_void_p(dlogits.data_ptr()), ctypes.c_void_p(dval.data_ptr()),
            ctypes.c_void_p(row_losses.data_ptr()), stream) == 0)


def fused_sample_logits(logits: torch.Tensor, u: torch.Tensor | None,
                        act_out: torch.Tensor, logp_out: torch.Tensor) -> None:
    """Single-pass CUDA discrete action sampling (u=None -> deterministic argmax) + log-prob."""
    lib = _get_lib()
    B, A = logits.shape
    bf16 = 1 if logits.dtype == torch.bfloat16 else 0
    u_ptr = ctypes.c_void_p(0) if u is None else ctypes.c_void_p(u.data_ptr())
    stream = ctypes.c_void_p(torch.cuda.current_stream(logits.device).cuda_stream)
    with torch.cuda.device(logits.device):
        _check(lib.esim_sample_logits(
            ctypes.c_void_p(logits.data_ptr()), bf16, u_ptr, B, A,
            ctypes.c_void_p(act_out.data_ptr()), ctypes.c_void_p(logp_out.data_ptr()), stream) == 0)


def fused_default_obs(state: torch.Tensor, prev_action: torch.Tensor, mirror_i32: torch.Tensor,
                      gather_i32: torch.Tensor, n_sims: int, n_cars: int, n_blue: int,
                      max_team: int, out: torch.Tensor) -> None:
    """Single-pass CUDA DefaultObs builder."""
    lib = _get_lib()
    stream = ctypes.c_void_p(torch.cuda.current_stream(state.device).cuda_stream)
    with torch.cuda.device(state.device):
        _check(lib.esim_default_obs(
            ctypes.c_void_p(state.data_ptr()), ctypes.c_void_p(prev_action.data_ptr()),
            ctypes.c_void_p(mirror_i32.data_ptr()), ctypes.c_void_p(gather_i32.data_ptr()),
            int(n_sims), int(n_cars), int(n_blue), int(max_team),
            ctypes.c_void_p(out.data_ptr()), stream) == 0)


def fused_default_reward(final_state: torch.Tensor, goal: torch.Tensor,
                         n_sims: int, n_cars: int, n_blue: int,
                         w_goal: float, w_touch: float, w_vel_to_ball: float,
                         w_ball_to_goal: float, w_face_ball: float,
                         rew_out: torch.Tensor, block_sums: torch.Tensor) -> None:
    """Single-pass CUDA DefaultReward + deterministic per-block term sums."""
    lib = _get_lib()
    stream = ctypes.c_void_p(torch.cuda.current_stream(final_state.device).cuda_stream)
    with torch.cuda.device(final_state.device):
        _check(lib.esim_default_reward(
            ctypes.c_void_p(final_state.data_ptr()), ctypes.c_void_p(goal.data_ptr()),
            int(n_sims), int(n_cars), int(n_blue),
            float(w_goal), float(w_touch), float(w_vel_to_ball),
            float(w_ball_to_goal), float(w_face_ball),
            ctypes.c_void_p(rew_out.data_ptr()), ctypes.c_void_p(block_sums.data_ptr()), stream) == 0)


def fused_rmsnorm_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float,
                      y: torch.Tensor, inv_rms: torch.Tensor | None) -> None:
    """Single-pass CUDA RMSNorm forward (BF16 or FP32 x/y, FP32 weight)."""
    lib = _get_lib()
    B, D = x.shape
    bf16 = 1 if x.dtype == torch.bfloat16 else 0
    inv_ptr = ctypes.c_void_p(0) if inv_rms is None else ctypes.c_void_p(inv_rms.data_ptr())
    stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    with torch.cuda.device(x.device):
        _check(lib.esim_rmsnorm_fwd(
            ctypes.c_void_p(x.data_ptr()), bf16, ctypes.c_void_p(weight.data_ptr()),
            float(eps), int(B), int(D), ctypes.c_void_p(y.data_ptr()), inv_ptr, stream) == 0)


def fused_rmsnorm_bwd(x: torch.Tensor, dy: torch.Tensor, weight: torch.Tensor, inv_rms: torch.Tensor,
                      dx: torch.Tensor, dw_scratch: torch.Tensor, dw_out: torch.Tensor) -> None:
    """Deterministic CUDA RMSNorm backward (BF16 or FP32 x/dy/dx, FP32 weight/dw, zero atomics)."""
    lib = _get_lib()
    B, D = x.shape
    bf16 = 1 if x.dtype == torch.bfloat16 else 0
    stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    with torch.cuda.device(x.device):
        _check(lib.esim_rmsnorm_bwd(
            ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(dy.data_ptr()), bf16,
            ctypes.c_void_p(weight.data_ptr()), ctypes.c_void_p(inv_rms.data_ptr()),
            int(B), int(D), ctypes.c_void_p(dx.data_ptr()),
            ctypes.c_void_p(dw_scratch.data_ptr()), ctypes.c_void_p(dw_out.data_ptr()), stream) == 0)


def _check(ok: bool):
    if not ok:
        raise RuntimeError("eclipse_sim: " + _get_lib().esim_last_error().decode(errors="replace"))


def _resolve_mode(mode: int | str) -> int:
    if isinstance(mode, str):
        key = mode.strip().lower()
        if key not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {list(MODES)}")
        return MODES[key]
    if not (0 <= int(mode) < len(MODES)):
        raise ValueError(f"mode id must be in 0..{len(MODES) - 1}, got {mode}")
    return int(mode)


def _merge_mode_mutators(mode_id: int, mutators: Mutators | None) -> Mutators | None:
    if mutators is None:
        return None
    if mode_id in (MODE_SOCCAR, MODE_HEATSEEKER, MODE_RUMBLE, MODE_CUSTOM):
        return mutators
    base = Mutators.for_mode(mode_id)
    default = Mutators()
    return Mutators(
        gravity=mutators.gravity if mutators.gravity != default.gravity else base.gravity,
        ball_radius=mutators.ball_radius if mutators.ball_radius != default.ball_radius else base.ball_radius,
        ball_restitution=mutators.ball_restitution if mutators.ball_restitution != default.ball_restitution else base.ball_restitution,
        ball_max_speed=mutators.ball_max_speed if mutators.ball_max_speed != default.ball_max_speed else base.ball_max_speed,
        boost_strength=mutators.boost_strength if mutators.boost_strength != default.boost_strength else base.boost_strength,
        boost_recharge=mutators.boost_recharge if mutators.boost_recharge != default.boost_recharge else base.boost_recharge,
        infinite_boost=mutators.infinite_boost if mutators.infinite_boost != default.infinite_boost else base.infinite_boost,
        demo_mode=mutators.demo_mode if mutators.demo_mode != default.demo_mode else base.demo_mode,
        car_max_speed=mutators.car_max_speed if mutators.car_max_speed != default.car_max_speed else base.car_max_speed,
    )


def _arena(mesh_dir: str, mode_id: int = MODE_SOCCAR) -> int:
    """The arena (collision meshes or procedural extra-mode geometry) is loaded once per process, GPU, and mode."""
    # Hoops/Dropshot share procedural geometry if no .cmf folder exists; Soccar-arena modes share soccar meshes.
    arena_kind = mode_id if mode_id in (MODE_HOOPS, MODE_DROPSHOT) else MODE_SOCCAR
    path = os.path.abspath(mesh_dir) if mesh_dir else ""
    if arena_kind == MODE_SOCCAR and not os.path.isdir(path):
        raise FileNotFoundError(f"collision mesh folder not found: {path}")
    key = (path, torch.cuda.current_device(), arena_kind)
    if key not in _arenas:
        lib = _get_lib()
        if arena_kind == MODE_SOCCAR:
            h = lib.esim_arena_load(path.encode())
        else:
            h = lib.esim_arena_load_mode(path.encode(), arena_kind)
        _check(h is not None)
        _arenas[key] = h
    return _arenas[key]


def _arena_custom(arena_dir: str) -> int:
    """Loads a custom folder of .cmf collision meshes + optional arena.json (cached by path, GPU, and arena.json mtime)."""
    path = os.path.abspath(arena_dir) if arena_dir else ""
    if not path or not os.path.isdir(path):
        raise FileNotFoundError(f"custom arena folder not found: {path}")
    json_path = os.path.join(path, "arena.json")
    mtime = os.path.getmtime(json_path) if os.path.isfile(json_path) else 0.0
    key = (path, torch.cuda.current_device(), MODE_CUSTOM, mtime)
    if key not in _arenas:
        lib = _get_lib()
        h = lib.esim_arena_load_custom(path.encode())
        _check(h is not None)
        _arenas[key] = h
    return _arenas[key]


def _arena_custom_info(arena_h: int) -> tuple[tuple[float, float, float], float, bool, torch.Tensor | None]:
    """Reads back (bounds, gravity_z, has_gravity, custom_pad_positions_or_None) for a loaded arena."""
    lib = _get_lib()
    bounds = (ctypes.c_float * 3)()
    grav = ctypes.c_float(0.0)
    has_grav = ctypes.c_int32(0)
    n_pads = ctypes.c_int32(0)
    pad_pos = (ctypes.c_float * (N_PADS * 3))()
    pad_big = (ctypes.c_uint8 * N_PADS)()
    _check(lib.esim_arena_get_custom_info(
        arena_h, ctypes.byref(bounds), ctypes.byref(grav), ctypes.byref(has_grav),
        ctypes.byref(n_pads), ctypes.byref(pad_pos), ctypes.byref(pad_big),
    ) == 0)
    pads_t: torch.Tensor | None = None
    if n_pads.value > 0:
        pts = [(pad_pos[3 * i], pad_pos[3 * i + 1], pad_pos[3 * i + 2]) for i in range(n_pads.value)]
        pads_t = torch.tensor(pts, dtype=torch.float32)
    return (float(bounds[0]), float(bounds[1]), float(bounds[2])), float(grav.value), bool(has_grav.value), pads_t


def _resolve_body(body: int | str) -> int:
    if isinstance(body, str):
        key = body.strip().lower()
        if key not in BODIES:
            raise ValueError(f"Unknown body preset {body!r}; expected one of {list(BODIES)}")
        return BODIES[key]
    if not (0 <= int(body) < len(BODIES)):
        raise ValueError(f"body id must be in 0..{len(BODIES) - 1}, got {body}")
    return int(body)


@dataclass
class State:
    """Views into the exported state tensor (Unreal units, seconds, radians). Shapes: [n_sims, ...]."""
    ball_pos: torch.Tensor      # [N, 3]
    ball_vel: torch.Tensor      # [N, 3]
    ball_ang: torch.Tensor      # [N, 3]
    car_pos: torch.Tensor       # [N, C, 3]
    car_vel: torch.Tensor       # [N, C, 3]
    car_ang: torch.Tensor       # [N, C, 3]
    car_forward: torch.Tensor   # [N, C, 3]
    car_up: torch.Tensor        # [N, C, 3]
    boost: torch.Tensor         # [N, C] 0..100
    on_ground: torch.Tensor     # [N, C] 0/1
    has_flip: torch.Tensor      # [N, C] 0/1 (flip or second jump available)
    is_demoed: torch.Tensor     # [N, C] 0/1
    team: torch.Tensor          # [N, C] 0 = blue, 1 = orange
    touched: torch.Tensor       # [N, C] 0/1, touched the ball during the last step
    supersonic: torch.Tensor    # [N, C] 0/1
    pads: torch.Tensor          # [N, 34] 1 = available
    # Extra-mode views (populated automatically for Dropshot, Heatseeker, and Rumble; None for Soccar)
    tiles: torch.Tensor | None = field(default=None, kw_only=True)           # [N, 140] uint8 Dropshot tile damage (0/1/2)
    ball_charge: torch.Tensor | None = field(default=None, kw_only=True)     # [N] int32 Dropshot ball charge (0/1/2)
    target_team: torch.Tensor | None = field(default=None, kw_only=True)     # [N] int32 Heatseeker target team (-1/0/1)
    powerup: torch.Tensor | None = field(default=None, kw_only=True)         # [N, C] int32 Rumble powerup id (0..11)
    powerup_timer: torch.Tensor | None = field(default=None, kw_only=True)   # [N, C] float32 Rumble timer (s)
    powerup_active: torch.Tensor | None = field(default=None, kw_only=True)  # [N, C] uint8 Rumble active flag (0/1)
    # Match clock & overtime views (populated when match_length_s > 0; None when disabled)
    time_remaining: torch.Tensor | None = field(default=None, kw_only=True)  # [N] float32 regulation seconds remaining
    blue_score: torch.Tensor | None = field(default=None, kw_only=True)      # [N] int32 blue team score
    orange_score: torch.Tensor | None = field(default=None, kw_only=True)    # [N] int32 orange team score
    is_overtime: torch.Tensor | None = field(default=None, kw_only=True)     # [N] uint8 sudden-death overtime flag (0/1)
    match_ended: torch.Tensor | None = field(default=None, kw_only=True)     # [N] uint8 match ended flag (0/1)

    @staticmethod
    def from_tensor(s: torch.Tensor, n_cars: int) -> "State":
        """Views into a state tensor [N, width] as written by the simulator."""
        n, c = s.shape[0], n_cars
        cars = s[:, BALL_W:BALL_W + c * CAR_W].view(n, c, CAR_W)
        st = State(
            ball_pos=s[:, 0:3], ball_vel=s[:, 3:6], ball_ang=s[:, 6:9],
            car_pos=cars[..., 0:3], car_vel=cars[..., 3:6], car_ang=cars[..., 6:9],
            car_forward=cars[..., 9:12], car_up=cars[..., 12:15],
            boost=cars[..., 15], on_ground=cars[..., 16], has_flip=cars[..., 17], is_demoed=cars[..., 18],
            team=cars[..., 19], touched=cars[..., 20], supersonic=cars[..., 21],
            pads=s[:, BALL_W + c * CAR_W:])
        st._raw = s
        return st


@dataclass
class StateExt(State):
    """Extended exported state with full car flags/timers, contacts, and continuous pad cooldowns."""
    has_jumped: torch.Tensor
    has_double_jumped: torch.Tensor
    has_flipped: torch.Tensor
    is_flipping: torch.Tensor
    is_jumping: torch.Tensor
    air_time_since_jump: torch.Tensor
    jump_time: torch.Tensor
    flip_time: torch.Tensor
    handbrake_val: torch.Tensor
    supersonic_time: torch.Tensor
    boosting_time: torch.Tensor
    demo_respawn_timer: torch.Tensor
    world_contact: torch.Tensor
    world_contact_normal: torch.Tensor
    wheel_contacts_mask: torch.Tensor
    flip_rel_torque: torch.Tensor
    last_jump: torch.Tensor
    pad_cooldowns: torch.Tensor

    @staticmethod
    def from_tensor(s: torch.Tensor, n_cars: int) -> "StateExt":
        n, c = s.shape[0], n_cars
        cars = s[:, BALL_W:BALL_W + c * CAR_EXT_W].view(n, c, CAR_EXT_W)
        pcd = s[:, BALL_W + c * CAR_EXT_W:]
        return StateExt(
            ball_pos=s[:, 0:3], ball_vel=s[:, 3:6], ball_ang=s[:, 6:9],
            car_pos=cars[..., 0:3], car_vel=cars[..., 3:6], car_ang=cars[..., 6:9],
            car_forward=cars[..., 9:12], car_up=cars[..., 12:15],
            boost=cars[..., 15], on_ground=cars[..., 16], has_flip=cars[..., 17], is_demoed=cars[..., 18],
            team=cars[..., 19], touched=cars[..., 20], supersonic=cars[..., 21],
            pads=(pcd <= 0.0).float(),
            has_jumped=cars[..., 22], has_double_jumped=cars[..., 23], has_flipped=cars[..., 24],
            is_flipping=cars[..., 25], is_jumping=cars[..., 26],
            air_time_since_jump=cars[..., 27], jump_time=cars[..., 28], flip_time=cars[..., 29],
            handbrake_val=cars[..., 30], supersonic_time=cars[..., 31], boosting_time=cars[..., 32],
            demo_respawn_timer=cars[..., 33], world_contact=cars[..., 34],
            world_contact_normal=cars[..., 35:38], wheel_contacts_mask=cars[..., 38],
            flip_rel_torque=cars[..., 39:41], last_jump=cars[..., 41],
            pad_cooldowns=pcd)


class Sim:
    """A batch of independent Rocket League matches on the GPU.

    Supports all 6 game modes ('soccar', 'heatseeker', 'hoops', 'snowday', 'dropshot', 'rumble'),
    custom physics Mutators, and all 6 official Psyonix car hitbox presets.

    n_cars: 2 (1v1), 4 (2v2) or 6 (3v3) (or asymmetric via n_blue). Cars [0, n_blue) are blue, the rest orange.
    body: 'octane' (default), 'dominus', 'plank', 'breakout', 'hybrid', or 'merc' (or int 0..5).
    One step = tick_skip physics ticks (120 Hz) with fixed controls.
    Controls per car: throttle, steer, pitch, yaw, roll, jump, boost, handbrake (jump/boost/handbrake > 0.5 = pressed),
    plus optional 9th channel `use_item` for Rumble (or separate `use_item` tensor).
    """

    def __init__(self, mesh_dir: str = "", n_sims: int = 1, n_cars: int = 2, tick_skip: int = 8, seed: int = 0,
                 device: str | torch.device = "cuda", body: int | str = "octane", n_blue: int | None = None,
                 mode: int | str = "soccar", mutators: Mutators | None = None,
                 config: SimConfig | None = None, arena_path: str | None = None,
                 match_length_s: float = 0.0):
        if config is not None:
            mode = config.mode
            if mutators is None:
                mutators = config.mutators
            body = config.body
            tick_skip = config.tick_skip
            if arena_path is None:
                arena_path = config.arena_path
            if match_length_s == 0.0:
                match_length_s = config.match_length_s
        self.lib = _get_lib()
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Sim runs on CUDA only")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.match_length_s = float(match_length_s)
        if self.match_length_s < 0.0:
            raise ValueError(f"match_length_s must be >= 0.0, got {match_length_s}")
        self.mode_id = _resolve_mode(mode)
        self.mode = next(k for k, v in MODES.items() if v == self.mode_id)
        use_custom_arena = (arena_path is not None) or (self.mode_id == MODE_CUSTOM)
        custom_dir = arena_path if arena_path is not None else mesh_dir
        self.arena_path: str | None = os.path.abspath(custom_dir) if use_custom_arena and custom_dir else None
        eff_mut = _merge_mode_mutators(self.mode_id, mutators)
        with torch.cuda.device(self.device):
            if use_custom_arena:
                arena_h = _arena_custom(custom_dir)
                bounds, custom_grav, has_grav, custom_pads = _arena_custom_info(arena_h)
                self.arena_bounds = bounds
                self.pad_positions = custom_pads if custom_pads is not None else PAD_POSITIONS
                if has_grav and (mutators is None or mutators.gravity == Mutators().gravity):
                    base_mut = eff_mut if eff_mut is not None else Mutators.for_mode(self.mode_id)
                    eff_mut = Mutators(
                        gravity=custom_grav,
                        ball_radius=base_mut.ball_radius,
                        ball_restitution=base_mut.ball_restitution,
                        ball_max_speed=base_mut.ball_max_speed,
                        boost_strength=base_mut.boost_strength,
                        boost_recharge=base_mut.boost_recharge,
                        infinite_boost=base_mut.infinite_boost,
                        demo_mode=base_mut.demo_mode,
                        car_max_speed=base_mut.car_max_speed,
                    )
            else:
                arena_h = _arena(mesh_dir, self.mode_id)
                bounds, _, _, _ = _arena_custom_info(arena_h)
                self.arena_bounds = bounds
                self.pad_positions = PAD_POSITIONS
            self.mutators = eff_mut if eff_mut is not None else Mutators.for_mode(self.mode_id)
            c_mut = eff_mut.to_ctypes() if eff_mut is not None else None
            mut_ptr = ctypes.byref(c_mut) if c_mut is not None else ctypes.c_void_p(0)
            nb = int(n_blue) if n_blue is not None else int(n_cars) // 2
            no = int(n_cars) - nb
            if not use_custom_arena and self.mode_id == MODE_SOCCAR and eff_mut is None and n_blue is None:
                self.handle = self.lib.esim_create(arena_h, n_sims, n_cars, tick_skip, seed & 0xFFFFFFFF)
            elif not use_custom_arena and self.mode_id == MODE_SOCCAR and eff_mut is None and n_blue is not None:
                self.handle = self.lib.esim_create_asym(arena_h, n_sims, nb, no, tick_skip, seed & 0xFFFFFFFF)
            else:
                self.handle = self.lib.esim_create_mode(arena_h, n_sims, nb, no, tick_skip, seed & 0xFFFFFFFF,
                                                        self.mode_id, mut_ptr)
            self.n_blue = nb
        _check(self.handle is not None)
        self.n_sims, self.n_cars, self.tick_skip = n_sims, n_cars, tick_skip
        self.body_id = _resolve_body(body)
        if self.body_id != BODY_OCTANE:
            self.set_body(self.body_id)
        self.width = self.lib.esim_state_width(n_cars)
        self.state = torch.zeros(n_sims, self.width, device=self.device)
        self.goal = torch.zeros(n_sims, dtype=torch.int32, device=self.device)
        self.ext_width = self.lib.esim_state_ext_width(n_cars)
        self._ext_state: torch.Tensor | None = None
        self._ext_view: StateExt | None = None
        self.controls = torch.zeros(n_sims, n_cars, CTL_W, device=self.device)
        self._prev_controls: torch.Tensor | None = None
        self._mask = torch.zeros(n_sims, dtype=torch.uint8, device=self.device)
        self.final_state = torch.zeros_like(self.state)     # see transition()
        self.done = torch.zeros(n_sims, dtype=torch.uint8, device=self.device)
        self._state_view = State.from_tensor(self.state, n_cars)
        self._final_view = State.from_tensor(self.final_state, n_cars)

        # Allocate mode-specific GPU state tensors only for modes that use them
        self.tiles: torch.Tensor | None = None
        self.ball_charge: torch.Tensor | None = None
        self.target_team: torch.Tensor | None = None
        self.powerup: torch.Tensor | None = None
        self.powerup_timer: torch.Tensor | None = None
        self.powerup_active: torch.Tensor | None = None
        self._use_item: torch.Tensor | None = None
        if self.mode_id == MODE_DROPSHOT:
            self.tiles = torch.zeros(n_sims, DROPSHOT_TILES, dtype=torch.uint8, device=self.device)
            self.ball_charge = torch.zeros(n_sims, dtype=torch.int32, device=self.device)
        elif self.mode_id == MODE_HEATSEEKER:
            self.target_team = torch.full((n_sims,), -1, dtype=torch.int32, device=self.device)
        elif self.mode_id == MODE_RUMBLE:
            self.powerup = torch.zeros(n_sims, n_cars, dtype=torch.int32, device=self.device)
            self.powerup_timer = torch.full((n_sims, n_cars), 10.0, dtype=torch.float32, device=self.device)
            self.powerup_active = torch.zeros(n_sims, n_cars, dtype=torch.uint8, device=self.device)
            self._use_item = torch.zeros(n_sims, n_cars, dtype=torch.uint8, device=self.device)
            with torch.cuda.device(self.device):
                _check(self.lib.esim_set_use_item_buf(self.handle, ctypes.c_void_p(self._use_item.data_ptr())) == 0)

        # Optional match clock & overtime GPU state (allocated ONLY when match_length_s > 0)
        self.time_remaining: torch.Tensor | None = None
        self.blue_score: torch.Tensor | None = None
        self.orange_score: torch.Tensor | None = None
        self.is_overtime: torch.Tensor | None = None
        self.match_ended: torch.Tensor | None = None
        if self.match_length_s > 0.0:
            with torch.cuda.device(self.device):
                _check(self.lib.esim_set_match_length(self.handle, ctypes.c_float(self.match_length_s)) == 0)
            self.time_remaining = torch.full((n_sims,), self.match_length_s, dtype=torch.float32, device=self.device)
            self.blue_score = torch.zeros(n_sims, dtype=torch.int32, device=self.device)
            self.orange_score = torch.zeros(n_sims, dtype=torch.int32, device=self.device)
            self.is_overtime = torch.zeros(n_sims, dtype=torch.uint8, device=self.device)
            self.match_ended = torch.zeros(n_sims, dtype=torch.uint8, device=self.device)

        self._attach_mode_views(self._state_view)
        self._attach_mode_views(self._final_view)
        self.export()

    def _attach_mode_views(self, view: State) -> None:
        view.tiles = self.tiles
        view.ball_charge = self.ball_charge
        view.target_team = self.target_team
        view.powerup = self.powerup
        view.powerup_timer = self.powerup_timer
        view.powerup_active = self.powerup_active
        view.time_remaining = self.time_remaining
        view.blue_score = self.blue_score
        view.orange_score = self.orange_score
        view.is_overtime = self.is_overtime
        view.match_ended = self.match_ended

    def _prepare_controls(self, controls: torch.Tensor, use_item: torch.Tensor | None = None) -> None:
        if controls.shape[-1] == CTL_W + 1:
            self.controls.copy_(controls[..., :CTL_W])
            if self._use_item is not None:
                self._use_item.copy_((controls[..., CTL_W] > 0.5).to(torch.uint8))
        else:
            self.controls.copy_(controls)
            if self._use_item is not None:
                if use_item is not None:
                    self._use_item.copy_((use_item > 0.5).to(torch.uint8))
                else:
                    self._use_item.zero_()

    def export_mode_state(self) -> None:
        """Refresh mode-specific GPU tensors (tiles, ball_charge, target_team, powerup/timer/active)."""
        if self.mode_id not in (MODE_DROPSHOT, MODE_HEATSEEKER, MODE_RUMBLE):
            return
        nil = ctypes.c_void_p(0)
        ptr = lambda t: ctypes.c_void_p(t.data_ptr()) if t is not None else nil
        self._call(
            self.lib.esim_export_mode_state,
            ptr(self.tiles), ptr(self.ball_charge), ptr(self.target_team),
            ptr(self.powerup), ptr(self.powerup_timer), ptr(self.powerup_active),
        )

    def export_match_state(self) -> None:
        """Refresh match clock & score GPU tensors (no-op when match_length_s == 0)."""
        if self.match_length_s <= 0.0:
            return
        nil = ctypes.c_void_p(0)
        ptr = lambda t: ctypes.c_void_p(t.data_ptr()) if t is not None else nil
        self._call(
            self.lib.esim_export_match_state,
            ptr(self.time_remaining), ptr(self.blue_score), ptr(self.orange_score),
            ptr(self.is_overtime), ptr(self.match_ended),
        )

    def set_match_state(self, time_remaining: torch.Tensor | None = None,
                        blue_score: torch.Tensor | None = None,
                        orange_score: torch.Tensor | None = None,
                        is_overtime: torch.Tensor | None = None,
                        match_ended: torch.Tensor | None = None,
                        mask: torch.Tensor | None = None) -> State:
        """Set per-arena match clock/score tensors directly (only valid when match_length_s > 0)."""
        if self.match_length_s <= 0.0:
            raise RuntimeError("set_match_state requires match_length_s > 0")
        nil = ctypes.c_void_p(0)
        t_in = None if time_remaining is None else time_remaining.to(device=self.device, dtype=torch.float32).contiguous()
        b_in = None if blue_score is None else blue_score.to(device=self.device, dtype=torch.int32).contiguous()
        o_in = None if orange_score is None else orange_score.to(device=self.device, dtype=torch.int32).contiguous()
        ot_in = None if is_overtime is None else is_overtime.to(device=self.device, dtype=torch.uint8).contiguous()
        me_in = None if match_ended is None else match_ended.to(device=self.device, dtype=torch.uint8).contiguous()
        self._call(
            self.lib.esim_set_match_state,
            t_in if t_in is not None else nil,
            b_in if b_in is not None else nil,
            o_in if o_in is not None else nil,
            ot_in if ot_in is not None else nil,
            me_in if me_in is not None else nil,
            self._as_mask(mask),
        )
        return self.export()

    def set_mutators(self, mutators: Mutators | None) -> None:
        """Update physics mutators live on this Sim (invalidates cached CUDA graphs)."""
        eff = _merge_mode_mutators(self.mode_id, mutators)
        self.mutators = eff if eff is not None else Mutators.for_mode(self.mode_id)
        c_mut = eff.to_ctypes() if eff is not None else None
        mut_ptr = ctypes.byref(c_mut) if c_mut is not None else ctypes.c_void_p(0)
        with torch.cuda.device(self.device):
            _check(self.lib.esim_set_mutators(self.handle, mut_ptr) == 0)

    def set_dropshot_state(self, tiles: torch.Tensor | None = None, ball_charge: torch.Tensor | None = None,
                           last_team: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> State:
        """Set Dropshot tile damage [N, 140] uint8, ball charge [N] int32, and/or last touching team [N] int32."""
        if self.mode_id != MODE_DROPSHOT:
            raise RuntimeError("set_dropshot_state is only valid in dropshot mode")
        nil = ctypes.c_void_p(0)
        t_in = None if tiles is None else tiles.to(device=self.device, dtype=torch.uint8).contiguous()
        c_in = None if ball_charge is None else ball_charge.to(device=self.device, dtype=torch.int32).contiguous()
        l_in = None if last_team is None else last_team.to(device=self.device, dtype=torch.int32).contiguous()
        if t_in is not None and t_in.shape != (self.n_sims, DROPSHOT_TILES):
            raise ValueError(f"Expected tiles shape {(self.n_sims, DROPSHOT_TILES)}, got {tuple(t_in.shape)}")
        self._call(
            self.lib.esim_set_dropshot_state,
            t_in if t_in is not None else nil,
            c_in if c_in is not None else nil,
            l_in if l_in is not None else nil,
            self._as_mask(mask),
        )
        return self.export()

    def set_rumble_state(self, powerup: torch.Tensor | None = None, timer: torch.Tensor | None = None,
                         active: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> State:
        """Set Rumble powerup IDs [N, C] int32, timers [N, C] float32, and/or active flags [N, C] uint8."""
        if self.mode_id != MODE_RUMBLE:
            raise RuntimeError("set_rumble_state is only valid in rumble mode")
        nil = ctypes.c_void_p(0)
        p_in = None if powerup is None else powerup.to(device=self.device, dtype=torch.int32).contiguous()
        t_in = None if timer is None else timer.to(device=self.device, dtype=torch.float32).contiguous()
        a_in = None if active is None else active.to(device=self.device, dtype=torch.uint8).contiguous()
        if p_in is not None and p_in.shape != (self.n_sims, self.n_cars):
            raise ValueError(f"Expected powerup shape {(self.n_sims, self.n_cars)}, got {tuple(p_in.shape)}")
        self._call(
            self.lib.esim_set_rumble_state,
            p_in if p_in is not None else nil,
            t_in if t_in is not None else nil,
            a_in if a_in is not None else nil,
            self._as_mask(mask),
        )
        return self.export()

    @property
    def ext_state(self) -> torch.Tensor:
        if self._ext_state is None:
            self._ext_state = torch.zeros(self.n_sims, self.ext_width, device=self.device)
            self._ext_view = StateExt.from_tensor(self._ext_state, self.n_cars)
            self._attach_mode_views(self._ext_view)
        return self._ext_state

    @property
    def prev_controls(self) -> torch.Tensor:
        if self._prev_controls is None:
            self._prev_controls = torch.zeros(self.n_sims, self.n_cars, CTL_W, device=self.device)
        return self._prev_controls

    def ext_view(self) -> StateExt:
        _ = self.ext_state
        return self._ext_view

    def _call(self, fn, *args):
        """Runs a library function on the GPU of this Sim, in PyTorch's current stream. Tensors become pointers."""
        args = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else a for a in args]
        with torch.cuda.device(self.device):
            _check(fn(self.handle, *args, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)) == 0)

    def _as_mask(self, mask: torch.Tensor | None) -> torch.Tensor | None:
        return None if mask is None else self._mask.copy_(mask)

    def set_body(self, body: int | str) -> None:
        """Select one of the 6 official Psyonix car hitbox presets."""
        bid = _resolve_body(body)
        _check(self.lib.esim_set_body(self.handle, bid) == 0)
        self.body_id = bid

    def reset(self, mask: torch.Tensor | None = None) -> State:
        """New random kickoff for all sims (mask=None) or for the sims where mask is True."""
        self._call(self.lib.esim_reset, self._as_mask(mask))
        return self.export()

    def set_state(self, state: torch.Tensor, mask: torch.Tensor | None = None) -> State:
        """Write arbitrary states [n_sims, width] (same layout as self.state) into masked sims (or all if mask=None)."""
        src = state.to(device=self.device, dtype=torch.float32).contiguous()
        if src.shape != (self.n_sims, self.width):
            raise ValueError(f"Expected state shape {(self.n_sims, self.width)}, got {tuple(src.shape)}")
        self._call(self.lib.esim_set_state, src, self._as_mask(mask))
        return self.export()

    def step(self, controls: torch.Tensor, use_item: torch.Tensor | None = None) -> torch.Tensor:
        """controls: [n_sims, n_cars, 8] (or [n_sims, n_cars, 9] with 9th channel = use_item for Rumble).
        Returns goal [n_sims] (0 none, 1 blue scored, 2 orange scored).
        A sim with a goal already starts the next kickoff."""
        self._prepare_controls(controls, use_item)
        self._call(self.lib.esim_step, self.controls, self.goal)
        if self.match_length_s > 0.0:
            self.export_match_state()
        return self.goal

    def transition(self, controls: torch.Tensor, max_ticks: int = 0,
                   no_touch_ticks: int = 0, use_item: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Step for training. Returns goal [n_sims] and done [n_sims]: 0 running, 1 goal, 2 time limit.

        Afterwards final_view() is the state at the end of the step, for rewards, and view() the state to act on next:
        matches that are done already have a new kickoff there. No export() needed.
        max_ticks limits the length of an episode, no_touch_ticks the time without a ball touch (0 = off).
        """
        self._prepare_controls(controls, use_item)
        self._call(self.lib.esim_transition, self.controls, self.goal, self.done, self.final_state, self.state,
                   max_ticks, no_touch_ticks)
        if self.mode_id in (MODE_DROPSHOT, MODE_HEATSEEKER, MODE_RUMBLE):
            self.export_mode_state()
        if self.match_length_s > 0.0:
            self.export_match_state()
        return self.goal, self.done

    def predict_ball(self, n_steps: int, tick_skip: int | None = None, state: torch.Tensor | None = None) -> torch.Tensor:
        """Where the ball flies if no car touches it: [n_sims, n_steps + 1, 9] with position, velocity, spin.

        Entry k is k * tick_skip ticks ahead (default: tick_skip of this Sim), entry 0 is now. Starts from the last
        exported state or from `state` [n_sims, width]. The matches themselves do not change.
        """
        src = self.state if state is None else state.to(device=self.device, dtype=torch.float32).contiguous()
        if src.shape != self.state.shape:
            raise ValueError(f"Expected state shape {tuple(self.state.shape)}, got {tuple(src.shape)}")
        out = torch.empty(self.n_sims, n_steps + 1, BALL_W, device=self.device)
        self._call(self.lib.esim_predict_ball, src, out, n_steps, tick_skip or self.tick_skip)
        return out

    def set_state_ext(self, state: torch.Tensor, mask: torch.Tensor | None = None) -> StateExt:
        """Write arbitrary extended states [n_sims, ext_width] into masked sims (or all if mask=None)."""
        src = state.to(device=self.device, dtype=torch.float32).contiguous()
        if src.shape != (self.n_sims, self.ext_width):
            raise ValueError(f"Expected ext state shape {(self.n_sims, self.ext_width)}, got {tuple(src.shape)}")
        self._call(self.lib.esim_set_state_ext, src, self._as_mask(mask))
        return self.export_ext()

    def step_latency(self, prev_controls: torch.Tensor, controls: torch.Tensor, latency: int = 1) -> torch.Tensor:
        """Run `latency` ticks with prev_controls and `tick_skip - latency` ticks with controls in one CUDA graph."""
        self.prev_controls.copy_(prev_controls)
        self.controls.copy_(controls)
        self._call(self.lib.esim_step_latency, self.prev_controls, self.controls, int(latency), self.goal)
        return self.goal

    def transition_latency(self, prev_controls: torch.Tensor, controls: torch.Tensor, latency: int = 1,
                           max_ticks: int = 0, no_touch_ticks: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Latency-aware training transition in a single CUDA graph."""
        self.prev_controls.copy_(prev_controls)
        self.controls.copy_(controls)
        self._call(self.lib.esim_transition_latency, self.prev_controls, self.controls, int(latency),
                   self.goal, self.done, self.final_state, self.state, int(max_ticks), int(no_touch_ticks))
        return self.goal, self.done

    def step_latency_freeze(self, prev_controls: torch.Tensor, controls: torch.Tensor,
                            latency: int = 1) -> tuple[torch.Tensor, StateExt]:
        """Run latency-aware step with FREEZE_ON_GOAL=true + fused export_ext in a single CUDA graph."""
        self.prev_controls.copy_(prev_controls)
        self.controls.copy_(controls)
        buf = self.ext_state
        self._call(self.lib.esim_step_latency_freeze, self.prev_controls, self.controls, int(latency),
                   self.goal, buf)
        return self.goal, self._ext_view

    def predict_ball_live(self, out: torch.Tensor, n_steps: int, tick_skip: int | None = None,
                          dirty_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Direct-from-SoA bounced ball prediction written into `out` [n_sims, n_steps, 6] (pos3 + vel3 in UU).

        Unlike `predict_ball()`, which returns [n_sims, n_steps + 1, 9] including step 0 and angular velocity,
        this writes only future steps 1..n_steps (position + velocity) without exporting state first.
        If `dirty_mask` is provided (bool/uint8 [n_sims]), only masked arenas are recomputed and overwritten;
        unmasked rows in `out` are left untouched.
        """
        if out.shape != (self.n_sims, n_steps, 6) or out.dtype != torch.float32 or not out.is_contiguous():
            raise ValueError(f"Expected contiguous float32 out {(self.n_sims, n_steps, 6)}, got {tuple(out.shape)} {out.dtype}")
        if out.device != self.device:
            raise ValueError(f"Expected out on device {self.device}, got {out.device}")
        dm = None if dirty_mask is None else dirty_mask.to(device=self.device, dtype=torch.uint8).contiguous()
        self._call(self.lib.esim_predict_ball_live, dm, out, int(n_steps), int(tick_skip or self.tick_skip))
        return out

    def export_ext(self) -> StateExt:
        buf = self.ext_state
        self._call(self.lib.esim_export_ext, buf)
        if self.mode_id in (MODE_DROPSHOT, MODE_HEATSEEKER, MODE_RUMBLE):
            self.export_mode_state()
        if self.match_length_s > 0.0:
            self.export_match_state()
        return self._ext_view

    def export(self) -> State:
        self._call(self.lib.esim_export, self.state)
        if self.mode_id in (MODE_DROPSHOT, MODE_HEATSEEKER, MODE_RUMBLE):
            self.export_mode_state()
        if self.match_length_s > 0.0:
            self.export_match_state()
        return self._state_view

    def view(self) -> State:
        return self._state_view

    def final_view(self) -> State:
        """State at the end of the last transition(), before matches that were done got a new kickoff."""
        return self._final_view

    def close(self):
        if getattr(self, "handle", None):
            self.lib.esim_free(self.handle)
            self.handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
