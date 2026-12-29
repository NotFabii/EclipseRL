"""Python binding of the EclipseRL GPU simulator (ctypes, zero-copy torch tensors on the GPU)."""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass

import torch

BALL_W = 9
CAR_W = 22
CAR_EXT_W = 42
PADS_W = 34
CTL_W = 8
N_PADS = 34
LIB_VERSION = 5     # esim_version() of the library this file belongs to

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
    return lib


_lib: ctypes.CDLL | None = None
_arenas: dict[tuple[str, int], int] = {}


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


def _arena(mesh_dir: str) -> int:
    """The arena (collision meshes) is loaded once per process and GPU and shared by all Sim objects there."""
    path = os.path.abspath(mesh_dir)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"collision mesh folder not found: {path}")
    key = (path, torch.cuda.current_device())
    if key not in _arenas:
        h = _get_lib().esim_arena_load(path.encode())
        _check(h is not None)
        _arenas[key] = h
    return _arenas[key]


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
    """A batch of independent Soccar matches on the GPU (all 6 Psyonix hitbox presets supported).

    n_cars: 2 (1v1), 4 (2v2) or 6 (3v3). Cars [0, n_cars/2) are blue, the rest orange.
    body: 'octane' (default), 'dominus', 'plank', 'breakout', 'hybrid', or 'merc' (or int 0..5).
    One step = tick_skip physics ticks (120 Hz) with fixed controls.
    Controls per car: throttle, steer, pitch, yaw, roll, jump, boost, handbrake (jump/boost/handbrake > 0.5 = pressed).
    """

    def __init__(self, mesh_dir: str, n_sims: int, n_cars: int = 2, tick_skip: int = 8, seed: int = 0,
                 device: str | torch.device = "cuda", body: int | str = "octane", n_blue: int | None = None):
        self.lib = _get_lib()
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Sim runs on CUDA only")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(self.device):
            if n_blue is not None:
                if not hasattr(self.lib, "esim_create_asym"):
                    raise RuntimeError("libeclipse_sim does not export esim_create_asym; rebuild after patching")
                nb = int(n_blue)
                no = int(n_cars) - nb
                self.handle = self.lib.esim_create_asym(_arena(mesh_dir), n_sims, nb, no, tick_skip, seed & 0xFFFFFFFF)
                self.n_blue = nb
            else:
                self.handle = self.lib.esim_create(_arena(mesh_dir), n_sims, n_cars, tick_skip, seed & 0xFFFFFFFF)
                self.n_blue = int(n_cars) // 2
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
        self.export()

    @property
    def ext_state(self) -> torch.Tensor:
        if self._ext_state is None:
            self._ext_state = torch.zeros(self.n_sims, self.ext_width, device=self.device)
            self._ext_view = StateExt.from_tensor(self._ext_state, self.n_cars)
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

    def step(self, controls: torch.Tensor) -> torch.Tensor:
        """controls: [n_sims, n_cars, 8]. Returns goal [n_sims] (0 none, 1 blue scored, 2 orange scored).
        A sim with a goal already starts the next kickoff."""
        self.controls.copy_(controls)   # fixed buffer: the CUDA graph inside the library keeps its address
        self._call(self.lib.esim_step, self.controls, self.goal)
        return self.goal

    def transition(self, controls: torch.Tensor, max_ticks: int = 0,
                   no_touch_ticks: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Step for training. Returns goal [n_sims] and done [n_sims]: 0 running, 1 goal, 2 time limit.

        Afterwards final_view() is the state at the end of the step, for rewards, and view() the state to act on next:
        matches that are done already have a new kickoff there. No export() needed.
        max_ticks limits the length of an episode, no_touch_ticks the time without a ball touch (0 = off).
        """
        self.controls.copy_(controls)
        self._call(self.lib.esim_transition, self.controls, self.goal, self.done, self.final_state, self.state,
                   max_ticks, no_touch_ticks)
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
        return self._ext_view

    def export(self) -> State:
        self._call(self.lib.esim_export, self.state)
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
