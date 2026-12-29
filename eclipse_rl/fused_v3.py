"""EclipseRL v3.0 fused CUDA kernels for ExtObs and Configurable Multi-Reward.

Provides:
  - ``FusedExtObs``: drop-in subclass of ``ExtObs`` backed by ``esim_ext_obs`` (FP32 & BF16,
    single-pass warp-cooperative coalesced CUDA kernel, automatic pure-PyTorch fallback on CPU
    or when the native DLL lacks v3 symbols).
  - ``RewardWeights``: 14 standard Rocket League reward weights + ``team_spirit`` + ``zero_sum``.
  - ``ConfigurableReward``: single-pass fused CUDA multi-reward (``esim_configurable_reward``)
    with zero atomics, zero NaNs, optional deterministic per-term float64 block sums, FP32 & BF16
    output, and seamless pure-PyTorch fallback.
  - ``has_v3_kernels()``: returns True iff ``eclipse_sim`` exports the v3 CUDA kernel symbols.
"""
from __future__ import annotations

import ctypes
from dataclasses import asdict, dataclass, fields

import torch

from .env import BACK_WALL_Y, BALL_MAX_SPEED, CAR_MAX_SPEED, ExtObs, GOAL_HEIGHT
from .sim import BALL_W, CAR_EXT_W, CAR_W, PADS_W, State, StateExt, _try_get_lib

REW_BLOCK_SIZE = 128
NUM_REWARD_TERMS = 14
BUMP_DIST_SQ = 300.0 * 300.0
BUMP_DV_MIN_SQ = 300.0 * 300.0

REWARD_TERM_NAMES: tuple[str, ...] = (
    "goal",
    "concede",
    "touch",
    "hard_touch",
    "air_touch",
    "ball_to_goal",
    "to_ball",
    "face_ball",
    "air",
    "boost_pickup",
    "boost_held",
    "bump",
    "demo",
    "demoed",
)


class _EsimRewardWeights(ctypes.Structure):
    _fields_ = [
        ("goal", ctypes.c_float),
        ("concede", ctypes.c_float),
        ("touch", ctypes.c_float),
        ("hard_touch", ctypes.c_float),
        ("air_touch", ctypes.c_float),
        ("ball_to_goal", ctypes.c_float),
        ("to_ball", ctypes.c_float),
        ("face_ball", ctypes.c_float),
        ("air", ctypes.c_float),
        ("boost_pickup", ctypes.c_float),
        ("boost_held", ctypes.c_float),
        ("bump", ctypes.c_float),
        ("demo", ctypes.c_float),
        ("demoed", ctypes.c_float),
        ("team_spirit", ctypes.c_float),
        ("zero_sum", ctypes.c_float),
    ]


_bound_lib_id: int | None = None


def _get_v3_lib() -> ctypes.CDLL | None:
    """Return eclipse_sim CDLL with v3 symbols bound, or None if unavailable."""
    global _bound_lib_id
    lib = _try_get_lib()
    if lib is None:
        return None
    if not (hasattr(lib, "esim_ext_obs") and hasattr(lib, "esim_configurable_reward")):
        return None
    if _bound_lib_id != id(lib):
        vp, i32 = ctypes.c_void_p, ctypes.c_int
        if hasattr(lib, "esim_v3_version"):
            lib.esim_v3_version.argtypes = []
            lib.esim_v3_version.restype = i32
        if hasattr(lib, "esim_v3_last_error"):
            lib.esim_v3_last_error.argtypes = []
            lib.esim_v3_last_error.restype = ctypes.c_char_p
        lib.esim_ext_obs.argtypes = [vp, vp, vp, vp, i32, i32, i32, i32, i32, vp, vp]
        lib.esim_ext_obs.restype = i32
        lib.esim_configurable_reward.argtypes = [
            vp, vp, vp, i32, i32, i32, i32, ctypes.POINTER(_EsimRewardWeights), i32, vp, vp, vp
        ]
        lib.esim_configurable_reward.restype = i32
        _bound_lib_id = id(lib)
    return lib


def has_v3_kernels() -> bool:
    """Return True iff the loaded eclipse_sim native library exports the v3 CUDA kernels."""
    return _get_v3_lib() is not None


def _check_v3(lib: ctypes.CDLL, rc: int) -> None:
    if rc != 0:
        msg = "unknown v3 kernel error"
        if hasattr(lib, "esim_v3_last_error"):
            raw = lib.esim_v3_last_error()
            if raw:
                msg = raw.decode(errors="replace")
        raise RuntimeError(f"eclipse_kernels_v3: {msg}")


def _extract_raw_ext_ptr(s: StateExt, n: int, c: int) -> tuple[int, torch.device] | None:
    """Return (data_ptr, device) if StateExt is a direct contiguous view of a CUDA float32 ext_state buffer."""
    w = BALL_W + c * CAR_EXT_W + PADS_W
    raw = getattr(s, "_raw", None)
    if (raw is not None and raw.is_cuda and raw.is_contiguous()
            and raw.dtype == torch.float32 and raw.shape == (n, w)):
        return raw.data_ptr(), raw.device

    bp = s.ball_pos
    if not (bp.is_cuda and bp.dtype == torch.float32):
        return None
    if bp.stride(1) != 1 or (n > 1 and bp.stride(0) != w):
        return None
    base = bp.data_ptr()
    if (s.ball_vel.dtype != torch.float32 or s.ball_vel.data_ptr() != base + 12
            or s.ball_ang.dtype != torch.float32 or s.ball_ang.data_ptr() != base + 24):
        return None

    cp = s.car_pos
    if (cp.dtype != torch.float32 or cp.data_ptr() != base + BALL_W * 4
            or cp.stride(2) != 1 or (c > 1 and cp.stride(1) != CAR_EXT_W) or (n > 1 and cp.stride(0) != w)):
        return None

    # Verify every field read by ExtObs matches the contiguous StateExt layout
    checks = (
        (s.car_vel, 3), (s.car_ang, 6), (s.car_forward, 9), (s.car_up, 12),
        (s.boost, 15), (s.on_ground, 16), (s.has_flip, 17), (s.is_demoed, 18),
        (s.has_jumped, 22), (s.is_flipping, 25), (s.is_jumping, 26),
        (s.air_time_since_jump, 27), (s.jump_time, 28), (s.flip_time, 29), (s.handbrake_val, 30),
    )
    for t, col in checks:
        if t.dtype != torch.float32 or t.data_ptr() != base + (BALL_W + col) * 4:
            return None
        if t.ndim == 3:
            if t.stride(2) != 1 or (c > 1 and t.stride(1) != CAR_EXT_W) or (n > 1 and t.stride(0) != w):
                return None
        else:
            if (c > 1 and t.stride(1) != CAR_EXT_W) or (n > 1 and t.stride(0) != w):
                return None

    pcd = s.pad_cooldowns
    if (pcd.dtype != torch.float32 or pcd.data_ptr() != base + (BALL_W + c * CAR_EXT_W) * 4
            or pcd.stride(1) != 1 or (n > 1 and pcd.stride(0) != w)):
        return None
    return base, bp.device


def _extract_raw_state_ptr(s: State | torch.Tensor, n: int, c: int) -> tuple[int, int, torch.device] | None:
    """Return (data_ptr, car_stride, device) if `s` is backed by a contiguous CUDA float32 State or StateExt buffer."""
    if isinstance(s, torch.Tensor):
        if not (s.is_cuda and s.is_contiguous() and s.dtype == torch.float32 and s.ndim == 2 and s.shape[0] == n):
            return None
        w = s.shape[1]
        if w == BALL_W + c * CAR_W + PADS_W:
            return s.data_ptr(), CAR_W, s.device
        if w == BALL_W + c * CAR_EXT_W + PADS_W:
            return s.data_ptr(), CAR_EXT_W, s.device
        return None

    w_std = BALL_W + c * CAR_W + PADS_W
    w_ext = BALL_W + c * CAR_EXT_W + PADS_W
    raw = getattr(s, "_raw", None)
    if raw is not None and raw.is_cuda and raw.is_contiguous() and raw.dtype == torch.float32 and raw.shape[0] == n:
        if raw.shape[1] == w_std:
            return raw.data_ptr(), CAR_W, raw.device
        if raw.shape[1] == w_ext:
            return raw.data_ptr(), CAR_EXT_W, raw.device

    bp = s.ball_pos
    if not (bp.is_cuda and bp.dtype == torch.float32) or bp.stride(1) != 1:
        return None
    base = bp.data_ptr()
    if s.ball_vel.dtype != torch.float32 or s.ball_vel.data_ptr() != base + 12:
        return None

    cp = s.car_pos
    if cp.dtype != torch.float32 or cp.data_ptr() != base + BALL_W * 4 or cp.stride(2) != 1:
        return None

    # Infer car_stride (22 for State, 42 for StateExt)
    if isinstance(s, StateExt):
        stride_c, w = CAR_EXT_W, w_ext
    else:
        stride_c, w = CAR_W, w_std
    if (c > 1 and cp.stride(1) != stride_c) or (n > 1 and (bp.stride(0) != w or cp.stride(0) != w)):
        # Also try the other stride if a State view was constructed from an ext tensor
        alt_c, alt_w = (CAR_W, w_std) if stride_c == CAR_EXT_W else (CAR_EXT_W, w_ext)
        if (c > 1 and cp.stride(1) != alt_c) or (n > 1 and (bp.stride(0) != alt_w or cp.stride(0) != alt_w)):
            return None
        stride_c, w = alt_c, alt_w

    checks = (
        (s.car_vel, 3), (s.car_forward, 9),
        (s.boost, 15), (s.on_ground, 16), (s.is_demoed, 18), (s.touched, 20),
    )
    for t, col in checks:
        if t.dtype != torch.float32 or t.data_ptr() != base + (BALL_W + col) * 4:
            return None
        if t.ndim == 3:
            if t.stride(2) != 1 or (c > 1 and t.stride(1) != stride_c) or (n > 1 and t.stride(0) != w):
                return None
        else:
            if (c > 1 and t.stride(1) != stride_c) or (n > 1 and t.stride(0) != w):
                return None
    return base, stride_c, bp.device


def _infer_n_cars_from_width(width: int, n_cars: int | None) -> tuple[int, int]:
    """Return (n_cars, car_stride) for a raw state tensor of given width."""
    rem = width - BALL_W - PADS_W
    if n_cars is not None:
        c = int(n_cars)
        if rem == c * CAR_W:
            return c, CAR_W
        if rem == c * CAR_EXT_W:
            return c, CAR_EXT_W
        raise ValueError(f"State width {width} does not match n_cars={c} (expected {43 + 22*c} or {43 + 42*c})")
    is_std = rem > 0 and rem % CAR_W == 0
    is_ext = rem > 0 and rem % CAR_EXT_W == 0
    if is_std and not is_ext:
        return rem // CAR_W, CAR_W
    if is_ext and not is_std:
        return rem // CAR_EXT_W, CAR_EXT_W
    if is_std and is_ext:
        # Prefer standard State if both divide (only possible at width >= 505, i.e. >= 11 cars)
        return rem // CAR_W, CAR_W
    raise ValueError(f"Cannot infer n_cars from state tensor width {width}; pass n_cars explicitly")


# ---------------------------------------------------------------- low-level ctypes wrappers
def fused_ext_obs(ext_state: torch.Tensor, prev_action: torch.Tensor,
                  mirror_i32: torch.Tensor, gather_i32: torch.Tensor,
                  n_sims: int, n_cars: int, n_blue: int, max_team: int,
                  out: torch.Tensor) -> None:
    """Invoke ``esim_ext_obs`` directly on contiguous CUDA device buffers."""
    lib = _get_v3_lib()
    if lib is None:
        raise RuntimeError("eclipse_sim native library does not export esim_ext_obs")
    if out.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"out.dtype must be float32 or bfloat16, got {out.dtype}")
    out_bf16 = 1 if out.dtype == torch.bfloat16 else 0
    stream = ctypes.c_void_p(torch.cuda.current_stream(ext_state.device).cuda_stream)
    with torch.cuda.device(ext_state.device):
        rc = lib.esim_ext_obs(
            ctypes.c_void_p(ext_state.data_ptr()),
            ctypes.c_void_p(prev_action.data_ptr()),
            ctypes.c_void_p(mirror_i32.data_ptr()),
            ctypes.c_void_p(gather_i32.data_ptr()),
            int(n_sims), int(n_cars), int(n_blue), int(max_team),
            out_bf16, ctypes.c_void_p(out.data_ptr()), stream,
        )
    _check_v3(lib, rc)


def fused_configurable_reward(cur_state: torch.Tensor, prev_state: torch.Tensor | None,
                              goal: torch.Tensor, n_sims: int, n_cars: int, n_blue: int,
                              car_stride: int, weights: RewardWeights,
                              rew_out: torch.Tensor, block_sums: torch.Tensor | None = None) -> None:
    """Invoke ``esim_configurable_reward`` directly on contiguous CUDA device buffers."""
    lib = _get_v3_lib()
    if lib is None:
        raise RuntimeError("eclipse_sim native library does not export esim_configurable_reward")
    if rew_out.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"rew_out.dtype must be float32 or bfloat16, got {rew_out.dtype}")
    out_bf16 = 1 if rew_out.dtype == torch.bfloat16 else 0
    w_c = weights.to_ctypes()
    prev_ptr = ctypes.c_void_p(0) if prev_state is None else ctypes.c_void_p(prev_state.data_ptr())
    bs_ptr = ctypes.c_void_p(0) if block_sums is None else ctypes.c_void_p(block_sums.data_ptr())
    stream = ctypes.c_void_p(torch.cuda.current_stream(cur_state.device).cuda_stream)
    with torch.cuda.device(cur_state.device):
        rc = lib.esim_configurable_reward(
            ctypes.c_void_p(cur_state.data_ptr()),
            prev_ptr,
            ctypes.c_void_p(goal.data_ptr()),
            int(n_sims), int(n_cars), int(n_blue), int(car_stride),
            ctypes.byref(w_c), out_bf16,
            ctypes.c_void_p(rew_out.data_ptr()), bs_ptr, stream,
        )
    _check_v3(lib, rc)


# ---------------------------------------------------------------- FusedExtObs
class FusedExtObs(ExtObs):
    """Fused single-pass CUDA ExtObs builder with FP32/BF16 output and pure-PyTorch CPU/fallback path.

    Drop-in replacement for ``eclipse_rl.ExtObs``: works identically with ``Env``, ``Sim.export_ext()``,
    ``StateExt.from_tensor()``, or raw ``[N, 9 + C*42 + 34]`` tensors across 1v1, 2v2, 3v3, and
    asymmetric team sizes.
    """

    CAR = 26
    uses_ext_state = True
    recordable = True

    def __init__(self, max_team_size: int = 3, device: str | torch.device = "cuda",
                 dtype: torch.dtype = torch.float32, force_pytorch: bool = False):
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"FusedExtObs dtype must be float32 or bfloat16, got {dtype}")
        super().__init__(max_team_size=max_team_size, device=device)
        self.dtype = dtype
        self.force_pytorch = bool(force_pytorch)

    def unused_inputs(self, n_cars: int, n_blue: int | None = None) -> list[int]:
        return super().unused_inputs(n_cars, n_blue)

    def _ensure_device(self, dev: torch.device) -> None:
        if self.device != dev:
            self.device = dev
            self.mirror = self.mirror.to(dev)
            self._mirror_i32 = self._mirror_i32.to(dev)
            self._flip_car = self._flip_car.to(dev)
            self._norm_car = self._norm_car.to(dev)
            self._ball_norm = self._ball_norm.to(dev)
            self._ball_flip = self._ball_flip.to(dev)
            self._order_cache.clear()

    def __call__(self, s: StateExt | torch.Tensor, prev_action: torch.Tensor,
                 n_blue: int | None = None, *, n_cars: int | None = None,
                 out: torch.Tensor | None = None) -> torch.Tensor:
        if isinstance(s, torch.Tensor):
            N = s.shape[0]
            C, stride_c = _infer_n_cars_from_width(s.shape[1], n_cars)
            if stride_c != CAR_EXT_W:
                raise ValueError(f"FusedExtObs requires StateExt tensor (car_stride=42), got width {s.shape[1]}")
            dev = s.device
            nb = getattr(self, "_n_blue", None) if n_blue is None else n_blue
            nb_int = C // 2 if nb is None else int(nb)
            self._ensure_device(dev)
            _, _, gather_i32 = self._get_order(C, nb_int)
            if (not self.force_pytorch and s.is_cuda and prev_action.is_cuda
                    and s.is_contiguous() and s.dtype == torch.float32 and has_v3_kernels()):
                pa = prev_action.to(dtype=torch.float32).contiguous()
                res = torch.empty(N * C, self.size(), dtype=self.dtype, device=dev) if out is None else out
                fused_ext_obs(s, pa, self._mirror_i32, gather_i32, N, C, nb_int, self.max_team, res)
                return res
            s_ext = StateExt.from_tensor(s, C)
            res = super().__call__(s_ext, prev_action, n_blue=nb_int)
            if res.dtype != self.dtype:
                res = res.to(self.dtype)
            if out is not None:
                out.copy_(res)
                return out
            return res

        N, C = s.boost.shape
        dev = s.boost.device
        nb = getattr(self, "_n_blue", None) if n_blue is None else n_blue
        nb_int = C // 2 if nb is None else int(nb)
        self._ensure_device(dev)
        _, _, gather_i32 = self._get_order(C, nb_int)

        if not self.force_pytorch and dev.type == "cuda" and prev_action.is_cuda and has_v3_kernels():
            raw_info = _extract_raw_ext_ptr(s, N, C)
            if raw_info is not None:
                base_ptr, raw_dev = raw_info
                lib = _get_v3_lib()
                if lib is not None:
                    pa = prev_action.to(dtype=torch.float32).contiguous()
                    res = torch.empty(N * C, self.size(), dtype=self.dtype, device=raw_dev) if out is None else out
                    out_bf16 = 1 if res.dtype == torch.bfloat16 else 0
                    stream = ctypes.c_void_p(torch.cuda.current_stream(raw_dev).cuda_stream)
                    with torch.cuda.device(raw_dev):
                        rc = lib.esim_ext_obs(
                            ctypes.c_void_p(base_ptr),
                            ctypes.c_void_p(pa.data_ptr()),
                            ctypes.c_void_p(self._mirror_i32.data_ptr()),
                            ctypes.c_void_p(gather_i32.data_ptr()),
                            int(N), int(C), int(nb_int), int(self.max_team),
                            out_bf16, ctypes.c_void_p(res.data_ptr()), stream,
                        )
                    _check_v3(lib, rc)
                    return res

        res = super().__call__(s, prev_action, n_blue=nb_int)
        if res.dtype != self.dtype:
            res = res.to(self.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res


# ---------------------------------------------------------------- RewardWeights & ConfigurableReward
@dataclass
class RewardWeights:
    """Weights for the 14 standard Rocket League rewards plus team_spirit and zero_sum.

    Every reward term is linear (`weight * feature`), so pass negative weights for penalties
    (e.g., `concede=-10.0`, `demoed=-5.0`). Default values match `DefaultReward`.
    """

    goal: float = 10.0
    concede: float = -10.0
    touch: float = 1.0
    hard_touch: float = 0.0
    air_touch: float = 0.0
    ball_to_goal: float = 0.5
    to_ball: float = 0.2
    face_ball: float = 0.0
    air: float = 0.0
    boost_pickup: float = 0.0
    boost_held: float = 0.0
    bump: float = 0.0
    demo: float = 0.0
    demoed: float = 0.0
    team_spirit: float = 0.0
    zero_sum: float = 0.0

    def to_list(self) -> list[float]:
        return [
            float(self.goal), float(self.concede), float(self.touch), float(self.hard_touch),
            float(self.air_touch), float(self.ball_to_goal), float(self.to_ball), float(self.face_ball),
            float(self.air), float(self.boost_pickup), float(self.boost_held), float(self.bump),
            float(self.demo), float(self.demoed), float(self.team_spirit), float(self.zero_sum),
        ]

    def to_ctypes(self) -> _EsimRewardWeights:
        return _EsimRewardWeights(*self.to_list())

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, float]) -> "RewardWeights":
        valid = {f.name for f in fields(cls)}
        unknown = set(d) - valid
        if unknown:
            raise ValueError(f"Unknown RewardWeights field(s): {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in d.items()})

    def active_terms(self) -> tuple[str, ...]:
        vals = self.to_list()[:NUM_REWARD_TERMS]
        return tuple(name for name, w in zip(REWARD_TERM_NAMES, vals) if w != 0.0)


class ConfigurableReward:
    """Single-pass fused CUDA 14-term RL reward with team_spirit, zero_sum, and pure-PyTorch fallback.

    Supports both `State` (car_stride=22) and `StateExt` (car_stride=42), raw state tensors,
    FP32 & BF16 output, 1v1/2v2/3v3 and asymmetric team configurations, and optional deterministic
    per-term float64 block sums.
    """

    recordable = True

    def __init__(self, weights: RewardWeights | dict[str, float] | None = None, *,
                 n_blue: int | None = None, dtype: torch.dtype = torch.float32,
                 force_pytorch: bool = False, **kwargs: float):
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError(f"ConfigurableReward dtype must be float32 or bfloat16, got {dtype}")
        if weights is None:
            w = RewardWeights(**kwargs)
        elif isinstance(weights, dict):
            merged = dict(weights)
            merged.update(kwargs)
            w = RewardWeights.from_dict(merged)
        elif isinstance(weights, RewardWeights):
            if kwargs:
                merged = weights.to_dict()
                merged.update(kwargs)
                w = RewardWeights.from_dict(merged)
            else:
                w = RewardWeights(**weights.to_dict())
        else:
            raise TypeError(f"weights must be RewardWeights, dict, or None; got {type(weights).__name__}")
        self.weights = w
        self._n_blue = n_blue
        self.dtype = dtype
        self.force_pytorch = bool(force_pytorch)
        self._sign_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    @staticmethod
    def block_sums_shape(n_sims: int) -> tuple[int, int, int]:
        """Required shape of the optional float64 `block_sums` buffer for `n_sims` matches."""
        return ((n_sims + REW_BLOCK_SIZE - 1) // REW_BLOCK_SIZE, 2, NUM_REWARD_TERMS)

    def _to_state_view(self, s: State | torch.Tensor, n_cars: int | None) -> tuple[State, int]:
        if isinstance(s, torch.Tensor):
            c, stride_c = _infer_n_cars_from_width(s.shape[1], n_cars)
            view = StateExt.from_tensor(s, c) if stride_c == CAR_EXT_W else State.from_tensor(s, c)
            return view, c
        return s, int(s.boost.shape[1])

    def _sign(self, c: int, nb: int, device: torch.device) -> torch.Tensor:
        key = (c, nb, device)
        t = self._sign_cache.get(key)
        if t is None:
            t = torch.tensor([1.0] * nb + [-1.0] * (c - nb), device=device, dtype=torch.float32)
            self._sign_cache[key] = t
        return t

    @staticmethod
    def _finite_or_zero(x: torch.Tensor) -> torch.Tensor:
        return torch.where(torch.isfinite(x), x, torch.zeros_like(x))

    def terms(self, cur: State | torch.Tensor, prev: State | torch.Tensor | None,
              goal: torch.Tensor, *, n_cars: int | None = None,
              n_blue: int | None = None) -> dict[str, torch.Tensor]:
        """Pure-PyTorch per-term weighted rewards (each `[N, C]` float32) before team_spirit/zero_sum."""
        cs, C = self._to_state_view(cur, n_cars)
        ps = cs if prev is None else self._to_state_view(prev, C)[0]
        N = cs.boost.shape[0]
        dev = cs.boost.device
        nb = self._n_blue if n_blue is None else n_blue
        nb_int = C // 2 if nb is None else int(nb)
        w = self.weights

        is_orange = torch.arange(C, device=dev) >= nb_int  # [C]
        sign = self._sign(C, nb_int, dev)[None, :]         # [1, C]
        zero_nc = torch.zeros((N, C), dtype=torch.float32, device=dev)
        out: dict[str, torch.Tensor] = {}

        # 0: goal, 1: concede
        g1 = (goal == 1)[:, None]
        g2 = (goal == 2)[:, None]
        scored = (g1 & ~is_orange[None, :]) | (g2 & is_orange[None, :])
        conceded = (g2 & ~is_orange[None, :]) | (g1 & is_orange[None, :])
        out["goal"] = (w.goal * scored.to(torch.float32)) if w.goal != 0.0 else zero_nc
        out["concede"] = (w.concede * conceded.to(torch.float32)) if w.concede != 0.0 else zero_nc

        # 2: touch, 3: hard_touch, 4: air_touch
        out["touch"] = (w.touch * cs.touched) if w.touch != 0.0 else zero_nc
        if w.hard_touch != 0.0:
            dv = cs.ball_vel - ps.ball_vel
            dv_norm = torch.sqrt((dv * dv).sum(dim=-1).clamp_min(0.0)) * (1.0 / BALL_MAX_SPEED)
            out["hard_touch"] = w.hard_touch * cs.touched * dv_norm[:, None]
        else:
            out["hard_touch"] = zero_nc
        if w.air_touch != 0.0:
            out["air_touch"] = w.air_touch * cs.touched * (cs.on_ground < 0.5).to(torch.float32)
        else:
            out["air_touch"] = zero_nc

        # 5: ball_to_goal
        if w.ball_to_goal != 0.0:
            bp, bv = cs.ball_pos, cs.ball_vel
            gx = -bp[:, 0:1]
            gy = BACK_WALL_Y * sign - bp[:, 1:2]
            gz = (GOAL_HEIGHT * 0.5) - bp[:, 2:3]
            inv_g = torch.rsqrt((gx * gx + gy * gy + gz * gz).clamp_min(1.0))
            dot_bg = bv[:, 0:1] * gx + bv[:, 1:2] * gy + bv[:, 2:3] * gz
            out["ball_to_goal"] = (w.ball_to_goal / BALL_MAX_SPEED) * (dot_bg * inv_g)
        else:
            out["ball_to_goal"] = zero_nc

        # 6: to_ball, 7: face_ball
        if w.to_ball != 0.0 or w.face_ball != 0.0:
            tb = cs.ball_pos[:, None, :] - cs.car_pos
            inv_d = torch.rsqrt((tb * tb).sum(dim=-1).clamp_min(1.0))
            out["to_ball"] = (
                (w.to_ball / CAR_MAX_SPEED) * ((cs.car_vel * tb).sum(dim=-1) * inv_d)
                if w.to_ball != 0.0 else zero_nc
            )
            out["face_ball"] = (
                w.face_ball * ((cs.car_forward * tb).sum(dim=-1) * inv_d)
                if w.face_ball != 0.0 else zero_nc
            )
        else:
            out["to_ball"] = zero_nc
            out["face_ball"] = zero_nc

        # 8: air
        if w.air != 0.0:
            out["air"] = w.air * ((cs.on_ground < 0.5) & (cs.is_demoed < 0.5)).to(torch.float32)
        else:
            out["air"] = zero_nc

        # 9: boost_pickup, 10: boost_held
        if w.boost_pickup != 0.0:
            both_alive = ((ps.is_demoed < 0.5) & (cs.is_demoed < 0.5)).to(torch.float32)
            db = ((cs.boost - ps.boost) * 0.01).clamp(0.0, 1.0)
            out["boost_pickup"] = w.boost_pickup * both_alive * db
        else:
            out["boost_pickup"] = zero_nc

        if w.boost_held != 0.0:
            alive = (cs.is_demoed < 0.5).to(torch.float32)
            out["boost_held"] = w.boost_held * alive * (cs.boost * 0.01).clamp(0.0, 1.0)
        else:
            out["boost_held"] = zero_nc

        # 11: bump
        if w.bump != 0.0:
            bump_cnt = torch.zeros((N, C), dtype=torch.float32, device=dev)
            alive_both = (ps.is_demoed < 0.5) & (cs.is_demoed < 0.5)  # [N, C]
            dv_car = cs.car_vel - ps.car_vel                          # [N, C, 3]
            dv_sq = (dv_car * dv_car).sum(dim=-1)                     # [N, C]
            opp_mask = is_orange[:, None] != is_orange[None, :]       # [C_o, C_a]

            dp_prev = ps.car_pos[:, :, None, :] - ps.car_pos[:, None, :, :]  # [N, o, a, 3]
            dp_cur = cs.car_pos[:, :, None, :] - cs.car_pos[:, None, :, :]   # [N, o, a, 3]
            d2_prev = (dp_prev * dp_prev).sum(dim=-1)                        # [N, o, a]
            d2_cur = (dp_cur * dp_cur).sum(dim=-1)                           # [N, o, a]
            d2 = torch.minimum(d2_prev, d2_cur)                              # [N, o, a]
            proj_prev = (dv_car[:, :, None, :] * dp_prev).sum(dim=-1)        # [N, o, a]
            proj_cur = (dv_car[:, :, None, :] * dp_cur).sum(dim=-1)          # [N, o, a]

            valid_pair = (
                opp_mask[None, :, :]
                & alive_both[:, :, None]
                & alive_both[:, None, :]
                & (dv_sq[:, :, None] >= BUMP_DV_MIN_SQ)
                & (d2 <= BUMP_DIST_SQ)
                & ((proj_prev > 0.0) | (proj_cur > 0.0))
            )
            big = torch.full_like(d2, BUMP_DIST_SQ + 10.0)
            masked_d2 = torch.where(valid_pair, d2, big)
            best_d2, best_a = masked_d2.min(dim=-1)  # [N, o], ties -> lowest index a
            has_bump = best_d2 <= BUMP_DIST_SQ       # [N, o]
            bump_cnt.scatter_add_(1, best_a, has_bump.to(torch.float32))
            out["bump"] = w.bump * bump_cnt
        else:
            out["bump"] = zero_nc

        # 12: demo
        if w.demo != 0.0:
            demo_cnt = torch.zeros((N, C), dtype=torch.float32, device=dev)
            newly_demoed = (ps.is_demoed < 0.5) & (cs.is_demoed > 0.5)  # [N, C]
            prev_alive = ps.is_demoed < 0.5                              # [N, C]
            opp_mask = is_orange[:, None] != is_orange[None, :]          # [C_o, C_a]

            dp_prev = ps.car_pos[:, :, None, :] - ps.car_pos[:, None, :, :]
            d2_prev = (dp_prev * dp_prev).sum(dim=-1)                    # [N, o, a]
            valid_pair = opp_mask[None, :, :] & newly_demoed[:, :, None] & prev_alive[:, None, :]
            inf_val = torch.full_like(d2_prev, float("inf"))
            masked_d2 = torch.where(valid_pair, d2_prev, inf_val)
            best_d2, best_a = masked_d2.min(dim=-1)  # [N, o]
            has_demo = torch.isfinite(best_d2)
            demo_cnt.scatter_add_(1, best_a, has_demo.to(torch.float32))
            out["demo"] = w.demo * demo_cnt
        else:
            out["demo"] = zero_nc

        # 13: demoed
        if w.demoed != 0.0:
            newly_demoed = ((ps.is_demoed < 0.5) & (cs.is_demoed > 0.5)).to(torch.float32)
            out["demoed"] = w.demoed * newly_demoed
        else:
            out["demoed"] = zero_nc

        for k in REWARD_TERM_NAMES:
            out[k] = self._finite_or_zero(out[k])
        return out

    def reference(self, cur: State | torch.Tensor, prev: State | torch.Tensor | None,
                  goal: torch.Tensor, *, n_cars: int | None = None,
                  n_blue: int | None = None,
                  block_sums: torch.Tensor | None = None) -> torch.Tensor:
        """Pure-PyTorch reference implementation matching ``esim_configurable_reward``."""
        t = self.terms(cur, prev, goal, n_cars=n_cars, n_blue=n_blue)
        stacked = torch.stack([t[name] for name in REWARD_TERM_NAMES], dim=0)  # [14, N, C]
        r_ind = self._finite_or_zero(stacked.sum(dim=0))                        # [N, C]

        N, C = r_ind.shape
        nb = self._n_blue if n_blue is None else n_blue
        nb_int = C // 2 if nb is None else int(nb)
        n_orange = C - nb_int
        w = self.weights

        if block_sums is not None:
            nb_blocks = (N + REW_BLOCK_SIZE - 1) // REW_BLOCK_SIZE
            if tuple(block_sums.shape) != (nb_blocks, 2, NUM_REWARD_TERMS):
                raise ValueError(
                    f"block_sums shape {tuple(block_sums.shape)} != expected {(nb_blocks, 2, NUM_REWARD_TERMS)}"
                )
            for b in range(nb_blocks):
                s0 = b * REW_BLOCK_SIZE
                s1 = min(s0 + REW_BLOCK_SIZE, N)
                sl = stacked[:, s0:s1, :]
                block_sums[b, 0].copy_(sl.sum(dim=(1, 2), dtype=torch.float64))
                block_sums[b, 1].copy_(sl.abs().sum(dim=(1, 2), dtype=torch.float64))

        if w.team_spirit != 0.0 or w.zero_sum != 0.0:
            ts = max(0.0, min(1.0, float(w.team_spirit)))
            zs = max(0.0, min(1.0, float(w.zero_sum)))
            mean_blue = (
                r_ind[:, :nb_int].sum(dim=1, keepdim=True) / float(nb_int)
                if nb_int > 0 else torch.zeros((N, 1), dtype=torch.float32, device=r_ind.device)
            )
            mean_orange = (
                r_ind[:, nb_int:].sum(dim=1, keepdim=True) / float(n_orange)
                if n_orange > 0 else torch.zeros((N, 1), dtype=torch.float32, device=r_ind.device)
            )
            is_orange = (torch.arange(C, device=r_ind.device) >= nb_int)[None, :]
            team_mean = torch.where(is_orange, mean_orange, mean_blue)
            opp_mean = torch.where(is_orange, mean_blue, mean_orange)
            res = self._finite_or_zero((1.0 - ts) * r_ind + ts * team_mean - zs * opp_mean)
        else:
            res = r_ind

        return res.to(self.dtype) if res.dtype != self.dtype else res

    def __call__(self, cur: State | torch.Tensor, prev: State | torch.Tensor | None = None,
                 goal: torch.Tensor | None = None, *, n_cars: int | None = None,
                 n_blue: int | None = None, out: torch.Tensor | None = None,
                 block_sums: torch.Tensor | None = None) -> torch.Tensor:
        # Support Env-style 2-arg call: reward(state, goal) -> prev defaults to cur
        if goal is None and isinstance(prev, torch.Tensor) and prev.ndim == 1 and not prev.is_floating_point():
            goal = prev
            prev = None
        if goal is None:
            raise ValueError("goal tensor [n_sims] is required")

        if isinstance(cur, torch.Tensor):
            N = cur.shape[0]
            C, _ = _infer_n_cars_from_width(cur.shape[1], n_cars)
            dev = cur.device
        else:
            N, C = cur.boost.shape
            dev = cur.boost.device

        nb = self._n_blue if n_blue is None else n_blue
        nb_int = C // 2 if nb is None else int(nb)

        if not self.force_pytorch and dev.type == "cuda" and goal.is_cuda and has_v3_kernels():
            cur_info = _extract_raw_state_ptr(cur, N, C)
            prev_info = None if prev is None else _extract_raw_state_ptr(prev, N, C)
            if cur_info is not None and (prev is None or (prev_info is not None and prev_info[1] == cur_info[1])):
                lib = _get_v3_lib()
                if lib is not None:
                    cur_ptr, car_stride, raw_dev = cur_info
                    prev_ptr = 0 if prev_info is None else prev_info[0]
                    g_i32 = goal.to(device=raw_dev, dtype=torch.int32).contiguous()
                    res = torch.empty((N, C), dtype=self.dtype, device=raw_dev) if out is None else out
                    if res.dtype not in (torch.float32, torch.bfloat16) or not res.is_contiguous():
                        raise ValueError("out must be a contiguous float32 or bfloat16 tensor")
                    bs_ptr = 0
                    if block_sums is not None:
                        exp_shape = self.block_sums_shape(N)
                        if (tuple(block_sums.shape) != exp_shape
                                or block_sums.dtype != torch.float64
                                or not block_sums.is_contiguous()
                                or not block_sums.is_cuda):
                            raise ValueError(
                                f"block_sums must be contiguous CUDA float64 of shape {exp_shape}, "
                                f"got {tuple(block_sums.shape)} {block_sums.dtype}"
                            )
                        bs_ptr = block_sums.data_ptr()
                    w_c = self.weights.to_ctypes()
                    out_bf16 = 1 if res.dtype == torch.bfloat16 else 0
                    stream = ctypes.c_void_p(torch.cuda.current_stream(raw_dev).cuda_stream)
                    with torch.cuda.device(raw_dev):
                        rc = lib.esim_configurable_reward(
                            ctypes.c_void_p(cur_ptr),
                            ctypes.c_void_p(prev_ptr),
                            ctypes.c_void_p(g_i32.data_ptr()),
                            int(N), int(C), int(nb_int), int(car_stride),
                            ctypes.byref(w_c), out_bf16,
                            ctypes.c_void_p(res.data_ptr()),
                            ctypes.c_void_p(bs_ptr),
                            stream,
                        )
                    _check_v3(lib, rc)
                    return res

        res = self.reference(cur, prev, goal, n_cars=C, n_blue=nb_int, block_sums=block_sums)
        if out is not None:
            out.copy_(res)
            return out
        return res
