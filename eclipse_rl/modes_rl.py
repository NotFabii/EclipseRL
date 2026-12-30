"""Mode-specific observations, rewards, presets, and environment wrapper for EclipseRL v3.1.

Supports all 6 Rocket League game modes plus custom maps:
  - ``soccar`` / ``custom``
  - ``hoops``
  - ``dropshot``
  - ``snowday``
  - ``heatseeker``
  - ``rumble``

All observations and rewards are:
  - Fully vectorized PyTorch ops (CPU & CUDA, zero host synchronizations, CUDA-graph recordable)
  - Strictly team-symmetric (Blue vs Orange 180-degree Z-flip invariance)
  - Numerically safe (zero NaNs/Infs even on degenerate/zero-norm states or missing optional fields)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from .actions import RumbleAction
from .env import BACK_WALL_Y, BALL_MAX_SPEED, CAR_MAX_SPEED, DefaultObs, DefaultReward, Env, LookupTableAction, sum_terms
from .sim import (
    DROPSHOT_TILE_POSITIONS,
    DROPSHOT_TILES,
    PWR_FREEZER,
    PWR_SPIKES,
    State,
    StateExt,
)

# ------------------------------------------------------------------------------------------------ mode constants
# Matches sim/core/modes.cuh exactly so PyTorch obs/rewards and pure-NumPy RLBot export agree bit-for-bit.
VALID_MODES: tuple[str, ...] = (
    "soccar",
    "hoops",
    "dropshot",
    "snowday",
    "heatseeker",
    "rumble",
    "custom",
)

POS_SCALE: float = 1.0 / 2300.0
NUM_POWERUPS: int = 12  # 0 (none) + 11 Rumble powerups

# Hoops geometry (Unreal units)
HOOPS_EXTENT_X: float = 2966.0
HOOPS_EXTENT_Y: float = 3581.0
HOOPS_RIM_Y: float = 3232.0
HOOPS_RIM_Z: float = 365.0
HOOPS_RIM_RX: float = 720.0
HOOPS_RIM_RY: float = 349.0
HOOPS_GOAL_TRIGGER_Z: float = 275.0
HOOPS_BALL_RADIUS: float = 96.3831

# Heatseeker constants
HS_INIT_SPEED: float = 2900.0
HS_MAX_SPEED: float = 4600.0
HS_GOAL_TARGET_Z: float = 350.0

# Snowday constants
PUCK_HALF_H: float = 31.05
PUCK_ANG_SCALE: float = 6.0

# Dropshot constants
DS_SIDE_TILES: int = 70
DS_HEX_R: float = 443.40501
DS_MAX_DIST: float = 6000.0
DS_ZONE_X: float = 1152.0  # 1.5 * 768 uu -> symmetric left / center / right sectors

# Rumble constants
RUMBLE_CHARGE_TIME: float = 10.0
RUMBLE_EFFECT_RANGE: float = 2300.0

# Extra observation dimensions appended by ModeObs per mode
MODE_EXTRA_DIMS: dict[str, int] = {
    "soccar": 0,
    "custom": 0,
    "hoops": 18,
    "heatseeker": 6,
    "snowday": 8,
    "dropshot": 22,
    "rumble": 24,
}

# Standard Rocket League team sizes per mode
MODE_DEFAULT_TEAM_SIZE: dict[str, int] = {
    "soccar": 2,
    "custom": 2,
    "hoops": 2,
    "dropshot": 3,
    "snowday": 3,
    "heatseeker": 2,
    "rumble": 3,
}

# Single-step teleport thresholds for sync-free reset detection in stateful rewards
_BALL_TELEPORT_SQ: float = 700.0 ** 2
_CAR_TELEPORT_SQ: float = 450.0 ** 2


def _normalize_mode(mode: str) -> str:
    key = str(mode).strip().lower()
    if key not in VALID_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}")
    return key


def _default_device(base_obs=None, device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if base_obs is not None and getattr(base_obs, "device", None) is not None:
        return torch.device(base_obs.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_dropshot_mirror_index() -> torch.Tensor:
    """Index of the 180-degree rotated Dropshot tile (-cx, -cy) for every tile 0..139."""
    p = DROPSHOT_TILE_POSITIONS  # [140, 2]
    d = (p[:, None, :] + p[None, :, :]).abs().sum(dim=-1)
    return d.argmin(dim=1).to(torch.long)


DROPSHOT_MIRROR_INDEX: torch.Tensor = _build_dropshot_mirror_index()


def _build_dropshot_zone_weights() -> tuple[torch.Tensor, torch.Tensor]:
    """Build [3, 70] normalized averaging matrices for (left, center, right) sectors on own (0..69) & opp (70..139)."""
    own_x = DROPSHOT_TILE_POSITIONS[:DS_SIDE_TILES, 0]
    opp_x = DROPSHOT_TILE_POSITIONS[DS_SIDE_TILES:, 0]

    def _side_mat(xs: torch.Tensor) -> torch.Tensor:
        masks = torch.stack(
            (xs < -DS_ZONE_X, (xs >= -DS_ZONE_X) & (xs <= DS_ZONE_X), xs > DS_ZONE_X),
            dim=0,
        ).to(torch.float32)  # [3, 70]
        counts = masks.sum(dim=1, keepdim=True).clamp_min(1.0)
        return masks / counts

    return _side_mat(own_x), _side_mat(opp_x)


_DS_OWN_ZONE_W, _DS_OPP_ZONE_W = _build_dropshot_zone_weights()


# ------------------------------------------------------------------------------------------------ base classes
class ObsBuilder:
    """Base interface for vectorized EclipseRL observation builders."""

    recordable: bool = True

    def size(self, n_actions_dims: int = 8) -> int:
        raise NotImplementedError

    @property
    def obs_dim(self) -> int:
        return self.size()

    def __call__(self, s: State, prev_action: torch.Tensor, n_blue: int | None = None) -> torch.Tensor:
        raise NotImplementedError


class RewardFn:
    """Base interface for vectorized EclipseRL reward functions.

    Subclasses return a ``dict[str, torch.Tensor]`` of named per-agent reward terms (each ``[N, C]``)
    for seamless ``Env`` / ``TrainLog`` ``reward_share/*`` reporting, and expose ``total(s, goal)``.
    """

    recordable: bool = True

    def reset(self) -> None:
        """Clear any stateful step-to-step buffers (optional for stateless rewards)."""

    def __call__(self, s: State, goal: torch.Tensor) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def total(self, s: State, goal: torch.Tensor) -> torch.Tensor:
        """Compute the summed scalar reward tensor ``[N, C]``."""
        return sum_terms(self(s, goal))


# ------------------------------------------------------------------------------------------------ ModeObs
class ModeObs(ObsBuilder):
    """Wraps any base observation builder (default: ``DefaultObs``) and appends team-symmetric mode features.

    Canonical per-agent frame matches ``DefaultObs``:
      - Blue cars (``team == 0``): world coordinates ``(x, y, z)``, opponent goal at ``+Y``
      - Orange cars (``team == 1``): 180-degree Z-rotated ``(-x, -y, z)``, opponent goal at ``+Y``

    Extra feature counts (``extra_dim``):
      - ``soccar`` / ``custom``: 0 (clean pass-through)
      - ``hoops``: 18 (car & ball vectors/distances to opp & own rim + ball/car rim height deltas)
      - ``heatseeker``: 6 (target_team perspective + attacking/defending flags + ball speed & goal vel ratios)
      - ``snowday``: 8 (puck horizontal slide heading/speed, yaw spin, tilt spin, elevation)
      - ``dropshot``: 22 (ball charge, opp/own tile damage & open-hole stats, 3-zone pooled damage,
        nearest open hole dir/dist on opp & own sides, ball-over-open-hole indicator)
      - ``rumble``: 24 (own powerup 12-dim one-hot, timer, ready/active/active-duration flags,
        freeze & own/opp spikes flags, teammate & opponent powerup summaries)

    Exposes ``.mode``, ``.base_obs``, ``.extra_dim``, and ``.obs_dim`` for ``rlbot_export``.
    """

    def __init__(
        self,
        base_obs=None,
        mode: str = "soccar",
        max_team_size: int = 3,
        device: str | torch.device | None = None,
    ):
        self.mode: str = _normalize_mode(mode)
        self.device: torch.device = _default_device(base_obs, device)
        self.base_obs = (
            base_obs
            if base_obs is not None
            else DefaultObs(max_team_size=max_team_size, device=self.device)
        )
        self.extra_dim: int = MODE_EXTRA_DIMS[self.mode]
        self.recordable: bool = bool(
            type(self.base_obs) in (DefaultObs,)
            or getattr(self.base_obs, "recordable", False)
            or getattr(self.base_obs, "uses_ext_state", False)
        )
        self._cache: dict[torch.device, dict[str, torch.Tensor]] = {}
        if self.device.type == "cpu" or torch.cuda.is_available():
            self._get_const(self.device)

    @property
    def uses_ext_state(self) -> bool:
        return bool(getattr(self.base_obs, "uses_ext_state", False))

    def size(self, n_actions_dims: int = 8) -> int:
        if hasattr(self.base_obs, "size"):
            try:
                base_dim = int(self.base_obs.size(n_actions_dims))
            except TypeError:
                base_dim = int(self.base_obs.size())
        else:
            base_dim = int(self.base_obs.obs_dim)
        return base_dim + self.extra_dim

    @property
    def obs_dim(self) -> int:
        return self.size()

    def unused_inputs(self, n_cars: int, n_blue: int | None = None) -> list[int]:
        """Delegate unused base car slot indices (extra mode features are appended at the end)."""
        fn = getattr(self.base_obs, "unused_inputs", None)
        if fn is None:
            return []
        try:
            return list(fn(n_cars, n_blue))
        except TypeError:
            return list(fn(n_cars))

    def _get_const(self, device: torch.device) -> dict[str, torch.Tensor]:
        c = self._cache.get(device)
        if c is not None:
            return c
        c = {
            "opp_rim": torch.tensor([0.0, HOOPS_RIM_Y, HOOPS_RIM_Z], dtype=torch.float32, device=device),
            "own_rim": torch.tensor([0.0, -HOOPS_RIM_Y, HOOPS_RIM_Z], dtype=torch.float32, device=device),
            "hs_opp_goal": torch.tensor([0.0, BACK_WALL_Y, HS_GOAL_TARGET_Z], dtype=torch.float32, device=device),
            "hs_own_goal": torch.tensor([0.0, -BACK_WALL_Y, HS_GOAL_TARGET_Z], dtype=torch.float32, device=device),
            "ds_mirror": DROPSHOT_MIRROR_INDEX.to(device=device),
            "ds_own_pos": DROPSHOT_TILE_POSITIONS[:DS_SIDE_TILES].to(device=device),
            "ds_opp_pos": DROPSHOT_TILE_POSITIONS[DS_SIDE_TILES:].to(device=device),
            "ds_own_zone_w": _DS_OWN_ZONE_W.to(device=device),
            "ds_opp_zone_w": _DS_OPP_ZONE_W.to(device=device),
            "pwr_eye": torch.eye(NUM_POWERUPS, dtype=torch.float32, device=device),
        }
        self._cache[device] = c
        return c

    @staticmethod
    def _team_flip_sign(s: State) -> torch.Tensor:
        """Returns [N, C, 3] multiplier: (+1, +1, +1) for Blue, (-1, -1, +1) for Orange."""
        xy_sign = torch.where(s.team > 0.5, -1.0, 1.0)  # [N, C]
        ones = torch.ones_like(xy_sign)
        return torch.stack((xy_sign, xy_sign, ones), dim=-1)  # [N, C, 3]

    def _hoops_features(self, s: State, flip3: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
        # Canonical coordinates per car [N, C, 3]
        car_p = s.car_pos * flip3
        ball_p = s.ball_pos[:, None, :] * flip3

        opp_rim = c["opp_rim"].view(1, 1, 3)
        own_rim = c["own_rim"].view(1, 1, 3)

        car_to_opp = opp_rim - car_p
        car_to_own = own_rim - car_p
        ball_to_opp = opp_rim - ball_p
        ball_to_own = own_rim - ball_p

        car_d_opp = torch.sqrt((car_to_opp * car_to_opp).sum(dim=-1, keepdim=True).clamp_min(1e-6))
        car_d_own = torch.sqrt((car_to_own * car_to_own).sum(dim=-1, keepdim=True).clamp_min(1e-6))
        ball_d_opp = torch.sqrt((ball_to_opp * ball_to_opp).sum(dim=-1, keepdim=True).clamp_min(1e-6))
        ball_d_own = torch.sqrt((ball_to_own * ball_to_own).sum(dim=-1, keepdim=True).clamp_min(1e-6))

        ball_dz = (ball_p[..., 2:3] - HOOPS_RIM_Z) * (1.0 / 1000.0)
        car_dz = (car_p[..., 2:3] - HOOPS_RIM_Z) * (1.0 / 1000.0)

        return torch.cat(
            (
                car_to_opp * POS_SCALE,
                car_d_opp * POS_SCALE,
                car_to_own * POS_SCALE,
                car_d_own * POS_SCALE,
                ball_to_opp * POS_SCALE,
                ball_d_opp * POS_SCALE,
                ball_to_own * POS_SCALE,
                ball_d_own * POS_SCALE,
                ball_dz,
                car_dz,
            ),
            dim=-1,
        )  # [N, C, 18]

    def _heatseeker_features(self, s: State, flip3: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
        N, C = s.boost.shape
        dev = s.boost.device

        if s.target_team is not None:
            tt = s.target_team.to(device=dev, dtype=torch.int64)[:, None]  # [N, 1]
            car_team = (s.team > 0.5).to(torch.int64)                      # [N, C]: 0 blue, 1 orange
            is_att = (tt == (1 - car_team)).to(torch.float32)
            is_def = (tt == car_team).to(torch.float32)
            target_dir = is_att - is_def
        else:
            z = torch.zeros((N, C), dtype=torch.float32, device=dev)
            target_dir, is_att, is_def = z, z, z

        ball_p = s.ball_pos[:, None, :] * flip3
        ball_v = s.ball_vel[:, None, :] * flip3
        ball_spd = torch.sqrt((ball_v * ball_v).sum(dim=-1).clamp_min(0.0))
        spd_ratio = (ball_spd * (1.0 / HS_MAX_SPEED)).clamp(0.0, 1.5)

        to_opp = c["hs_opp_goal"].view(1, 1, 3) - ball_p
        to_own = c["hs_own_goal"].view(1, 1, 3) - ball_p
        inv_opp = torch.rsqrt((to_opp * to_opp).sum(dim=-1).clamp_min(1.0))
        inv_own = torch.rsqrt((to_own * to_own).sum(dim=-1).clamp_min(1.0))
        vel_opp = ((ball_v * to_opp).sum(dim=-1) * inv_opp) * (1.0 / HS_MAX_SPEED)
        vel_own = ((ball_v * to_own).sum(dim=-1) * inv_own) * (1.0 / HS_MAX_SPEED)

        return torch.stack((target_dir, is_att, is_def, spd_ratio, vel_opp, vel_own), dim=-1)  # [N, C, 6]

    def _snowday_features(self, s: State, flip3: torch.Tensor) -> torch.Tensor:
        ball_p = s.ball_pos[:, None, :] * flip3
        ball_v = s.ball_vel[:, None, :] * flip3
        ball_w = s.ball_ang[:, None, :] * flip3

        vx, vy = ball_v[..., 0], ball_v[..., 1]
        spd_xy = torch.sqrt((vx * vx + vy * vy).clamp_min(0.0))
        moving = (spd_xy > 10.0).to(torch.float32)
        inv_xy = moving / spd_xy.clamp_min(1.0)
        hx = vx * inv_xy
        hy = vy * inv_xy
        spd_norm = (spd_xy * (1.0 / BALL_MAX_SPEED)).clamp(0.0, 1.5)

        wx = (ball_w[..., 0] * (1.0 / PUCK_ANG_SCALE)).clamp(-2.0, 2.0)
        wy = (ball_w[..., 1] * (1.0 / PUCK_ANG_SCALE)).clamp(-2.0, 2.0)
        wz = (ball_w[..., 2] * (1.0 / PUCK_ANG_SCALE)).clamp(-2.0, 2.0)
        tilt_mag = (torch.sqrt((ball_w[..., 0] ** 2 + ball_w[..., 1] ** 2).clamp_min(0.0)) * (1.0 / PUCK_ANG_SCALE)).clamp(0.0, 2.0)
        elev = ((ball_p[..., 2] - PUCK_HALF_H) * (1.0 / 500.0)).clamp(0.0, 4.0)

        return torch.stack((hx, hy, spd_norm, wz, tilt_mag, wx, wy, elev), dim=-1)  # [N, C, 8]

    def _dropshot_features(self, s: State, flip3: torch.Tensor, c: dict[str, torch.Tensor]) -> torch.Tensor:
        N, C = s.boost.shape
        dev = s.boost.device
        if s.tiles is None and s.ball_charge is None:
            return torch.zeros((N, C, MODE_EXTRA_DIMS["dropshot"]), dtype=torch.float32, device=dev)

        # Ball charge [N] -> [N, C, 3]
        if s.ball_charge is not None:
            ch = s.ball_charge.to(device=dev, dtype=torch.float32)
        else:
            ch = torch.zeros(N, dtype=torch.float32, device=dev)
        ch_norm = (ch * 0.5).clamp(0.0, 1.0)[:, None].expand(N, C)
        ch_is1 = ((ch >= 0.5) & (ch < 1.5)).to(torch.float32)[:, None].expand(N, C)
        ch_is2 = (ch >= 1.5).to(torch.float32)[:, None].expand(N, C)
        charge_feats = torch.stack((ch_norm, ch_is1, ch_is2), dim=-1)  # [N, C, 3]

        if s.tiles is None:
            zeros_rest = torch.zeros((N, C, MODE_EXTRA_DIMS["dropshot"] - 3), dtype=torch.float32, device=dev)
            return torch.cat((charge_feats, zeros_rest), dim=-1)

        tiles_b = s.tiles.to(device=dev, dtype=torch.float32)  # [N, 140], Blue canonical (0..69 own, 70..139 opp)
        tiles_o = tiles_b.index_select(1, c["ds_mirror"])      # [N, 140], Orange canonical (0..69 own, 70..139 opp)

        def _half_stats(tiles_side: torch.Tensor, ball_xy: torch.Tensor) -> torch.Tensor:
            """Compute 19 tile features for one canonical team perspective [N, 19]."""
            own_t = tiles_side[:, :DS_SIDE_TILES]   # [N, 70]
            opp_t = tiles_side[:, DS_SIDE_TILES:]   # [N, 70]

            opp_dmg = (opp_t * 0.5).mean(dim=1, keepdim=True)
            opp_open_mask = (opp_t >= 1.5)
            opp_open = opp_open_mask.to(torch.float32).mean(dim=1, keepdim=True)
            own_dmg = (own_t * 0.5).mean(dim=1, keepdim=True)
            own_open_mask = (own_t >= 1.5)
            own_open = own_open_mask.to(torch.float32).mean(dim=1, keepdim=True)

            # 3-zone pooled mean damage (left, center, right) in [0, 1]
            opp_zones = (opp_t * 0.5) @ c["ds_opp_zone_w"].t()  # [N, 3]
            own_zones = (own_t * 0.5) @ c["ds_own_zone_w"].t()  # [N, 3]

            def _nearest_hole(open_mask: torch.Tensor, tile_pos: torch.Tensor):
                # tile_pos: [70, 2], ball_xy: [N, 2]
                diff = tile_pos[None, :, :] - ball_xy[:, None, :]  # [N, 70, 2]
                d2 = (diff * diff).sum(dim=-1)                     # [N, 70]
                has_hole = open_mask.any(dim=1)                    # [N] bool
                masked_d2 = torch.where(open_mask, d2, torch.full_like(d2, 1e18))
                min_d2, best_idx = masked_d2.min(dim=1)            # [N], [N]
                dist = torch.sqrt(min_d2.clamp_min(0.0))           # [N]
                has_f = has_hole.to(torch.float32)
                best_diff = diff.gather(1, best_idx[:, None, None].expand(N, 1, 2)).squeeze(1)  # [N, 2]
                inv_d = has_f / dist.clamp_min(1.0)
                dir_xy = best_diff * inv_d[:, None]
                dist_norm = (dist * (1.0 / DS_MAX_DIST)).clamp(0.0, 1.5) * has_f
                over = (has_hole & (dist <= DS_HEX_R)).to(torch.float32)
                return torch.cat((has_f[:, None], dir_xy, dist_norm[:, None]), dim=-1), over

            opp_hole_f, over_opp = _nearest_hole(opp_open_mask, c["ds_opp_pos"])
            own_hole_f, over_own = _nearest_hole(own_open_mask, c["ds_own_pos"])
            over_ind = (over_opp - over_own)[:, None]

            return torch.cat(
                (opp_dmg, opp_open, own_dmg, own_open, opp_zones, own_zones, opp_hole_f, own_hole_f, over_ind),
                dim=-1,
            )  # [N, 19]

        ball_xy_b = s.ball_pos[:, :2]
        ball_xy_o = -ball_xy_b
        feat_b = _half_stats(tiles_b, ball_xy_b)  # [N, 19]
        feat_o = _half_stats(tiles_o, ball_xy_o)  # [N, 19]

        is_orange = (s.team > 0.5).unsqueeze(-1)  # [N, C, 1]
        tile_feats = torch.where(is_orange, feat_o[:, None, :], feat_b[:, None, :])  # [N, C, 19]
        return torch.cat((charge_feats, tile_feats), dim=-1)  # [N, C, 22]

    def _rumble_features(self, s: State, c: dict[str, torch.Tensor]) -> torch.Tensor:
        N, C = s.boost.shape
        dev = s.boost.device
        if s.powerup is None:
            out = torch.zeros((N, C, MODE_EXTRA_DIMS["rumble"]), dtype=torch.float32, device=dev)
            out[..., 0] = 1.0  # PWR_NONE one-hot
            return out

        pwr = s.powerup.to(device=dev, dtype=torch.long).clamp(0, NUM_POWERUPS - 1)  # [N, C]
        if s.powerup_timer is not None:
            tmr = s.powerup_timer.to(device=dev, dtype=torch.float32)
        else:
            tmr = torch.zeros((N, C), dtype=torch.float32, device=dev)
        if s.powerup_active is not None:
            act_b = s.powerup_active.to(device=dev) > 0
        else:
            act_b = torch.zeros((N, C), dtype=torch.bool, device=dev)

        onehot = c["pwr_eye"][pwr]                                    # [N, C, 12]
        tmr_norm = (tmr * (1.0 / RUMBLE_CHARGE_TIME)).clamp(0.0, 1.0) # [N, C]
        has_item = (pwr > 0).to(torch.float32)                        # [N, C]
        act_f = act_b.to(torch.float32)                               # [N, C]
        ready_f = ((pwr > 0) & (~act_b)).to(torch.float32)            # [N, C]
        act_dur = act_f * tmr_norm                                    # [N, C]

        # Global freeze flag: any car has active Freezer
        freeze_any = ((pwr == PWR_FREEZER) & act_b).any(dim=1, keepdim=True).to(torch.float32).expand(N, C)

        # Pairwise team relationship matrices [N, C, C] (pure tensor ops, works for any symmetric/asymmetric team sizes)
        car_team = (s.team > 0.5)                                     # [N, C]
        same_team = (car_team[:, :, None] == car_team[:, None, :])    # [N, C, C]
        eye_c = torch.eye(C, dtype=torch.bool, device=dev)[None, :, :]
        mate_mask = same_team & (~eye_c)                              # [N, C, C]
        opp_mask = ~same_team                                         # [N, C, C]

        spikes_act = ((pwr == PWR_SPIKES) & act_b)                    # [N, C]
        own_team_spikes = (same_team & spikes_act[:, None, :]).any(dim=2).to(torch.float32)  # [N, C]
        opp_team_spikes = (opp_mask & spikes_act[:, None, :]).any(dim=2).to(torch.float32)   # [N, C]

        mate_f = mate_mask.to(torch.float32)
        opp_f = opp_mask.to(torch.float32)
        mate_cnt = mate_f.sum(dim=2).clamp_min(1.0)                   # [N, C]
        opp_cnt = opp_f.sum(dim=2).clamp_min(1.0)                     # [N, C]

        mate_has_frac = (mate_f * has_item[:, None, :]).sum(dim=2) / mate_cnt
        mate_act_frac = (mate_f * act_f[:, None, :]).sum(dim=2) / mate_cnt
        opp_has_frac = (opp_f * has_item[:, None, :]).sum(dim=2) / opp_cnt
        opp_act_frac = (opp_f * act_f[:, None, :]).sum(dim=2) / opp_cnt
        opp_max_act_tmr = (opp_f * act_dur[:, None, :]).max(dim=2).values

        scalars = torch.stack(
            (
                tmr_norm,
                ready_f,
                act_f,
                act_dur,
                freeze_any,
                own_team_spikes,
                opp_team_spikes,
                mate_has_frac,
                mate_act_frac,
                opp_has_frac,
                opp_act_frac,
                opp_max_act_tmr,
            ),
            dim=-1,
        )  # [N, C, 12]
        return torch.cat((onehot, scalars), dim=-1)  # [N, C, 24]

    def mode_features(self, s: State) -> torch.Tensor:
        """Compute only the mode-specific features with shape ``[N, C, extra_dim]``."""
        N, C = s.boost.shape
        if self.extra_dim == 0:
            return s.boost.new_empty((N, C, 0))
        dev = s.boost.device
        c = self._get_const(dev)
        if self.mode == "rumble":
            return self._rumble_features(s, c)
        flip3 = self._team_flip_sign(s)
        if self.mode == "hoops":
            return self._hoops_features(s, flip3, c)
        if self.mode == "heatseeker":
            return self._heatseeker_features(s, flip3, c)
        if self.mode == "snowday":
            return self._snowday_features(s, flip3)
        if self.mode == "dropshot":
            return self._dropshot_features(s, flip3, c)
        return s.boost.new_empty((N, C, 0))

    def __call__(self, s: State, prev_action: torch.Tensor, n_blue: int | None = None) -> torch.Tensor:
        """Returns ``[N * C, base_dim + extra_dim]``."""
        nb = getattr(self, "_n_blue", None) if n_blue is None else n_blue
        if nb is not None:
            base = self.base_obs(s, prev_action, n_blue=nb)
        else:
            base = self.base_obs(s, prev_action)
        if self.extra_dim == 0:
            return base
        N, C = s.boost.shape
        extra = self.mode_features(s).reshape(N * C, self.extra_dim)
        return torch.cat((base, extra), dim=-1)


# ------------------------------------------------------------------------------------------------ shared reward utils
def _team_sign(s: State) -> torch.Tensor:
    """[N, C] float32: +1.0 for Blue (team==0), -1.0 for Orange (team==1)."""
    return torch.where(s.team > 0.5, -1.0, 1.0)


def _goal_diff(goal: torch.Tensor) -> torch.Tensor:
    """[N, 1] float32: +1.0 if Blue scored, -1.0 if Orange scored, 0.0 otherwise."""
    return ((goal == 1).to(torch.float32) - (goal == 2).to(torch.float32))[:, None]


def _vel_to_ball(s: State) -> torch.Tensor:
    """[N, C] normalized car velocity projected toward the ball."""
    to_ball = s.ball_pos[:, None, :] - s.car_pos
    inv_d = torch.rsqrt((to_ball * to_ball).sum(dim=-1).clamp_min(1.0))
    return ((s.car_vel * to_ball).sum(dim=-1) * inv_d) * (1.0 / CAR_MAX_SPEED)


def _ball_vel_to_points(
    ball_pos: torch.Tensor,
    ball_vel: torch.Tensor,
    pos_o: tuple[float, float, float],
    pos_b: tuple[float, float, float],
    speed_norm: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """([N, 1], [N, 1]) ball velocity projected toward Orange target (+Y) and Blue target (-Y)."""
    dx_o = pos_o[0] - ball_pos[:, 0:1]
    dy_o = pos_o[1] - ball_pos[:, 1:2]
    dz_o = pos_o[2] - ball_pos[:, 2:3]
    inv_o = torch.rsqrt((dx_o * dx_o + dy_o * dy_o + dz_o * dz_o).clamp_min(1.0))
    v_o = (ball_vel[:, 0:1] * dx_o + ball_vel[:, 1:2] * dy_o + ball_vel[:, 2:3] * dz_o) * inv_o * (1.0 / speed_norm)

    dx_b = pos_b[0] - ball_pos[:, 0:1]
    dy_b = pos_b[1] - ball_pos[:, 1:2]
    dz_b = pos_b[2] - ball_pos[:, 2:3]
    inv_b = torch.rsqrt((dx_b * dx_b + dy_b * dy_b + dz_b * dz_b).clamp_min(1.0))
    v_b = (ball_vel[:, 0:1] * dx_b + ball_vel[:, 1:2] * dy_b + ball_vel[:, 2:3] * dz_b) * inv_b * (1.0 / speed_norm)
    return v_o, v_b


def _detect_step_valid(s: State, prev_valid: torch.Tensor, prev_ball_pos: torch.Tensor,
                       prev_car_pos: torch.Tensor, prev_demo: torch.Tensor) -> torch.Tensor:
    """[N, 1] float32: 1.0 when continuous from previous step, 0.0 on first step or after reset/teleport."""
    bd = s.ball_pos - prev_ball_pos
    ball_jump = (bd * bd).sum(dim=-1, keepdim=True) > _BALL_TELEPORT_SQ
    cd = s.car_pos - prev_car_pos
    car_jump_sq = (cd * cd).sum(dim=-1)
    active = (prev_demo < 0.5) & (s.is_demoed < 0.5)
    car_jump = (active & (car_jump_sq > _CAR_TELEPORT_SQ)).any(dim=1, keepdim=True)
    return prev_valid * (~(ball_jump | car_jump)).to(torch.float32)


# ------------------------------------------------------------------------------------------------ DropshotReward
class DropshotReward(RewardFn):
    """Vectorized team-symmetric Dropshot reward.

    Rewards:
      - ``goal``: zero-sum floor-hole goals
      - ``tile_damage``: damaging/breaking opponent tiles minus own-half tile damage
      - ``ball_charge``: charging the ball to higher damage tiers on car touches
      - ``hole_drop``: zero-sum downward drop pressure directly over open opponent holes
      - ``touch``: ball touches (scaled slightly by ball charge)
      - ``vel_to_ball``: approach velocity toward the ball
    """

    recordable = True

    def __init__(
        self,
        w_goal: float = 15.0,
        w_tile_damage: float = 0.6,
        w_own_tile_damage: float = 0.6,
        w_charge: float = 1.0,
        w_hole_drop: float = 1.5,
        w_touch: float = 0.6,
        w_vel_to_ball: float = 0.15,
    ):
        self.w_goal = float(w_goal)
        self.w_tile_damage = float(w_tile_damage)
        self.w_own_tile_damage = float(w_own_tile_damage)
        self.w_charge = float(w_charge)
        self.w_hole_drop = float(w_hole_drop)
        self.w_touch = float(w_touch)
        self.w_vel_to_ball = float(w_vel_to_ball)
        self._bufs: dict[tuple[int, int, torch.device], dict[str, torch.Tensor]] = {}
        self._pos_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    def reset(self) -> None:
        for buf in self._bufs.values():
            for t in buf.values():
                t.zero_()

    def _get_pos(self, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._pos_cache.get(dev)
        if pair is None:
            pair = (
                DROPSHOT_TILE_POSITIONS[:DS_SIDE_TILES].to(dev),
                DROPSHOT_TILE_POSITIONS[DS_SIDE_TILES:].to(dev),
            )
            self._pos_cache[dev] = pair
        return pair

    def _get_buf(self, s: State) -> dict[str, torch.Tensor]:
        n, c = s.boost.shape
        dev = s.boost.device
        key = (n, c, dev)
        buf = self._bufs.get(key)
        if buf is None:
            buf = {
                "prev_valid": torch.zeros((n, 1), dtype=torch.float32, device=dev),
                "prev_ball_pos": torch.zeros((n, 3), dtype=torch.float32, device=dev),
                "prev_car_pos": torch.zeros((n, c, 3), dtype=torch.float32, device=dev),
                "prev_demo": torch.zeros((n, c), dtype=torch.float32, device=dev),
                "prev_blue_dmg": torch.zeros((n, 1), dtype=torch.float32, device=dev),
                "prev_orange_dmg": torch.zeros((n, 1), dtype=torch.float32, device=dev),
                "prev_charge": torch.zeros((n, 1), dtype=torch.float32, device=dev),
            }
            self._bufs[key] = buf
        return buf

    def __call__(self, s: State, goal: torch.Tensor) -> dict[str, torch.Tensor]:
        N, C = s.boost.shape
        dev = s.boost.device
        sign = _team_sign(s)
        buf = self._get_buf(s)

        valid = _detect_step_valid(s, buf["prev_valid"], buf["prev_ball_pos"], buf["prev_car_pos"], buf["prev_demo"])
        is_goal = (goal > 0)[:, None]
        no_goal_valid = valid * (~is_goal).to(torch.float32)

        goal_r = (self.w_goal * _goal_diff(goal)) * sign

        # Tile damage & open-hole drop shaping
        if s.tiles is not None:
            tiles_f = s.tiles.to(device=dev, dtype=torch.float32)
            cur_blue_dmg = tiles_f[:, :DS_SIDE_TILES].sum(dim=1, keepdim=True)
            cur_orange_dmg = tiles_f[:, DS_SIDE_TILES:].sum(dim=1, keepdim=True)
            d_blue = (cur_blue_dmg - buf["prev_blue_dmg"]).clamp_min(0.0) * no_goal_valid
            d_orange = (cur_orange_dmg - buf["prev_orange_dmg"]).clamp_min(0.0) * no_goal_valid

            # Blue gains on d_orange, loses on d_blue; Orange is exact mirror
            dmg_for_blue = self.w_tile_damage * d_orange - self.w_own_tile_damage * d_blue
            dmg_for_orange = self.w_tile_damage * d_blue - self.w_own_tile_damage * d_orange
            tile_damage_r = torch.where(sign > 0.0, dmg_for_blue, dmg_for_orange)

            # Downward drop pressure over open holes (tile == 2)
            own_pos_b, own_pos_o = self._get_pos(dev)
            bxy = s.ball_pos[:, :2]
            open_b = tiles_f[:, :DS_SIDE_TILES] >= 1.5
            open_o = tiles_f[:, DS_SIDE_TILES:] >= 1.5

            def _hole_prox(open_m: torch.Tensor, tpos: torch.Tensor) -> torch.Tensor:
                diff = tpos[None, :, :] - bxy[:, None, :]
                d2 = (diff * diff).sum(dim=-1)
                has = open_m.any(dim=1, keepdim=True).to(torch.float32)
                min_d = torch.sqrt(torch.where(open_m, d2, torch.full_like(d2, 1e18)).min(dim=1, keepdim=True).values.clamp_min(0.0))
                return has * torch.exp(-min_d * (1.0 / 600.0))

            down_vel = (-s.ball_vel[:, 2:3] * (1.0 / 2000.0)).clamp(0.0, 1.0)
            drop_o = _hole_prox(open_o, own_pos_o) * down_vel
            drop_b = _hole_prox(open_b, own_pos_b) * down_vel
            hole_drop_r = (self.w_hole_drop * (drop_o - drop_b)) * sign

            buf["prev_blue_dmg"].copy_(torch.where(is_goal, 0.0, cur_blue_dmg))
            buf["prev_orange_dmg"].copy_(torch.where(is_goal, 0.0, cur_orange_dmg))
        else:
            tile_damage_r = torch.zeros((N, C), dtype=torch.float32, device=dev)
            hole_drop_r = torch.zeros((N, C), dtype=torch.float32, device=dev)
            buf["prev_blue_dmg"].zero_()
            buf["prev_orange_dmg"].zero_()

        # Ball charge reward
        if s.ball_charge is not None:
            cur_charge = s.ball_charge.to(device=dev, dtype=torch.float32)[:, None]
            d_charge = (cur_charge - buf["prev_charge"]).clamp_min(0.0) * no_goal_valid
            charge_r = self.w_charge * d_charge * s.touched
            touch_scale = 1.0 + 0.25 * cur_charge
            buf["prev_charge"].copy_(torch.where(is_goal, 0.0, cur_charge))
        else:
            charge_r = torch.zeros((N, C), dtype=torch.float32, device=dev)
            touch_scale = 1.0
            buf["prev_charge"].zero_()

        touch_r = self.w_touch * s.touched * touch_scale
        vel_r = self.w_vel_to_ball * _vel_to_ball(s)

        buf["prev_valid"].copy_((~is_goal).to(torch.float32))
        buf["prev_ball_pos"].copy_(s.ball_pos)
        buf["prev_car_pos"].copy_(s.car_pos)
        buf["prev_demo"].copy_(s.is_demoed)

        return {
            "goal": goal_r,
            "tile_damage": tile_damage_r,
            "ball_charge": charge_r,
            "hole_drop": hole_drop_r,
            "touch": touch_r,
            "vel_to_ball": vel_r,
        }


# ------------------------------------------------------------------------------------------------ HoopsReward
class HoopsReward(RewardFn):
    """Vectorized team-symmetric Hoops reward.

    Rewards:
      - ``goal``: zero-sum vertical through-hoop goals
      - ``rim_shot``: zero-sum ball velocity directed above the opponent rim lip
      - ``dunk``: zero-sum downward dunk/swish motion over the opponent hoop ellipse
      - ``lift_touch``: touches that pop the ball upward and/or connect at aerial rim height
      - ``touch``: base touch reward
      - ``vel_to_ball``: approach velocity toward the ball
    """

    recordable = True

    def __init__(
        self,
        w_goal: float = 15.0,
        w_rim_shot: float = 0.8,
        w_dunk: float = 1.5,
        w_lift_touch: float = 1.2,
        w_touch: float = 0.5,
        w_vel_to_ball: float = 0.15,
    ):
        self.w_goal = float(w_goal)
        self.w_rim_shot = float(w_rim_shot)
        self.w_dunk = float(w_dunk)
        self.w_lift_touch = float(w_lift_touch)
        self.w_touch = float(w_touch)
        self.w_vel_to_ball = float(w_vel_to_ball)

    def __call__(self, s: State, goal: torch.Tensor) -> dict[str, torch.Tensor]:
        sign = _team_sign(s)
        goal_r = (self.w_goal * _goal_diff(goal)) * sign

        # Target point just above the rim lip so shots clear the backboard/rim ring
        rim_entry_z = HOOPS_RIM_Z + 180.0
        v_o, v_b = _ball_vel_to_points(
            s.ball_pos, s.ball_vel,
            (0.0, HOOPS_RIM_Y, rim_entry_z),
            (0.0, -HOOPS_RIM_Y, rim_entry_z),
            BALL_MAX_SPEED,
        )
        rim_shot_r = (self.w_rim_shot * (v_o - v_b)) * sign

        # Dunk / swish shaping: ball inside/above hoop ellipse and descending through the rim
        bx = s.ball_pos[:, 0:1]
        by = s.ball_pos[:, 1:2]
        bz = s.ball_pos[:, 2:3]
        down = (-s.ball_vel[:, 2:3] * (1.0 / 1500.0)).clamp(0.0, 1.0)
        above_trigger = (bz > HOOPS_GOAL_TRIGGER_Z * 0.8).to(torch.float32)

        ell_o = (bx / HOOPS_RIM_RX) ** 2 + ((by - HOOPS_RIM_Y) / HOOPS_RIM_RY) ** 2
        ell_b = (bx / HOOPS_RIM_RX) ** 2 + ((by + HOOPS_RIM_Y) / HOOPS_RIM_RY) ** 2
        over_o = torch.exp(-ell_o.clamp_max(10.0)) * (ell_o <= 2.25).to(torch.float32)
        over_b = torch.exp(-ell_b.clamp_max(10.0)) * (ell_b <= 2.25).to(torch.float32)
        dunk_r = (self.w_dunk * (over_o - over_b) * down * above_trigger) * sign

        # Lifting touches & aerial rim-height touches toward opponent hoop
        up_pop = (s.ball_vel[:, 2:3] * (1.0 / 1200.0)).clamp(0.0, 1.5)
        air_h = ((bz - HOOPS_BALL_RADIUS) * (1.0 / HOOPS_RIM_Z)).clamp(0.0, 1.5)
        v_opp = torch.where(sign > 0.0, v_o, v_b).clamp_min(0.0)
        lift_touch_r = self.w_lift_touch * s.touched * (0.4 * up_pop + 0.3 * air_h + 0.6 * v_opp)

        touch_r = self.w_touch * s.touched
        vel_r = self.w_vel_to_ball * _vel_to_ball(s)

        return {
            "goal": goal_r,
            "rim_shot": rim_shot_r,
            "dunk": dunk_r,
            "lift_touch": lift_touch_r,
            "touch": touch_r,
            "vel_to_ball": vel_r,
        }


# ------------------------------------------------------------------------------------------------ RumbleReward
class RumbleReward(RewardFn):
    """Vectorized team-symmetric Rumble reward.

    Rewards:
      - ``goal``: zero-sum goals
      - ``ball_to_goal``: zero-sum ball velocity toward opponent goal
      - ``item_impact``: impactful powerup activation (proximity-gated trigger, ball-to-goal impulse,
        post-use touches, opponent demos, and goals scored right after powerup use)
      - ``touch``: ball touches
      - ``vel_to_ball``: approach velocity toward the ball
      - ``demo``: zero-sum demolition pulse
    """

    recordable = True

    def __init__(
        self,
        w_goal: float = 15.0,
        w_ball_to_goal: float = 0.5,
        w_item_impact: float = 2.0,
        w_touch: float = 0.6,
        w_vel_to_ball: float = 0.15,
        w_demo: float = 1.5,
        use_window_decay: float = 0.88,
    ):
        self.w_goal = float(w_goal)
        self.w_ball_to_goal = float(w_ball_to_goal)
        self.w_item_impact = float(w_item_impact)
        self.w_touch = float(w_touch)
        self.w_vel_to_ball = float(w_vel_to_ball)
        self.w_demo = float(w_demo)
        self.use_window_decay = float(use_window_decay)
        self._bufs: dict[tuple[int, int, torch.device], dict[str, torch.Tensor]] = {}

    def reset(self) -> None:
        for buf in self._bufs.values():
            for t in buf.values():
                t.zero_()

    def _get_buf(self, s: State) -> dict[str, torch.Tensor]:
        n, c = s.boost.shape
        dev = s.boost.device
        key = (n, c, dev)
        buf = self._bufs.get(key)
        if buf is None:
            buf = {
                "prev_valid": torch.zeros((n, 1), dtype=torch.float32, device=dev),
                "prev_ball_pos": torch.zeros((n, 3), dtype=torch.float32, device=dev),
                "prev_ball_vel": torch.zeros((n, 3), dtype=torch.float32, device=dev),
                "prev_car_pos": torch.zeros((n, c, 3), dtype=torch.float32, device=dev),
                "prev_demo": torch.zeros((n, c), dtype=torch.float32, device=dev),
                "prev_pwr": torch.zeros((n, c), dtype=torch.float32, device=dev),
                "prev_act": torch.zeros((n, c), dtype=torch.float32, device=dev),
                "use_window": torch.zeros((n, c), dtype=torch.float32, device=dev),
            }
            self._bufs[key] = buf
        return buf

    def __call__(self, s: State, goal: torch.Tensor) -> dict[str, torch.Tensor]:
        N, C = s.boost.shape
        dev = s.boost.device
        sign = _team_sign(s)
        buf = self._get_buf(s)

        valid = _detect_step_valid(s, buf["prev_valid"], buf["prev_ball_pos"], buf["prev_car_pos"], buf["prev_demo"])
        is_goal = (goal > 0)[:, None]
        no_goal_valid = valid * (~is_goal).to(torch.float32)

        g_diff = _goal_diff(goal)
        goal_r = (self.w_goal * g_diff) * sign

        v_o, v_b = _ball_vel_to_points(
            s.ball_pos, s.ball_vel,
            (0.0, BACK_WALL_Y, 321.3875),
            (0.0, -BACK_WALL_Y, 321.3875),
            BALL_MAX_SPEED,
        )
        b2g_r = (self.w_ball_to_goal * (v_o - v_b)) * sign

        # Zero-sum demo pulse (supports symmetric & asymmetric teams)
        new_demo = ((s.is_demoed > 0.5) & (buf["prev_demo"] < 0.5)).to(torch.float32) * valid
        is_orange = s.team > 0.5
        blue_demoed = (new_demo * (~is_orange).to(torch.float32)).sum(dim=1, keepdim=True)
        orange_demoed = (new_demo * is_orange.to(torch.float32)).sum(dim=1, keepdim=True)
        demo_r = (self.w_demo * (orange_demoed - blue_demoed)) * sign

        # Rumble powerup impact tracking
        if s.powerup is not None:
            cur_pwr = s.powerup.to(device=dev, dtype=torch.float32)
            cur_act = (
                (s.powerup_active.to(device=dev) > 0).to(torch.float32)
                if s.powerup_active is not None
                else torch.zeros((N, C), dtype=torch.float32, device=dev)
            )
            # Item activation detected on active 0->1 or instant-item consumption (pwr >0 -> 0)
            activated = (
                (((cur_act > 0.5) & (buf["prev_act"] < 0.5)) | ((buf["prev_pwr"] > 0.5) & (cur_pwr < 0.5)))
                .to(torch.float32)
                * no_goal_valid
            )
            window = torch.maximum(buf["use_window"] * self.use_window_decay * valid, torch.maximum(activated, cur_act))

            # Distance to ball and nearest opponent car for proximity-aware item credit
            d_ball = torch.sqrt(((s.ball_pos[:, None, :] - s.car_pos) ** 2).sum(dim=-1).clamp_min(1.0))
            in_ball_range = (d_ball <= RUMBLE_EFFECT_RANGE).to(torch.float32)

            car_diff = s.car_pos[:, :, None, :] - s.car_pos[:, None, :, :]  # [N, C, C, 3]
            car_d = torch.sqrt((car_diff * car_diff).sum(dim=-1).clamp_min(1.0))
            opp_mask = (is_orange[:, :, None] != is_orange[:, None, :])
            min_opp_d = torch.where(opp_mask, car_d, torch.full_like(car_d, 1e6)).min(dim=2).values
            in_opp_range = (min_opp_d <= RUMBLE_EFFECT_RANGE).to(torch.float32)
            in_range = torch.maximum(in_ball_range, in_opp_range)

            # Ball acceleration directed toward opponent goal right after powerup use
            dv = s.ball_vel - buf["prev_ball_vel"]
            dv_o, dv_b = _ball_vel_to_points(
                s.ball_pos, dv,
                (0.0, BACK_WALL_Y, 321.3875),
                (0.0, -BACK_WALL_Y, 321.3875),
                BALL_MAX_SPEED,
            )
            dv_to_opp = torch.where(sign > 0.0, dv_o, dv_b).clamp_min(0.0) * no_goal_valid

            # Opponent demo & scoring credit while item window is hot
            opp_demo_for_me = torch.where(sign > 0.0, orange_demoed, blue_demoed)
            goal_for_me = (g_diff * sign).clamp_min(0.0)

            item_impact_r = self.w_item_impact * (
                0.15 * activated * in_range
                + 0.60 * window * in_ball_range * dv_to_opp
                + 0.35 * window * s.touched
                + 0.75 * window * opp_demo_for_me
                + 1.00 * window * goal_for_me
            )

            buf["prev_pwr"].copy_(torch.where(is_goal, 0.0, cur_pwr))
            buf["prev_act"].copy_(torch.where(is_goal, 0.0, cur_act))
            buf["use_window"].copy_(torch.where(is_goal, 0.0, window))
        else:
            item_impact_r = torch.zeros((N, C), dtype=torch.float32, device=dev)
            buf["prev_pwr"].zero_()
            buf["prev_act"].zero_()
            buf["use_window"].zero_()

        touch_r = self.w_touch * s.touched
        vel_r = self.w_vel_to_ball * _vel_to_ball(s)

        buf["prev_valid"].copy_((~is_goal).to(torch.float32))
        buf["prev_ball_pos"].copy_(s.ball_pos)
        buf["prev_ball_vel"].copy_(s.ball_vel)
        buf["prev_car_pos"].copy_(s.car_pos)
        buf["prev_demo"].copy_(s.is_demoed)

        return {
            "goal": goal_r,
            "ball_to_goal": b2g_r,
            "item_impact": item_impact_r,
            "touch": touch_r,
            "vel_to_ball": vel_r,
            "demo": demo_r,
        }


# ------------------------------------------------------------------------------------------------ HeatseekerReward
class HeatseekerReward(RewardFn):
    """Vectorized team-symmetric Heatseeker reward.

    Rewards:
      - ``goal``: zero-sum goals
      - ``redirect_touch``: touches & high-speed redirects toward opponent net
      - ``homing_pressure``: zero-sum pressure while ball is homing toward opponent net at high speed
      - ``ball_to_goal``: zero-sum ball velocity toward opponent net
      - ``vel_to_ball``: approach velocity toward the ball
    """

    recordable = True

    def __init__(
        self,
        w_goal: float = 15.0,
        w_touch: float = 0.6,
        w_redirect: float = 2.5,
        w_homing: float = 0.25,
        w_ball_to_goal: float = 0.4,
        w_vel_to_ball: float = 0.12,
    ):
        self.w_goal = float(w_goal)
        self.w_touch = float(w_touch)
        self.w_redirect = float(w_redirect)
        self.w_homing = float(w_homing)
        self.w_ball_to_goal = float(w_ball_to_goal)
        self.w_vel_to_ball = float(w_vel_to_ball)

    def __call__(self, s: State, goal: torch.Tensor) -> dict[str, torch.Tensor]:
        N, C = s.boost.shape
        dev = s.boost.device
        sign = _team_sign(s)
        goal_r = (self.w_goal * _goal_diff(goal)) * sign

        v_o, v_b = _ball_vel_to_points(
            s.ball_pos, s.ball_vel,
            (0.0, BACK_WALL_Y, HS_GOAL_TARGET_Z),
            (0.0, -BACK_WALL_Y, HS_GOAL_TARGET_Z),
            HS_MAX_SPEED,
        )
        b2g_r = (self.w_ball_to_goal * (v_o - v_b)) * sign

        ball_spd_ratio = (torch.sqrt((s.ball_vel * s.ball_vel).sum(dim=-1, keepdim=True).clamp_min(0.0)) * (1.0 / HS_MAX_SPEED)).clamp(0.0, 1.5)
        v_opp = torch.where(sign > 0.0, v_o, v_b).clamp_min(0.0)

        if s.target_team is not None:
            tt = s.target_team.to(device=dev, dtype=torch.int64)[:, None]
            car_team = (s.team > 0.5).to(torch.int64)
            attacking = (tt == (1 - car_team)).to(torch.float32)
            att_blue = (tt == 1).to(torch.float32)
            att_orange = (tt == 0).to(torch.float32)
            homing_r = (self.w_homing * (att_blue - att_orange) * ball_spd_ratio) * sign
        else:
            attacking = torch.ones((N, C), dtype=torch.float32, device=dev)
            homing_r = torch.zeros((N, C), dtype=torch.float32, device=dev)

        redirect_r = s.touched * (self.w_touch + self.w_redirect * ball_spd_ratio * (0.5 * v_opp + 0.5 * attacking))
        vel_r = self.w_vel_to_ball * _vel_to_ball(s)

        return {
            "goal": goal_r,
            "redirect_touch": redirect_r,
            "homing_pressure": homing_r,
            "ball_to_goal": b2g_r,
            "vel_to_ball": vel_r,
        }


# ------------------------------------------------------------------------------------------------ SnowdayReward
class SnowdayReward(RewardFn):
    """Vectorized team-symmetric Snowday reward.

    Rewards:
      - ``goal``: zero-sum goals
      - ``puck_touch``: puck touches scaled by horizontal shot speed toward opponent goal
      - ``puck_slide``: zero-sum ice-surface sliding velocity toward opponent goal
      - ``ball_to_goal``: zero-sum 3D puck velocity toward opponent goal
      - ``vel_to_ball``: approach velocity toward the puck
    """

    recordable = True

    def __init__(
        self,
        w_goal: float = 15.0,
        w_touch: float = 0.8,
        w_slide: float = 0.7,
        w_ball_to_goal: float = 0.35,
        w_vel_to_ball: float = 0.15,
    ):
        self.w_goal = float(w_goal)
        self.w_touch = float(w_touch)
        self.w_slide = float(w_slide)
        self.w_ball_to_goal = float(w_ball_to_goal)
        self.w_vel_to_ball = float(w_vel_to_ball)

    def __call__(self, s: State, goal: torch.Tensor) -> dict[str, torch.Tensor]:
        sign = _team_sign(s)
        goal_r = (self.w_goal * _goal_diff(goal)) * sign

        # 3D puck velocity toward goal mouths
        v_o, v_b = _ball_vel_to_points(
            s.ball_pos, s.ball_vel,
            (0.0, BACK_WALL_Y, 180.0),
            (0.0, -BACK_WALL_Y, 180.0),
            BALL_MAX_SPEED,
        )
        b2g_r = (self.w_ball_to_goal * (v_o - v_b)) * sign

        # On-ice horizontal slide toward opponent goal (peaks when puck is flat on ice)
        on_ice = torch.exp(-(s.ball_pos[:, 2:3] - PUCK_HALF_H).clamp_min(0.0) * (1.0 / 200.0))
        dx = -s.ball_pos[:, 0:1]
        dy_o = BACK_WALL_Y - s.ball_pos[:, 1:2]
        dy_b = -BACK_WALL_Y - s.ball_pos[:, 1:2]
        inv_o = torch.rsqrt((dx * dx + dy_o * dy_o).clamp_min(1.0))
        inv_b = torch.rsqrt((dx * dx + dy_b * dy_b).clamp_min(1.0))
        slide_o = ((s.ball_vel[:, 0:1] * dx + s.ball_vel[:, 1:2] * dy_o) * inv_o) * (1.0 / BALL_MAX_SPEED) * on_ice
        slide_b = ((s.ball_vel[:, 0:1] * dx + s.ball_vel[:, 1:2] * dy_b) * inv_b) * (1.0 / BALL_MAX_SPEED) * on_ice
        puck_slide_r = (self.w_slide * (slide_o - slide_b)) * sign

        slide_opp = torch.where(sign > 0.0, slide_o, slide_b).clamp_min(0.0)
        puck_touch_r = self.w_touch * s.touched * (1.0 + 1.5 * slide_opp)
        vel_r = self.w_vel_to_ball * _vel_to_ball(s)

        return {
            "goal": goal_r,
            "puck_touch": puck_touch_r,
            "puck_slide": puck_slide_r,
            "ball_to_goal": b2g_r,
            "vel_to_ball": vel_r,
        }


# ------------------------------------------------------------------------------------------------ ModeEnv
class ModeEnv(Env):
    """Drop-in ``Env`` subclass supporting 9-channel ``RumbleAction`` controls and mode-state ``final_obs``.

    100% compatible with ``PPO``, ``OpponentPool``, ``find_sims``, and CUDA graph recording.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.obs_builder, ModeObs):
            self.obs_builder._n_blue = self.n_blue
            if isinstance(self.obs_builder.base_obs, DefaultObs):
                self.obs_builder.base_obs._n_blue = self.n_blue

    def step(self, action_idx: torch.Tensor):
        """Supports both 8-channel standard parsers and 9-channel RumbleAction (with ``use_item``)."""
        ctl_raw = self.actions(action_idx)
        ctl_dim = int(ctl_raw.shape[-1])
        ctl = ctl_raw.view(self.n_sims, self.n_cars, ctl_dim)
        if self.latency > 0:
            goal, done = self.sim.transition_latency(
                self.prev_action, ctl[..., :8], self.latency, self.max_ticks, self.no_touch_ticks
            )
        else:
            goal, done = self.sim.transition(ctl, self.max_ticks, self.no_touch_ticks)
        self.elapsed += self.sim.tick_skip
        reward = self._reward(goal)
        self.prev_action.copy_(ctl[..., :8]).masked_fill_((done > 0)[:, None, None], 0.0)
        if self.start_states is not None:
            self._place_starts(done > 0)
        obs_state = self.sim.export_ext() if self.uses_ext_state else self.sim.view()
        obs = self.obs_builder(obs_state, self.prev_action)
        term_a = (done == 1)[:, None].expand(self.n_sims, self.n_cars).reshape(-1)
        trunc_a = (done == 2)[:, None].expand(self.n_sims, self.n_cars).reshape(-1)
        return obs, reward.reshape(-1), term_a, trunc_a, goal

    def final_obs(self, sims: torch.Tensor) -> torch.Tensor:
        """Attach sliced mode-specific GPU state views onto ``final_state`` for truncated-episode bootstrapping."""
        s_std = State.from_tensor(self.sim.final_state.index_select(0, sims), self.n_cars)
        if self.uses_ext_state:
            k, c = len(sims), self.n_cars
            z_car = torch.zeros(k, c, device=self.device)
            s: State = StateExt(
                ball_pos=s_std.ball_pos, ball_vel=s_std.ball_vel, ball_ang=s_std.ball_ang,
                car_pos=s_std.car_pos, car_vel=s_std.car_vel, car_ang=s_std.car_ang,
                car_forward=s_std.car_forward, car_up=s_std.car_up,
                boost=s_std.boost, on_ground=s_std.on_ground, has_flip=s_std.has_flip, is_demoed=s_std.is_demoed,
                team=s_std.team, touched=s_std.touched, supersonic=s_std.supersonic, pads=s_std.pads,
                has_jumped=z_car, has_double_jumped=z_car, has_flipped=z_car, is_flipping=z_car, is_jumping=z_car,
                air_time_since_jump=z_car, jump_time=z_car, flip_time=z_car, handbrake_val=z_car,
                supersonic_time=z_car, boosting_time=z_car, demo_respawn_timer=z_car,
                world_contact=z_car, world_contact_normal=torch.zeros(k, c, 3, device=self.device),
                wheel_contacts_mask=z_car, flip_rel_torque=torch.zeros(k, c, 2, device=self.device),
                last_jump=z_car, pad_cooldowns=(1.0 - s_std.pads) * 10.0,
            )
        else:
            s = s_std
        for attr in ("tiles", "ball_charge", "target_team", "powerup", "powerup_timer", "powerup_active"):
            t = getattr(self.sim, attr, None)
            if t is not None:
                setattr(s, attr, t.index_select(0, sims))
        return self.obs_builder(s, self.sim.controls.index_select(0, sims))


# ------------------------------------------------------------------------------------------------ presets
MODE_REWARDS: dict[str, type] = {
    "soccar": DefaultReward,
    "custom": DefaultReward,
    "dropshot": DropshotReward,
    "hoops": HoopsReward,
    "rumble": RumbleReward,
    "heatseeker": HeatseekerReward,
    "snowday": SnowdayReward,
}


@dataclass
class ModePreset:
    """Bundled observation builder, reward function, action parser, and defaults for a game mode."""

    mode: str
    obs: ModeObs
    reward: Any
    action_parser: Any
    team_size: int
    tick_skip: int
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


def make_mode_preset(
    mode: str,
    base_obs=None,
    *,
    device: str | torch.device | None = None,
    max_team_size: int = 3,
    tick_skip: int = 8,
    rumble_factored: bool = False,
) -> ModePreset:
    """Build a ready-to-train ``ModePreset`` for any supported Rocket League mode.

    Uses ``RumbleAction`` (9-channel controls with ``use_item``) for ``"rumble"`` and
    ``LookupTableAction`` (8-channel controls) for all other modes.
    """
    m = _normalize_mode(mode)
    dev = _default_device(base_obs, device)
    obs = ModeObs(base_obs=base_obs, mode=m, max_team_size=max_team_size, device=dev)
    reward = MODE_REWARDS[m]()
    if m == "rumble":
        action_parser = RumbleAction(LookupTableAction(device=dev), device=dev, factored=rumble_factored)
    else:
        action_parser = LookupTableAction(device=dev)
    team_size = MODE_DEFAULT_TEAM_SIZE[m]
    extra_kwargs: dict[str, Any] = {"mode": m} if m != "custom" else {"mode": "custom"}
    return ModePreset(
        mode=m,
        obs=obs,
        reward=reward,
        action_parser=action_parser,
        team_size=team_size,
        tick_skip=int(tick_skip),
        extra_kwargs=extra_kwargs,
    )


__all__ = [
    "VALID_MODES",
    "MODE_EXTRA_DIMS",
    "MODE_DEFAULT_TEAM_SIZE",
    "MODE_REWARDS",
    "DROPSHOT_MIRROR_INDEX",
    "HOOPS_RIM_Y",
    "HOOPS_RIM_Z",
    "HOOPS_RIM_RX",
    "HOOPS_RIM_RY",
    "HOOPS_GOAL_TRIGGER_Z",
    "HS_MAX_SPEED",
    "HS_GOAL_TARGET_Z",
    "PUCK_HALF_H",
    "DS_HEX_R",
    "DS_MAX_DIST",
    "DS_ZONE_X",
    "RUMBLE_CHARGE_TIME",
    "ObsBuilder",
    "RewardFn",
    "ModeObs",
    "DropshotReward",
    "HoopsReward",
    "RumbleReward",
    "HeatseekerReward",
    "SnowdayReward",
    "ModeEnv",
    "ModePreset",
    "make_mode_preset",
]
