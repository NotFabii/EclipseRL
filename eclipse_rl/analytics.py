"""Bot Skill Radar Analytics, Automatic Highlight Detection, and Deterministic Checkpoint Diff.

Provides three composable analytics components for EclipseRL:
- ``SkillAnalyzer`` & ``SkillRadarReport``: stateful, vectorized CPU/CUDA tracker computing
  8 core Rocket League skill metrics and normalized 0..100 radar scores.
- ``HighlightDetector`` & ``HighlightClip``: rolling arena-0 (or top-N arena) frame tracker
  that detects exciting moments (goals, high-speed shots >90 kph, aerial touches >400 uu,
  saves, demos) and extracts top-k non-overlapping clips in ``viewer3d.js`` frame format.
- ``CheckpointDiff`` & ``compare_checkpoints``: deterministic side-by-side checkpoint
  comparison computing head-to-head goal share, side-by-side Skill Radars with ``B - A``
  deltas, exact ``KL(pi_A || pi_B)``, and policy action agreement percentage.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import BACK_WALL_Y, DefaultObs, Env, GOAL_HEIGHT, LookupTableAction
from .opponents import split_teams
from .ppo import ActorCritic

# --------------------------------------------------------------------------- constants
UU_S_TO_KPH = 0.036
SUPERSONIC_SPEED_UU = 2200.0
AERIAL_TOUCH_Z_UU = 300.0
HIGHLIGHT_AERIAL_Z_UU = 400.0
HIGHLIGHT_SHOT_KPH = 90.0
BOOST_CONSUMPTION_PER_S = 100.0 / 3.0
MATCH_LENGTH_EQUIV_S = 300.0
GOAL_HALF_WIDTH_SAVE_BOX_UU = 1400.0
KICKOFF_WINDOW_S = 2.5
KICKOFF_DECISIVE_Y_UU = 300.0
KICKOFF_TIE_Y_UU = 50.0

SKILL_AXES: tuple[str, ...] = (
    "kickoff_win_rate",
    "aerial_touch_rate",
    "avg_shot_speed_kph",
    "save_rate",
    "boost_efficiency",
    "demo_rate",
    "supersonic_pct",
    "goal_share",
)

SKILL_AXIS_META: dict[str, dict[str, str]] = {
    "kickoff_win_rate": {"label": "Kickoff Win", "unit": "ratio"},
    "aerial_touch_rate": {"label": "Aerial Touch", "unit": "ratio"},
    "avg_shot_speed_kph": {"label": "Shot Speed", "unit": "kph"},
    "save_rate": {"label": "Save Rate", "unit": "ratio"},
    "boost_efficiency": {"label": "Boost Efficiency", "unit": "ratio"},
    "demo_rate": {"label": "Demo Rate", "unit": "per_5min"},
    "supersonic_pct": {"label": "Supersonic", "unit": "pct"},
    "goal_share": {"label": "Goal Share", "unit": "ratio"},
}


def _finite(val: float, default: float = 0.0) -> float:
    f = float(val)
    return default if (math.isnan(f) or math.isinf(f)) else f


def _clamp(val: float, lo: float, hi: float) -> float:
    f = _finite(val, lo)
    return lo if f < lo else (hi if f > hi else f)


def _normalize_radar_scores(raw: dict[str, float]) -> dict[str, float]:
    """Map raw skill metrics onto clean 0..100 radar axis scores."""
    return {
        "kickoff_win_rate": round(_clamp(raw["kickoff_win_rate"] * 100.0, 0.0, 100.0), 2),
        "aerial_touch_rate": round(_clamp(raw["aerial_touch_rate"] * 100.0, 0.0, 100.0), 2),
        "avg_shot_speed_kph": round(_clamp(raw["avg_shot_speed_kph"] / 120.0 * 100.0, 0.0, 100.0), 2),
        "save_rate": round(_clamp(raw["save_rate"] * 100.0, 0.0, 100.0), 2),
        "boost_efficiency": round(_clamp(raw["boost_efficiency"] * 100.0, 0.0, 100.0), 2),
        "demo_rate": round(_clamp(raw["demo_rate"] / 4.0 * 100.0, 0.0, 100.0), 2),
        "supersonic_pct": round(_clamp(raw["supersonic_pct"], 0.0, 100.0), 2),
        "goal_share": round(_clamp(raw["goal_share"] * 100.0, 0.0, 100.0), 2),
    }


def _infer_goals(prev_state: Any, next_state: Any, goal: torch.Tensor | None) -> torch.Tensor:
    """Resolve per-arena goal tensor [N] (0=none, 1=blue scored, 2=orange scored)."""
    n_sims = int(next_state.ball_pos.shape[0])
    dev = next_state.ball_pos.device
    if goal is not None:
        return goal.to(device=dev, dtype=torch.int32).reshape(n_sims)

    prev_bs = getattr(prev_state, "blue_score", None)
    next_bs = getattr(next_state, "blue_score", None)
    prev_os = getattr(prev_state, "orange_score", None)
    next_os = getattr(next_state, "orange_score", None)
    if prev_bs is not None and next_bs is not None and prev_os is not None and next_os is not None:
        out = torch.zeros(n_sims, dtype=torch.int32, device=dev)
        blue_inc = next_bs.to(dev) > prev_bs.to(dev)
        orange_inc = next_os.to(dev) > prev_os.to(dev)
        out = torch.where(blue_inc, torch.ones_like(out), out)
        out = torch.where(orange_inc, torch.full_like(out, 2), out)
        return out

    prev_y = prev_state.ball_pos[:, 1]
    next_y = next_state.ball_pos[:, 1]
    blue_scored = (prev_y <= BACK_WALL_Y) & (next_y > BACK_WALL_Y)
    orange_scored = (prev_y >= -BACK_WALL_Y) & (next_y < -BACK_WALL_Y)
    out = torch.zeros(n_sims, dtype=torch.int32, device=dev)
    out = torch.where(blue_scored, torch.ones_like(out), out)
    out = torch.where(orange_scored, torch.full_like(out, 2), out)
    return out


def _detect_dangerous_shot(ball_pos: torch.Tensor, ball_vel: torch.Tensor, sign: float) -> torch.Tensor:
    """Return [N] bool mask where ball is a dangerous shot toward own goal at y = -5120 * sign."""
    by = ball_pos[:, 1]
    bx = ball_pos[:, 0]
    bz = ball_pos[:, 2]
    bvy = ball_vel[:, 1]
    bvx = ball_vel[:, 0]

    vy_toward = -bvy * sign
    dist_y = by * sign + BACK_WALL_Y
    t_goal = dist_y / vy_toward.clamp_min(1.0)
    x_at_goal = bx + bvx * t_goal

    return (
        (vy_toward > 400.0)
        & (dist_y > 0.0)
        & (dist_y < 6000.0)
        & (t_goal <= 3.5)
        & (x_at_goal.abs() <= GOAL_HALF_WIDTH_SAVE_BOX_UU)
        & (bz <= 1200.0)
    )


def _state_to_viewer_frame(
    state: Any,
    *,
    arena_idx: int = 0,
    mode: str = "soccar",
    score: tuple[int, int] = (0, 0),
    t: float = 0.0,
    step: int | None = None,
) -> dict[str, Any]:
    """Convert one arena slice of a ``State`` tensor bundle into a ``viewer3d.js`` ArenaFrame."""
    bpos = state.ball_pos[arena_idx].detach().float().cpu().tolist()
    bvel = state.ball_vel[arena_idx].detach().float().cpu().tolist()

    ball_charge = 0
    if getattr(state, "ball_charge", None) is not None:
        ball_charge = int(state.ball_charge[arena_idx].item())
    target_team = 0
    if getattr(state, "target_team", None) is not None:
        target_team = int(state.target_team[arena_idx].item())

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
    if getattr(state, "powerup", None) is not None:
        powerups = state.powerup[arena_idx].detach().cpu().tolist()
    powerup_active = None
    if getattr(state, "powerup_active", None) is not None:
        powerup_active = state.powerup_active[arena_idx].detach().cpu().tolist()

    cars: list[dict[str, Any]] = []
    for i in range(len(boost)):
        cars.append({
            "id": i,
            "team": int(round(team[i])),
            "pos": [round(_finite(x), 2) for x in cpos[i]],
            "vel": [round(_finite(x), 2) for x in cvel[i]],
            "fwd": [round(_finite(x), 4) for x in cfwd[i]],
            "up": [round(_finite(x), 4) for x in cup[i]],
            "boost": round(_clamp(boost[i], 0.0, 100.0), 2),
            "on_ground": bool(on_ground[i] > 0.5),
            "supersonic": bool(supersonic[i] > 0.5),
            "demoed": bool(is_demoed[i] > 0.5),
            "powerup": int(powerups[i]) if powerups is not None else 0,
            "powerup_active": bool(powerup_active[i] > 0.5) if powerup_active is not None else False,
        })

    pads_raw = state.pads[arena_idx].detach().float().cpu().tolist()
    pads = [1 if p > 0.5 else 0 for p in pads_raw]

    frame: dict[str, Any] = {
        "t": round(_finite(t), 3),
        "mode": str(mode),
        "score": [int(score[0]), int(score[1])],
        "blue_score": int(score[0]),
        "orange_score": int(score[1]),
        "ball_pos": [round(_finite(x), 2) for x in bpos],
        "ball_vel": [round(_finite(x), 2) for x in bvel],
        "ball": {
            "pos": [round(_finite(x), 2) for x in bpos],
            "vel": [round(_finite(x), 2) for x in bvel],
            "charge": ball_charge,
            "target_team": target_team,
        },
        "cars": cars,
        "pads": pads,
    }
    if step is not None:
        frame["step"] = int(step)
    if getattr(state, "time_remaining", None) is not None:
        frame["time_remaining"] = round(_finite(float(state.time_remaining[arena_idx].item())), 2)
    if getattr(state, "is_overtime", None) is not None:
        frame["is_overtime"] = bool(state.is_overtime[arena_idx].item() > 0.5)
    if getattr(state, "tiles", None) is not None:
        tiles_int = [int(x) for x in state.tiles[arena_idx].detach().cpu().tolist()]
        frame["tiles"] = tiles_int
        frame["dropshot_tiles"] = tiles_int
    return frame


# --------------------------------------------------------------------------- Skill Radar
@dataclass
class SkillRadarReport:
    """8-axis Rocket League Skill Radar report for one team or policy."""

    team: int
    raw: dict[str, float]
    radar_scores_0_100: dict[str, float]
    axes: list[dict[str, Any]]
    summary: dict[str, Any]
    sample_ticks: int

    @property
    def kickoff_win_rate(self) -> float:
        return self.raw["kickoff_win_rate"]

    @property
    def aerial_touch_rate(self) -> float:
        return self.raw["aerial_touch_rate"]

    @property
    def avg_shot_speed_kph(self) -> float:
        return self.raw["avg_shot_speed_kph"]

    @property
    def save_rate(self) -> float:
        return self.raw["save_rate"]

    @property
    def boost_efficiency(self) -> float:
        return self.raw["boost_efficiency"]

    @property
    def demo_rate(self) -> float:
        return self.raw["demo_rate"]

    @property
    def supersonic_pct(self) -> float:
        return self.raw["supersonic_pct"]

    @property
    def goal_share(self) -> float:
        return self.raw["goal_share"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "team": int(self.team),
            "raw": {k: _finite(self.raw[k]) for k in SKILL_AXES},
            "radar_scores_0_100": {k: _finite(self.radar_scores_0_100[k]) for k in SKILL_AXES},
            "axes": [
                {
                    "key": str(a["key"]),
                    "label": str(a["label"]),
                    "unit": str(a["unit"]),
                    "raw": _finite(a["raw"]),
                    "score_0_100": _finite(a["score_0_100"]),
                }
                for a in self.axes
            ],
            "summary": {
                k: (_finite(v) if isinstance(v, float) else v)
                for k, v in self.summary.items()
            },
            "sample_ticks": int(self.sample_ticks),
        }


class SkillAnalyzer:
    """Stateful, vectorized CPU/CUDA tracker for 8 Rocket League Skill Radar metrics.

    Usage::

        analyzer = SkillAnalyzer(tick_skip=8)
        analyzer.reset()
        for ...:
            analyzer.update(prev_state, next_state, actions=ctl, goal=goal)
        report_blue = analyzer.report(team=0)
        report_orange = analyzer.report(team=1)

    Zero CPU-GPU synchronizations occur inside ``update()``; tensors are materialized to
    Python scalars only when ``report()`` is called.
    """

    def __init__(self, tick_skip: int = 8):
        if int(tick_skip) < 1:
            raise ValueError(f"tick_skip must be >= 1, got {tick_skip}")
        self.tick_skip = int(tick_skip)
        self.dt = float(self.tick_skip) / 120.0
        self.reset()

    def reset(self) -> None:
        """Clear all accumulated statistics and per-arena tracking state."""
        self._device: torch.device | None = None
        self._n_sims: int = 0
        self._steps: int = 0
        self._total_sim_steps: int = 0

        # Per-group [2] float64 accumulators (group 0 = Blue / Policy A, group 1 = Orange / Policy B)
        self._kickoff_wins: torch.Tensor | None = None
        self._kickoff_total: torch.Tensor | None = None
        self._touches: torch.Tensor | None = None
        self._aerial_touches: torch.Tensor | None = None
        self._shot_speed_sum_kph: torch.Tensor | None = None
        self._shot_count: torch.Tensor | None = None
        self._saves: torch.Tensor | None = None
        self._dangerous_shots: torch.Tensor | None = None
        self._productive_boost: torch.Tensor | None = None
        self._wasted_boost: torch.Tensor | None = None
        self._demos: torch.Tensor | None = None
        self._supersonic_frames: torch.Tensor | None = None
        self._active_frames: torch.Tensor | None = None
        self._goals: torch.Tensor | None = None

        # Per-arena state machines
        self._in_kickoff: torch.Tensor | None = None        # [N] bool
        self._kickoff_elapsed: torch.Tensor | None = None   # [N] float32
        self._expect_kickoff: torch.Tensor | None = None    # [N] bool
        self._last_ball_pos: torch.Tensor | None = None     # [N, 3] float32
        self._threat_active: torch.Tensor | None = None     # [N, 2] bool (indexed by physical team)

    def _init_buffers(self, n_sims: int, device: torch.device) -> None:
        self._device = device
        self._n_sims = int(n_sims)
        z2 = lambda: torch.zeros(2, dtype=torch.float64, device=device)
        self._kickoff_wins = z2()
        self._kickoff_total = z2()
        self._touches = z2()
        self._aerial_touches = z2()
        self._shot_speed_sum_kph = z2()
        self._shot_count = z2()
        self._saves = z2()
        self._dangerous_shots = z2()
        self._productive_boost = z2()
        self._wasted_boost = z2()
        self._demos = z2()
        self._supersonic_frames = z2()
        self._active_frames = z2()
        self._goals = z2()

        self._in_kickoff = torch.zeros(n_sims, dtype=torch.bool, device=device)
        self._kickoff_elapsed = torch.zeros(n_sims, dtype=torch.float32, device=device)
        self._expect_kickoff = torch.ones(n_sims, dtype=torch.bool, device=device)
        self._last_ball_pos = torch.zeros(n_sims, 3, dtype=torch.float32, device=device)
        self._threat_active = torch.zeros(n_sims, 2, dtype=torch.bool, device=device)

    @staticmethod
    def _route_pair(
        val_blue: torch.Tensor,
        val_orange: torch.Tensor,
        group0_is_blue: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map per-arena physical (blue, orange) values into logical (group0, group1)."""
        if group0_is_blue is None:
            return val_blue, val_orange
        g0 = torch.where(group0_is_blue, val_blue, val_orange)
        g1 = torch.where(group0_is_blue, val_orange, val_blue)
        return g0, g1

    @torch.no_grad()
    def update(
        self,
        prev_state: Any,
        next_state: Any,
        actions: torch.Tensor | None = None,
        *,
        goal: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
        group0_is_blue: torch.Tensor | None = None,
    ) -> None:
        """Ingest one vectorized step transition ``prev_state -> next_state`` on CPU or CUDA.

        Parameters
        ----------
        prev_state, next_state : State
            Batched states with shape ``[N, ...]``.
        actions : Tensor, optional
            Controls tensor ``[N, C, 8+]`` (or flattened ``[N*C, 8+]``) where channel 6 is boost.
            When omitted, boost consumption is inferred from ``prev_state.boost - next_state.boost``.
        goal : Tensor, optional
            Per-arena goal indicator ``[N]`` (0=none, 1=blue scored, 2=orange scored).
            Inferred automatically from ball goal-line crossing or score deltas if omitted.
        done : Tensor, optional
            Per-arena episode reset flag ``[N]`` (bool or int > 0).
        group0_is_blue : Tensor, optional
            Optional ``[N]`` bool mask routing physical teams into logical groups (0=Policy A,
            1=Policy B) for side-symmetric head-to-head evaluation.
        """
        dev = next_state.ball_pos.device
        n_sims, n_cars = int(next_state.boost.shape[0]), int(next_state.boost.shape[1])
        if self._device is None or self._n_sims != n_sims or self._device != dev:
            self._init_buffers(n_sims, dev)

        g0_blue = None if group0_is_blue is None else group0_is_blue.to(device=dev, dtype=torch.bool).reshape(n_sims)
        goal_t = _infer_goals(prev_state, next_state, goal)
        done_t = (goal_t > 0) if done is None else (done.to(device=dev) > 0)

        self._steps += 1
        self._total_sim_steps += n_sims

        # Physical team masks [N, C]
        phys_orange = next_state.team > 0.5
        phys_blue = ~phys_orange
        # Logical group masks [N, C]
        if g0_blue is None:
            g0_car = phys_blue
            g1_car = phys_orange
        else:
            g0_car = torch.where(g0_blue[:, None], phys_blue, phys_orange)
            g1_car = ~g0_car

        # -------------------------------------------------- 1. Goals
        blue_goal = (goal_t == 1).to(torch.float64)
        orange_goal = (goal_t == 2).to(torch.float64)
        g0_goal, g1_goal = self._route_pair(blue_goal, orange_goal, g0_blue)
        self._goals[0] += g0_goal.sum()
        self._goals[1] += g1_goal.sum()

        # -------------------------------------------------- 2. Kickoff win rate
        prev_xy_dist = prev_state.ball_pos[:, :2].norm(dim=-1)
        prev_b_speed = prev_state.ball_vel.norm(dim=-1)
        if self._steps > 1:
            teleported_to_center = (prev_state.ball_pos - self._last_ball_pos).norm(dim=-1) > 200.0
        else:
            teleported_to_center = torch.zeros(n_sims, dtype=torch.bool, device=dev)
        at_kickoff_spot = (prev_xy_dist < 150.0) & (prev_b_speed < 50.0)
        start_kickoff = (~self._in_kickoff) & at_kickoff_spot & (self._expect_kickoff | teleported_to_center)
        self._in_kickoff = self._in_kickoff | start_kickoff
        self._kickoff_elapsed = torch.where(start_kickoff, torch.zeros_like(self._kickoff_elapsed), self._kickoff_elapsed)
        self._expect_kickoff = self._expect_kickoff & (~start_kickoff)

        # Advance active kickoff clocks
        self._kickoff_elapsed = torch.where(
            self._in_kickoff, self._kickoff_elapsed + self.dt, self._kickoff_elapsed
        )
        next_by = next_state.ball_pos[:, 1]
        ko_blue_decisive = self._in_kickoff & ((next_by >= KICKOFF_DECISIVE_Y_UU) | (goal_t == 1))
        ko_orange_decisive = self._in_kickoff & ((next_by <= -KICKOFF_DECISIVE_Y_UU) | (goal_t == 2))
        ko_expired = self._in_kickoff & (~ko_blue_decisive) & (~ko_orange_decisive) & (self._kickoff_elapsed >= KICKOFF_WINDOW_S)

        ko_blue_exp_win = ko_expired & (next_by > KICKOFF_TIE_Y_UU)
        ko_orange_exp_win = ko_expired & (next_by < -KICKOFF_TIE_Y_UU)
        ko_tie = ko_expired & (~ko_blue_exp_win) & (~ko_orange_exp_win)

        ko_resolved = ko_blue_decisive | ko_orange_decisive | ko_expired
        ko_win_blue = (ko_blue_decisive | ko_blue_exp_win).to(torch.float64) + 0.5 * ko_tie.to(torch.float64)
        ko_win_orange = (ko_orange_decisive | ko_orange_exp_win).to(torch.float64) + 0.5 * ko_tie.to(torch.float64)
        ko_res_f = ko_resolved.to(torch.float64)

        g0_ko_w, g1_ko_w = self._route_pair(ko_win_blue, ko_win_orange, g0_blue)
        self._kickoff_wins[0] += g0_ko_w.sum()
        self._kickoff_wins[1] += g1_ko_w.sum()
        self._kickoff_total[0] += ko_res_f.sum()
        self._kickoff_total[1] += ko_res_f.sum()

        self._in_kickoff = self._in_kickoff & (~ko_resolved) & (~done_t)
        self._expect_kickoff = self._expect_kickoff | done_t
        self._last_ball_pos.copy_(next_state.ball_pos)

        # -------------------------------------------------- 3. Aerial touch rate
        not_demoed = next_state.is_demoed <= 0.5
        is_touch = (next_state.touched > 0.5) & not_demoed
        is_aerial = (next_state.ball_pos[:, 2:3] >= AERIAL_TOUCH_Z_UU) | (next_state.car_pos[..., 2] >= AERIAL_TOUCH_Z_UU)
        aerial_touch = is_touch & is_aerial

        self._touches[0] += (is_touch & g0_car).sum(dtype=torch.float64)
        self._touches[1] += (is_touch & g1_car).sum(dtype=torch.float64)
        self._aerial_touches[0] += (aerial_touch & g0_car).sum(dtype=torch.float64)
        self._aerial_touches[1] += (aerial_touch & g1_car).sum(dtype=torch.float64)

        # -------------------------------------------------- 4. Avg shot speed (kph)
        next_b_speed = next_state.ball_vel.norm(dim=-1)  # [N]
        bp = next_state.ball_pos
        bv = next_state.ball_vel
        shot_sum_phys: list[torch.Tensor] = []
        shot_cnt_phys: list[torch.Tensor] = []
        for sign, t_mask in ((1.0, phys_blue), (-1.0, phys_orange)):
            team_touched = (is_touch & t_mask).any(dim=1)  # [N]
            dx = -bp[:, 0]
            dy = (BACK_WALL_Y * sign) - bp[:, 1]
            dz = (GOAL_HEIGHT * 0.5) - bp[:, 2]
            inv_d = torch.rsqrt((dx * dx + dy * dy + dz * dz).clamp_min(1.0))
            v_toward = (bv[:, 0] * dx + bv[:, 1] * dy + bv[:, 2] * dz) * inv_d
            attacking = team_touched & (v_toward > 300.0) & (v_toward >= 0.4 * next_b_speed.clamp_min(1.0))
            shot_sum_phys.append(torch.where(attacking, next_b_speed * UU_S_TO_KPH, torch.zeros_like(next_b_speed)).to(torch.float64))
            shot_cnt_phys.append(attacking.to(torch.float64))

        g0_ss, g1_ss = self._route_pair(shot_sum_phys[0], shot_sum_phys[1], g0_blue)
        g0_sc, g1_sc = self._route_pair(shot_cnt_phys[0], shot_cnt_phys[1], g0_blue)
        self._shot_speed_sum_kph[0] += g0_ss.sum()
        self._shot_speed_sum_kph[1] += g1_ss.sum()
        self._shot_count[0] += g0_sc.sum()
        self._shot_count[1] += g1_sc.sum()

        # -------------------------------------------------- 5. Save rate
        saves_phys: list[torch.Tensor] = []
        shots_on_phys: list[torch.Tensor] = []
        for tid, (sign, t_mask, conceded_code) in enumerate(((1.0, phys_blue, 2), (-1.0, phys_orange, 1))):
            threat_prev = _detect_dangerous_shot(prev_state.ball_pos, prev_state.ball_vel, sign)
            threat_now = self._threat_active[:, tid] | threat_prev

            team_touched = (is_touch & t_mask).any(dim=1)
            conceded = goal_t == conceded_code

            prev_vy_toward = -prev_state.ball_vel[:, 1] * sign
            next_vy_toward = -next_state.ball_vel[:, 1] * sign
            next_dist_y = next_state.ball_pos[:, 1] * sign + BACK_WALL_Y
            next_t_goal = next_dist_y / next_vy_toward.clamp_min(1.0)
            next_x_goal = next_state.ball_pos[:, 0] + next_state.ball_vel[:, 0] * next_t_goal
            cleared = (
                (next_vy_toward <= 100.0)
                | (next_vy_toward < prev_vy_toward - 400.0)
                | (next_x_goal.abs() > GOAL_HALF_WIDTH_SAVE_BOX_UU)
            )

            saved = threat_now & team_touched & (~conceded) & cleared
            failed = threat_now & conceded
            fizzled = threat_now & (~saved) & (~failed) & ((next_vy_toward <= 0.0) | (next_b_speed < 200.0) | done_t)

            saves_phys.append(saved.to(torch.float64))
            shots_on_phys.append((saved | failed).to(torch.float64))

            # Update threat state for next step
            still_threat = (threat_now & (~saved) & (~failed) & (~fizzled)) | (
                (~saved) & (~failed) & (~done_t) & _detect_dangerous_shot(next_state.ball_pos, next_state.ball_vel, sign)
            )
            self._threat_active[:, tid] = still_threat & (~done_t)

        g0_sv, g1_sv = self._route_pair(saves_phys[0], saves_phys[1], g0_blue)
        g0_ds, g1_ds = self._route_pair(shots_on_phys[0], shots_on_phys[1], g0_blue)
        self._saves[0] += g0_sv.sum()
        self._saves[1] += g1_sv.sum()
        self._dangerous_shots[0] += g0_ds.sum()
        self._dangerous_shots[1] += g1_ds.sum()

        # -------------------------------------------------- 6. Boost efficiency
        both_active = (prev_state.is_demoed <= 0.5) & not_demoed
        boost_drop = (prev_state.boost - next_state.boost).clamp_min(0.0)
        boost_used = boost_drop
        if actions is not None and actions.ndim >= 2 and actions.is_floating_point() and actions.shape[-1] >= 7:
            ctl = actions.to(device=dev).reshape(n_sims, n_cars, -1)
            boost_pressed = (ctl[..., 6] > 0.5) & (prev_state.boost > 0.5)
            est_spend = prev_state.boost.clamp_max(BOOST_CONSUMPTION_PER_S * self.dt)
            boost_used = torch.where(boost_pressed, torch.maximum(boost_drop, est_spend), boost_drop)
        boost_used = torch.where(both_active, boost_used, torch.zeros_like(boost_used))

        prev_car_speed = prev_state.car_vel.norm(dim=-1)
        already_super = (prev_car_speed >= SUPERSONIC_SPEED_UU) | (prev_state.supersonic > 0.5)
        wasted = torch.where(already_super, boost_used, torch.zeros_like(boost_used))
        productive = torch.where(already_super, torch.zeros_like(boost_used), boost_used)

        self._productive_boost[0] += (productive * g0_car).sum(dtype=torch.float64)
        self._productive_boost[1] += (productive * g1_car).sum(dtype=torch.float64)
        self._wasted_boost[0] += (wasted * g0_car).sum(dtype=torch.float64)
        self._wasted_boost[1] += (wasted * g1_car).sum(dtype=torch.float64)

        # -------------------------------------------------- 7. Demo rate (inflicted by team)
        newly_demoed = (prev_state.is_demoed <= 0.5) & (next_state.is_demoed > 0.5)
        # Opponent newly demoed => inflicted by this group
        self._demos[0] += (newly_demoed & g1_car).sum(dtype=torch.float64)
        self._demos[1] += (newly_demoed & g0_car).sum(dtype=torch.float64)

        # -------------------------------------------------- 8. Supersonic %
        next_car_speed = next_state.car_vel.norm(dim=-1)
        is_super = not_demoed & (next_car_speed >= SUPERSONIC_SPEED_UU)
        self._active_frames[0] += (not_demoed & g0_car).sum(dtype=torch.float64)
        self._active_frames[1] += (not_demoed & g1_car).sum(dtype=torch.float64)
        self._supersonic_frames[0] += (is_super & g0_car).sum(dtype=torch.float64)
        self._supersonic_frames[1] += (is_super & g1_car).sum(dtype=torch.float64)

    def report(self, team: int = 0) -> SkillRadarReport:
        """Materialize a JSON-ready ``SkillRadarReport`` for ``team`` (0=Blue/A, 1=Orange/B)."""
        t = int(team)
        if t not in (0, 1):
            raise ValueError(f"team must be 0 or 1, got {team}")
        opp = 1 - t

        if self._device is None or self._steps == 0:
            raw = {
                "kickoff_win_rate": 0.5,
                "aerial_touch_rate": 0.0,
                "avg_shot_speed_kph": 0.0,
                "save_rate": 0.0,
                "boost_efficiency": 0.0,
                "demo_rate": 0.0,
                "supersonic_pct": 0.0,
                "goal_share": 0.5,
            }
            radar = _normalize_radar_scores(raw)
            axes = [
                {
                    "key": k,
                    "label": SKILL_AXIS_META[k]["label"],
                    "unit": SKILL_AXIS_META[k]["unit"],
                    "raw": raw[k],
                    "score_0_100": radar[k],
                }
                for k in SKILL_AXES
            ]
            return SkillRadarReport(
                team=t,
                raw=raw,
                radar_scores_0_100=radar,
                axes=axes,
                summary={
                    "overall_score": round(sum(radar.values()) / len(SKILL_AXES), 2),
                    "team": t,
                    "n_arenas": 0,
                    "steps": 0,
                    "match_seconds": 0.0,
                    "total_arena_ticks": 0,
                    "kickoffs": 0,
                    "kickoff_wins": 0.0,
                    "touches": 0,
                    "aerial_touches": 0,
                    "shots": 0,
                    "saves": 0,
                    "dangerous_shots": 0,
                    "demos": 0,
                    "goals_for": 0,
                    "goals_against": 0,
                },
                sample_ticks=0,
            )

        # Single device->host transfer for all accumulators
        stats = torch.stack((
            self._kickoff_wins[t],
            self._kickoff_total[t],
            self._touches[t],
            self._aerial_touches[t],
            self._shot_speed_sum_kph[t],
            self._shot_count[t],
            self._saves[t],
            self._dangerous_shots[t],
            self._productive_boost[t],
            self._wasted_boost[t],
            self._demos[t],
            self._supersonic_frames[t],
            self._active_frames[t],
            self._goals[t],
            self._goals[opp],
        )).tolist()
        (
            ko_w, ko_tot, touches, aerial_t, shot_sum, shot_cnt,
            saves, dang_shots, prod_b, waste_b, demos, super_f, act_f,
            gf, ga,
        ) = [float(x) for x in stats]

        match_seconds = float(self._total_sim_steps) * self.dt
        tot_boost = prod_b + waste_b
        tot_goals = gf + ga

        raw = {
            "kickoff_win_rate": round(_finite(ko_w / ko_tot if ko_tot > 0.0 else 0.5, 0.5), 6),
            "aerial_touch_rate": round(_finite(aerial_t / touches if touches > 0.0 else 0.0), 6),
            "avg_shot_speed_kph": round(_finite(shot_sum / shot_cnt if shot_cnt > 0.0 else 0.0), 3),
            "save_rate": round(_finite(saves / dang_shots if dang_shots > 0.0 else 0.0), 6),
            "boost_efficiency": round(_finite(prod_b / tot_boost if tot_boost > 1e-6 else 0.0), 6),
            "demo_rate": round(_finite(demos * (MATCH_LENGTH_EQUIV_S / match_seconds) if match_seconds > 0.0 else 0.0), 4),
            "supersonic_pct": round(_finite(100.0 * super_f / act_f if act_f > 0.0 else 0.0), 3),
            "goal_share": round(_finite(gf / tot_goals if tot_goals > 0.0 else 0.5, 0.5), 6),
        }
        radar = _normalize_radar_scores(raw)
        axes = [
            {
                "key": k,
                "label": SKILL_AXIS_META[k]["label"],
                "unit": SKILL_AXIS_META[k]["unit"],
                "raw": raw[k],
                "score_0_100": radar[k],
            }
            for k in SKILL_AXES
        ]
        summary = {
            "overall_score": round(sum(radar.values()) / len(SKILL_AXES), 2),
            "team": t,
            "n_arenas": int(self._n_sims),
            "steps": int(self._steps),
            "match_seconds": round(match_seconds, 3),
            "total_arena_ticks": int(self._total_sim_steps * self.tick_skip),
            "kickoffs": int(round(ko_tot)),
            "kickoff_wins": round(ko_w, 2),
            "touches": int(round(touches)),
            "aerial_touches": int(round(aerial_t)),
            "shots": int(round(shot_cnt)),
            "saves": int(round(saves)),
            "dangerous_shots": int(round(dang_shots)),
            "demos": int(round(demos)),
            "goals_for": int(round(gf)),
            "goals_against": int(round(ga)),
        }
        return SkillRadarReport(
            team=t,
            raw=raw,
            radar_scores_0_100=radar,
            axes=axes,
            summary=summary,
            sample_ticks=int(self._steps * self.tick_skip),
        )


# --------------------------------------------------------------------------- Highlight Detector
_KIND_PRIORITY: dict[str, int] = {
    "goal": 5,
    "save": 4,
    "aerial_touch": 3,
    "high_speed_shot": 2,
    "demo": 1,
    "action": 0,
}


@dataclass
class HighlightClip:
    """One non-overlapping highlight clip compatible with ``viewer3d.js``."""

    start_tick: int
    end_tick: int
    kind: str
    score: float
    frames: list[dict[str, Any]]
    peak_tick: int = 0
    arena_idx: int = 0
    events: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_tick": int(self.start_tick),
            "end_tick": int(self.end_tick),
            "peak_tick": int(self.peak_tick),
            "kind": str(self.kind),
            "score": round(_finite(self.score), 3),
            "arena_idx": int(self.arena_idx),
            "events": list(self.events),
            "n_frames": len(self.frames),
            "frames": self.frames,
        }


@dataclass
class _BufferedStep:
    tick: int
    frame: dict[str, Any]
    score: float
    kind: str
    events: tuple[str, ...]


class HighlightDetector:
    """Tracks rolling arena-0 (or top-N arena) frames and extracts top-k non-overlapping highlights.

    Scores excitement for:
    - Goals (100+ pts + shot-speed bonus)
    - Saves (65 pts)
    - Aerial touches at ``z >= 400 uu`` (55+ pts + height bonus)
    - High-speed shots ``> 90 kph`` (50+ pts + speed bonus)
    - Demos (40 pts)

    Output ``frames`` lists match the exact ``viewer3d.js`` ``ArenaFrame`` JSON schema.
    """

    def __init__(
        self,
        *,
        tick_skip: int = 8,
        window_pre_steps: int = 24,
        window_post_steps: int = 12,
        max_buffer_steps: int = 900,
        top_arenas: int = 1,
        mode: str = "soccar",
        min_score: float = 1.0,
    ):
        if int(tick_skip) < 1:
            raise ValueError(f"tick_skip must be >= 1, got {tick_skip}")
        if int(top_arenas) < 1:
            raise ValueError(f"top_arenas must be >= 1, got {top_arenas}")
        self.tick_skip = int(tick_skip)
        self.dt = float(self.tick_skip) / 120.0
        self.window_pre_steps = max(0, int(window_pre_steps))
        self.window_post_steps = max(0, int(window_post_steps))
        self.max_buffer_steps = max(16, int(max_buffer_steps))
        self.top_arenas = int(top_arenas)
        self.mode = str(mode)
        self.min_score = float(min_score)
        self.reset()

    def reset(self) -> None:
        self._step_counter: int = 0
        self._buffers: dict[int, deque[_BufferedStep]] = {}
        self._scores: dict[int, list[int]] = {}
        self._threat_active: dict[int, list[bool]] = {}

    def _ensure_arena(self, a: int) -> None:
        if a not in self._buffers:
            self._buffers[a] = deque(maxlen=self.max_buffer_steps)
            self._scores[a] = [0, 0]
            self._threat_active[a] = [False, False]

    @torch.no_grad()
    def update(
        self,
        prev_state: Any,
        next_state: Any,
        *,
        goal: torch.Tensor | None = None,
        step_idx: int | None = None,
    ) -> float:
        """Record one transition for tracked arenas and return max step excitement score."""
        n_sims = int(next_state.ball_pos.shape[0])
        k_arenas = min(self.top_arenas, n_sims)
        if step_idx is None:
            cur_step = self._step_counter
            self._step_counter += 1
        else:
            cur_step = int(step_idx)
            self._step_counter = max(self._step_counter, cur_step + 1)

        tick = cur_step * self.tick_skip
        t_sec = cur_step * self.dt
        goal_t = _infer_goals(prev_state, next_state, goal)

        # Slice only the tracked arenas [0:k_arenas] onto CPU
        g_list = goal_t[:k_arenas].detach().cpu().tolist()
        prev_bp = prev_state.ball_pos[:k_arenas].detach().float().cpu()
        prev_bv = prev_state.ball_vel[:k_arenas].detach().float().cpu()
        next_bp = next_state.ball_pos[:k_arenas].detach().float().cpu()
        next_bv = next_state.ball_vel[:k_arenas].detach().float().cpu()
        next_cp = next_state.car_pos[:k_arenas].detach().float().cpu()
        next_touched = next_state.touched[:k_arenas].detach().float().cpu()
        prev_demo = prev_state.is_demoed[:k_arenas].detach().float().cpu()
        next_demo = next_state.is_demoed[:k_arenas].detach().float().cpu()
        team = next_state.team[:k_arenas].detach().float().cpu()

        max_step_score = 0.0
        for a in range(k_arenas):
            self._ensure_arena(a)
            ga = int(g_list[a])
            if ga == 1:
                self._scores[a][0] += 1
            elif ga == 2:
                self._scores[a][1] += 1

            score_val = 0.0
            events: list[str] = []

            ball_speed = float(next_bv[a].norm().item())
            ball_kph = ball_speed * UU_S_TO_KPH
            not_demoed = next_demo[a] <= 0.5
            touched_a = (next_touched[a] > 0.5) & not_demoed

            # 1. Goal
            if ga > 0:
                score_val += 100.0 + min(30.0, ball_kph * 0.25)
                events.append("goal")

            # 2. Save (dangerous shot cleared by defending team)
            for tid, (sign, conceded_code) in enumerate(((1.0, 2), (-1.0, 1))):
                t_mask = (team[a] <= 0.5) if tid == 0 else (team[a] > 0.5)
                threat_prev = bool(_detect_dangerous_shot(prev_bp[a:a + 1], prev_bv[a:a + 1], sign).item())
                threat_now = self._threat_active[a][tid] or threat_prev
                def_touched = bool((touched_a & t_mask).any().item())
                conceded = ga == conceded_code
                prev_vy_tow = float(-prev_bv[a, 1].item() * sign)
                next_vy_tow = float(-next_bv[a, 1].item() * sign)
                next_dy = float(next_bp[a, 1].item() * sign + BACK_WALL_Y)
                next_x_goal = float(next_bp[a, 0].item() + next_bv[a, 0].item() * (next_dy / max(next_vy_tow, 1.0)))
                cleared = (
                    (next_vy_tow <= 100.0)
                    or (next_vy_tow < prev_vy_tow - 400.0)
                    or (abs(next_x_goal) > GOAL_HALF_WIDTH_SAVE_BOX_UU)
                )
                if threat_now and def_touched and (not conceded) and cleared:
                    score_val += 65.0
                    if "save" not in events:
                        events.append("save")
                    self._threat_active[a][tid] = False
                elif threat_now and (conceded or next_vy_tow <= 0.0 or ball_speed < 200.0):
                    self._threat_active[a][tid] = False
                else:
                    next_threat = (ga == 0) and bool(_detect_dangerous_shot(next_bp[a:a + 1], next_bv[a:a + 1], sign).item())
                    self._threat_active[a][tid] = (threat_now or next_threat) and (ga == 0)

            # 3. Aerial touch > 400 uu
            if bool(touched_a.any().item()):
                car_z_touched = next_cp[a, touched_a, 2]
                max_z = max(float(next_bp[a, 2].item()), float(car_z_touched.max().item()))
                if max_z >= HIGHLIGHT_AERIAL_Z_UU:
                    score_val += 55.0 + min(25.0, (max_z - HIGHLIGHT_AERIAL_Z_UU) / 40.0)
                    events.append("aerial_touch")

            # 4. High-speed shot > 90 kph toward opponent net
            if ball_kph > HIGHLIGHT_SHOT_KPH and bool(touched_a.any().item()):
                for tid, sign in ((0, 1.0), (1, -1.0)):
                    t_mask = (team[a] <= 0.5) if tid == 0 else (team[a] > 0.5)
                    if bool((touched_a & t_mask).any().item()):
                        dx = -float(next_bp[a, 0].item())
                        dy = BACK_WALL_Y * sign - float(next_bp[a, 1].item())
                        dz = GOAL_HEIGHT * 0.5 - float(next_bp[a, 2].item())
                        norm_g = max(1.0, math.sqrt(dx * dx + dy * dy + dz * dz))
                        v_tow = (
                            float(next_bv[a, 0].item()) * dx
                            + float(next_bv[a, 1].item()) * dy
                            + float(next_bv[a, 2].item()) * dz
                        ) / norm_g
                        if v_tow > 300.0 and v_tow >= 0.4 * max(ball_speed, 1.0):
                            score_val += 50.0 + min(30.0, (ball_kph - HIGHLIGHT_SHOT_KPH) * 0.6)
                            if "high_speed_shot" not in events:
                                events.append("high_speed_shot")
                            break

            # 5. Demo
            newly_demoed = (prev_demo[a] <= 0.5) & (next_demo[a] > 0.5)
            n_demos = int(newly_demoed.sum().item())
            if n_demos > 0:
                score_val += 40.0 * n_demos
                events.append("demo")

            primary_kind = max(events, key=lambda e: _KIND_PRIORITY.get(e, 0)) if events else "action"
            frame = _state_to_viewer_frame(
                next_state,
                arena_idx=a,
                mode=self.mode,
                score=(self._scores[a][0], self._scores[a][1]),
                t=t_sec,
                step=cur_step,
            )
            self._buffers[a].append(_BufferedStep(
                tick=tick,
                frame=frame,
                score=score_val,
                kind=primary_kind,
                events=tuple(events),
            ))
            if score_val > max_step_score:
                max_step_score = score_val

        return max_step_score

    def top_highlights(self, k: int = 5, *, min_score: float | None = None) -> list[HighlightClip]:
        """Return up to ``k`` highest-scoring non-overlapping ``HighlightClip`` windows."""
        k_int = max(0, int(k))
        if k_int == 0:
            return []
        thresh = self.min_score if min_score is None else float(min_score)

        candidates: list[tuple[float, int, int, int, int, str, list[str]]] = []
        # tuple: (window_score, arena_idx, start_i, end_i, peak_i, kind, events)
        for a, buf in self._buffers.items():
            items = list(buf)
            n = len(items)
            for i, entry in enumerate(items):
                if entry.score < thresh:
                    continue
                lo = max(0, i - self.window_pre_steps)
                hi = min(n - 1, i + self.window_post_steps)
                # Window score = peak excitement + discounted nearby excitement
                extra = sum(items[j].score for j in range(lo, hi + 1) if j != i)
                win_score = entry.score + 0.25 * extra
                ev_set: list[str] = []
                for j in range(lo, hi + 1):
                    for ev in items[j].events:
                        if ev not in ev_set:
                            ev_set.append(ev)
                kind = max(ev_set, key=lambda e: _KIND_PRIORITY.get(e, 0)) if ev_set else entry.kind
                candidates.append((win_score, a, lo, hi, i, kind, ev_set))

        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
        selected: list[HighlightClip] = []
        used_ranges: dict[int, list[tuple[int, int]]] = {}

        for win_score, a, lo, hi, peak_i, kind, ev_set in candidates:
            if len(selected) >= k_int:
                break
            items = list(self._buffers[a])
            s_tick = items[lo].tick
            e_tick = items[hi].tick
            p_tick = items[peak_i].tick

            ranges = used_ranges.setdefault(a, [])
            if any(s_tick <= r_end and e_tick >= r_start for r_start, r_end in ranges):
                continue
            ranges.append((s_tick, e_tick))
            frames = [items[j].frame for j in range(lo, hi + 1)]
            selected.append(HighlightClip(
                start_tick=s_tick,
                end_tick=e_tick,
                peak_tick=p_tick,
                kind=kind,
                score=win_score,
                arena_idx=a,
                events=ev_set,
                frames=frames,
            ))

        return selected

    def to_dict(self, k: int = 5, *, min_score: float | None = None) -> dict[str, Any]:
        clips = self.top_highlights(k=k, min_score=min_score)
        return {
            "count": len(clips),
            "highlights": [c.to_dict() for c in clips],
        }


# --------------------------------------------------------------------------- Checkpoint Diff
def _load_policy(spec: Any, device: torch.device, fallback_name: str) -> tuple[nn.Module, str]:
    """Load an ActorCritic / nn.Module from a file path, checkpoint dict, or live module."""
    if isinstance(spec, nn.Module):
        return spec.to(device).eval(), fallback_name
    if isinstance(spec, (str, os.PathLike)):
        p = Path(spec)
        ck = torch.load(p, map_location=device, weights_only=True)
        weights = ck["net"] if isinstance(ck, dict) and "net" in ck else ck
        cfg = ck.get("cfg") if isinstance(ck, dict) else None
        net = ActorCritic.from_weights(weights, cfg).to(device).eval()
        return net, p.name
    if isinstance(spec, dict):
        weights = spec["net"] if "net" in spec else spec
        cfg = spec.get("cfg")
        net = ActorCritic.from_weights(weights, cfg).to(device).eval()
        return net, str(spec.get("name", fallback_name))
    raise TypeError(f"Unsupported checkpoint spec: {type(spec).__name__}; expected path, dict, or nn.Module")


@torch.no_grad()
def _policy_logits(net: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    """Compute policy logits [B, A] from an ActorCritic or generic module."""
    x = net.compact(obs) if hasattr(net, "compact") and getattr(net, "inputs", None) is not None else obs
    if hasattr(net, "logits_and_value"):
        logits, _ = net.logits_and_value(x, policy=True, critic=False)
        return logits.float()
    out = net(x)
    first = out[0] if isinstance(out, (tuple, list)) else out
    if first.ndim != 2:
        raise ValueError(f"Policy forward must produce 2D logits [B, A], got shape {tuple(first.shape)}")
    return first.float()


@torch.no_grad()
def _policy_act(net: nn.Module, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
    """Sample or greedily pick discrete actions [B] from a policy."""
    if hasattr(net, "act"):
        x = net.compact(obs) if hasattr(net, "compact") and getattr(net, "inputs", None) is not None else obs
        out = net.act(x, deterministic=deterministic)
        act = out[0] if isinstance(out, (tuple, list)) else out
        return act.to(device=obs.device, dtype=torch.long).reshape(obs.shape[0])
    logits = _policy_logits(net, obs)
    if deterministic:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).squeeze(-1)


@torch.no_grad()
def compute_policy_divergence(
    policy_a: nn.Module,
    policy_b: nn.Module,
    obs_batch: torch.Tensor,
) -> tuple[float, float]:
    """Compute ``(action_agreement_pct, mean_policy_kl)`` for ``KL(pi_A || pi_B)`` on ``obs_batch``."""
    if obs_batch.numel() == 0:
        return 100.0, 0.0
    logits_a = _policy_logits(policy_a, obs_batch)
    logits_b = _policy_logits(policy_b, obs_batch)

    log_pa = F.log_softmax(logits_a, dim=-1)
    log_pb = F.log_softmax(logits_b, dim=-1)
    pa = log_pa.exp()
    kl = (pa * (log_pa - log_pb)).sum(dim=-1).clamp_min(0.0)
    mean_kl = _finite(float(kl.mean().item()), 0.0)

    act_a = logits_a.argmax(dim=-1)
    act_b = logits_b.argmax(dim=-1)
    agree_pct = _finite(float((act_a == act_b).float().mean().item() * 100.0), 0.0)
    return agree_pct, mean_kl


@dataclass
class CheckpointDiff:
    """Result of comparing two checkpoints A and B on identical states / deterministic arenas."""

    name_a: str
    name_b: str
    goals_a: int
    goals_b: int
    goal_share_a: float
    goal_share_b: float
    radar_a: SkillRadarReport
    radar_b: SkillRadarReport
    deltas: dict[str, float]
    radar_deltas: dict[str, float]
    action_agreement_pct: float
    mean_policy_kl: float
    kl_samples: int
    seed: int = 0
    n_sims: int = 0
    seconds: float = 0.0
    highlights: list[HighlightClip] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name_a": str(self.name_a),
            "name_b": str(self.name_b),
            "head_to_head": {
                "goals_a": int(self.goals_a),
                "goals_b": int(self.goals_b),
                "goal_share_a": round(_finite(self.goal_share_a, 0.5), 6),
                "goal_share_b": round(_finite(self.goal_share_b, 0.5), 6),
                "n_sims": int(self.n_sims),
                "seconds": round(_finite(self.seconds), 3),
                "seed": int(self.seed),
            },
            "goals_a": int(self.goals_a),
            "goals_b": int(self.goals_b),
            "goal_share_a": round(_finite(self.goal_share_a, 0.5), 6),
            "goal_share_b": round(_finite(self.goal_share_b, 0.5), 6),
            "radar_a": self.radar_a.to_dict(),
            "radar_b": self.radar_b.to_dict(),
            "deltas": {k: round(_finite(self.deltas[k]), 6) for k in SKILL_AXES},
            "radar_deltas": {k: round(_finite(self.radar_deltas[k]), 2) for k in SKILL_AXES},
            "action_agreement_pct": round(_finite(self.action_agreement_pct), 4),
            "mean_policy_kl": round(_finite(self.mean_policy_kl), 8),
            "kl_samples": int(self.kl_samples),
            "seed": int(self.seed),
            "highlights": [h.to_dict() for h in self.highlights],
        }


def _clone_state_snapshot(state: Any) -> Any:
    """Create a lightweight detached snapshot of a ``State`` before stepping the simulator."""
    from .sim import State

    raw = getattr(state, "_raw", None)
    if raw is not None:
        return State.from_tensor(raw.clone(), int(state.boost.shape[1]))
    return State(
        ball_pos=state.ball_pos.clone(),
        ball_vel=state.ball_vel.clone(),
        ball_ang=state.ball_ang.clone(),
        car_pos=state.car_pos.clone(),
        car_vel=state.car_vel.clone(),
        car_ang=state.car_ang.clone(),
        car_forward=state.car_forward.clone(),
        car_up=state.car_up.clone(),
        boost=state.boost.clone(),
        on_ground=state.on_ground.clone(),
        has_flip=state.has_flip.clone(),
        is_demoed=state.is_demoed.clone(),
        team=state.team.clone(),
        touched=state.touched.clone(),
        supersonic=state.supersonic.clone(),
        pads=state.pads.clone(),
    )


@torch.no_grad()
def compare_checkpoints(
    ckpt_a: Any,
    ckpt_b: Any,
    *,
    env: Env | None = None,
    mesh_dir: str | None = None,
    obs_batch: torch.Tensor | None = None,
    n_sims: int = 32,
    team_size: int = 1,
    seconds: float = 15.0,
    tick_skip: int = 8,
    seed: int = 0,
    deterministic: bool = True,
    device: str | torch.device | None = None,
    name_a: str | None = None,
    name_b: str | None = None,
    n_obs_samples: int = 512,
    record_highlights: bool = False,
    top_highlights: int = 3,
    obs_builder_fn: Callable[[int, torch.device], Any] | None = None,
    action_parser_fn: Callable[[torch.device], Any] | None = None,
) -> CheckpointDiff:
    """Compare two checkpoints ``ckpt_a`` and ``ckpt_b`` on identical states / deterministic arenas.

    Supports two execution modes:
    1. **Live GPU Head-to-Head Mode** (when ``env`` or ``mesh_dir`` is provided):
       Runs both policies head-to-head with side symmetry on deterministic seed arenas,
       tracks side-by-side 8-axis ``SkillRadarReport`` for A and B, computes exact
       ``KL(pi_A || pi_B)`` and ``action_agreement_pct`` on the identical visited observations,
       and optionally captures top-k ``HighlightClip`` windows.
    2. **Offline / CPU Policy Diff Mode** (when ``env`` and ``mesh_dir`` are both ``None``):
       Runs cleanly on CPU (or chosen ``device``) without CUDA or meshes, evaluating exact
       ``KL(pi_A || pi_B)`` and ``action_agreement_pct`` on ``obs_batch`` (or deterministic
       seeded synthetic observations matching the policy input size).
    """
    owns_env = False
    if env is not None:
        dev = torch.device(env.device)
    elif mesh_dir is not None:
        dev = torch.device("cuda" if device is None else device)
        obs_b = obs_builder_fn(team_size, dev) if obs_builder_fn else DefaultObs(max_team_size=3, device=dev)
        act_p = action_parser_fn(dev) if action_parser_fn else LookupTableAction(device=dev)
        env = Env(
            mesh_dir,
            int(n_sims),
            team_size=int(team_size),
            tick_skip=int(tick_skip),
            seed=int(seed),
            obs_builder=obs_b,
            action_parser=act_p,
            device=dev,
        )
        owns_env = True
    else:
        if device is not None:
            dev = torch.device(device)
        elif obs_batch is not None:
            dev = obs_batch.device
        elif isinstance(ckpt_a, nn.Module):
            try:
                dev = next(ckpt_a.parameters()).device
            except StopIteration:
                dev = torch.device("cpu")
        else:
            dev = torch.device("cpu")

    net_a, inferred_a = _load_policy(ckpt_a, dev, "checkpoint_a")
    net_b, inferred_b = _load_policy(ckpt_b, dev, "checkpoint_b")
    label_a = name_a or inferred_a
    label_b = name_b or inferred_b

    try:
        # -------------------------------------------------- Offline / CPU mode
        if env is None:
            if obs_batch is None:
                obs_dim = int(getattr(net_a, "obs_size", 0))
                if obs_dim <= 0:
                    first_lin = next(m for m in net_a.modules() if isinstance(m, nn.Linear))
                    obs_dim = int(first_lin.in_features)
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(seed))
                obs_eval = torch.randn(int(n_obs_samples), obs_dim, generator=gen, dtype=torch.float32).to(dev)
            else:
                obs_eval = obs_batch.to(device=dev, dtype=torch.float32)

            agree_pct, mean_kl = compute_policy_divergence(net_a, net_b, obs_eval)
            empty_analyzer = SkillAnalyzer(tick_skip=tick_skip)
            radar_a = empty_analyzer.report(team=0)
            radar_b = empty_analyzer.report(team=1)
            deltas = {k: round(radar_b.raw[k] - radar_a.raw[k], 6) for k in SKILL_AXES}
            radar_deltas = {k: round(radar_b.radar_scores_0_100[k] - radar_a.radar_scores_0_100[k], 2) for k in SKILL_AXES}
            return CheckpointDiff(
                name_a=label_a,
                name_b=label_b,
                goals_a=0,
                goals_b=0,
                goal_share_a=0.5,
                goal_share_b=0.5,
                radar_a=radar_a,
                radar_b=radar_b,
                deltas=deltas,
                radar_deltas=radar_deltas,
                action_agreement_pct=agree_pct,
                mean_policy_kl=mean_kl,
                kl_samples=int(obs_eval.shape[0]),
                seed=int(seed),
                n_sims=0,
                seconds=0.0,
                highlights=[],
            )

        # -------------------------------------------------- Live Env head-to-head mode
        torch.manual_seed(int(seed))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))

        ia, ib = split_teams(env.n_sims, env.n_cars, dev)
        half = (env.n_sims + 1) // 2
        a_is_blue = torch.arange(env.n_sims, device=dev) < half

        actions = torch.zeros(env.n_agents, dtype=torch.long, device=dev)
        sim_goals_a = torch.zeros(env.n_sims, dtype=torch.int64, device=dev)
        sim_goals_b = torch.zeros(env.n_sims, dtype=torch.int64, device=dev)

        analyzer = SkillAnalyzer(tick_skip=env.sim.tick_skip)
        detector = HighlightDetector(tick_skip=env.sim.tick_skip, mode=env.mode) if record_highlights else None

        obs = env.reset()
        prev_state = _clone_state_snapshot(env.sim.view())

        n_steps = max(1, round(float(seconds) * 120.0 / env.sim.tick_skip))
        kl_sum = torch.zeros((), dtype=torch.float64, device=dev)
        agree_sum = torch.zeros((), dtype=torch.float64, device=dev)
        kl_count = 0

        # Sample policy KL on evenly spaced steps (or all steps when small) to keep latency low
        kl_stride = max(1, n_steps // 16)

        for step_i in range(n_steps):
            if step_i % kl_stride == 0:
                logits_a = _policy_logits(net_a, obs)
                logits_b = _policy_logits(net_b, obs)
                log_pa = F.log_softmax(logits_a, dim=-1)
                log_pb = F.log_softmax(logits_b, dim=-1)
                kl_step = (log_pa.exp() * (log_pa - log_pb)).sum(dim=-1).clamp_min(0.0)
                kl_sum += kl_step.sum(dtype=torch.float64)
                agree_sum += (logits_a.argmax(dim=-1) == logits_b.argmax(dim=-1)).sum(dtype=torch.float64)
                kl_count += int(obs.shape[0])

                if deterministic:
                    actions[ia] = logits_a[ia].argmax(dim=-1)
                    actions[ib] = logits_b[ib].argmax(dim=-1)
                else:
                    actions[ia] = torch.multinomial(log_pa[ia].exp(), 1).squeeze(-1)
                    actions[ib] = torch.multinomial(log_pb[ib].exp(), 1).squeeze(-1)
            else:
                actions[ia] = _policy_act(net_a, obs[ia], deterministic=deterministic)
                actions[ib] = _policy_act(net_b, obs[ib], deterministic=deterministic)

            ctl = env.actions(actions).view(env.n_sims, env.n_cars, -1)
            obs, _, term, trunc, goal = env.step(actions)
            done_sim = (term | trunc).view(env.n_sims, env.n_cars)[:, 0]

            # Use pre-reset final_view() so goal/touch/vel state matches the transition accurately
            final_state = env.sim.final_view()
            analyzer.update(
                prev_state,
                final_state,
                actions=ctl,
                goal=goal,
                done=done_sim,
                group0_is_blue=a_is_blue,
            )
            if detector is not None:
                detector.update(prev_state, final_state, goal=goal, step_idx=step_i)

            a_scored = torch.where(a_is_blue, goal == 1, goal == 2)
            b_scored = torch.where(a_is_blue, goal == 2, goal == 1)
            sim_goals_a += a_scored.to(torch.int64)
            sim_goals_b += b_scored.to(torch.int64)

            prev_state = _clone_state_snapshot(env.sim.view())

        goals_a = int(sim_goals_a.sum().item())
        goals_b = int(sim_goals_b.sum().item())
        tot_g = goals_a + goals_b
        goal_share_a = (goals_a / tot_g) if tot_g > 0 else 0.5
        goal_share_b = (goals_b / tot_g) if tot_g > 0 else 0.5

        radar_a = analyzer.report(team=0)
        radar_b = analyzer.report(team=1)
        deltas = {k: round(radar_b.raw[k] - radar_a.raw[k], 6) for k in SKILL_AXES}
        radar_deltas = {
            k: round(radar_b.radar_scores_0_100[k] - radar_a.radar_scores_0_100[k], 2)
            for k in SKILL_AXES
        }

        mean_kl = _finite(float((kl_sum / max(kl_count, 1)).item()), 0.0)
        agree_pct = _finite(float((agree_sum / max(kl_count, 1) * 100.0).item()), 0.0)
        clips = detector.top_highlights(k=top_highlights) if detector is not None else []

        return CheckpointDiff(
            name_a=label_a,
            name_b=label_b,
            goals_a=goals_a,
            goals_b=goals_b,
            goal_share_a=goal_share_a,
            goal_share_b=goal_share_b,
            radar_a=radar_a,
            radar_b=radar_b,
            deltas=deltas,
            radar_deltas=radar_deltas,
            action_agreement_pct=agree_pct,
            mean_policy_kl=mean_kl,
            kl_samples=kl_count,
            seed=int(seed),
            n_sims=int(env.n_sims),
            seconds=float(seconds),
            highlights=clips,
        )
    finally:
        if owns_env and env is not None:
            env.sim.close()


__all__ = [
    "SKILL_AXES",
    "SKILL_AXIS_META",
    "SkillRadarReport",
    "SkillAnalyzer",
    "HighlightClip",
    "HighlightDetector",
    "CheckpointDiff",
    "compute_policy_divergence",
    "compare_checkpoints",
]
