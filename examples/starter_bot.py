"""Pre-tuned self-play starter bot using standard EclipseRL PPO.

    python examples/starter_bot.py --meshes path/to/collision_meshes
    python examples/starter_bot.py --meshes path/to/collision_meshes --modes 1,2 --steps 300M --tensorboard
    torchrun --standalone --nproc_per_node=4 examples/starter_bot.py --meshes path/to/collision_meshes --preset long
    python -m eclipse_rl.launch --gpus 4 examples/starter_bot.py --meshes path/to/collision_meshes --preset long

After training, rate checkpoints, render a 3D clip, or export straight to RLBot v5:

    python tools/evaluate.py --meshes path/to/collision_meshes runs/starter
    python examples/render.py --meshes path/to/collision_meshes --ckpt runs/starter/ckpt_final.pt --team 2 --out match.webp
    python tools/export_rlbot.py runs/starter/ckpt_final.pt --out my_bot --name "My Bot"

--sims, --batch and --minibatch are per GPU.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from eclipse_rl import Env, OpponentPool, PPO, PPOConfig, Starts, TrainLog, find_sims, init_distributed  # noqa: E402
from eclipse_rl.env import BACK_WALL_Y, BALL_MAX_SPEED, CAR_MAX_SPEED, GOAL_HEIGHT  # noqa: E402
from eclipse_rl.modes_rl import MODE_DEFAULT_TEAM_SIZE, ModeEnv, make_mode_preset  # noqa: E402
from eclipse_rl.sim import State  # noqa: E402


# ------------------------------------------------------------------------------------------------ presets
# Presets bundle network size, batch size, PPO hyperparameters, start situations and opponent pool.
# Pass any CLI flag (e.g. --modes 1,2 --batch 131072 --lr 5e-4) to override a single setting.
@dataclass(frozen=True)
class Preset:
    modes: str
    hidden: tuple[int, ...]
    batch_size: int
    minibatch_size: int
    epochs: int
    lr: float
    lr_end: float
    lr_decay_steps: int
    gamma: float
    gae_lambda: float
    ent_coef: float
    bootstrap_time_limit: bool
    no_touch_seconds: float
    timeout_seconds: float
    old_opponents: float
    opponent_save_every: int
    opponent_swap_every: int
    opponent_pool_size: int
    starts: str | None
    vel_decay_steps: int


PRESETS: dict[str, Preset] = {
    "fast": Preset(
        modes="1,2",
        hidden=(256, 256, 256),
        batch_size=131_072,
        minibatch_size=16_384,
        epochs=3,
        lr=5e-4,
        lr_end=2e-4,
        lr_decay_steps=150_000_000,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        bootstrap_time_limit=True,
        no_touch_seconds=0.0,
        timeout_seconds=300.0,
        old_opponents=0.2,
        opponent_save_every=100,
        opponent_swap_every=25,
        opponent_pool_size=32,
        starts="air=0.10,wall=0.05,shot=0.10,dribble=0.05",
        vel_decay_steps=60_000_000,
    ),
    "balanced": Preset(
        modes="1,2,3",
        hidden=(512, 512, 512),
        batch_size=131_072,
        minibatch_size=16_384,
        epochs=3,
        lr=5e-4,
        lr_end=2e-4,
        lr_decay_steps=200_000_000,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        bootstrap_time_limit=True,
        no_touch_seconds=0.0,
        timeout_seconds=300.0,
        old_opponents=0.2,
        opponent_save_every=100,
        opponent_swap_every=25,
        opponent_pool_size=32,
        starts="air=0.10,wall=0.05,shot=0.10,dribble=0.05",
        vel_decay_steps=60_000_000,
    ),
    "long": Preset(
        modes="1,2,3",
        hidden=(512, 512, 512),
        batch_size=131_072,
        minibatch_size=16_384,
        epochs=3,
        lr=5e-4,
        lr_end=1.5e-4,
        lr_decay_steps=500_000_000,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        bootstrap_time_limit=True,
        no_touch_seconds=0.0,
        timeout_seconds=300.0,
        old_opponents=0.2,
        opponent_save_every=100,
        opponent_swap_every=25,
        opponent_pool_size=64,
        starts="air=0.10,wall=0.05,shot=0.10,dribble=0.05",
        vel_decay_steps=100_000_000,
    ),
}


# ------------------------------------------------------------------------------------------------ reward
# Single-step displacement thresholds (for tick_skip <= 12) used for sync-free reset detection on timeouts.
_BALL_TELEPORT_SQ = 650.0 ** 2
_CAR_TELEPORT_SQ = 380.0 ** 2
_GOAL_Z = GOAL_HEIGHT * 0.5


class StarterReward:
    """Anti-plateau, CUDA-graph-recordable reward with named terms for TrainLog's reward_share/*.

    Combines zero-sum goals, exact zero-sum potential-based shaping (PBRS: ball territory, ball velocity
    toward goal, team possession), power/directional/aerial touches, zero-sum demos, reset-safe boost
    pickups, and an approach-velocity term that decays to a safe floor (0.20 -> 0.06 over 60M steps).

    Edit any weight below to customize playstyle. The decaying approach weight lives in a GPU tensor
    updated in place via set_step(), so CUDA graphs are recorded once and never re-recorded.
    """

    recordable = True  # tensor-only ops: zero .item(), .any(), Python RNG, or Python counters per step

    def __init__(
        self,
        device: str | torch.device = "cuda",
        w_goal: float = 15.0,            # zero-sum goal (+w scoring team, -w conceding)
        gamma: float = 0.99,             # PBRS discount factor (should match PPOConfig.gamma)
        w_phi_pos: float = 3.5,          # PBRS potential: ball field territory (-1 own goal .. +1 opp goal)
        w_phi_vel: float = 2.0,          # PBRS potential: zero-sum ball velocity toward goals
        w_phi_poss: float = 0.75,        # PBRS potential: closest active car distance advantage
        w_touch_base: float = 0.50,      # touch baseline
        w_touch_power: float = 2.0,      # touch bonus for strong ball velocity change (power shots / clears)
        w_touch_shot: float = 1.5,       # touch bonus for directing ball toward opponent goal (penalizes own-goal taps)
        w_touch_aerial: float = 0.8,     # touch bonus scaled by ball height above ground
        w_vel_start: float = 0.20,       # initial velocity-to-ball weight for fast early kickoffs
        w_vel_end: float = 0.06,         # permanent floor (keeping > 0 prevents entropy collapse under RunningStd)
        vel_decay_steps: int = 60_000_000,
        w_demo: float = 1.5,             # zero-sum demolition pulse
        w_boost: float = 0.25,           # reset- and post-demo-respawn-safe boost pickup
    ):
        self.device = torch.device(device)
        self.w_goal = float(w_goal)
        self.gamma = float(gamma)
        self.w_phi_pos = float(w_phi_pos)
        self.w_phi_vel = float(w_phi_vel)
        self.w_phi_poss = float(w_phi_poss)
        self.w_touch_base = float(w_touch_base)
        self.w_touch_power = float(w_touch_power)
        self.w_touch_shot = float(w_touch_shot)
        self.w_touch_aerial = float(w_touch_aerial)
        self.w_vel_start = float(w_vel_start)
        self.w_vel_end = float(w_vel_end)
        self.vel_decay_steps = int(vel_decay_steps)
        self.w_demo = float(w_demo)
        self.w_boost = float(w_boost)
        # In-place GPU scalar (mutated via .fill_ between iterations so Env.record_key() stays constant)
        self._vel_w = torch.tensor(self.w_vel_start, dtype=torch.float32, device=self.device)
        self._sign_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._bufs: dict[tuple[int, int, torch.device], dict[str, torch.Tensor]] = {}

    def set_step(self, total_steps: int) -> float:
        """Update the approach-velocity weight in place from total_steps without invalidating CUDA graphs."""
        t = min(1.0, max(0.0, float(total_steps) / float(max(1, self.vel_decay_steps))))
        w = self.w_vel_start + (self.w_vel_end - self.w_vel_start) * t
        self._vel_w.fill_(w)
        return w

    def _sign(self, n_cars: int, device: torch.device) -> torch.Tensor:
        key = (n_cars, device)
        if key not in self._sign_cache:
            half = n_cars // 2
            self._sign_cache[key] = torch.tensor(
                [1.0] * half + [-1.0] * (n_cars - half), device=device, dtype=torch.float32
            )[None, :]
        return self._sign_cache[key]

    def _get_buf(self, s: State) -> dict[str, torch.Tensor]:
        n, c = s.boost.shape
        dev = s.boost.device
        key = (n, c, dev)
        buf = self._bufs.get(key)
        if buf is None:
            buf = {
                "prev_phi": torch.zeros(n, 1, device=dev, dtype=torch.float32),
                "prev_valid": torch.zeros(n, 1, device=dev, dtype=torch.float32),
                "prev_ball_pos": torch.zeros(n, 3, device=dev, dtype=torch.float32),
                "prev_ball_vel": torch.zeros(n, 3, device=dev, dtype=torch.float32),
                "prev_car_pos": torch.zeros(n, c, 3, device=dev, dtype=torch.float32),
                "prev_demo": torch.zeros(n, c, device=dev, dtype=torch.float32),
                "prev_boost": torch.zeros(n, c, device=dev, dtype=torch.float32),
            }
            self._bufs[key] = buf
        return buf

    @staticmethod
    def _detect_step_valid(s: State, buf: dict[str, torch.Tensor]) -> torch.Tensor:
        """[N, 1]: 1.0 when continuous from previous step, 0.0 on first step or after any episode reset."""
        ball_d = s.ball_pos - buf["prev_ball_pos"]
        ball_jump = (ball_d * ball_d).sum(dim=-1, keepdim=True) > _BALL_TELEPORT_SQ
        car_d = s.car_pos - buf["prev_car_pos"]
        car_jump_sq = (car_d * car_d).sum(dim=-1)
        active = (buf["prev_demo"] < 0.5) & (s.is_demoed < 0.5)
        car_jump = (active & (car_jump_sq > _CAR_TELEPORT_SQ)).any(dim=1, keepdim=True)
        return buf["prev_valid"] * (~(ball_jump | car_jump)).to(torch.float32)

    @staticmethod
    def _ball_vel_to_goals(s: State) -> tuple[torch.Tensor, torch.Tensor]:
        """([N, 1], [N, 1]): normalized ball velocity toward Orange (+Y) and Blue (-Y) goal mouths."""
        bp, bv = s.ball_pos, s.ball_vel
        dx = -bp[:, 0:1]
        dz = _GOAL_Z - bp[:, 2:3]
        dy_o = BACK_WALL_Y - bp[:, 1:2]
        dy_b = -BACK_WALL_Y - bp[:, 1:2]
        inv_o = torch.rsqrt((dx * dx + dy_o * dy_o + dz * dz).clamp_min(1.0))
        inv_b = torch.rsqrt((dx * dx + dy_b * dy_b + dz * dz).clamp_min(1.0))
        v_o = (bv[:, 0:1] * dx + bv[:, 1:2] * dy_o + bv[:, 2:3] * dz) * inv_o * (1.0 / BALL_MAX_SPEED)
        v_b = (bv[:, 0:1] * dx + bv[:, 1:2] * dy_b + bv[:, 2:3] * dz) * inv_b * (1.0 / BALL_MAX_SPEED)
        return v_o, v_b

    @staticmethod
    def _team_possession_phi(s: State) -> torch.Tensor:
        """[N, 1] in [-1, 1]: +1 when Blue's closest active car is much closer to the ball than Orange's."""
        half = s.boost.shape[1] // 2
        diff = s.car_pos - s.ball_pos[:, None, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1.0)) + s.is_demoed * 10000.0
        d_blue = dist[:, :half].min(dim=1, keepdim=True).values
        d_orange = dist[:, half:].min(dim=1, keepdim=True).values
        return ((d_orange - d_blue) * (1.0 / 4000.0)).clamp(-1.0, 1.0)

    def __call__(self, s: State, goal: torch.Tensor) -> dict[str, torch.Tensor]:
        """Returns named reward terms, each [n_sims, n_cars]. Env sums them and logs reward_share/*."""
        n_cars = s.boost.shape[1]
        half = n_cars // 2
        sign = self._sign(n_cars, s.boost.device)
        buf = self._get_buf(s)

        valid = self._detect_step_valid(s, buf)
        is_goal = (goal > 0)[:, None]
        goal_diff = ((goal == 1).to(torch.float32) - (goal == 2).to(torch.float32))[:, None]

        # Exact zero-sum policy-invariant PBRS (terminal Phi = 0 on goals)
        v_o, v_b = self._ball_vel_to_goals(s)
        phi_pos = (s.ball_pos[:, 1:2] * (1.0 / BACK_WALL_Y)).clamp(-1.0, 1.0)
        phi_raw = (
            self.w_phi_pos * phi_pos
            + (self.w_phi_vel * 0.5) * (v_o - v_b)
            + self.w_phi_poss * self._team_possession_phi(s)
        )
        phi_next = torch.where(is_goal, 0.0, phi_raw)
        pbrs = ((self.gamma * phi_next - buf["prev_phi"]) * valid) * sign

        # Power + directional + aerial touch (rewards boomers & shots on target, penalizes own-goal taps)
        dv = s.ball_vel - buf["prev_ball_vel"]
        dv_norm = (torch.sqrt((dv * dv).sum(dim=-1, keepdim=True).clamp_min(1e-6)) * (1.0 / BALL_MAX_SPEED)) * valid
        v_opp = torch.where(sign > 0.0, v_o, v_b)
        air_h = ((s.ball_pos[:, 2:3] - 93.0) * (1.0 / 1000.0)).clamp(0.0, 1.5)
        power_touch = s.touched * (
            self.w_touch_base + self.w_touch_power * dv_norm + self.w_touch_shot * v_opp + self.w_touch_aerial * air_h
        )

        # Approach velocity (decays to a safe non-zero floor via self._vel_w)
        to_ball = s.ball_pos[:, None, :] - s.car_pos
        inv_dist = torch.rsqrt((to_ball * to_ball).sum(dim=-1).clamp_min(1.0))
        vel_to_ball = self._vel_w * (((s.car_vel * to_ball).sum(dim=-1) * inv_dist) * (1.0 / CAR_MAX_SPEED))

        # Zero-sum demolition pulse (fires once when a car transitions 0 -> 1 in is_demoed)
        new_demo = ((s.is_demoed > 0.5) & (buf["prev_demo"] < 0.5)).to(torch.float32) * valid
        demo_diff = new_demo[:, half:].sum(dim=1, keepdim=True) - new_demo[:, :half].sum(dim=1, keepdim=True)
        demo = (self.w_demo * demo_diff) * sign

        # Reset- and post-demo-respawn-safe boost pickup
        alive_both = ((buf["prev_demo"] < 0.5) & (s.is_demoed < 0.5)).to(torch.float32) * valid
        boost = self.w_boost * (((s.boost - buf["prev_boost"]).clamp_min(0.0) * 0.01) * alive_both)

        # Update fixed-address GPU state in place
        buf["prev_phi"].copy_(phi_next)
        buf["prev_valid"].copy_((~is_goal).to(torch.float32))
        buf["prev_ball_pos"].copy_(s.ball_pos)
        buf["prev_ball_vel"].copy_(s.ball_vel)
        buf["prev_car_pos"].copy_(s.car_pos)
        buf["prev_demo"].copy_(s.is_demoed)
        buf["prev_boost"].copy_(s.boost)

        return {
            "goal": (self.w_goal * goal_diff) * sign,
            "pbrs": pbrs,
            "power_touch": power_touch,
            "vel_to_ball": vel_to_ball,
            "demo": demo,
            "boost": boost,
        }


# ------------------------------------------------------------------------------------------------ helpers
def parse_steps(text: str) -> int:
    """Parse human-friendly step counts like '500M', '1.5B', '250k', or '100_000_000'."""
    s = text.strip().replace("_", "").replace(",", "").lower()
    mult = 1
    for suffix, factor in (("b", 1_000_000_000), ("m", 1_000_000), ("k", 1_000)):
        if s.endswith(suffix):
            mult = factor
            s = s[:-1]
            break
    val = float(s) * mult
    if val <= 0:
        raise ValueError("step budget must be positive")
    return int(round(val))


def parse_hidden(text: str) -> tuple[int, ...]:
    dims = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    if not dims or any(d <= 0 for d in dims):
        raise ValueError(f"invalid --hidden layers: {text!r}")
    return dims


def cosine_decay(steps: int, start: float, end: float, decay_steps: int) -> float:
    """Cosine decay from start to end over decay_steps, clamping smoothly at end afterwards."""
    if decay_steps <= 0 or start == end:
        return start
    t = min(1.0, max(0.0, steps / decay_steps))
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * t))


def apply_schedules(
    ppo: PPO,
    rewards: list,
    lr_start: float,
    lr_end: float,
    lr_decay_steps: int,
) -> tuple[float, float]:
    """Update LR and reward approach-weight schedules from ppo.total_steps (resume-safe, CUDA-graph-safe)."""
    lr = cosine_decay(ppo.total_steps, lr_start, lr_end, lr_decay_steps)
    for g in ppo.opt.param_groups:
        g["lr"] = lr
    vel_w = getattr(rewards[0], "w_vel_end", 0.0) if rewards else 0.0
    for r in rewards:
        if hasattr(r, "set_step"):
            vel_w = r.set_step(ppo.total_steps)
    return lr, vel_w


def build_envs_for_mode(
    game_mode: str,
    meshes: str,
    n_sims: int,
    team_sizes: list[int],
    *,
    tick_skip: int = 8,
    timeout_seconds: float = 300.0,
    no_touch_seconds: float = 0.0,
    body: str = "octane",
    seed: int = 0,
    rank: int = 0,
    starts: Starts | None = None,
    gamma: float = 0.99,
    vel_decay_steps: int = 60_000_000,
) -> list[Env]:
    """Build training environments for ``game_mode``.

    ``soccar`` uses the exact v3.0.1 ``Env`` + ``StarterReward`` defaults; Extra Modes wire
    ``make_mode_preset(game_mode)`` (``ModeObs``, mode-specific reward, and ``RumbleAction`` for ``rumble``).
    """
    if game_mode == "soccar":
        return [
            Env(
                meshes,
                n_sims,
                team_size=m,
                tick_skip=tick_skip,
                timeout_seconds=timeout_seconds,
                no_touch_seconds=no_touch_seconds,
                body=body,
                seed=seed + 1000 * m + 100_003 * rank,
                starts=starts,
                reward_fn=StarterReward(gamma=gamma, vel_decay_steps=vel_decay_steps),
            )
            for m in team_sizes
        ]

    envs: list[Env] = []
    for m in team_sizes:
        mp = make_mode_preset(game_mode, max_team_size=max(3, m), tick_skip=tick_skip)
        envs.append(
            ModeEnv(
                meshes,
                n_sims,
                team_size=m,
                tick_skip=mp.tick_skip,
                timeout_seconds=timeout_seconds,
                no_touch_seconds=no_touch_seconds,
                body=body,
                seed=seed + 1000 * m + 100_003 * rank,
                starts=starts,
                obs_builder=mp.obs,
                action_parser=mp.action_parser,
                reward_fn=mp.reward,
                **mp.extra_kwargs,
            )
        )
    return envs


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meshes", required=True, help="folder with the dumped Soccar collision meshes (.cmf)")
    ap.add_argument("--mode", default="soccar",
                    choices=("soccar", "hoops", "dropshot", "snowday", "heatseeker", "rumble"),
                    help="game mode (default: soccar)")
    ap.add_argument("--preset", choices=tuple(PRESETS), default="balanced",
                    help="pre-tuned training profile (default: balanced)")
    ap.add_argument("--sims", default="auto", help="matches per mode and GPU, or 'auto' to pick the fastest")
    ap.add_argument("--modes", default=None, help="team sizes, e.g. 1, 1,2, or 1,2,3 (default: from preset)")
    ap.add_argument("--tick-skip", type=int, default=8, help="physics ticks per decision (default: 8)")
    ap.add_argument("--body", default="octane",
                    choices=("octane", "dominus", "plank", "breakout", "hybrid", "merc"),
                    help="car hitbox preset (default: octane)")
    ap.add_argument("--steps", default=None,
                    help="stop after this many total agent steps across all GPUs, e.g. 300M or 1B")
    ap.add_argument("--iterations", type=int, default=None,
                    help="maximum training iterations to run in this session (default: unlimited if --steps set)")
    ap.add_argument("--out", default="runs/starter", help="output folder for checkpoints and log.csv")
    ap.add_argument("--save-every", type=int, default=100, help="save a numbered checkpoint every N iterations")
    ap.add_argument("--resume", default=None, help="path to a checkpoint to continue from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tensorboard", action="store_true", help="also log for TensorBoard (pip install tensorboard)")

    # Optional overrides on top of --preset
    ov = ap.add_argument_group("preset overrides (optional)")
    ov.add_argument("--hidden", default=None, help="MLP layer widths, e.g. 512,512,512")
    ov.add_argument("--batch", type=int, default=None, help="agent steps per iteration and GPU")
    ov.add_argument("--minibatch", type=int, default=None, help="samples per gradient step and GPU")
    ov.add_argument("--epochs", type=int, default=None, help="PPO epochs per iteration")
    ov.add_argument("--lr", type=float, default=None, help="initial learning rate")
    ov.add_argument("--lr-end", type=float, default=None, help="final learning rate after cosine decay")
    ov.add_argument("--lr-decay-steps", default=None, help="agent steps for cosine LR decay, e.g. 200M")
    ov.add_argument("--gamma", type=float, default=None, help="discount factor")
    ov.add_argument("--ent-coef", type=float, default=None, help="entropy bonus coefficient")
    ov.add_argument("--no-touch", type=float, default=None, help="seconds without a touch before reset (0 = off)")
    ov.add_argument("--timeout", type=float, default=None, help="episode time limit in seconds")
    ov.add_argument("--old-opponents", type=float, default=None, help="share of matches vs older snapshots (0 = off)")
    ov.add_argument("--starts", default=None, help="start situations, e.g. air=0.1,shot=0.1 (or 'none' for kickoffs only)")
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.sims != "auto" and not args.sims.isdigit():
        ap.error("--sims must be a positive integer or 'auto'")
    if args.save_every < 1:
        ap.error("--save-every must be at least 1")

    preset = PRESETS[args.preset]
    default_modes_str = preset.modes if args.mode == "soccar" else str(MODE_DEFAULT_TEAM_SIZE[args.mode])
    modes_str = args.modes if args.modes is not None else default_modes_str
    try:
        modes = [int(m.strip()) for m in modes_str.split(",") if m.strip()]
        if not modes or any(m not in (1, 2, 3) for m in modes):
            raise ValueError("team sizes must be 1, 2, or 3")
    except ValueError as e:
        ap.error(f"invalid --modes {modes_str!r}: {e}")

    target_steps = None
    if args.steps is not None:
        try:
            target_steps = parse_steps(args.steps)
        except ValueError as e:
            ap.error(f"invalid --steps {args.steps!r}: {e}")
    max_iters = args.iterations if args.iterations is not None else (10_000_000 if target_steps else 1_000_000)

    lr_decay_steps = preset.lr_decay_steps
    if args.lr_decay_steps is not None:
        try:
            lr_decay_steps = parse_steps(args.lr_decay_steps)
        except ValueError as e:
            ap.error(f"invalid --lr-decay-steps {args.lr_decay_steps!r}: {e}")

    default_starts = preset.starts if args.mode == "soccar" else None
    starts_str = default_starts if args.starts is None else (None if args.starts.strip().lower() in ("", "none") else args.starts)
    try:
        starts = Starts.parse(starts_str) if starts_str else None
    except ValueError as e:
        ap.error(str(e))

    dist = init_distributed()
    torch.manual_seed(args.seed)

    # When resuming without an explicit --hidden, match the checkpoint's network width automatically.
    hidden = parse_hidden(args.hidden) if args.hidden is not None else preset.hidden
    if args.resume and args.hidden is None:
        ck_hidden = dist.broadcast_object(
            tuple(torch.load(args.resume, map_location="cpu", weights_only=True)["cfg"].get("hidden", hidden))
            if dist.is_main else None
        )
        if ck_hidden is not None:
            hidden = ck_hidden

    lr_start = preset.lr if args.lr is None else args.lr
    lr_end = args.lr_end if args.lr_end is not None else min(lr_start, preset.lr_end)
    # Use BF16 autocast only on Ampere+ (cc >= 8.0) with native BF16 Tensor Cores; FP32 is faster on Turing (sm_75).
    use_amp = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0)

    cfg = PPOConfig(
        batch_size=preset.batch_size if args.batch is None else args.batch,
        minibatch_size=preset.minibatch_size if args.minibatch is None else args.minibatch,
        epochs=preset.epochs if args.epochs is None else args.epochs,
        lr=lr_start,
        gamma=preset.gamma if args.gamma is None else args.gamma,
        gae_lambda=preset.gae_lambda,
        ent_coef=preset.ent_coef if args.ent_coef is None else args.ent_coef,
        hidden=hidden,
        bootstrap_time_limit=preset.bootstrap_time_limit,
        use_amp=use_amp,
    )
    no_touch = preset.no_touch_seconds if args.no_touch is None else args.no_touch
    timeout = preset.timeout_seconds if args.timeout is None else args.timeout
    old_opponents = preset.old_opponents if args.old_opponents is None else args.old_opponents

    def make_envs(n_sims: int) -> list[Env]:
        return build_envs_for_mode(
            args.mode,
            args.meshes,
            n_sims,
            modes,
            tick_skip=args.tick_skip,
            timeout_seconds=timeout,
            no_touch_seconds=no_touch,
            body=args.body,
            seed=args.seed,
            rank=dist.rank,
            starts=starts,
            gamma=cfg.gamma,
            vel_decay_steps=preset.vel_decay_steps,
        )

    if args.sims == "auto":
        report = (lambda n, sps: print(f"{n:6d} matches per mode: {sps:>9,.0f} steps/s", flush=True)) if dist.is_main else None
        sims = dist.broadcast_object(find_sims(make_envs, cfg, report=report) if dist.is_main else 0)
        torch.manual_seed(args.seed)
    else:
        sims = int(args.sims)

    envs = make_envs(sims)
    rewards = [e.reward_fn for e in envs]
    pool = (
        OpponentPool(
            old_opponents,
            save_every=preset.opponent_save_every,
            swap_every=preset.opponent_swap_every,
            size=preset.opponent_pool_size,
            seed=args.seed,
        )
        if old_opponents > 0
        else None
    )
    ppo = PPO(envs, cfg, dist=dist, opponents=pool)
    if args.resume:
        ppo.load(args.resume)

    lr, vel_w = apply_schedules(ppo, rewards, lr_start, lr_end, lr_decay_steps)

    if dist.is_main:
        log = TrainLog(args.out, ppo.iteration, args.tensorboard)
        params = sum(p.numel() for p in ppo.net.parameters())
        print(
            f"starter_bot ({args.preset}, mode={args.mode})  team_sizes {modes}  sims {sims}/mode  "
            f"{dist.world_size} GPU(s)  agents {sum(e.n_agents for e in envs):,}/GPU  horizon {ppo.horizon}  "
            f"hidden {cfg.hidden} ({params:,} params)",
            flush=True,
        )
        print(
            f"starts {starts_str or 'kickoff-only'}  old_opponents {old_opponents:.0%}  "
            f"gamma {cfg.gamma}  lr {lr:.2e}->{lr_end:.2e}  vel_w {vel_w:.3f}  out {args.out}",
            flush=True,
        )

    t_start = time.time()
    saved_ckpts = 0
    try:
        for _ in range(max_iters):
            if target_steps is not None and ppo.total_steps >= target_steps:
                break
            info = ppo.train_iteration()
            lr, vel_w = apply_schedules(ppo, rewards, lr_start, lr_end, lr_decay_steps)
            info["lr"] = lr
            info["vel_w"] = vel_w
            if dist.is_main:
                log.write(ppo.iteration, info)
                old = f"old {info['old_goals_for']}:{info['old_goals_against']}  " if pool else ""
                parts = " ".join(f"{k[13:]} {v:.0%}" for k, v in info.items() if k.startswith("reward_share/"))
                parts = f"[{parts}]  " if parts else ""
                print(
                    f"it {ppo.iteration:6d}  steps {info['steps']:>12,}  sps {info['sps']:>9,.0f}  "
                    f"lr {lr:.1e}  goals {info['goals']:5d}  touches {info['touches']:7.0f}  "
                    f"ent {info['entropy']:.3f}  vloss {info['value_loss']:.3f}  clip {info['clip_frac']:.3f}  {old}"
                    f"{parts}[{info['collect_s']:.2f}s+{info['update_s']:.2f}s]",
                    flush=True,
                )
            if ppo.iteration % args.save_every == 0:
                ppo.save(os.path.join(args.out, f"ckpt_{ppo.iteration}.pt"))
                saved_ckpts += 1
                if dist.is_main and saved_ckpts == 2:
                    print(
                        f"tip: 2+ checkpoints saved — check Elo progress anytime with:\n"
                        f"     python tools/evaluate.py --meshes {args.meshes} {args.out}",
                        flush=True,
                    )
    except KeyboardInterrupt:
        if dist.is_main:
            print("\ninterrupted — saving ckpt_final.pt ...", flush=True)
        if not dist.enabled:
            ppo.save(os.path.join(args.out, "ckpt_final.pt"))
        if dist.is_main:
            log.close()
        dist.close()
        return

    final_path = os.path.join(args.out, "ckpt_final.pt")
    ppo.save(final_path)
    if dist.is_main:
        log.close()
        print(
            f"done in {time.time() - t_start:.0f}s ({ppo.total_steps:,} steps, {final_path})\n"
            f"  evaluate: python tools/evaluate.py --meshes {args.meshes} {args.out}\n"
            f"  render:   python examples/render.py --meshes {args.meshes} --ckpt {final_path} --team {modes[-1]} --out match.webp\n"
            f"  rlbot:    python tools/export_rlbot.py {final_path} --out my_bot --name \"My Bot\"",
            flush=True,
        )
    dist.close()


if __name__ == "__main__":
    main()
