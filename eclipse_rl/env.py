"""Self-play environment on top of the simulator: observations, actions, rewards, episode handling.

Fully GPU-resident with zero per-step host synchronizations (no .any() / boolean-mask index_put syncs) and
vectorized observation/reward builders. Replace any part with your own ObsBuilder / ActionParser / RewardFn.
"""
from __future__ import annotations

import math

import torch

from .sim import PAD_POSITIONS, Sim, State, StateExt, fused_default_obs, fused_default_reward, has_fused_env
from .starts import Starts

BACK_WALL_Y = 5120.0
GOAL_HEIGHT = 642.775
CAR_MAX_SPEED = 2300.0
BALL_MAX_SPEED = 6000.0


# ------------------------------------------------------------------------------------------------ actions
class LookupTableAction:
    """The common 90-entry discrete action table (same layout as RLGym's LookupTableAction)."""

    def __init__(self, device="cuda"):
        actions = []
        for throttle in (-1, 0, 1):
            for steer in (-1, 0, 1):
                for boost in (0, 1):
                    for handbrake in (0, 1):
                        if boost == 1 and throttle != 1:
                            continue
                        actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
        for pitch in (-1, 0, 1):
            for yaw in (-1, 0, 1):
                for roll in (-1, 0, 1):
                    for jump in (0, 1):
                        for boost in (0, 1):
                            if jump == 1 and yaw != 0:
                                continue
                            if pitch == roll == jump == 0:
                                continue
                            handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                            actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
        self.table = torch.tensor(actions, dtype=torch.float32, device=device)

    @property
    def n(self) -> int:
        return self.table.shape[0]

    def __call__(self, idx: torch.Tensor) -> torch.Tensor:
        return self.table[idx]


# ------------------------------------------------------------------------------------------------ observations
def _pad_mirror_index() -> torch.Tensor:
    """Index of the pad at (-x, -y) for every pad (used to show orange the field from its own side)."""
    p = PAD_POSITIONS[:, :2]
    d = (p[:, None, :] + p[None, :, :]).abs().sum(-1)
    return d.argmin(1)


class DefaultObs:
    """Vectorized per-car observation, always seen from the car's own team side (orange is mirrored).

    [ball pos, vel, angvel] [previous action] [pads] [self] [teammates...] [opponents...]
    with car = pos, forward, up, vel, angvel, boost, on_ground, has_flip, is_demoed. Missing cars (smaller modes) are
    zero, so one network can play 1v1, 2v2 and 3v3.
    """

    POS = 1.0 / 2300.0
    VEL = 1.0 / 2300.0
    ANG = 1.0 / math.pi
    CAR = 19

    def __init__(self, max_team_size: int = 3, device="cuda"):
        self.max_team = max_team_size
        self.device = torch.device(device)
        self.mirror = _pad_mirror_index().to(self.device)
        self._mirror_i32 = self.mirror.to(torch.int32).contiguous()
        self._flip_car = torch.tensor(
            [-self.POS, -self.POS, self.POS,
             -1.0, -1.0, 1.0,
             -1.0, -1.0, 1.0,
             -self.VEL, -self.VEL, self.VEL,
             -self.ANG, -self.ANG, self.ANG,
             0.01, 1.0, 1.0, 1.0],
            device=self.device, dtype=torch.float32,
        )
        self._norm_car = torch.tensor(
            [self.POS, self.POS, self.POS,
             1.0, 1.0, 1.0,
             1.0, 1.0, 1.0,
             self.VEL, self.VEL, self.VEL,
             self.ANG, self.ANG, self.ANG,
             0.01, 1.0, 1.0, 1.0],
            device=self.device, dtype=torch.float32,
        )
        self._ball_norm = torch.tensor(
            [self.POS, self.POS, self.POS, self.VEL, self.VEL, self.VEL, self.ANG, self.ANG, self.ANG],
            device=self.device, dtype=torch.float32,
        )
        self._ball_flip = torch.tensor(
            [-self.POS, -self.POS, self.POS, -self.VEL, -self.VEL, self.VEL, -self.ANG, -self.ANG, self.ANG],
            device=self.device, dtype=torch.float32,
        )
        self._order_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def size(self, n_actions_dims: int = 8) -> int:
        return 9 + n_actions_dims + 34 + self.CAR * (2 * self.max_team)

    def unused_inputs(self, n_cars: int, n_blue: int | None = None) -> list[int]:
        """Inputs that are always zero with n_cars cars (and optional n_blue blue cars) in a match."""
        empty = (self._get_order(n_cars, n_blue)[0] == 2 * n_cars).all(0).nonzero().flatten().tolist()
        first = self.size() - self.CAR * 2 * self.max_team
        return [first + self.CAR * slot + i for slot in empty for i in range(self.CAR)]

    def _get_order(self, C: int, n_blue: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute [C, 2 * max_team] gather index into [2*C + 1] (0..C-1 blue view, C..2C-1 orange view, 2C zero)."""
        nb = C // 2 if n_blue is None else int(n_blue)
        key = (C, nb)
        if key not in self._order_cache:
            if nb > self.max_team or (C - nb) > self.max_team:
                raise ValueError(f"team sizes ({nb}v{C - nb}) exceed max_team_size={self.max_team}")
            zero_slot = 2 * C
            rows = []
            team_idx = []
            for a in range(C):
                is_orange = a >= nb
                team_idx.append(1 if is_orange else 0)
                base = C if is_orange else 0
                mates = [base + c for c in range(C) if c != a and (c >= nb) == is_orange]
                opps = [base + c for c in range(C) if (c >= nb) != is_orange]
                row = [base + a] + mates + [zero_slot] * (self.max_team - 1 - len(mates))
                row += opps + [zero_slot] * (self.max_team - len(opps))
                rows.append(row)
            idx = torch.tensor(rows, dtype=torch.long, device=self.device)  # [C, 2*max_team]
            t_idx = torch.tensor(team_idx, dtype=torch.long, device=self.device)  # [C]: 0=blue, 1=orange
            self._order_cache[key] = (idx, t_idx, idx.to(torch.int32).contiguous())
        return self._order_cache[key]

    def __call__(self, s: State, prev_action: torch.Tensor, n_blue: int | None = None) -> torch.Tensor:
        """Returns [N * C, obs] (agent a = sim * C + car) in fully vectorized GPU ops."""
        N, C = s.boost.shape
        nb = getattr(self, "_n_blue", None) if n_blue is None else n_blue
        gather_idx, team_idx, gather_i32 = self._get_order(C, nb)  # [C, S], [C], [C, S]

        if type(self) is DefaultObs and prev_action.is_cuda and has_fused_env():
            raw = getattr(s, "_raw", None)
            if (raw is not None and raw.is_cuda and raw.is_contiguous() and raw.dtype == torch.float32
                    and raw.shape == (N, 9 + C * 22 + 34)):
                out = torch.empty(N * C, self.size(), dtype=torch.float32, device=raw.device)
                nb_int = C // 2 if nb is None else int(nb)
                fused_default_obs(raw, prev_action.contiguous(), self._mirror_i32, gather_i32,
                                  N, C, nb_int, self.max_team, out)
                return out

        # Ball [N, 9] -> [N, 2, 9] -> index_select(1, team_idx) -> [N, C, 9]
        raw_ball = torch.cat((s.ball_pos, s.ball_vel, s.ball_ang), dim=-1)  # [N, 9]
        ball = torch.stack((raw_ball * self._ball_norm, raw_ball * self._ball_flip), dim=1).index_select(1, team_idx)

        # Pads [N, 34] -> [N, 2, 34] -> index_select(1, team_idx) -> [N, C, 34]
        pads = torch.stack((s.pads, s.pads.index_select(1, self.mirror)), dim=1).index_select(1, team_idx)

        # Cars [N, C, 19] -> build [N, 2*C + 1, 19] (blue view, orange view, zero padding slot) once!
        raw_cars = torch.cat((
            s.car_pos, s.car_forward, s.car_up, s.car_vel, s.car_ang,
            s.boost.unsqueeze(-1), s.on_ground.unsqueeze(-1),
            s.has_flip.unsqueeze(-1), s.is_demoed.unsqueeze(-1),
        ), dim=-1)  # [N, C, 19]
        zeros = raw_cars.new_zeros((N, 1, self.CAR))
        pool = torch.cat((raw_cars * self._norm_car, raw_cars * self._flip_car, zeros), dim=1)  # [N, 2*C + 1, 19]
        per_agent = pool.index_select(1, gather_idx.reshape(-1)).view(N, C, -1)  # [N, C, 2*max_team*19]

        return torch.cat((ball, prev_action, pads, per_agent), dim=-1).reshape(N * C, -1)


class ExtObs(DefaultObs):
    """Extended observation using StateExt: continuous boost pad cooldowns plus per-car jump/flip/handbrake timers.

    Layout matches DefaultObs for ball(9), prev_action(8), pads(34, continuous 1 - cooldown/10 in [0, 1]), and per-car
    features (CAR=26): the 19 DefaultObs car features followed by has_jumped, is_jumping, is_flipping,
    air_time_since_jump / 1.5, jump_time / 0.2, flip_time / 0.65, handbrake_val.
    """

    CAR = 26
    uses_ext_state = True
    recordable = True

    def __init__(self, max_team_size: int = 3, device="cuda"):
        super().__init__(max_team_size=max_team_size, device=device)
        ext_norm = torch.tensor([1.0, 1.0, 1.0, 1.0 / 1.5, 1.0 / 0.2, 1.0 / 0.65, 1.0],
                                device=self.device, dtype=torch.float32)
        self._norm_car = torch.cat((self._norm_car, ext_norm))
        self._flip_car = torch.cat((self._flip_car, ext_norm))

    def unused_inputs(self, n_cars: int, n_blue: int | None = None) -> list[int]:
        return super().unused_inputs(n_cars, n_blue)

    def __call__(self, s: StateExt, prev_action: torch.Tensor, n_blue: int | None = None) -> torch.Tensor:
        N, C = s.boost.shape
        nb = getattr(self, "_n_blue", None) if n_blue is None else n_blue
        gather_idx, team_idx, _ = self._get_order(C, nb)

        raw_ball = torch.cat((s.ball_pos, s.ball_vel, s.ball_ang), dim=-1)
        ball = torch.stack((raw_ball * self._ball_norm, raw_ball * self._ball_flip), dim=1).index_select(1, team_idx)

        # Continuous pad availability: 1.0 = available, 0.0 = 10s cooldown
        pads_b = (1.0 - s.pad_cooldowns * 0.1).clamp_(0.0, 1.0)
        pads = torch.stack((pads_b, pads_b.index_select(1, self.mirror)), dim=1).index_select(1, team_idx)

        raw_cars = torch.cat((
            s.car_pos, s.car_forward, s.car_up, s.car_vel, s.car_ang,
            s.boost.unsqueeze(-1), s.on_ground.unsqueeze(-1),
            s.has_flip.unsqueeze(-1), s.is_demoed.unsqueeze(-1),
            s.has_jumped.unsqueeze(-1), s.is_jumping.unsqueeze(-1), s.is_flipping.unsqueeze(-1),
            s.air_time_since_jump.unsqueeze(-1), s.jump_time.unsqueeze(-1),
            s.flip_time.unsqueeze(-1), s.handbrake_val.unsqueeze(-1),
        ), dim=-1)  # [N, C, 26]
        zeros = raw_cars.new_zeros((N, 1, self.CAR))
        pool = torch.cat((raw_cars * self._norm_car, raw_cars * self._flip_car, zeros), dim=1)
        per_agent = pool.index_select(1, gather_idx.reshape(-1)).view(N, C, -1)

        return torch.cat((ball, prev_action, pads, per_agent), dim=-1).reshape(N * C, -1)


# ------------------------------------------------------------------------------------------------ rewards
class DefaultReward:
    """Fast vectorized shaping: goals, touches, moving to the ball, ball moving to the opponent goal."""

    def __init__(self, w_goal=10.0, w_touch=1.0, w_vel_to_ball=0.2, w_ball_to_goal=0.5, w_face_ball=0.0):
        self.w_goal, self.w_touch = w_goal, w_touch
        self.w_vel_to_ball, self.w_ball_to_goal, self.w_face_ball = w_vel_to_ball, w_ball_to_goal, w_face_ball
        self._sign_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _sign(self, C: int, device: torch.device, n_blue: int | None = None) -> torch.Tensor:
        nb = C // 2 if n_blue is None else int(n_blue)
        key = (C, nb, device)
        if key not in self._sign_cache:
            self._sign_cache[key] = torch.tensor([1.0] * nb + [-1.0] * (C - nb), device=device, dtype=torch.float32)
        return self._sign_cache[key]

    def __call__(self, s: State, goal: torch.Tensor) -> torch.Tensor:
        """Returns [N, C]."""
        return sum_terms(self.terms(s, goal))

    def terms(self, s: State, goal: torch.Tensor) -> dict[str, torch.Tensor]:
        """The weighted parts of the reward, each [N, C]."""
        C = s.boost.shape[1]
        sign = self._sign(C, s.boost.device, getattr(self, "_n_blue", None))[None, :]  # [1, C]: +1 blue, -1 orange

        # Goal reward: +w_goal for scoring team, -w_goal for conceded
        goal_diff = (goal == 1).to(torch.float32) - (goal == 2).to(torch.float32)  # [N]: +1 blue, -1 orange
        out = {"goal": (self.w_goal * goal_diff[:, None]) * sign}
        if self.w_touch:
            out["touch"] = self.w_touch * s.touched

        if self.w_vel_to_ball or self.w_face_ball:
            to_ball = s.ball_pos[:, None, :] - s.car_pos
            inv_dist = torch.rsqrt((to_ball * to_ball).sum(dim=-1).clamp_min(1.0))  # [N, C]
            if self.w_vel_to_ball:
                out["vel_to_ball"] = (self.w_vel_to_ball / CAR_MAX_SPEED) * ((s.car_vel * to_ball).sum(dim=-1) * inv_dist)
            if self.w_face_ball:
                out["face_ball"] = self.w_face_ball * ((s.car_forward * to_ball).sum(dim=-1) * inv_dist)

        if self.w_ball_to_goal:
            bp = s.ball_pos
            bv = s.ball_vel
            dx = -bp[:, 0:1]                                      # [N, 1]
            dy = BACK_WALL_Y * sign - bp[:, 1:2]                  # [N, C]
            dz = (GOAL_HEIGHT * 0.5) - bp[:, 2:3]                 # [N, 1]
            inv_gn = torch.rsqrt((dx * dx + dy * dy + dz * dz).clamp_min(1.0))
            dot_bg = bv[:, 0:1] * dx + bv[:, 1:2] * dy + bv[:, 2:3] * dz
            out["ball_to_goal"] = (self.w_ball_to_goal / BALL_MAX_SPEED) * (dot_bg * inv_gn)
        return out


def sum_terms(terms: dict[str, torch.Tensor]) -> torch.Tensor:
    total = None
    for x in terms.values():
        total = x if total is None else total + x
    return total


# ------------------------------------------------------------------------------------------------ environment
class Env:
    """Self-play: every car is an agent. Agent a = sim * n_cars + car.

    An episode ends with a goal (terminal), after `timeout_seconds`, or after `no_touch_seconds` without a ball touch
    (both truncated; no_touch_seconds=0 turns that off). Rewards see the state in which the step ended, observations the
    state to act on next. Runs completely asynchronously on the GPU with zero host synchronizations per step.

    A reward function returns [n_sims, n_cars], or a dict of named parts of that shape: the reward is their sum and the
    learner reports each part. starts: situations other than kickoffs to begin with, see Starts.
    """

    MAX_TERMS = 32

    def __init__(self, mesh_dir: str, n_sims: int, team_size: int = 1, tick_skip: int = 8, seed: int = 0,
                 timeout_seconds: float = 300.0, obs_builder=None, action_parser=None, reward_fn=None,
                 device="cuda", body: int | str = "octane", no_touch_seconds: float = 0.0,
                 starts: Starts | None = None, n_cars: int | None = None, n_blue: int | None = None,
                 latency: int = 0, mode: str = "soccar", mutators=None,
                 arena_path: str | None = None, match_length_s: float = 0.0):
        total_cars = (2 * team_size) if n_cars is None else int(n_cars)
        blue_cars = (total_cars // 2) if n_blue is None else int(n_blue)
        sim_kwargs = {"body": body}
        if n_blue is not None or n_cars is not None:
            sim_kwargs["n_blue"] = blue_cars
        if mode != "soccar" or mutators is not None:
            sim_kwargs["mode"] = mode
            if mutators is not None:
                sim_kwargs["mutators"] = mutators
        if arena_path is not None:
            sim_kwargs["arena_path"] = arena_path
        if match_length_s != 0.0:
            sim_kwargs["match_length_s"] = match_length_s
        self.sim = Sim(mesh_dir, n_sims, total_cars, tick_skip, seed, device, **sim_kwargs)
        self.mode = mode
        self.arena_path = arena_path
        self.match_length_s = float(match_length_s)
        self.device = self.sim.device
        self.n_sims, self.n_cars, self.n_blue = n_sims, total_cars, blue_cars
        self.n_agents = n_sims * self.n_cars
        self.latency = int(latency)
        if not 0 <= self.latency <= tick_skip:
            raise ValueError(f"latency must be in 0..{tick_skip}, got {self.latency}")
        self.actions = action_parser or LookupTableAction(self.device)
        max_team = max(3, blue_cars, total_cars - blue_cars)
        self.obs_builder = obs_builder or DefaultObs(max_team_size=max_team, device=self.device)
        if isinstance(self.obs_builder, DefaultObs):
            self.obs_builder._n_blue = blue_cars
        elif hasattr(self.obs_builder, "base_obs"):
            self.obs_builder._n_blue = blue_cars
            if isinstance(self.obs_builder.base_obs, DefaultObs):
                self.obs_builder.base_obs._n_blue = blue_cars
        self.uses_ext_state = bool(getattr(self.obs_builder, "uses_ext_state", False))
        self.reward_fn = reward_fn or DefaultReward()
        if isinstance(self.reward_fn, DefaultReward):
            self.reward_fn._n_blue = blue_cars
        self.max_ticks = int(timeout_seconds * 120)
        self.no_touch_ticks = int(no_touch_seconds * 120)
        self.prev_action = torch.zeros(n_sims, self.n_cars, 8, device=self.device)
        self.elapsed = 0                    # physics ticks since reset()
        # Per part of the reward: sum and sum of absolute values over all agents, since the learner last set it to zero
        self.term_names: tuple[str, ...] = ()
        self.term_sums = torch.zeros(2, self.MAX_TERMS, dtype=torch.float64, device=self.device)
        self._rew_block_sums = (
            torch.empty((self.n_agents + 255) // 256, 2, 5, dtype=torch.float64, device=self.device)
            if self.device.type == "cuda" else None)
        self._rew_slot_cache: dict[tuple[int, ...], torch.Tensor] = {}
        self.starts = starts
        self.start_states = starts.build(self.n_cars, self.device) if starts and starts.share > 0 else None

    @property
    def obs_size(self) -> int:
        return self.obs_builder.size()

    @property
    def unused_inputs(self) -> list[int]:
        """Inputs that are always zero in this env. The learner leaves them out, which saves time but changes nothing.

        An own observation class can define unused_inputs(n_cars), too. Inheriting it from DefaultObs is not enough,
        because the class may put something else there.
        """
        if "unused_inputs" not in vars(type(self.obs_builder)):
            return []
        if isinstance(self.obs_builder, DefaultObs) or hasattr(self.obs_builder, "base_obs"):
            return self.obs_builder.unused_inputs(self.n_cars, self.n_blue)
        return self.obs_builder.unused_inputs(self.n_cars)

    @property
    def time_remaining(self) -> torch.Tensor | None:
        return self.sim.time_remaining

    @property
    def match_ended(self) -> torch.Tensor | None:
        return self.sim.match_ended

    @property
    def can_truncate(self) -> bool:
        """False as long as no match can have reached a time limit yet (known without asking the GPU)."""
        return self._can_truncate(self.elapsed)

    def _can_truncate(self, elapsed: int) -> bool:
        limits = [t for t in (self.max_ticks, self.no_touch_ticks) if t > 0]
        return bool(limits) and elapsed >= min(limits)

    def record_key(self):
        """For the learner: None if step() must run as Python code every time. Otherwise step() may be recorded as a CUDA
        graph, and the result contains everything a recording depends on.

        Own observation, action and reward classes take part if they set `recordable = True`. That promises that they
        only compute with tensors: no .item(), no random numbers from Python, no counters. Numbers stored directly in the
        object may change; a new recording is made then.
        """
        parts = (self.obs_builder, self.actions, self.reward_fn)
        if not all(type(p) in (DefaultObs, ExtObs, LookupTableAction, DefaultReward) or getattr(p, "recordable", False) for p in parts):
            return None
        numbers = tuple((k, v) for p in parts for k, v in getattr(p, "__dict__", {}).items() if isinstance(v, (bool, int, float)))
        can_truncate = self._can_truncate(self.elapsed + self.sim.tick_skip)       # after the step
        return numbers, self.max_ticks, self.no_touch_ticks, self.sim.body_id, self.latency, self.n_blue, can_truncate, id(self.start_states)

    def _place_starts(self, begins: torch.Tensor):
        """Replaces the kickoff by a start situation in a random share of the matches where `begins` is True."""
        mask = begins & (torch.rand(self.n_sims, device=self.device) < self.starts.share)
        pick = torch.randint(len(self.start_states), (self.n_sims,), device=self.device)
        self.sim.set_state(self.start_states.index_select(0, pick), mask)

    def _reward(self, goal: torch.Tensor) -> torch.Tensor:
        if type(self.reward_fn) is DefaultReward and self.device.type == "cuda" and has_fused_env():
            rf = self.reward_fn
            rew = torch.empty(self.n_sims, self.n_cars, device=self.device)
            fused_default_reward(self.sim.final_state, goal, self.n_sims, self.n_cars, self.n_blue,
                                 rf.w_goal, rf.w_touch, rf.w_vel_to_ball, rf.w_ball_to_goal, rf.w_face_ball,
                                 rew, self._rew_block_sums)
            names = ["goal"]
            slots = [0]
            if rf.w_touch:
                names.append("touch"); slots.append(1)
            if rf.w_vel_to_ball:
                names.append("vel_to_ball"); slots.append(2)
            if rf.w_face_ball:
                names.append("face_ball"); slots.append(3)
            if rf.w_ball_to_goal:
                names.append("ball_to_goal"); slots.append(4)
            self.term_names = tuple(names)
            key = tuple(slots)
            slot_idx = self._rew_slot_cache.get(key)
            if slot_idx is None:
                slot_idx = torch.tensor(key, dtype=torch.long, device=self.device)
                self._rew_slot_cache[key] = slot_idx
            self.term_sums[:, :len(slots)] += self._rew_block_sums.sum(0).index_select(1, slot_idx)
            return rew
        fn = self.reward_fn.terms if type(self.reward_fn) is DefaultReward else self.reward_fn
        r = fn(self.sim.final_view(), goal)
        if not isinstance(r, dict):
            self.term_names = ()
            return r
        if not 0 < len(r) <= self.MAX_TERMS:
            raise ValueError(f"a reward needs 1 to {self.MAX_TERMS} parts, got {len(r)}")
        self.term_names = tuple(r)
        parts = torch.stack(tuple(r.values()))                                  # [K, N, C]
        self.term_sums[0, :len(r)] += parts.sum((1, 2), dtype=torch.float64)
        self.term_sums[1, :len(r)] += parts.abs().sum((1, 2), dtype=torch.float64)
        return sum_terms(r)

    def reset(self) -> torch.Tensor:
        s = self.sim.reset()
        if self.start_states is not None:
            self._place_starts(torch.ones(self.n_sims, dtype=torch.bool, device=self.device))
        self.prev_action.zero_()
        self.elapsed = 0
        obs_state = self.sim.export_ext() if self.uses_ext_state else s
        return self.obs_builder(obs_state, self.prev_action)

    def step(self, action_idx: torch.Tensor):
        """action_idx: [n_agents] long. Returns obs [A, obs], reward [A], terminal [A], truncated [A], goal [N]."""
        ctl_raw = self.actions(action_idx)
        ctl_dim = int(ctl_raw.shape[-1])
        ctl = ctl_raw.view(self.n_sims, self.n_cars, ctl_dim)
        if self.latency > 0:
            if ctl_dim == 9 and getattr(self.sim, "_use_item", None) is not None:
                self.sim._use_item.copy_((ctl[..., 8] > 0.5).to(torch.uint8))
            goal, done = self.sim.transition_latency(
                self.prev_action, ctl[..., :8], self.latency, self.max_ticks, self.no_touch_ticks
            )
        else:
            goal, done = self.sim.transition(ctl, self.max_ticks, self.no_touch_ticks)
        self.elapsed += self.sim.tick_skip
        reward = self._reward(goal)
        # masked_fill_ instead of boolean indexing, which would make the CPU wait for the GPU.
        self.prev_action.copy_(ctl[..., :8]).masked_fill_((done > 0)[:, None, None], 0.0)
        if self.start_states is not None:
            self._place_starts(done > 0)
        obs_state = self.sim.export_ext() if self.uses_ext_state else self.sim.view()
        obs = self.obs_builder(obs_state, self.prev_action)
        term_a = (done == 1)[:, None].expand(self.n_sims, self.n_cars).reshape(-1)
        trunc_a = (done == 2)[:, None].expand(self.n_sims, self.n_cars).reshape(-1)
        return obs, reward.reshape(-1), term_a, trunc_a, goal

    def final_obs(self, sims: torch.Tensor) -> torch.Tensor:
        """Observations [K * n_cars, obs] of the matches `sims` [K] at the end of the last step, before any reset."""
        s_std = State.from_tensor(self.sim.final_state.index_select(0, sims), self.n_cars)
        if self.uses_ext_state:
            k = len(sims)
            c = self.n_cars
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
                last_jump=z_car, pad_cooldowns=(1.0 - s_std.pads) * 10.0)
        else:
            s = s_std
        for attr in (
            "tiles", "ball_charge", "target_team",
            "powerup", "powerup_timer", "powerup_active",
            "time_remaining", "blue_score", "orange_score",
            "is_overtime", "match_ended",
        ):
            t = getattr(self.sim, attr, None)
            if t is not None:
                setattr(s, attr, t.index_select(0, sims))
        return self.obs_builder(s, self.sim.controls.index_select(0, sims))
