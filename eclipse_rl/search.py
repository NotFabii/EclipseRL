"""GPU-native batched lookahead / MCTS-style action planner operating directly on EclipseRL Sim.

Broadcasts one or more live game states across parallel GPU simulator instances via ``sim.set_state``,
evaluates top-K candidate root actions over multi-step policy rollouts with bootstrapped critic leaf
values, and returns improved action probabilities, completed Q-values, and best actions.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .env import DefaultObs, DefaultReward, LookupTableAction, sum_terms
from .sim import Sim, State, StateExt, fused_default_reward, has_fused_env


@dataclass
class SearchResult:
    """Output of a batched GPU lookahead search."""

    action: torch.Tensor
    action_probs: torch.Tensor
    q_values: torch.Tensor
    root_value: torch.Tensor
    elapsed_ms: float
    candidate_actions: torch.Tensor | None = None
    candidate_q_values: torch.Tensor | None = None


def _eval_policy_value(
    model: Any,
    obs: torch.Tensor,
    n_actions: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a policy+value model or callable on ``obs`` [N, obs_dim].

    Returns ``(logits [N, n_actions], value [N])`` in float32.
    """
    if hasattr(model, "logits_and_value"):
        logits, val = model.logits_and_value(obs)
    elif callable(model):
        out = model(obs)
        if isinstance(out, (tuple, list)):
            if len(out) < 2:
                logits, val = out[0], None
            else:
                logits, val = out[0], out[1]
        else:
            logits, val = out, None
    elif hasattr(model, "act"):
        act_out = model.act(obs)
        act = act_out[0] if isinstance(act_out, (tuple, list)) else act_out
        logits = torch.full((obs.shape[0], n_actions), -10.0, dtype=torch.float32, device=obs.device)
        logits.scatter_(1, act.to(device=obs.device, dtype=torch.long).unsqueeze(-1), 0.0)
        val = None
    else:
        raise TypeError(f"Unsupported policy/value model type: {type(model).__name__}")

    logits = logits.to(device=obs.device, dtype=torch.float32)
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
    if val is None:
        val = torch.zeros(logits.shape[0], dtype=torch.float32, device=obs.device)
    else:
        val = val.to(device=obs.device, dtype=torch.float32).reshape(logits.shape[0])
    return logits, val


def _eval_value_only(
    model: Any,
    obs: torch.Tensor,
    n_actions: int,
) -> torch.Tensor:
    """Evaluate only the critic value on ``obs`` [N, obs_dim], returning float32 [N]."""
    if hasattr(model, "value") and callable(model.value):
        val = model.value(obs)
        return val.to(device=obs.device, dtype=torch.float32).reshape(obs.shape[0])
    if hasattr(model, "logits_and_value"):
        _, val = model.logits_and_value(obs, policy=False, critic=True)
        return val.to(device=obs.device, dtype=torch.float32).reshape(obs.shape[0])
    _, val = _eval_policy_value(model, obs, n_actions)
    return val


def _sample_actions(
    model: Any,
    obs: torch.Tensor,
    n_actions: int,
    deterministic: bool,
) -> torch.Tensor:
    """Select discrete action indices [N] (long) for any policy model or callable."""
    if hasattr(model, "act"):
        try:
            out = model.act(obs, deterministic=deterministic)
        except TypeError:
            out = model.act(obs)
        act = out[0] if isinstance(out, (tuple, list)) else out
        return act.to(device=obs.device, dtype=torch.long).reshape(obs.shape[0])

    if hasattr(model, "logits_and_value"):
        logits, _ = model.logits_and_value(obs, policy=True, critic=False)
    elif callable(model):
        out = model(obs)
        first = out[0] if isinstance(out, (tuple, list)) else out
        if first.ndim == 1 and first.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            return first.to(device=obs.device, dtype=torch.long)
        logits = first
    else:
        raise TypeError(f"Unsupported policy model type: {type(model).__name__}")

    logits = logits.to(device=obs.device, dtype=torch.float32)
    if deterministic:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1).squeeze(-1)


class BatchedLookaheadSearch:
    """GPU-native batched lookahead planner using parallel EclipseRL ``Sim`` rollouts.

    Given one or more live states ``[B, state_dim]`` (standard or extended state), selects top-K
    candidate root actions from the policy prior (or Gumbel-top-K), broadcasts each root state
    across ``K * n_rollouts`` parallel GPU sims via ``sim.set_state``, steps candidate actions on
    step 0, rolls out ``depth`` steps with policy + opponent/teammate policies, accumulates
    discounted rewards plus bootstrapped critic values ``gamma**depth * V(s_D)``, and returns
    improved action probabilities and best actions.

    When operating on an externally supplied ``Sim``, the simulator's full internal physics state
    (via ``export_ext`` / ``set_state_ext``) and buffers are saved and restored cleanly.
    """

    def __init__(
        self,
        sim: Sim | None = None,
        model: Any = None,
        obs_builder: Any = None,
        action_parser: Any = None,
        reward_fn: Any = None,
        *,
        mesh_dir: str | None = None,
        n_cars: int = 2,
        n_blue: int | None = None,
        tick_skip: int = 8,
        n_sims: int | None = None,
        seed: int = 0,
        body: int | str = "octane",
        top_k: int = 16,
        depth: int = 4,
        n_rollouts: int = 1,
        gamma: float = 0.99,
        prior_weight: float = 1.0,
        q_scale: float = 4.0,
        c_puct: float = 1.5,
        temperature: float = 1.0,
        selection: str = "top_k",
        scoring: str = "gumbel",
        rollout_deterministic: bool = True,
        opponent_model: Any = None,
        teammate_model: Any = None,
        preserve_sim_state: bool | None = None,
        use_amp: bool = False,
        device: str | torch.device | None = None,
    ):
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        if n_rollouts < 1:
            raise ValueError(f"n_rollouts must be >= 1, got {n_rollouts}")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        if selection not in ("top_k", "gumbel_top_k"):
            raise ValueError(f"selection must be 'top_k' or 'gumbel_top_k', got {selection!r}")
        if scoring not in ("gumbel", "puct"):
            raise ValueError(f"scoring must be 'gumbel' or 'puct', got {scoring!r}")

        self._owns_sim = False
        if sim is not None:
            self.sim: Sim | None = sim
            self.device = sim.device
            self.n_cars = sim.n_cars
            self.n_blue = sim.n_blue
        elif mesh_dir is not None:
            dev = torch.device(device or "cuda")
            alloc_sims = int(n_sims) if n_sims is not None else max(1, top_k * n_rollouts)
            if n_blue is not None:
                self.sim = Sim(mesh_dir, alloc_sims, n_cars=n_cars, tick_skip=tick_skip,
                               seed=seed, device=dev, body=body, n_blue=n_blue)
            else:
                self.sim = Sim(mesh_dir, alloc_sims, n_cars=n_cars, tick_skip=tick_skip,
                               seed=seed, device=dev, body=body)
            self._owns_sim = True
            self.device = self.sim.device
            self.n_cars = self.sim.n_cars
            self.n_blue = self.sim.n_blue
        else:
            self.sim = None
            self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            self.n_cars = int(n_cars)
            self.n_blue = self.n_cars // 2 if n_blue is None else int(n_blue)

        self.model = model
        self.opponent_model = opponent_model
        self.teammate_model = teammate_model

        self.action_parser = action_parser or LookupTableAction(device=self.device)
        max_team = max(3, self.n_blue, self.n_cars - self.n_blue)
        self.obs_builder = obs_builder or DefaultObs(max_team_size=max_team, device=self.device)
        if isinstance(self.obs_builder, DefaultObs):
            self.obs_builder._n_blue = self.n_blue
        self.uses_ext_state = bool(getattr(self.obs_builder, "uses_ext_state", False))

        self.reward_fn = reward_fn or DefaultReward()
        if isinstance(self.reward_fn, DefaultReward):
            self.reward_fn._n_blue = self.n_blue

        self.top_k = int(top_k)
        self.depth = int(depth)
        self.n_rollouts = int(n_rollouts)
        self.gamma = float(gamma)
        self.prior_weight = float(prior_weight)
        self.q_scale = float(q_scale)
        self.c_puct = float(c_puct)
        self.temperature = float(temperature)
        self.selection = selection
        self.scoring = scoring
        self.rollout_deterministic = bool(rollout_deterministic)
        self.preserve_sim_state = (not self._owns_sim) if preserve_sim_state is None else bool(preserve_sim_state)
        self.use_amp = bool(use_amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported())

        # Reusable GPU scratch buffers keyed by (n_sims, n_cars)
        self._buf_key: tuple[int, int] | None = None
        self._buf_prev_act: torch.Tensor | None = None
        self._buf_actions: torch.Tensor | None = None
        self._buf_states: torch.Tensor | None = None
        self._buf_ext_states: torch.Tensor | None = None
        self._buf_rew: torch.Tensor | None = None
        self._buf_rew_blocks: torch.Tensor | None = None
        self._idx_cache: dict[tuple[tuple[int, ...], torch.device], torch.Tensor] = {}

    @property
    def n_actions(self) -> int:
        return int(self.action_parser.n)

    def _ensure_buffers(self, work_sim: Sim) -> None:
        key = (work_sim.n_sims, work_sim.n_cars)
        if self._buf_key != key:
            dev = work_sim.device
            self._buf_prev_act = torch.zeros(work_sim.n_sims, work_sim.n_cars, 8, dtype=torch.float32, device=dev)
            self._buf_actions = torch.zeros(work_sim.n_sims, work_sim.n_cars, dtype=torch.long, device=dev)
            self._buf_states = torch.empty(work_sim.n_sims, work_sim.width, dtype=torch.float32, device=dev)
            self._buf_ext_states = torch.empty(work_sim.n_sims, work_sim.ext_width, dtype=torch.float32, device=dev)
            self._buf_rew = torch.empty(work_sim.n_sims, work_sim.n_cars, dtype=torch.float32, device=dev)
            n_agents = work_sim.n_sims * work_sim.n_cars
            self._buf_rew_blocks = torch.empty((n_agents + 255) // 256, 2, 5, dtype=torch.float64, device=dev)
            self._buf_key = key

    def _cached_idx(self, cols: list[int], device: torch.device) -> torch.Tensor:
        key = (tuple(cols), device)
        t = self._idx_cache.get(key)
        if t is None:
            t = torch.tensor(cols, dtype=torch.long, device=device)
            self._idx_cache[key] = t
        return t

    def _compute_reward(self, work_sim: Sim, goal: torch.Tensor) -> torch.Tensor:
        if type(self.reward_fn) is DefaultReward and work_sim.device.type == "cuda" and has_fused_env():
            rf = self.reward_fn
            fused_default_reward(
                work_sim.final_state, goal, work_sim.n_sims, work_sim.n_cars, work_sim.n_blue,
                rf.w_goal, rf.w_touch, rf.w_vel_to_ball, rf.w_ball_to_goal, rf.w_face_ball,
                self._buf_rew, self._buf_rew_blocks,
            )
            return self._buf_rew
        r = self.reward_fn(work_sim.final_view(), goal)
        if isinstance(r, dict):
            r = sum_terms(r)
        return r

    def _build_obs(self, state_view: State, prev_action: torch.Tensor, n_blue: int) -> torch.Tensor:
        if isinstance(self.obs_builder, DefaultObs):
            return self.obs_builder(state_view, prev_action, n_blue=n_blue)
        return self.obs_builder(state_view, prev_action)

    def _fill_car_actions(
        self,
        obs_by_car: torch.Tensor,
        agent_idx: int,
        n_blue: int,
        model: Any,
        teammate_model: Any,
        opponent_model: Any,
        deterministic: bool,
        out_actions: torch.Tensor,
        skip_agent: bool = False,
    ) -> None:
        """Fill ``out_actions`` [M, C] using the appropriate model(s) with minimal forward passes."""
        M, C, obs_dim = obs_by_car.shape
        agent_is_orange = agent_idx >= n_blue
        same_tm = teammate_model is model
        same_opp = opponent_model is model

        if same_tm and same_opp:
            if skip_agent:
                other_idx = [c for c in range(C) if c != agent_idx]
                if other_idx:
                    idx_t = self._cached_idx(other_idx, obs_by_car.device)
                    obs_other = obs_by_car.index_select(1, idx_t).reshape(M * len(other_idx), obs_dim)
                    act_other = _sample_actions(model, obs_other, self.n_actions, deterministic)
                    out_actions.index_copy_(1, idx_t, act_other.view(M, len(other_idx)))
            else:
                act_all = _sample_actions(model, obs_by_car.reshape(M * C, obs_dim), self.n_actions, deterministic)
                out_actions.copy_(act_all.view(M, C))
            return

        # Separate model groups for agent, teammates, opponents
        groups: dict[int, tuple[Any, list[int]]] = {}

        def _add(m: Any, c: int) -> None:
            mid = id(m)
            if mid not in groups:
                groups[mid] = (m, [c])
            else:
                groups[mid][1].append(c)

        for c in range(C):
            if c == agent_idx:
                if not skip_agent:
                    _add(model, c)
            elif (c >= n_blue) == agent_is_orange:
                _add(teammate_model, c)
            else:
                _add(opponent_model, c)

        for m, cols in groups.values():
            idx_t = self._cached_idx(cols, obs_by_car.device)
            sub_obs = obs_by_car.index_select(1, idx_t).reshape(M * len(cols), obs_dim)
            sub_act = _sample_actions(m, sub_obs, self.n_actions, deterministic)
            out_actions.index_copy_(1, idx_t, sub_act.view(M, len(cols)))

    @torch.no_grad()
    def search(
        self,
        root_state: torch.Tensor | None = None,
        *,
        agent_idx: int = 0,
        prev_action: torch.Tensor | None = None,
        model: Any = None,
        opponent_model: Any = None,
        teammate_model: Any = None,
        top_k: int | None = None,
        depth: int | None = None,
        n_rollouts: int | None = None,
        sim: Sim | None = None,
    ) -> SearchResult:
        """Run GPU batched lookahead search from ``root_state`` and return ``SearchResult``.

        Parameters
        ----------
        root_state : Tensor [B, width] or [B, ext_width] or [width], optional
            One or more live game states. If ``None``, reads ``sim.state[:1]``.
        agent_idx : int
            Index of the controlled car in ``0..n_cars-1`` (0 is Blue 0).
        prev_action : Tensor [B, n_cars, 8], optional
            Previous control tensor per car at the root state (zeros if omitted).
        """
        work_sim = sim if sim is not None else self.sim
        if work_sim is None:
            raise ValueError("A Sim instance must be supplied at __init__ or search() time (or pass mesh_dir)")

        pol_model = model if model is not None else self.model
        if pol_model is None:
            raise ValueError("A policy+value model or callable must be supplied at __init__ or search() time")
        opp_model = opponent_model if opponent_model is not None else (
            self.opponent_model if self.opponent_model is not None else pol_model
        )
        tm_model = teammate_model if teammate_model is not None else (
            self.teammate_model if self.teammate_model is not None else pol_model
        )

        C = work_sim.n_cars
        n_blue = work_sim.n_blue
        if not 0 <= agent_idx < C:
            raise ValueError(f"agent_idx must be in 0..{C - 1}, got {agent_idx}")

        K = min(int(self.top_k if top_k is None else top_k), self.n_actions)
        D = int(self.depth if depth is None else depth)
        R = int(self.n_rollouts if n_rollouts is None else n_rollouts)
        if K < 1 or D < 1 or R < 1:
            raise ValueError(f"top_k ({K}), depth ({D}), and n_rollouts ({R}) must all be >= 1")

        dev = work_sim.device
        if root_state is None:
            rs = work_sim.state[:1].clone()
        else:
            rs = root_state.to(device=dev, dtype=torch.float32).contiguous()
            if rs.ndim == 1:
                rs = rs.unsqueeze(0)
            if rs.ndim != 2:
                raise ValueError(f"Expected 1D or 2D root_state, got shape {tuple(rs.shape)}")

        is_ext_input = rs.shape[1] == work_sim.ext_width
        if not is_ext_input and rs.shape[1] != work_sim.width:
            raise ValueError(
                f"root_state width {rs.shape[1]} matches neither sim.width ({work_sim.width}) "
                f"nor sim.ext_width ({work_sim.ext_width})"
            )

        B = rs.shape[0]
        if prev_action is None:
            root_prev = torch.zeros(B, C, 8, dtype=torch.float32, device=dev)
        else:
            root_prev = prev_action.to(device=dev, dtype=torch.float32).contiguous()
            if root_prev.ndim == 2:
                root_prev = root_prev.unsqueeze(0)
            if root_prev.shape != (B, C, 8):
                raise ValueError(f"Expected prev_action shape {(B, C, 8)}, got {tuple(root_prev.shape)}")

        # Ensure obs_builder and reward_fn match this sim's team split
        if isinstance(self.obs_builder, DefaultObs):
            self.obs_builder._n_blue = n_blue
        if isinstance(self.reward_fn, DefaultReward):
            self.reward_fn._n_blue = n_blue

        self._ensure_buffers(work_sim)
        should_preserve = self.preserve_sim_state if sim is None else True

        # Save original simulator state before any mutation
        saved = None
        if should_preserve:
            saved_state = work_sim.state.clone()
            saved_final = work_sim.final_state.clone()
            saved_goal = work_sim.goal.clone()
            saved_done = work_sim.done.clone()
            saved_controls = work_sim.controls.clone()
            work_sim.export_ext()
            saved_ext = work_sim.ext_state.clone()
            saved = (saved_ext, saved_state, saved_final, saved_goal, saved_done, saved_controls)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        try:
            amp_on = bool(self.use_amp and dev.type == "cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on, cache_enabled=False):
                # 1. Build root observation & evaluate root policy prior + value
                if self.uses_ext_state:
                    if is_ext_input:
                        root_view: State = StateExt.from_tensor(rs, C)
                    else:
                        ext_rows = []
                        for start in range(0, B, work_sim.n_sims):
                            end = min(start + work_sim.n_sims, B)
                            n_c = end - start
                            self._buf_states[:n_c].copy_(rs[start:end])
                            if n_c < work_sim.n_sims:
                                self._buf_states[n_c:].copy_(rs[start:start + 1])
                            work_sim.set_state(self._buf_states)
                            work_sim.export_ext()
                            ext_rows.append(work_sim.ext_state[:n_c].clone())
                        rs_ext = torch.cat(ext_rows, dim=0)
                        root_view = StateExt.from_tensor(rs_ext, C)
                else:
                    if is_ext_input:
                        std_rows = []
                        for start in range(0, B, work_sim.n_sims):
                            end = min(start + work_sim.n_sims, B)
                            n_c = end - start
                            self._buf_ext_states[:n_c].copy_(rs[start:end])
                            if n_c < work_sim.n_sims:
                                self._buf_ext_states[n_c:].copy_(rs[start:start + 1])
                            work_sim.set_state_ext(self._buf_ext_states)
                            work_sim.export()
                            std_rows.append(work_sim.state[:n_c].clone())
                        rs_std = torch.cat(std_rows, dim=0)
                        root_view = State.from_tensor(rs_std, C)
                    else:
                        root_view = State.from_tensor(rs, C)

                root_obs_all = self._build_obs(root_view, root_prev, n_blue).view(B, C, -1)
                root_obs_agent = root_obs_all[:, agent_idx, :]
                root_logits, root_value = _eval_policy_value(pol_model, root_obs_agent, self.n_actions)

                # 2. Select top-K candidate root actions
                if self.selection == "gumbel_top_k":
                    u = torch.rand_like(root_logits).clamp_(1e-6, 1.0 - 1e-6)
                    gumbel = -torch.log(-torch.log(u))
                    cand_idx = torch.topk(root_logits + gumbel, k=K, dim=-1).indices  # [B, K]
                else:
                    cand_idx = torch.topk(root_logits, k=K, dim=-1).indices  # [B, K]

                # Precompute deterministic root actions for non-controlled cars once when possible
                root_other_actions: torch.Tensor | None = None
                if self.rollout_deterministic and C > 1:
                    root_other_actions = torch.zeros(B, C, dtype=torch.long, device=dev)
                    self._fill_car_actions(
                        root_obs_all, agent_idx, n_blue, pol_model, tm_model, opp_model,
                        deterministic=True, out_actions=root_other_actions, skip_agent=True,
                    )

                # 3. Prepare flat list of M = B * K * R rollout tasks
                M = B * K * R
                root_ids = None if B == 1 else torch.arange(B, device=dev).repeat_interleave(K * R)
                cand_flat = cand_idx.reshape(M) if R == 1 else cand_idx.repeat_interleave(R, dim=1).reshape(M)
                all_returns = torch.empty(M, dtype=torch.float32, device=dev)

                # 4. Run GPU rollouts (single batch when M <= work_sim.n_sims, chunked otherwise)
                chunk_cap = work_sim.n_sims
                for start in range(0, M, chunk_cap):
                    end = min(start + chunk_cap, M)
                    m_c = end - start
                    c_acts = cand_flat[start:end]

                    # Broadcast root states into simulator
                    if B == 1:
                        if is_ext_input:
                            self._buf_ext_states.copy_(rs.expand(chunk_cap, -1))
                            work_sim.set_state_ext(self._buf_ext_states)
                        else:
                            self._buf_states.copy_(rs.expand(chunk_cap, -1))
                            work_sim.set_state(self._buf_states)
                        self._buf_prev_act.copy_(root_prev.expand(chunk_cap, C, 8))
                    else:
                        assert root_ids is not None
                        r_ids = root_ids[start:end]
                        if is_ext_input:
                            self._buf_ext_states[:m_c].copy_(rs.index_select(0, r_ids))
                            if m_c < chunk_cap:
                                self._buf_ext_states[m_c:].copy_(self._buf_ext_states[0:1])
                            work_sim.set_state_ext(self._buf_ext_states)
                        else:
                            self._buf_states[:m_c].copy_(rs.index_select(0, r_ids))
                            if m_c < chunk_cap:
                                self._buf_states[m_c:].copy_(self._buf_states[0:1])
                            work_sim.set_state(self._buf_states)
                        self._buf_prev_act[:m_c].copy_(root_prev.index_select(0, r_ids))
                        if m_c < chunk_cap:
                            self._buf_prev_act[m_c:].zero_()

                    returns = torch.zeros(m_c, dtype=torch.float32, device=dev)
                    alive = torch.ones(m_c, dtype=torch.float32, device=dev)
                    discount = 1.0
                    obs_by_car: torch.Tensor | None = None

                    for step_t in range(D):
                        if step_t == 0:
                            if root_other_actions is not None:
                                if B == 1:
                                    self._buf_actions[:m_c].copy_(root_other_actions.expand(m_c, C))
                                else:
                                    assert root_ids is not None
                                    self._buf_actions[:m_c].copy_(root_other_actions.index_select(0, root_ids[start:end]))
                            else:
                                step0_obs = root_obs_all.expand(m_c, C, -1) if B == 1 else root_obs_all.index_select(0, root_ids[start:end])
                                self._fill_car_actions(
                                    step0_obs, agent_idx, n_blue, pol_model, tm_model, opp_model,
                                    deterministic=self.rollout_deterministic,
                                    out_actions=self._buf_actions[:m_c],
                                    skip_agent=True,
                                )
                            self._buf_actions[:m_c, agent_idx].copy_(c_acts)
                            if m_c < chunk_cap:
                                self._buf_actions[m_c:].copy_(self._buf_actions[0:1])
                        else:
                            assert obs_by_car is not None
                            self._fill_car_actions(
                                obs_by_car[:m_c], agent_idx, n_blue, pol_model, tm_model, opp_model,
                                deterministic=self.rollout_deterministic,
                                out_actions=self._buf_actions[:m_c],
                                skip_agent=False,
                            )
                            if m_c < chunk_cap:
                                self._buf_actions[m_c:].copy_(self._buf_actions[0:1])

                        controls = self.action_parser(self._buf_actions.reshape(-1)).view(chunk_cap, C, 8)
                        goal, done = work_sim.transition(controls, max_ticks=0, no_touch_ticks=0)

                        rew = self._compute_reward(work_sim, goal)
                        returns.add_(rew[:m_c, agent_idx] * alive, alpha=discount)
                        alive.mul_((done[:m_c] == 0).to(torch.float32))
                        discount *= self.gamma

                        self._buf_prev_act.copy_(controls).masked_fill_((done > 0)[:, None, None], 0.0)
                        next_view = work_sim.export_ext() if self.uses_ext_state else work_sim.view()
                        obs_by_car = self._build_obs(next_view, self._buf_prev_act, n_blue).view(chunk_cap, C, -1)

                    # Bootstrap leaf critic value for non-terminated trajectories
                    assert obs_by_car is not None
                    leaf_val = _eval_value_only(pol_model, obs_by_car[:m_c, agent_idx, :], self.n_actions)
                    returns.add_(leaf_val * alive, alpha=discount)
                    all_returns[start:end].copy_(returns)

            # 5. Aggregate Q-values and compute improved policy (always in FP32)
            cand_q = all_returns.view(B, K, R).mean(dim=-1)  # [B, K]

            prior = F.softmax(root_logits, dim=-1)           # [B, A]
            cand_logits = root_logits.gather(1, cand_idx)    # [B, K]
            cand_prior = prior.gather(1, cand_idx)           # [B, K]

            # Completed Q-values (finite everywhere: rollout Q for candidates, v_mix for unvisited)
            weighted_q = (cand_prior * cand_q).sum(dim=-1) / cand_prior.sum(dim=-1).clamp_min(1e-8)
            v_mix = 0.5 * (root_value + weighted_q)
            q_values = v_mix[:, None].expand(B, self.n_actions).clone()
            q_values.scatter_(1, cand_idx, cand_q)

            # Monotonic affine normalization of candidate Q-values (zero-variance safe)
            q_min = cand_q.min(dim=-1, keepdim=True).values
            q_max = cand_q.max(dim=-1, keepdim=True).values
            q_span = q_max - q_min
            q_norm = torch.where(
                q_span > 1e-6,
                (cand_q - q_min) / q_span.clamp_min(1e-6),
                torch.zeros_like(cand_q),
            )

            if self.scoring == "puct":
                cand_scores = self.q_scale * q_norm + self.c_puct * cand_prior / (1.0 + math.sqrt(R))
            else:
                cand_log_prior = F.log_softmax(cand_logits, dim=-1)
                cand_scores = self.prior_weight * cand_log_prior + self.q_scale * q_norm

            inv_temp = 1.0 / max(self.temperature, 1e-6)
            cand_probs = F.softmax(cand_scores * inv_temp, dim=-1)

            action_probs = torch.zeros(B, self.n_actions, dtype=torch.float32, device=dev)
            action_probs.scatter_(1, cand_idx, cand_probs)

            best_local = cand_scores.argmax(dim=-1, keepdim=True)
            action = cand_idx.gather(1, best_local).squeeze(-1)

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            return SearchResult(
                action=action,
                action_probs=action_probs,
                q_values=q_values,
                root_value=root_value,
                elapsed_ms=elapsed_ms,
                candidate_actions=cand_idx,
                candidate_q_values=cand_q,
            )
        finally:
            if saved is not None:
                saved_ext, saved_state, saved_final, saved_goal, saved_done, saved_controls = saved
                work_sim.set_state_ext(saved_ext)
                work_sim.state.copy_(saved_state)
                work_sim.final_state.copy_(saved_final)
                work_sim.goal.copy_(saved_goal)
                work_sim.done.copy_(saved_done)
                work_sim.controls.copy_(saved_controls)

    def close(self) -> None:
        """Close the internal GPU simulator if owned by this searcher."""
        if self._owns_sim and self.sim is not None:
            self.sim.close()
            self.sim = None
            self._owns_sim = False

    def __enter__(self) -> "BatchedLookaheadSearch":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
