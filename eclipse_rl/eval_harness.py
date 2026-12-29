"""Automated GPU evaluation harness and Bradley-Terry Elo league runner for EclipseRL.

Evaluates checkpoints and/or callable agents across 1v1, 2v2, and 3v3 using parallel GPU ``Sim``
matches, computes Bradley-Terry Elo ratings with standard errors, winrates, goal shares, and
average goals for/against, and maintains an incremental ``league.json`` compatible with the
EclipseRL Web Control Panel.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

from .env import DefaultObs, Env, LookupTableAction
from .opponents import split_teams
from .ppo import ActorCritic

ELO_SCALE = 400.0 / math.log(10.0)


def compute_bradley_terry_elo(
    scores: Sequence[Sequence[float]] | torch.Tensor,
    *,
    anchor: int = 0,
    anchor_elo: float = 1000.0,
    prior: float = 0.5,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> tuple[list[float], list[float]]:
    """Compute Bradley-Terry maximum-likelihood Elo ratings and standard errors.

    Parameters
    ----------
    scores : [N, N] matrix
        ``scores[i][j]`` is the total score (goals or match points) achieved by player ``i``
        against player ``j``.
    anchor : int
        Index of the reference player pinned to ``anchor_elo``.
    anchor_elo : float
        Elo rating assigned to the anchor player (default 1000.0).
    prior : float
        Symmetric Laplace/Jeffreys pseudo-count added to every played pairing so shutouts stay
        finite (default 0.5).

    Returns
    -------
    ratings : list[float]
        Bradley-Terry Elo ratings for all ``N`` players.
    stderrs : list[float]
        Asymptotic standard errors from the inverse Fisher information matrix (``0.0`` for the
        anchor, ``math.inf`` for players disconnected from the anchor).
    """
    g = torch.as_tensor(scores, dtype=torch.float64)
    if g.numel() == 0 and g.ndim in (1, 2):
        return [], []
    if g.ndim != 2 or g.shape[0] != g.shape[1]:
        raise ValueError(f"Expected square 2D score matrix, got shape {tuple(g.shape)}")
    n = int(g.shape[0])
    if n == 1:
        return [float(anchor_elo)], [0.0]
    if not 0 <= anchor < n:
        raise ValueError(f"anchor must be in 0..{n - 1}, got {anchor}")

    # Zero out self-play diagonal
    g = g.clone()
    g.fill_diagonal_(0.0)

    played = (g + g.T) > 0.0
    if prior > 0.0:
        g = g + float(prior) * played.to(torch.float64)
    total = g + g.T

    # Find connected component containing the anchor
    linked = torch.zeros(n, dtype=torch.bool)
    linked[anchor] = True
    for _ in range(n):
        nxt = linked | played[linked].any(dim=0)
        if torch.equal(nxt, linked):
            break
        linked = nxt

    free = [i for i in range(n) if i != anchor and bool(linked[i])]
    r = torch.zeros(n, dtype=torch.float64)
    stderrs = [math.inf] * n
    stderrs[anchor] = 0.0

    if free:
        free_idx = torch.tensor(free, dtype=torch.long)

        def _info() -> tuple[torch.Tensor, torch.Tensor]:
            p = torch.sigmoid(r[:, None] - r[None, :])
            w = total * p * (1.0 - p)
            fisher = torch.diag(w.sum(dim=1)) - w
            return p, fisher.index_select(0, free_idx).index_select(1, free_idx)

        eye = torch.eye(len(free), dtype=torch.float64)
        for _ in range(max_iter):
            p, info = _info()
            grad = (g - total * p).sum(dim=1).index_select(0, free_idx)
            try:
                step = torch.linalg.solve(info, grad)
            except RuntimeError:
                step = torch.linalg.solve(info + 1e-12 * eye, grad)
            r[free_idx] += step.clamp(-1.0, 1.0)
            if float(step.abs().max()) < tol:
                break

        _, info = _info()
        try:
            cov = torch.linalg.inv(info)
        except RuntimeError:
            cov = torch.linalg.inv(info + 1e-12 * eye)
        var = cov.diagonal().clamp_min(0.0)
        for k, i in enumerate(free):
            stderrs[i] = float(var[k].sqrt()) * ELO_SCALE

    ratings = [float(anchor_elo + float(r[i]) * ELO_SCALE) for i in range(n)]
    return ratings, stderrs


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _infer_step_from_name(name: str) -> int:
    nums = re.findall(r"\d+", name)
    return int(nums[-1]) if nums else 0


def _mode_label(team_size: int) -> str:
    return f"{team_size}v{team_size}"


def _json_float(val: float | None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return float(val)


class _AgentAdapter:
    """Normalizes ActorCritic, nn.Module, .act() objects, and plain callables into act(obs) -> Tensor[N]."""

    def __init__(self, agent: Any, deterministic: bool = False):
        self.agent = agent
        self.deterministic = deterministic

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> torch.Tensor:
        if hasattr(self.agent, "act"):
            try:
                out = self.agent.act(obs, deterministic=self.deterministic)
            except TypeError:
                out = self.agent.act(obs)
            act = out[0] if isinstance(out, (tuple, list)) else out
            return act.to(device=obs.device, dtype=torch.long).reshape(obs.shape[0])

        if hasattr(self.agent, "logits_and_value"):
            logits, _ = self.agent.logits_and_value(obs, policy=True, critic=False)
            if self.deterministic:
                return logits.argmax(dim=-1)
            probs = torch.softmax(logits.float(), dim=-1)
            return torch.multinomial(probs, 1).squeeze(-1)

        if callable(self.agent):
            out = self.agent(obs)
            first = out[0] if isinstance(out, (tuple, list)) else out
            if first.ndim == 2:
                if self.deterministic:
                    return first.argmax(dim=-1).to(device=obs.device, dtype=torch.long)
                probs = torch.softmax(first.float(), dim=-1)
                return torch.multinomial(probs, 1).squeeze(-1)
            return first.to(device=obs.device, dtype=torch.long).reshape(obs.shape[0])

        raise TypeError(f"Unsupported agent type: {type(self.agent).__name__}")


@dataclass
class MatchupResult:
    """Per-pairing evaluation outcome across ``matches`` parallel GPU games."""

    agent_a: str
    agent_b: str
    mode: str
    team_size: int
    matches: int
    seconds: float
    goals_a: int
    goals_b: int
    wins_a: int
    wins_b: int
    draws: int
    winrate_a: float
    winrate_b: float
    goal_share_a: float
    goal_share_b: float
    avg_goals_for_a: float
    avg_goals_against_a: float
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_a": self.agent_a,
            "agent_b": self.agent_b,
            "mode": self.mode,
            "team_size": int(self.team_size),
            "matches": int(self.matches),
            "seconds": float(self.seconds),
            "goals_a": int(self.goals_a),
            "goals_b": int(self.goals_b),
            "wins_a": int(self.wins_a),
            "wins_b": int(self.wins_b),
            "draws": int(self.draws),
            "winrate_a": float(self.winrate_a),
            "winrate_b": float(self.winrate_b),
            "goal_share_a": float(self.goal_share_a),
            "goal_share_b": float(self.goal_share_b),
            "avg_goals_for_a": float(self.avg_goals_for_a),
            "avg_goals_against_a": float(self.avg_goals_against_a),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MatchupResult":
        matches = int(d["matches"])
        goals_a = int(d["goals_a"])
        goals_b = int(d["goals_b"])
        wins_a = int(d.get("wins_a", 0))
        wins_b = int(d.get("wins_b", 0))
        draws = int(d.get("draws", max(0, matches - wins_a - wins_b)))
        tot_g = goals_a + goals_b
        return cls(
            agent_a=str(d["agent_a"]),
            agent_b=str(d["agent_b"]),
            mode=str(d.get("mode", _mode_label(int(d.get("team_size", 1))))),
            team_size=int(d.get("team_size", 1)),
            matches=matches,
            seconds=float(d.get("seconds", 0.0)),
            goals_a=goals_a,
            goals_b=goals_b,
            wins_a=wins_a,
            wins_b=wins_b,
            draws=draws,
            winrate_a=float(d.get("winrate_a", (wins_a + 0.5 * draws) / max(1, matches))),
            winrate_b=float(d.get("winrate_b", (wins_b + 0.5 * draws) / max(1, matches))),
            goal_share_a=float(d.get("goal_share_a", goals_a / tot_g if tot_g > 0 else 0.5)),
            goal_share_b=float(d.get("goal_share_b", goals_b / tot_g if tot_g > 0 else 0.5)),
            avg_goals_for_a=float(d.get("avg_goals_for_a", goals_a / max(1, matches))),
            avg_goals_against_a=float(d.get("avg_goals_against_a", goals_b / max(1, matches))),
            timestamp=str(d.get("timestamp", "")),
        )


@dataclass
class _RegisteredAgent:
    id: str
    name: str
    step: int
    kind: str
    path: str | None = None
    agent: Any = None


@torch.no_grad()
def play_matches(
    env: Env,
    agent_a: Any,
    agent_b: Any,
    *,
    seconds: float = 30.0,
    deterministic: bool = False,
) -> dict[str, Any]:
    """Run ``env.n_sims`` parallel GPU matches of ``agent_a`` vs ``agent_b`` with side symmetry.

    Tracks per-sim goals so both match-level win/loss/draw rates and goal shares are computed with
    zero per-step CPU-GPU synchronizations.
    """
    adapter_a = _AgentAdapter(agent_a, deterministic=deterministic)
    adapter_b = _AgentAdapter(agent_b, deterministic=deterministic)

    dev = env.device
    ia, ib = split_teams(env.n_sims, env.n_cars, dev)
    actions = torch.zeros(env.n_agents, dtype=torch.long, device=dev)

    half = (env.n_sims + 1) // 2
    a_is_blue = torch.arange(env.n_sims, device=dev) < half
    sim_goals_a = torch.zeros(env.n_sims, dtype=torch.int32, device=dev)
    sim_goals_b = torch.zeros(env.n_sims, dtype=torch.int32, device=dev)

    obs = env.reset()
    n_steps = max(1, round(seconds * 120.0 / env.sim.tick_skip))
    for _ in range(n_steps):
        actions[ia] = adapter_a.act(obs[ia])
        actions[ib] = adapter_b.act(obs[ib])
        obs, _, _, _, goal = env.step(actions)
        a_scored = torch.where(a_is_blue, goal == 1, goal == 2)
        b_scored = torch.where(a_is_blue, goal == 2, goal == 1)
        sim_goals_a.add_(a_scored.to(torch.int32))
        sim_goals_b.add_(b_scored.to(torch.int32))

    goals_a = int(sim_goals_a.sum().item())
    goals_b = int(sim_goals_b.sum().item())
    wins_a = int((sim_goals_a > sim_goals_b).sum().item())
    wins_b = int((sim_goals_b > sim_goals_a).sum().item())
    draws = int((sim_goals_a == sim_goals_b).sum().item())
    matches = int(env.n_sims)
    tot_goals = goals_a + goals_b

    return {
        "matches": matches,
        "seconds": float(seconds),
        "goals_a": goals_a,
        "goals_b": goals_b,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "winrate_a": (wins_a + 0.5 * draws) / max(1, matches),
        "winrate_b": (wins_b + 0.5 * draws) / max(1, matches),
        "goal_share_a": (goals_a / tot_goals) if tot_goals > 0 else 0.5,
        "goal_share_b": (goals_b / tot_goals) if tot_goals > 0 else 0.5,
        "avg_goals_for_a": goals_a / max(1, matches),
        "avg_goals_against_a": goals_b / max(1, matches),
    }


class EvalHarness:
    """Automated GPU evaluation and Bradley-Terry Elo league runner.

    Supports checkpoints (``.pt`` files saved by ``PPO.save``), live ``ActorCritic`` modules, and
    arbitrary callable agents across ``1v1``, ``2v2``, and ``3v3``. Supports incremental league
    updates by loading an existing ``league.json`` and evaluating only new pairings.
    """

    def __init__(
        self,
        mesh_dir: str | None = None,
        *,
        n_sims: int = 128,
        seconds: float = 30.0,
        tick_skip: int = 8,
        seed: int = 0,
        device: str | torch.device = "cuda",
        obs_builder_fn: Callable[[int, torch.device], Any] | None = None,
        action_parser_fn: Callable[[torch.device], Any] | None = None,
        starts: Any = None,
        deterministic: bool = False,
        anchor: str | int = 0,
        anchor_elo: float = 1000.0,
        rating_metric: str = "goals",
        league_path: str | os.PathLike | None = None,
        body: int | str = "octane",
    ):
        if rating_metric not in ("goals", "wins"):
            raise ValueError(f"rating_metric must be 'goals' or 'wins', got {rating_metric!r}")
        self.mesh_dir = mesh_dir
        self.n_sims = int(n_sims)
        self.seconds = float(seconds)
        self.tick_skip = int(tick_skip)
        self.seed = int(seed)
        self.device = torch.device(device)
        self.obs_builder_fn = obs_builder_fn
        self.action_parser_fn = action_parser_fn
        self.starts = starts
        self.deterministic = bool(deterministic)
        self.anchor = anchor
        self.anchor_elo = float(anchor_elo)
        self.rating_metric = rating_metric
        self.body = body
        self.league_path = Path(league_path) if league_path is not None else None

        self._envs: dict[int, Env] = {}
        self._agents: dict[str, _RegisteredAgent] = {}
        self._agent_order: list[str] = []
        self.matchups: list[MatchupResult] = []
        self._matchup_index: dict[tuple[frozenset[str], int], int] = {}

        if self.league_path is not None and self.league_path.exists():
            self.load(self.league_path)

    def _get_env(self, team_size: int) -> Env:
        ts = int(team_size)
        if ts not in (1, 2, 3):
            raise ValueError(f"team_size must be 1, 2, or 3, got {ts}")
        if ts not in self._envs:
            if not self.mesh_dir:
                raise ValueError("mesh_dir is required to run GPU evaluations")
            obs_b = self.obs_builder_fn(ts, self.device) if self.obs_builder_fn else DefaultObs(max_team_size=3, device=self.device)
            act_p = self.action_parser_fn(self.device) if self.action_parser_fn else LookupTableAction(device=self.device)
            self._envs[ts] = Env(
                self.mesh_dir,
                self.n_sims,
                team_size=ts,
                tick_skip=self.tick_skip,
                seed=self.seed + ts * 97,
                obs_builder=obs_b,
                action_parser=act_p,
                device=self.device,
                body=self.body,
                starts=self.starts,
            )
        return self._envs[ts]

    def _ensure_order(self, agent_id: str) -> None:
        if agent_id not in self._agent_order:
            self._agent_order.append(agent_id)

    def register_checkpoint(
        self,
        path: str | os.PathLike,
        *,
        name: str | None = None,
        step: int | None = None,
    ) -> str:
        """Register a ``.pt`` checkpoint (weights loaded lazily on first match)."""
        p = Path(path)
        agent_id = name or p.name
        if step is None:
            # Read lightweight metadata if already on disk, or infer from filename
            if p.exists():
                ck = torch.load(p, map_location="cpu", weights_only=True)
                inferred_step = int(ck.get("steps", _infer_step_from_name(p.name)))
            else:
                inferred_step = _infer_step_from_name(p.name)
        else:
            inferred_step = int(step)

        existing = self._agents.get(agent_id)
        self._agents[agent_id] = _RegisteredAgent(
            id=agent_id,
            name=agent_id,
            step=inferred_step,
            kind="checkpoint",
            path=str(p),
            agent=existing.agent if existing is not None else None,
        )
        self._ensure_order(agent_id)
        return agent_id

    def register_agent(
        self,
        name: str,
        agent: Any,
        *,
        step: int = 0,
        kind: str = "callable",
        path: str | None = None,
    ) -> str:
        """Register an in-memory ``ActorCritic`` module or callable agent."""
        self._agents[name] = _RegisteredAgent(
            id=name,
            name=name,
            step=int(step),
            kind=kind,
            path=path,
            agent=agent,
        )
        self._ensure_order(name)
        return name

    def _resolve_spec(self, item: Any) -> str:
        """Register (if needed) a checkpoint path, ``(name, agent)`` tuple, or registered name."""
        if isinstance(item, str):
            if item in self._agents:
                return item
            if os.path.exists(item):
                return self.register_checkpoint(item)
            raise KeyError(f"Unknown agent name or missing checkpoint path: {item!r}")
        if isinstance(item, os.PathLike):
            return self.register_checkpoint(item)
        if isinstance(item, tuple) and len(item) == 2:
            name, obj = item
            if isinstance(obj, (str, os.PathLike)) and os.path.exists(obj):
                return self.register_checkpoint(obj, name=str(name))
            return self.register_agent(str(name), obj)
        raise TypeError(f"Unsupported agent spec: {item!r}; pass path, registered name, or (name, agent)")

    def _load_runtime_agent(self, agent_id: str) -> Any:
        entry = self._agents[agent_id]
        if entry.agent is not None:
            return entry.agent
        if entry.path is None or not os.path.exists(entry.path):
            raise FileNotFoundError(f"No runtime agent or checkpoint file available for {agent_id!r}")
        ck = torch.load(entry.path, map_location=self.device, weights_only=True)
        weights = ck["net"] if isinstance(ck, dict) and "net" in ck else ck
        cfg = ck.get("cfg") if isinstance(ck, dict) else None
        net = ActorCritic.from_weights(weights, cfg).to(self.device).eval()
        if isinstance(ck, dict) and "steps" in ck:
            entry.step = int(ck["steps"])
        entry.agent = net
        return net

    def has_matchup(self, name_a: str, name_b: str, team_size: int = 1) -> bool:
        return (frozenset((name_a, name_b)), int(team_size)) in self._matchup_index

    def evaluate_pair(
        self,
        name_a: str,
        name_b: str,
        *,
        team_size: int = 1,
        seconds: float | None = None,
        force: bool = False,
    ) -> MatchupResult:
        """Evaluate ``name_a`` vs ``name_b`` on GPU ``Sim`` (or return cached result unless ``force=True``)."""
        if name_a == name_b:
            raise ValueError(f"Cannot evaluate an agent against itself: {name_a!r}")
        ts = int(team_size)
        key = (frozenset((name_a, name_b)), ts)
        if not force and key in self._matchup_index:
            return self.matchups[self._matchup_index[key]]

        env = self._get_env(ts)
        agent_a = self._load_runtime_agent(name_a)
        agent_b = self._load_runtime_agent(name_b)
        dur = self.seconds if seconds is None else float(seconds)
        stats = play_matches(env, agent_a, agent_b, seconds=dur, deterministic=self.deterministic)
        res = MatchupResult(
            agent_a=name_a,
            agent_b=name_b,
            mode=_mode_label(ts),
            team_size=ts,
            matches=stats["matches"],
            seconds=stats["seconds"],
            goals_a=stats["goals_a"],
            goals_b=stats["goals_b"],
            wins_a=stats["wins_a"],
            wins_b=stats["wins_b"],
            draws=stats["draws"],
            winrate_a=stats["winrate_a"],
            winrate_b=stats["winrate_b"],
            goal_share_a=stats["goal_share_a"],
            goal_share_b=stats["goal_share_b"],
            avg_goals_for_a=stats["avg_goals_for_a"],
            avg_goals_against_a=stats["avg_goals_against_a"],
            timestamp=_utc_now(),
        )
        if key in self._matchup_index:
            self.matchups[self._matchup_index[key]] = res
        else:
            self._matchup_index[key] = len(self.matchups)
            self.matchups.append(res)
        return res

    def evaluate(
        self,
        agents: Sequence[Any] | dict[str, Any] | None = None,
        opponents: Sequence[Any] | dict[str, Any] | None = None,
        *,
        team_sizes: Sequence[int] = (1,),
        seconds: float | None = None,
        force: bool = False,
        save: bool = True,
    ) -> dict[str, Any]:
        """Run incremental evaluation across ``team_sizes`` and return updated league JSON dict.

        - If ``opponents`` is ``None``: plays a round-robin across ``agents`` (or all registered
          agents if ``agents`` is ``None``), skipping any ``(pair, team_size)`` already present in
          ``self.matchups`` unless ``force=True``.
        - If ``opponents`` is provided: plays each candidate in ``agents`` against each opponent in
          ``opponents`` (skipping self-pairs and already-evaluated pairs unless ``force=True``).
        """
        if isinstance(agents, dict):
            cand_ids = [self._resolve_spec((k, v)) for k, v in agents.items()]
        elif agents is None:
            cand_ids = list(self._agent_order)
        else:
            cand_ids = [self._resolve_spec(x) for x in agents]

        if opponents is None:
            opp_ids = None
        elif isinstance(opponents, dict):
            opp_ids = [self._resolve_spec((k, v)) for k, v in opponents.items()]
        else:
            opp_ids = [self._resolve_spec(x) for x in opponents]

        pairs: list[tuple[str, str]] = []
        if opp_ids is None:
            for i in range(len(cand_ids)):
                for j in range(i + 1, len(cand_ids)):
                    if cand_ids[i] != cand_ids[j]:
                        pairs.append((cand_ids[i], cand_ids[j]))
        else:
            seen_local: set[frozenset[str]] = set()
            for a in cand_ids:
                for b in opp_ids:
                    if a == b:
                        continue
                    pk = frozenset((a, b))
                    if pk not in seen_local:
                        seen_local.add(pk)
                        pairs.append((a, b))

        for ts in team_sizes:
            for a, b in pairs:
                self.evaluate_pair(a, b, team_size=int(ts), seconds=seconds, force=force)

        data = self.recompute_ratings()
        if save and self.league_path is not None:
            self.save(self.league_path, data=data)
        return data

    def _resolve_anchor_index(self, ids: list[str]) -> int:
        if not ids:
            return 0
        if isinstance(self.anchor, str) and self.anchor in ids:
            return ids.index(self.anchor)
        if isinstance(self.anchor, int) and 0 <= self.anchor < len(ids):
            return self.anchor
        return 0

    def _score_matrix(self, ids: list[str], matchups: Sequence[MatchupResult]) -> list[list[float]]:
        idx = {aid: i for i, aid in enumerate(ids)}
        n = len(ids)
        mat = [[0.0] * n for _ in range(n)]
        for m in matchups:
            if m.agent_a not in idx or m.agent_b not in idx:
                continue
            ia, ib = idx[m.agent_a], idx[m.agent_b]
            if self.rating_metric == "wins":
                sa = m.wins_a + 0.5 * m.draws
                sb = m.wins_b + 0.5 * m.draws
            else:
                sa = float(m.goals_a)
                sb = float(m.goals_b)
            mat[ia][ib] += sa
            mat[ib][ia] += sb
        return mat

    def recompute_ratings(self) -> dict[str, Any]:
        """Recompute Bradley-Terry Elo, winrates, and goal stats from accumulated matchups."""
        ids = list(self._agent_order)
        for m in self.matchups:
            for aid in (m.agent_a, m.agent_b):
                if aid not in self._agents:
                    self._agents[aid] = _RegisteredAgent(
                        id=aid, name=aid, step=_infer_step_from_name(aid), kind="checkpoint"
                    )
                if aid not in ids:
                    ids.append(aid)
                    self._agent_order.append(aid)

        anchor_idx = self._resolve_anchor_index(ids)
        overall_mat = self._score_matrix(ids, self.matchups)
        ratings, stderrs = compute_bradley_terry_elo(
            overall_mat, anchor=anchor_idx, anchor_elo=self.anchor_elo
        )

        # Per-mode Elo breakdown (1v1, 2v2, 3v3)
        modes_seen = sorted({m.team_size for m in self.matchups})
        mode_ratings: dict[str, tuple[list[float], list[float]]] = {}
        for ts in modes_seen:
            mlabel = _mode_label(ts)
            sub = [m for m in self.matchups if m.team_size == ts]
            sub_mat = self._score_matrix(ids, sub)
            mode_ratings[mlabel] = compute_bradley_terry_elo(
                sub_mat, anchor=anchor_idx, anchor_elo=self.anchor_elo
            )

        # Aggregate per-agent summary statistics
        agg: dict[str, dict[str, float]] = {
            aid: {
                "matches": 0, "wins": 0, "losses": 0, "draws": 0,
                "goals_for": 0, "goals_against": 0, "last_ts": "",
            }
            for aid in ids
        }
        for m in self.matchups:
            a, b = agg[m.agent_a], agg[m.agent_b]
            a["matches"] += m.matches
            a["wins"] += m.wins_a
            a["losses"] += m.wins_b
            a["draws"] += m.draws
            a["goals_for"] += m.goals_a
            a["goals_against"] += m.goals_b
            a["last_ts"] = m.timestamp or a["last_ts"]

            b["matches"] += m.matches
            b["wins"] += m.wins_b
            b["losses"] += m.wins_a
            b["draws"] += m.draws
            b["goals_for"] += m.goals_b
            b["goals_against"] += m.goals_a
            b["last_ts"] = m.timestamp or b["last_ts"]

        checkpoints: list[dict[str, Any]] = []
        for i, aid in enumerate(ids):
            entry = self._agents[aid]
            st = agg[aid]
            n_m = int(st["matches"])
            gf = int(st["goals_for"])
            ga = int(st["goals_against"])
            wins = int(st["wins"])
            losses = int(st["losses"])
            draws = int(st["draws"])
            winrate = (wins + 0.5 * draws) / n_m if n_m > 0 else 0.5
            goal_share = gf / (gf + ga) if (gf + ga) > 0 else 0.5
            elo_by_mode = {
                mlabel: round(float(m_r[i]), 2)
                for mlabel, (m_r, _) in mode_ratings.items()
            }
            avg_gf = round(float(gf / n_m), 4) if n_m > 0 else 0.0
            avg_ga = round(float(ga / n_m), 4) if n_m > 0 else 0.0
            wr_r = round(float(winrate), 6)
            gs_r = round(float(goal_share), 6)
            checkpoints.append({
                "id": entry.id,
                "name": entry.name,
                "path": entry.path,
                "step": int(entry.step),
                "kind": entry.kind,
                "elo": round(float(ratings[i]), 2),
                "elo_err": _json_float(round(stderrs[i], 2) if math.isfinite(stderrs[i]) else None),
                "elo_by_mode": elo_by_mode,
                "winrate": wr_r,
                "goal_share": gs_r,
                "avg_goals_for": avg_gf,
                "avg_goals_against": avg_ga,
                "goals_for": gf,
                "goals_against": ga,
                "matches": n_m,
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "eval": {
                    "winrate": wr_r,
                    "goal_share": gs_r,
                    "avg_goals_for": avg_gf,
                    "avg_goals_against": avg_ga,
                    "matches": n_m,
                },
            })

        # Elo progression history ordered by training step (then registration order)
        ordered_ckpts = sorted(
            enumerate(checkpoints),
            key=lambda kv: (kv[1]["step"], kv[0]),
        )
        elo_history = [
            {
                "step": c["step"],
                "id": c["id"],
                "name": c["name"],
                "elo": c["elo"],
                "elo_err": c["elo_err"],
                "winrate": c["winrate"],
                "goal_share": c["goal_share"],
                "timestamp": agg[c["id"]]["last_ts"] or _utc_now(),
            }
            for _, c in ordered_ckpts
        ]

        return {
            "version": 1,
            "anchor_elo": float(self.anchor_elo),
            "rating_metric": self.rating_metric,
            "team_sizes": modes_seen,
            "updated_at": _utc_now(),
            "elo_history": elo_history,
            "matchups": [m.to_dict() for m in self.matchups],
            "checkpoints": checkpoints,
        }

    def save(self, path: str | os.PathLike | None = None, *, data: dict[str, Any] | None = None) -> Path:
        """Atomically serialize ``league.json`` to disk (strict JSON, no NaN/Infinity)."""
        target = Path(path) if path is not None else self.league_path
        if target is None:
            raise ValueError("No league path provided to save()")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.recompute_ratings() if data is None else data
        tmp = target.with_suffix(target.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, target)
        return target

    def load(self, path: str | os.PathLike) -> dict[str, Any]:
        """Load an existing ``league.json`` for incremental evaluation."""
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._agents.clear()
        self._agent_order.clear()
        self.matchups.clear()
        self._matchup_index.clear()

        for ck in data.get("checkpoints", []):
            aid = str(ck.get("id") or ck["name"])
            self._agents[aid] = _RegisteredAgent(
                id=aid,
                name=str(ck.get("name", aid)),
                step=int(ck.get("step", 0)),
                kind=str(ck.get("kind", "checkpoint")),
                path=ck.get("path"),
                agent=None,
            )
            self._ensure_order(aid)

        for md in data.get("matchups", []):
            m = MatchupResult.from_dict(md)
            key = (frozenset((m.agent_a, m.agent_b)), int(m.team_size))
            if key in self._matchup_index:
                self.matchups[self._matchup_index[key]] = m
            else:
                self._matchup_index[key] = len(self.matchups)
                self.matchups.append(m)
            for aid in (m.agent_a, m.agent_b):
                if aid not in self._agents:
                    self._agents[aid] = _RegisteredAgent(
                        id=aid, name=aid, step=_infer_step_from_name(aid), kind="checkpoint"
                    )
                self._ensure_order(aid)

        return data

    def close(self) -> None:
        """Close all cached GPU simulator environments."""
        for env in self._envs.values():
            env.sim.close()
        self._envs.clear()

    def __enter__(self) -> "EvalHarness":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
