"""AlphaStar-style multi-agent League Manager for EclipseRL.

Implements Main + Main Exploiter + League Exploiter population training with:
- Full pairwise (wins, draws, losses) payoff matrix across all active learners and frozen snapshots
- Live Bradley-Terry Elo rating recomputation (via ``compute_bradley_terry_elo``)
- Prioritized Fictitious Self-Play (PFSP) matchmaking with ``(1 - win_rate)^p`` weighting
- AlphaStar matchmaking schedules:
  - ``main``: self-play + PFSP over past snapshots and exploiters + hard-opponent safeguard
  - ``main_exploiter``: targets current ``main`` (bootstraps via PFSP over ``main``'s past snapshots
    whenever ``main`` beats it more than 80% of the time)
  - ``league_exploiter``: PFSP over the entire league (all snapshots + ``main``) to uncover global
    blind spots
- Automatic exploiter snapshot-and-reset triggers (win-rate threshold or step budget)
- Diversity- and strength-preserving snapshot pool pruning (``max_snapshots``)
- JSON-serializable leaderboard/payoff summary for the Web UI League tab and lossless
  ``state_dict`` / ``load_state_dict`` / ``save_json`` / ``load_json`` persistence
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import random
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .eval_harness import compute_bradley_terry_elo


class LeagueRole(str, Enum):
    """Player roles in an AlphaStar-style training league."""

    MAIN = "main"
    MAIN_EXPLOITER = "main_exploiter"
    LEAGUE_EXPLOITER = "league_exploiter"
    PAST_SNAPSHOT = "past_snapshot"


def _normalize_role(role: LeagueRole | str) -> LeagueRole:
    if isinstance(role, LeagueRole):
        return role
    try:
        return LeagueRole(str(role).strip().lower())
    except ValueError as exc:
        valid = ", ".join(r.value for r in LeagueRole)
        raise ValueError(f"Unknown LeagueRole {role!r}; expected one of: {valid}") from exc


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _json_float(val: float | None, digits: int | None = None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    f = float(val)
    return round(f, digits) if digits is not None else f


class _DualMethod:
    """Descriptor allowing a method to be called on either the class or an instance."""

    def __init__(self, instance_fn: Callable[..., Any], class_fn: Callable[..., Any]):
        self._instance_fn = instance_fn
        self._class_fn = class_fn

    def __get__(self, obj: Any, objtype: type | None = None):
        if obj is None:
            return self._class_fn.__get__(objtype, type)
        return self._instance_fn.__get__(obj, objtype)


@dataclass
class LeagueConfig:
    """Configuration for AlphaStar-style league matchmaking, exploiters, and pruning."""

    pfsp_p: float = 2.0
    self_play_prob: float = 0.35
    exploiter_win_threshold: float = 0.70
    exploiter_min_matches: int = 20
    exploiter_max_steps: int = 50_000_000
    max_snapshots: int = 64
    hard_opponent_prob: float = 0.15
    exploiter_bootstrap_loss_threshold: float = 0.80
    exploiter_bootstrap_prob: float = 0.50
    exploiter_bootstrap_min_matches: int = 5
    anchor_elo: float = 1000.0
    pfsp_prior: float = 1.0
    seed: int = 0

    def __post_init__(self) -> None:
        self.pfsp_p = float(self.pfsp_p)
        self.self_play_prob = float(self.self_play_prob)
        self.exploiter_win_threshold = float(self.exploiter_win_threshold)
        self.exploiter_min_matches = int(self.exploiter_min_matches)
        self.exploiter_max_steps = int(self.exploiter_max_steps)
        self.max_snapshots = int(self.max_snapshots)
        self.hard_opponent_prob = float(self.hard_opponent_prob)
        self.exploiter_bootstrap_loss_threshold = float(self.exploiter_bootstrap_loss_threshold)
        self.exploiter_bootstrap_prob = float(self.exploiter_bootstrap_prob)
        self.exploiter_bootstrap_min_matches = int(self.exploiter_bootstrap_min_matches)
        self.anchor_elo = float(self.anchor_elo)
        self.pfsp_prior = float(self.pfsp_prior)
        self.seed = int(self.seed)

        if self.pfsp_p < 0.0:
            raise ValueError(f"pfsp_p must be >= 0, got {self.pfsp_p}")
        if not 0.0 <= self.self_play_prob <= 1.0:
            raise ValueError(f"self_play_prob must be in [0, 1], got {self.self_play_prob}")
        if not 0.0 <= self.hard_opponent_prob <= 1.0:
            raise ValueError(f"hard_opponent_prob must be in [0, 1], got {self.hard_opponent_prob}")
        if self.self_play_prob + self.hard_opponent_prob > 1.0 + 1e-9:
            raise ValueError(
                f"self_play_prob ({self.self_play_prob}) + hard_opponent_prob ({self.hard_opponent_prob}) must be <= 1.0"
            )
        if not 0.0 < self.exploiter_win_threshold <= 1.0:
            raise ValueError(f"exploiter_win_threshold must be in (0, 1], got {self.exploiter_win_threshold}")
        if self.exploiter_min_matches < 1:
            raise ValueError(f"exploiter_min_matches must be >= 1, got {self.exploiter_min_matches}")
        if self.exploiter_max_steps < 1:
            raise ValueError(f"exploiter_max_steps must be >= 1, got {self.exploiter_max_steps}")
        if self.max_snapshots < 1:
            raise ValueError(f"max_snapshots must be >= 1, got {self.max_snapshots}")
        if not 0.0 <= self.exploiter_bootstrap_loss_threshold <= 1.0:
            raise ValueError(
                f"exploiter_bootstrap_loss_threshold must be in [0, 1], got {self.exploiter_bootstrap_loss_threshold}"
            )
        if not 0.0 <= self.exploiter_bootstrap_prob <= 1.0:
            raise ValueError(f"exploiter_bootstrap_prob must be in [0, 1], got {self.exploiter_bootstrap_prob}")
        if self.exploiter_bootstrap_min_matches < 1:
            raise ValueError(
                f"exploiter_bootstrap_min_matches must be >= 1, got {self.exploiter_bootstrap_min_matches}"
            )
        if self.pfsp_prior < 0.0:
            raise ValueError(f"pfsp_prior must be >= 0, got {self.pfsp_prior}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pfsp_p": self.pfsp_p,
            "self_play_prob": self.self_play_prob,
            "exploiter_win_threshold": self.exploiter_win_threshold,
            "exploiter_min_matches": self.exploiter_min_matches,
            "exploiter_max_steps": self.exploiter_max_steps,
            "max_snapshots": self.max_snapshots,
            "hard_opponent_prob": self.hard_opponent_prob,
            "exploiter_bootstrap_loss_threshold": self.exploiter_bootstrap_loss_threshold,
            "exploiter_bootstrap_prob": self.exploiter_bootstrap_prob,
            "exploiter_bootstrap_min_matches": self.exploiter_bootstrap_min_matches,
            "anchor_elo": self.anchor_elo,
            "pfsp_prior": self.pfsp_prior,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LeagueConfig":
        valid_keys = {
            "pfsp_p",
            "self_play_prob",
            "exploiter_win_threshold",
            "exploiter_min_matches",
            "exploiter_max_steps",
            "max_snapshots",
            "hard_opponent_prob",
            "exploiter_bootstrap_loss_threshold",
            "exploiter_bootstrap_prob",
            "exploiter_bootstrap_min_matches",
            "anchor_elo",
            "pfsp_prior",
            "seed",
        }
        kwargs = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**kwargs)


@dataclass
class LeaguePlayer:
    """Metadata and live rating state for a player or frozen snapshot in the league."""

    player_id: str
    role: LeagueRole
    checkpoint_path: str | None = None
    step_created: int = 0
    parent_id: str | None = None
    elo: float = 1000.0
    matches_played: int = 0
    active: bool = True
    elo_err: float | None = None
    steps_trained: int = 0
    generation: int = 0
    origin_role: LeagueRole | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.player_id = str(self.player_id)
        if not self.player_id:
            raise ValueError("player_id must be a non-empty string")
        self.role = _normalize_role(self.role)
        self.checkpoint_path = str(self.checkpoint_path) if self.checkpoint_path is not None else None
        self.step_created = int(self.step_created)
        self.parent_id = str(self.parent_id) if self.parent_id is not None else None
        self.elo = float(self.elo)
        self.matches_played = int(self.matches_played)
        self.active = bool(self.active)
        self.elo_err = _json_float(self.elo_err)
        self.steps_trained = int(self.steps_trained)
        self.generation = int(self.generation)
        if self.origin_role is not None:
            self.origin_role = _normalize_role(self.origin_role)
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "role": self.role.value,
            "checkpoint_path": self.checkpoint_path,
            "step_created": self.step_created,
            "parent_id": self.parent_id,
            "elo": _json_float(self.elo, 4),
            "matches_played": self.matches_played,
            "active": self.active,
            "elo_err": _json_float(self.elo_err, 4),
            "steps_trained": self.steps_trained,
            "generation": self.generation,
            "origin_role": self.origin_role.value if self.origin_role is not None else None,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LeaguePlayer":
        return cls(
            player_id=str(data["player_id"]),
            role=_normalize_role(data["role"]),
            checkpoint_path=data.get("checkpoint_path"),
            step_created=int(data.get("step_created", 0)),
            parent_id=data.get("parent_id"),
            elo=float(data.get("elo", 1000.0)),
            matches_played=int(data.get("matches_played", 0)),
            active=bool(data.get("active", True)),
            elo_err=data.get("elo_err"),
            steps_trained=int(data.get("steps_trained", 0)),
            generation=int(data.get("generation", 0)),
            origin_role=data.get("origin_role"),
            metadata=dict(data.get("metadata", {})),
        )


class LeagueManager:
    """AlphaStar-style multi-agent league coordinator with PFSP matchmaking and Bradley-Terry Elo.

    Tracks all active agents (``main``, ``main_exploiter``, ``league_exploiter``) and frozen
    ``past_snapshot`` opponents, maintains a symmetric pairwise ``(wins, draws, losses)`` payoff
    matrix, recomputes live Bradley-Terry Elo ratings, and schedules opponents via PFSP.
    """

    def __init__(self, cfg: LeagueConfig | None = None, *, anchor_id: str | None = None) -> None:
        self.cfg = cfg or LeagueConfig()
        self._players: dict[str, LeaguePlayer] = {}
        # Symmetric pairwise counts: _payoffs[(a, b)] = [wins_a, draws, losses_a]
        self._payoffs: dict[tuple[str, str], list[int]] = {}
        self._rng = random.Random(self.cfg.seed)
        self._snapshot_counter = 0
        self._anchor_id = anchor_id

    # ------------------------------------------------------------------ players
    @property
    def players(self) -> dict[str, LeaguePlayer]:
        """Mapping of player_id -> LeaguePlayer (read-only view recommended)."""
        return self._players

    def register_player(
        self,
        player_id: str,
        role: LeagueRole | str,
        *,
        checkpoint_path: str | os.PathLike | None = None,
        step_created: int = 0,
        parent_id: str | None = None,
        active: bool | None = None,
        elo: float | None = None,
        origin_role: LeagueRole | str | None = None,
        metadata: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> LeaguePlayer:
        """Register a new player or frozen snapshot in the league."""
        pid = str(player_id)
        if pid in self._players and not overwrite:
            raise ValueError(f"Player {pid!r} is already registered in the league")
        norm_role = _normalize_role(role)
        if active is None:
            active = norm_role != LeagueRole.PAST_SNAPSHOT
        norm_origin = _normalize_role(origin_role) if origin_role is not None else None
        if norm_role == LeagueRole.PAST_SNAPSHOT and norm_origin is None and parent_id in self._players:
            parent_role = self._players[parent_id].role
            if parent_role != LeagueRole.PAST_SNAPSHOT:
                norm_origin = parent_role

        player = LeaguePlayer(
            player_id=pid,
            role=norm_role,
            checkpoint_path=os.fspath(checkpoint_path) if checkpoint_path is not None else None,
            step_created=int(step_created),
            parent_id=parent_id,
            elo=float(self.cfg.anchor_elo if elo is None else elo),
            matches_played=0,
            active=bool(active),
            origin_role=norm_origin,
            metadata=dict(metadata) if metadata else {},
        )
        self._players[pid] = player
        if norm_role == LeagueRole.PAST_SNAPSHOT and len(self.list_players(role=LeagueRole.PAST_SNAPSHOT)) > self.cfg.max_snapshots:
            self.prune_snapshots(protected_ids={pid})
        return player

    def add_main(
        self,
        player_id: str = "main",
        *,
        checkpoint_path: str | os.PathLike | None = None,
        step: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> LeaguePlayer:
        """Register a Main agent."""
        return self.register_player(
            player_id,
            LeagueRole.MAIN,
            checkpoint_path=checkpoint_path,
            step_created=step,
            active=True,
            metadata=metadata,
        )

    def add_main_exploiter(
        self,
        player_id: str = "main_exploiter_0",
        *,
        parent_id: str | None = None,
        checkpoint_path: str | os.PathLike | None = None,
        step: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> LeaguePlayer:
        """Register a Main Exploiter targeting ``parent_id`` (or the current active Main agent)."""
        if parent_id is None:
            mains = self.list_players(role=LeagueRole.MAIN, active_only=True)
            parent_id = mains[0].player_id if mains else None
        return self.register_player(
            player_id,
            LeagueRole.MAIN_EXPLOITER,
            checkpoint_path=checkpoint_path,
            step_created=step,
            parent_id=parent_id,
            active=True,
            metadata=metadata,
        )

    def add_league_exploiter(
        self,
        player_id: str = "league_exploiter_0",
        *,
        checkpoint_path: str | os.PathLike | None = None,
        step: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> LeaguePlayer:
        """Register a League Exploiter targeting the entire league."""
        return self.register_player(
            player_id,
            LeagueRole.LEAGUE_EXPLOITER,
            checkpoint_path=checkpoint_path,
            step_created=step,
            active=True,
            metadata=metadata,
        )

    def add_snapshot(
        self,
        player_id: str,
        *,
        checkpoint_path: str | os.PathLike | None = None,
        step: int = 0,
        parent_id: str | None = None,
        origin_role: LeagueRole | str | None = None,
        elo: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> LeaguePlayer:
        """Register a frozen past snapshot directly into the league pool."""
        return self.register_player(
            player_id,
            LeagueRole.PAST_SNAPSHOT,
            checkpoint_path=checkpoint_path,
            step_created=step,
            parent_id=parent_id,
            active=False,
            elo=elo,
            origin_role=origin_role,
            metadata=metadata,
        )

    def get_player(self, player_id: str) -> LeaguePlayer:
        if player_id not in self._players:
            raise KeyError(f"Unknown league player {player_id!r}")
        return self._players[player_id]

    def list_players(
        self,
        *,
        role: LeagueRole | str | None = None,
        active_only: bool = False,
    ) -> list[LeaguePlayer]:
        norm_role = _normalize_role(role) if role is not None else None
        out: list[LeaguePlayer] = []
        for p in self._players.values():
            if norm_role is not None and p.role != norm_role:
                continue
            if active_only and not p.active:
                continue
            out.append(p)
        return out

    def _resolve_main_id(self, player: LeaguePlayer | None = None) -> str | None:
        if player is not None and player.parent_id in self._players:
            parent = self._players[player.parent_id]
            if parent.role == LeagueRole.MAIN and parent.active:
                return parent.player_id
        active_mains = self.list_players(role=LeagueRole.MAIN, active_only=True)
        if active_mains:
            return active_mains[0].player_id
        all_mains = self.list_players(role=LeagueRole.MAIN)
        if all_mains:
            return all_mains[0].player_id
        return None

    # ------------------------------------------------------------------ payoff matrix
    def record_match(
        self,
        player_a: str,
        player_b: str,
        wins_a: int = 0,
        draws: int = 0,
        losses_a: int = 0,
        *,
        recompute_elo: bool = True,
    ) -> None:
        """Record match outcomes ``(wins_a, draws, losses_a)`` for ``player_a`` vs ``player_b``."""
        pa = self.get_player(player_a)
        pb = self.get_player(player_b)
        w = int(wins_a)
        d = int(draws)
        l = int(losses_a)
        if w < 0 or d < 0 or l < 0:
            raise ValueError(f"Match counts must be non-negative, got ({w}, {d}, {l})")
        total = w + d + l
        if total == 0:
            return

        if player_a == player_b:
            rec = self._payoffs.setdefault((player_a, player_a), [0, 0, 0])
            rec[0] += w
            rec[1] += d
            rec[2] += l
            pa.matches_played += total
        else:
            rec_ab = self._payoffs.setdefault((player_a, player_b), [0, 0, 0])
            rec_ab[0] += w
            rec_ab[1] += d
            rec_ab[2] += l

            rec_ba = self._payoffs.setdefault((player_b, player_a), [0, 0, 0])
            rec_ba[0] += l
            rec_ba[1] += d
            rec_ba[2] += w

            pa.matches_played += total
            pb.matches_played += total

        if recompute_elo:
            self.recompute_elo()

    def record_result(
        self,
        winner_id: str,
        loser_id: str,
        *,
        draw: bool = False,
        recompute_elo: bool = True,
    ) -> None:
        """Record a single match win (or draw) between two players."""
        if draw:
            self.record_match(winner_id, loser_id, wins_a=0, draws=1, losses_a=0, recompute_elo=recompute_elo)
        else:
            self.record_match(winner_id, loser_id, wins_a=1, draws=0, losses_a=0, recompute_elo=recompute_elo)

    def record_goals(
        self,
        player_a: str,
        player_b: str,
        goals_a: float,
        goals_b: float,
        *,
        recompute_elo: bool = True,
    ) -> None:
        """Convert a match's goals (e.g. from ``PPO`` / ``OpponentPool``) into a win/draw/loss entry."""
        ga = float(goals_a)
        gb = float(goals_b)
        if ga > gb:
            self.record_match(player_a, player_b, wins_a=1, draws=0, losses_a=0, recompute_elo=recompute_elo)
        elif gb > ga:
            self.record_match(player_a, player_b, wins_a=0, draws=0, losses_a=1, recompute_elo=recompute_elo)
        else:
            self.record_match(player_a, player_b, wins_a=0, draws=1, losses_a=0, recompute_elo=recompute_elo)

    def get_record(self, player_a: str, player_b: str) -> tuple[int, int, int]:
        """Return ``(wins_a, draws, losses_a)`` for ``player_a`` against ``player_b``."""
        self.get_player(player_a)
        self.get_player(player_b)
        rec = self._payoffs.get((player_a, player_b))
        if rec is None:
            return (0, 0, 0)
        return (int(rec[0]), int(rec[1]), int(rec[2]))

    def get_win_rate(self, player_a: str, player_b: str, *, prior: float = 0.0) -> float:
        """Return ``player_a``'s win rate against ``player_b`` (draws count as 0.5).

        With ``prior > 0`` applies symmetric Laplace smoothing ``(score + prior) / (n + 2 * prior)``.
        Returns ``0.5`` when no matches have been played.
        """
        w, d, l = self.get_record(player_a, player_b)
        n = w + d + l
        score = w + 0.5 * d
        if prior > 0.0:
            return float((score + prior) / (n + 2.0 * prior))
        return float(score / n) if n > 0 else 0.5

    def _aggregate_record(self, player_id: str, opponent_ids: Iterable[str] | None = None) -> tuple[int, int, int]:
        opp_set = set(opponent_ids) if opponent_ids is not None else None
        wins = draws = losses = 0
        for (a, b), (w, d, l) in self._payoffs.items():
            if a != player_id or b == player_id:
                continue
            if opp_set is not None and b not in opp_set:
                continue
            wins += w
            draws += d
            losses += l
        return wins, draws, losses

    def _recount_matches_played(self) -> None:
        counts = {pid: 0 for pid in self._players}
        for (a, b), (w, d, l) in self._payoffs.items():
            if a in counts and b in counts:
                counts[a] += w + d + l
        for pid, c in counts.items():
            self._players[pid].matches_played = int(c)

    # ------------------------------------------------------------------ Bradley-Terry Elo
    def recompute_elo(self) -> dict[str, float]:
        """Recompute Bradley-Terry Elo ratings and standard errors from the payoff matrix."""
        ids = list(self._players.keys())
        n = len(ids)
        if n == 0:
            return {}
        if n == 1:
            p = self._players[ids[0]]
            p.elo = float(self.cfg.anchor_elo)
            p.elo_err = 0.0
            return {ids[0]: p.elo}

        idx = {pid: i for i, pid in enumerate(ids)}
        mat = [[0.0] * n for _ in range(n)]
        adj: list[set[int]] = [set() for _ in range(n)]
        for (a, b), (w, d, l) in self._payoffs.items():
            if a == b or a not in idx or b not in idx:
                continue
            tot = w + d + l
            if tot <= 0:
                continue
            ia, ib = idx[a], idx[b]
            mat[ia][ib] = float(w) + 0.5 * float(d)
            adj[ia].add(ib)
            adj[ib].add(ia)

        # Decompose into connected components so every component with matches gets consistent
        # Bradley-Terry ratings (isolated players keep anchor_elo and elo_err=None).
        visited = [False] * n
        components: list[list[int]] = []
        for i in range(n):
            if visited[i]:
                continue
            comp: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)
            comp.sort()
            components.append(comp)

        # Pick primary anchor index
        primary_anchor: int | None = None
        if self._anchor_id is not None and self._anchor_id in idx:
            primary_anchor = idx[self._anchor_id]
        else:
            # Anchor on the earliest player that belongs to the largest connected component
            non_trivial = [c for c in components if len(c) > 1]
            if non_trivial:
                largest = max(non_trivial, key=lambda c: (len(c), -c[0]))
                primary_anchor = largest[0]
            else:
                primary_anchor = 0

        for comp in components:
            if len(comp) == 1:
                i = comp[0]
                p = self._players[ids[i]]
                p.elo_err = 0.0 if i == primary_anchor else None
                continue

            sub_n = len(comp)
            sub_mat = [[mat[comp[r]][comp[c]] for c in range(sub_n)] for r in range(sub_n)]
            is_primary = primary_anchor in comp
            local_anchor = comp.index(primary_anchor) if is_primary else 0
            sub_ratings, sub_errs = compute_bradley_terry_elo(
                sub_mat,
                anchor=local_anchor,
                anchor_elo=self.cfg.anchor_elo,
            )
            for local_i, global_i in enumerate(comp):
                p = self._players[ids[global_i]]
                p.elo = float(sub_ratings[local_i])
                p.elo_err = _json_float(sub_errs[local_i]) if is_primary else None

        return {pid: self._players[pid].elo for pid in ids}

    # ------------------------------------------------------------------ PFSP & AlphaStar matchmaking
    def pfsp_weights(
        self,
        player_id: str,
        candidate_ids: Sequence[str],
        *,
        p: float | None = None,
        prior: float | None = None,
    ) -> list[float]:
        """Compute PFSP opponent weights ``max(1e-6, 1 - win_rate)^p`` for ``player_id``."""
        self.get_player(player_id)
        exp_p = self.cfg.pfsp_p if p is None else float(p)
        sm_prior = self.cfg.pfsp_prior if prior is None else float(prior)
        if exp_p < 0.0:
            raise ValueError(f"PFSP exponent p must be >= 0, got {exp_p}")
        weights: list[float] = []
        for cid in candidate_ids:
            wr = self.get_win_rate(player_id, cid, prior=sm_prior)
            w = max(1e-6, 1.0 - wr) ** exp_p if exp_p > 0.0 else 1.0
            weights.append(float(w))
        return weights

    def _normalize_weights(self, ids: Sequence[str], weights: Sequence[float]) -> dict[str, float]:
        if not ids:
            return {}
        total = sum(max(0.0, float(w)) for w in weights)
        if total <= 0.0:
            uniform = 1.0 / len(ids)
            return {cid: uniform for cid in ids}
        return {cid: max(0.0, float(w)) / total for cid, w in zip(ids, weights)}

    def _main_past_snapshots(self, main_id: str) -> list[str]:
        snaps: list[str] = []
        for p in self._players.values():
            if p.role != LeagueRole.PAST_SNAPSHOT:
                continue
            if p.origin_role == LeagueRole.MAIN or (p.origin_role is None and p.parent_id == main_id):
                snaps.append(p.player_id)
        return snaps

    def matchmaking_distribution(self, player_id: str) -> dict[str, float]:
        """Return exact AlphaStar opponent sampling probabilities ``{opponent_id: prob}``."""
        player = self.get_player(player_id)
        role = player.role

        if role == LeagueRole.MAIN:
            candidates = [pid for pid in self._players if pid != player_id]
            if not candidates:
                return {player_id: 1.0}

            dist: dict[str, float] = {}
            sp = self.cfg.self_play_prob
            hard_p = self.cfg.hard_opponent_prob
            pfsp_mass = max(0.0, 1.0 - sp - hard_p)

            if sp > 0.0:
                dist[player_id] = dist.get(player_id, 0.0) + sp

            # General PFSP over all past snapshots + exploiters
            if pfsp_mass > 0.0:
                pfsp_w = self.pfsp_weights(player_id, candidates)
                for cid, prob in self._normalize_weights(candidates, pfsp_w).items():
                    dist[cid] = dist.get(cid, 0.0) + pfsp_mass * prob

            # Hard-opponent safeguard: concentrate on opponents that beat main (win_rate < 0.5)
            if hard_p > 0.0:
                wrs = {cid: self.get_win_rate(player_id, cid, prior=self.cfg.pfsp_prior) for cid in candidates}
                hard_cands = [cid for cid in candidates if wrs[cid] < 0.5]
                if not hard_cands:
                    min_wr = min(wrs.values())
                    hard_cands = [cid for cid in candidates if wrs[cid] <= min_wr + 1e-6]
                hard_w = self.pfsp_weights(player_id, hard_cands)
                for cid, prob in self._normalize_weights(hard_cands, hard_w).items():
                    dist[cid] = dist.get(cid, 0.0) + hard_p * prob

            # Renormalize to guard against floating-point drift
            tot = sum(dist.values())
            return {k: v / tot for k, v in dist.items() if v > 0.0}

        if role == LeagueRole.MAIN_EXPLOITER:
            main_id = self._resolve_main_id(player)
            if main_id is None:
                others = [pid for pid in self._players if pid != player_id]
                if not others:
                    return {player_id: 1.0}
                return self._normalize_weights(others, self.pfsp_weights(player_id, others))

            w, d, l = self.get_record(player_id, main_id)
            tot_vs_main = w + d + l
            main_win_rate = (l + 0.5 * d) / tot_vs_main if tot_vs_main > 0 else 0.0
            main_snaps = self._main_past_snapshots(main_id)

            should_bootstrap = (
                tot_vs_main >= self.cfg.exploiter_bootstrap_min_matches
                and main_win_rate > self.cfg.exploiter_bootstrap_loss_threshold
                and len(main_snaps) > 0
                and self.cfg.exploiter_bootstrap_prob > 0.0
            )
            if not should_bootstrap:
                return {main_id: 1.0}

            boot_p = self.cfg.exploiter_bootstrap_prob
            dist = {main_id: 1.0 - boot_p}
            snap_w = self.pfsp_weights(player_id, main_snaps)
            for sid, prob in self._normalize_weights(main_snaps, snap_w).items():
                dist[sid] = dist.get(sid, 0.0) + boot_p * prob
            tot = sum(dist.values())
            return {k: v / tot for k, v in dist.items() if v > 0.0}

        if role == LeagueRole.LEAGUE_EXPLOITER:
            # PFSP over the entire league (all snapshots + main)
            candidates = [
                pid
                for pid, p in self._players.items()
                if pid != player_id and p.role in (LeagueRole.PAST_SNAPSHOT, LeagueRole.MAIN)
            ]
            if not candidates:
                candidates = [pid for pid in self._players if pid != player_id]
            if not candidates:
                return {player_id: 1.0}
            return self._normalize_weights(candidates, self.pfsp_weights(player_id, candidates))

        # PAST_SNAPSHOT fallback: PFSP over all other players
        others = [pid for pid in self._players if pid != player_id]
        if not others:
            return {player_id: 1.0}
        return self._normalize_weights(others, self.pfsp_weights(player_id, others))

    def sample_opponent(self, player_id: str, *, rng: random.Random | None = None) -> str:
        """Sample a single opponent ``player_id`` using AlphaStar matchmaking rules."""
        dist = self.matchmaking_distribution(player_id)
        opp_ids = list(dist.keys())
        probs = [dist[k] for k in opp_ids]
        gen = rng if rng is not None else self._rng
        return gen.choices(opp_ids, weights=probs, k=1)[0]

    def sample_opponents(self, player_id: str, k: int, *, rng: random.Random | None = None) -> list[str]:
        """Sample ``k`` opponent ``player_id``s with replacement using AlphaStar matchmaking rules."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        if k == 0:
            return []
        dist = self.matchmaking_distribution(player_id)
        opp_ids = list(dist.keys())
        probs = [dist[k_] for k_ in opp_ids]
        gen = rng if rng is not None else self._rng
        return gen.choices(opp_ids, weights=probs, k=k)

    def get_opponent_checkpoints(self, player_id: str) -> list[tuple[str, str | None, float]]:
        """Return ``[(opponent_id, checkpoint_path, prob), ...]`` sorted by sampling probability descending."""
        dist = self.matchmaking_distribution(player_id)
        items = [(oid, self._players[oid].checkpoint_path, prob) for oid, prob in dist.items()]
        items.sort(key=lambda t: (-t[2], t[0]))
        return items

    # ------------------------------------------------------------------ Exploiter lifecycle & snapshots
    def _exploiter_target_stats(self, player: LeaguePlayer) -> tuple[float, int, str]:
        """Return ``(win_rate, matches, target_label)`` for an exploiter."""
        if player.role == LeagueRole.MAIN_EXPLOITER:
            main_id = self._resolve_main_id(player)
            if main_id is None:
                return 0.0, 0, "none"
            w, d, l = self.get_record(player.player_id, main_id)
            tot = w + d + l
            wr = (w + 0.5 * d) / tot if tot > 0 else 0.0
            return float(wr), int(tot), main_id

        if player.role == LeagueRole.LEAGUE_EXPLOITER:
            league_targets = [
                pid
                for pid, p in self._players.items()
                if pid != player.player_id and p.role in (LeagueRole.PAST_SNAPSHOT, LeagueRole.MAIN)
            ]
            w, d, l = self._aggregate_record(player.player_id, league_targets or None)
            tot = w + d + l
            wr = (w + 0.5 * d) / tot if tot > 0 else 0.0
            return float(wr), int(tot), "league"

        return 0.0, 0, ""

    def should_snapshot_and_reset(self, exploiter_id: str, steps_trained: int) -> tuple[bool, str]:
        """Check whether an exploiter should be frozen into the league pool and reset.

        Returns ``(True, reason)`` when:
        - The exploiter has played at least ``exploiter_min_matches`` against its target and
          achieved at least ``exploiter_win_threshold`` win rate, OR
        - ``steps_trained >= exploiter_max_steps``.
        """
        player = self.get_player(exploiter_id)
        steps = int(steps_trained)
        player.steps_trained = max(player.steps_trained, steps)

        if player.role not in (LeagueRole.MAIN_EXPLOITER, LeagueRole.LEAGUE_EXPLOITER):
            return False, ""

        wr, matches, target = self._exploiter_target_stats(player)
        if matches >= self.cfg.exploiter_min_matches and wr >= self.cfg.exploiter_win_threshold:
            return (
                True,
                f"win_threshold_reached ({wr:.3f} >= {self.cfg.exploiter_win_threshold:.3f} "
                f"over {matches} matches vs {target})",
            )

        if steps >= self.cfg.exploiter_max_steps:
            return (
                True,
                f"max_steps_reached ({steps} >= {self.cfg.exploiter_max_steps})",
            )

        return False, ""

    def _make_snapshot_id(self, player_id: str, step: int) -> str:
        self._snapshot_counter += 1
        base = f"{player_id}_snap_{int(step)}"
        if base not in self._players:
            return base
        return f"{base}_{self._snapshot_counter}"

    def snapshot_player(
        self,
        player_id: str,
        checkpoint_path: str | os.PathLike | None,
        step: int,
        *,
        snapshot_id: str | None = None,
        reset_exploiter: bool = True,
    ) -> LeaguePlayer:
        """Freeze a copy of ``player_id`` into the league pool as a ``past_snapshot``.

        For ``main_exploiter`` and ``league_exploiter`` (when ``reset_exploiter=True``):
        - Transfers the exploiter's pairwise payoff records to the newly frozen snapshot so ``main``
          and the league immediately see the snapshot's true win rate and Elo.
        - Resets the exploiter's match tracking, ``steps_trained``, and increments ``generation``.
        """
        src = self.get_player(player_id)
        step_i = int(step)
        snap_id = snapshot_id or self._make_snapshot_id(player_id, step_i)
        if snap_id in self._players:
            raise ValueError(f"Snapshot id {snap_id!r} already exists in the league")

        origin = src.origin_role if src.role == LeagueRole.PAST_SNAPSHOT else src.role
        snap = LeaguePlayer(
            player_id=snap_id,
            role=LeagueRole.PAST_SNAPSHOT,
            checkpoint_path=os.fspath(checkpoint_path) if checkpoint_path is not None else None,
            step_created=step_i,
            parent_id=src.player_id,
            elo=src.elo,
            matches_played=0,
            active=False,
            elo_err=src.elo_err,
            steps_trained=0,
            generation=src.generation,
            origin_role=origin,
            metadata={"snapshot_of": src.player_id, "origin_role": origin.value if origin else None},
        )
        self._players[snap_id] = snap

        is_exploiter = src.role in (LeagueRole.MAIN_EXPLOITER, LeagueRole.LEAGUE_EXPLOITER)
        if is_exploiter and reset_exploiter:
            # Transfer exploiter payoff history to the frozen snapshot and reset exploiter tracking
            to_move = [
                (k, list(v))
                for k, v in self._payoffs.items()
                if k[0] == player_id or k[1] == player_id
            ]
            for (a, b), counts in to_move:
                del self._payoffs[(a, b)]
                if a == player_id and b == player_id:
                    continue
                new_a = snap_id if a == player_id else a
                new_b = snap_id if b == player_id else b
                self._payoffs[(new_a, new_b)] = counts

            src.matches_played = 0
            src.steps_trained = 0
            src.generation += 1
            src.step_created = step_i
            src.elo = float(self.cfg.anchor_elo)
            src.elo_err = None
            self._recount_matches_played()

        self.prune_snapshots(protected_ids={snap_id})
        self.recompute_elo()
        return snap

    def prune_snapshots(self, *, protected_ids: set[str] | None = None) -> list[str]:
        """Prune ``past_snapshot`` pool down to ``cfg.max_snapshots``, keeping strongest & diverse opponents."""
        snaps = self.list_players(role=LeagueRole.PAST_SNAPSHOT)
        limit = self.cfg.max_snapshots
        if len(snaps) <= limit:
            return []

        self.recompute_elo()
        protected = set(protected_ids or ())
        kept: list[str] = []
        kept_set: set[str] = set()

        def _keep(pid: str) -> None:
            if pid not in kept_set and len(kept) < limit:
                kept.append(pid)
                kept_set.add(pid)

        # 0. Honor explicitly protected snapshots (e.g. just created)
        for p in snaps:
            if p.player_id in protected:
                _keep(p.player_id)

        # 1. Keep strongest snapshots by Elo (half the pool budget, at least 1)
        by_elo = sorted(snaps, key=lambda p: (-p.elo, -p.step_created, p.player_id))
        top_quota = max(1, limit // 2)
        for p in by_elo[:top_quota]:
            _keep(p.player_id)

        # 2. Keep hardest counters against active main
        main_id = self._resolve_main_id()
        if main_id is not None and len(kept) < limit:
            played_vs_main = [
                p for p in snaps if sum(self.get_record(main_id, p.player_id)) > 0
            ]
            played_vs_main.sort(
                key=lambda p: (self.get_win_rate(main_id, p.player_id, prior=self.cfg.pfsp_prior), -p.elo, p.player_id)
            )
            hard_quota = max(1, limit // 4)
            added_hard = 0
            for p in played_vs_main:
                if added_hard >= hard_quota or len(kept) >= limit:
                    break
                if p.player_id not in kept_set:
                    _keep(p.player_id)
                    added_hard += 1

        # 3. Ensure origin_role diversity (best snapshot per origin role)
        if len(kept) < limit:
            seen_origins: set[LeagueRole | None] = {self._players[pid].origin_role for pid in kept}
            for p in by_elo:
                if len(kept) >= limit:
                    break
                if p.origin_role not in seen_origins:
                    _keep(p.player_id)
                    seen_origins.add(p.origin_role)

        # 4. Fill remaining slots via greedy farthest-point sampling in normalized (elo, step) space
        if len(kept) < limit:
            elos = [p.elo for p in snaps]
            steps = [float(p.step_created) for p in snaps]
            elo_min, elo_span = min(elos), max(elos) - min(elos)
            step_min, step_span = min(steps), max(steps) - min(steps)
            coords = {
                p.player_id: (
                    (p.elo - elo_min) / elo_span if elo_span > 1e-9 else 0.0,
                    (float(p.step_created) - step_min) / step_span if step_span > 1e-9 else 0.0,
                )
                for p in snaps
            }
            remaining = [p for p in by_elo if p.player_id not in kept_set]
            while len(kept) < limit and remaining:
                best_idx = 0
                best_score = (-1.0, -1.0)
                for i, cand in enumerate(remaining):
                    cx, cy = coords[cand.player_id]
                    if kept:
                        min_d = min(
                            math.hypot(cx - coords[k][0], cy - coords[k][1])
                            for k in kept
                            if k in coords
                        )
                    else:
                        min_d = 1.0
                    score = (min_d, coords[cand.player_id][0])
                    if score > best_score:
                        best_score = score
                        best_idx = i
                chosen = remaining.pop(best_idx)
                _keep(chosen.player_id)

        pruned = [p.player_id for p in snaps if p.player_id not in kept_set]
        if pruned:
            pruned_set = set(pruned)
            for pid in pruned:
                del self._players[pid]
            for key in [k for k in self._payoffs if k[0] in pruned_set or k[1] in pruned_set]:
                del self._payoffs[key]
            self._recount_matches_played()
            self.recompute_elo()
        return pruned

    # ------------------------------------------------------------------ Web UI summary & serialization
    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable leaderboard, payoff matrix, and active exploiter summary
        ready for the EclipseRL Web UI League tab."""
        self.recompute_elo()
        all_players = list(self._players.values())
        ordered = sorted(all_players, key=lambda p: (-p.elo, p.step_created, p.player_id))

        leaderboard: list[dict[str, Any]] = []
        checkpoints: list[dict[str, Any]] = []
        for rank, p in enumerate(ordered, start=1):
            w, d, l = self._aggregate_record(p.player_id)
            tot = w + d + l
            wr = (w + 0.5 * d) / tot if tot > 0 else 0.5
            elo_r = _json_float(p.elo, 2)
            err_r = _json_float(p.elo_err, 2)
            wr_r = round(float(wr), 6)

            entry = {
                "rank": rank,
                "player_id": p.player_id,
                "role": p.role.value,
                "origin_role": p.origin_role.value if p.origin_role is not None else None,
                "elo": elo_r,
                "elo_err": err_r,
                "matches_played": int(p.matches_played),
                "wins": int(w),
                "draws": int(d),
                "losses": int(l),
                "win_rate": wr_r,
                "step_created": int(p.step_created),
                "parent_id": p.parent_id,
                "checkpoint_path": p.checkpoint_path,
                "active": bool(p.active),
                "generation": int(p.generation),
            }
            leaderboard.append(entry)

            # EvalHarness / Web UI runner compatible checkpoint record
            checkpoints.append({
                "id": p.player_id,
                "name": p.player_id,
                "path": p.checkpoint_path,
                "step": int(p.step_created),
                "kind": p.role.value,
                "role": p.role.value,
                "active": bool(p.active),
                "elo": elo_r,
                "elo_err": err_r,
                "winrate": wr_r,
                "matches": int(tot),
                "wins": int(w),
                "losses": int(l),
                "draws": int(d),
                "eval": {
                    "winrate": wr_r,
                    "matches": int(tot),
                },
            })

        # Payoff matrix ordered by leaderboard ranking
        pid_order = [p.player_id for p in ordered]
        n = len(pid_order)
        win_rates: list[list[float | None]] = [[None] * n for _ in range(n)]
        matches_mat: list[list[int]] = [[0] * n for _ in range(n)]
        records_mat: list[list[list[int]]] = [[[0, 0, 0] for _ in range(n)] for _ in range(n)]
        matchups: list[dict[str, Any]] = []

        for i, a in enumerate(pid_order):
            for j, b in enumerate(pid_order):
                w, d, l = self.get_record(a, b)
                tot = w + d + l
                matches_mat[i][j] = tot
                records_mat[i][j] = [w, d, l]
                if tot > 0:
                    win_rates[i][j] = round(float((w + 0.5 * d) / tot), 6)
                if i < j and tot > 0:
                    wr_a = round(float((w + 0.5 * d) / tot), 6)
                    wr_b = round(float((l + 0.5 * d) / tot), 6)
                    matchups.append({
                        "agent_a": a,
                        "agent_b": b,
                        "matches": tot,
                        "wins_a": w,
                        "wins_b": l,
                        "draws": d,
                        "winrate_a": wr_a,
                        "winrate_b": wr_b,
                    })

        # Active exploiters status
        active_exploiters: list[dict[str, Any]] = []
        for p in all_players:
            if p.active and p.role in (LeagueRole.MAIN_EXPLOITER, LeagueRole.LEAGUE_EXPLOITER):
                wr, m_cnt, target = self._exploiter_target_stats(p)
                ready, reason = self.should_snapshot_and_reset(p.player_id, p.steps_trained)
                active_exploiters.append({
                    "player_id": p.player_id,
                    "role": p.role.value,
                    "parent_id": p.parent_id,
                    "target": target,
                    "elo": _json_float(p.elo, 2),
                    "elo_err": _json_float(p.elo_err, 2),
                    "matches_played": int(p.matches_played),
                    "target_matches": int(m_cnt),
                    "target_win_rate": round(float(wr), 6),
                    "steps_trained": int(p.steps_trained),
                    "generation": int(p.generation),
                    "win_threshold": self.cfg.exploiter_win_threshold,
                    "min_matches": self.cfg.exploiter_min_matches,
                    "max_steps": self.cfg.exploiter_max_steps,
                    "ready_to_snapshot": bool(ready),
                    "snapshot_reason": reason,
                })

        # Elo progression history ordered by step_created
        now_ts = _utc_now()
        step_ordered = sorted(
            enumerate(leaderboard),
            key=lambda kv: (kv[1]["step_created"], kv[0]),
        )
        elo_history = [
            {
                "step": item["step_created"],
                "id": item["player_id"],
                "name": item["player_id"],
                "role": item["role"],
                "elo": item["elo"],
                "elo_err": item["elo_err"],
                "winrate": item["win_rate"],
                "timestamp": now_ts,
            }
            for _, item in step_ordered
        ]

        counts = {
            "total": len(all_players),
            "active": sum(1 for p in all_players if p.active),
            LeagueRole.MAIN.value: sum(1 for p in all_players if p.role == LeagueRole.MAIN),
            LeagueRole.MAIN_EXPLOITER.value: sum(1 for p in all_players if p.role == LeagueRole.MAIN_EXPLOITER),
            LeagueRole.LEAGUE_EXPLOITER.value: sum(1 for p in all_players if p.role == LeagueRole.LEAGUE_EXPLOITER),
            LeagueRole.PAST_SNAPSHOT.value: sum(1 for p in all_players if p.role == LeagueRole.PAST_SNAPSHOT),
        }

        return {
            "version": 1,
            "updated_at": now_ts,
            "config": self.cfg.to_dict(),
            "counts": counts,
            "leaderboard": leaderboard,
            "active_exploiters": active_exploiters,
            "payoff_matrix": {
                "player_ids": pid_order,
                "win_rates": win_rates,
                "matches": matches_mat,
                "records": records_mat,
            },
            "checkpoints": checkpoints,
            "matchups": matchups,
            "elo_history": elo_history,
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize the complete league state to a plain JSON-compatible dictionary."""
        payoffs: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for (a, b), (w, d, l) in self._payoffs.items():
            if a == b:
                key = (a, a)
                if key in seen:
                    continue
                seen.add(key)
                payoffs.append({"a": a, "b": b, "wins": int(w), "draws": int(d), "losses": int(l)})
            else:
                canon = (a, b) if a < b else (b, a)
                if canon in seen:
                    continue
                seen.add(canon)
                cw, cd, cl = self._payoffs[canon]
                payoffs.append({"a": canon[0], "b": canon[1], "wins": int(cw), "draws": int(cd), "losses": int(cl)})
        return {
            "version": 1,
            "config": self.cfg.to_dict(),
            "players": [p.to_dict() for p in self._players.values()],
            "payoffs": payoffs,
            "snapshot_counter": int(self._snapshot_counter),
            "anchor_id": self._anchor_id,
        }

    def load_state_dict(self, state: dict[str, Any]) -> "LeagueManager":
        """Restore league configuration, players, and payoff matrix from ``state_dict()``."""
        if "config" in state and isinstance(state["config"], dict):
            self.cfg = LeagueConfig.from_dict(state["config"])
        self._players.clear()
        self._payoffs.clear()
        self._snapshot_counter = int(state.get("snapshot_counter", 0))
        self._anchor_id = state.get("anchor_id")

        for p_dict in state.get("players", []):
            player = LeaguePlayer.from_dict(p_dict)
            self._players[player.player_id] = player

        for rec in state.get("payoffs", []):
            a = str(rec["a"])
            b = str(rec["b"])
            if a not in self._players or b not in self._players:
                continue
            w = int(rec.get("wins", 0))
            d = int(rec.get("draws", 0))
            l = int(rec.get("losses", 0))
            if w + d + l <= 0:
                continue
            if a == b:
                self._payoffs[(a, a)] = [w, d, l]
            else:
                self._payoffs[(a, b)] = [w, d, l]
                self._payoffs[(b, a)] = [l, d, w]

        self._recount_matches_played()
        self.recompute_elo()
        return self

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "LeagueManager":
        """Construct a new ``LeagueManager`` from a serialized ``state_dict``."""
        mgr = cls()
        mgr.load_state_dict(state)
        return mgr

    def save_json(self, path: str | os.PathLike) -> Path:
        """Atomically save both full league state and Web UI summary to a strict JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.summary()
        payload["state"] = self.state_dict()
        tmp = target.with_suffix(target.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, target)
        return target

    def _load_json_instance(self, path: str | os.PathLike) -> "LeagueManager":
        with open(Path(path), "r", encoding="utf-8") as f:
            data = json.load(f)
        state = data["state"] if isinstance(data, dict) and "state" in data else data
        return self.load_state_dict(state)

    def _load_json_class(cls, path: str | os.PathLike) -> "LeagueManager":
        mgr = cls()
        return mgr._load_json_instance(path)

    load_json = _DualMethod(_load_json_instance, _load_json_class)
