"""GPU-resident replay state pool for loading, tagging, filtering, and sampling Rocket League snapshots.

Zero-copy GPU sampling directly compatible with `sim.set_state(states, mask=mask)` and `Env(..., starts=...)`.
"""
from __future__ import annotations

import os
from typing import Mapping, Sequence

import numpy as np
import torch

from .sim import BALL_W, CAR_W, N_PADS, State
from .starts import BACK_WALL_Y, Starts, swap_sides

STANDARD_TAGS: tuple[str, ...] = ("all", "kickoff", "aerial", "wall", "shot", "save")


def _infer_n_cars(state_dim: int) -> int | None:
    rem = state_dim - BALL_W - N_PADS
    if rem > 0 and rem % CAR_W == 0:
        return rem // CAR_W
    return None


def auto_tag_states(states: torch.Tensor, n_cars: int | None = None) -> dict[str, torch.Tensor]:
    """Classify Rocket League state snapshots `[N, state_dim]` into situation boolean masks.

    Returns a dict mapping each standard tag (`all`, `kickoff`, `aerial`, `wall`, `shot`, `save`)
    to a boolean tensor `[N]` on `states.device`.
    """
    n = states.shape[0]
    dev = states.device
    masks: dict[str, torch.Tensor] = {"all": torch.ones(n, dtype=torch.bool, device=dev)}
    nc = _infer_n_cars(states.shape[1]) if n_cars is None else int(n_cars)
    if nc is None or nc <= 0:
        for t in ("kickoff", "aerial", "wall", "shot", "save"):
            masks[t] = torch.zeros(n, dtype=torch.bool, device=dev)
        return masks

    s = State.from_tensor(states, nc)
    bp, bv = s.ball_pos, s.ball_vel

    # Kickoff: ball resting at midfield origin
    kickoff = (
        (bp[:, 0].abs() < 50.0)
        & (bp[:, 1].abs() < 50.0)
        & (bp[:, 2] < 130.0)
        & (bv.norm(dim=-1) < 50.0)
    )

    # Aerial: high ball or any car airborne high above the pitch
    car_high_air = ((s.car_pos[..., 2] >= 300.0) & (s.on_ground < 0.5)).any(dim=1)
    aerial = (bp[:, 2] >= 500.0) | car_high_air

    # Wall: ball elevated near side walls or back walls
    wall = (
        ((bp[:, 0].abs() >= 3300.0) & (bp[:, 2] >= 200.0))
        | ((bp[:, 1].abs() >= 4400.0) & (bp[:, 2] >= 200.0))
    )

    # Shot: ball moving quickly toward either goal mouth
    toward_orange = (bv[:, 1] >= 700.0) & (bp[:, 1] > -1500.0)
    toward_blue = (bv[:, 1] <= -700.0) & (bp[:, 1] < 1500.0)
    t_orange = ((BACK_WALL_Y - bp[:, 1]) / bv[:, 1].clamp_min(1.0)).clamp(0.0, 4.0)
    t_blue = ((-BACK_WALL_Y - bp[:, 1]) / bv[:, 1].clamp_max(-1.0)).clamp(0.0, 4.0)
    x_at_orange = (bp[:, 0] + bv[:, 0] * t_orange).abs()
    x_at_blue = (bp[:, 0] + bv[:, 0] * t_blue).abs()
    shot_orange = toward_orange & (x_at_orange < 1200.0)
    shot_blue = toward_blue & (x_at_blue < 1200.0)
    shot = shot_orange | shot_blue

    # Save: ball threatening a goal close to the goal line with a defending car in the defensive third
    blue_def = ((s.team < 0.5) & (s.car_pos[..., 1] < -2800.0)).any(dim=1)
    orange_def = ((s.team >= 0.5) & (s.car_pos[..., 1] > 2800.0)).any(dim=1)
    save_blue = (bp[:, 1] <= -3000.0) & (bv[:, 1] < -200.0) & (bp[:, 0].abs() < 2200.0) & blue_def
    save_orange = (bp[:, 1] >= 3000.0) & (bv[:, 1] > 200.0) & (bp[:, 0].abs() < 2200.0) & orange_def
    save = save_blue | save_orange

    masks["kickoff"] = kickoff
    masks["aerial"] = aerial
    masks["wall"] = wall
    masks["shot"] = shot
    masks["save"] = save
    return masks


class ReplayStartPool:
    """GPU-resident pool of Rocket League state snapshots (`[N, state_dim]`) with tag filtering and zero-copy sampling.

    Loads from `.npz`, `.pt` / `.pth`, or raw tensors/arrays, or harvests directly from a `Sim` via
    `ReplayStartPool.from_sim_rollout(sim, n_samples)`.
    """

    def __init__(
        self,
        states: torch.Tensor | np.ndarray,
        tags: Sequence[str] | Sequence[Sequence[str]] | Mapping[str, torch.Tensor | np.ndarray] | None = None,
        device: str | torch.device = "cuda",
        n_cars: int | None = None,
        auto_tag: bool = True,
    ):
        self.device = torch.device(device)
        t = torch.as_tensor(states, dtype=torch.float32)
        if t.ndim != 2 or t.shape[0] == 0:
            raise ValueError(f"Expected 2D non-empty states [N, state_dim], got {tuple(t.shape)}")
        if not bool(torch.isfinite(t).all()):
            raise ValueError("ReplayStartPool states contain NaN or Inf")
        self.states: torch.Tensor = t.to(device=self.device, dtype=torch.float32).contiguous()
        self.state_dim: int = int(self.states.shape[1])
        self.n_cars: int | None = _infer_n_cars(self.state_dim) if n_cars is None else int(n_cars)

        n = self.states.shape[0]
        tag_masks: dict[str, torch.Tensor] = {"all": torch.ones(n, dtype=torch.bool, device=self.device)}
        if auto_tag:
            tag_masks.update(auto_tag_states(self.states, self.n_cars))

        if tags is not None:
            user_masks = self._parse_tags(tags, n, self.device)
            for k, m in user_masks.items():
                if k in tag_masks and auto_tag and k != "all":
                    tag_masks[k] = tag_masks[k] | m
                else:
                    tag_masks[k] = m
        tag_masks["all"] = torch.ones(n, dtype=torch.bool, device=self.device)

        self._tag_masks: dict[str, torch.Tensor] = tag_masks
        self._tag_indices: dict[str, torch.Tensor] = {
            k: m.nonzero(as_tuple=False).flatten().to(torch.long).contiguous()
            for k, m in tag_masks.items()
        }

    @staticmethod
    def _parse_tags(tags, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        if isinstance(tags, Mapping):
            for k, v in tags.items():
                arr = torch.as_tensor(v, device=device)
                if arr.dtype == torch.bool and arr.shape == (n,):
                    out[str(k)] = arr
                else:
                    mask = torch.zeros(n, dtype=torch.bool, device=device)
                    if arr.numel() > 0:
                        mask[arr.long()] = True
                    out[str(k)] = mask
            return out

        if isinstance(tags, np.ndarray):
            tags = tags.tolist()
        if len(tags) != n:
            raise ValueError(f"Expected {n} tag entries, got {len(tags)}")

        buckets: dict[str, list[int]] = {}
        for i, item in enumerate(tags):
            if isinstance(item, str):
                for part in (p.strip() for p in item.split(",") if p.strip()):
                    buckets.setdefault(part, []).append(i)
            elif isinstance(item, (list, tuple, set)):
                for part in item:
                    buckets.setdefault(str(part).strip(), []).append(i)
            else:
                buckets.setdefault(str(item), []).append(i)

        for k, idxs in buckets.items():
            mask = torch.zeros(n, dtype=torch.bool, device=device)
            mask[torch.tensor(idxs, dtype=torch.long, device=device)] = True
            out[k] = mask
        return out

    @classmethod
    def from_tensor(
        cls,
        states: torch.Tensor | np.ndarray,
        tags=None,
        device: str | torch.device | None = None,
        n_cars: int | None = None,
        auto_tag: bool = True,
    ) -> "ReplayStartPool":
        dev = states.device if (device is None and isinstance(states, torch.Tensor)) else (device or "cuda")
        return cls(states, tags=tags, device=dev, n_cars=n_cars, auto_tag=auto_tag)

    @classmethod
    def load(
        cls,
        path: str,
        device: str | torch.device = "cuda",
        n_cars: int | None = None,
        auto_tag: bool = True,
    ) -> "ReplayStartPool":
        """Load state snapshots from `.npz` or `.pt`/`.pth` into a GPU-resident pool."""
        ext = os.path.splitext(path)[1].lower()
        if ext == ".npz":
            with np.load(path, allow_pickle=True) as data:
                if "states" in data:
                    states = data["states"]
                elif "state" in data:
                    states = data["state"]
                else:
                    keys = list(data.files)
                    if not keys:
                        raise ValueError(f"{path} contains no arrays")
                    states = data[keys[0]]
                tags = None
                if "tags" in data:
                    tags = data["tags"]
                elif "labels" in data:
                    tags = data["labels"]
                else:
                    tag_dict = {k[4:]: data[k] for k in data.files if k.startswith("tag_")}
                    if tag_dict:
                        tags = tag_dict
            return cls(states, tags=tags, device=device, n_cars=n_cars, auto_tag=auto_tag)

        if ext in (".pt", ".pth"):
            obj = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(obj, torch.Tensor):
                return cls(obj, device=device, n_cars=n_cars, auto_tag=auto_tag)
            if isinstance(obj, Mapping):
                states = obj.get("states", obj.get("state"))
                if states is None:
                    raise ValueError(f"{path} dict must contain 'states' tensor")
                tags = obj.get("tags", obj.get("tag_masks", obj.get("labels")))
                return cls(states, tags=tags, device=device, n_cars=n_cars, auto_tag=auto_tag)
            raise ValueError(f"Unsupported .pt payload type {type(obj).__name__}")

        raise ValueError(f"Unsupported file extension {ext!r}; expected '.npz', '.pt', or '.pth'")

    def save(self, path: str) -> None:
        """Persist states and tag masks to `.pt` or `.npz`."""
        ext = os.path.splitext(path)[1].lower()
        states_cpu = self.states.detach().cpu()
        masks_cpu = {k: v.detach().cpu() for k, v in self._tag_masks.items() if k != "all"}
        if ext in (".pt", ".pth"):
            torch.save({"states": states_cpu, "tags": masks_cpu, "n_cars": self.n_cars}, path)
            return
        if ext == ".npz":
            payload = {"states": states_cpu.numpy()}
            for k, v in masks_cpu.items():
                payload[f"tag_{k}"] = v.numpy()
            np.savez_compressed(path, **payload)
            return
        raise ValueError(f"Unsupported file extension {ext!r}; expected '.npz', '.pt', or '.pth'")

    @classmethod
    @torch.no_grad()
    def from_sim_rollout(
        cls,
        sim,
        n_samples: int,
        policy=None,
        steps_between: int = 8,
        seed: int | None = None,
        include_situations: bool = True,
        auto_tag: bool = True,
        device: str | torch.device | None = None,
    ) -> "ReplayStartPool":
        """Harvest `n_samples` diverse Rocket League state snapshots directly from a `Sim` rollout."""
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        sim_dev = sim.device
        out_dev = sim_dev if device is None else torch.device(device)
        gen = torch.Generator(device=sim_dev)
        if seed is not None:
            gen.manual_seed(int(seed))

        collected: list[torch.Tensor] = []
        total = 0

        # Seed initial batch with kickoff + built-in situations for guaranteed diversity across tags
        sim.reset()
        collected.append(sim.state.clone())
        total += sim.n_sims

        if include_situations and total < n_samples and sim.n_cars % 2 == 0:
            starts = Starts(pool=sim.n_sims, air=0.25, wall=0.25, shot=0.25, random=0.25)
            init_states = starts.build(sim.n_cars, sim_dev)
            sim.set_state(init_states)
            collected.append(sim.state.clone())
            total += sim.n_sims

        step_stride = max(1, int(steps_between))
        max_rounds = max(4, (n_samples // max(1, sim.n_sims) + 2) * 2)
        for r in range(max_rounds):
            if total >= n_samples:
                break
            for _ in range(step_stride):
                if policy is not None:
                    ctl = policy(sim.view())
                else:
                    # Diverse randomized controls (driving, turning, boosting, jumping, aerials)
                    ctl = torch.empty((sim.n_sims, sim.n_cars, 8), device=sim_dev, dtype=torch.float32)
                    ctl[..., 0] = torch.randint(-1, 2, (sim.n_sims, sim.n_cars), device=sim_dev, generator=gen).float()
                    ctl[..., 1:5] = torch.empty((sim.n_sims, sim.n_cars, 4), device=sim_dev).uniform_(-1.0, 1.0, generator=gen)
                    ctl[..., 5] = (torch.rand((sim.n_sims, sim.n_cars), device=sim_dev, generator=gen) < 0.15).float()
                    ctl[..., 6] = (torch.rand((sim.n_sims, sim.n_cars), device=sim_dev, generator=gen) < 0.45).float()
                    ctl[..., 7] = (torch.rand((sim.n_sims, sim.n_cars), device=sim_dev, generator=gen) < 0.10).float()
                sim.step(ctl)
            sim.export()
            snap = sim.state.clone()
            finite = torch.isfinite(snap).all(dim=1)
            snap = snap[finite]
            if snap.shape[0] > 0:
                collected.append(snap)
                total += snap.shape[0]
            # Periodically mix in fresh kickoffs so the pool spans both kickoff and mid-play states
            if (r + 1) % 4 == 0 and total < n_samples:
                sim.reset()

        all_states = torch.cat(collected, dim=0)
        if all_states.shape[0] > n_samples:
            perm = torch.randperm(all_states.shape[0], device=sim_dev, generator=gen)[:n_samples]
            all_states = all_states.index_select(0, perm)

        return cls(all_states, device=out_dev, n_cars=sim.n_cars, auto_tag=auto_tag)

    def __len__(self) -> int:
        return int(self.states.shape[0])

    @property
    def tags(self) -> tuple[str, ...]:
        return tuple(k for k, idx in self._tag_indices.items() if idx.numel() > 0)

    def tag_counts(self) -> dict[str, int]:
        return {k: int(idx.numel()) for k, idx in self._tag_indices.items()}

    def _indices_for(self, tag: str) -> torch.Tensor:
        if tag not in self._tag_indices:
            raise KeyError(f"Unknown tag {tag!r}; available tags: {list(self._tag_indices)}")
        idx = self._tag_indices[tag]
        if idx.numel() == 0:
            raise ValueError(f"Tag {tag!r} has 0 matching states in this pool")
        return idx

    def filter(self, tag: str) -> "ReplayStartPool":
        """Return a new `ReplayStartPool` containing only states matching `tag`."""
        idx = self._indices_for(tag)
        sub_states = self.states.index_select(0, idx)
        sub_masks = {k: m.index_select(0, idx) for k, m in self._tag_masks.items() if k != "all"}
        return ReplayStartPool(sub_states, tags=sub_masks, device=self.device, n_cars=self.n_cars, auto_tag=False)

    def to(self, device: str | torch.device) -> "ReplayStartPool":
        dev = torch.device(device)
        if dev == self.device:
            return self
        masks = {k: m.to(dev) for k, m in self._tag_masks.items() if k != "all"}
        return ReplayStartPool(self.states.to(dev), tags=masks, device=dev, n_cars=self.n_cars, auto_tag=False)

    def sample(
        self,
        n_sims: int,
        device: str | torch.device | None = None,
        tag: str = "all",
        swap_prob: float = 0.0,
    ) -> torch.Tensor:
        """Zero-copy GPU random sample `[n_sims, state_dim]` compatible with `sim.set_state(states, mask=mask)`."""
        idx_pool = self._indices_for(tag)
        pick = torch.randint(idx_pool.numel(), (int(n_sims),), device=self.device)
        rows = idx_pool.index_select(0, pick)
        out = self.states.index_select(0, rows)
        if swap_prob > 0.0 and self.n_cars is not None and self.n_cars % 2 == 0:
            swap = torch.rand((int(n_sims), 1), device=self.device) < float(swap_prob)
            out = torch.where(swap, swap_sides(out, self.n_cars), out)
        if device is not None and torch.device(device) != self.device:
            out = out.to(device=device)
        return out

    def apply_to_sim(
        self,
        sim,
        mask: torch.Tensor | None = None,
        tag: str = "all",
        swap_prob: float = 0.0,
    ):
        """Sample states for `sim` and write them directly via `sim.set_state(states, mask=mask)`."""
        states = self.sample(sim.n_sims, device=sim.device, tag=tag, swap_prob=swap_prob)
        return sim.set_state(states, mask=mask)

    def as_starts(self, share: float = 0.5, tag: str = "all", pool: int | None = None) -> Starts:
        """Convert this pool (or a filtered tag subset) into a `Starts` object for `Env(..., starts=...)`."""
        idx = self._indices_for(tag)
        sub = self.states.index_select(0, idx)
        pool_sz = int(sub.shape[0]) if pool is None else int(pool)
        return Starts(pool=pool_sz, replay=(float(share), sub))
