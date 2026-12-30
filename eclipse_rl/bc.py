"""Behavioral Cloning (BC) pretraining and BC KL-Anchor regularization for EclipseRL v3.1.

Provides:
- `ReplayDataset`: loads `(obs, actions, optional weights/masks/dones)` from `.npz`, `.jsonl`, `.pt`,
  or in-memory arrays/tensors/dicts, with optional GPU preloading, symmetry augmentation (`flip_fn`),
  raw 8/9-dim control -> discrete index mapping via EclipseRL action parsers, and deterministic train/val splits.
- `BCConfig` & `BehavioralCloning`: supervised BC trainer supporting `LookupTableAction`, `RumbleAction`,
  `MultiDiscreteAction`, and `ContinuousAction`, as well as both `ActorCritic` and `GRUActorCritic`
  (single-step and sequence minibatches), BF16/FP16 AMP, AdamW/Adam/Muon (`MuonWithAuxAdam`),
  cosine LR schedule, label smoothing, gradient clipping, and 100% `PPO.load()`-compatible checkpoints.
- `BCAnchor` & `bc_kl_loss`: frozen anchor policy loader and exact `KL(pi_current || pi_anchor)`
  regularization for categorical discrete, factored multi-discrete, and diagonal Gaussian policies.
"""
from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import ContinuousAction, MultiDiscreteAction, RumbleAction
from .env import LookupTableAction
from .optim import MuonWithAuxAdam
from .ppo import ActorCritic, PPOConfig
from .recurrent import GRUActorCritic

_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_DEFAULT_CONT_LOG_STD_MIN = -5.0
_DEFAULT_CONT_LOG_STD_MAX = 2.0


# ------------------------------------------------------------------------------ action helpers
def infer_action_type(action_parser=None) -> str:
    """Return canonical BC/KL action type: `'discrete'`, `'multi_discrete'`, or `'continuous'`."""
    if action_parser is None or isinstance(action_parser, LookupTableAction):
        return "discrete"
    if isinstance(action_parser, ContinuousAction):
        return "continuous"
    if isinstance(action_parser, MultiDiscreteAction):
        return "multi_discrete"
    if isinstance(action_parser, RumbleAction):
        return "multi_discrete" if action_parser.factored else "discrete"
    if hasattr(action_parser, "branch_sizes") and len(getattr(action_parser, "branch_sizes")) > 1:
        return "multi_discrete"
    return "discrete"


def _branch_sizes_for(action_parser=None, branch_sizes: Sequence[int] | None = None) -> tuple[int, ...]:
    if branch_sizes is not None:
        return tuple(int(s) for s in branch_sizes)
    if action_parser is not None and hasattr(action_parser, "branch_sizes"):
        return tuple(int(s) for s in action_parser.branch_sizes)
    raise ValueError("multi_discrete requires `branch_sizes` or an action_parser exposing `.branch_sizes`")


def controls_to_action_indices(
    controls: torch.Tensor | np.ndarray,
    action_parser,
    *,
    chunk_size: int = 16384,
) -> torch.Tensor:
    """Map raw simulator controls `[..., 8]` or `[..., 9]` to the target action space of `action_parser`.

    - `LookupTableAction`: nearest L2 row in the 90-entry table -> int64 `[...]`.
    - `MultiDiscreteAction`: nearest discrete choice per branch -> int64 `[..., n_branches]`.
    - `RumbleAction`: maps base 8-dim controls via `action_parser.base` and channel 8 (`> 0.5`) to `use_item`.
      - `factored=True` -> int64 `[..., n_branches]` (`[..., 2]` for LookupTable base, `[..., 9]` for MultiDiscrete base).
      - `factored=False` -> flat int64 `[...]` in `0 .. 2 * base.n - 1`.
    - `ContinuousAction`: returns float32 `[..., action_dim]` in `[-1, 1]`, mapping `[0, 1]` binary channels
      (`jump, boost, handbrake`) to `[-1, 1]` via `2 * c - 1` when they appear to be in `[0, 1]`.
    """
    ctl = torch.as_tensor(controls, dtype=torch.float32)
    if ctl.ndim == 0:
        raise ValueError("controls must have at least 1 dimension")
    lead_shape = ctl.shape[:-1]
    c_dim = ctl.shape[-1]
    flat = ctl.reshape(-1, c_dim)

    if isinstance(action_parser, LookupTableAction):
        if c_dim < 8:
            raise ValueError(f"LookupTableAction expects >= 8 control channels, got {c_dim}")
        table = action_parser.table.to(device=flat.device, dtype=torch.float32)  # [90, 8]
        c8 = flat[:, :8]
        n = c8.shape[0]
        if n <= chunk_size:
            idx = torch.cdist(c8, table, p=2.0).argmin(dim=-1)
        else:
            out = torch.empty(n, dtype=torch.long, device=flat.device)
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                out[s:e] = torch.cdist(c8[s:e], table, p=2.0).argmin(dim=-1)
            idx = out
        return idx.reshape(lead_shape)

    if isinstance(action_parser, MultiDiscreteAction):
        n_b = action_parser.n_branches
        if c_dim < n_b:
            raise ValueError(f"MultiDiscreteAction expects >= {n_b} control channels, got {c_dim}")
        cols = []
        for i, vals in enumerate(action_parser.branch_values):
            v = torch.tensor(vals, dtype=torch.float32, device=flat.device)  # [K]
            cols.append((flat[:, i : i + 1] - v[None, :]).abs().argmin(dim=-1))
        return torch.stack(cols, dim=-1).reshape(*lead_shape, n_b)

    if isinstance(action_parser, RumbleAction):
        if c_dim < 8:
            raise ValueError(f"RumbleAction expects 8 or 9 control channels, got {c_dim}")
        base_idx = controls_to_action_indices(flat[:, :8], action_parser.base, chunk_size=chunk_size)
        if c_dim >= 9:
            use_item = (flat[:, 8] > 0.5).long()
        else:
            use_item = torch.zeros(flat.shape[0], dtype=torch.long, device=flat.device)
        if action_parser.factored:
            if isinstance(action_parser.base, MultiDiscreteAction):
                combined = torch.cat((base_idx, use_item.unsqueeze(-1)), dim=-1)
                return combined.reshape(*lead_shape, action_parser.n_branches)
            combined = torch.stack((base_idx, use_item), dim=-1)
            return combined.reshape(*lead_shape, 2)
        flat_idx = base_idx + use_item * int(action_parser.base.n)
        return flat_idx.reshape(lead_shape)

    if isinstance(action_parser, ContinuousAction):
        d = action_parser.action_dim
        if c_dim < d:
            raise ValueError(f"ContinuousAction expects >= {d} control channels, got {c_dim}")
        out = flat[:, :d].clone()
        a_dim = action_parser.analog_dims
        out[:, :a_dim].clamp_(-1.0, 1.0)
        if action_parser.binary_dims > 0:
            bins = out[:, a_dim:]
            if bins.numel() > 0 and bins.min() >= 0.0 and bins.max() <= 1.0:
                bins = bins * 2.0 - 1.0
            out[:, a_dim:] = bins.clamp(-1.0, 1.0)
        return out.reshape(*lead_shape, d)

    raise TypeError(f"Unsupported action_parser type {type(action_parser).__name__} for control mapping")


def _looks_like_raw_controls(actions: torch.Tensor, action_parser) -> bool:
    """Heuristic check for when `actions` contains raw 8/9-dim float controls for a discrete parser."""
    if action_parser is None or isinstance(action_parser, ContinuousAction):
        return False
    if actions.ndim < 2 or actions.shape[-1] not in (8, 9):
        return False
    if isinstance(action_parser, LookupTableAction):
        return True
    if isinstance(action_parser, RumbleAction):
        if not action_parser.factored:
            return True
        if not isinstance(action_parser.base, MultiDiscreteAction):
            return True
        # MultiDiscrete base with factored Rumble expects 9 integer branch indices vs float controls
        return actions.is_floating_point()
    if isinstance(action_parser, MultiDiscreteAction):
        return actions.is_floating_point()
    return False


# ------------------------------------------------------------------------------ ReplayDataset
class ReplayDataset:
    """In-memory / GPU-preloadable Behavioral Cloning dataset.

    Stores `(obs, actions)` plus optional `weights`, `masks` (per-sample `[N]` / `[N, T]` or
    per-logit valid-action `[N, n_logits]` boolean masks), and `dones` (`[N, T]` for sequence BC).

    Args:
        obs: `[N, obs_dim]` (single-step) or `[N_seq, T, obs_dim]` (sequences).
        actions: Discrete indices `[N]` / `[N, T]`, multi-discrete indices `[N, B]` / `[N, T, B]`,
            continuous actions `[N, D]` / `[N, T, D]`, or raw 8/9-dim controls when `action_parser` is set.
        weights: Optional non-negative per-sample weights `[N]` or `[N, T]`.
        masks: Optional boolean/float mask — either per-sample `[N]` / `[N, T]` or per-logit
            action-validity mask `[N, n_logits]` / `[N, T, n_logits]` (`True`/1 = valid).
        dones: Optional episode reset mask `[N]` or `[N, T]` (used by `GRUActorCritic` on 3D sequences).
        device: Target storage device (`"cpu"` or `"cuda"` for zero-copy VRAM preloading).
        action_parser: Optional EclipseRL action parser used to map raw controls and infer action dtype.
        from_controls: Force mapping `actions` as raw controls via `controls_to_action_indices`.
        flip_fn: Optional symmetry augmentation callable `(obs, actions) -> (flipped_obs, flipped_actions)`.
        flip_prob: Probability of applying `flip_fn` per sample during training batches (default 0.5).
    """

    def __init__(
        self,
        obs: torch.Tensor | np.ndarray | Sequence,
        actions: torch.Tensor | np.ndarray | Sequence,
        weights: torch.Tensor | np.ndarray | Sequence | None = None,
        masks: torch.Tensor | np.ndarray | Sequence | None = None,
        dones: torch.Tensor | np.ndarray | Sequence | None = None,
        *,
        device: str | torch.device = "cpu",
        action_parser=None,
        from_controls: bool = False,
        flip_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        flip_prob: float = 0.5,
        obs_dtype: torch.dtype = torch.float32,
    ):
        self.device = torch.device(device)
        obs_t = torch.as_tensor(obs, dtype=obs_dtype)
        if obs_t.ndim not in (2, 3):
            raise ValueError(f"Expected 2D [N, D] or 3D [N, T, D] obs, got shape {tuple(obs_t.shape)}")

        act_t = torch.as_tensor(actions)
        if action_parser is not None and (from_controls or _looks_like_raw_controls(act_t, action_parser)):
            act_t = controls_to_action_indices(act_t, action_parser)
        else:
            atype = infer_action_type(action_parser) if action_parser is not None else (
                "continuous" if act_t.is_floating_point() else "discrete"
            )
            if atype == "continuous":
                act_t = act_t.to(dtype=torch.float32)
            else:
                act_t = act_t.to(dtype=torch.long)

        if obs_t.shape[0] != act_t.shape[0]:
            raise ValueError(f"obs length ({obs_t.shape[0]}) != actions length ({act_t.shape[0]})")
        if obs_t.ndim == 3 and (act_t.ndim < 2 or obs_t.shape[1] != act_t.shape[1]):
            raise ValueError(f"Sequence shapes mismatch: obs {tuple(obs_t.shape)} vs actions {tuple(act_t.shape)}")

        self.obs: torch.Tensor = obs_t.to(self.device)
        self.actions: torch.Tensor = act_t.to(self.device)
        self.weights: torch.Tensor | None = (
            torch.as_tensor(weights, dtype=torch.float32).to(self.device) if weights is not None else None
        )
        if self.weights is not None and self.weights.shape != obs_t.shape[:-1]:
            raise ValueError(f"Expected weights shape {tuple(obs_t.shape[:-1])}, got {tuple(self.weights.shape)}")

        if masks is not None:
            m_raw = torch.as_tensor(masks)
            m_t = m_raw if m_raw.dtype == torch.bool else (m_raw > 0.5)
            if m_t.shape[: obs_t.ndim - 1] != obs_t.shape[:-1]:
                raise ValueError(f"masks leading shape {tuple(m_t.shape)} does not match obs {tuple(obs_t.shape[:-1])}")
            self.masks: torch.Tensor | None = m_t.to(self.device)
        else:
            self.masks = None

        if dones is not None:
            d_raw = torch.as_tensor(dones)
            d_t = d_raw.to(dtype=torch.float32) if d_raw.dtype != torch.bool else d_raw.float()
            if d_t.shape != obs_t.shape[:-1]:
                raise ValueError(f"Expected dones shape {tuple(obs_t.shape[:-1])}, got {tuple(d_t.shape)}")
            self.dones: torch.Tensor | None = d_t.to(self.device)
        else:
            self.dones = None

        self.flip_fn = flip_fn
        self.flip_prob = float(flip_prob)

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    @property
    def obs_size(self) -> int:
        return int(self.obs.shape[-1])

    @property
    def is_sequence(self) -> bool:
        return self.obs.ndim == 3

    def __getitem__(self, idx) -> dict[str, torch.Tensor]:
        item = {"obs": self.obs[idx], "actions": self.actions[idx]}
        if self.weights is not None:
            item["weights"] = self.weights[idx]
        if self.masks is not None:
            item["masks"] = self.masks[idx]
        if self.dones is not None:
            item["dones"] = self.dones[idx]
        return item

    def to(self, device: str | torch.device) -> ReplayDataset:
        """Move dataset tensors to `device` (e.g. `'cuda'` for VRAM-resident BC epochs)."""
        dev = torch.device(device)
        if dev == self.device:
            return self
        return ReplayDataset(
            self.obs.to(dev),
            self.actions.to(dev),
            weights=self.weights.to(dev) if self.weights is not None else None,
            masks=self.masks.to(dev) if self.masks is not None else None,
            dones=self.dones.to(dev) if self.dones is not None else None,
            device=dev,
            flip_fn=self.flip_fn,
            flip_prob=self.flip_prob,
            obs_dtype=self.obs.dtype,
        )

    def split(self, val_frac: float = 0.05, seed: int = 0) -> tuple[ReplayDataset, ReplayDataset]:
        """Deterministically split into `(train_ds, val_ds)`. Validation split disables `flip_fn`."""
        n = len(self)
        if not 0.0 <= val_frac < 1.0:
            raise ValueError(f"val_frac must be in [0.0, 1.0), got {val_frac}")
        if n == 0 or val_frac == 0.0:
            empty_idx = torch.empty(0, dtype=torch.long, device=self.device)
            return self, self._subset(empty_idx, keep_flip=False)
        n_val = max(1, int(round(n * val_frac))) if n >= 2 else 0
        n_val = min(n_val, n - 1) if n >= 2 else 0
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        perm = torch.randperm(n, generator=gen).to(self.device)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
        return self._subset(train_idx, keep_flip=True), self._subset(val_idx, keep_flip=False)

    def _subset(self, idx: torch.Tensor, *, keep_flip: bool) -> ReplayDataset:
        return ReplayDataset(
            self.obs.index_select(0, idx),
            self.actions.index_select(0, idx),
            weights=self.weights.index_select(0, idx) if self.weights is not None else None,
            masks=self.masks.index_select(0, idx) if self.masks is not None else None,
            dones=self.dones.index_select(0, idx) if self.dones is not None else None,
            device=self.device,
            flip_fn=self.flip_fn if keep_flip else None,
            flip_prob=self.flip_prob if keep_flip else 0.0,
            obs_dtype=self.obs.dtype,
        )

    def batch(
        self,
        indices: torch.Tensor,
        *,
        device: torch.device | None = None,
        apply_flip: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Gather a minibatch by index, move to `device` if needed, and optionally apply `flip_fn`."""
        idx = indices.to(self.device, non_blocking=True)
        obs = self.obs.index_select(0, idx)
        act = self.actions.index_select(0, idx)
        w = self.weights.index_select(0, idx) if self.weights is not None else None
        m = self.masks.index_select(0, idx) if self.masks is not None else None
        d = self.dones.index_select(0, idx) if self.dones is not None else None

        if device is not None and device != self.device:
            nb = device.type == "cuda"
            obs = obs.to(device, non_blocking=nb)
            act = act.to(device, non_blocking=nb)
            if w is not None:
                w = w.to(device, non_blocking=nb)
            if m is not None:
                m = m.to(device, non_blocking=nb)
            if d is not None:
                d = d.to(device, non_blocking=nb)

        if apply_flip and self.flip_fn is not None and self.flip_prob > 0.0 and obs.shape[0] > 0:
            if self.flip_prob >= 1.0:
                obs, act = self.flip_fn(obs, act)
            else:
                f_obs, f_act = self.flip_fn(obs, act)
                flip_mask = torch.rand(obs.shape[0], device=obs.device) < self.flip_prob
                obs = torch.where(flip_mask.view(-1, *([1] * (obs.ndim - 1))), f_obs, obs)
                act = torch.where(flip_mask.view(-1, *([1] * (act.ndim - 1))), f_act, act)
        return obs, act, w, m, d

    @classmethod
    def from_dict(
        cls,
        data: Mapping,
        *,
        device: str | torch.device = "cpu",
        action_parser=None,
        flip_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        flip_prob: float = 0.5,
    ) -> ReplayDataset:
        """Build a `ReplayDataset` from an in-memory mapping (`obs`, `actions`/`action`/`controls`, ...)."""
        if "obs" not in data:
            raise KeyError("Dataset mapping must contain 'obs'")
        obs = data["obs"]
        from_controls = False
        if "actions" in data:
            actions = data["actions"]
        elif "action" in data:
            actions = data["action"]
        elif "controls" in data:
            actions = data["controls"]
            from_controls = True
        else:
            raise KeyError("Dataset mapping must contain 'actions', 'action', or 'controls'")

        weights = data.get("weights", data.get("weight"))
        masks = data.get("masks", data.get("mask"))
        dones = data.get("dones", data.get("done"))
        return cls(
            obs,
            actions,
            weights=weights,
            masks=masks,
            dones=dones,
            device=device,
            action_parser=action_parser,
            from_controls=from_controls,
            flip_fn=flip_fn,
            flip_prob=flip_prob,
        )

    @classmethod
    def from_npz(
        cls,
        path: str | os.PathLike,
        *,
        device: str | torch.device = "cpu",
        action_parser=None,
        flip_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        flip_prob: float = 0.5,
    ) -> ReplayDataset:
        """Load a `ReplayDataset` from a NumPy `.npz` archive (`obs`, `actions`/`controls`, optional `weights`/`masks`/`dones`)."""
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
        return cls.from_dict(data, device=device, action_parser=action_parser, flip_fn=flip_fn, flip_prob=flip_prob)

    @classmethod
    def from_jsonl(
        cls,
        path: str | os.PathLike,
        *,
        device: str | torch.device = "cpu",
        action_parser=None,
        flip_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        flip_prob: float = 0.5,
    ) -> ReplayDataset:
        """Load a `ReplayDataset` from a `.jsonl` file (one JSON object per line).

        Each line must provide `"obs"` and either `"action"`/`"actions"` or `"controls"` (raw 8/9-dim controls,
        automatically mapped to the discrete action space when `action_parser` is provided). Optional per-line
        keys: `"weight"`, `"mask"`, `"done"`.
        """
        obs_list = []
        act_list = []
        weights_list = []
        masks_list = []
        dones_list = []
        saw_controls = False
        has_w = has_m = has_d = False

        with open(path, "r", encoding="utf-8") as f:
            for line_no, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "obs" not in rec:
                    raise KeyError(f"{path}:{line_no}: missing 'obs' key")
                obs_list.append(rec["obs"])

                if "action" in rec:
                    act_list.append(rec["action"])
                elif "actions" in rec:
                    act_list.append(rec["actions"])
                elif "controls" in rec:
                    act_list.append(rec["controls"])
                    saw_controls = True
                else:
                    raise KeyError(f"{path}:{line_no}: missing 'action', 'actions', or 'controls' key")

                if "weight" in rec or "weights" in rec:
                    has_w = True
                    weights_list.append(rec.get("weight", rec.get("weights")))
                else:
                    weights_list.append(1.0)

                if "mask" in rec or "masks" in rec:
                    has_m = True
                    masks_list.append(rec.get("mask", rec.get("masks")))

                if "done" in rec or "dones" in rec:
                    has_d = True
                    dones_list.append(rec.get("done", rec.get("dones")))
                else:
                    dones_list.append(0.0)

        if not obs_list:
            raise ValueError(f"No records found in {path}")
        if has_m and len(masks_list) != len(obs_list):
            raise ValueError(f"{path}: 'mask' must be present on every line if used")

        return cls(
            np.asarray(obs_list, dtype=np.float32),
            np.asarray(act_list),
            weights=np.asarray(weights_list, dtype=np.float32) if has_w else None,
            masks=np.asarray(masks_list) if has_m else None,
            dones=np.asarray(dones_list, dtype=np.float32) if has_d else None,
            device=device,
            action_parser=action_parser,
            from_controls=saw_controls,
            flip_fn=flip_fn,
            flip_prob=flip_prob,
        )

    @classmethod
    def load(
        cls,
        source: str | os.PathLike | Mapping | ReplayDataset,
        *,
        device: str | torch.device = "cpu",
        action_parser=None,
        flip_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None,
        flip_prob: float = 0.5,
    ) -> ReplayDataset:
        """Dispatch loader accepting a `ReplayDataset`, dict, `.npz`, `.jsonl`, or `.pt`/`.pth` path."""
        if isinstance(source, ReplayDataset):
            return source.to(device)
        if isinstance(source, Mapping):
            return cls.from_dict(source, device=device, action_parser=action_parser, flip_fn=flip_fn, flip_prob=flip_prob)
        path_str = os.fspath(source)
        ext = os.path.splitext(path_str)[1].lower()
        if ext == ".npz":
            return cls.from_npz(path_str, device=device, action_parser=action_parser, flip_fn=flip_fn, flip_prob=flip_prob)
        if ext in (".jsonl", ".ndjson"):
            return cls.from_jsonl(path_str, device=device, action_parser=action_parser, flip_fn=flip_fn, flip_prob=flip_prob)
        if ext in (".pt", ".pth"):
            obj = torch.load(path_str, map_location="cpu", weights_only=True)
            if not isinstance(obj, Mapping):
                raise ValueError(f"Expected mapping in {path_str}, got {type(obj).__name__}")
            return cls.from_dict(obj, device=device, action_parser=action_parser, flip_fn=flip_fn, flip_prob=flip_prob)
        raise ValueError(f"Unsupported replay dataset format {ext!r}; expected .npz, .jsonl, or .pt")


# ------------------------------------------------------------------------------ model & optimizer helpers
def _forward_policy_logits(
    model: nn.Module,
    obs: torch.Tensor,
    dones: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run policy forward pass returning logits `[B, n_out]` or `[B, T, n_out]` for ActorCritic or GRUActorCritic."""
    if isinstance(model, GRUActorCritic):
        if obs.ndim == 3:
            obs_tb = obs.transpose(0, 1).contiguous()  # [T, B, D]
            done_tb = dones.transpose(0, 1).contiguous() if dones is not None else None
            logits_tb, _, _ = model.forward_sequence(obs_tb, done_seq=done_tb)
            return logits_tb.transpose(0, 1).contiguous()  # [B, T, n_actions]
        logits, _, _ = model.forward_step(obs)
        return logits

    if hasattr(model, "logits_and_value"):
        if obs.ndim == 3:
            B, T, D = obs.shape
            logits, _ = model.logits_and_value(obs.reshape(B * T, D), critic=False)
            return logits.reshape(B, T, -1)
        logits, _ = model.logits_and_value(obs, critic=False)
        return logits

    out = model(obs)
    return out[0] if isinstance(out, tuple) else out


def _split_muon_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split parameters using EclipseRL's PPO Muon convention (2D non-head hidden matrices -> Muon, rest -> AdamW)."""
    head_ids: set[int] = set()
    if isinstance(model, ActorCritic):
        for seq in (model.policy, model.critic):
            if len(seq) > 0:
                for p in seq[-1].parameters():
                    head_ids.add(id(p))
    elif isinstance(model, GRUActorCritic):
        for mod in (model.policy_head, model.value_head, model.gru):
            for p in mod.parameters():
                head_ids.add(id(p))

    muon_p, adam_p = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) not in head_ids and p.ndim == 2 and min(p.shape) >= 32:
            muon_p.append(p)
        else:
            adam_p.append(p)
    return muon_p, adam_p


def _fresh_adam_state_dict(n_params: int, lr: float, weight_decay: float) -> dict:
    """Fresh Adam/AdamW state dict accepted by both CPU and CUDA fused/capturable PPO optimizers."""
    return {
        "state": {},
        "param_groups": [
            {
                "lr": float(lr),
                "betas": (0.9, 0.999),
                "eps": 1e-5,
                "weight_decay": float(weight_decay),
                "amsgrad": False,
                "maximize": False,
                "foreach": None,
                "capturable": False,
                "differentiable": False,
                "fused": None,
                "params": list(range(n_params)),
            }
        ],
    }


def _fresh_muon_state_dict(model: nn.Module, muon_lr: float, adam_lr: float, momentum: float, weight_decay: float) -> dict:
    """Fresh MuonWithAuxAdam state dict compatible with `PPO(..., PPOConfig(optimizer='muon')).load()`."""
    muon_p, adam_p = _split_muon_params(model)
    adam_sd = _fresh_adam_state_dict(len(adam_p), adam_lr, weight_decay) if adam_p else None
    return {
        "type": "muon",
        "adam": adam_sd,
        "muon_bufs": [torch.zeros_like(p, device="cpu") for p in muon_p],
        "muon_lr": float(muon_lr),
        "param_groups": [
            *(adam_sd["param_groups"] if adam_sd is not None else []),
            {
                "lr": float(muon_lr),
                "momentum": float(momentum),
                "weight_decay": float(weight_decay),
                "capturable": False,
                "is_muon": True,
            },
        ],
    }


# ------------------------------------------------------------------------------ BehavioralCloning
@dataclass
class BCConfig:
    epochs: int = 20
    batch_size: int = 4096
    lr: float = 1e-3
    lr_end: float | None = 1e-5        # cosine decay target LR (None = constant LR)
    warmup_epochs: float = 0.0         # linear warmup epochs before cosine decay
    optimizer: str = "adamw"           # 'adamw', 'adam', or 'muon'
    muon_lr: float = 0.02              # learning rate for Muon 2D hidden matrices
    muon_momentum: float = 0.95        # Nesterov momentum for Muon
    weight_decay: float = 1e-4         # decoupled weight decay
    label_smoothing: float = 0.0       # label smoothing for discrete / multi-discrete cross-entropy
    max_grad_norm: float = 1.0         # global gradient norm clipping (<= 0 disables clipping)
    amp: str = "bf16"                  # 'bf16', 'fp16', or 'none' (auto-disabled on CPU)
    continuous_loss: str = "nll"       # 'nll' (Gaussian NLL on pre-tanh actions) or 'mse' (MSE on tanh(mean))
    val_frac: float = 0.05             # auto-split fraction when fit() receives a single dataset
    seed: int = 0
    drop_last: bool = False


class BehavioralCloning:
    """Supervised Behavioral Cloning pretrainer for EclipseRL policies (`ActorCritic` and `GRUActorCritic`).

    Supports `LookupTableAction`, `RumbleAction` (factored or joint), `MultiDiscreteAction`, and
    `ContinuousAction`, with AMP (BF16/FP16), AdamW/Adam/Muon, cosine LR scheduling, label smoothing,
    and `PPO.load()`-compatible checkpoint export.
    """

    def __init__(
        self,
        model: nn.Module,
        action_parser=None,
        cfg: BCConfig | None = None,
        device: str | torch.device | None = None,
    ):
        self.cfg = cfg or BCConfig()
        if device is None:
            try:
                self.device = next(model.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        self.model = model.to(self.device)
        self.action_parser = action_parser
        self.action_type = infer_action_type(action_parser)
        self.branch_sizes = (
            _branch_sizes_for(action_parser) if self.action_type == "multi_discrete" else None
        )

        # Optimizer
        opt_name = self.cfg.optimizer.lower()
        cuda = self.device.type == "cuda"
        if opt_name == "adamw":
            self.opt = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.cfg.lr,
                eps=1e-5,
                weight_decay=self.cfg.weight_decay,
                fused=cuda,
            )
        elif opt_name == "adam":
            self.opt = torch.optim.Adam(
                self.model.parameters(),
                lr=self.cfg.lr,
                eps=1e-5,
                weight_decay=self.cfg.weight_decay,
                fused=cuda,
            )
        elif opt_name == "muon":
            muon_p, adam_p = _split_muon_params(self.model)
            self.opt = MuonWithAuxAdam(
                muon_p,
                adam_p,
                muon_lr=self.cfg.muon_lr,
                adam_lr=self.cfg.lr,
                momentum=self.cfg.muon_momentum,
                weight_decay=self.cfg.weight_decay,
                adam_eps=1e-5,
                capturable=False,
            )
        else:
            raise ValueError(f"Unknown optimizer {self.cfg.optimizer!r}; expected 'adamw', 'adam', or 'muon'")

        # AMP configuration (BF16 / FP16 on CUDA; disabled on CPU)
        amp_key = (self.cfg.amp or "none").lower()
        self.amp_enabled = False
        self.amp_dtype = torch.float32
        self._use_scaler = False
        if cuda and amp_key != "none":
            if amp_key == "bf16":
                if torch.cuda.is_bf16_supported():
                    self.amp_enabled = True
                    self.amp_dtype = torch.bfloat16
                else:
                    self.amp_enabled = True
                    self.amp_dtype = torch.float16
                    self._use_scaler = True
            elif amp_key == "fp16":
                self.amp_enabled = True
                self.amp_dtype = torch.float16
                self._use_scaler = True
            else:
                raise ValueError(f"Unknown amp mode {self.cfg.amp!r}; expected 'bf16', 'fp16', or 'none'")

        self.scaler = torch.amp.GradScaler("cuda", enabled=self._use_scaler)
        self._lr_start = float(self.cfg.lr)
        self._muon_lr_start = float(self.cfg.muon_lr)
        self.history: list[dict[str, float]] = []
        self.best_val_loss: float = float("inf")
        self.best_state_dict: dict[str, torch.Tensor] | None = None
        self.epochs_trained: int = 0
        self._rng = torch.Generator(device="cpu").manual_seed(int(self.cfg.seed))

    def _set_lr(self, step: int, total_steps: int, n_epochs: int) -> float:
        """Apply optional linear warmup + cosine LR decay, returning the current base LR."""
        cfg = self.cfg
        total = max(1, total_steps)
        warmup = int(round(max(0.0, cfg.warmup_epochs) * (total / max(1, n_epochs))))
        if warmup > 0 and step < warmup:
            scale = (step + 1) / float(warmup)
            lr = self._lr_start * scale
        elif cfg.lr_end is None:
            lr = self._lr_start
        else:
            denom = max(1, total - warmup)
            prog = min(1.0, max(0.0, (step - warmup) / float(denom)))
            lr = cfg.lr_end + 0.5 * (self._lr_start - cfg.lr_end) * (1.0 + math.cos(math.pi * prog))

        ratio = lr / self._lr_start if self._lr_start > 0 else 1.0
        mlr = self._muon_lr_start * ratio
        for g in self.opt.param_groups:
            g["lr"] = mlr if g.get("is_muon") else lr
        return float(lr)

    def _compute_loss_and_metrics(
        self,
        logits: torch.Tensor,
        actions: torch.Tensor,
        weights: torch.Tensor | None,
        masks: torch.Tensor | None,
    ) -> tuple[torch.Tensor, dict[str, float], float]:
        """Compute weighted BC loss and accuracy / MSE / NLL stats in float32."""
        lead_shape = logits.shape[:-1]
        n_out = logits.shape[-1]
        logits_f = logits.float().reshape(-1, n_out)
        n_elem = logits_f.shape[0]

        # Resolve masks: either per-sample [...,] or per-logit [..., n_out]
        sample_w = (
            weights.float().reshape(n_elem)
            if weights is not None
            else torch.ones(n_elem, dtype=torch.float32, device=logits_f.device)
        )
        if masks is not None:
            if masks.shape == lead_shape:
                sample_w = sample_w * masks.reshape(n_elem).float()
            elif masks.ndim == len(lead_shape) + 1 and masks.shape[-1] == n_out:
                valid = masks.reshape(n_elem, n_out)
                if valid.dtype != torch.bool:
                    valid = valid > 0.5
                logits_f = logits_f.masked_fill(~valid, -1e4)
            else:
                raise ValueError(
                    f"Unsupported masks shape {tuple(masks.shape)} for logits shape {tuple(logits.shape)}"
                )

        w_sum = sample_w.sum().clamp_min(1e-8)
        ls = float(self.cfg.label_smoothing)

        if self.action_type == "discrete":
            tgt = actions.long().reshape(n_elem)
            per_loss = F.cross_entropy(logits_f, tgt, reduction="none", label_smoothing=ls)
            loss = (per_loss * sample_w).sum() / w_sum
            with torch.no_grad():
                top1 = ((logits_f.argmax(dim=-1) == tgt).float() * sample_w).sum().item()
                k = min(5, n_out)
                top5 = (
                    (logits_f.topk(k, dim=-1).indices == tgt.unsqueeze(-1)).any(dim=-1).float() * sample_w
                ).sum().item()
            stats = {"loss": float((per_loss.detach() * sample_w).sum().item()), "top1": top1, "top5": top5}
            return loss, stats, float(w_sum.item())

        if self.action_type == "multi_discrete":
            sizes = self.branch_sizes
            assert sizes is not None
            n_b = len(sizes)
            tgt = actions.long().reshape(n_elem, n_b)
            splits = logits_f.split(sizes, dim=-1)
            per_loss = torch.zeros(n_elem, dtype=torch.float32, device=logits_f.device)
            all_top1 = torch.ones(n_elem, dtype=torch.bool, device=logits_f.device)
            all_top5 = torch.ones(n_elem, dtype=torch.bool, device=logits_f.device)
            branch_top1_acc = torch.zeros(n_elem, dtype=torch.float32, device=logits_f.device)
            for i, (lg_i, sz) in enumerate(zip(splits, sizes)):
                t_i = tgt[:, i]
                per_loss = per_loss + F.cross_entropy(lg_i, t_i, reduction="none", label_smoothing=ls)
                with torch.no_grad():
                    hit1 = lg_i.argmax(dim=-1) == t_i
                    all_top1 &= hit1
                    branch_top1_acc += hit1.float()
                    k = min(5, sz)
                    hit5 = (lg_i.topk(k, dim=-1).indices == t_i.unsqueeze(-1)).any(dim=-1)
                    all_top5 &= hit5
            loss = (per_loss * sample_w).sum() / w_sum
            with torch.no_grad():
                stats = {
                    "loss": float((per_loss.detach() * sample_w).sum().item()),
                    "top1": float((all_top1.float() * sample_w).sum().item()),
                    "top5": float((all_top5.float() * sample_w).sum().item()),
                    "branch_top1": float(((branch_top1_acc / n_b) * sample_w).sum().item()),
                }
            return loss, stats, float(w_sum.item())

        # Continuous (diagonal / tanh-squashed Gaussian)
        parser = self.action_parser
        if isinstance(parser, ContinuousAction):
            mean, log_std = parser._split_params(logits_f)
            act_dim = parser.action_dim
            has_lstd = logits_f.shape[-1] == 2 * act_dim
            eps = max(parser.eps, 1e-4)
        else:
            act_dim = actions.shape[-1]
            if n_out == 2 * act_dim:
                mean = logits_f[:, :act_dim]
                log_std = logits_f[:, act_dim:].clamp(_DEFAULT_CONT_LOG_STD_MIN, _DEFAULT_CONT_LOG_STD_MAX)
                has_lstd = True
            else:
                mean = logits_f[:, :act_dim]
                log_std = torch.full_like(mean, -0.5)
                has_lstd = False
            eps = 1e-4

        tgt = actions.float().reshape(n_elem, act_dim)
        pred_action = torch.tanh(mean)
        per_mse = (pred_action - tgt).square().mean(dim=-1)

        # Pre-tanh Gaussian NLL (exact same gradient wrt mean/log_std as squashed NLL, without constant log-Jac offset)
        tgt_safe = tgt.clamp(-1.0 + eps, 1.0 - eps)
        u_tgt = torch.atanh(tgt_safe)
        std = log_std.exp()
        z = (u_tgt - mean) / std
        per_nll = (0.5 * z.square() + log_std + _LOG_SQRT_2PI).mean(dim=-1)

        mode = self.cfg.continuous_loss.lower()
        if mode == "mse" or not has_lstd:
            per_loss = per_mse
        elif mode == "nll":
            per_loss = per_nll
        else:
            raise ValueError(f"Unknown continuous_loss {self.cfg.continuous_loss!r}; expected 'nll' or 'mse'")

        loss = (per_loss * sample_w).sum() / w_sum
        with torch.no_grad():
            stats = {
                "loss": float((per_loss.detach() * sample_w).sum().item()),
                "mse": float((per_mse.detach() * sample_w).sum().item()),
                "nll": float((per_nll.detach() * sample_w).sum().item()),
            }
        return loss, stats, float(w_sum.item())

    def _step_optimizer(self, loss: torch.Tensor) -> None:
        self.opt.zero_grad(set_to_none=True)
        if self._use_scaler:
            self.scaler.scale(loss).backward()
            if isinstance(self.opt, MuonWithAuxAdam):
                inv_scale = 1.0 / max(self.scaler.get_scale(), 1e-12)
                for p in self.model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv_scale)
                if self.cfg.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                grads_finite = all(
                    torch.isfinite(p.grad).all().item() for p in self.model.parameters() if p.grad is not None
                )
                if grads_finite:
                    self.opt.step()
            else:
                self.scaler.unscale_(self.opt)
                if self.cfg.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.opt)
                self.scaler.update()
        else:
            loss.backward()
            if self.cfg.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
            self.opt.step()

    def train_epoch(
        self,
        dataset: ReplayDataset,
        *,
        epoch: int = 0,
        total_epochs: int | None = None,
    ) -> dict[str, float]:
        """Run one shuffled BC epoch over `dataset` and return averaged metrics."""
        n = len(dataset)
        if n == 0:
            raise ValueError("Cannot train on an empty ReplayDataset")
        bs = min(max(1, int(self.cfg.batch_size)), n)
        n_batches = (n // bs) if self.cfg.drop_last and n >= bs else math.ceil(n / bs)
        n_epochs = max(1, int(total_epochs if total_epochs is not None else self.cfg.epochs))
        total_steps = n_epochs * n_batches

        self.model.train()
        perm = torch.randperm(n, generator=self._rng)
        totals: dict[str, float] = {}
        weight_total = 0.0
        last_lr = self._lr_start

        for b_idx in range(n_batches):
            s = b_idx * bs
            e = min(s + bs, n)
            idx = perm[s:e]
            step_idx = epoch * n_batches + b_idx
            last_lr = self._set_lr(step_idx, total_steps, n_epochs)

            obs, act, w, m, d = dataset.batch(idx, device=self.device, apply_flip=True)
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                logits = _forward_policy_logits(self.model, obs, dones=d)
                loss, batch_stats, batch_w = self._compute_loss_and_metrics(logits, act, w, m)
            self._step_optimizer(loss)

            for k, v in batch_stats.items():
                totals[k] = totals.get(k, 0.0) + v
            weight_total += batch_w

        denom = max(weight_total, 1e-8)
        metrics = {k: v / denom for k, v in totals.items()}
        metrics["lr"] = last_lr
        self.epochs_trained += 1
        return metrics

    @torch.no_grad()
    def evaluate(self, dataset: ReplayDataset) -> dict[str, float]:
        """Evaluate the policy on `dataset` in `eval()` mode without augmentation."""
        n = len(dataset)
        if n == 0:
            return {}
        bs = min(max(1, int(self.cfg.batch_size)), n)
        was_training = self.model.training
        self.model.eval()
        totals: dict[str, float] = {}
        weight_total = 0.0
        all_idx = torch.arange(n, dtype=torch.long)

        try:
            for s in range(0, n, bs):
                idx = all_idx[s : min(s + bs, n)]
                obs, act, w, m, d = dataset.batch(idx, device=self.device, apply_flip=False)
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                    logits = _forward_policy_logits(self.model, obs, dones=d)
                    _, batch_stats, batch_w = self._compute_loss_and_metrics(logits, act, w, m)
                for k, v in batch_stats.items():
                    totals[k] = totals.get(k, 0.0) + v
                weight_total += batch_w
        finally:
            if was_training:
                self.model.train()

        denom = max(weight_total, 1e-8)
        return {k: v / denom for k, v in totals.items()}

    def fit(
        self,
        train_dataset: ReplayDataset,
        val_dataset: ReplayDataset | None = None,
        *,
        epochs: int | None = None,
        restore_best: bool = False,
        callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> list[dict[str, float]]:
        """Train for `epochs` (default `cfg.epochs`), evaluating on `val_dataset` every epoch.

        If `val_dataset` is `None` and `cfg.val_frac > 0`, splits `train_dataset` deterministically.
        """
        n_epochs = int(epochs if epochs is not None else self.cfg.epochs)
        if val_dataset is None and self.cfg.val_frac > 0.0 and len(train_dataset) >= 2:
            train_ds, val_ds = train_dataset.split(val_frac=self.cfg.val_frac, seed=self.cfg.seed)
        else:
            train_ds, val_ds = train_dataset, val_dataset

        run_history: list[dict[str, float]] = []
        for ep in range(n_epochs):
            tr = self.train_epoch(train_ds, epoch=ep, total_epochs=n_epochs)
            rec: dict[str, float] = {"epoch": float(ep + 1), "lr": tr["lr"]}
            for k, v in tr.items():
                if k != "lr":
                    rec[f"train_{k}"] = v

            if val_ds is not None and len(val_ds) > 0:
                va = self.evaluate(val_ds)
                for k, v in va.items():
                    rec[f"val_{k}"] = v
                if va["loss"] < self.best_val_loss:
                    self.best_val_loss = va["loss"]
                    if restore_best:
                        self.best_state_dict = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

            self.history.append(rec)
            run_history.append(rec)
            if callback is not None:
                callback(ep + 1, rec)

        if restore_best and self.best_state_dict is not None:
            self.model.load_state_dict(self.best_state_dict)
        return run_history

    def _build_ppo_cfg_dict(self, ppo_cfg: PPOConfig | Mapping | None = None) -> dict:
        if isinstance(ppo_cfg, PPOConfig):
            cfg_dict = dict(ppo_cfg.__dict__)
        elif isinstance(ppo_cfg, Mapping):
            cfg_dict = {**PPOConfig().__dict__, **dict(ppo_cfg)}
        else:
            cfg_dict = dict(PPOConfig().__dict__)
            opt_name = self.cfg.optimizer.lower()
            cfg_dict["optimizer"] = "muon" if opt_name == "muon" else "adam"
            cfg_dict["lr"] = float(self.cfg.lr)
            cfg_dict["muon_lr"] = float(self.cfg.muon_lr)
            cfg_dict["muon_momentum"] = float(self.cfg.muon_momentum)
            cfg_dict["weight_decay"] = float(self.cfg.weight_decay)

        if isinstance(self.model, ActorCritic):
            cfg_dict["hidden"] = tuple(self.model.hidden)
            cfg_dict["shared_layers"] = int(self.model.shared_layers)
            cfg_dict["activation"] = str(self.model.activation)
            cfg_dict["norm"] = str(self.model.norm)
            cfg_dict["residual"] = bool(self.model.residual)
            cfg_dict["attention_dim"] = int(self.model.attention_dim)
            cfg_dict["attention_heads"] = int(self.model.attention_heads)
            cfg_dict["mask_actions"] = bool(self.model.mask_actions)
        return cfg_dict

    def save_checkpoint(
        self,
        path: str | os.PathLike,
        *,
        ppo_cfg: PPOConfig | Mapping | None = None,
        include_opt: bool = False,
    ) -> str:
        """Save a 100% EclipseRL `PPO.load()`-compatible checkpoint atomically.

        The saved file contains `net`, `opt`, `cfg`, `steps`, `iteration`, `ret_std`, `opponents`,
        and `bc_meta` (all `weights_only=True` safe) so PPO fine-tuning can immediately `--resume` from it.
        """
        path_str = os.fspath(path)
        parent = os.path.dirname(path_str)
        if parent:
            os.makedirs(parent, exist_ok=True)

        cfg_dict = self._build_ppo_cfg_dict(ppo_cfg)
        net_sd = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        if include_opt:
            opt_sd = self.opt.state_dict()
            if opt_sd.get("type") != "muon":
                opt_sd["param_groups"] = [{**g, "lr": float(g["lr"]), "capturable": False} for g in opt_sd["param_groups"]]
        else:
            if cfg_dict.get("optimizer", "adam").lower() == "muon":
                opt_sd = _fresh_muon_state_dict(
                    self.model,
                    muon_lr=cfg_dict.get("muon_lr", 0.02),
                    adam_lr=cfg_dict.get("lr", 5e-4),
                    momentum=cfg_dict.get("muon_momentum", 0.95),
                    weight_decay=cfg_dict.get("weight_decay", 0.0),
                )
            else:
                n_params = sum(1 for _ in self.model.parameters())
                opt_sd = _fresh_adam_state_dict(
                    n_params,
                    lr=cfg_dict.get("lr", 5e-4),
                    weight_decay=cfg_dict.get("weight_decay", 0.0),
                )

        from eclipse_rl.provenance import checkpoint_provenance
        last = self.history[-1] if self.history else {}
        payload = {
            "net": net_sd,
            "opt": opt_sd,
            "cfg": cfg_dict,
            "steps": 0,
            "iteration": 0,
            "ret_std": (torch.zeros((), dtype=torch.float32), torch.ones((), dtype=torch.float32), 1e-4),
            "opponents": None,
            "provenance": checkpoint_provenance(stage="bc"),
            "bc_meta": {
                "epochs_trained": int(self.epochs_trained),
                "action_type": str(self.action_type),
                "model_class": type(self.model).__name__,
                "best_val_loss": float(self.best_val_loss) if math.isfinite(self.best_val_loss) else None,
                "last_train_loss": float(last["train_loss"]) if "train_loss" in last else None,
                "last_val_loss": float(last["val_loss"]) if "val_loss" in last else None,
            },
        }
        tmp = f"{path_str}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path_str)
        return path_str


# ------------------------------------------------------------------------------ BC KL-Anchor Regularization
def _split_gaussian_params(
    x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    action_parser=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(x, tuple):
        if len(x) != 2:
            raise ValueError(f"Expected (mean, log_std) tuple of length 2, got length {len(x)}")
        mean, lstd = x[0].float(), x[1].float()
    elif isinstance(action_parser, ContinuousAction):
        return action_parser._split_params(x)
    else:
        p = x.float()
        if p.shape[-1] % 2 != 0:
            raise ValueError(f"Expected even last dim [mean, log_std], got shape {tuple(p.shape)}")
        d = p.shape[-1] // 2
        mean, lstd = p[..., :d], p[..., d:]
    lo = action_parser.log_std_min if isinstance(action_parser, ContinuousAction) else _DEFAULT_CONT_LOG_STD_MIN
    hi = action_parser.log_std_max if isinstance(action_parser, ContinuousAction) else _DEFAULT_CONT_LOG_STD_MAX
    return mean, lstd.clamp(lo, hi)


def bc_kl_loss(
    policy_logits_or_dist,
    anchor_logits_or_dist,
    action_type: str = "discrete",
    *,
    action_parser=None,
    branch_sizes: Sequence[int] | None = None,
    reduction: str = "mean",
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact `KL(pi_current || pi_anchor)` for PPO BC-anchor regularization (`loss += bc_kl_coef * kl`).

    Supports:
    - `torch.distributions.Distribution` pairs (via `torch.distributions.kl_divergence`).
    - `action_type="discrete"`: categorical logits `[..., C]` (`sum_a p(a) * (log p(a) - log q(a))`).
    - `action_type="multi_discrete"`: factored categorical logits `[..., sum(branch_sizes)]`, summing
      exact branch KLs across independent branches.
    - `action_type="continuous"`: diagonal Gaussian `(mean, log_std)` tuples or flat `[..., 2*D]` tensors.
      Because `tanh` is a smooth bijection, KL divergence is invariant under squashing and equals the
      exact closed-form diagonal Gaussian KL on pre-tanh parameters.
    """
    if isinstance(policy_logits_or_dist, torch.distributions.Distribution) and isinstance(
        anchor_logits_or_dist, torch.distributions.Distribution
    ):
        kl = torch.distributions.kl_divergence(policy_logits_or_dist, anchor_logits_or_dist)
        if kl.ndim > 1 and not isinstance(policy_logits_or_dist, torch.distributions.Independent):
            kl = kl.sum(dim=-1)
    else:
        atype = infer_action_type(action_parser) if (action_type == "auto" or (action_parser is not None and action_type == "discrete" and not isinstance(action_parser, LookupTableAction))) else action_type.lower()

        if atype == "discrete":
            log_p = F.log_softmax(policy_logits_or_dist.float(), dim=-1)
            log_q = F.log_softmax(anchor_logits_or_dist.float(), dim=-1)
            kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        elif atype == "multi_discrete":
            sizes = _branch_sizes_for(action_parser, branch_sizes)
            p_splits = policy_logits_or_dist.float().split(sizes, dim=-1)
            q_splits = anchor_logits_or_dist.float().split(sizes, dim=-1)
            kl = torch.zeros(policy_logits_or_dist.shape[:-1], dtype=torch.float32, device=policy_logits_or_dist.device)
            for p_lg, q_lg in zip(p_splits, q_splits):
                log_p = F.log_softmax(p_lg, dim=-1)
                log_q = F.log_softmax(q_lg, dim=-1)
                kl = kl + (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        elif atype == "continuous":
            mu_p, lstd_p = _split_gaussian_params(policy_logits_or_dist, action_parser)
            mu_q, lstd_q = _split_gaussian_params(anchor_logits_or_dist, action_parser)
            var_p = (2.0 * lstd_p).exp()
            var_q = (2.0 * lstd_q).exp()
            kl = ((lstd_q - lstd_p) + (var_p + (mu_p - mu_q).square()) / (2.0 * var_q) - 0.5).sum(dim=-1)
        else:
            raise ValueError(f"Unknown action_type {action_type!r}; expected 'discrete', 'multi_discrete', or 'continuous'")

    if mask is not None:
        m = mask.to(device=kl.device, dtype=kl.dtype).reshape(kl.shape)
        if reduction == "none":
            return kl * m
        if reduction == "sum":
            return (kl * m).sum()
        if reduction == "mean":
            return (kl * m).sum() / m.sum().clamp_min(1e-8)
        raise ValueError(f"Unknown reduction {reduction!r}; expected 'mean', 'sum', or 'none'")

    if reduction == "none":
        return kl
    if reduction == "sum":
        return kl.sum()
    if reduction == "mean":
        return kl.mean()
    raise ValueError(f"Unknown reduction {reduction!r}; expected 'mean', 'sum', or 'none'")


class BCAnchor:
    """Frozen BC anchor policy for KL-regularized PPO fine-tuning (`loss += bc_kl_coef * KL(pi || pi_anchor)`).

    Runs strictly in `eval()` mode under `torch.no_grad()` with all anchor parameters frozen.

    PPO integration snippet (`eclipse_rl/ppo.py`):
        # 1. PPOConfig:  bc_anchor_path: str | None = None; bc_kl_coef: float = 0.0
        # 2. PPO.__init__:
        #        self.bc_anchor = BCAnchor.from_checkpoint(cfg.bc_anchor_path, self.net, self.device) if cfg.bc_anchor_path else None
        #        if self.bc_anchor is not None and isinstance(self.bc_anchor.model, ActorCritic): self.bc_anchor.model.inputs = self.net.inputs
        # 3. PPO._gradient: if self.bc_anchor is not None and cfg.bc_kl_coef > 0.0: loss = loss + cfg.bc_kl_coef * self.bc_anchor.kl_loss(obs, logits)
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        action_type: str | None = None,
        action_parser=None,
        branch_sizes: Sequence[int] | None = None,
        device: str | torch.device | None = None,
    ):
        self.model = model
        if device is not None:
            self.model = self.model.to(torch.device(device))
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.action_parser = action_parser
        self.action_type = action_type.lower() if action_type is not None else infer_action_type(action_parser)
        self.branch_sizes = tuple(int(s) for s in branch_sizes) if branch_sizes is not None else (
            tuple(int(s) for s in action_parser.branch_sizes)
            if action_parser is not None and hasattr(action_parser, "branch_sizes")
            else None
        )

    @property
    def device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @classmethod
    def from_checkpoint(
        cls,
        path: str | os.PathLike,
        model_template: nn.Module | None = None,
        device: str | torch.device = "cpu",
        *,
        action_type: str | None = None,
        action_parser=None,
        branch_sizes: Sequence[int] | None = None,
        use_ema: bool = False,
    ) -> BCAnchor:
        """Load a frozen `BCAnchor` from a BC or PPO checkpoint (`weights_only=True`).

        `model_template` is deep-copied (never mutated). When `model_template` is `None`,
        the network is reconstructed automatically via `ActorCritic.from_weights(ck["net"], ck.get("cfg"))`.
        """
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(ck, Mapping):
            raise ValueError(f"Expected checkpoint dict in {path}, got {type(ck).__name__}")

        if use_ema and "ema_net" in ck:
            weights = ck["ema_net"]
        elif "net" in ck:
            weights = ck["net"]
        elif "model_state_dict" in ck:
            weights = ck["model_state_dict"]
        else:
            weights = ck

        if model_template is not None:
            anchor_model = copy.deepcopy(model_template)
            anchor_model.load_state_dict(weights)
        else:
            anchor_model = ActorCritic.from_weights(weights, ck.get("cfg"))

        inferred_type = action_type
        if inferred_type is None:
            if action_parser is not None:
                inferred_type = infer_action_type(action_parser)
            elif isinstance(ck.get("bc_meta"), Mapping) and ck["bc_meta"].get("action_type"):
                inferred_type = str(ck["bc_meta"]["action_type"])
            else:
                inferred_type = "discrete"

        return cls(
            anchor_model,
            action_type=inferred_type,
            action_parser=action_parser,
            branch_sizes=branch_sizes,
            device=device,
        )

    @torch.no_grad()
    def logits(self, obs: torch.Tensor, *, dones: torch.Tensor | None = None) -> torch.Tensor:
        """Compute frozen anchor policy logits / parameters under `torch.no_grad()` + `eval()`."""
        self.model.eval()
        obs_dev = obs.to(self.device) if obs.device != self.device else obs
        d_dev = dones.to(self.device) if (dones is not None and dones.device != self.device) else dones
        return _forward_policy_logits(self.model, obs_dev, dones=d_dev)

    def kl_loss(
        self,
        obs: torch.Tensor,
        policy_logits_or_dist,
        *,
        dones: torch.Tensor | None = None,
        reduction: str = "mean",
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact `KL(pi_current || pi_anchor)` with gradients flowing ONLY into `policy_logits_or_dist`."""
        anchor_logits = self.logits(obs, dones=dones)
        if isinstance(policy_logits_or_dist, torch.Tensor) and anchor_logits.device != policy_logits_or_dist.device:
            anchor_logits = anchor_logits.to(policy_logits_or_dist.device)
        elif isinstance(policy_logits_or_dist, tuple) and len(policy_logits_or_dist) > 0:
            if anchor_logits.device != policy_logits_or_dist[0].device:
                anchor_logits = anchor_logits.to(policy_logits_or_dist[0].device)
        return bc_kl_loss(
            policy_logits_or_dist,
            anchor_logits,
            action_type=self.action_type,
            action_parser=self.action_parser,
            branch_sizes=self.branch_sizes,
            reduction=reduction,
            mask=mask,
        )

    __call__ = kl_loss


__all__ = [
    "ReplayDataset",
    "BCConfig",
    "BehavioralCloning",
    "BCAnchor",
    "bc_kl_loss",
    "controls_to_action_indices",
    "infer_action_type",
]
