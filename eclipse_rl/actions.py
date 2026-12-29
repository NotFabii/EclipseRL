"""Action parsers for EclipseRL v3.0: MultiDiscrete, Continuous (tanh-Gaussian), and Rumble (item trigger).

All parsers are fully vectorized on GPU/CPU with zero per-step host synchronizations (CUDA-graph safe).
Controls follow EclipseRL's Sim layout:
  [throttle, steer, pitch, yaw, roll, jump, boost, handbrake]  (8 channels)
RumbleAction appends a 9th channel:
  [throttle, steer, pitch, yaw, roll, jump, boost, handbrake, use_item]  (9 channels)
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

from .env import LookupTableAction
from .sim import State

DEFAULT_RL_BRANCH_VALUES: tuple[tuple[float, ...], ...] = (
    (-1.0, 0.0, 1.0),  # 0: throttle
    (-1.0, 0.0, 1.0),  # 1: steer
    (-1.0, 0.0, 1.0),  # 2: pitch
    (-1.0, 0.0, 1.0),  # 3: yaw
    (-1.0, 0.0, 1.0),  # 4: roll
    (0.0, 1.0),        # 5: jump
    (0.0, 1.0),        # 6: boost
    (0.0, 1.0),        # 7: handbrake
)


def _extract_mask_flags(state, batch_shape: tuple[int, ...], device: torch.device):
    """Extract (on_ground, has_flip, on_roof, no_boost) boolean tensors matching `batch_shape`.

    Supports:
    - `State` / `StateExt` (from `Sim`), reshaped to match `batch_shape`
    - `DefaultObs` / `ExtObs` tensor (`[..., obs_size]` with `obs_size >= 69`)
    - `dict` containing any subset of `on_ground`, `has_flip`, `on_roof`, `boost`
    """
    n_elem = math.prod(batch_shape) if batch_shape else 1
    if isinstance(state, State):
        on_ground = (state.on_ground > 0.5).to(device).reshape(batch_shape)
        has_flip = (state.has_flip > 0.5).to(device).reshape(batch_shape)
        on_roof = ((state.car_up[..., 2] < 0.0) & (state.car_pos[..., 2] < 60.0)).to(device).reshape(batch_shape)
        no_boost = (state.boost <= 1e-4).to(device).reshape(batch_shape)
        return on_ground, has_flip, on_roof, no_boost

    if isinstance(state, torch.Tensor):
        if state.shape[-1] < 69:
            return None
        s = state.to(device)
        if s.shape[:-1] != batch_shape:
            if s.numel() // s.shape[-1] != n_elem:
                raise ValueError(f"State batch shape {tuple(s.shape[:-1])} does not match logits {batch_shape}")
            s = s.reshape(*batch_shape, s.shape[-1])
        # DefaultObs / ExtObs layout: ball(9), prev(8), pads(34), self_car(pos3, fwd3, up3, vel3, ang3, boost, on_ground, has_flip, demo)
        no_boost = s[..., 66] <= 1e-5
        on_ground = s[..., 67] > 0.5
        has_flip = s[..., 68] > 0.5
        on_roof = (s[..., 59] < 0.0) & (s[..., 53] < (60.0 / 2300.0))
        return on_ground, has_flip, on_roof, no_boost

    if isinstance(state, dict):
        zeros = torch.zeros(batch_shape, dtype=torch.bool, device=device)

        def _get_bool(key: str, default: torch.Tensor) -> torch.Tensor:
            if key not in state or state[key] is None:
                return default
            t = torch.as_tensor(state[key], device=device)
            return (t > 0.5 if t.dtype != torch.bool else t).reshape(batch_shape)

        on_ground = _get_bool("on_ground", zeros)
        has_flip = _get_bool("has_flip", ~zeros)
        on_roof = _get_bool("on_roof", zeros)
        if "boost" in state and state["boost"] is not None:
            no_boost = (torch.as_tensor(state["boost"], device=device) <= 1e-4).reshape(batch_shape)
        else:
            no_boost = zeros
        return on_ground, has_flip, on_roof, no_boost

    return None


class MultiDiscreteAction:
    """Factored discrete action parser (default Rocket League layout: 21 logits -> 8 controls).

    Branches by default:
      throttle[3], steer[3], pitch[3], yaw[3], roll[3], jump[2], boost[2], handbrake[2]
    Total logits = 21; outputs `[..., 8]` float32 simulator controls.
    """

    recordable = True

    def __init__(
        self,
        branch_values: Sequence[Sequence[float]] | None = None,
        branch_sizes: Sequence[int] | None = None,
        device: str | torch.device = "cuda",
        mask_boost: bool = False,
    ):
        if branch_values is not None:
            vals = tuple(tuple(float(v) for v in b) for b in branch_values)
        elif branch_sizes is not None:
            out = []
            for k in branch_sizes:
                k = int(k)
                if k < 2:
                    raise ValueError(f"Each branch size must be >= 2, got {k}")
                if k == 2:
                    out.append((0.0, 1.0))
                elif k == 3:
                    out.append((-1.0, 0.0, 1.0))
                else:
                    out.append(tuple(torch.linspace(-1.0, 1.0, k).tolist()))
            vals = tuple(out)
        else:
            vals = DEFAULT_RL_BRANCH_VALUES

        if len(vals) == 0:
            raise ValueError("MultiDiscreteAction requires at least 1 branch")
        if any(len(b) < 2 for b in vals):
            raise ValueError("Every branch must have at least 2 choices")

        self.branch_values: tuple[tuple[float, ...], ...] = vals
        self.branch_sizes: tuple[int, ...] = tuple(len(b) for b in vals)
        self.n_branches: int = len(self.branch_sizes)
        self.n_logits: int = sum(self.branch_sizes)
        self.control_dim: int = self.n_branches
        self.mask_boost: bool = bool(mask_boost)
        self.device = torch.device(device)
        self._is_default_rl: bool = (self.branch_sizes == (3, 3, 3, 3, 3, 2, 2, 2))

        # Precompute flat lookup table + per-branch offsets for zero-loop vectorized gather
        flat_vals = [v for b in self.branch_values for v in b]
        offsets = []
        acc = 0
        for sz in self.branch_sizes:
            offsets.append(acc)
            acc += sz
        self._offsets_tuple = tuple(offsets)
        self._flat_table_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.device.type == "cpu" or torch.cuda.is_available():
            self._tables_for(self.device)

    @property
    def n(self) -> int:
        """Total number of output logits expected from the policy head."""
        return self.n_logits

    def _tables_for(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._flat_table_cache.get(device)
        if pair is None:
            flat_vals = [v for b in self.branch_values for v in b]
            tbl = torch.tensor(flat_vals, dtype=torch.float32, device=device)
            off = torch.tensor(self._offsets_tuple, dtype=torch.long, device=device)
            pair = (tbl, off)
            self._flat_table_cache[device] = pair
        return pair

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        """Convert integer branch indices `[..., n_branches]` to float32 controls `[..., control_dim]`."""
        if actions.shape[-1] != self.n_branches:
            raise ValueError(f"Expected actions[..., {self.n_branches}], got {tuple(actions.shape)}")
        tbl, off = self._tables_for(actions.device)
        idx = actions.long() + off
        return tbl[idx]

    def sample(
        self,
        logits: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample factored actions from `logits [..., n_logits]`.

        Returns `(actions [..., n_branches] int64, log_prob [...] float32)`.
        """
        if logits.shape[-1] != self.n_logits:
            raise ValueError(f"Expected logits[..., {self.n_logits}], got {tuple(logits.shape)}")
        batch_shape = logits.shape[:-1]
        logits_2d = logits.float().reshape(-1, self.n_logits)
        B = logits_2d.shape[0]
        splits = logits_2d.split(self.branch_sizes, dim=-1)

        acts = []
        total_logp = torch.zeros(B, dtype=torch.float32, device=logits.device)
        for lg in splits:
            logp_all = F.log_softmax(lg, dim=-1)
            if deterministic:
                a = logp_all.argmax(dim=-1)
            else:
                a = torch.multinomial(logp_all.exp(), 1).squeeze(-1)
            total_logp = total_logp + logp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)
            acts.append(a)

        actions = torch.stack(acts, dim=-1).reshape(*batch_shape, self.n_branches)
        return actions, total_logp.reshape(batch_shape)

    def log_prob_entropy(
        self,
        logits: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute factored `(log_prob [...], entropy [...])` in float32."""
        if logits.shape[-1] != self.n_logits:
            raise ValueError(f"Expected logits[..., {self.n_logits}], got {tuple(logits.shape)}")
        if actions.shape[-1] != self.n_branches:
            raise ValueError(f"Expected actions[..., {self.n_branches}], got {tuple(actions.shape)}")
        batch_shape = logits.shape[:-1]
        logits_2d = logits.float().reshape(-1, self.n_logits)
        act_2d = actions.long().reshape(-1, self.n_branches)
        B = logits_2d.shape[0]
        splits = logits_2d.split(self.branch_sizes, dim=-1)

        total_logp = torch.zeros(B, dtype=torch.float32, device=logits.device)
        total_ent = torch.zeros(B, dtype=torch.float32, device=logits.device)
        for i, lg in enumerate(splits):
            logp_all = F.log_softmax(lg, dim=-1)
            probs = logp_all.exp()
            a_i = act_2d[:, i]
            total_logp = total_logp + logp_all.gather(-1, a_i.unsqueeze(-1)).squeeze(-1)
            # Clamp logp * p safely so masked -1e4 logits contribute 0 entropy (never 0 * -inf = NaN)
            total_ent = total_ent - (probs * logp_all).sum(dim=-1)

        return total_logp.reshape(batch_shape), total_ent.reshape(batch_shape)

    def mask_logits(self, logits: torch.Tensor, state) -> torch.Tensor:
        """Mask physically invalid branch choices given `state` (`State`, `DefaultObs`/`ExtObs` tensor, or dict).

        Default RL 8-branch masking rules (guaranteed to keep >= 1 valid action per branch):
        - On ground: pitch != 0 and roll != 0 have no effect -> mask pitch {0, 2} and roll {0, 2}.
        - Airborne with no flip (and not upside-down on roof): jump=1 has no effect -> mask jump {1}.
        - Optional (`mask_boost=True`): boost=0 left -> mask boost {1}.
        """
        if not self._is_default_rl or state is None:
            return logits
        if logits.shape[-1] != self.n_logits:
            raise ValueError(f"Expected logits[..., {self.n_logits}], got {tuple(logits.shape)}")

        batch_shape = logits.shape[:-1]
        flags = _extract_mask_flags(state, batch_shape, logits.device)
        if flags is None:
            return logits
        on_ground, has_flip, on_roof, no_boost = flags
        no_flip_air = (~on_ground) & (~has_flip) & (~on_roof)

        mask = torch.zeros_like(logits, dtype=torch.bool)
        # Branch offsets for (3, 3, 3, 3, 3, 2, 2, 2):
        # throttle=0..3, steer=3..6, pitch=6..9, yaw=9..12, roll=12..15, jump=15..17, boost=17..19, handbrake=19..21
        mask[..., 6] = on_ground      # pitch = -1
        mask[..., 8] = on_ground      # pitch = +1
        mask[..., 12] = on_ground     # roll = -1
        mask[..., 14] = on_ground     # roll = +1
        mask[..., 16] = no_flip_air   # jump = 1
        if self.mask_boost:
            mask[..., 18] = no_boost  # boost = 1
        return logits.masked_fill(mask, -1e4)


class ContinuousAction:
    """Continuous 8-dim tanh-squashed Gaussian action parser outputting `[..., 8]` simulator controls.

    Parameter tensor conventions accepted by `sample()` and `log_prob_entropy()`:
    - `params` of shape `[..., 2 * action_dim]` (`mean = params[..., :8]`, `log_std = params[..., 8:]`)
    - tuple `(mean, log_std)`, each `[..., action_dim]`
    - `params` of shape `[..., action_dim]` (mean only, using `log_std` arg or `default_log_std`)

    Control mapping (`to_controls` / `__call__`):
    - Analog dims `0..5` (throttle, steer, pitch, yaw, roll): squashed in `[-1, 1]`.
    - Binary dims `5..8` (jump, boost, handbrake):
      - `binary_mode="threshold"` (default): `(a[..., 5:] > 0.0).float()` -> `{0.0, 1.0}`.
      - `binary_mode="sigmoid"`: `0.5 * (a[..., 5:] + 1.0)` -> smooth `[0.0, 1.0]` (Sim presses at `> 0.5`).
    """

    recordable = True
    _LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
    _LOG_2 = math.log(2.0)

    def __init__(
        self,
        action_dim: int = 8,
        binary_dims: int = 3,
        binary_mode: str = "threshold",
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        default_log_std: float = -0.5,
        eps: float = 1e-5,
    ):
        if binary_mode not in ("threshold", "sigmoid"):
            raise ValueError(f"binary_mode must be 'threshold' or 'sigmoid', got {binary_mode!r}")
        if not 0 <= binary_dims <= action_dim:
            raise ValueError(f"binary_dims ({binary_dims}) must be in 0..{action_dim}")
        self.action_dim = int(action_dim)
        self.control_dim = int(action_dim)
        self.binary_dims = int(binary_dims)
        self.analog_dims = self.action_dim - self.binary_dims
        self.binary_mode = binary_mode
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        self.default_log_std = float(default_log_std)
        self.eps = float(eps)
        self._u_max = math.atanh(1.0 - self.eps)

    @property
    def n(self) -> int:
        """Total policy output width (`mean` + `log_std` = `2 * action_dim`)."""
        return 2 * self.action_dim

    def _split_params(
        self,
        params: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        log_std: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(params, tuple):
            mean, lstd = params[0].float(), params[1].float()
        else:
            p = params.float()
            d = p.shape[-1]
            if d == 2 * self.action_dim:
                mean, lstd = p[..., :self.action_dim], p[..., self.action_dim:]
            elif d == self.action_dim:
                mean = p
                if log_std is not None:
                    lstd = log_std.float().expand_as(mean)
                else:
                    lstd = torch.full_like(mean, self.default_log_std)
            else:
                raise ValueError(
                    f"Expected params[..., {2 * self.action_dim}] or params[..., {self.action_dim}], got {tuple(p.shape)}"
                )
        lstd = lstd.clamp(self.log_std_min, self.log_std_max)
        return mean, lstd

    def _squashed_log_prob(self, u: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        std = log_std.exp()
        z = (u - mean) / std
        gauss_lp = -0.5 * (z * z) - log_std - self._LOG_SQRT_2PI
        # Numerically stable log(1 - tanh(u)^2) = 2 * (log(2) - u - softplus(-2u))
        log_jac = 2.0 * (self._LOG_2 - u - F.softplus(-2.0 * u))
        return (gauss_lp - log_jac).sum(dim=-1)

    def to_controls(self, actions: torch.Tensor) -> torch.Tensor:
        """Map squashed actions `[..., 8]` in `[-1, 1]` to simulator controls `[..., 8]`."""
        a = actions.float()
        if a.shape[-1] != self.action_dim:
            raise ValueError(f"Expected actions[..., {self.action_dim}], got {tuple(a.shape)}")
        if self.binary_dims == 0:
            return a.clamp(-1.0, 1.0)
        analog = a[..., :self.analog_dims].clamp(-1.0, 1.0)
        raw_bin = a[..., self.analog_dims:]
        if self.binary_mode == "threshold":
            binary = (raw_bin > 0.0).to(torch.float32)
        else:
            binary = (0.5 * (raw_bin.clamp(-1.0, 1.0) + 1.0)).clamp(0.0, 1.0)
        return torch.cat((analog, binary), dim=-1)

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        return self.to_controls(actions)

    def sample(
        self,
        params: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        deterministic: bool = False,
        log_std: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample squashed continuous actions `[..., action_dim]` in `(-1, 1)` and exact `log_prob [...]`.

        Pass the returned actions into `parser(actions)` (or `parser.to_controls(actions)`) to get simulator controls.
        """
        mean, lstd = self._split_params(params, log_std)
        if deterministic:
            u = mean
        else:
            u = mean + lstd.exp() * torch.randn_like(mean)
        u_safe = u.clamp(-self._u_max, self._u_max)
        actions = torch.tanh(u_safe)
        # Recompute through atanh(actions) for log_prob so sample() and log_prob_entropy() are exact inverses in FP32
        u_inv = torch.atanh(actions.clamp(-1.0 + self.eps, 1.0 - self.eps))
        log_prob = self._squashed_log_prob(u_inv, mean, lstd)
        return actions, log_prob

    def log_prob_entropy(
        self,
        params: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        actions: torch.Tensor,
        log_std: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact tanh-squashed `log_prob [...]` and Gaussian `entropy [...]`."""
        mean, lstd = self._split_params(params, log_std)
        a_clamped = actions.float().clamp(-1.0 + self.eps, 1.0 - self.eps)
        u = torch.atanh(a_clamped)
        log_prob = self._squashed_log_prob(u, mean, lstd)
        entropy = (0.5 + self._LOG_SQRT_2PI + lstd).sum(dim=-1)
        return log_prob, entropy


class RumbleAction:
    """Wraps any discrete action parser (e.g. `LookupTableAction` or `MultiDiscreteAction`) with an optional
    `use_item` trigger bit/branch as the 9th control channel (`[..., 9]`).

    Modes:
    - `factored=True` (default): appends a 2-logit `use_item` branch to the wrapped parser.
      - Wrapping `LookupTableAction` (90): `n = 92`, `branch_sizes = (90, 2)`, `sample` returns `[..., 2]`.
      - Wrapping `MultiDiscreteAction` (21): `n = 23`, `branch_sizes = (3,3,3,3,3,2,2,2,2)`, `sample` returns `[..., 9]`.
    - `factored=False`: joint flat discrete space (`n = base.n * 2`, e.g. 180 for `LookupTableAction`),
      `sample` returns `[...]` scalar int64 indices directly compatible with standard single-head discrete PPO.
    """

    def __init__(
        self,
        base_parser=None,
        device: str | torch.device = "cuda",
        factored: bool = True,
    ):
        self.device = torch.device(device)
        self.base = base_parser if base_parser is not None else LookupTableAction(device=self.device)
        self._base_is_multi = isinstance(self.base, MultiDiscreteAction)
        if not factored and self._base_is_multi:
            raise ValueError("factored=False requires a single-head discrete base parser (like LookupTableAction)")
        self.factored = bool(factored)
        self.recordable = type(self.base) is LookupTableAction or bool(getattr(self.base, "recordable", False))
        self.control_dim = 9

        if self.factored:
            if self._base_is_multi:
                self.branch_sizes: tuple[int, ...] = (*self.base.branch_sizes, 2)
                self.n_branches: int = self.base.n_branches + 1
            else:
                self.branch_sizes = (int(self.base.n), 2)
                self.n_branches = 2
            self.n_logits: int = sum(self.branch_sizes)
        else:
            self.branch_sizes = (int(self.base.n) * 2,)
            self.n_branches = 1
            self.n_logits = int(self.base.n) * 2

    @property
    def n(self) -> int:
        return self.n_logits

    def __call__(self, actions: torch.Tensor) -> torch.Tensor:
        """Map discrete action index(es) to `[..., 9]` float32 controls (`[..., :8]` base + `[..., 8]` use_item)."""
        if self.factored:
            if self._base_is_multi:
                base_act = actions[..., :-1]
                use_item = actions[..., -1:].to(torch.float32)
            else:
                if actions.shape[-1] != 2:
                    raise ValueError(f"Expected factored Rumble actions[..., 2], got {tuple(actions.shape)}")
                base_act = actions[..., 0]
                use_item = actions[..., 1:2].to(torch.float32)
            base_ctl = self.base(base_act)
        else:
            base_n = int(self.base.n)
            idx = actions.long()
            base_idx = idx % base_n
            use_item = (idx // base_n).to(torch.float32).unsqueeze(-1)
            base_ctl = self.base(base_idx)
        return torch.cat((base_ctl, use_item), dim=-1)

    def sample(
        self,
        logits: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample Rumble actions and return `(actions, log_prob)`."""
        if logits.shape[-1] != self.n_logits:
            raise ValueError(f"Expected logits[..., {self.n_logits}], got {tuple(logits.shape)}")
        batch_shape = logits.shape[:-1]
        if not self.factored:
            logp_all = F.log_softmax(logits.float().reshape(-1, self.n_logits), dim=-1)
            if deterministic:
                a = logp_all.argmax(dim=-1)
            else:
                a = torch.multinomial(logp_all.exp(), 1).squeeze(-1)
            logp = logp_all.gather(-1, a.unsqueeze(-1)).squeeze(-1)
            return a.reshape(batch_shape), logp.reshape(batch_shape)

        base_logits = logits[..., :-2]
        item_logits = logits[..., -2:]
        if self._base_is_multi:
            base_act, base_lp = self.base.sample(base_logits, deterministic=deterministic)
        else:
            blp_all = F.log_softmax(base_logits.float().reshape(-1, int(self.base.n)), dim=-1)
            if deterministic:
                ba = blp_all.argmax(dim=-1)
            else:
                ba = torch.multinomial(blp_all.exp(), 1).squeeze(-1)
            base_lp = blp_all.gather(-1, ba.unsqueeze(-1)).squeeze(-1).reshape(batch_shape)
            base_act = ba.reshape(*batch_shape, 1)

        ilp_all = F.log_softmax(item_logits.float().reshape(-1, 2), dim=-1)
        if deterministic:
            ia = ilp_all.argmax(dim=-1)
        else:
            ia = torch.multinomial(ilp_all.exp(), 1).squeeze(-1)
        item_lp = ilp_all.gather(-1, ia.unsqueeze(-1)).squeeze(-1).reshape(batch_shape)
        item_act = ia.reshape(*batch_shape, 1)

        return torch.cat((base_act, item_act), dim=-1), base_lp + item_lp

    def log_prob_entropy(
        self,
        logits: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(log_prob [...], entropy [...])` in float32."""
        if logits.shape[-1] != self.n_logits:
            raise ValueError(f"Expected logits[..., {self.n_logits}], got {tuple(logits.shape)}")
        batch_shape = logits.shape[:-1]
        if not self.factored:
            logp_all = F.log_softmax(logits.float().reshape(-1, self.n_logits), dim=-1)
            act = actions.long().reshape(-1)
            logp = logp_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            ent = -(logp_all.exp() * logp_all).sum(dim=-1)
            return logp.reshape(batch_shape), ent.reshape(batch_shape)

        base_logits = logits[..., :-2]
        item_logits = logits[..., -2:]
        if self._base_is_multi:
            base_lp, base_ent = self.base.log_prob_entropy(base_logits, actions[..., :-1])
        else:
            blp_all = F.log_softmax(base_logits.float().reshape(-1, int(self.base.n)), dim=-1)
            ba = actions[..., 0].long().reshape(-1)
            base_lp = blp_all.gather(-1, ba.unsqueeze(-1)).squeeze(-1).reshape(batch_shape)
            base_ent = -(blp_all.exp() * blp_all).sum(dim=-1).reshape(batch_shape)

        ilp_all = F.log_softmax(item_logits.float().reshape(-1, 2), dim=-1)
        ia = actions[..., -1].long().reshape(-1)
        item_lp = ilp_all.gather(-1, ia.unsqueeze(-1)).squeeze(-1).reshape(batch_shape)
        item_ent = -(ilp_all.exp() * ilp_all).sum(dim=-1).reshape(batch_shape)
        return base_lp + item_lp, base_ent + item_ent

    def mask_logits(
        self,
        logits: torch.Tensor,
        state=None,
        has_item: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optionally mask base actions via `base.mask_logits` and mask `use_item=1` where `has_item` is False."""
        out = logits
        if self.factored:
            if state is not None and hasattr(self.base, "mask_logits"):
                base_masked = self.base.mask_logits(out[..., :-2], state)
                out = torch.cat((base_masked, out[..., -2:]), dim=-1)
            if has_item is not None:
                no_item = (~torch.as_tensor(has_item, dtype=torch.bool, device=out.device)).reshape(out.shape[:-1])
                mask = torch.zeros_like(out, dtype=torch.bool)
                mask[..., -1] = no_item
                out = out.masked_fill(mask, -1e4)
            return out

        if has_item is not None:
            base_n = int(self.base.n)
            no_item = (~torch.as_tensor(has_item, dtype=torch.bool, device=out.device)).reshape(out.shape[:-1])
            mask = torch.zeros_like(out, dtype=torch.bool)
            mask[..., base_n:] = no_item.unsqueeze(-1)
            out = out.masked_fill(mask, -1e4)
        return out
