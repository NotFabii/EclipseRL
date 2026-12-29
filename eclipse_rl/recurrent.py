"""Recurrent & temporal wrappers for EclipseRL v3.0: GPU ring-buffer FrameStackObs and GRUActorCritic.

Designed for zero host synchronizations during GPU rollouts and clean sequence-minibatch PPO updates.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameStackObs:
    """GPU ring-buffer wrapper stacking the last `k` observations per agent, cleanly resetting on `done` masks.

    Supports both:
    - Wrapping an `obs_builder` (e.g. `DefaultObs` / `ExtObs`): `stacked = fs(state, prev_action, done=done)`
    - Direct tensor pushing after `env.step()`: `stacked = fs.push(raw_obs, done=done)`

    Output frames are ordered chronologically `[oldest, ..., newest]` with shape `[n_agents, k * base_obs_dim]`.
    """

    def __init__(self, obs_builder, k: int = 4):
        if int(k) < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.obs_builder = obs_builder
        self.k: int = int(k)
        self._buf: torch.Tensor | None = None          # [A, k, D] ring buffer
        self._ptr: int = 0                             # next write slot in [0, k)
        self._needs_init: bool = True
        self._pending_reset: torch.Tensor | None = None
        self._order_cache: dict[torch.device, list[torch.Tensor]] = {}

    @property
    def uses_ext_state(self) -> bool:
        return bool(getattr(self.obs_builder, "uses_ext_state", False))

    def size(self, *args, **kwargs) -> int:
        return self.k * int(self.obs_builder.size(*args, **kwargs))

    def _orders(self, device: torch.device) -> list[torch.Tensor]:
        orders = self._order_cache.get(device)
        if orders is None:
            # When the newest frame was just written at `slot`, chronological order is
            # [(slot + 1) % k, (slot + 2) % k, ..., slot]
            orders = [
                torch.tensor([(slot + 1 + i) % self.k for i in range(self.k)], dtype=torch.long, device=device)
                for slot in range(self.k)
            ]
            self._order_cache[device] = orders
        return orders

    def reset(self, done_mask: torch.Tensor | None = None) -> None:
        """Reset all agents (`done_mask=None`) or masked agents (`done_mask` `[A]` bool/float).

        Resetting marks those agents so their next observation fills all `k` ring-buffer slots
        (preventing cross-episode leakage with zero host syncs).
        """
        if done_mask is None:
            self._needs_init = True
            self._ptr = 0
            self._pending_reset = None
            if self._buf is not None:
                self._buf.zero_()
            return
        m = done_mask.reshape(-1)
        m_bool = m if m.dtype == torch.bool else (m > 0.5)
        if self._pending_reset is None or self._pending_reset.shape != m_bool.shape or self._pending_reset.device != m_bool.device:
            self._pending_reset = m_bool.clone()
        else:
            self._pending_reset = self._pending_reset | m_bool

    def push(self, obs: torch.Tensor, done: torch.Tensor | None = None) -> torch.Tensor:
        """Write `obs [A, D]` into the GPU ring buffer and return stacked `[A, k * D]` oldest-to-newest.

        If `done` (`[A]` bool/float) is provided (or `reset(done_mask)` was called prior), every done agent's
        entire `k`-frame window is filled with its fresh `obs` in a single vectorized op (zero host syncs).
        """
        if obs.ndim != 2:
            raise ValueError(f"Expected 2D obs [n_agents, obs_dim], got {tuple(obs.shape)}")
        A, D = obs.shape
        if self._buf is None or self._buf.shape != (A, self.k, D) or self._buf.device != obs.device or self._buf.dtype != obs.dtype:
            self._buf = torch.empty((A, self.k, D), device=obs.device, dtype=obs.dtype)
            self._ptr = 0
            self._needs_init = True
            self._pending_reset = None

        if self._needs_init:
            self._buf.copy_(obs.unsqueeze(1).expand(A, self.k, D))
            self._needs_init = False
            self._pending_reset = None
            slot = self._ptr
            self._ptr = (self._ptr + 1) % self.k
        else:
            slot = self._ptr
            self._buf[:, slot, :].copy_(obs)
            self._ptr = (self._ptr + 1) % self.k

            mask = None
            if done is not None:
                d = done.reshape(-1).to(obs.device)
                mask = d if d.dtype == torch.bool else (d > 0.5)
            if self._pending_reset is not None:
                pr = self._pending_reset.to(obs.device)
                mask = pr if mask is None else (mask | pr)
                self._pending_reset = None

            if mask is not None:
                if mask.shape[0] != A:
                    raise ValueError(f"done mask length {mask.shape[0]} does not match n_agents={A}")
                m3 = mask.view(A, 1, 1)
                self._buf.copy_(torch.where(m3, obs.unsqueeze(1), self._buf))

        order = self._orders(obs.device)[slot]
        return self._buf.index_select(1, order).reshape(A, self.k * D)

    def __call__(self, s, prev_action: torch.Tensor, n_blue: int | None = None, done: torch.Tensor | None = None) -> torch.Tensor:
        if n_blue is not None:
            raw = self.obs_builder(s, prev_action, n_blue=n_blue)
        else:
            raw = self.obs_builder(s, prev_action)
        return self.push(raw, done=done)


def _build_norm(norm: str, dim: int) -> nn.Module | None:
    key = norm.lower()
    if key == "none":
        return None
    if key == "layernorm":
        return nn.LayerNorm(dim)
    if key == "rmsnorm":
        from .ppo import RMSNorm
        return RMSNorm(dim)
    raise ValueError(f"Unknown norm {norm!r}; expected 'none', 'layernorm', or 'rmsnorm'")


def _build_act(activation: str) -> nn.Module:
    key = activation.lower()
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "silu":
        return nn.SiLU(inplace=True)
    if key == "gelu":
        return nn.GELU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown activation {activation!r}; expected 'relu', 'silu', 'gelu', or 'tanh'")


class GRUActorCritic(nn.Module):
    """Recurrent actor-critic: MLP encoder + `nn.GRU` + `policy_head` & `value_head`.

    Supports:
    - Single-step rollout inference (`forward_step` / `act_and_value`) carrying hidden state & masking on `done`
    - Sequence minibatch PPO updates (`forward_sequence`) with exact per-timestep `done_seq` hidden resets
    - Clean compatibility with `convert_to_fp8(..., skip_names=("policy_head", "value_head"))`
    """

    def __init__(
        self,
        obs_size: int,
        n_actions: int,
        encoder_hidden: tuple[int, ...] = (256,),
        gru_hidden: int = 256,
        num_layers: int = 1,
        activation: str = "silu",
        norm: str = "layernorm",
    ):
        super().__init__()
        self.obs_size = int(obs_size)
        self.n_actions = int(n_actions)
        self.encoder_hidden = tuple(int(h) for h in encoder_hidden)
        self.gru_hidden = int(gru_hidden)
        self.num_layers = int(num_layers)

        layers: list[nn.Module] = []
        d = self.obs_size
        for h in self.encoder_hidden:
            layers.append(nn.Linear(d, h))
            nm = _build_norm(norm, h)
            if nm is not None:
                layers.append(nm)
            layers.append(_build_act(activation))
            d = h
        self.encoder = nn.Sequential(*layers) if layers else nn.Identity()
        self.gru = nn.GRU(input_size=d, hidden_size=self.gru_hidden, num_layers=self.num_layers, batch_first=False)
        self.post_norm = _build_norm(norm, self.gru_hidden)
        self.policy_head = nn.Linear(self.gru_hidden, self.n_actions)
        self.value_head = nn.Linear(self.gru_hidden, 1)

        # Orthogonal initialization for stable recurrent RL training
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.orthogonal_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.zeros_(self.value_head.bias)

    def init_hidden(
        self,
        batch_size: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Create initial zero hidden state `[num_layers, batch_size, gru_hidden]`."""
        p = next(self.parameters())
        dev = p.device if device is None else torch.device(device)
        dt = p.dtype if dtype is None else dtype
        return torch.zeros((self.num_layers, int(batch_size), self.gru_hidden), device=dev, dtype=dt)

    @staticmethod
    def mask_hidden(hidden: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """Zero out hidden state for agents where `done` (`[B]` bool/float) is True."""
        B = hidden.shape[1]
        keep = (1.0 - done.reshape(B).to(device=hidden.device, dtype=hidden.dtype)).view(1, B, 1)
        return hidden * keep

    def _heads(self, gru_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.post_norm(gru_out) if self.post_norm is not None else gru_out
        logits = self.policy_head(h).float()
        values = self.value_head(h).float().squeeze(-1)
        return logits, values

    def forward_step(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step rollout forward.

        Args:
            obs: `[B, obs_size]`
            hidden: `[num_layers, B, gru_hidden]` or `None` (zeros)
            done: optional `[B]` mask indicating agents whose episode reset *before* `obs`
        Returns:
            `(logits [B, n_actions], value [B], next_hidden [num_layers, B, gru_hidden])`
        """
        if obs.ndim != 2:
            raise ValueError(f"forward_step expects 2D obs [B, obs_size], got {tuple(obs.shape)}")
        B = obs.shape[0]
        h = self.init_hidden(B, device=obs.device, dtype=obs.dtype) if hidden is None else hidden
        if done is not None:
            h = self.mask_hidden(h, done)
        enc = self.encoder(obs).unsqueeze(0)          # [1, B, D]
        out, next_h = self.gru(enc, h.contiguous())   # [1, B, H]
        logits, value = self._heads(out.squeeze(0))
        return logits, value, next_h

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        hidden: torch.Tensor | None = None,
        done_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sequence minibatch forward for recurrent PPO updates.

        Args:
            obs_seq: `[T, B, obs_size]`
            hidden: `[num_layers, B, gru_hidden]` initial hidden state before `t=0` (or `None`)
            done_seq: optional `[T, B]` mask where `done_seq[t, b]` is True/1 if agent `b` reset
                *entering* timestep `t` (matching `forward_step(obs_seq[t], h, done_seq[t])`).
        Returns:
            `(logits [T, B, n_actions], values [T, B], last_hidden [num_layers, B, gru_hidden])`
        """
        if obs_seq.ndim != 3:
            raise ValueError(f"forward_sequence expects 3D obs_seq [T, B, obs_size], got {tuple(obs_seq.shape)}")
        T, B, D = obs_seq.shape
        enc = self.encoder(obs_seq.reshape(T * B, D)).reshape(T, B, -1)
        h = self.init_hidden(B, device=enc.device, dtype=enc.dtype) if hidden is None else hidden.to(dtype=enc.dtype)

        if done_seq is None:
            gru_out, last_h = self.gru(enc, h.contiguous())
        else:
            if done_seq.shape != (T, B):
                raise ValueError(f"Expected done_seq shape {(T, B)}, got {tuple(done_seq.shape)}")
            keep = (1.0 - done_seq.to(device=enc.device, dtype=enc.dtype)).unsqueeze(-1)  # [T, B, 1]
            outs = []
            cur_h = h
            for t in range(T):
                cur_h = cur_h * keep[t].unsqueeze(0)
                out_t, cur_h = self.gru(enc[t : t + 1], cur_h.contiguous())
                outs.append(out_t)
            gru_out = torch.cat(outs, dim=0)
            last_h = cur_h

        logits, values = self._heads(gru_out)
        return logits, values, last_h

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dispatch 2D `[B, D]` to `forward_step` and 3D `[T, B, D]` to `forward_sequence`."""
        if obs.ndim == 2:
            return self.forward_step(obs, hidden=hidden, done=done)
        if obs.ndim == 3:
            return self.forward_sequence(obs, hidden=hidden, done_seq=done)
        raise ValueError(f"Expected 2D or 3D obs, got shape {tuple(obs.shape)}")

    def act_and_value(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor | None = None,
        done: torch.Tensor | None = None,
        deterministic: bool = False,
        action_parser=None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step rollout action sampling.

        Returns `(action, log_prob, value, next_hidden)`.
        """
        logits, value, next_h = self.forward_step(obs, hidden=hidden, done=done)
        if action_parser is not None and hasattr(action_parser, "sample"):
            act, logp = action_parser.sample(logits, deterministic=deterministic)
        else:
            logp_all = F.log_softmax(logits, dim=-1)
            if deterministic:
                act = logp_all.argmax(dim=-1)
            else:
                act = torch.multinomial(logp_all.exp(), 1).squeeze(-1)
            logp = logp_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        return act, logp, value, next_h


def recurrent_ppo_loss(
    model: GRUActorCritic,
    obs_seq: torch.Tensor,
    actions_seq: torch.Tensor,
    old_logp_seq: torch.Tensor,
    adv_seq: torch.Tensor,
    ret_seq: torch.Tensor,
    init_hidden: torch.Tensor | None = None,
    done_seq: torch.Tensor | None = None,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    action_parser=None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped PPO loss over a `[T, B, ...]` sequence minibatch for `GRUActorCritic`.

    Supports discrete single-head actions (`actions_seq: [T, B]`) as well as any `action_parser`
    exposing `log_prob_entropy(logits, actions)` (`MultiDiscreteAction`, `ContinuousAction`, `RumbleAction`).
    """
    logits, values, _ = model.forward_sequence(obs_seq, hidden=init_hidden, done_seq=done_seq)
    if action_parser is not None and hasattr(action_parser, "log_prob_entropy"):
        logp, ent = action_parser.log_prob_entropy(logits, actions_seq)
    else:
        logp_all = F.log_softmax(logits, dim=-1)
        logp = logp_all.gather(-1, actions_seq.long().unsqueeze(-1)).squeeze(-1)
        ent = -(logp_all.exp() * logp_all).sum(dim=-1)

    ratio = (logp - old_logp_seq.float()).clamp(-20.0, 20.0).exp()
    adv = adv_seq.float()
    pg_loss = -torch.minimum(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
    v_loss = F.mse_loss(values, ret_seq.float())
    entropy = ent.mean()
    loss = pg_loss + vf_coef * v_loss - ent_coef * entropy
    with torch.no_grad():
        clip_frac = ((ratio - 1.0).abs() > clip).float().mean().item()
    metrics = {
        "policy_loss": float(pg_loss.detach().item()),
        "value_loss": float(v_loss.detach().item()),
        "entropy": float(entropy.detach().item()),
        "clip_frac": float(clip_frac),
    }
    return loss, metrics
