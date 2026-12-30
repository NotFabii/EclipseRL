"""High-throughput GPU-native PPO learner (sim -> obs -> policy -> sim, zero per-step CPU syncs).

Features:
- Pre-allocated GPU rollout buffers (zero per-iteration allocations)
- Zero GPU->CPU syncs during rollout collection and minibatch updates (single sync per iteration)
- Rollout steps and gradient steps are recorded once as CUDA graphs and replayed, so Python never holds up the GPU
- Fused single-pass CUDA PPO loss + sampling kernels, L2-cache micro-batching, and optional dual-stream play_ahead
- Adam or Muon (Newton-Schulz orthogonalized momentum) optimizer + optional BF16 Tensor Core acceleration
- Flexible networks: MLP, Residual SwiGLU, Entity Attention (ball/cars/boost pads), RMSNorm/LayerNorm, action masking
- Any number of GPUs: all gradients live in one flat tensor that is averaged in a single all-reduce per minibatch
"""
from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .distributed import Distributed
from .opponents import OpponentPool, goals_of_first, split_teams
from .optim import MuonWithAuxAdam
from .sim import (fused_ppo_loss, fused_rmsnorm_bwd, fused_rmsnorm_fwd, fused_sample_logits,
                  has_fused_ppo, has_fused_rmsnorm)


@dataclass
class PPOConfig:
    batch_size: int = 100_000          # agent steps per iteration and GPU (over all envs)
    minibatch_size: int = 12_500       # per GPU: with N GPUs every gradient step uses N times as many samples
    epochs: int = 3
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5
    hidden: tuple = (256, 256, 256)
    shared_layers: int = 0             # so many of the first hidden layers are used by policy and critic together: faster
    activation: str = "relu"           # relu, silu, gelu, or swiglu
    norm: str = "none"                 # none, layernorm, or rmsnorm
    residual: bool = False             # residual skip connections on equal-width hidden layers
    attention_dim: int = 0             # >0 enables permutation-invariant entity attention over ball, cars, and boost pads
    attention_heads: int = 4           # attention heads when attention_dim > 0
    optimizer: str = "adam"            # adam or muon (Newton-Schulz orthogonalized momentum + AdamW for 1D/heads)
    muon_lr: float = 0.02              # learning rate for Muon 2D matrix weights
    muon_momentum: float = 0.95        # Nesterov momentum for Muon
    weight_decay: float = 0.0          # decoupled weight decay
    lr_end: float | None = None        # cosine decay target for lr over schedule_steps (None = constant)
    ent_coef_end: float | None = None  # linear decay target for ent_coef over schedule_steps (None = constant)
    schedule_steps: int = 0            # total agent steps for lr_end / ent_coef_end schedules
    target_entropy: float | None = None # adaptive entropy bonus: adjusts ent_coef toward this target (None = off)
    target_entropy_lr: float = 0.05    # log-space adaptation rate for target_entropy
    ema_decay: float = 0.0             # exponential moving average of weights (0 = off, e.g. 0.995)
    mask_actions: bool = False         # mask impossible jump/air actions (LookupTableAction + DefaultObs/ExtObs)
    play_ahead: bool = False           # overlap next rollout & current update on two CUDA streams (1-iter lag, faster)
    bootstrap_time_limit: bool = False # count the value of the final state when a time limit ends an episode
    cuda_graphs: bool = True           # record the training steps as CUDA graphs: same results, much faster
    use_amp: bool = True               # BF16 autocast on Ampere/Ada/Blackwell Tensor Cores
    fused_loss: bool = True            # single-pass CUDA PPO loss + sampling kernels when available
    fp8: bool = False                  # replace qualifying hidden Linear layers with FP8Linear (SM >= 89)
    bc_anchor_path: str | None = None  # optional BC/PPO checkpoint path for frozen KL-anchor regularization
    bc_kl_coef: float = 0.0            # weight of KL(pi_current || pi_anchor) added to PPO loss (0 = off)


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().view(-1, D)
        w = weight.float().contiguous()
        y = torch.empty(orig_shape, dtype=x2.dtype, device=x2.device)
        need_bwd = x.requires_grad or weight.requires_grad
        inv_rms = torch.empty(x2.shape[0], dtype=torch.float32, device=x2.device) if need_bwd else None
        fused_rmsnorm_fwd(x2, w, eps, y, inv_rms)
        if need_bwd:
            ctx.save_for_backward(x2, w, inv_rms)
            ctx.orig_shape = orig_shape
            ctx.w_dtype = weight.dtype
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, w, inv_rms = ctx.saved_tensors
        D = x2.shape[1]
        dy2 = dy.contiguous().view(-1, D)
        if dy2.dtype != x2.dtype:
            dy2 = dy2.to(x2.dtype)
        dx = torch.empty_like(x2)
        dw_scratch = torch.empty(32, D, dtype=torch.float32, device=x2.device)
        dw = torch.empty(D, dtype=torch.float32, device=x2.device)
        fused_rmsnorm_bwd(x2, dy2, w, inv_rms, dx, dw_scratch, dw)
        return dx.view(ctx.orig_shape), dw.to(ctx.w_dtype), None


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (uses single-pass fused CUDA kernel when available)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and has_fused_rmsnorm() and x.dtype in (torch.float32, torch.bfloat16):
            return _FusedRMSNormFn.apply(x, self.weight, self.eps)
        inv = torch.rsqrt(x.float().square().mean(-1, keepdim=True).add_(self.eps)).to(x.dtype)
        return x * inv * self.weight


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "silu":
        return nn.SiLU(inplace=True)
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation {name!r}; expected 'relu', 'silu', 'gelu', or 'swiglu'")


def _make_norm(name: str, dim: int) -> nn.Module | None:
    key = name.lower()
    if key == "none":
        return None
    if key == "layernorm":
        return nn.LayerNorm(dim)
    if key == "rmsnorm":
        return RMSNorm(dim)
    raise ValueError(f"Unknown norm {name!r}; expected 'none', 'layernorm', or 'rmsnorm'")


class SwiGLUBlock(nn.Module):
    """SwiGLU layer with optional pre-norm residual skip (fused gate+up GEMM)."""

    def __init__(self, d_in: int, d_out: int, norm: str = "none", residual: bool = False):
        super().__init__()
        self.residual = bool(residual and d_in == d_out)
        self.pre_norm = _make_norm(norm, d_in) if self.residual else None
        self.gate_up = nn.Linear(d_in, 2 * d_out)
        self.down = nn.Linear(d_out, d_out) if self.residual else None
        self.post_norm = None if self.residual else _make_norm(norm, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre_norm(x) if self.pre_norm is not None else x
        gate, up = self.gate_up(h).chunk(2, dim=-1)
        h = F.silu(gate) * up
        if self.residual:
            return x + self.down(h)
        return self.post_norm(h) if self.post_norm is not None else h


class ResMLPBlock(nn.Module):
    """Pre-norm residual linear+activation block for equal-width hidden layers."""

    def __init__(self, dim: int, activation: str = "relu", norm: str = "none"):
        super().__init__()
        self.norm = _make_norm(norm, dim)
        self.linear = nn.Linear(dim, dim)
        self.act = _make_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) if self.norm is not None else x
        return x + self.act(self.linear(h))


class EntityAttentionEncoder(nn.Module):
    """Permutation-invariant cross-attention over the ball, cars, and all 34 boost pads.

    Works on DefaultObs (car_dim=19) and ExtObs (car_dim=26) for any team size (1v1, 2v2, 3v3, asymmetric).
    Empty zero-padded car slots are masked out automatically.
    """

    def __init__(self, obs_size: int, dim: int, heads: int = 4):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"attention_dim ({dim}) must be divisible by attention_heads ({heads})")
        rem = obs_size - 51
        if rem > 0 and rem % 26 == 0:
            car_dim = 26
        elif rem > 0 and rem % 19 == 0:
            car_dim = 19
        else:
            raise ValueError(f"EntityAttentionEncoder requires DefaultObs or ExtObs layout, got obs_size={obs_size}")
        n_car_slots = rem // car_dim
        if n_car_slots < 2 or n_car_slots % 2 != 0:
            raise ValueError(f"Unexpected car slot count {n_car_slots} for obs_size={obs_size}")
        self.obs_size = obs_size
        self.car_dim = car_dim
        self.n_other = n_car_slots - 1
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.out_dim = 2 * dim

        max_team = n_car_slots // 2
        roles = [1.0] * (max_team - 1) + [-1.0] * max_team
        self.register_buffer("car_role", torch.tensor(roles, dtype=torch.float32).unsqueeze(-1))

        self.self_proj = nn.Linear(17 + car_dim, dim)
        self.ball_proj = nn.Linear(9, dim)
        self.car_proj = nn.Linear(car_dim + 1, dim)
        self.big_pad_proj = nn.Linear(6, dim)
        self.small_pad_proj = nn.Linear(28, dim)
        self.q_norm = RMSNorm(dim)
        self.kv_norm = RMSNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.o_proj = nn.Linear(dim, dim)
        self.out_norm = RMSNorm(self.out_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        ball = obs[:, 0:9]
        prev = obs[:, 9:17]
        pads = obs[:, 17:51]
        self_car = obs[:, 51:51 + self.car_dim]
        other = obs[:, 51 + self.car_dim:].view(B, self.n_other, self.car_dim)

        self_tok = self.self_proj(torch.cat((ball, prev, self_car), dim=-1)).unsqueeze(1)   # [B, 1, D]
        ball_tok = self.ball_proj(ball).unsqueeze(1)                                         # [B, 1, D]
        role = self.car_role.to(dtype=obs.dtype).unsqueeze(0).expand(B, -1, -1)
        car_toks = self.car_proj(torch.cat((other, role), dim=-1))                           # [B, O, D]
        big_pad_tok = self.big_pad_proj(pads[:, :6]).unsqueeze(1)                            # [B, 1, D]
        small_pad_tok = self.small_pad_proj(pads[:, 6:]).unsqueeze(1)                        # [B, 1, D]

        q_in = torch.cat((self_tok, ball_tok), dim=1)                                        # [B, 2, D]
        kv_in = torch.cat((self_tok, car_toks, big_pad_tok, small_pad_tok), dim=1)           # [B, 1+O+2, D]
        L = kv_in.shape[1]

        q = self.q_proj(self.q_norm(q_in)).view(B, 2, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(self.kv_norm(kv_in)).chunk(2, dim=-1)
        k = k.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.heads, self.head_dim).transpose(1, 2)

        # Mask empty car slots (all-zero vectors in 1v1/2v2/asymmetric matches); self & pads are always valid.
        car_empty = other.abs().sum(dim=-1) == 0.0                                           # [B, O]
        attn_mask = obs.new_zeros((B, L), dtype=q.dtype)
        attn_mask[:, 1:1 + self.n_other].masked_fill_(car_empty, -1e4)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask[:, None, None, :])
        attn = attn.transpose(1, 2).contiguous().view(B, 2, self.dim)
        out = q_in + self.o_proj(attn)
        return self.out_norm(out.view(B, self.out_dim))


def _lookup_action_masks() -> tuple[torch.Tensor, torch.Tensor]:
    """Static boolean invalid-action masks for LookupTableAction (90 actions).

    Returns (ground_invalid [90], noflip_air_invalid [90]):
    - On ground: air-only jump=0 controls (indices >= 24 with jump=0) duplicate ground driving.
    - Airborne with no flip (and not upside-down on the roof): jump=1 actions have no effect.
    """
    ground_inv, noflip_inv = [], []
    # Ground loop (24 entries, all jump=0, valid on ground and in air)
    for throttle in (-1, 0, 1):
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    ground_inv.append(False)
                    noflip_inv.append(False)
    # Air / jump loop (66 entries)
    for pitch in (-1, 0, 1):
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        ground_inv.append(jump == 0)
                        noflip_inv.append(jump == 1)
    return torch.tensor(ground_inv, dtype=torch.bool), torch.tensor(noflip_inv, dtype=torch.bool)


def mlp(n_in: int, n_out: int | None, hidden: tuple, activation: str = "relu",
        norm: str = "none", residual: bool = False) -> nn.Sequential:
    """n_out=None: without an output layer."""
    layers, d = [], n_in
    act = activation.lower()
    for h in hidden:
        if act == "swiglu":
            layers.append(SwiGLUBlock(d, h, norm=norm, residual=residual))
        elif residual and d == h:
            layers.append(ResMLPBlock(h, activation=act, norm=norm))
        else:
            layers.append(nn.Linear(d, h))
            nm = _make_norm(norm, h)
            if nm is not None:
                layers.append(nm)
            layers.append(_make_activation(act))
        d = h
    if n_out is not None:
        layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Policy and critic. Supports standard MLPs, Residual SwiGLU, Entity Attention, and action masking."""

    def __init__(self, obs_size: int, n_actions: int, hidden: tuple, shared_layers: int = 0,
                 activation: str = "relu", norm: str = "none", residual: bool = False,
                 attention_dim: int = 0, attention_heads: int = 4, mask_actions: bool = False):
        super().__init__()
        if not 0 <= shared_layers <= len(hidden):
            raise ValueError(f"shared_layers must be between 0 and {len(hidden)}, the number of hidden layers")
        self.obs_size = obs_size
        self.n_actions = n_actions
        self.hidden = tuple(hidden)
        self.shared_layers = shared_layers
        self.activation = activation.lower()
        self.norm = norm.lower()
        self.residual = bool(residual)
        self.attention_dim = int(attention_dim)
        self.attention_heads = int(attention_heads)
        self.mask_actions = bool(mask_actions)

        self.encoder = EntityAttentionEncoder(obs_size, self.attention_dim, self.attention_heads) if self.attention_dim > 0 else None
        stem_in = self.encoder.out_dim if self.encoder is not None else obs_size
        self.shared = mlp(stem_in, None, hidden[:shared_layers], self.activation, self.norm, self.residual)
        n_in = hidden[shared_layers - 1] if shared_layers else stem_in
        self.policy = mlp(n_in, n_actions, hidden[shared_layers:], self.activation, self.norm, self.residual)
        self.critic = mlp(n_in, 1, hidden[shared_layers:], self.activation, self.norm, self.residual)
        self.register_buffer("inputs", None, persistent=False)
        if self.mask_actions and n_actions == 90:
            g_inv, nf_inv = _lookup_action_masks()
            self.register_buffer("_mask_ground_invalid", g_inv, persistent=False)
            self.register_buffer("_mask_noflip_invalid", nf_inv, persistent=False)
        else:
            self.register_buffer("_mask_ground_invalid", None, persistent=False)
            self.register_buffer("_mask_noflip_invalid", None, persistent=False)

    @classmethod
    def from_weights(cls, weights: dict, cfg: dict | None = None) -> ActorCritic:
        """The network a checkpoint's "net" belongs to, with these weights."""
        has_enc = "encoder.self_proj.weight" in weights
        if has_enc:
            car_dim = weights["encoder.self_proj.weight"].shape[1] - 17
            n_other = weights["encoder.car_role"].shape[0]
            obs_size = 51 + (1 + n_other) * car_dim
            att_dim = weights["encoder.self_proj.weight"].shape[0]
        else:
            first_w = next(w for k, w in weights.items()
                           if (k.startswith("shared.") or k.startswith("policy.")) and k.endswith(".weight") and w.ndim == 2)
            obs_size = first_w.shape[1]
            att_dim = 0
        pol_2d = [w.shape for k, w in weights.items() if k.startswith("policy.") and k.endswith(".weight") and w.ndim == 2]
        n_actions = pol_2d[-1][0]

        sizes = {part: [w.shape for k, w in weights.items() if k.startswith(part) and k.endswith(".weight") and w.ndim == 2]
                 for part in ("shared.", "policy.")}
        if cfg and "hidden" in cfg:
            hidden = tuple(cfg["hidden"])
            shared_layers = int(cfg["shared_layers"]) if "shared_layers" in cfg else len(sizes["shared."])
            activation = cfg.get("activation", "relu")
            norm = cfg.get("norm", "none")
            residual = bool(cfg.get("residual", False))
            att_dim = int(cfg.get("attention_dim", att_dim))
            att_heads = int(cfg.get("attention_heads", 4))
            mask_actions = bool(cfg.get("mask_actions", False))
        else:
            layers = sizes["shared."] + sizes["policy."]
            norm_keys = [k for k, w in weights.items()
                         if (k.startswith("shared.") or k.startswith("policy.")) and k.endswith(".weight") and w.ndim == 1]
            if cfg and "norm" in cfg:
                norm = cfg["norm"]
            elif norm_keys:
                norm = "layernorm" if f"{norm_keys[0][:-7]}.bias" in weights else "rmsnorm"
            else:
                norm = "none"
            activation = cfg.get("activation", "relu") if cfg else "relu"
            hidden = tuple(s[0] for s in layers[:-1])
            shared_layers = len(sizes["shared."])
            residual = False
            att_heads = 4
            mask_actions = False

        net = cls(obs_size, n_actions, hidden, shared_layers,
                  activation=activation, norm=norm, residual=residual,
                  attention_dim=att_dim, attention_heads=att_heads, mask_actions=mask_actions)
        net.load_state_dict(weights)
        return net

    def skip_inputs(self, unused):
        """Inputs that are always zero. They stay in the network, but compact() can leave them out of observations."""
        if self.encoder is not None:
            self.inputs = None
            return
        keep = sorted(set(range(self.obs_size)) - set(unused))
        self.inputs = torch.tensor(keep, device=next(self.parameters()).device) if len(keep) < self.obs_size else None

    def compact(self, obs: torch.Tensor) -> torch.Tensor:
        """obs without the unused inputs. All methods take whole and compact observations."""
        return obs if self.inputs is None else obs.index_select(-1, self.inputs)

    def _run(self, net: nn.Sequential, x: torch.Tensor, first: bool) -> torch.Tensor:
        layers = list(net)
        if not layers:
            return x
        if (not torch.is_grad_enabled() and x.is_cuda and x.ndim == 2 and self.norm == "none"
                and not self.residual and self.activation in ("relu", "gelu")):
            dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
            if dt in (torch.float16, torch.bfloat16, torch.float32):
                if x.dtype != dt:
                    x = x.to(dt)
                use_gelu = self.activation == "gelu"
                i = 0
                while i < len(layers):
                    layer = layers[i]
                    if isinstance(layer, nn.Linear):
                        w = layer.weight.index_select(1, self.inputs) if (i == 0 and first and x.shape[-1] != self.obs_size) else layer.weight
                        w = w if w.dtype == dt else w.to(dt)
                        b = layer.bias if layer.bias.dtype == dt else layer.bias.to(dt)
                        if i + 1 < len(layers) and isinstance(layers[i + 1], (nn.ReLU, nn.GELU)):
                            x = torch._addmm_activation(b, x, w.t(), use_gelu=use_gelu)
                            i += 2
                            continue
                        x = F.linear(x, w, b)
                        i += 1
                        continue
                    x = layer(x)
                    i += 1
                return x
        if not first or self.encoder is not None or x.shape[-1] == self.obs_size:
            return net(x)
        first_layer = layers[0]
        if isinstance(first_layer, nn.Linear) or (hasattr(first_layer, "weight") and type(first_layer).__name__ == "FP8Linear"):
            x = F.linear(x, first_layer.weight.index_select(1, self.inputs), first_layer.bias)
            for layer in layers[1:]:
                x = layer(x)
            return x
        if isinstance(first_layer, SwiGLUBlock) and not first_layer.residual:
            w = first_layer.gate_up.weight.index_select(1, self.inputs)
            gate, up = F.linear(x, w, first_layer.gate_up.bias).chunk(2, dim=-1)
            h = F.silu(gate) * up
            x = first_layer.post_norm(h) if first_layer.post_norm is not None else h
            for layer in layers[1:]:
                x = layer(x)
            return x
        return net(x)

    def _apply_action_mask(self, logits: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        if not self.mask_actions or self._mask_ground_invalid is None or obs.shape[-1] < 69:
            return logits
        on_ground = obs[:, 67] > 0.5
        has_flip = obs[:, 68] > 0.5
        on_roof = (obs[:, 59] < 0.0) & (obs[:, 53] < (60.0 / 2300.0))
        no_flip_air = (~on_ground) & (~has_flip) & (~on_roof)
        invalid = (on_ground[:, None] & self._mask_ground_invalid) | (no_flip_air[:, None] & self._mask_noflip_invalid)
        return logits.masked_fill(invalid, -1e4)

    def logits_and_value(self, obs: torch.Tensor, policy: bool = True, critic: bool = True, cast_float: bool = True):
        stem = self.encoder(obs) if self.encoder is not None else obs
        both = len(self.shared) > 0
        x = self._run(self.shared, stem, self.encoder is None) if both else stem
        first_head = (self.encoder is None) and (not both)
        logits = self._run(self.policy, x, first_head) if policy else None
        if logits is not None:
            logits = self._apply_action_mask(logits, obs)
            if cast_float:
                logits = logits.float()
        val = self._run(self.critic, x, first_head).float().squeeze(-1) if critic else None
        return logits, val

    def _sample(self, logits: torch.Tensor, deterministic: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.is_cuda and has_fused_ppo() and logits.dtype in (torch.float32, torch.bfloat16):
            lg = logits.contiguous()
            B = lg.shape[0]
            a = torch.empty(B, dtype=torch.long, device=lg.device)
            logp = torch.empty(B, dtype=torch.float32, device=lg.device)
            u = None if deterministic else torch.rand(B, device=lg.device)
            fused_sample_logits(lg, u, a, logp)
            return a, logp
        logp_all = F.log_softmax(logits.float(), -1)
        if deterministic:
            a = logp_all.argmax(-1)
        else:
            a = torch.multinomial(logp_all.exp(), 1).squeeze(-1)
        logp = logp_all.gather(-1, a[:, None]).squeeze(-1)
        return a, logp

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        logits, _ = self.logits_and_value(obs, critic=False, cast_float=False)
        return self._sample(logits, deterministic)

    def act_and_value(self, obs: torch.Tensor, deterministic: bool = False):
        logits, val = self.logits_and_value(obs, cast_float=False)
        a, logp = self._sample(logits, deterministic)
        return a, logp, val

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.logits_and_value(obs, policy=False)[1]


class RunningStd:
    """Running standard deviation of the discounted return, used to scale rewards."""

    def __init__(self, device):
        self.mean = torch.zeros((), device=device)
        self.var = torch.ones((), device=device)
        self.count = 1e-4

    def update(self, n: float, total: torch.Tensor, total_sq: torch.Tensor):
        """Adds n samples given by their sum and sum of squares (float64)."""
        b_mean = total / n
        b_var = (total_sq / n - b_mean * b_mean).clamp_min(0.0)
        tot = self.count + n
        delta = b_mean - self.mean
        self.mean = (self.mean + delta * (n / tot)).float()
        self.var = ((self.var * self.count + b_var * n + delta * delta * (self.count * n / tot)) / tot).float()
        self.count = tot

    @property
    def std(self):
        return self.var.sqrt().clamp_min(1e-4)


class Recorded:
    """Runs fn(*args), from the second call with the same args on as a recorded CUDA graph.

    A replay repeats exactly the GPU work of the recorded call on the same memory, without any Python in between. So fn
    may only read and write tensors that stay in place, and everything else it depends on has to be in args.
    """

    LIMIT = 32     # recordings kept; each one holds some GPU memory

    def __init__(self, fn, enabled: bool):
        self.fn, self.enabled = fn, enabled
        self.clear()

    def clear(self):
        """Needed when a tensor used by fn was replaced by another one."""
        self.graphs, self.seen = {}, set()

    def __call__(self, *args):
        if not self.enabled:
            return self.fn(*args)
        if args not in self.graphs:
            if args not in self.seen:               # the first call allocates and initialises things: not recordable
                self.seen.add(args)
                return self.fn(*args)
            if len(self.graphs) >= self.LIMIT:
                self.graphs.pop(next(iter(self.graphs)))
            graph = torch.cuda.CUDAGraph()
            cur = torch.cuda.current_stream()
            cap_stream = None if cur == torch.cuda.default_stream() else cur
            with torch.cuda.graph(graph, stream=cap_stream, capture_error_mode="thread_local"):
                self.fn(*args)                      # only recorded, nothing runs yet
            self.graphs[args] = graph
        self.graphs[args].replay()


class PPO:
    """envs: one or more Env, trained together. dist: result of init_distributed() to train on several GPUs; every
    process then has its own envs (with different seeds!) and the same configuration. opponents: plays part of the
    matches against older versions, see OpponentPool."""

    TRUNCATION_SLOTS = 64    # matches per step whose value at a time limit is computed exactly, see collect()
    MICRO_BATCH = 16384      # L2-cache-friendly micro-batch size for gradient accumulation (exact same math)

    def __init__(self, envs: list, cfg: PPOConfig | None = None, device="cuda", dist: Distributed | None = None,
                 opponents: OpponentPool | None = None):
        cfg = cfg or PPOConfig()
        self.envs, self.cfg, self.device = envs, cfg, torch.device(device)
        self.dist = dist or Distributed()
        obs_size, n_actions = envs[0].obs_size, envs[0].actions.n
        assert all(e.obs_size == obs_size and e.actions.n == n_actions for e in envs)
        self.net = ActorCritic(
            obs_size, n_actions, cfg.hidden, cfg.shared_layers,
            activation=cfg.activation, norm=cfg.norm, residual=cfg.residual,
            attention_dim=cfg.attention_dim, attention_heads=cfg.attention_heads,
            mask_actions=cfg.mask_actions,
        ).to(self.device)
        self.net.skip_inputs(set.intersection(*(set(getattr(e, "unused_inputs", ())) for e in envs)))
        self.bc_anchor = None
        if cfg.bc_anchor_path and cfg.bc_kl_coef > 0.0:
            from .bc import BCAnchor
            self.bc_anchor = BCAnchor.from_checkpoint(
                cfg.bc_anchor_path,
                self.net,
                device=self.device,
                action_parser=envs[0].actions,
            )
            if isinstance(self.bc_anchor.model, ActorCritic):
                self.bc_anchor.model.inputs = self.net.inputs
        if cfg.fp8:
            from .fp8 import convert_to_fp8
            convert_to_fp8(self.net)
        self.dist.broadcast_model(self.net)
        if self.dist.enabled:                       # same network, but different actions in every process
            torch.manual_seed((torch.initial_seed() + 7919 * self.dist.rank) % 2**63)
        self.ema_net = copy.deepcopy(self.net).requires_grad_(False) if cfg.ema_decay > 0.0 else None
        self._lr_start = float(cfg.lr)
        self._muon_lr_start = float(cfg.muon_lr)
        self._ent_start = float(cfg.ent_coef)
        # Every .grad is a view into one flat tensor: one all-reduce, one norm and one zero_() for the whole network.
        params = list(self.net.parameters())
        self.flat_grad = torch.zeros(sum(p.numel() for p in params), device=self.device)
        for p, g in zip(params, self.flat_grad.split([p.numel() for p in params])):
            p.grad = g.view_as(p)
        cuda = self.device.type == "cuda"
        # lr and the loss settings are tensors, so that changing them also works with recorded steps.
        self._lr = torch.tensor(cfg.lr, device=self.device)
        self._muon_lr = torch.tensor(cfg.muon_lr, device=self.device)
        self._hyper = torch.zeros(4, device=self.device)
        self._hyper_cpu = torch.zeros(4, pin_memory=True) if cuda else None
        opt_name = cfg.optimizer.lower()
        if opt_name == "adam":
            if cfg.weight_decay != 0.0:
                self.opt = torch.optim.AdamW(self.net.parameters(), lr=self._lr if cuda else cfg.lr, eps=1e-5,
                                             weight_decay=cfg.weight_decay, fused=cuda, capturable=cuda)
            else:
                self.opt = torch.optim.Adam(self.net.parameters(), lr=self._lr if cuda else cfg.lr, eps=1e-5,
                                            fused=cuda, capturable=cuda)
        elif opt_name == "muon":
            muon_p, adam_p = self._split_muon_params()
            self.opt = MuonWithAuxAdam(
                muon_p, adam_p,
                muon_lr=self._muon_lr if cuda else cfg.muon_lr,
                adam_lr=self._lr if cuda else cfg.lr,
                momentum=cfg.muon_momentum,
                weight_decay=cfg.weight_decay,
                adam_eps=1e-5,
                capturable=cuda,
            )
        else:
            raise ValueError(f"Unknown optimizer {cfg.optimizer!r}; expected 'adam' or 'muon'")

        self.amp_enabled = bool(cfg.use_amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self._fused = bool(cfg.fused_loss and cuda and has_fused_ppo() and self.bc_anchor is None)
        self.ret_std = RunningStd(self.device)
        self.obs = [e.reset().clone() for e in envs]    # all agents, overwritten in every step
        # With opponents: per env the agents that learn, the agents played by the old version, and how many matches those
        # are in (always the first ones). Without: None.
        self.opponents = opponents
        self._split = [self._split_env(e) if opponents else None for e in envs]
        self.n_learning = [len(s[0]) if s else e.n_agents for s, e in zip(self._split, envs)]
        if opponents:
            opponents.start(self.net, 0, self.dist.rank)
        self.ret_acc = [torch.zeros(n, device=self.device) for n in self.n_learning]
        n_agents = sum(self.n_learning)
        self.horizon = max(1, -(-cfg.batch_size // n_agents))
        self.dist.check_equal("(horizon, agents, PPOConfig)", (self.horizon, self.n_learning, cfg))

        # Rollout buffers, allocated once (2 slots when play_ahead=True for concurrent rollout & update).
        self._play_ahead = bool(cfg.play_ahead and cuda)
        n = self.agent_steps
        n_in = obs_size if self.net.inputs is None else len(self.net.inputs)
        obs_dtype = torch.bfloat16 if self.amp_enabled else torch.float32
        self._slots = [self._alloc_slot(n, n_in, obs_dtype) for _ in range(2 if self._play_ahead else 1)]
        self._all, self._bufs = self._slots[0]
        if self._play_ahead:
            self._actor_net = copy.deepcopy(self.net).requires_grad_(False)
            self._actor_net.inputs = self.net.inputs
            self._s_roll = torch.cuda.Stream(device=self.device)
            self._s_upd = torch.cuda.Stream(device=self.device)
            self._ready_slot: int | None = None
            self._pending_stats: dict | None = None
            self._pending_names: list = [()] * len(envs)
        else:
            self._actor_net = self.net
            self._s_roll = self._s_upd = None
            self._ready_slot = None
            self._pending_stats = None
            self._pending_names = [()] * len(envs)

        dev = self.device
        self._now = [(torch.zeros(A, dtype=torch.long, device=dev), torch.zeros(A, device=dev), torch.zeros(A, device=dev))
                     for A in self.n_learning]                      # action, logp, value of the current step
        self._t = torch.zeros(1, dtype=torch.long, device=dev)      # current step of the rollout
        self._sums = torch.zeros(7, dtype=torch.float64, device=dev)
        self._std = torch.ones((), device=dev)
        max_mb = min(n, cfg.minibatch_size)
        self._idx = torch.zeros(max_mb, dtype=torch.long, device=dev)
        self._perm = torch.empty(n, dtype=torch.long, device=dev)
        self._losses = torch.zeros(4, device=dev)
        self._bc_kl_coef = torch.tensor(float(cfg.bc_kl_coef), device=dev) if self.bc_anchor is not None else None
        self._bc_kl_loss = torch.zeros((), device=dev) if self.bc_anchor is not None else None
        self._on_rollout_step = None
        if self._fused:
            max_chunk = min(max_mb, self.MICRO_BATCH)
            logit_dtype = torch.bfloat16 if self.amp_enabled else torch.float32
            self._dlogits = torch.empty(max_chunk, n_actions, dtype=logit_dtype, device=dev)
            self._dval = torch.empty(max_chunk, dtype=torch.float32, device=dev)
            self._row_losses = torch.empty(max_chunk, 4, dtype=torch.float32, device=dev)
        else:
            self._dlogits = self._dval = self._row_losses = None
        rec = bool(cfg.cuda_graphs and cuda)
        self._run_act, self._run_step, self._run_gae = (Recorded(f, rec) for f in (self._act, self._act_and_step, self._gae))
        self._run_grad, self._run_opt = Recorded(self._gradient, rec), Recorded(self._optimize, rec)
        self._names = {}        # parts of the reward per (env, recording), see Env.term_names
        self.total_steps = 0
        self.iteration = 0

    def _alloc_slot(self, n: int, n_in: int, obs_dtype: torch.dtype):
        T, dev = self.horizon, self.device
        all_d = {"obs": torch.empty(n, n_in, dtype=obs_dtype, device=dev), "act": torch.empty(n, dtype=torch.long, device=dev),
                 **{k: torch.empty(n, device=dev) for k in ("logp", "rew", "done", "boot", "adv", "ret")}}
        bufs, first = [], 0
        for A in self.n_learning:
            b = {k: v[first:first + T * A].view(T, A, *v.shape[1:]) for k, v in all_d.items()}
            b["val"] = torch.empty(T + 1, A, device=dev)
            bufs.append(b)
            first += T * A
        return all_d, bufs

    def _split_muon_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """2D hidden weight matrices go to Muon; final policy/critic heads and 1D params go to AdamW."""
        head_ids = set()
        for seq in (self.net.policy, self.net.critic):
            if len(seq) > 0:
                for p in seq[-1].parameters():
                    head_ids.add(id(p))
        muon_p, adam_p = [], []
        for p in self.net.parameters():
            if id(p) not in head_ids and p.ndim == 2 and min(p.shape) >= 32:
                muon_p.append(p)
            else:
                adam_p.append(p)
        return muon_p, adam_p

    @torch.no_grad()
    def _sync_actor(self):
        if self._actor_net is not self.net:
            torch._foreach_copy_(list(self._actor_net.parameters()), list(self.net.parameters()))

    def _split_env(self, env):
        matches = self.opponents.n_matches(env.n_sims)
        own, old = split_teams(matches, env.n_cars, self.device)
        return torch.cat((own, torch.arange(matches * env.n_cars, env.n_agents, device=self.device))), old, matches

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def _values(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
            return self._actor_net.value(obs)

    def _final_values(self, env, val: torch.Tensor, trunc: torch.Tensor) -> torch.Tensor:
        """[A]: value of the state in which an agent's episode was cut off by a time limit, 0 for all others."""
        boot = torch.where(trunc, val, 0.0)
        cut = trunc.view(env.n_sims, env.n_cars)[:, 0].to(torch.int32)
        hit, sims = cut.topk(min(self.TRUNCATION_SLOTS, env.n_sims))
        exact = self._values(env.final_obs(sims)).view(-1, env.n_cars)
        boot.view(env.n_sims, env.n_cars)[sims] = exact * hit[:, None]
        return boot

    @torch.no_grad()
    def _act(self, k: int, slot: int = 0):
        """Actions of the learning agents of env k, and the inputs of the later update."""
        _, bufs = self._slots[slot]
        b, split = bufs[k], self._split[k]
        obs = self._actor_net.compact(self.obs[k][split[0]] if split else self.obs[k])
        if obs.dtype != b["obs"].dtype:
            obs = obs.to(b["obs"].dtype)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
            out = self._actor_net.act_and_value(obs)
        for now, x in zip(self._now[k], out):
            now.copy_(x)
        b["obs"].index_copy_(0, self._t, obs[None])
        for name, x in zip(("act", "logp", "val"), self._now[k]):
            b[name].index_copy_(0, self._t, x[None])

    @torch.no_grad()
    def _step(self, k: int, gamma: float, slot: int = 0):
        """Plays one step of env k and stores the outcome."""
        _, bufs = self._slots[slot]
        env, b, split = self.envs[k], bufs[k], self._split[k]
        a, _, val = self._now[k]
        if split:
            own, old, matches = split
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
                a_old, _ = self.opponents.net.act(self.obs[k][old])
            a = torch.empty(env.n_agents, dtype=a.dtype, device=self.device).index_copy_(0, own, a)
            a.index_copy_(0, old, a_old)
        obs, r, term, trunc, goal = env.step(a)
        done = term | trunc
        episodes = done.sum() // env.n_cars
        if self.cfg.bootstrap_time_limit and env.can_truncate:
            if split:
                val = torch.zeros(env.n_agents, device=self.device).index_copy_(0, own, val)
            boot = self._final_values(env, val, trunc)
            b["boot"].index_copy_(0, self._t, (boot[own] if split else boot)[None])
        old_for = old_against = torch.zeros((), device=self.device)
        if split:
            r, done = r[own], done[own]
            old_for, old_against = goals_of_first(goal[:matches])
        self.obs[k].copy_(obs)
        done = done.to(torch.float32)
        b["rew"].index_copy_(0, self._t, r[None])
        b["done"].index_copy_(0, self._t, done[None])
        acc = self.ret_acc[k]
        acc.mul_(gamma).add_(r)
        self._sums += torch.stack([x.double() for x in (
            acc.sum(dtype=torch.float64), acc.square().sum(dtype=torch.float64), (goal > 0).sum(),
            env.sim.final_view().touched.sum(), episodes, old_for, old_against)])
        acc.mul_(1.0 - done)
        self._t += 1

    def _act_and_step(self, k: int, gamma: float, _key, slot: int = 0):
        self._act(k, slot)
        self._step(k, gamma, slot)

    @torch.no_grad()
    def _collect_enqueue(self, slot: int = 0) -> list:
        """Enqueues all GPU work for `horizon` rollout steps into `slot` without syncing to CPU."""
        T, gamma = self.horizon, self.cfg.gamma
        all_d, bufs = self._slots[slot]
        self._sums.zero_()
        all_d["boot"].zero_()
        names = [()] * len(self.envs)
        for k, env in enumerate(self.envs):
            self._t.zero_()
            if hasattr(env, "term_sums"):
                env.term_sums.zero_()
            for _ in range(T):
                key = env.record_key() if self._run_step.enabled and hasattr(env, "record_key") else None
                if key is None:                                     # own Python code in the env: record only the network
                    self._run_act(k, slot)
                    self._step(k, gamma, slot)
                else:
                    ticks = env.elapsed
                    self._run_step(k, gamma, key, slot)
                    env.elapsed = ticks + env.sim.tick_skip         # a replay does not run the Python code of step()
                    env.term_names = self._names.setdefault((k, key), getattr(env, "term_names", ()))
                if k == 0 and self._on_rollout_step is not None:
                    self._on_rollout_step(env)
            names[k] = getattr(env, "term_names", ())
            bufs[k]["val"][T].copy_(self._values(self.obs[k][self._split[k][0]] if self._split[k] else self.obs[k]))
        return names

    @torch.no_grad()
    def _collect_finalize(self, slot: int, names: list) -> dict:
        """Finishes rollout statistics and running return std (single GPU->CPU sync)."""
        _, bufs = self._slots[slot]
        rew_mean = torch.stack([b["rew"].mean() for b in bufs]).mean()
        sums = self.dist.sum_(torch.cat((self._sums, rew_mean.double()[None])))
        self.ret_std.update(float(self.agent_steps * self.dist.world_size), sums[0], sums[1])
        self._std.copy_(self.ret_std.std)
        _, _, goals, touches, episodes, n_for, n_against, rew = sums.tolist()
        stats = {"reward": rew / self.dist.world_size, "goals": int(goals), "touches": touches, "episodes": int(episodes)}
        if self.opponents:
            stats.update(old_goals_for=int(n_for), old_goals_against=int(n_against))
        if any(names):
            stats.update(self._reward_parts(names))
        return stats

    @torch.no_grad()
    def collect(self, slot: int = 0) -> dict:
        """Plays `horizon` steps in every env into the rollout buffers."""
        names = self._collect_enqueue(slot)
        return self._collect_finalize(slot, names)

    def _reward_parts(self, names: list) -> dict:
        """For every part of the reward: mean per agent step (reward/name) and share of the total size
        (reward_share/name), over all envs and GPUs."""
        sums = self.dist.sum_(torch.stack([e.term_sums for e in self.envs])).tolist()
        steps = self.horizon * sum(e.n_agents for e in self.envs) * self.dist.world_size
        mean, size = {}, {}
        for terms, (total, absolute) in zip(names, sums):
            for i, name in enumerate(terms):
                mean[name] = mean.get(name, 0.0) + total[i] / steps
                size[name] = size.get(name, 0.0) + absolute[i] / steps
        whole = sum(size.values()) or 1.0
        return {**{f"reward/{k}": v for k, v in mean.items()}, **{f"reward_share/{k}": v / whole for k, v in size.items()}}

    # ------------------------------------------------------------------ update
    @torch.no_grad()
    def _gae(self, k: int, gamma: float, lam: float, slot: int = 0):
        """Advantages and value targets of env k, from rewards in units of the running return spread."""
        _, bufs = self._slots[slot]
        b = bufs[k]
        val, going = b["val"], 1.0 - b["done"]
        delta = b["rew"] / self._std + gamma * b["boot"] + gamma * val[1:] * going - val[:-1]
        going = going * (gamma * lam)
        last = torch.zeros_like(delta[0])
        for t in reversed(range(self.horizon)):
            last = delta[t] + going[t] * last
            b["adv"][t].copy_(last)
        torch.add(b["adv"], val[:-1], out=b["ret"])

    def _gradient(self, m: int, do_opt: bool = False, slot: int = 0):
        """Gradient of the loss over the samples _idx[:m] (and optimizer step on single GPU when do_opt=True)."""
        self.flat_grad.zero_()
        idx_all = self._idx[:m]
        d, _ = self._slots[slot]
        chunk = self.MICRO_BATCH
        if self._fused:
            for s in range(0, m, chunk):
                e = min(s + chunk, m)
                c = e - s
                idx = idx_all[s:e]
                obs, act, logp_old, adv, ret = (d[k].index_select(0, idx) for k in ("obs", "act", "logp", "adv", "ret"))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
                    logits, val = self.net.logits_and_value(obs, cast_float=False)
                dlogits, dval, rl = self._dlogits[:c], self._dval[:c], self._row_losses[:c]
                fused_ppo_loss(logits.contiguous(), act, logp_old, adv, val, ret, self._hyper, dlogits, dval, rl, total_b=m)
                torch.autograd.backward((logits, val), (dlogits, dval))
                with torch.no_grad():
                    self._losses += rl.sum(0) * (1.0 / m)
        else:
            clip, vf_coef, ent_coef, _ = self._hyper.unbind()
            for s in range(0, m, chunk):
                e = min(s + chunk, m)
                c = e - s
                scale = c / m
                idx = idx_all[s:e]
                obs, act, logp_old, adv, ret = (d[k].index_select(0, idx) for k in ("obs", "act", "logp", "adv", "ret"))
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
                    logits, val = self.net.logits_and_value(obs)
                logp_all = F.log_softmax(logits, -1)
                logp = logp_all.gather(-1, act[:, None]).squeeze(-1)
                entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
                ratio = (logp - logp_old).exp()
                pg = -torch.min(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
                vloss = F.mse_loss(val, ret)
                total_loss = pg + vf_coef * vloss - ent_coef * entropy
                bc_kl = None
                if self.bc_anchor is not None:
                    obs_anchor = obs if obs.dtype == torch.float32 else obs.float()
                    bc_kl = self.bc_anchor.kl_loss(obs_anchor, logits)
                    total_loss = total_loss + self._bc_kl_coef * bc_kl
                (total_loss * scale).backward()
                with torch.no_grad():
                    clipped = ((ratio - 1.0).abs() > clip).to(torch.float32).mean()
                    self._losses += torch.stack((pg, vloss, entropy, clipped)) * scale
                    if bc_kl is not None:
                        self._bc_kl_loss += bc_kl.detach() * scale
        if do_opt:
            self._optimize()

    @torch.no_grad()
    def _optimize(self):
        self.flat_grad.mul_((self._hyper[3] / (self.flat_grad.norm() + 1e-6)).clamp_max(1.0))
        self.opt.step()

    def _apply_schedules(self):
        cfg = self.cfg
        if cfg.schedule_steps <= 0:
            return
        prog = min(1.0, self.total_steps / cfg.schedule_steps)
        if cfg.lr_end is not None:
            lr = cfg.lr_end + 0.5 * (self._lr_start - cfg.lr_end) * (1.0 + math.cos(math.pi * prog))
            scale = lr / self._lr_start if self._lr_start > 0 else 1.0
            mlr = self._muon_lr_start * scale
            if self.device.type == "cuda":
                self._lr.fill_(lr)
                self._muon_lr.fill_(mlr)
            else:
                for g in self.opt.param_groups:
                    g["lr"] = mlr if g.get("is_muon") else lr
        if cfg.ent_coef_end is not None and cfg.target_entropy is None:
            cfg.ent_coef = self._ent_start + (cfg.ent_coef_end - self._ent_start) * prog

    def _adapt_entropy(self, entropy: float):
        cfg = self.cfg
        if cfg.target_entropy is None:
            return
        diff = max(-2.0, min(2.0, float(cfg.target_entropy) - float(entropy)))
        cur = max(1e-5, float(cfg.ent_coef))
        cfg.ent_coef = max(1e-5, min(0.2, cur * math.exp(float(cfg.target_entropy_lr) * diff)))

    @torch.no_grad()
    def _update_ema(self):
        if self.ema_net is None:
            return
        decay = float(self.cfg.ema_decay)
        torch._foreach_lerp_(list(self.ema_net.parameters()), list(self.net.parameters()), 1.0 - decay)

    def _update_enqueue(self, slot: int = 0) -> int:
        """Enqueues all GPU work for GAE + minibatch epochs on `slot` without syncing to CPU."""
        cfg, n = self.cfg, self.agent_steps
        self._apply_schedules()
        if self._hyper_cpu is not None:
            self._hyper_cpu[0] = cfg.clip
            self._hyper_cpu[1] = cfg.vf_coef
            self._hyper_cpu[2] = cfg.ent_coef
            self._hyper_cpu[3] = cfg.max_grad_norm
            self._hyper.copy_(self._hyper_cpu, non_blocking=True)
        else:
            self._hyper.copy_(torch.tensor((cfg.clip, cfg.vf_coef, cfg.ent_coef, cfg.max_grad_norm)))
        self._keep_lr_in_place()
        for k in range(len(self.envs)):
            self._run_gae(k, cfg.gamma, cfg.gae_lambda, slot)
        all_d, _ = self._slots[slot]
        adv = all_d["adv"]
        adv64 = adv.double()
        s1, s2 = self.dist.sum_(torch.stack((adv64.sum(), adv64.square().sum())))
        n_all = n * self.dist.world_size
        adv_std = ((s2 - s1 * s1 / n_all).clamp_min(0.0) / (n_all - 1)).sqrt()
        adv.copy_((adv64 - s1 / n_all) / (adv_std + 1e-8))
        self._losses.zero_()
        if self.bc_anchor is not None:
            self._bc_kl_coef.fill_(float(cfg.bc_kl_coef))
            self._bc_kl_loss.zero_()
        n_mb = 0
        fuse_opt = not self.dist.enabled
        for _ in range(cfg.epochs):
            torch.randperm(n, out=self._perm, device=self.device)
            for idx in self._perm.split(cfg.minibatch_size):
                m = len(idx)
                self._idx[:m].copy_(idx)
                self._run_grad(m, fuse_opt, slot)
                if not fuse_opt:
                    self.dist.mean_(self.flat_grad)
                    self._run_opt()
                n_mb += 1
        return n_mb

    def _update_finalize(self, n_mb: int) -> dict:
        vals = self.dist.mean_(self._losses / max(n_mb, 1)).tolist()
        self._adapt_entropy(vals[2])
        out = {"policy_loss": vals[0], "value_loss": vals[1], "entropy": vals[2], "clip_frac": vals[3]}
        if self.bc_anchor is not None:
            out["bc_kl"] = float(self.dist.mean_(self._bc_kl_loss / max(n_mb, 1)).item())
        return out

    def update(self, slot: int = 0) -> dict:
        """Improves the network with the samples of the last collect()."""
        n_mb = self._update_enqueue(slot)
        return self._update_finalize(n_mb)

    def _keep_lr_in_place(self):
        """Takes over a learning rate that was set in opt.param_groups (schedulers, checkpoints) into the fixed tensor."""
        for g in self.opt.param_groups:
            target = self._muon_lr if g.get("is_muon") else self._lr
            if g.get("capturable") and g["lr"] is not target:
                target.fill_(float(g["lr"]))
                g["lr"] = target

    # ------------------------------------------------------------------ loop
    @property
    def agent_steps(self) -> int:
        """Agent steps per iteration on this GPU, without those of old versions."""
        return self.horizon * sum(self.n_learning)

    def train_iteration(self):
        steps = self.agent_steps * self.dist.world_size
        if not self._play_ahead:
            t0 = time.perf_counter()
            stats = self.collect(0)
            t1 = time.perf_counter()
            info = self.update(0)
            t2 = time.perf_counter()
            collect_s, update_s, wall_s = t1 - t0, t2 - t1, t2 - t0
        else:
            # Prime slot 0 on the very first iteration (or right after load())
            if self._ready_slot is None:
                self._sync_actor()
                with torch.cuda.stream(self._s_roll):
                    names0 = self._collect_enqueue(0)
                    self._pending_stats = self._collect_finalize(0, names0)
                self._s_roll.synchronize()
                self._ready_slot = 0
            cur = self._ready_slot
            nxt = 1 - cur
            stats = self._pending_stats
            t0 = time.perf_counter()
            if self.iteration < 4:
                # Warmup & CUDA graph capture for both slots sequentially (CUDA forbids concurrent capture)
                with torch.cuda.stream(self._s_upd):
                    n_mb = self._update_enqueue(cur)
                    info = self._update_finalize(n_mb)
                self._s_upd.synchronize()
                t1 = time.perf_counter()
                self._sync_actor()
                with torch.cuda.stream(self._s_roll):
                    names_n = self._collect_enqueue(nxt)
                    self._pending_stats = self._collect_finalize(nxt, names_n)
                self._s_roll.synchronize()
                t2 = time.perf_counter()
                collect_s, update_s, wall_s = t2 - t1, t1 - t0, t2 - t0
            else:
                # Steady state: overlap next rollout (_s_roll) with current update (_s_upd) on the GPU!
                with torch.cuda.stream(self._s_roll):
                    names_n = self._collect_enqueue(nxt)
                with torch.cuda.stream(self._s_upd):
                    n_mb = self._update_enqueue(cur)
                with torch.cuda.stream(self._s_upd):
                    info = self._update_finalize(n_mb)
                t_upd = time.perf_counter()
                with torch.cuda.stream(self._s_roll):
                    self._pending_stats = self._collect_finalize(nxt, names_n)
                self._s_roll.synchronize()
                self._s_upd.synchronize()
                with torch.cuda.stream(self._s_roll):
                    self._sync_actor()
                t2 = time.perf_counter()
                collect_s, update_s, wall_s = t2 - t0, t_upd - t0, t2 - t0
            self._ready_slot = nxt

        self.total_steps += steps
        self.iteration += 1
        if self.iteration % 100 == 0:
            self.dist.broadcast_model(self.net)     # different GPU models round differently; stop that from adding up
            self._sync_actor()
        self._update_ema()
        if self.opponents:
            self.opponents.record(stats.get("old_goals_for", 0), stats.get("old_goals_against", 0))
            self.opponents.update(self.net, self.iteration)
        info.update(stats)
        info.update({"steps": self.total_steps, "sps": steps / max(wall_s, 1e-9),
                     "collect_s": collect_s, "update_s": update_s})
        if self.cfg.target_entropy is not None:
            info["ent_coef"] = float(self.cfg.ent_coef)
        return info

    def save(self, path: str):
        """Writes a checkpoint. With several GPUs only process 0 writes; calling it everywhere is fine."""
        if not self.dist.is_main:
            return
        tmp = f"{path}.tmp"
        opt = self.opt.state_dict()
        if opt.get("type") != "muon":
            opt["param_groups"] = [{**g, "lr": float(g["lr"])} for g in opt["param_groups"]]
        from eclipse_rl.provenance import checkpoint_provenance
        payload = {"net": self.net.state_dict(), "opt": opt, "cfg": self.cfg.__dict__,
                   "steps": self.total_steps, "iteration": self.iteration,
                   "ret_std": (self.ret_std.mean, self.ret_std.var, self.ret_std.count),
                   "opponents": self.opponents.state_dict() if self.opponents else None,
                   "provenance": checkpoint_provenance(stage="ppo")}
        if self.ema_net is not None:
            payload["ema_net"] = self.ema_net.state_dict()
        torch.save(payload, tmp)
        os.replace(tmp, path)      # never leaves a half-written checkpoint behind

    def load(self, path: str):
        """Loads a checkpoint, no matter on how many GPUs it was written. Only process 0 needs the file."""
        ck = self.dist.broadcast_object(torch.load(path, map_location="cpu", weights_only=True) if self.dist.is_main else None)
        self.net.load_state_dict(ck["net"])
        self._sync_actor()
        if self.ema_net is not None:
            self.ema_net.load_state_dict(ck.get("ema_net", ck["net"]))
        if ck["opt"].get("type") != "muon":
            for g in ck["opt"]["param_groups"]:         # also reads checkpoints of version 1
                g["capturable"] = self.device.type == "cuda"
        self.opt.load_state_dict(ck["opt"])
        self._keep_lr_in_place()
        self._run_grad.clear()
        self._run_opt.clear()                       # the optimizer has new tensors now
        self._ready_slot = None
        self.total_steps, self.iteration = ck["steps"], ck["iteration"]
        mean, var, count = ck["ret_std"]
        self.ret_std.mean, self.ret_std.var, self.ret_std.count = mean.to(self.device), var.to(self.device), count
        if self.opponents:
            if ck.get("opponents"):
                self.opponents.load_state_dict(ck["opponents"])
            else:
                self.opponents.start(self.net, self.iteration, self.dist.rank)
