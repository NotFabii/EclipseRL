"""GPU On-Policy Policy Distillation & Architecture Migration for EclipseRL v3.2.

Provides:
- `DistillConfig`: configuration for KL/JS policy distillation, value-head distillation, DAgger
  rollout mixing (`beta_teacher` annealing from `1.0 -> 0.0`), optimizer (`adamw`/`adam`/`muon`),
  and mixed precision (`bf16`/`fp16`/`none`).
- `distill_kl_loss`: exact policy divergence (`forward` = `KL(teacher || student)`, `reverse` =
  `KL(student || teacher)`, `js` = Jensen-Shannon) with temperature scaling across all EclipseRL
  action spaces: `LookupTableAction`, `RumbleAction`, `MultiDiscreteAction`, and `ContinuousAction`.
- `PolicyDistiller`:
  - Single Teacher -> Student (e.g. wide MLP / EntityAttention -> compact fast RLBot MLP, or
    MLP -> `GRUActorCritic` recurrent migration).
  - Multi-Specialist Teachers -> 1 Unified Student (`teachers: dict[str, nn.Module]` paired with
    per-specialist environments or labeled observation batches).
  - `distill_on_policy(envs, steps=...)`: live GPU-batched DAgger rollouts + KL/value updates
    inside EclipseRL `Env` with frozen `eval()`/`no_grad()` teacher(s).
  - `distill_offline(obs_dataset, epochs=...)`: fast tensor-batch distillation from collected
    observations (runs on both CPU and CUDA).
  - `save_checkpoint(path)`: writes a 100% `PPO.load()` and `export_rlbot()`-compatible checkpoint
    (`weights_only=True` safe) embedding `checkpoint_provenance(stage="distill")` and `distill_meta`.
"""
from __future__ import annotations

import contextlib
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .actions import ContinuousAction, MultiDiscreteAction, RumbleAction
from .bc import (
    ReplayDataset,
    _DEFAULT_CONT_LOG_STD_MAX,
    _DEFAULT_CONT_LOG_STD_MIN,
    _branch_sizes_for,
    _fresh_adam_state_dict,
    _fresh_muon_state_dict,
    _split_gaussian_params,
    _split_muon_params,
    infer_action_type,
)
from .env import LookupTableAction
from .optim import MuonWithAuxAdam
from .ppo import ActorCritic, PPOConfig, RMSNorm
from .provenance import checkpoint_provenance
from .recurrent import GRUActorCritic

_LOG_2 = math.log(2.0)
_CONTINUOUS_AGREE_TOL = 0.15


# ------------------------------------------------------------------------------ model & action helpers
def _safe_categorical_kl(
    log_p: torch.Tensor,
    log_q: torch.Tensor,
    p: torch.Tensor | None = None,
) -> torch.Tensor:
    """Numerically safe categorical KL(p || q) = sum_a p(a) * (log p(a) - log q(a))."""
    probs = log_p.exp() if p is None else p
    diff = (log_p - log_q).clamp(-1e4, 1e4)
    term = torch.where(probs > 0.0, probs * diff, torch.zeros_like(probs))
    return term.sum(dim=-1).clamp_min(0.0)


def _categorical_div(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    kl_mode: str,
    temperature: float,
) -> torch.Tensor:
    """Categorical divergence between teacher and student logits with temperature scaling."""
    inv_t = 1.0 / float(temperature)
    log_p = F.log_softmax(teacher_logits.float() * inv_t, dim=-1)
    log_q = F.log_softmax(student_logits.float() * inv_t, dim=-1)
    if kl_mode == "forward":
        div = _safe_categorical_kl(log_p, log_q)
    elif kl_mode == "reverse":
        div = _safe_categorical_kl(log_q, log_p)
    elif kl_mode == "js":
        log_m = torch.logaddexp(log_p, log_q) - _LOG_2
        div = 0.5 * (_safe_categorical_kl(log_p, log_m) + _safe_categorical_kl(log_q, log_m))
    else:
        raise ValueError(f"Unknown kl_mode {kl_mode!r}; expected 'forward', 'reverse', or 'js'")
    return div


def _gaussian_kl(
    mu1: torch.Tensor,
    lstd1: torch.Tensor,
    mu2: torch.Tensor,
    lstd2: torch.Tensor,
) -> torch.Tensor:
    """Exact diagonal Gaussian KL(N(mu1, std1^2) || N(mu2, std2^2)) summed over action dims."""
    var1 = (2.0 * lstd1).exp()
    var2 = (2.0 * lstd2).exp()
    return ((lstd2 - lstd1) + (var1 + (mu1 - mu2).square()) / (2.0 * var2) - 0.5).sum(dim=-1).clamp_min(0.0)


def _gaussian_div(
    teacher_params: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    student_params: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    kl_mode: str,
    temperature: float,
    action_parser=None,
) -> torch.Tensor:
    """Closed-form diagonal Gaussian divergence (invariant under tanh squashing)."""
    mu_t, lstd_t = _split_gaussian_params(teacher_params, action_parser)
    mu_s, lstd_s = _split_gaussian_params(student_params, action_parser)

    if temperature != 1.0:
        half_log_t = 0.5 * math.log(float(temperature))
        lstd_t = lstd_t + half_log_t
        lstd_s = lstd_s + half_log_t

    if kl_mode == "forward":
        return _gaussian_kl(mu_t, lstd_t, mu_s, lstd_s)
    if kl_mode == "reverse":
        return _gaussian_kl(mu_s, lstd_s, mu_t, lstd_t)
    if kl_mode == "js":
        # Moment-matched Gaussian midpoint M for smooth, symmetric, non-negative JS proxy
        mu_m = 0.5 * (mu_t + mu_s)
        var_t = (2.0 * lstd_t).exp()
        var_s = (2.0 * lstd_s).exp()
        var_m = (0.5 * (var_t + var_s) + 0.25 * (mu_t - mu_s).square()).clamp_min(1e-10)
        lstd_m = 0.5 * var_m.log()
        return 0.5 * (_gaussian_kl(mu_t, lstd_t, mu_m, lstd_m) + _gaussian_kl(mu_s, lstd_s, mu_m, lstd_m))
    raise ValueError(f"Unknown kl_mode {kl_mode!r}; expected 'forward', 'reverse', or 'js'")


def distill_kl_loss(
    teacher_logits: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    student_logits: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    *,
    action_type: str = "discrete",
    action_parser=None,
    branch_sizes: Sequence[int] | None = None,
    kl_mode: str = "forward",
    temperature: float = 1.0,
    reduction: str = "mean",
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute policy distillation divergence between frozen teacher and student outputs.

    Supports:
    - `kl_mode="forward"` (`KL(teacher || student)` — default, mode-covering)
    - `kl_mode="reverse"` (`KL(student || teacher)` — mode-seeking)
    - `kl_mode="js"` (Jensen-Shannon divergence)
    - All EclipseRL action spaces: `LookupTableAction`, `RumbleAction`, `MultiDiscreteAction`,
      and `ContinuousAction`.
    - Temperature scaling (`T > 0`): scales logits by `1/T` and loss by `T^2` for gradient invariance.
    """
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    mode = kl_mode.lower()
    if mode not in ("forward", "reverse", "js"):
        raise ValueError(f"Unknown kl_mode {kl_mode!r}; expected 'forward', 'reverse', or 'js'")

    atype = (
        infer_action_type(action_parser)
        if (action_type == "auto" or (action_parser is not None and action_type == "discrete" and not isinstance(action_parser, LookupTableAction)))
        else action_type.lower()
    )

    if atype == "discrete":
        div = _categorical_div(teacher_logits, student_logits, mode, temp) * (temp * temp)
    elif atype == "multi_discrete":
        sizes = _branch_sizes_for(action_parser, branch_sizes)
        t_splits = teacher_logits.float().split(sizes, dim=-1)
        s_splits = student_logits.float().split(sizes, dim=-1)
        div = torch.zeros(student_logits.shape[:-1], dtype=torch.float32, device=student_logits.device)
        for t_lg, s_lg in zip(t_splits, s_splits):
            div = div + _categorical_div(t_lg, s_lg, mode, temp)
        div = div * (temp * temp)
    elif atype == "continuous":
        div = _gaussian_div(teacher_logits, student_logits, mode, temp, action_parser=action_parser)
    else:
        raise ValueError(f"Unknown action_type {action_type!r}; expected 'discrete', 'multi_discrete', or 'continuous'")

    if weights is not None:
        w = weights.to(device=div.device, dtype=div.dtype).reshape(div.shape)
        if reduction == "none":
            return div * w
        if reduction == "sum":
            return (div * w).sum()
        if reduction == "mean":
            return (div * w).sum() / w.sum().clamp_min(1e-8)
        raise ValueError(f"Unknown reduction {reduction!r}; expected 'mean', 'sum', or 'none'")

    if reduction == "none":
        return div
    if reduction == "sum":
        return div.sum()
    if reduction == "mean":
        return div.mean()
    raise ValueError(f"Unknown reduction {reduction!r}; expected 'mean', 'sum', or 'none'")


def _forward_logits_and_value(
    model: nn.Module,
    obs: torch.Tensor,
    *,
    hidden: torch.Tensor | None = None,
    dones: torch.Tensor | None = None,
    need_value: bool = True,
    batch_first_3d: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Unified forward pass for `ActorCritic`, `GRUActorCritic`, and custom policy modules.

    Returns `(logits, value_or_None, next_hidden_or_None)`.
    For 3D tensors:
      - If `batch_first_3d=True`: expects `[B, T, D]` and returns `[B, T, n_out]`, `[B, T]`.
      - If `batch_first_3d=False`: expects `[T, B, D]` and returns `[T, B, n_out]`, `[T, B]`.
    """
    if isinstance(model, GRUActorCritic):
        if obs.ndim == 3:
            if batch_first_3d:
                obs_tb = obs.transpose(0, 1).contiguous()
                done_tb = dones.transpose(0, 1).contiguous() if dones is not None else None
                logits_tb, val_tb, next_h = model.forward_sequence(obs_tb, hidden=hidden, done_seq=done_tb)
                logits = logits_tb.transpose(0, 1).contiguous()
                val = val_tb.transpose(0, 1).contiguous() if need_value else None
                return logits, val, next_h
            logits, val, next_h = model.forward_sequence(obs, hidden=hidden, done_seq=dones)
            return logits, (val if need_value else None), next_h
        logits, val, next_h = model.forward_step(obs, hidden=hidden, done=dones)
        return logits, (val if need_value else None), next_h

    if hasattr(model, "logits_and_value"):
        if obs.ndim == 3:
            d0, d1, D = obs.shape
            logits_flat, val_flat = model.logits_and_value(obs.reshape(d0 * d1, D), critic=need_value)
            logits = logits_flat.reshape(d0, d1, -1)
            val = val_flat.reshape(d0, d1) if (need_value and val_flat is not None) else None
            return logits, val, None
        logits, val = model.logits_and_value(obs, critic=need_value)
        return logits, (val if need_value else None), None

    if obs.ndim == 3:
        d0, d1, D = obs.shape
        out = model(obs.reshape(d0 * d1, D))
        if isinstance(out, tuple):
            logits = out[0].reshape(d0, d1, -1)
            val = (
                out[1].reshape(d0, d1)
                if (need_value and len(out) >= 2 and isinstance(out[1], torch.Tensor))
                else None
            )
            return logits, val, None
        return out.reshape(d0, d1, -1), None, None

    out = model(obs)
    if isinstance(out, tuple):
        logits = out[0]
        val = out[1] if (need_value and len(out) >= 2 and isinstance(out[1], torch.Tensor)) else None
        if val is not None and val.ndim == obs.ndim and val.shape[-1] == 1:
            val = val.squeeze(-1)
        return logits, val, None
    return out, None, None


def _sample_action(
    logits: torch.Tensor,
    action_parser=None,
    *,
    deterministic: bool = False,
) -> torch.Tensor:
    """Sample an environment-ready action tensor from `logits` across all 4 EclipseRL action parsers."""
    if action_parser is not None and hasattr(action_parser, "sample"):
        act, _ = action_parser.sample(logits, deterministic=deterministic)
        return act
    logp_all = F.log_softmax(logits.float(), dim=-1)
    if deterministic:
        return logp_all.argmax(dim=-1)
    return torch.multinomial(logp_all.exp(), 1).squeeze(-1)


def _detect_gru_activation_and_norm(model: GRUActorCritic) -> tuple[str, str]:
    """Inspect a `GRUActorCritic` instance to recover its activation and norm names for checkpoint cfg."""
    act = "silu"
    norm = "none"
    if isinstance(model.post_norm, nn.LayerNorm):
        norm = "layernorm"
    elif isinstance(model.post_norm, RMSNorm):
        norm = "rmsnorm"
    if isinstance(model.encoder, nn.Sequential):
        for m in model.encoder:
            if isinstance(m, nn.ReLU):
                act = "relu"
            elif isinstance(m, nn.SiLU):
                act = "silu"
            elif isinstance(m, nn.GELU):
                act = "gelu"
            elif isinstance(m, nn.Tanh):
                act = "tanh"
            elif norm == "none":
                if isinstance(m, nn.LayerNorm):
                    norm = "layernorm"
                elif isinstance(m, RMSNorm):
                    norm = "rmsnorm"
    return act, norm


def _serialize_action_parser(parser) -> dict | None:
    """Convert an EclipseRL action parser to a plain `weights_only=True`-safe dict for checkpoint export."""
    if parser is None:
        return None
    if isinstance(parser, LookupTableAction):
        return {"kind": "lookup"}
    if isinstance(parser, MultiDiscreteAction):
        return {
            "kind": "multi_discrete",
            "branch_values": [[float(v) for v in b] for b in parser.branch_values],
            "mask_boost": bool(parser.mask_boost),
        }
    if isinstance(parser, ContinuousAction):
        return {
            "kind": "continuous",
            "action_dim": int(parser.action_dim),
            "binary_dims": int(parser.binary_dims),
            "binary_mode": str(parser.binary_mode),
            "log_std_min": float(parser.log_std_min),
            "log_std_max": float(parser.log_std_max),
            "default_log_std": float(parser.default_log_std),
            "eps": float(parser.eps),
        }
    if isinstance(parser, RumbleAction):
        return {
            "kind": "rumble",
            "factored": bool(parser.factored),
            "base": _serialize_action_parser(parser.base),
        }
    return None


def _load_teacher_from_path(path: str | os.PathLike) -> nn.Module:
    """Load a teacher policy (`ActorCritic` or `GRUActorCritic`) from a saved EclipseRL checkpoint."""
    ck = torch.load(os.fspath(path), map_location="cpu", weights_only=True)
    if not isinstance(ck, Mapping):
        raise ValueError(f"Expected checkpoint dict in {path}, got {type(ck).__name__}")
    weights = ck.get("net") or ck.get("model_state_dict") or ck
    cfg = dict(ck.get("cfg") or {})
    if "gru.weight_ih_l0" in weights or str(cfg.get("arch", "")).lower() == "gru":
        from .rlbot_export import _gru_from_weights
        return _gru_from_weights(weights, cfg)
    return ActorCritic.from_weights(weights, cfg)


# ------------------------------------------------------------------------------ DistillConfig
@dataclass
class DistillConfig:
    """Configuration for `PolicyDistiller` (on-policy DAgger & offline policy distillation)."""

    lr: float = 1e-3
    lr_end: float | None = 1e-5            # cosine decay target LR (None = constant)
    epochs: int = 10                       # epochs for distill_offline
    total_steps: int = 100_000             # total agent steps for distill_on_policy
    update_epochs: int = 4                 # SGD epochs per collected on-policy rollout batch
    batch_size: int = 8192                 # rollout agent steps per on-policy iteration
    minibatch_size: int = 1024             # minibatch size for gradient updates (on-policy & offline)
    temperature: float = 1.0               # softmax / Gaussian distillation temperature (> 0)
    kl_mode: str = "forward"               # 'forward' = KL(teacher||student), 'reverse', or 'js'
    value_coef: float = 0.5                # value-head MSE distillation weight (0 disables value loss)
    beta_teacher: float | tuple[float, float] = 1.0  # DAgger teacher mix prob start (or (start, end) tuple)
    beta_teacher_end: float = 0.0          # DAgger teacher mix prob end (linearly annealed over steps)
    optimizer: str = "adamw"               # 'adamw', 'adam', or 'muon'
    muon_lr: float = 0.02                  # learning rate for Muon 2D hidden matrices
    muon_momentum: float = 0.95            # Nesterov momentum for Muon
    weight_decay: float = 1e-4             # decoupled weight decay
    amp: str = "bf16"                      # 'bf16', 'fp16', or 'none' (auto-disabled on CPU)
    grad_clip: float = 1.0                 # global gradient norm clip (<= 0 disables clipping)
    seq_len: int = 16                      # BPTT chunk length for GRUActorCritic on-policy updates
    deterministic_teacher: bool = False    # use argmax/mean teacher actions during DAgger rollout
    deterministic_student: bool = False    # use argmax/mean student actions during DAgger rollout
    seed: int = 0

    def __post_init__(self):
        if isinstance(self.beta_teacher, (tuple, list)):
            if len(self.beta_teacher) != 2:
                raise ValueError(f"beta_teacher tuple must have length 2 (start, end), got {self.beta_teacher!r}")
            start, end = float(self.beta_teacher[0]), float(self.beta_teacher[1])
            self.beta_teacher = start
            self.beta_teacher_end = end
        else:
            self.beta_teacher = float(self.beta_teacher)
            self.beta_teacher_end = float(self.beta_teacher_end)
        if not (0.0 <= self.beta_teacher <= 1.0 and 0.0 <= self.beta_teacher_end <= 1.0):
            raise ValueError(
                f"beta_teacher ({self.beta_teacher}) and beta_teacher_end ({self.beta_teacher_end}) must be in [0, 1]"
            )
        if float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if self.kl_mode.lower() not in ("forward", "reverse", "js"):
            raise ValueError(f"Unknown kl_mode {self.kl_mode!r}; expected 'forward', 'reverse', or 'js'")


# ------------------------------------------------------------------------------ PolicyDistiller
class PolicyDistiller:
    """GPU On-Policy (DAgger) & Offline Policy Distillation and Architecture Migration trainer.

    Supports:
    - Single Teacher -> Student (`ActorCritic` -> compact `ActorCritic`, `EntityAttention` -> MLP,
      MLP -> `GRUActorCritic`, etc.).
    - Multi-Specialist Teachers -> 1 Unified Student (`teachers: dict[str, nn.Module]`).
    - All 4 action spaces: `LookupTableAction`, `RumbleAction`, `MultiDiscreteAction`, `ContinuousAction`.
    - `PPO.load()` and `export_rlbot()`-compatible checkpoint export with `checkpoint_provenance(stage="distill")`.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module | Mapping[str, nn.Module] | str | os.PathLike | None = None,
        *,
        teachers: Mapping[str, nn.Module | str | os.PathLike] | None = None,
        action_parser=None,
        cfg: DistillConfig | None = None,
        device: str | torch.device | None = None,
    ):
        self.cfg = cfg or DistillConfig()
        if device is None:
            try:
                self.device = next(student.parameters()).device
            except StopIteration:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        self.student = student.to(self.device)
        self._student_is_gru = isinstance(self.student, GRUActorCritic)

        # Resolve single teacher vs multi-specialist teachers
        if teachers is not None and teacher is not None:
            raise ValueError("Pass either `teacher` or `teachers`, not both")
        raw_teachers = teachers if teachers is not None else teacher
        if raw_teachers is None:
            raise ValueError("PolicyDistiller requires a `teacher` module or `teachers` dict")

        self.teachers: dict[str, nn.Module] = {}
        if isinstance(raw_teachers, Mapping):
            if len(raw_teachers) == 0:
                raise ValueError("`teachers` mapping must not be empty")
            self.is_multi_teacher = True
            for name, mod in raw_teachers.items():
                resolved = _load_teacher_from_path(mod) if isinstance(mod, (str, os.PathLike)) else mod
                self.teachers[str(name)] = self._freeze_teacher(resolved)
            self.teacher: nn.Module | None = None
        else:
            self.is_multi_teacher = False
            resolved = _load_teacher_from_path(raw_teachers) if isinstance(raw_teachers, (str, os.PathLike)) else raw_teachers
            frozen = self._freeze_teacher(resolved)
            self.teachers["default"] = frozen
            self.teacher = frozen

        self.action_parser = None
        self.action_type = "discrete"
        self.branch_sizes: tuple[int, ...] | None = None
        self._configure_action_parser(action_parser)

        # Optimizer
        opt_name = self.cfg.optimizer.lower()
        cuda = self.device.type == "cuda"
        if opt_name == "adamw":
            self.opt = torch.optim.AdamW(
                self.student.parameters(),
                lr=self.cfg.lr,
                eps=1e-5,
                weight_decay=self.cfg.weight_decay,
                fused=cuda,
            )
        elif opt_name == "adam":
            self.opt = torch.optim.Adam(
                self.student.parameters(),
                lr=self.cfg.lr,
                eps=1e-5,
                weight_decay=self.cfg.weight_decay,
                fused=cuda,
            )
        elif opt_name == "muon":
            muon_p, adam_p = _split_muon_params(self.student)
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

        # AMP configuration (auto-disabled on CPU)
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
        self._rng = torch.Generator(device="cpu").manual_seed(int(self.cfg.seed))
        self.history: list[dict[str, float]] = []
        self.epochs_trained: int = 0
        self.steps_trained: int = 0

    def _autocast_ctx(self):
        if self.amp_enabled:
            return torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=True)
        return contextlib.nullcontext()

    def _freeze_teacher(self, mod: nn.Module) -> nn.Module:
        mod = mod.to(self.device)
        mod.eval()
        for p in mod.parameters():
            p.requires_grad_(False)
        return mod

    def _configure_action_parser(self, action_parser) -> None:
        self.action_parser = action_parser
        self.action_type = infer_action_type(action_parser)
        self.branch_sizes = (
            _branch_sizes_for(action_parser) if self.action_type == "multi_discrete" else None
        )

    def _set_lr(self, step: int, total_steps: int) -> float:
        cfg = self.cfg
        if cfg.lr_end is None:
            lr = self._lr_start
        else:
            prog = min(1.0, max(0.0, step / float(max(1, total_steps - 1)))) if total_steps > 1 else 0.0
            lr = cfg.lr_end + 0.5 * (self._lr_start - cfg.lr_end) * (1.0 + math.cos(math.pi * prog))
        ratio = lr / self._lr_start if self._lr_start > 0 else 1.0
        mlr = self._muon_lr_start * ratio
        for g in self.opt.param_groups:
            g["lr"] = mlr if g.get("is_muon") else lr
        return float(lr)

    def _step_optimizer(self, loss: torch.Tensor) -> None:
        self.opt.zero_grad(set_to_none=True)
        clip = float(self.cfg.grad_clip)
        if self._use_scaler:
            self.scaler.scale(loss).backward()
            if isinstance(self.opt, MuonWithAuxAdam):
                inv_scale = 1.0 / max(self.scaler.get_scale(), 1e-12)
                for p in self.student.parameters():
                    if p.grad is not None:
                        p.grad.mul_(inv_scale)
                if clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), clip)
                grads_finite = all(
                    torch.isfinite(p.grad).all().item() for p in self.student.parameters() if p.grad is not None
                )
                if grads_finite:
                    self.opt.step()
            else:
                self.scaler.unscale_(self.opt)
                if clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), clip)
                self.scaler.step(self.opt)
                self.scaler.update()
        else:
            loss.backward()
            if clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), clip)
            self.opt.step()

    def _compute_loss_and_metrics(
        self,
        t_logits: torch.Tensor,
        s_logits: torch.Tensor,
        t_val: torch.Tensor | None,
        s_val: torch.Tensor | None,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float], float]:
        """Compute policy KL/JS loss + optional value-head MSE and distillation metrics in float32."""
        n_out = s_logits.shape[-1]
        t_lg = t_logits.detach().float().reshape(-1, n_out)
        s_lg = s_logits.float().reshape(-1, n_out)
        n_elem = s_lg.shape[0]
        has_w = weights is not None
        sample_w = weights.to(device=s_lg.device, dtype=torch.float32).reshape(n_elem) if has_w else None
        w_sum_f = float(sample_w.sum().clamp_min(1e-8).item()) if has_w else float(n_elem)

        per_kl = distill_kl_loss(
            t_lg,
            s_lg,
            action_type=self.action_type,
            action_parser=self.action_parser,
            branch_sizes=self.branch_sizes,
            kl_mode=self.cfg.kl_mode,
            temperature=self.cfg.temperature,
            reduction="none",
        )
        kl_loss = ((per_kl * sample_w).sum() / sample_w.sum().clamp_min(1e-8)) if has_w else per_kl.mean()

        v_coef = float(self.cfg.value_coef)
        if v_coef > 0.0 and t_val is not None and s_val is not None:
            tv = t_val.detach().float().reshape(n_elem)
            sv = s_val.float().reshape(n_elem)
            per_vmse = (sv - tv).square()
            v_loss = ((per_vmse * sample_w).sum() / sample_w.sum().clamp_min(1e-8)) if has_w else per_vmse.mean()
            total_loss = kl_loss + v_coef * v_loss
            vmse_sum = float((per_vmse.detach() * sample_w).sum().item()) if has_w else float(per_vmse.detach().sum().item())
        else:
            total_loss = kl_loss
            vmse_sum = 0.0

        with torch.no_grad():
            stats: dict[str, float] = {
                "loss": float(total_loss.detach().item() * w_sum_f),
                "kl": float((per_kl.detach() * sample_w).sum().item()) if has_w else float(per_kl.detach().sum().item()),
                "value_mse": vmse_sum,
            }
            if self.action_type == "discrete":
                agree = (s_lg.argmax(dim=-1) == t_lg.argmax(dim=-1)).float()
                stats["top1_agreement"] = float((agree * sample_w).sum().item()) if has_w else float(agree.sum().item())
            elif self.action_type == "multi_discrete":
                sizes = self.branch_sizes
                assert sizes is not None
                t_sp = t_lg.split(sizes, dim=-1)
                s_sp = s_lg.split(sizes, dim=-1)
                all_match = torch.ones(n_elem, dtype=torch.bool, device=s_lg.device)
                branch_sum = torch.zeros(n_elem, dtype=torch.float32, device=s_lg.device)
                for tl, sl in zip(t_sp, s_sp):
                    hit = sl.argmax(dim=-1) == tl.argmax(dim=-1)
                    all_match &= hit
                    branch_sum += hit.float()
                am_f = all_match.float()
                br_f = branch_sum / len(sizes)
                stats["top1_agreement"] = float((am_f * sample_w).sum().item()) if has_w else float(am_f.sum().item())
                stats["branch_agreement"] = float((br_f * sample_w).sum().item()) if has_w else float(br_f.sum().item())
            else:
                mu_t, _ = _split_gaussian_params(t_lg, self.action_parser)
                mu_s, _ = _split_gaussian_params(s_lg, self.action_parser)
                act_t = torch.tanh(mu_t)
                act_s = torch.tanh(mu_s)
                diff = (act_s - act_t).abs()
                agree = (diff < _CONTINUOUS_AGREE_TOL).all(dim=-1).float()
                act_mse = (act_s - act_t).square().mean(dim=-1)
                stats["top1_agreement"] = float((agree * sample_w).sum().item()) if has_w else float(agree.sum().item())
                stats["action_mse"] = float((act_mse * sample_w).sum().item()) if has_w else float(act_mse.sum().item())

        return total_loss, stats, w_sum_f

    # ------------------------------------------------------------------ offline dataset helpers
    def _unpack_single_dataset(
        self,
        data,
        dones=None,
        weights=None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, Any]:
        t_ids = None
        if isinstance(data, ReplayDataset):
            obs = data.obs
            d = dones if dones is not None else data.dones
            w = weights if weights is not None else data.weights
        elif isinstance(data, Mapping):
            if "obs" not in data:
                raise KeyError("Observation dataset mapping must contain 'obs'")
            obs = data["obs"]
            d = dones if dones is not None else data.get("dones", data.get("done"))
            w = weights if weights is not None else data.get("weights", data.get("weight"))
            t_ids = data.get("teacher_ids", data.get("teachers", data.get("labels", data.get("domains"))))
        else:
            obs = data
            d = dones
            w = weights

        obs_t = torch.as_tensor(obs, dtype=torch.float32)
        if obs_t.ndim not in (2, 3):
            raise ValueError(f"Expected 2D [N, D] or 3D [N, T, D] obs, got shape {tuple(obs_t.shape)}")
        d_t = torch.as_tensor(d, dtype=torch.float32) if d is not None else None
        w_t = torch.as_tensor(w, dtype=torch.float32) if w is not None else None
        return obs_t, d_t, w_t, t_ids

    @torch.no_grad()
    def _compute_teacher_targets_for_chunk(
        self,
        teacher: nn.Module,
        obs: torch.Tensor,
        dones: torch.Tensor | None,
        *,
        need_value: bool,
        chunk_size: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        teacher.eval()
        n = obs.shape[0]
        bs = max(1, int(chunk_size))
        logits_parts = []
        val_parts = []
        has_val = need_value
        for s in range(0, n, bs):
            e = min(s + bs, n)
            o_b = obs[s:e].to(self.device, non_blocking=self.device.type == "cuda")
            d_b = dones[s:e].to(self.device, non_blocking=self.device.type == "cuda") if dones is not None else None
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                lg, val, _ = _forward_logits_and_value(teacher, o_b, dones=d_b, need_value=need_value, batch_first_3d=True)
            logits_parts.append(lg.float().to(obs.device))
            if has_val:
                if val is None:
                    has_val = False
                    val_parts.clear()
                else:
                    val_parts.append(val.float().to(obs.device))
        t_logits = torch.cat(logits_parts, dim=0)
        t_val = torch.cat(val_parts, dim=0) if has_val and val_parts else None
        return t_logits, t_val

    def _prepare_offline_tensors(
        self,
        obs_dataset,
        *,
        teacher_ids=None,
        dones=None,
        weights=None,
        chunk_size: int = 4096,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Resolve single- or multi-specialist offline inputs and compute frozen teacher targets."""
        need_value = float(self.cfg.value_coef) > 0.0

        # Case 1: Dict mapping teacher_name -> obs/dataset (multi-specialist)
        if isinstance(obs_dataset, Mapping) and not ("obs" in obs_dataset and "obs" not in self.teachers):
            if len(obs_dataset) == 0:
                raise ValueError("Empty multi-specialist obs_dataset mapping")
            obs_list, tl_list, tv_list, d_list, w_list = [], [], [], [], []
            any_dones = False
            any_weights = False
            all_have_val = need_value

            for name, sub in obs_dataset.items():
                key = str(name)
                if key not in self.teachers:
                    raise KeyError(f"Unknown teacher key {key!r}; available teachers: {list(self.teachers.keys())}")
                o_t, d_t, w_t, _ = self._unpack_single_dataset(sub)
                t_lg, t_v = self._compute_teacher_targets_for_chunk(
                    self.teachers[key], o_t, d_t, need_value=need_value, chunk_size=chunk_size
                )
                obs_list.append(o_t)
                tl_list.append(t_lg)
                if t_v is None:
                    all_have_val = False
                tv_list.append(t_v)
                if d_t is not None:
                    any_dones = True
                d_list.append(d_t)
                if w_t is not None:
                    any_weights = True
                w_list.append(w_t)

            obs_all = torch.cat(obs_list, dim=0)
            tl_all = torch.cat(tl_list, dim=0)
            tv_all = torch.cat(tv_list, dim=0) if (all_have_val and all(v is not None for v in tv_list)) else None
            d_all = (
                torch.cat([d if d is not None else torch.zeros(o.shape[:-1], dtype=torch.float32) for o, d in zip(obs_list, d_list)], dim=0)
                if any_dones
                else None
            )
            w_all = (
                torch.cat([w if w is not None else torch.ones(o.shape[:-1], dtype=torch.float32) for o, w in zip(obs_list, w_list)], dim=0)
                if any_weights
                else None
            )
            return obs_all, tl_all, tv_all, d_all, w_all

        # Case 2: Single dataset (optionally paired with `teacher_ids` for multi-specialist routing)
        obs_t, d_t, w_t, embedded_ids = self._unpack_single_dataset(obs_dataset, dones=dones, weights=weights)
        ids = teacher_ids if teacher_ids is not None else embedded_ids

        if ids is None:
            if self.is_multi_teacher and len(self.teachers) > 1:
                raise ValueError(
                    "Multi-specialist PolicyDistiller requires either a dict {teacher_name: obs} "
                    "or explicit `teacher_ids` matching the samples"
                )
            only_teacher = next(iter(self.teachers.values()))
            t_lg, t_v = self._compute_teacher_targets_for_chunk(
                only_teacher, obs_t, d_t, need_value=need_value, chunk_size=chunk_size
            )
            return obs_t, t_lg, t_v, d_t, w_t

        # Multi-specialist routing by per-sample `teacher_ids` (strings or int indices)
        n = obs_t.shape[0]
        teacher_names = list(self.teachers.keys())
        if isinstance(ids, torch.Tensor):
            id_list = [teacher_names[int(i)] for i in ids.reshape(-1).tolist()]
        elif isinstance(ids, np.ndarray):
            raw_list = ids.reshape(-1).tolist()
            id_list = [teacher_names[int(x)] if isinstance(x, (int, np.integer)) else str(x) for x in raw_list]
        else:
            raw_list = list(ids)
            id_list = [teacher_names[int(x)] if isinstance(x, (int, np.integer)) else str(x) for x in raw_list]

        if len(id_list) != n:
            raise ValueError(f"teacher_ids length ({len(id_list)}) != obs length ({n})")

        groups: dict[str, list[int]] = {}
        for idx_i, key in enumerate(id_list):
            if key not in self.teachers:
                raise KeyError(f"Unknown teacher key {key!r}; available teachers: {teacher_names}")
            groups.setdefault(key, []).append(idx_i)

        tl_all: torch.Tensor | None = None
        tv_all: torch.Tensor | None = None
        all_have_val = need_value

        for key, idx_group in groups.items():
            idx_t = torch.tensor(idx_group, dtype=torch.long, device=obs_t.device)
            sub_obs = obs_t.index_select(0, idx_t)
            sub_d = d_t.index_select(0, idx_t) if d_t is not None else None
            t_lg, t_v = self._compute_teacher_targets_for_chunk(
                self.teachers[key], sub_obs, sub_d, need_value=need_value, chunk_size=chunk_size
            )
            if tl_all is None:
                tl_all = torch.empty((*obs_t.shape[:-1], t_lg.shape[-1]), dtype=torch.float32, device=obs_t.device)
            tl_all.index_copy_(0, idx_t, t_lg)
            if t_v is None:
                all_have_val = False
                tv_all = None
            elif all_have_val:
                if tv_all is None:
                    tv_all = torch.empty(obs_t.shape[:-1], dtype=torch.float32, device=obs_t.device)
                tv_all.index_copy_(0, idx_t, t_v)

        assert tl_all is not None
        return obs_t, tl_all, tv_all, d_t, w_t

    # ------------------------------------------------------------------ Entrypoint 1: Offline distillation
    def distill_offline(
        self,
        obs_dataset,
        epochs: int | None = None,
        *,
        teacher_ids=None,
        dones: torch.Tensor | np.ndarray | None = None,
        weights: torch.Tensor | np.ndarray | None = None,
        batch_size: int | None = None,
        val_obs=None,
        val_teacher_ids=None,
        callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> list[dict[str, float]]:
        """Distill frozen teacher(s) into `self.student` on an offline observation dataset (CPU or CUDA).

        `obs_dataset` may be:
        - A tensor/ndarray `[N, obs_dim]` or `[N_seq, T, obs_dim]` (single teacher, or with `teacher_ids`)
        - A `ReplayDataset` or `{"obs": ..., "dones": ..., "weights": ..., "teacher_ids": ...}` dict
        - A multi-specialist dict `{"1v1": obs_1v1, "2v2": obs_2v2, ...}` matching `teachers.keys()`.
        """
        n_epochs = int(epochs if epochs is not None else self.cfg.epochs)
        bs = max(1, int(batch_size if batch_size is not None else self.cfg.minibatch_size))

        obs_all, tl_all, tv_all, d_all, w_all = self._prepare_offline_tensors(
            obs_dataset, teacher_ids=teacher_ids, dones=dones, weights=weights, chunk_size=max(bs, 4096)
        )
        n = int(obs_all.shape[0])
        if n == 0:
            raise ValueError("Cannot distill on an empty observation dataset")
        bs = min(bs, n)
        n_batches = math.ceil(n / bs)
        total_grad_steps = n_epochs * n_batches
        need_val = float(self.cfg.value_coef) > 0.0 and tv_all is not None

        val_pack = None
        if val_obs is not None:
            val_pack = self._prepare_offline_tensors(val_obs, teacher_ids=val_teacher_ids, chunk_size=max(bs, 4096))

        run_history: list[dict[str, float]] = []
        nb = self.device.type == "cuda"

        for ep in range(n_epochs):
            t0 = time.perf_counter()
            self.student.train()
            perm = torch.randperm(n, generator=self._rng).to(obs_all.device)
            totals: dict[str, float] = {}
            weight_total = 0.0
            last_lr = self._lr_start

            for b_idx in range(n_batches):
                s = b_idx * bs
                e = min(s + bs, n)
                idx = perm[s:e]
                last_lr = self._set_lr(ep * n_batches + b_idx, total_grad_steps)

                o_b = obs_all.index_select(0, idx)
                tl_b = tl_all.index_select(0, idx)
                tv_b = tv_all.index_select(0, idx) if need_val else None
                d_b = d_all.index_select(0, idx) if d_all is not None else None
                w_b = w_all.index_select(0, idx) if w_all is not None else None
                if o_b.device != self.device:
                    o_b = o_b.to(self.device, non_blocking=nb)
                    tl_b = tl_b.to(self.device, non_blocking=nb)
                    if tv_b is not None:
                        tv_b = tv_b.to(self.device, non_blocking=nb)
                    if d_b is not None:
                        d_b = d_b.to(self.device, non_blocking=nb)
                    if w_b is not None:
                        w_b = w_b.to(self.device, non_blocking=nb)

                with self._autocast_ctx():
                    s_lg, s_v, _ = _forward_logits_and_value(
                        self.student, o_b, dones=d_b, need_value=need_val, batch_first_3d=True
                    )
                    loss, b_stats, b_w = self._compute_loss_and_metrics(tl_b, s_lg, tv_b, s_v, weights=w_b)

                self._step_optimizer(loss)
                for k, v in b_stats.items():
                    totals[k] = totals.get(k, 0.0) + v
                weight_total += b_w

            wall_s = time.perf_counter() - t0
            denom = max(weight_total, 1e-8)
            samples_per_epoch = int(obs_all.shape[0] * (obs_all.shape[1] if obs_all.ndim == 3 else 1))
            rec: dict[str, float] = {
                "epoch": float(ep + 1),
                **{k: v / denom for k, v in totals.items()},
                "lr": float(last_lr),
                "sps": float(samples_per_epoch / max(wall_s, 1e-9)),
            }

            if val_pack is not None:
                va = self._evaluate_prepared(*val_pack, batch_size=bs)
                for k, v in va.items():
                    rec[f"val_{k}"] = v

            self.epochs_trained += 1
            self.steps_trained += samples_per_epoch
            self.history.append(rec)
            run_history.append(rec)
            if callback is not None:
                callback(ep + 1, rec)

        return run_history

    @torch.no_grad()
    def _evaluate_prepared(
        self,
        obs_all: torch.Tensor,
        tl_all: torch.Tensor,
        tv_all: torch.Tensor | None,
        d_all: torch.Tensor | None,
        w_all: torch.Tensor | None,
        *,
        batch_size: int = 1024,
    ) -> dict[str, float]:
        n = int(obs_all.shape[0])
        if n == 0:
            return {}
        bs = min(max(1, int(batch_size)), n)
        need_val = float(self.cfg.value_coef) > 0.0 and tv_all is not None
        was_training = self.student.training
        self.student.eval()
        totals: dict[str, float] = {}
        weight_total = 0.0
        nb = self.device.type == "cuda"
        try:
            for s in range(0, n, bs):
                e = min(s + bs, n)
                o_b = obs_all[s:e].to(self.device, non_blocking=nb)
                tl_b = tl_all[s:e].to(self.device, non_blocking=nb)
                tv_b = tv_all[s:e].to(self.device, non_blocking=nb) if need_val else None
                d_b = d_all[s:e].to(self.device, non_blocking=nb) if d_all is not None else None
                w_b = w_all[s:e].to(self.device, non_blocking=nb) if w_all is not None else None
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                    s_lg, s_v, _ = _forward_logits_and_value(
                        self.student, o_b, dones=d_b, need_value=need_val, batch_first_3d=True
                    )
                    _, b_stats, b_w = self._compute_loss_and_metrics(tl_b, s_lg, tv_b, s_v, weights=w_b)
                for k, v in b_stats.items():
                    totals[k] = totals.get(k, 0.0) + v
                weight_total += b_w
        finally:
            if was_training:
                self.student.train()
        denom = max(weight_total, 1e-8)
        return {k: v / denom for k, v in totals.items()}

    @torch.no_grad()
    def evaluate(
        self,
        obs_dataset,
        *,
        teacher_ids=None,
        dones: torch.Tensor | np.ndarray | None = None,
        weights: torch.Tensor | np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> dict[str, float]:
        """Evaluate student vs frozen teacher(s) on `obs_dataset` in `eval()` mode."""
        bs = max(1, int(batch_size if batch_size is not None else self.cfg.minibatch_size))
        pack = self._prepare_offline_tensors(
            obs_dataset, teacher_ids=teacher_ids, dones=dones, weights=weights, chunk_size=max(bs, 4096)
        )
        return self._evaluate_prepared(*pack, batch_size=bs)

    # ------------------------------------------------------------------ Entrypoint 2: On-policy DAgger distillation
    def _resolve_env_pairs(self, envs) -> list[tuple[str, Any]]:
        """Pair each environment with its specialist teacher key."""
        if isinstance(envs, Mapping):
            pairs: list[tuple[str, Any]] = []
            for key, val in envs.items():
                k = str(key)
                if k not in self.teachers:
                    raise KeyError(f"Unknown teacher key {k!r}; available teachers: {list(self.teachers.keys())}")
                if isinstance(val, (list, tuple)):
                    for e in val:
                        pairs.append((k, e))
                else:
                    pairs.append((k, val))
            if not pairs:
                raise ValueError("`envs` mapping must contain at least one Env")
            return pairs

        env_list = list(envs) if isinstance(envs, (list, tuple)) else [envs]
        if not env_list:
            raise ValueError("`envs` must contain at least one Env")

        if not self.is_multi_teacher:
            only_key = next(iter(self.teachers))
            return [(only_key, e) for e in env_list]

        # Multi-specialist: match by env.mode or team-size tag if unambiguous, else 1-to-1 order
        teacher_keys = list(self.teachers.keys())
        matched: list[tuple[str, Any]] = []
        all_matched = True
        for e in env_list:
            mode_k = getattr(e, "mode", None)
            team_k = (
                f"{e.n_blue}v{e.n_cars - e.n_blue}"
                if (hasattr(e, "n_blue") and hasattr(e, "n_cars"))
                else None
            )
            if team_k in self.teachers:
                matched.append((team_k, e))
            elif mode_k in self.teachers:
                matched.append((mode_k, e))
            else:
                all_matched = False
                break
        if all_matched:
            return matched
        if len(env_list) == len(teacher_keys):
            return list(zip(teacher_keys, env_list))
        raise ValueError(
            "For multi-specialist teachers, pass `envs` as a dict {teacher_name: env} "
            f"matching keys {teacher_keys}"
        )

    def distill_on_policy(
        self,
        envs,
        steps: int | None = None,
        *,
        callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> list[dict[str, float]]:
        """Live GPU-batched DAgger policy distillation inside EclipseRL `Env`(s).

        At each iteration:
        1. Collects GPU-batched rollouts mixing teacher and student actions with probability
           `beta_teacher` (annealed linearly from `cfg.beta_teacher` -> `cfg.beta_teacher_end`).
        2. Caches frozen `eval()`/`no_grad()` teacher logits and values on the visited states.
        3. Runs `cfg.update_epochs` minibatch updates (flat minibatches for `ActorCritic`, temporal
           BPTT chunks with `done` masks for `GRUActorCritic`).
        4. Reports `kl`, `top1_agreement`, `value_mse`, `loss`, `beta_teacher`, `lr`, and `sps`.
        """
        env_pairs = self._resolve_env_pairs(envs)
        if self.action_parser is None and hasattr(env_pairs[0][1], "actions"):
            self._configure_action_parser(env_pairs[0][1].actions)

        cfg = self.cfg
        total_steps = int(steps if steps is not None else cfg.total_steps)
        if total_steps <= 0:
            raise ValueError(f"steps must be > 0, got {total_steps}")

        total_agents = sum(int(e.n_agents) for _, e in env_pairs)
        target_batch = min(int(cfg.batch_size), max(total_agents, total_steps))
        horizon = max(1, math.ceil(target_batch / max(1, total_agents)))
        steps_per_iter = horizon * total_agents
        n_iters = max(1, math.ceil(total_steps / steps_per_iter))
        n_upd_epochs = max(1, int(cfg.update_epochs))
        mb_size = max(1, int(cfg.minibatch_size))
        need_val = float(cfg.value_coef) > 0.0
        obs_size = int(env_pairs[0][1].obs_size)
        n_actions = int(env_pairs[0][1].actions.n)
        for t_key, e in env_pairs[1:]:
            if int(e.obs_size) != obs_size or int(e.actions.n) != n_actions:
                raise ValueError(
                    f"All envs must share obs_size ({obs_size}) and actions.n ({n_actions}); "
                    f"env for {t_key!r} has obs_size={e.obs_size}, actions.n={e.actions.n}"
                )

        # Initialize env state and recurrent hidden buffers
        cur_obs = [e.reset().to(self.device).clone() for _, e in env_pairs]
        cur_dones = [torch.zeros(int(e.n_agents), dtype=torch.float32, device=self.device) for _, e in env_pairs]
        s_hiddens = [
            self.student.init_hidden(int(e.n_agents), device=self.device, dtype=torch.float32)
            if self._student_is_gru
            else None
            for _, e in env_pairs
        ]
        t_hiddens = [
            self.teachers[k].init_hidden(int(e.n_agents), device=self.device, dtype=torch.float32)
            if isinstance(self.teachers[k], GRUActorCritic)
            else None
            for k, e in env_pairs
        ]

        # Pre-allocate GPU/CPU rollout buffers once across all iterations
        obs_bufs = [torch.empty((horizon, int(e.n_agents), obs_size), dtype=torch.float32, device=self.device) for _, e in env_pairs]
        tl_bufs = [torch.empty((horizon, int(e.n_agents), n_actions), dtype=torch.float32, device=self.device) for _, e in env_pairs]
        tv_bufs = [
            torch.empty((horizon, int(e.n_agents)), dtype=torch.float32, device=self.device) if need_val else None
            for _, e in env_pairs
        ]
        done_bufs = [torch.empty((horizon, int(e.n_agents)), dtype=torch.float32, device=self.device) for _, e in env_pairs]

        chunk_len = max(1, min(horizon, int(cfg.seq_len))) if self._student_is_gru else horizon
        n_chunks_per_env = math.ceil(horizon / chunk_len) if self._student_is_gru else 1

        # Precompute total gradient steps for cosine LR schedule
        if self._student_is_gru:
            b_per_mb = max(1, mb_size // chunk_len)
            mb_per_epoch = max(1, math.ceil((total_agents * n_chunks_per_env) / b_per_mb))
        else:
            mb_per_epoch = max(1, math.ceil(steps_per_iter / mb_size))
        total_grad_steps = n_iters * n_upd_epochs * mb_per_epoch
        grad_step = 0

        beta_start = float(cfg.beta_teacher)
        beta_end = float(cfg.beta_teacher_end)
        run_history: list[dict[str, float]] = []

        for it in range(n_iters):
            t0 = time.perf_counter()
            prog = (it / float(n_iters - 1)) if n_iters > 1 else 0.0
            beta = beta_start + (beta_end - beta_start) * prog

            # ---------------- 1. GPU-batched DAgger rollout collection (zero per-step CPU syncs)
            self.student.eval()
            any_tv_present = need_val
            chunk_h0s: list[list[torch.Tensor]] = [[] for _ in env_pairs]

            with torch.no_grad():
                for e_idx, (t_key, env) in enumerate(env_pairs):
                    teacher = self.teachers[t_key]
                    teacher.eval()
                    parser = getattr(env, "actions", self.action_parser)
                    obs_b = obs_bufs[e_idx]
                    tl_b = tl_bufs[e_idx]
                    tv_b = tv_bufs[e_idx]
                    done_b = done_bufs[e_idx]
                    n_ag = int(env.n_agents)

                    for t_step in range(horizon):
                        obs = cur_obs[e_idx]
                        done_in = cur_dones[e_idx]
                        obs_b[t_step].copy_(obs)
                        done_b[t_step].copy_(done_in)

                        if self._student_is_gru and (t_step % chunk_len == 0):
                            chunk_h0s[e_idx].append(s_hiddens[e_idx].detach().clone())

                        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                            t_lg, t_v, next_th = _forward_logits_and_value(
                                teacher,
                                obs,
                                hidden=t_hiddens[e_idx],
                                dones=done_in,
                                need_value=need_val,
                            )
                        t_hiddens[e_idx] = next_th
                        tl_b[t_step].copy_(t_lg.float())
                        if need_val:
                            if t_v is None:
                                any_tv_present = False
                            else:
                                tv_b[t_step].copy_(t_v.float())

                        # Student forward needed if DAgger mixes student actions or student is recurrent
                        s_lg = None
                        if beta < 1.0 or self._student_is_gru:
                            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                                s_lg, _, next_sh = _forward_logits_and_value(
                                    self.student,
                                    obs,
                                    hidden=s_hiddens[e_idx],
                                    dones=done_in,
                                    need_value=False,
                                )
                            s_hiddens[e_idx] = next_sh

                        if beta >= 1.0:
                            act = _sample_action(t_lg, parser, deterministic=cfg.deterministic_teacher)
                        elif beta <= 0.0:
                            assert s_lg is not None
                            act = _sample_action(s_lg, parser, deterministic=cfg.deterministic_student)
                        else:
                            assert s_lg is not None
                            a_t = _sample_action(t_lg, parser, deterministic=cfg.deterministic_teacher)
                            a_s = _sample_action(s_lg, parser, deterministic=cfg.deterministic_student)
                            use_t = torch.rand(n_ag, device=self.device) < beta
                            mask = use_t.view(n_ag, *([1] * (a_t.ndim - 1)))
                            act = torch.where(mask, a_t, a_s)

                        next_obs, _, term, trunc, _ = env.step(act)
                        cur_obs[e_idx].copy_(next_obs.to(self.device))
                        cur_dones[e_idx].copy_((term | trunc).to(self.device, dtype=torch.float32))

            # ---------------- 2. Minibatch KL + value distillation updates
            self.student.train()
            totals: dict[str, float] = {}
            weight_total = 0.0
            last_lr = self._lr_start
            use_val = need_val and any_tv_present

            if not self._student_is_gru:
                obs_flat = torch.cat([b.reshape(-1, obs_size) for b in obs_bufs], dim=0)
                tl_flat = torch.cat([b.reshape(-1, n_actions) for b in tl_bufs], dim=0)
                tv_flat = torch.cat([b.reshape(-1) for b in tv_bufs], dim=0) if use_val else None
                n_total = obs_flat.shape[0]
                eff_mb = min(mb_size, n_total)

                for _ in range(n_upd_epochs):
                    perm = torch.randperm(n_total, device=self.device)
                    for s in range(0, n_total, eff_mb):
                        idx = perm[s : min(s + eff_mb, n_total)]
                        last_lr = self._set_lr(grad_step, total_grad_steps)
                        grad_step += 1

                        o_mb = obs_flat.index_select(0, idx)
                        tl_mb = tl_flat.index_select(0, idx)
                        tv_mb = tv_flat.index_select(0, idx) if tv_flat is not None else None

                        with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                            s_lg, s_v, _ = _forward_logits_and_value(self.student, o_mb, need_value=use_val)
                            loss, b_stats, b_w = self._compute_loss_and_metrics(tl_mb, s_lg, tv_mb, s_v)
                        self._step_optimizer(loss)
                        for k, v in b_stats.items():
                            totals[k] = totals.get(k, 0.0) + v
                        weight_total += b_w
            else:
                # Group temporal chunks by length (full chunks of `chunk_len` + optional shorter tail)
                by_len: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]]] = {}
                for e_idx in range(len(env_pairs)):
                    for c_i, t_start in enumerate(range(0, horizon, chunk_len)):
                        t_end = min(t_start + chunk_len, horizon)
                        L = t_end - t_start
                        by_len.setdefault(L, []).append((
                            obs_bufs[e_idx][t_start:t_end],
                            tl_bufs[e_idx][t_start:t_end],
                            tv_bufs[e_idx][t_start:t_end] if use_val else None,
                            done_bufs[e_idx][t_start:t_end],
                            chunk_h0s[e_idx][c_i],
                        ))

                packed_groups = []
                for L, items in by_len.items():
                    o_g = torch.cat([x[0] for x in items], dim=1)          # [L, B_g, D]
                    tl_g = torch.cat([x[1] for x in items], dim=1)         # [L, B_g, n_a]
                    tv_g = torch.cat([x[2] for x in items], dim=1) if use_val else None
                    d_g = torch.cat([x[3] for x in items], dim=1)          # [L, B_g]
                    h0_g = torch.cat([x[4] for x in items], dim=1)         # [layers, B_g, H]
                    packed_groups.append((L, o_g, tl_g, tv_g, d_g, h0_g))

                for _ in range(n_upd_epochs):
                    for L, o_g, tl_g, tv_g, d_g, h0_g in packed_groups:
                        b_tot = o_g.shape[1]
                        b_mb = min(b_tot, max(1, mb_size // L))
                        perm = torch.randperm(b_tot, device=self.device)
                        for s in range(0, b_tot, b_mb):
                            idx = perm[s : min(s + b_mb, b_tot)]
                            last_lr = self._set_lr(grad_step, total_grad_steps)
                            grad_step += 1

                            o_mb = o_g.index_select(1, idx)
                            tl_mb = tl_g.index_select(1, idx)
                            tv_mb = tv_g.index_select(1, idx) if tv_g is not None else None
                            d_mb = d_g.index_select(1, idx)
                            h0_mb = h0_g.index_select(1, idx)

                            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
                                s_lg, s_v, _ = _forward_logits_and_value(
                                    self.student, o_mb, hidden=h0_mb, dones=d_mb, need_value=use_val, batch_first_3d=False
                                )
                                loss, b_stats, b_w = self._compute_loss_and_metrics(tl_mb, s_lg, tv_mb, s_v)
                            self._step_optimizer(loss)
                            for k, v in b_stats.items():
                                totals[k] = totals.get(k, 0.0) + v
                            weight_total += b_w

            wall_s = time.perf_counter() - t0
            self.steps_trained += steps_per_iter
            self.epochs_trained += n_upd_epochs
            denom = max(weight_total, 1e-8)
            rec = {
                "iteration": float(it + 1),
                "steps": float(self.steps_trained),
                **{k: v / denom for k, v in totals.items()},
                "beta_teacher": float(beta),
                "lr": float(last_lr),
                "sps": float(steps_per_iter / max(wall_s, 1e-9)),
            }
            self.history.append(rec)
            run_history.append(rec)
            if callback is not None:
                callback(it + 1, rec)

        return run_history

    # ------------------------------------------------------------------ Checkpoint export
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

        if isinstance(self.student, ActorCritic):
            cfg_dict["hidden"] = tuple(self.student.hidden)
            cfg_dict["shared_layers"] = int(self.student.shared_layers)
            cfg_dict["activation"] = str(self.student.activation)
            cfg_dict["norm"] = str(self.student.norm)
            cfg_dict["residual"] = bool(self.student.residual)
            cfg_dict["attention_dim"] = int(self.student.attention_dim)
            cfg_dict["attention_heads"] = int(self.student.attention_heads)
            cfg_dict["mask_actions"] = bool(self.student.mask_actions)
        elif isinstance(self.student, GRUActorCritic):
            act_name, norm_name = _detect_gru_activation_and_norm(self.student)
            cfg_dict["activation"] = act_name
            cfg_dict["norm"] = norm_name
            cfg_dict["hidden"] = tuple(self.student.encoder_hidden)
        return cfg_dict

    def save_checkpoint(
        self,
        path: str | os.PathLike,
        *,
        ppo_cfg: PPOConfig | Mapping | None = None,
        include_opt: bool = False,
    ) -> str:
        """Save a 100% `PPO.load()` and `export_rlbot()`-compatible checkpoint (`weights_only=True` safe).

        Embeds `checkpoint_provenance(stage="distill")` and `distill_meta` atomically.
        """
        path_str = os.fspath(path)
        parent = os.path.dirname(path_str)
        if parent:
            os.makedirs(parent, exist_ok=True)

        cfg_dict = self._build_ppo_cfg_dict(ppo_cfg)
        net_sd = {k: v.detach().cpu().clone() for k, v in self.student.state_dict().items()}

        if include_opt:
            opt_sd = self.opt.state_dict()
            if opt_sd.get("type") != "muon":
                opt_sd["param_groups"] = [
                    {**g, "lr": float(g["lr"]), "capturable": False} for g in opt_sd["param_groups"]
                ]
        else:
            if cfg_dict.get("optimizer", "adam").lower() == "muon":
                opt_sd = _fresh_muon_state_dict(
                    self.student,
                    muon_lr=cfg_dict.get("muon_lr", 0.02),
                    adam_lr=cfg_dict.get("lr", 5e-4),
                    momentum=cfg_dict.get("muon_momentum", 0.95),
                    weight_decay=cfg_dict.get("weight_decay", 0.0),
                )
            else:
                n_params = sum(1 for _ in self.student.parameters())
                opt_sd = _fresh_adam_state_dict(
                    n_params,
                    lr=cfg_dict.get("lr", 5e-4),
                    weight_decay=cfg_dict.get("weight_decay", 0.0),
                )

        last = self.history[-1] if self.history else {}
        payload: dict[str, Any] = {
            "net": net_sd,
            "opt": opt_sd,
            "cfg": cfg_dict,
            "steps": 0,
            "iteration": 0,
            "ret_std": (torch.zeros((), dtype=torch.float32), torch.ones((), dtype=torch.float32), 1e-4),
            "opponents": None,
            "provenance": checkpoint_provenance(stage="distill"),
            "distill_meta": {
                "epochs_trained": int(self.epochs_trained),
                "steps_trained": int(self.steps_trained),
                "action_type": str(self.action_type),
                "student_class": type(self.student).__name__,
                "teachers": {k: type(v).__name__ for k, v in self.teachers.items()},
                "kl_mode": str(self.cfg.kl_mode),
                "temperature": float(self.cfg.temperature),
                "value_coef": float(self.cfg.value_coef),
                "last_kl": float(last["kl"]) if "kl" in last else None,
                "last_top1_agreement": float(last["top1_agreement"]) if "top1_agreement" in last else None,
                "last_value_mse": float(last["value_mse"]) if "value_mse" in last else None,
            },
        }
        action_spec = _serialize_action_parser(self.action_parser)
        if action_spec is not None:
            payload["action_parser"] = action_spec

        tmp = f"{path_str}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path_str)
        return path_str


__all__ = [
    "DistillConfig",
    "PolicyDistiller",
    "distill_kl_loss",
]
