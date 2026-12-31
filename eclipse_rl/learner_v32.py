"""v3.2 Stats-Driven Auto-Tuner and Published Step-Efficiency Learner Upgrades for EclipseRL.

All algorithms in this module follow clean, published reinforcement learning literature:
- KL-targeted adaptive learning rate (Schulman et al., PPO 2017; Rudin et al., RSL-RL 2022)
- Gradient Noise Scale / SNR (McCandlish et al., OpenAI 2018) & Dormant Neuron Fraction (Sokar et al., ICML 2023)
- HL-Gauss distributional categorical critic (Farebrother et al., ICML 2024)
- Symlog / symexp value target compression (Hafner et al., DreamerV3 2023)
- PopArt adaptive value normalization (Hessel et al., AAAI 2019)
- Dual-Clip PPO (Ye et al., AAAI 2020) & Simple Policy Optimization / SPO (Xie et al., 2024)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "AutoTunerConfig",
    "AutoTuner",
    "GNSMonitor",
    "compute_model_health",
    "symlog",
    "symexp",
    "hl_gauss_targets",
    "hl_gauss_loss",
    "decode_hl_gauss",
    "HLGaussCritic",
    "PopArtValueNorm",
    "clip_advantages",
    "dual_clip_ppo_loss",
    "spo_loss",
    "compute_explained_variance",
]


# ==============================================================================
# 1. Symlog / Symexp Value Compression (Hafner et al., DreamerV3 2023)
# ==============================================================================


def symlog(x: torch.Tensor) -> torch.Tensor:
    """Symmetric logarithm: sign(x) * ln(|x| + 1)."""
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of symlog: sign(x) * (exp(|x|) - 1), safely clamped against FP32 overflow."""
    return torch.sign(x) * torch.expm1(x.abs().clamp_max(80.0))


# ==============================================================================
# 2. HL-Gauss Distributional Categorical Critic (Farebrother et al., ICML 2024)
# ==============================================================================


def hl_gauss_targets(
    targets: torch.Tensor,
    v_min: float = -10.0,
    v_max: float = 10.0,
    num_bins: int = 51,
    sigma_ratio: float = 0.75,
    use_symlog: bool = False,
) -> torch.Tensor:
    """Project scalar targets onto categorical histogram bins via truncated Gaussian CDFs.

    Args:
        targets: Scalar target values of arbitrary shape `[...]`.
        v_min: Lower bound of bin support (in symlog space if `use_symlog=True`).
        v_max: Upper bound of bin support (in symlog space if `use_symlog=True`).
        num_bins: Number of categorical bins `K`.
        sigma_ratio: Ratio of Gaussian smoothing std to bin width (0.75 recommended by Farebrother et al., 2024).
        use_symlog: Apply `symlog(targets)` before histogram projection.

    Returns:
        Probability distribution tensor of shape `[..., num_bins]` summing to 1 along the last axis.
    """
    if num_bins < 2:
        raise ValueError(f"num_bins must be >= 2, got {num_bins}")
    if v_max <= v_min:
        raise ValueError(f"v_max ({v_max}) must be greater than v_min ({v_min})")

    y = targets.float()
    if use_symlog:
        y = symlog(y)
    y = y.clamp(v_min, v_max)

    edges = torch.linspace(v_min, v_max, num_bins + 1, device=y.device, dtype=torch.float32)
    bin_width = (v_max - v_min) / float(num_bins)
    sigma = max(float(sigma_ratio) * bin_width, 1e-6)
    inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)

    # CDF at every bin edge: [..., num_bins + 1]
    cdf = 0.5 * (1.0 + torch.erf((edges - y.unsqueeze(-1)) * inv_sqrt2_sigma))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    z = (cdf[..., -1:] - cdf[..., :1]).clamp_min(1e-8)
    probs = probs / z
    # Ensure exact normalization in case of extreme edge clamping
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def decode_hl_gauss(
    logits: torch.Tensor,
    bin_centers: torch.Tensor,
    use_symlog: bool = False,
) -> torch.Tensor:
    """Decode categorical bin logits `[..., K]` into expected scalar values `[...]`."""
    probs = F.softmax(logits.float(), dim=-1)
    centers = bin_centers.to(device=probs.device, dtype=torch.float32)
    val = (probs * centers).sum(dim=-1)
    return symexp(val) if use_symlog else val


def hl_gauss_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    v_min: float = -10.0,
    v_max: float = 10.0,
    num_bins: int = 51,
    sigma_ratio: float = 0.75,
    use_symlog: bool = False,
) -> torch.Tensor:
    """Cross-entropy loss between predicted bin logits `[..., K]` and HL-Gauss target distributions."""
    target_probs = hl_gauss_targets(
        targets,
        v_min=v_min,
        v_max=v_max,
        num_bins=num_bins,
        sigma_ratio=sigma_ratio,
        use_symlog=use_symlog,
    )
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


class HLGaussCritic(nn.Module):
    """Distributional categorical value head using HL-Gauss (Farebrother et al., ICML 2024).

    Can be used either as:
    - A standalone linear head (`in_features=D`) mapping hidden features `[B, D]` -> logits `[B, num_bins]`, or
    - A stateless codec (`in_features=None`) paired with an external MLP outputting `[B, num_bins]` logits.
    """

    def __init__(
        self,
        in_features: int | None = None,
        num_bins: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        sigma_ratio: float = 0.75,
        symlog_targets: bool = False,
    ):
        super().__init__()
        if num_bins < 2:
            raise ValueError(f"num_bins must be >= 2, got {num_bins}")
        if v_max <= v_min:
            raise ValueError(f"v_max ({v_max}) must be greater than v_min ({v_min})")

        self.in_features = in_features
        self.num_bins = int(num_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.sigma_ratio = float(sigma_ratio)
        self.symlog_targets = bool(symlog_targets)

        edges = torch.linspace(self.v_min, self.v_max, self.num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)
        self.head = nn.Linear(in_features, self.num_bins) if in_features is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project features to bin logits (or pass through logits if `in_features=None`)."""
        return self.head(x) if self.head is not None else x

    def hl_gauss_targets(self, targets: torch.Tensor) -> torch.Tensor:
        """Compute HL-Gauss target probability distributions `[..., num_bins]` using registered support edges."""
        y = targets.float()
        if self.symlog_targets:
            y = symlog(y)
        y = y.clamp(self.v_min, self.v_max)
        bin_width = (self.v_max - self.v_min) / float(self.num_bins)
        sigma = max(self.sigma_ratio * bin_width, 1e-6)
        inv_sqrt2_sigma = 1.0 / (math.sqrt(2.0) * sigma)
        edges = self.edges.to(device=y.device, dtype=torch.float32)
        cdf = 0.5 * (1.0 + torch.erf((edges - y.unsqueeze(-1)) * inv_sqrt2_sigma))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
        z = (cdf[..., -1:] - cdf[..., :1]).clamp_min(1e-8)
        probs = probs / z
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def hl_gauss_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Cross-entropy loss between predicted bin logits and HL-Gauss target probabilities."""
        target_probs = self.hl_gauss_targets(targets)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()

    def decode_value(self, logits: torch.Tensor) -> torch.Tensor:
        """Expected scalar value decoded from categorical logits."""
        return decode_hl_gauss(logits, self.centers, use_symlog=self.symlog_targets)

    def predict_value(self, x: torch.Tensor) -> torch.Tensor:
        """Forward features through head and decode expected scalar values."""
        return self.decode_value(self.forward(x))


# ==============================================================================
# 3. PopArt Adaptive Value Normalization (Hessel et al., AAAI 2019)
# ==============================================================================


class PopArtValueNorm(nn.Module):
    """Preserving Outputs Precisely while Adaptively Rescaling Targets (Hessel et al., AAAI 2019).

    Maintains debiased exponential moving statistics `(mean, std)` of value targets and rescales
    a linear critic output layer `(W, b)` in-place whenever statistics update so unnormalized
    value predictions `V(s) = std * (W h(s) + b) + mean` stay strictly invariant.
    """

    def __init__(
        self,
        beta: float = 3e-4,
        min_std: float = 1e-4,
        max_std: float = 1e6,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.beta = float(beta)
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.eps = float(eps)

        self.register_buffer("mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("std", torch.ones((), dtype=torch.float64))
        self.register_buffer("_mean_ema", torch.zeros((), dtype=torch.float64))
        self.register_buffer("_sq_ema", torch.zeros((), dtype=torch.float64))
        self.register_buffer("_debias", torch.zeros((), dtype=torch.float64))

    def normalize(self, targets: torch.Tensor) -> torch.Tensor:
        """Normalize raw return targets to zero-mean, unit-variance space."""
        mu = self.mean.to(device=targets.device, dtype=torch.float64)
        sigma = self.std.to(device=targets.device, dtype=torch.float64)
        return ((targets.to(torch.float64) - mu) / sigma).to(targets.dtype)

    def denormalize(self, normalized_values: torch.Tensor) -> torch.Tensor:
        """Map normalized critic predictions back to unnormalized return units."""
        mu = self.mean.to(device=normalized_values.device, dtype=torch.float64)
        sigma = self.std.to(device=normalized_values.device, dtype=torch.float64)
        return (normalized_values.to(torch.float64) * sigma + mu).to(normalized_values.dtype)

    @torch.no_grad()
    def rescale_layer(
        self,
        linear: nn.Linear,
        old_mean: torch.Tensor,
        old_std: torch.Tensor,
        new_mean: torch.Tensor,
        new_std: torch.Tensor,
    ) -> None:
        """Rescale linear critic output `(W, b)` in-place to preserve unnormalized predictions."""
        scale = (old_std / new_std).to(device=linear.weight.device, dtype=torch.float64)
        w_new = linear.weight.data.to(torch.float64) * scale
        linear.weight.data.copy_(w_new.to(linear.weight.dtype))
        if linear.bias is not None:
            b_old = linear.bias.data.to(torch.float64)
            om = old_mean.to(device=linear.bias.device, dtype=torch.float64)
            os_ = old_std.to(device=linear.bias.device, dtype=torch.float64)
            nm = new_mean.to(device=linear.bias.device, dtype=torch.float64)
            ns = new_std.to(device=linear.bias.device, dtype=torch.float64)
            b_new = (os_ * b_old + om - nm) / ns
            linear.bias.data.copy_(b_new.to(linear.bias.dtype))

    @torch.no_grad()
    def update(
        self,
        targets: torch.Tensor,
        linear: nn.Linear | None = None,
        dist_sum_fn=None,
        world_size: int = 1,
    ) -> tuple[float, float]:
        """Update running `(mean, std)` from a batch of returns and preserve output on `linear`.

        Args:
            targets: Batch of scalar returns on CPU or CUDA.
            linear: Final `nn.Linear(..., 1)` layer of the critic to rescale in-place.
            dist_sum_fn: Optional distributed all-reduce sum helper (`Distributed.sum_`).
            world_size: Number of distributed workers (used with `dist_sum_fn`).

        Returns:
            Updated `(mean, std)` as Python floats.
        """
        t64 = targets.detach().to(torch.float64).reshape(-1)
        if t64.numel() == 0:
            return float(self.mean.item()), float(self.std.item())

        batch_mean = t64.mean()
        batch_sq = t64.square().mean()
        if dist_sum_fn is not None and world_size > 1:
            packed = dist_sum_fn(torch.stack((batch_mean, batch_sq)))
            batch_mean = packed[0] / float(world_size)
            batch_sq = packed[1] / float(world_size)

        old_mean = self.mean.clone()
        old_std = self.std.clone()

        beta = self.beta
        self._mean_ema.mul_(1.0 - beta).add_(batch_mean.to(self._mean_ema.device) * beta)
        self._sq_ema.mul_(1.0 - beta).add_(batch_sq.to(self._sq_ema.device) * beta)
        self._debias.mul_(1.0 - beta).add_(beta)

        denom = self._debias.clamp_min(self.eps)
        new_mean = self._mean_ema / denom
        new_sq = self._sq_ema / denom
        new_var = (new_sq - new_mean * new_mean).clamp_min(self.min_std * self.min_std)
        new_std = new_var.sqrt().clamp(self.min_std, self.max_std)

        self.mean.copy_(new_mean)
        self.std.copy_(new_std)

        if linear is not None:
            self.rescale_layer(linear, old_mean, old_std, new_mean, new_std)

        return float(new_mean.item()), float(new_std.item())


# ==============================================================================
# 4. Gradient Noise Scale / SNR Monitor (McCandlish et al., OpenAI 2018)
# ==============================================================================


class GNSMonitor:
    """Lightweight Gradient Noise Scale & SNR monitor (McCandlish et al., 2018).

    Tracks minibatch gradient squared norms `||g_i||^2` and the averaged gradient norm `||G||^2`
    using pre-allocated GPU/CPU buffers with zero per-minibatch host syncs (100% CUDA-graph safe).
    """

    def __init__(self, num_params: int | None = None, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self._num_params = int(num_params) if num_params is not None else None
        if self._num_params is not None:
            self._sum_grad: torch.Tensor | None = torch.zeros(
                self._num_params, dtype=torch.float32, device=self.device
            )
        else:
            self._sum_grad = None
        self._sum_norm_sq = torch.zeros((), dtype=torch.float64, device=self.device)
        self._count_t = torch.zeros((), dtype=torch.int64, device=self.device)

    @torch.no_grad()
    def reset(self) -> None:
        """Zero accumulators at the start of an update window / epoch."""
        if self._sum_grad is not None:
            self._sum_grad.zero_()
        self._sum_norm_sq.zero_()
        self._count_t.zero_()

    @torch.no_grad()
    def record_flat(self, flat_grad: torch.Tensor) -> None:
        """Accumulate a single flattened minibatch gradient vector (CUDA-graph capturable)."""
        g = flat_grad.detach().reshape(-1)
        if self._sum_grad is None:
            self._num_params = g.numel()
            self.device = g.device
            self._sum_grad = torch.zeros(self._num_params, dtype=torch.float32, device=self.device)
            self._sum_norm_sq = self._sum_norm_sq.to(self.device)
            self._count_t = self._count_t.to(self.device)
        if g.dtype == torch.float32:
            self._sum_grad.add_(g)
        else:
            self._sum_grad.add_(g.float())
        self._sum_norm_sq.add_(g.square().sum(dtype=torch.float64))
        self._count_t.add_(1)

    record_grad = record_flat

    @torch.no_grad()
    def record_model(self, model: nn.Module) -> None:
        """Convenience helper for standalone modules without a shared flat_grad buffer."""
        grads = [p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None]
        if not grads:
            return
        self.record_flat(torch.cat(grads))

    @torch.no_grad()
    def compute(self, minibatch_size: int = 1, count: int | None = None) -> dict[str, float]:
        """Compute `signal_share_pct`, `grad_snr`, and `b_simple` (`b_crit`) from recorded minibatches.

        Uses the unbiased two-scale McCandlish et al. (2018) estimator across `K` minibatches:
            S_small = (1 / K) * sum_i ||g_i||^2
            S_big   = ||(1 / K) * sum_i g_i||^2
            |G|^2   = (K * S_big - S_small) / (K - 1)
            tr(Sig) = (B_small * K / (K - 1)) * (S_small - S_big)
            B_simple = tr(Sig) / |G|^2
        """
        k = int(count) if count is not None else int(self._count_t.item())
        b_small = max(1.0, float(minibatch_size))
        if k <= 0 or self._sum_grad is None:
            return {
                "signal_share_pct": 0.0,
                "grad_snr": 0.0,
                "b_simple": 0.0,
                "b_crit": 0.0,
                "mean_grad_norm": 0.0,
                "avg_grad_norm": 0.0,
                "num_batches": 0.0,
            }

        sum_norm_sq = float(self._sum_norm_sq.item())
        sum_grad_norm_sq = float(self._sum_grad.double().square().sum().item())

        s_small = max(0.0, sum_norm_sq / float(k))
        s_big = max(0.0, sum_grad_norm_sq / float(k * k))
        mean_grad_norm = math.sqrt(s_small)
        avg_grad_norm = math.sqrt(s_big)

        if k == 1:
            return {
                "signal_share_pct": 100.0 if s_small > 0.0 else 0.0,
                "grad_snr": 0.0,
                "b_simple": b_small,
                "b_crit": b_small,
                "mean_grad_norm": mean_grad_norm,
                "avg_grad_norm": avg_grad_norm,
                "num_batches": 1.0,
            }

        # Unbiased signal energy & per-sample noise trace
        kf = float(k)
        raw_signal_sq = (kf * s_big - s_small) / (kf - 1.0)
        signal_sq = max(0.0, raw_signal_sq)
        noise_per_mb = max(0.0, (kf / (kf - 1.0)) * (s_small - s_big))
        noise_trace = b_small * noise_per_mb

        eps = 1e-12
        if s_small <= eps:
            signal_share_pct = 0.0
            grad_snr = 0.0
            b_simple = 0.0
        else:
            signal_share_pct = max(0.0, min(100.0, 100.0 * signal_sq / (s_small + eps)))
            if noise_per_mb <= eps:
                grad_snr = 1e6 if signal_sq > eps else 0.0
                b_simple = 0.0
            else:
                grad_snr = min(1e6, signal_sq / (noise_per_mb + eps))
                denom = max(signal_sq, 1e-6 * s_small + eps)
                b_simple = min(1e9, noise_trace / denom)

        return {
            "signal_share_pct": float(signal_share_pct),
            "grad_snr": float(grad_snr),
            "b_simple": float(b_simple),
            "b_crit": float(b_simple),
            "mean_grad_norm": float(mean_grad_norm),
            "avg_grad_norm": float(avg_grad_norm),
            "num_batches": float(k),
        }


@torch.no_grad()
def compute_model_health(
    model: nn.Module,
    last_activations: torch.Tensor | Sequence[torch.Tensor] | None = None,
    dormant_threshold: float = 0.025,
) -> dict[str, float]:
    """Compute lightweight network health telemetry: global `weight_norm` and optional `dormant_frac`.

    Dormant neuron definition follows Sokar et al. (ICML 2023): a neuron whose mean absolute
    activation is `<= dormant_threshold` times the mean across its layer is classified as dormant.
    """
    sq_sum = 0.0
    for p in model.parameters():
        if p.requires_grad and p.is_floating_point():
            sq_sum += float(p.detach().float().square().sum().item())
    out: dict[str, float] = {"weight_norm": math.sqrt(max(0.0, sq_sum))}

    if last_activations is not None:
        acts = [last_activations] if isinstance(last_activations, torch.Tensor) else list(last_activations)
        total_neurons = 0
        dormant_neurons = 0
        tau = float(dormant_threshold)
        for a in acts:
            if a is None or a.numel() == 0:
                continue
            flat = a.detach().float()
            if flat.ndim == 1:
                scores = flat.abs()
            else:
                # Average over all leading batch/time dimensions, preserving neuron axis (-1)
                reduce_dims = tuple(range(flat.ndim - 1))
                scores = flat.abs().mean(dim=reduce_dims)
            layer_mean = float(scores.mean().item())
            n_units = int(scores.numel())
            total_neurons += n_units
            if layer_mean <= 1e-12:
                dormant_neurons += n_units
            else:
                dormant_neurons += int((scores <= tau * layer_mean).sum().item())
        out["dormant_frac"] = float(dormant_neurons / total_neurons) if total_neurons > 0 else 0.0

    return out


# ==============================================================================
# 5. Noise-Filtering Policy Losses (Dual-Clip PPO, SPO, Advantage Clamping)
# ==============================================================================


def clip_advantages(adv: torch.Tensor, adv_clip: float = 0.0) -> torch.Tensor:
    """Clamp extreme normalized advantage outliers to `[-adv_clip, adv_clip]` when `adv_clip > 0`."""
    if adv_clip > 0.0:
        return adv.clamp(-float(adv_clip), float(adv_clip))
    return adv


def dual_clip_ppo_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    adv: torch.Tensor,
    clip: float | torch.Tensor = 0.2,
    dual_clip_c: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dual-Clip PPO policy loss (Ye et al., AAAI 2020).

    Prevents catastrophic negative-advantage gradient explosions when `ratio >> 1 + clip`
    by lower-bounding the clipped objective at `dual_clip_c * adv` whenever `adv < 0`.

    Returns:
        `(pg_loss, approx_kl, clip_frac)` where `approx_kl` is the Schulman k3 estimator.
    """
    log_ratio = (logp - logp_old).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip, 1.0 + clip) * adv
    clipped_obj = torch.minimum(surr1, surr2)
    dual_obj = torch.where(adv < 0.0, torch.maximum(clipped_obj, float(dual_clip_c) * adv), clipped_obj)
    pg_loss = -dual_obj.mean()
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean().clamp_min(0.0)
        clip_frac = ((ratio - 1.0).abs() > clip).to(torch.float32).mean()
    return pg_loss, approx_kl, clip_frac


def spo_loss(
    logp: torch.Tensor,
    logp_old: torch.Tensor,
    adv: torch.Tensor,
    clip: float | torch.Tensor = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simple Policy Optimization (SPO) loss (Xie et al., 2024).

    Replaces PPO's hard min-clip with a smooth quadratic trust-region penalty:
        J_SPO = E[ r * A - (|A| / (2 * eps)) * (r - 1)^2 ]

    Returns:
        `(pg_loss, approx_kl, clip_frac)`.
    """
    log_ratio = (logp - logp_old).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    eps = clip.clamp_min(1e-6) if isinstance(clip, torch.Tensor) else max(float(clip), 1e-6)
    obj = ratio * adv - (adv.abs() / (2.0 * eps)) * (ratio - 1.0).square()
    pg_loss = -obj.mean()
    with torch.no_grad():
        approx_kl = ((ratio - 1.0) - log_ratio).mean().clamp_min(0.0)
        clip_frac = ((ratio - 1.0).abs() > eps).to(torch.float32).mean()
    return pg_loss, approx_kl, clip_frac


@torch.no_grad()
def compute_explained_variance(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    dist_sum_fn=None,
    world_size: int = 1,
) -> torch.Tensor:
    """Compute scalar explained variance `1 - Var(y_true - y_pred) / Var(y_true)` as a 0-D tensor."""
    yp = y_pred.detach().to(torch.float64).reshape(-1)
    yt = y_true.detach().to(torch.float64).reshape(-1)
    diff = yt - yp
    n_local = float(yt.numel())
    stats = torch.stack((
        yt.sum(),
        yt.square().sum(),
        diff.sum(),
        diff.square().sum(),
        torch.tensor(n_local, dtype=torch.float64, device=yt.device),
    ))
    if dist_sum_fn is not None and world_size > 1:
        stats = dist_sum_fn(stats)
    n_tot = stats[4].clamp_min(1.0)
    var_y = (stats[1] / n_tot - (stats[0] / n_tot).square()).clamp_min(0.0)
    var_diff = (stats[3] / n_tot - (stats[2] / n_tot).square()).clamp_min(0.0)
    ev = torch.where(var_y > 1e-8, 1.0 - var_diff / (var_y + 1e-8), torch.zeros_like(var_y))
    return ev.clamp(-10.0, 1.0).to(torch.float32)


# ==============================================================================
# 6. Stats-Driven Auto-Tuner (KL-Targeted LR + EV & Plateau Hooks)
# ==============================================================================


@dataclass
class AutoTunerConfig:
    """Configuration for the stats-driven PPO AutoTuner."""

    kl_target: float = 0.015
    kl_tolerance: float = 1.5          # adapt LR when kl_ema > kl_target*tol or < kl_target/tol
    clip_frac_high: float = 0.25       # also dampen LR if clip_frac_ema exceeds this threshold
    lr_factor: float = 1.5             # multiplicative step for LR adaptation
    lr_min: float = 1e-5
    lr_max: float = 3e-3
    warmup_steps: int = 0              # tuner steps to observe before adjusting LR
    ema_alpha: float = 0.3             # EMA smoothing factor for live telemetry (1.0 = no smoothing)
    ev_low_threshold: float = 0.2      # explained_variance below this triggers critic boost hook
    ev_patience: int = 2               # consecutive low-EV steps before critic boost activates
    critic_boost_epochs: int = 2       # recommended extra critic epochs during low-EV episodes
    critic_lr_boost: float = 1.5       # critic LR multiplier when EV drops
    entropy_low_threshold: float = 0.15  # entropy below this records an entropy-collapse warning event
    plateau_patience: int = 5          # eval steps without improvement before recording plateau event
    plateau_min_delta: float = 5.0     # minimum Elo improvement (or 0.01 for win_rate)
    plateau_win_rate_delta: float = 0.01
    max_events: int = 100              # maximum structured tuner_events retained for UI display


class AutoTuner:
    """Stats-driven adaptive hyperparameter controller for PPO.

    Features:
    - KL-targeted adaptive learning rate (RSL-RL / Schulman style) with clip-fraction safeguard,
      warmup steps, EMA smoothing, and `[lr_min, lr_max]` bounds.
    - Explained-variance monitor recommending extra critic epochs and critic LR boost when value
      fitting degrades (e.g., after a curriculum or reward transition).
    - Entropy collapse & evaluation (`eval_elo` / `eval_win_rate`) plateau detection hooks.
    - Structured `tuner_events` log and `state_dict()` / `load_state_dict()` checkpoint support.
    """

    def __init__(
        self,
        cfg: AutoTunerConfig | None = None,
        initial_lr: float = 5e-4,
        initial_critic_lr: float | None = None,
    ):
        self.cfg = cfg or AutoTunerConfig()
        self.lr = float(max(self.cfg.lr_min, min(self.cfg.lr_max, initial_lr)))
        self._base_critic_lr_ratio = (
            float(initial_critic_lr) / max(self.lr, 1e-12)
            if initial_critic_lr is not None
            else 1.0
        )
        self.critic_lr_scale = 1.0
        self.extra_critic_epochs = 0
        self.step_count = 0

        self.kl_ema: float | None = None
        self.clip_frac_ema: float | None = None
        self.ev_ema: float | None = None
        self.entropy_ema: float | None = None

        self._low_ev_streak = 0
        self._best_elo: float | None = None
        self._elo_stale_steps = 0
        self._best_win_rate: float | None = None
        self._wr_stale_steps = 0
        self._events: list[dict[str, Any]] = []

    @property
    def critic_lr(self) -> float:
        """Current effective critic learning rate (clamped within `[lr_min, lr_max]`)."""
        raw = self.lr * self._base_critic_lr_ratio * self.critic_lr_scale
        return float(max(self.cfg.lr_min, min(self.cfg.lr_max, raw)))

    @property
    def tuner_events(self) -> list[dict[str, Any]]:
        """List of structured tuner events for UI display / telemetry."""
        return list(self._events)

    def _ema(self, prev: float | None, val: float) -> float:
        if prev is None:
            return float(val)
        a = float(self.cfg.ema_alpha)
        return (1.0 - a) * prev + a * float(val)

    def _push_event(
        self,
        kind: str,
        reason: str,
        old_value: float | None = None,
        new_value: float | None = None,
        metrics: dict[str, float] | None = None,
        step: int | None = None,
    ) -> dict[str, Any]:
        evt: dict[str, Any] = {
            "step": int(self.step_count if step is None else step),
            "kind": str(kind),
            "reason": str(reason),
            "old_value": None if old_value is None else float(old_value),
            "new_value": None if new_value is None else float(new_value),
            "metrics": {k: float(v) for k, v in (metrics or {}).items()},
        }
        self._events.append(evt)
        if len(self._events) > self.cfg.max_events:
            self._events = self._events[-self.cfg.max_events:]
        return evt

    def record_eval(
        self,
        eval_elo: float | None = None,
        eval_win_rate: float | None = None,
        step: int | None = None,
    ) -> list[dict[str, Any]]:
        """Record an evaluation snapshot (`eval_elo` / `eval_win_rate`) and detect plateaus."""
        new_events: list[dict[str, Any]] = []
        cfg = self.cfg

        if eval_elo is not None and math.isfinite(eval_elo):
            elo = float(eval_elo)
            if self._best_elo is None or elo >= self._best_elo + cfg.plateau_min_delta:
                self._best_elo = elo
                self._elo_stale_steps = 0
            else:
                self._elo_stale_steps += 1
                if self._elo_stale_steps >= cfg.plateau_patience:
                    self._elo_stale_steps = 0
                    new_events.append(self._push_event(
                        kind="eval_plateau",
                        reason=f"eval_elo stalled below best {self._best_elo:.1f} for {cfg.plateau_patience} evals",
                        old_value=self._best_elo,
                        new_value=elo,
                        metrics={"eval_elo": elo, "best_elo": self._best_elo},
                        step=step,
                    ))

        if eval_win_rate is not None and math.isfinite(eval_win_rate):
            wr = float(eval_win_rate)
            if self._best_win_rate is None or wr >= self._best_win_rate + cfg.plateau_win_rate_delta:
                self._best_win_rate = wr
                self._wr_stale_steps = 0
            else:
                self._wr_stale_steps += 1
                if self._wr_stale_steps >= cfg.plateau_patience:
                    self._wr_stale_steps = 0
                    new_events.append(self._push_event(
                        kind="eval_plateau",
                        reason=f"eval_win_rate stalled below best {self._best_win_rate:.3f} for {cfg.plateau_patience} evals",
                        old_value=self._best_win_rate,
                        new_value=wr,
                        metrics={"eval_win_rate": wr, "best_win_rate": self._best_win_rate},
                        step=step,
                    ))

        return new_events

    def step(self, metrics: dict[str, float]) -> dict[str, Any]:
        """Process one iteration's live training metrics and compute hyperparameter updates."""
        cfg = self.cfg
        self.step_count += 1
        step_idx = int(metrics.get("iteration", metrics.get("step", self.step_count)))
        step_events: list[dict[str, Any]] = []

        approx_kl = metrics.get("approx_kl")
        clip_frac = metrics.get("clip_frac")
        ev = metrics.get("explained_variance")
        entropy = metrics.get("entropy")

        if approx_kl is not None and math.isfinite(approx_kl):
            self.kl_ema = self._ema(self.kl_ema, float(approx_kl))
        if clip_frac is not None and math.isfinite(clip_frac):
            self.clip_frac_ema = self._ema(self.clip_frac_ema, float(clip_frac))
        if ev is not None and math.isfinite(ev):
            self.ev_ema = self._ema(self.ev_ema, float(ev))
        if entropy is not None and math.isfinite(entropy):
            self.entropy_ema = self._ema(self.entropy_ema, float(entropy))

        # 1. KL-targeted + clip_frac adaptive LR
        lr_action = "hold"
        if self.step_count <= cfg.warmup_steps:
            lr_action = "warmup"
        elif self.kl_ema is not None:
            old_lr = self.lr
            high_kl = self.kl_ema > cfg.kl_target * cfg.kl_tolerance
            low_kl = self.kl_ema < cfg.kl_target / cfg.kl_tolerance
            high_clip = self.clip_frac_ema is not None and self.clip_frac_ema > cfg.clip_frac_high

            if high_kl or high_clip:
                new_lr = max(cfg.lr_min, old_lr / cfg.lr_factor)
                if new_lr < old_lr:
                    self.lr = new_lr
                    lr_action = "decrease"
                    why = "kl_above_target" if high_kl else "clip_frac_high"
                    step_events.append(self._push_event(
                        kind="lr_decrease",
                        reason=f"{why} (kl_ema={self.kl_ema:.5f}, target={cfg.kl_target:.5f})",
                        old_value=old_lr,
                        new_value=new_lr,
                        metrics={"kl_ema": self.kl_ema, **({"clip_frac_ema": self.clip_frac_ema} if self.clip_frac_ema is not None else {})},
                        step=step_idx,
                    ))
            elif low_kl:
                new_lr = min(cfg.lr_max, old_lr * cfg.lr_factor)
                if new_lr > old_lr:
                    self.lr = new_lr
                    lr_action = "increase"
                    step_events.append(self._push_event(
                        kind="lr_increase",
                        reason=f"kl_below_target (kl_ema={self.kl_ema:.5f}, target={cfg.kl_target:.5f})",
                        old_value=old_lr,
                        new_value=new_lr,
                        metrics={"kl_ema": self.kl_ema},
                        step=step_idx,
                    ))

        # 2. Explained-variance critic boost hook
        if self.ev_ema is not None:
            if self.ev_ema < cfg.ev_low_threshold:
                self._low_ev_streak += 1
                if self._low_ev_streak >= cfg.ev_patience:
                    prev_scale = self.critic_lr_scale
                    self.critic_lr_scale = float(cfg.critic_lr_boost)
                    self.extra_critic_epochs = int(cfg.critic_boost_epochs)
                    if prev_scale != self.critic_lr_scale or self._low_ev_streak == cfg.ev_patience:
                        step_events.append(self._push_event(
                            kind="critic_boost",
                            reason=f"explained_variance dropped to {self.ev_ema:.3f} (< {cfg.ev_low_threshold:.3f})",
                            old_value=prev_scale,
                            new_value=self.critic_lr_scale,
                            metrics={"ev_ema": self.ev_ema, "extra_critic_epochs": float(self.extra_critic_epochs)},
                            step=step_idx,
                        ))
            else:
                if self.critic_lr_scale != 1.0 or self.extra_critic_epochs != 0:
                    prev_scale = self.critic_lr_scale
                    self.critic_lr_scale = 1.0
                    self.extra_critic_epochs = 0
                    step_events.append(self._push_event(
                        kind="critic_boost_cleared",
                        reason=f"explained_variance recovered to {self.ev_ema:.3f}",
                        old_value=prev_scale,
                        new_value=1.0,
                        metrics={"ev_ema": self.ev_ema},
                        step=step_idx,
                    ))
                self._low_ev_streak = 0

        # 3. Entropy collapse alert hook
        if self.entropy_ema is not None and self.entropy_ema < cfg.entropy_low_threshold:
            step_events.append(self._push_event(
                kind="low_entropy",
                reason=f"policy entropy_ema={self.entropy_ema:.4f} below {cfg.entropy_low_threshold:.4f}",
                old_value=cfg.entropy_low_threshold,
                new_value=self.entropy_ema,
                metrics={"entropy_ema": self.entropy_ema},
                step=step_idx,
            ))

        # 4. Optional eval plateau hooks passed directly in metrics
        eval_elo = metrics.get("eval_elo")
        eval_wr = metrics.get("eval_win_rate")
        if eval_elo is not None or eval_wr is not None:
            step_events.extend(self.record_eval(eval_elo=eval_elo, eval_win_rate=eval_wr, step=step_idx))

        return {
            "lr": self.lr,
            "critic_lr": self.critic_lr,
            "critic_lr_scale": self.critic_lr_scale,
            "extra_critic_epochs": self.extra_critic_epochs,
            "lr_action": lr_action,
            "kl_ema": self.kl_ema if self.kl_ema is not None else 0.0,
            "ev_ema": self.ev_ema,
            "events": step_events,
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize tuner state into pure Python primitives (`weights_only=True` safe)."""
        return {
            "cfg": asdict(self.cfg),
            "lr": self.lr,
            "base_critic_lr_ratio": self._base_critic_lr_ratio,
            "critic_lr_scale": self.critic_lr_scale,
            "extra_critic_epochs": self.extra_critic_epochs,
            "step_count": self.step_count,
            "kl_ema": self.kl_ema,
            "clip_frac_ema": self.clip_frac_ema,
            "ev_ema": self.ev_ema,
            "entropy_ema": self.entropy_ema,
            "low_ev_streak": self._low_ev_streak,
            "best_elo": self._best_elo,
            "elo_stale_steps": self._elo_stale_steps,
            "best_win_rate": self._best_win_rate,
            "wr_stale_steps": self._wr_stale_steps,
            "events": [dict(e, metrics=dict(e.get("metrics", {}))) for e in self._events],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore tuner state from `state_dict()`."""
        if "cfg" in state and isinstance(state["cfg"], dict):
            self.cfg = AutoTunerConfig(**{
                k: v for k, v in state["cfg"].items() if k in AutoTunerConfig.__dataclass_fields__
            })
        self.lr = float(state.get("lr", self.lr))
        self._base_critic_lr_ratio = float(state.get("base_critic_lr_ratio", self._base_critic_lr_ratio))
        self.critic_lr_scale = float(state.get("critic_lr_scale", 1.0))
        self.extra_critic_epochs = int(state.get("extra_critic_epochs", 0))
        self.step_count = int(state.get("step_count", 0))
        self.kl_ema = state.get("kl_ema")
        self.clip_frac_ema = state.get("clip_frac_ema")
        self.ev_ema = state.get("ev_ema")
        self.entropy_ema = state.get("entropy_ema")
        self._low_ev_streak = int(state.get("low_ev_streak", 0))
        self._best_elo = state.get("best_elo")
        self._elo_stale_steps = int(state.get("elo_stale_steps", 0))
        self._best_win_rate = state.get("best_win_rate")
        self._wr_stale_steps = int(state.get("wr_stale_steps", 0))
        self._events = [dict(e, metrics=dict(e.get("metrics", {}))) for e in state.get("events", ())]
