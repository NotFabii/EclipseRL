"""Optimizers for EclipseRL: Muon (Newton-Schulz orthogonalized momentum) paired with fused AdamW."""
from __future__ import annotations

import math

import torch


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz iteration approximating the nearest semi-orthogonal matrix to g.

    Runs in BF16 on CUDA GPUs that support it for Tensor Core throughput and is 100% CUDA-graph capturable
    (no data-dependent control flow or host syncs).
    """
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16() if (g.is_cuda and torch.cuda.is_bf16_supported()) else g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.mT
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.mT
        x = a * x + (b * aa + c * (aa @ aa)) @ x
    if transposed:
        x = x.mT
    return x.to(g.dtype)


class MuonWithAuxAdam:
    """Hybrid optimizer: Muon for 2D hidden weight matrices, fused AdamW for 1D/head parameters.

    Exposes standard `param_groups`, `step()`, `zero_grad()`, `state_dict()`, and `load_state_dict()` interfaces
    and supports CUDA-graph capture via 0-D device tensor learning rates.
    """

    def __init__(
        self,
        muon_params: list[torch.nn.Parameter],
        adam_params: list[torch.nn.Parameter],
        muon_lr: float | torch.Tensor = 0.02,
        adam_lr: float | torch.Tensor = 5e-4,
        momentum: float = 0.95,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        adam_eps: float = 1e-5,
        capturable: bool = False,
    ):
        self.muon_params = list(muon_params)
        self.adam_params = list(adam_params)
        self.momentum = float(momentum)
        self.ns_steps = int(ns_steps)
        self.weight_decay = float(weight_decay)
        self._capturable = bool(capturable)
        self._bufs = [torch.zeros_like(p) for p in self.muon_params]
        self._muon_group = {
            "params": self.muon_params,
            "lr": muon_lr,
            "momentum": self.momentum,
            "weight_decay": self.weight_decay,
            "capturable": self._capturable,
            "is_muon": True,
        }
        cuda = bool(adam_params and adam_params[0].is_cuda)
        if self.adam_params:
            self.adam = torch.optim.AdamW(
                self.adam_params,
                lr=adam_lr,
                eps=adam_eps,
                weight_decay=self.weight_decay,
                fused=cuda,
                capturable=self._capturable and cuda,
            )
            self.param_groups = [*self.adam.param_groups, self._muon_group]
        else:
            self.adam = None
            self.param_groups = [self._muon_group]

    @torch.no_grad()
    def step(self):
        if self.adam is not None:
            self.adam.step()
        lr = self._muon_group["lr"]
        mom = self.momentum
        wd = self.weight_decay
        for p, buf in zip(self.muon_params, self._bufs):
            g = p.grad
            if g is None:
                continue
            buf.lerp_(g, 1.0 - mom)
            upd = g.lerp(buf, mom)  # Nesterov momentum
            orth = zeropower_via_newtonschulz5(upd, steps=self.ns_steps)
            scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
            if wd != 0.0:
                p.mul_(1.0 - lr * wd)
            if isinstance(lr, torch.Tensor):
                p.add_(orth * (-scale * lr))
            else:
                p.add_(orth, alpha=-scale * float(lr))

    def zero_grad(self, set_to_none: bool = False):
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)
        for p in self.muon_params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def state_dict(self) -> dict:
        adam_sd = self.adam.state_dict() if self.adam is not None else None
        muon_lr = float(self._muon_group["lr"])
        if adam_sd is not None:
            adam_sd["param_groups"] = [{**g, "lr": float(g["lr"])} for g in adam_sd["param_groups"]]
        return {
            "type": "muon",
            "adam": adam_sd,
            "muon_bufs": [b.clone() for b in self._bufs],
            "muon_lr": muon_lr,
            "param_groups": [
                *(adam_sd["param_groups"] if adam_sd is not None else []),
                {"lr": muon_lr, "momentum": self.momentum, "weight_decay": self.weight_decay,
                 "capturable": self._capturable, "is_muon": True},
            ],
        }

    def load_state_dict(self, state: dict):
        if self.adam is not None and state.get("adam") is not None:
            adam_sd = state["adam"]
            for g in adam_sd["param_groups"]:
                g["capturable"] = self._capturable and bool(self.adam_params and self.adam_params[0].is_cuda)
            self.adam.load_state_dict(adam_sd)
            self.param_groups = [*self.adam.param_groups, self._muon_group]
        for dst, src in zip(self._bufs, state.get("muon_bufs", ())):
            dst.copy_(src.to(dst.device, dtype=dst.dtype))
        if "muon_lr" in state:
            if isinstance(self._muon_group["lr"], torch.Tensor):
                self._muon_group["lr"].fill_(float(state["muon_lr"]))
            else:
                self._muon_group["lr"] = float(state["muon_lr"])
