"""Turns a checkpoint into a bot for the real game (RLBot v5)."""
from __future__ import annotations

import json
import os
import re
import shutil

import torch
import torch.nn as nn

from .env import DefaultObs, ExtObs, LookupTableAction
from .ppo import ActorCritic, RMSNorm, ResMLPBlock, SwiGLUBlock
from .sim import PAD_POSITIONS

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rlbot_template")


def _norm_kind(m: nn.Module | None) -> str:
    if isinstance(m, nn.LayerNorm):
        return "layernorm"
    if isinstance(m, RMSNorm):
        return "rmsnorm"
    return "none"


def _act_kind(m: nn.Module | None) -> str:
    if isinstance(m, nn.ReLU):
        return "relu"
    if isinstance(m, nn.SiLU):
        return "silu"
    if isinstance(m, nn.GELU):
        return "gelu"
    return "none"


def export_rlbot(checkpoint: str, folder: str, name: str = "EclipseRL", tick_skip: int = 8,
                 deterministic: bool = True, python: str = "python", use_ema: bool = False) -> str:
    """Writes a folder that RLBot can load as a bot. The bot needs numpy and rlbot, but neither PyTorch nor a GPU.

    Supports DefaultObs and ExtObs, LookupTableAction, shared_layers, relu/silu/gelu/swiglu activations,
    none/layernorm/rmsnorm normalization, residual blocks, EntityAttentionEncoder, action masking, and EMA weights.
    tick_skip has to be the one used in training.
    deterministic: always take the best action instead of drawing one by its probability.
    """
    import numpy as np

    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = ck["ema_net"] if (use_ema and "ema_net" in ck) else ck["net"]
    cfg = ck.get("cfg") or {}
    model = ActorCritic.from_weights(weights, cfg).cpu().eval()

    table = LookupTableAction("cpu").table.numpy()
    n_obs, n_actions = model.obs_size, model.n_actions
    obs_kind = "default"
    team = next((t for t in range(1, 33) if DefaultObs(t, "cpu").size() == n_obs), None)
    if team is None:
        team = next((t for t in range(1, 33) if ExtObs(t, "cpu").size() == n_obs), None)
        obs_kind = "ext"
    if team is None or n_actions != len(table):
        raise ValueError(f"{checkpoint} was not trained with DefaultObs/ExtObs and LookupTableAction ({n_obs} inputs, "
                         f"{n_actions} actions). Copy eclipse_rl/rlbot_template and adapt agent.py to your own classes.")

    arrays: dict[str, np.ndarray] = {"actions": table, "pads": PAD_POSITIONS.numpy()}

    def put_norm(prefix: str, nm: nn.Module | None) -> str:
        kind = _norm_kind(nm)
        if kind != "none":
            arrays[f"{prefix}_w"] = nm.weight.detach().float().numpy()
            if getattr(nm, "bias", None) is not None:
                arrays[f"{prefix}_b"] = nm.bias.detach().float().numpy()
        return kind

    att_info = None
    if model.encoder is not None:
        enc = model.encoder
        att_info = {"dim": enc.dim, "heads": enc.heads, "car_dim": enc.car_dim, "n_other": enc.n_other}
        for name_p, mod in (("self", enc.self_proj), ("ball", enc.ball_proj), ("car", enc.car_proj),
                            ("pad", enc.pad_proj), ("q", enc.q_proj), ("kv", enc.kv_proj), ("o", enc.o_proj)):
            arrays[f"enc_{name_p}_w"] = mod.weight.detach().float().numpy()
            if mod.bias is not None:
                arrays[f"enc_{name_p}_b"] = mod.bias.detach().float().numpy()
        arrays["enc_q_norm_w"] = enc.q_norm.weight.detach().float().numpy()
        arrays["enc_kv_norm_w"] = enc.kv_norm.weight.detach().float().numpy()
        arrays["enc_out_norm_w"] = enc.out_norm.weight.detach().float().numpy()
        arrays["enc_car_role"] = enc.car_role.detach().float().numpy()
        arrays["enc_pad_meta"] = enc.pad_meta.detach().float().numpy()

    blocks = []
    seq = list(model.shared) + list(model.policy)
    i = 0
    while i < len(seq):
        bidx = len(blocks)
        mod = seq[i]
        if isinstance(mod, SwiGLUBlock):
            spec = {"kind": "swiglu", "idx": bidx, "residual": mod.residual}
            spec["norm"] = put_norm(f"b{bidx}_norm", mod.pre_norm if mod.residual else mod.post_norm)
            arrays[f"b{bidx}_gu_w"] = mod.gate_up.weight.detach().float().numpy()
            arrays[f"b{bidx}_gu_b"] = mod.gate_up.bias.detach().float().numpy()
            if mod.residual and mod.down is not None:
                arrays[f"b{bidx}_dn_w"] = mod.down.weight.detach().float().numpy()
                arrays[f"b{bidx}_dn_b"] = mod.down.bias.detach().float().numpy()
            blocks.append(spec)
            i += 1
        elif isinstance(mod, ResMLPBlock):
            spec = {"kind": "res_mlp", "idx": bidx, "act": _act_kind(mod.act)}
            spec["norm"] = put_norm(f"b{bidx}_norm", mod.norm)
            arrays[f"b{bidx}_w"] = mod.linear.weight.detach().float().numpy()
            arrays[f"b{bidx}_b"] = mod.linear.bias.detach().float().numpy()
            blocks.append(spec)
            i += 1
        elif isinstance(mod, nn.Linear):
            arrays[f"b{bidx}_w"] = mod.weight.detach().float().numpy()
            arrays[f"b{bidx}_b"] = mod.bias.detach().float().numpy()
            j = i + 1
            nm = None
            if j < len(seq) and isinstance(seq[j], (nn.LayerNorm, RMSNorm)):
                nm = seq[j]
                j += 1
            act = "none"
            if j < len(seq) and isinstance(seq[j], (nn.ReLU, nn.SiLU, nn.GELU)):
                act = _act_kind(seq[j])
                j += 1
            spec = {"kind": "linear", "idx": bidx, "norm": put_norm(f"b{bidx}_norm", nm), "act": act}
            blocks.append(spec)
            i = j
        else:
            raise ValueError(f"Unsupported layer type for RLBot export: {type(mod).__name__}")

    if model.mask_actions and model._mask_ground_invalid is not None:
        arrays["mask_ground_invalid"] = model._mask_ground_invalid.cpu().numpy()
        arrays["mask_noflip_invalid"] = model._mask_noflip_invalid.cpu().numpy()

    os.makedirs(folder, exist_ok=True)
    for f in ("agent.py", "bot.py", "loadout.toml", "requirements.txt"):
        shutil.copyfile(os.path.join(TEMPLATE, f), os.path.join(folder, f))
    np.savez(os.path.join(folder, "policy.npz"), **arrays)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "bot"
    agent_id = f"eclipserl/{slug}"
    info = {
        "agent_id": agent_id,
        "blocks": blocks,
        "attention": att_info,
        "mask_actions": bool(model.mask_actions and model._mask_ground_invalid is not None),
        "max_team_size": team,
        "tick_skip": tick_skip,
        "deterministic": deterministic,
        "obs": obs_kind,
        "activation": model.activation,
        "norm": model.norm,
        "residual": model.residual,
    }
    with open(os.path.join(folder, "agent.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    quote = lambda s: json.dumps(s, ensure_ascii=False)             # noqa: E731  (valid as a TOML string, too)
    with open(os.path.join(folder, "bot.toml"), "w", encoding="utf-8") as f:
        f.write(f'''[settings]
agent_id = {quote(agent_id)}
name = {quote(name)}
loadout_file = "loadout.toml"
run_command = {quote(python + " bot.py")}
run_command_linux = {quote((python if python != "python" else "python3") + " bot.py")}

[details]
description = "Trained with EclipseRL"
fun_fact = ""
source_link = ""
developer = ""
language = "python"
tags = ["1v1", "teamplay"]
''')
    return folder
