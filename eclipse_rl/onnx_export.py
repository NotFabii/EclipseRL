"""Optional ONNX Runtime RLBot v5 export backend for EclipseRL (zero PyTorch dependency at bot runtime)."""
from __future__ import annotations

import inspect
import json
import os
import re
import shutil

import torch
import torch.nn as nn

from .ppo import ActorCritic, _lookup_action_masks
from .provenance import PROVENANCE_NOTICE, PROVENANCE_REPOSITORY, checkpoint_provenance
from .recurrent import GRUActorCritic
from .rlbot_export import (
    TEMPLATE,
    _gru_from_weights,
    _norm_kind,
    _resolve_action_spec,
    _resolve_obs_spec,
)
from .sim import PAD_POSITIONS


def _require_onnx():
    """Import and return `onnx`, or raise an actionable ImportError if not installed."""
    try:
        import onnx
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires the optional 'onnx' package (and 'onnxruntime' to run the exported bot). "
            "Install them with: pip install onnx onnxruntime"
        ) from exc
    return onnx


class _OnnxActorWrapper(nn.Module):
    """Exportable feedforward policy wrapper: `obs [B, obs_size] -> logits [B, n_actions]`."""

    def __init__(self, model: ActorCritic):
        super().__init__()
        self.encoder = model.encoder
        self.shared = model.shared
        self.policy = model.policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        stem = self.encoder(obs) if self.encoder is not None else obs
        x = self.shared(stem) if len(self.shared) > 0 else stem
        return self.policy(x).float()


class _OnnxGRUActorWrapper(nn.Module):
    """Exportable recurrent policy wrapper: `(obs [B, obs_size], h_in [L, B, H]) -> (logits [B, n_actions], h_out [L, B, H])`."""

    def __init__(self, model: GRUActorCritic):
        super().__init__()
        self.encoder = model.encoder
        self.gru = model.gru
        self.post_norm = model.post_norm
        self.policy_head = model.policy_head

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.encoder(obs).unsqueeze(0)
        out, h_out = self.gru(enc, h_in)
        h = out.squeeze(0)
        if self.post_norm is not None:
            h = self.post_norm(h)
        return self.policy_head(h).float(), h_out.float()


def export_rlbot_onnx(
    checkpoint: str,
    folder: str,
    name: str = "EclipseRL",
    tick_skip: int = 8,
    deterministic: bool = True,
    python: str = "python",
    use_ema: bool = False,
    obs_builder=None,
    action_parser=None,
    frame_stack: int | None = None,
    mode: str | None = None,
    max_team_size: int | None = None,
    opset: int = 17,
) -> str:
    """Export an EclipseRL checkpoint to an RLBot v5 bot powered by ONNX Runtime (zero PyTorch at bot runtime).

    Supports:
    - Models: ActorCritic (MLP, Residual SwiGLU, RMSNorm/LayerNorm, EntityAttentionEncoder) and GRUActorCritic
    - Observations: DefaultObs, ExtObs, FrameStackObs, and ModeObs (soccar/hoops/heatseeker/snowday/dropshot/rumble)
    - Action parsers: LookupTableAction, MultiDiscreteAction, ContinuousAction, and RumbleAction (with use_item)
    - EMA weights and action masking.

    Requires `onnx` at export time and `onnxruntime` (plus `numpy` and `rlbot`) at bot runtime.
    """
    onnx = _require_onnx()
    opset = int(opset)
    if opset < 11:
        raise ValueError(f"ONNX opset must be >= 11, got {opset}")

    import numpy as np

    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = ck["ema_net"] if (use_ema and "ema_net" in ck) else ck["net"]
    cfg = dict(ck.get("cfg") or {})

    is_gru = ("gru.weight_ih_l0" in weights) or (str(cfg.get("arch", "")).lower() == "gru")
    if is_gru:
        model = _gru_from_weights(weights, cfg).cpu().eval()
        arch = "gru"
    else:
        model = ActorCritic.from_weights(weights, cfg).cpu().eval()
        arch = "actor_critic"

    n_obs, n_actions = int(model.obs_size), int(model.n_actions)
    obs_spec = _resolve_obs_spec(n_obs, obs_builder, frame_stack, mode, max_team_size, cfg, ck)
    action_spec, action_table = _resolve_action_spec(n_actions, action_parser, cfg, ck)

    if obs_spec is None or action_spec is None:
        raise ValueError(
            f"{checkpoint} was not trained with DefaultObs/ExtObs (or FrameStackObs/ModeObs) and a supported "
            f"action parser ({n_obs} inputs, {n_actions} actions). Copy eclipse_rl/rlbot_template and adapt "
            f"agent_onnx.py to your own classes."
        )

    meta_arrays: dict[str, np.ndarray] = {"pads": PAD_POSITIONS.numpy()}
    if action_table is not None:
        meta_arrays["actions"] = np.asarray(action_table, dtype=np.float32)

    att_info = None
    gru_info = None

    if is_gru:
        post_norm_kind = _norm_kind(model.post_norm)
        gru_info = {
            "num_layers": int(model.num_layers),
            "hidden_size": int(model.gru_hidden),
            "post_norm": post_norm_kind,
        }
        activation_name = str(cfg.get("activation", "silu")).lower()
        norm_name = post_norm_kind if post_norm_kind != "none" else str(cfg.get("norm", "none")).lower()
        residual_flag = False
        mask_flag = bool(cfg.get("mask_actions", False))
        wrapper: nn.Module = _OnnxGRUActorWrapper(model).cpu().eval()
        dummy_obs = torch.zeros((1, n_obs), dtype=torch.float32)
        dummy_h = torch.zeros((int(model.num_layers), 1, int(model.gru_hidden)), dtype=torch.float32)
        dummy_inputs: tuple[torch.Tensor, ...] = (dummy_obs, dummy_h)
        input_names = ["obs", "h_in"]
        output_names = ["logits", "h_out"]
        dynamic_axes = {
            "obs": {0: "batch"},
            "h_in": {1: "batch"},
            "logits": {0: "batch"},
            "h_out": {1: "batch"},
        }
    else:
        if model.encoder is not None:
            enc = model.encoder
            att_info = {"dim": enc.dim, "heads": enc.heads, "car_dim": enc.car_dim, "n_other": enc.n_other}
        activation_name = model.activation
        norm_name = model.norm
        residual_flag = model.residual
        mask_flag = bool(model.mask_actions)
        wrapper = _OnnxActorWrapper(model).cpu().eval()
        dummy_obs = torch.zeros((1, n_obs), dtype=torch.float32)
        dummy_inputs = (dummy_obs,)
        input_names = ["obs"]
        output_names = ["logits"]
        dynamic_axes = {"obs": {0: "batch"}, "logits": {0: "batch"}}

    # Export discrete invalid-action masks when applicable
    export_mask = False
    act_kind = action_spec["kind"]
    if mask_flag:
        if act_kind == "lookup":
            g_inv, nf_inv = _lookup_action_masks()
            meta_arrays["mask_ground_invalid"] = g_inv.numpy()
            meta_arrays["mask_noflip_invalid"] = nf_inv.numpy()
            export_mask = True
        elif act_kind == "multi_discrete" and action_spec.get("is_default_rl", False):
            export_mask = True
        elif act_kind == "rumble" and action_spec.get("factored", True):
            base_kind = action_spec["base"]["kind"]
            if base_kind == "lookup":
                g_inv, nf_inv = _lookup_action_masks()
                meta_arrays["mask_ground_invalid"] = g_inv.numpy()
                meta_arrays["mask_noflip_invalid"] = nf_inv.numpy()
                export_mask = True
            elif base_kind == "multi_discrete" and action_spec["base"].get("is_default_rl", False):
                export_mask = True

    prov = checkpoint_provenance(stage="rlbot_export_onnx")
    meta_arrays["__provenance__"] = np.array(json.dumps(prov, sort_keys=True))

    os.makedirs(folder, exist_ok=True)
    onnx_path = os.path.join(folder, "policy.onnx")

    export_kwargs: dict = {
        "export_params": True,
        "opset_version": opset,
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, dummy_inputs, onnx_path, **export_kwargs)

    # Validate exported graph and attach EclipseRL provenance to ONNX metadata properties
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    for k, v in prov.items():
        prop = onnx_model.metadata_props.add()
        prop.key = f"eclipserl.{k}"
        prop.value = str(v)
    onnx.save(onnx_model, onnx_path)

    np.savez(os.path.join(folder, "policy_meta.npz"), **meta_arrays)

    # Copy agent_onnx.py as agent.py so bot.py works unmodified
    shutil.copyfile(os.path.join(TEMPLATE, "agent_onnx.py"), os.path.join(folder, "agent.py"))
    for fname in ("bot.py", "loadout.toml"):
        shutil.copyfile(os.path.join(TEMPLATE, fname), os.path.join(folder, fname))

    with open(os.path.join(folder, "requirements.txt"), "w", encoding="utf-8") as f:
        f.write("rlbot==2.*\nnumpy\nonnxruntime\n")

    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "bot"
    agent_id = f"eclipserl/{slug}"
    info = {
        "agent_id": agent_id,
        "backend": "onnx",
        "onnx_model": "policy.onnx",
        "onnx_opset": opset,
        "provenance": prov,
        "arch": arch,
        "gru": gru_info,
        "attention": att_info,
        "action": action_spec,
        "mask_actions": export_mask,
        "max_team_size": obs_spec["max_team_size"],
        "tick_skip": int(tick_skip),
        "deterministic": bool(deterministic),
        "obs": obs_spec["obs"],
        "frame_stack": obs_spec["frame_stack"],
        "mode": obs_spec["mode"],
        "mode_obs": obs_spec["mode_obs"],
        "base_dim": obs_spec["base_dim"],
        "frame_dim": obs_spec["frame_dim"],
        "prev_action_dim": obs_spec["prev_action_dim"],
        "obs_size": n_obs,
        "n_actions": n_actions,
        "input_names": input_names,
        "output_names": output_names,
        "activation": activation_name,
        "norm": norm_name,
        "residual": residual_flag,
    }
    with open(os.path.join(folder, "agent.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    quote = lambda s: json.dumps(s, ensure_ascii=False)             # noqa: E731  (valid as a TOML string, too)
    with open(os.path.join(folder, "bot.toml"), "w", encoding="utf-8") as f:
        f.write(f'''# {PROVENANCE_NOTICE}
[settings]
agent_id = {quote(agent_id)}
name = {quote(name)}
loadout_file = "loadout.toml"
run_command = {quote(python + " bot.py")}
run_command_linux = {quote((python if python != "python" else "python3") + " bot.py")}

[details]
description = "Trained with EclipseRL (ONNX Runtime)"
fun_fact = ""
source_link = {quote(PROVENANCE_REPOSITORY)}
developer = ""
language = "python"
tags = ["1v1", "teamplay"]
''')
    return folder
