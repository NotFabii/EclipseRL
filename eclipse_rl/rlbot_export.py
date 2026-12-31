"""Turns a checkpoint into a bot for the real game (RLBot v5) with zero PyTorch dependency at inference time."""
from __future__ import annotations

import json
import os
import re
import shutil

import torch
import torch.nn as nn

from .actions import ContinuousAction, MultiDiscreteAction, RumbleAction
from .env import DefaultObs, ExtObs, LookupTableAction
from .ppo import ActorCritic, RMSNorm, ResMLPBlock, SwiGLUBlock, _lookup_action_masks
from .recurrent import FrameStackObs, GRUActorCritic
from .sim import PAD_POSITIONS

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rlbot_template")

MODE_EXTRA_DIMS: dict[str, int] = {
    "soccar": 0,
    "custom": 0,
    "hoops": 18,
    "heatseeker": 6,
    "snowday": 8,
    "dropshot": 22,
    "rumble": 24,
}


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
    if isinstance(m, nn.Tanh):
        return "tanh"
    return "none"


def _is_linear_like(m: nn.Module) -> bool:
    return isinstance(m, nn.Linear) or (hasattr(m, "weight") and type(m).__name__ == "FP8Linear")


def _gru_from_weights(weights: dict, cfg: dict) -> GRUActorCritic:
    """Reconstruct a GRUActorCritic from a state_dict (and optional cfg metadata)."""
    num_layers = 0
    while f"gru.weight_ih_l{num_layers}" in weights:
        num_layers += 1
    if num_layers == 0:
        raise ValueError("GRU checkpoint is missing gru.weight_ih_l0")
    gru_hidden = int(weights["gru.weight_hh_l0"].shape[1])
    n_actions = int(weights["policy_head.weight"].shape[0])

    enc_2d: list[tuple[int, torch.Tensor]] = []
    enc_1d_keys: list[str] = []
    for k, w in weights.items():
        m = re.match(r"^encoder\.(\d+)\.weight$", k)
        if m:
            if w.ndim == 2:
                enc_2d.append((int(m.group(1)), w))
            elif w.ndim == 1:
                enc_1d_keys.append(k)
    enc_2d.sort(key=lambda pair: pair[0])

    if enc_2d:
        obs_size = int(enc_2d[0][1].shape[1])
        encoder_hidden = tuple(int(w.shape[0]) for _, w in enc_2d)
    else:
        obs_size = int(weights["gru.weight_ih_l0"].shape[1])
        encoder_hidden = ()

    if "norm" in cfg and cfg["norm"] is not None:
        norm = str(cfg["norm"]).lower()
    elif "post_norm.bias" in weights or any(f"{k[:-7]}.bias" in weights for k in enc_1d_keys):
        norm = "layernorm"
    elif "post_norm.weight" in weights or enc_1d_keys:
        norm = "rmsnorm"
    else:
        norm = "none"

    activation = str(cfg.get("activation", "silu")).lower()
    model = GRUActorCritic(
        obs_size=obs_size,
        n_actions=n_actions,
        encoder_hidden=encoder_hidden,
        gru_hidden=gru_hidden,
        num_layers=num_layers,
        activation=activation,
        norm=norm,
    )
    model.load_state_dict(weights, strict=("value_head.weight" in weights))
    return model


def _export_sequential_blocks(seq: list[nn.Module], arrays: dict, put_norm) -> list[dict]:
    """Serialize a sequence of Linear / Norm / Activation / ResMLPBlock / SwiGLUBlock modules."""
    blocks = []
    i = 0
    while i < len(seq):
        bidx = len(blocks)
        mod = seq[i]
        if isinstance(mod, nn.Identity):
            i += 1
            continue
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
        elif _is_linear_like(mod):
            arrays[f"b{bidx}_w"] = mod.weight.detach().float().numpy()
            arrays[f"b{bidx}_b"] = (
                mod.bias.detach().float().numpy()
                if getattr(mod, "bias", None) is not None
                else torch.zeros(mod.weight.shape[0], dtype=torch.float32).numpy()
            )
            j = i + 1
            nm = None
            if j < len(seq) and isinstance(seq[j], (nn.LayerNorm, RMSNorm)):
                nm = seq[j]
                j += 1
            act = "none"
            if j < len(seq) and isinstance(seq[j], (nn.ReLU, nn.SiLU, nn.GELU, nn.Tanh)):
                act = _act_kind(seq[j])
                j += 1
            spec = {"kind": "linear", "idx": bidx, "norm": put_norm(f"b{bidx}_norm", nm), "act": act}
            blocks.append(spec)
            i = j
        else:
            raise ValueError(f"Unsupported layer type for RLBot export: {type(mod).__name__}")
    return blocks


def _spec_from_action_parser(parser, n_actions: int) -> tuple[dict, object | None]:
    """Build serializable action metadata and optional lookup table from an action parser instance."""
    if isinstance(parser, LookupTableAction):
        if n_actions != parser.n:
            raise ValueError(f"Action parser LookupTableAction expects {parser.n} outputs, got {n_actions}")
        return {"kind": "lookup", "control_dim": 8, "n_actions": int(parser.n)}, parser.table.detach().cpu().numpy()

    if isinstance(parser, MultiDiscreteAction):
        if n_actions != parser.n:
            raise ValueError(f"Action parser MultiDiscreteAction expects {parser.n} outputs, got {n_actions}")
        return {
            "kind": "multi_discrete",
            "control_dim": int(parser.control_dim),
            "n_actions": int(parser.n),
            "branch_sizes": [int(s) for s in parser.branch_sizes],
            "branch_values": [[float(v) for v in b] for b in parser.branch_values],
            "mask_boost": bool(parser.mask_boost),
            "is_default_rl": bool(parser._is_default_rl),
        }, None

    if isinstance(parser, ContinuousAction):
        if n_actions not in (parser.action_dim, 2 * parser.action_dim):
            raise ValueError(
                f"Action parser ContinuousAction expects {parser.action_dim} or {2 * parser.action_dim} outputs, got {n_actions}"
            )
        return {
            "kind": "continuous",
            "control_dim": int(parser.control_dim),
            "n_actions": int(n_actions),
            "action_dim": int(parser.action_dim),
            "binary_dims": int(parser.binary_dims),
            "analog_dims": int(parser.analog_dims),
            "binary_mode": str(parser.binary_mode),
            "log_std_min": float(parser.log_std_min),
            "log_std_max": float(parser.log_std_max),
            "default_log_std": float(parser.default_log_std),
            "eps": float(parser.eps),
        }, None

    if isinstance(parser, RumbleAction):
        if n_actions != parser.n:
            raise ValueError(f"Action parser RumbleAction expects {parser.n} outputs, got {n_actions}")
        base_spec, table = _spec_from_action_parser(parser.base, int(parser.base.n))
        return {
            "kind": "rumble",
            "control_dim": 9,
            "n_actions": int(parser.n),
            "factored": bool(parser.factored),
            "base": base_spec,
        }, table

    raise ValueError(f"Unsupported action_parser for RLBot export: {type(parser).__name__}")


def _resolve_action_spec(n_actions: int, action_parser, cfg: dict, ck: dict) -> tuple[dict | None, object | None]:
    """Resolve action parser spec from explicit instance, checkpoint cfg, or n_actions auto-detection."""
    if action_parser is not None:
        return _spec_from_action_parser(action_parser, n_actions)

    raw = cfg.get("action_parser") or cfg.get("action") or ck.get("action_parser") or ck.get("action_cfg")
    if isinstance(raw, dict):
        kind = str(raw.get("kind", "")).lower()
        if kind == "lookup":
            return _spec_from_action_parser(LookupTableAction("cpu"), n_actions)
        if kind == "multi_discrete":
            md = MultiDiscreteAction(
                branch_values=raw.get("branch_values"),
                branch_sizes=raw.get("branch_sizes"),
                device="cpu",
                mask_boost=bool(raw.get("mask_boost", False)),
            )
            return _spec_from_action_parser(md, n_actions)
        if kind == "continuous":
            ca = ContinuousAction(
                action_dim=int(raw.get("action_dim", 8)),
                binary_dims=int(raw.get("binary_dims", 3)),
                binary_mode=str(raw.get("binary_mode", "threshold")),
                log_std_min=float(raw.get("log_std_min", -5.0)),
                log_std_max=float(raw.get("log_std_max", 2.0)),
                default_log_std=float(raw.get("default_log_std", -0.5)),
                eps=float(raw.get("eps", 1e-5)),
            )
            return _spec_from_action_parser(ca, n_actions)
        if kind == "rumble":
            base_raw = raw.get("base") or {}
            base_kind = str(base_raw.get("kind", "lookup")).lower() if isinstance(base_raw, dict) else str(base_raw).lower()
            if base_kind == "multi_discrete":
                base = MultiDiscreteAction(
                    branch_values=base_raw.get("branch_values") if isinstance(base_raw, dict) else None,
                    branch_sizes=base_raw.get("branch_sizes") if isinstance(base_raw, dict) else None,
                    device="cpu",
                    mask_boost=bool(base_raw.get("mask_boost", False)) if isinstance(base_raw, dict) else False,
                )
            else:
                base = LookupTableAction("cpu")
            ra = RumbleAction(base, device="cpu", factored=bool(raw.get("factored", True)))
            return _spec_from_action_parser(ra, n_actions)
    elif isinstance(raw, str):
        key = raw.strip().lower()
        if key in ("lookup", "lookup_table", "lookuptable"):
            return _spec_from_action_parser(LookupTableAction("cpu"), n_actions)
        if key in ("multi_discrete", "multidiscrete"):
            return _spec_from_action_parser(MultiDiscreteAction(device="cpu"), n_actions)
        if key in ("continuous", "continuous_threshold"):
            return _spec_from_action_parser(ContinuousAction(binary_mode="threshold"), n_actions)
        if key == "continuous_sigmoid":
            return _spec_from_action_parser(ContinuousAction(binary_mode="sigmoid"), n_actions)
        if key in ("rumble", "rumble_lookup", "rumble_factored"):
            return _spec_from_action_parser(RumbleAction(LookupTableAction("cpu"), device="cpu", factored=True), n_actions)
        if key in ("rumble_flat", "rumble_joint"):
            return _spec_from_action_parser(RumbleAction(LookupTableAction("cpu"), device="cpu", factored=False), n_actions)
        if key in ("rumble_multi_discrete", "rumble_md"):
            return _spec_from_action_parser(RumbleAction(MultiDiscreteAction(device="cpu"), device="cpu", factored=True), n_actions)

    # Auto-detect standard EclipseRL v2/v3 action spaces by head width
    if n_actions == 90:
        return _spec_from_action_parser(LookupTableAction("cpu"), n_actions)
    if n_actions == 21:
        return _spec_from_action_parser(MultiDiscreteAction(device="cpu"), n_actions)
    if n_actions == 16:
        return _spec_from_action_parser(ContinuousAction(), n_actions)
    if n_actions == 92:
        return _spec_from_action_parser(RumbleAction(LookupTableAction("cpu"), device="cpu", factored=True), n_actions)
    if n_actions == 180:
        return _spec_from_action_parser(RumbleAction(LookupTableAction("cpu"), device="cpu", factored=False), n_actions)
    if n_actions == 23:
        return _spec_from_action_parser(RumbleAction(MultiDiscreteAction(device="cpu"), device="cpu", factored=True), n_actions)
    return None, None


def _match_base_obs(base_dim: int, obs_hint: str | None = None, team_hint: int | None = None) -> tuple[str | None, int | None]:
    """Match a single-frame base observation dimension to DefaultObs or ExtObs."""
    candidates = ("ext", "default") if obs_hint == "ext" else ("default", "ext")
    if obs_hint in ("default", "ext"):
        candidates = (obs_hint,)
    teams = [int(team_hint)] if team_hint is not None else list(range(1, 33))
    for kind in candidates:
        cls = ExtObs if kind == "ext" else DefaultObs
        for t in teams:
            if t >= 1 and cls(t, "cpu").size() == base_dim:
                return kind, t
    return None, None


def _resolve_obs_spec(
    n_obs: int,
    obs_builder,
    frame_stack: int | None,
    mode: str | None,
    max_team_size: int | None,
    cfg: dict,
    ck: dict,
) -> dict | None:
    """Resolve observation builder layout: DefaultObs/ExtObs + optional ModeObs + optional FrameStackObs."""
    if obs_builder is not None:
        cur = obs_builder
        k = 1
        mode_name = "soccar"
        extra_dim = 0

        if isinstance(cur, FrameStackObs):
            k = int(cur.k)
            cur = cur.obs_builder

        # Duck-typed ModeObs detection (works with eclipse_rl.modes_rl.ModeObs and compatible wrappers)
        if hasattr(cur, "mode") and hasattr(cur, "base_obs"):
            mode_name = str(cur.mode).strip().lower()
            base = cur.base_obs
            extra_dim = int(getattr(cur, "extra_dim", int(cur.size()) - int(base.size())))
            cur = base

        if isinstance(cur, FrameStackObs):
            k *= int(cur.k)
            cur = cur.obs_builder

        obs_kind = "ext" if (isinstance(cur, ExtObs) or getattr(cur, "CAR", 19) == 26 or getattr(cur, "uses_ext_state", False)) else "default"
        team = int(getattr(cur, "max_team", 3))
        base_dim = int(cur.size())
        frame_dim = base_dim + extra_dim
        if k * frame_dim != n_obs:
            raise ValueError(
                f"obs_builder produces {k * frame_dim} features (k={k}, base={base_dim}, mode_extra={extra_dim}), "
                f"but model expects {n_obs}"
            )
        if mode is not None and str(mode).strip().lower() != mode_name:
            mode_name = str(mode).strip().lower()
        return {
            "obs": obs_kind,
            "max_team_size": team,
            "frame_stack": k,
            "mode": mode_name,
            "mode_obs": {"mode": mode_name, "extra_dim": extra_dim} if extra_dim > 0 else None,
            "base_dim": base_dim,
            "frame_dim": frame_dim,
            "prev_action_dim": 8,
        }

    # Resolve from kwargs / cfg / checkpoint metadata
    obs_hint = cfg.get("obs") or cfg.get("obs_kind") or ck.get("obs")
    if isinstance(obs_hint, str):
        obs_hint = obs_hint.strip().lower()
    team_hint = max_team_size if max_team_size is not None else (cfg.get("max_team_size") or ck.get("max_team_size"))

    k_explicit = frame_stack if frame_stack is not None else (cfg.get("frame_stack") or ck.get("frame_stack"))
    k_candidates = [int(k_explicit)] if k_explicit is not None else [1, 2, 3, 4, 6, 8]

    mode_obs_raw = cfg.get("mode_obs") if "mode_obs" in cfg else ck.get("mode_obs")
    mode_hint = mode if mode is not None else (cfg.get("mode") or ck.get("mode"))
    mode_name = "soccar"
    explicit_extra: int | None = None
    want_mode_obs = False

    if isinstance(mode_obs_raw, dict):
        mode_name = str(mode_obs_raw.get("mode", mode_hint or "soccar")).strip().lower()
        if mode_obs_raw.get("extra_dim") is not None:
            explicit_extra = int(mode_obs_raw["extra_dim"])
        want_mode_obs = True
    elif isinstance(mode_obs_raw, str):
        mode_name = mode_obs_raw.strip().lower()
        want_mode_obs = mode_name not in ("soccar", "custom")
    elif isinstance(mode_obs_raw, bool):
        want_mode_obs = mode_obs_raw
        if mode_hint is not None:
            mode_name = str(mode_hint).strip().lower()
    elif mode_hint is not None:
        mode_name = str(mode_hint).strip().lower()

    for k in k_candidates:
        if k < 1 or n_obs % k != 0:
            continue
        frame_dim = n_obs // k
        # Candidate extra_dims to try for this mode
        known_extra = MODE_EXTRA_DIMS.get(mode_name, 0)
        if explicit_extra is not None:
            extra_trials = [explicit_extra]
        elif want_mode_obs and known_extra > 0:
            extra_trials = [known_extra]
        elif mode_name != "soccar" and known_extra > 0:
            # Prefer ModeObs match if mode was explicitly specified, else fallback to plain DefaultObs/ExtObs
            extra_trials = [known_extra, 0]
        else:
            extra_trials = [0]

        for extra_dim in extra_trials:
            base_dim = frame_dim - extra_dim
            if base_dim <= 0:
                continue
            obs_kind, team = _match_base_obs(base_dim, obs_hint=obs_hint, team_hint=team_hint)
            if obs_kind is not None and team is not None:
                # Avoid bogus auto-detected k > 1 for huge team sizes when k wasn't explicitly specified
                if k_explicit is None and k > 1 and team > 6:
                    continue
                return {
                    "obs": obs_kind,
                    "max_team_size": team,
                    "frame_stack": k,
                    "mode": mode_name,
                    "mode_obs": {"mode": mode_name, "extra_dim": extra_dim} if extra_dim > 0 else None,
                    "base_dim": base_dim,
                    "frame_dim": frame_dim,
                    "prev_action_dim": 8,
                }
    return None


def export_rlbot(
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
    backend: str = "numpy",
    opset: int = 17,
) -> str:
    """Writes a folder that RLBot v5 can load as a bot. Needs numpy and rlbot, with ZERO PyTorch dependency.

    Supports:
    - Backends: ``"numpy"`` (default pure-NumPy runtime) or ``"onnx"`` (ONNX Runtime via ``export_rlbot_onnx``)
    - Models: ActorCritic (MLP, Residual SwiGLU, RMSNorm/LayerNorm, EntityAttentionEncoder) and GRUActorCritic
    - Observations: DefaultObs, ExtObs, FrameStackObs, and ModeObs (soccar/hoops/heatseeker/snowday/dropshot/rumble)
    - Action parsers: LookupTableAction, MultiDiscreteAction, ContinuousAction, and RumbleAction (with use_item)
    - EMA weights and action masking.

    tick_skip has to be the one used in training.
    deterministic: always take the best/mean action instead of sampling.
    """
    backend_norm = str(backend).strip().lower()
    if backend_norm == "onnx":
        from .onnx_export import export_rlbot_onnx

        return export_rlbot_onnx(
            checkpoint=checkpoint,
            folder=folder,
            name=name,
            tick_skip=tick_skip,
            deterministic=deterministic,
            python=python,
            use_ema=use_ema,
            obs_builder=obs_builder,
            action_parser=action_parser,
            frame_stack=frame_stack,
            mode=mode,
            max_team_size=max_team_size,
            opset=opset,
        )
    if backend_norm != "numpy":
        raise ValueError(f"Unsupported export backend {backend!r}; expected 'numpy' or 'onnx'")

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
            f"agent.py to your own classes."
        )

    arrays: dict[str, np.ndarray] = {"pads": PAD_POSITIONS.numpy()}
    if action_table is not None:
        arrays["actions"] = np.asarray(action_table, dtype=np.float32)

    def put_norm(prefix: str, nm: nn.Module | None) -> str:
        kind = _norm_kind(nm)
        if kind != "none":
            arrays[f"{prefix}_w"] = nm.weight.detach().float().numpy()
            if getattr(nm, "bias", None) is not None:
                arrays[f"{prefix}_b"] = nm.bias.detach().float().numpy()
        return kind

    att_info = None
    gru_info = None

    if is_gru:
        enc_seq = list(model.encoder) if isinstance(model.encoder, nn.Sequential) else []
        blocks = _export_sequential_blocks(enc_seq, arrays, put_norm)
        for layer in range(model.num_layers):
            arrays[f"gru_ih_l{layer}"] = getattr(model.gru, f"weight_ih_l{layer}").detach().float().numpy()
            arrays[f"gru_hh_l{layer}"] = getattr(model.gru, f"weight_hh_l{layer}").detach().float().numpy()
            arrays[f"gru_bih_l{layer}"] = getattr(model.gru, f"bias_ih_l{layer}").detach().float().numpy()
            arrays[f"gru_bhh_l{layer}"] = getattr(model.gru, f"bias_hh_l{layer}").detach().float().numpy()
        post_norm_kind = put_norm("gru_post_norm", model.post_norm)
        arrays["gru_head_w"] = model.policy_head.weight.detach().float().numpy()
        arrays["gru_head_b"] = model.policy_head.bias.detach().float().numpy()
        gru_info = {
            "num_layers": int(model.num_layers),
            "hidden_size": int(model.gru_hidden),
            "post_norm": post_norm_kind,
        }
        activation_name = str(cfg.get("activation", "silu")).lower()
        norm_name = post_norm_kind if post_norm_kind != "none" else str(cfg.get("norm", "none")).lower()
        residual_flag = False
        mask_flag = bool(cfg.get("mask_actions", False))
    else:
        if model.encoder is not None:
            enc = model.encoder
            att_info = {"dim": enc.dim, "heads": enc.heads, "car_dim": enc.car_dim, "n_other": enc.n_other}
            for name_p, mod in (("self", enc.self_proj), ("ball", enc.ball_proj), ("car", enc.car_proj),
                                ("big_pad", enc.big_pad_proj), ("small_pad", enc.small_pad_proj),
                                ("q", enc.q_proj), ("kv", enc.kv_proj), ("o", enc.o_proj)):
                arrays[f"enc_{name_p}_w"] = mod.weight.detach().float().numpy()
                if mod.bias is not None:
                    arrays[f"enc_{name_p}_b"] = mod.bias.detach().float().numpy()
            arrays["enc_q_norm_w"] = enc.q_norm.weight.detach().float().numpy()
            arrays["enc_kv_norm_w"] = enc.kv_norm.weight.detach().float().numpy()
            arrays["enc_out_norm_w"] = enc.out_norm.weight.detach().float().numpy()
            arrays["enc_car_role"] = enc.car_role.detach().float().numpy()

        blocks = _export_sequential_blocks(list(model.shared) + list(model.policy), arrays, put_norm)
        activation_name = model.activation
        norm_name = model.norm
        residual_flag = model.residual
        mask_flag = bool(model.mask_actions)

    # Export discrete invalid-action masks when applicable
    export_mask = False
    act_kind = action_spec["kind"]
    if mask_flag:
        if act_kind == "lookup":
            g_inv, nf_inv = _lookup_action_masks()
            arrays["mask_ground_invalid"] = g_inv.numpy()
            arrays["mask_noflip_invalid"] = nf_inv.numpy()
            export_mask = True
        elif act_kind == "multi_discrete" and action_spec.get("is_default_rl", False):
            export_mask = True
        elif act_kind == "rumble" and action_spec.get("factored", True):
            base_kind = action_spec["base"]["kind"]
            if base_kind == "lookup":
                g_inv, nf_inv = _lookup_action_masks()
                arrays["mask_ground_invalid"] = g_inv.numpy()
                arrays["mask_noflip_invalid"] = nf_inv.numpy()
                export_mask = True
            elif base_kind == "multi_discrete" and action_spec["base"].get("is_default_rl", False):
                export_mask = True

    from eclipse_rl.provenance import checkpoint_provenance, PROVENANCE_NOTICE, PROVENANCE_REPOSITORY
    prov = checkpoint_provenance(stage="rlbot_export")
    arrays["__provenance__"] = np.array(json.dumps(prov, sort_keys=True))

    os.makedirs(folder, exist_ok=True)
    for f in ("agent.py", "bot.py", "loadout.toml", "requirements.txt"):
        shutil.copyfile(os.path.join(TEMPLATE, f), os.path.join(folder, f))
    np.savez(os.path.join(folder, "policy.npz"), **arrays)

    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "bot"
    agent_id = f"eclipserl/{slug}"
    info = {
        "agent_id": agent_id,
        "provenance": prov,
        "arch": arch,
        "blocks": blocks,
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
description = "Trained with EclipseRL"
fun_fact = ""
source_link = {quote(PROVENANCE_REPOSITORY)}
developer = ""
language = "python"
tags = ["1v1", "teamplay"]
''')
    return folder
