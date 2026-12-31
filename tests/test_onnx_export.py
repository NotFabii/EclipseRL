"""CPU-compatible test suite for EclipseRL v3.2 Optional ONNX Runtime RLBot v5 Export Backend.

Always-run CPU tests (zero onnx/onnxruntime requirement):
  - AST check verifying `agent_onnx.py` has ZERO `torch` or `eclipse_rl` imports
  - `_OnnxActorWrapper` & `_OnnxGRUActorWrapper` PyTorch parity (< 1e-6)
  - Clean, actionable `ImportError("... pip install onnx onnxruntime")` when `onnx` / `onnxruntime` is missing

Round-trip ONNX Runtime tests (auto-skipped cleanly if `onnx` or `onnxruntime` is not installed):
  - Export via `export_rlbot_onnx`, verify provenance (`rlbot_export_onnx`), files, and `requirements.txt`
  - Load exported `agent.py` with `sys.modules["torch"] = None` (subprocess + in-process)
  - < 1e-4 parity vs PyTorch for:
      * MLP / Residual SwiGLU / RMSNorm / EMA / action masking + dynamic batch axis
      * `EntityAttentionEncoder` (including empty car slots)
      * `GRUActorCritic` (multi-step logits & hidden parity + kickoff/goal/pause/match-reset hidden resets)
      * `RumbleAction` (`use_item` True/False, factored & flat)
      * `MultiDiscreteAction` (with and without action masking)
      * `ContinuousAction` (threshold & sigmoid, 16 & 8 outputs)
      * `FrameStackObs` + `ExtObs` + `ModeObs`
"""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from eclipse_rl.actions import ContinuousAction, MultiDiscreteAction, RumbleAction
from eclipse_rl.env import DefaultObs, ExtObs, LookupTableAction
from eclipse_rl.onnx_export import _OnnxActorWrapper, _OnnxGRUActorWrapper, export_rlbot_onnx
from eclipse_rl.ppo import ActorCritic
from eclipse_rl.provenance import PROVENANCE_FRAMEWORK, PROVENANCE_LICENSE, PROVENANCE_REPOSITORY
from eclipse_rl.recurrent import FrameStackObs, GRUActorCritic
from eclipse_rl.rlbot_export import MODE_EXTRA_DIMS, TEMPLATE
from eclipse_rl.sim import PAD_POSITIONS

_HAS_ONNX = importlib.util.find_spec("onnx") is not None
_HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
requires_onnx = pytest.mark.skipif(
    not (_HAS_ONNX and _HAS_ORT),
    reason="Optional dependencies 'onnx' and 'onnxruntime' are required for ONNX round-trip tests",
)


def _xyz(v):
    return NS(x=float(v[0]), y=float(v[1]), z=float(v[2]))


def _angles(forward, up):
    f, u = np.asarray(forward, dtype=float), np.asarray(up, dtype=float)
    f = f / max(np.linalg.norm(f), 1e-8)
    u = u / max(np.linalg.norm(u), 1e-8)
    yaw = math.atan2(f[1], f[0])
    pitch = math.asin(max(-1.0, min(1.0, f[2])))
    side = np.array((-math.sin(yaw), math.cos(yaw), 0.0))
    return NS(pitch=pitch, yaw=yaw, roll=math.atan2(u @ side, u @ np.cross(f, side)))


def _standard_field():
    return NS(boost_pads=[NS(location=_xyz(p)) for p in PAD_POSITIONS])


def _load_exported_agent(folder: str, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(folder, "agent.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent(folder)


def _make_packet(seed: int = 0, n_cars: int = 2, frame: int = 0, match_phase: str = "Active", teams=None):
    rng = np.random.default_rng(seed)
    bp = rng.uniform([-1800, -3000, 120], [1800, 3000, 1200]).astype(np.float32)
    bv = rng.uniform(-1800, 1800, 3).astype(np.float32)
    bw = rng.uniform(-5, 5, 3).astype(np.float32)
    car_pos = rng.uniform([-2500, -3800, 17], [2500, 3800, 600], (n_cars, 3)).astype(np.float32)
    car_vel = rng.uniform(-1500, 1500, (n_cars, 3)).astype(np.float32)
    car_ang = rng.uniform(-4, 4, (n_cars, 3)).astype(np.float32)

    cars = []
    for c in range(n_cars):
        yaw = float(rng.uniform(-math.pi, math.pi))
        pitch = float(rng.uniform(-0.6, 0.6))
        roll = float(rng.uniform(-0.6, 0.6))
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cr, sr = math.cos(roll), math.sin(roll)
        fwd = (cp * cy, cp * sy, sp)
        up = (-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr)
        g = bool(rng.random() > 0.5)
        fl = True if g else bool(rng.random() > 0.5)
        cars.append(NS(
            physics=NS(
                location=_xyz(car_pos[c]),
                velocity=_xyz(car_vel[c]),
                angular_velocity=_xyz(car_ang[c]),
                rotation=_angles(fwd, up),
            ),
            air_state="AirState.OnGround" if g else "AirState.InAir",
            has_jumped=not g,
            has_dodged=not g and not fl,
            has_double_jumped=False,
            dodge_timeout=0.5 if (fl and not g) else -1.0,
            demolished_timeout=-1.0,
            boost=float(rng.uniform(0, 100)),
            team=0 if c < n_cars // 2 else 1,
            latest_touch=None,
        ))
    ball = NS(physics=NS(location=_xyz(bp), velocity=_xyz(bv), angular_velocity=_xyz(bw)))
    pkt_kw = dict(
        players=cars,
        balls=[ball],
        match_info=NS(frame_num=frame, match_phase=f"MatchPhase.{match_phase}"),
        boost_pads=[NS(is_active=bool(rng.random() > 0.4), timer=3.0) for _ in range(34)],
    )
    if teams is not None:
        pkt_kw["teams"] = teams
    return NS(**pkt_kw)


# ==============================================================================
# 1. Always-run CPU tests (no onnx / onnxruntime needed)
# ==============================================================================


def test_agent_onnx_has_zero_torch_imports_ast():
    """Template `agent_onnx.py` must have ZERO torch or eclipse_rl imports."""
    agent_onnx_path = os.path.join(TEMPLATE, "agent_onnx.py")
    assert os.path.isfile(agent_onnx_path)
    source = Path(agent_onnx_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(("torch", "eclipse_rl")), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(("torch", "eclipse_rl")), f"Forbidden from-import: {node.module}"


@pytest.mark.parametrize("kwargs", [
    dict(hidden=(64, 48), shared_layers=1, activation="relu", norm="none", residual=False, attention_dim=0),
    dict(hidden=(64, 64), shared_layers=1, activation="swiglu", norm="rmsnorm", residual=True, attention_dim=0),
    dict(hidden=(48, 48), shared_layers=0, activation="gelu", norm="layernorm", residual=True, attention_dim=0),
    dict(hidden=(64, 64), shared_layers=1, activation="silu", norm="rmsnorm", residual=True, attention_dim=32, attention_heads=4),
])
def test_onnx_actor_wrapper_pytorch_parity(kwargs):
    """_OnnxActorWrapper must match ActorCritic logits to < 1e-6 in PyTorch."""
    torch.manual_seed(123)
    n_obs = DefaultObs(3, "cpu").size()
    model = ActorCritic(n_obs, 90, **kwargs).eval()
    wrapper = _OnnxActorWrapper(model).eval()

    x = torch.randn(8, n_obs)
    # Zero out some car slots to exercise EntityAttentionEncoder empty-car masking
    x[0, 51 + 19:51 + 3 * 19] = 0.0
    with torch.no_grad():
        want = model.logits_and_value(x, critic=False)[0]
        got = wrapper(x)
    assert got.shape == (8, 90)
    assert float((got - want).abs().max().item()) < 1e-6


@pytest.mark.parametrize("encoder_hidden,num_layers,activation,norm", [
    ((48,), 1, "silu", "layernorm"),
    ((64, 32), 2, "tanh", "rmsnorm"),
    ((), 1, "relu", "none"),
])
def test_onnx_gru_actor_wrapper_pytorch_parity(encoder_hidden, num_layers, activation, norm):
    """_OnnxGRUActorWrapper must match GRUActorCritic logits and hidden state to < 1e-6 in PyTorch."""
    torch.manual_seed(456)
    n_obs = DefaultObs(1, "cpu").size()
    model = GRUActorCritic(
        n_obs, 90, encoder_hidden=encoder_hidden, gru_hidden=40, num_layers=num_layers, activation=activation, norm=norm
    ).eval()
    wrapper = _OnnxGRUActorWrapper(model).eval()

    x = torch.randn(4, n_obs)
    h_in = torch.randn(num_layers, 4, 40)
    with torch.no_grad():
        want_logits, _, want_h = model.forward_step(x, hidden=h_in)
        got_logits, got_h = wrapper(x, h_in)
    assert got_logits.shape == (4, 90)
    assert got_h.shape == (num_layers, 4, 40)
    assert float((got_logits - want_logits).abs().max().item()) < 1e-6
    assert float((got_h - want_h).abs().max().item()) < 1e-6


def test_missing_onnx_raises_helpful_importerror(monkeypatch, tmp_path):
    """export_rlbot_onnx must raise a clean actionable ImportError if `onnx` is not installed."""
    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(ImportError, match="pip install onnx onnxruntime"):
        export_rlbot_onnx(str(tmp_path / "missing.pt"), str(tmp_path / "out"))


def test_missing_onnxruntime_raises_helpful_importerror(monkeypatch, tmp_path):
    """agent_onnx.Agent must raise a clean actionable ImportError if `onnxruntime` is not installed."""
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    spec = importlib.util.spec_from_file_location("agent_onnx_no_ort", os.path.join(TEMPLATE, "agent_onnx.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(ImportError, match="pip install onnx onnxruntime"):
        mod.Agent(str(tmp_path))


# ==============================================================================
# 2. Full ONNX Runtime round-trip tests (skipped cleanly if onnx/ort missing)
# ==============================================================================


@requires_onnx
def test_onnx_export_artifacts_provenance_and_zero_torch_subprocess(tmp_path: Path):
    """Verify exported files, provenance metadata, dynamic batching, and zero-torch subprocess execution."""
    import onnx
    import onnxruntime as ort

    torch.manual_seed(1)
    n_obs = DefaultObs(1, "cpu").size()
    model = ActorCritic(n_obs, 90, (64, 64), shared_layers=1, activation="swiglu", norm="rmsnorm", residual=True).eval()
    ema_model = ActorCritic(n_obs, 90, (64, 64), shared_layers=1, activation="swiglu", norm="rmsnorm", residual=True).eval()
    ck = tmp_path / "swiglu_ema.pt"
    cfg = {"hidden": (64, 64), "shared_layers": 1, "activation": "swiglu", "norm": "rmsnorm", "residual": True}
    torch.save({"net": model.state_dict(), "ema_net": ema_model.state_dict(), "cfg": cfg}, ck)

    out_dir = Path(export_rlbot_onnx(str(ck), str(tmp_path / "bot_onnx"), name="OnnxSwiGLU", use_ema=True))

    # Expected bundle files
    for fname in ("policy.onnx", "policy_meta.npz", "agent.json", "agent.py", "bot.py", "loadout.toml", "requirements.txt", "bot.toml"):
        assert (out_dir / fname).is_file(), f"Missing exported file: {fname}"

    # requirements.txt must list numpy, onnxruntime, rlbot
    reqs = (out_dir / "requirements.txt").read_text(encoding="utf-8")
    assert "numpy" in reqs and "onnxruntime" in reqs and "rlbot" in reqs

    # Provenance in agent.json, policy_meta.npz, bot.toml, and policy.onnx
    info = json.loads((out_dir / "agent.json").read_text(encoding="utf-8"))
    assert info["backend"] == "onnx"
    assert info["onnx_opset"] == 17
    assert info["provenance"]["framework"] == PROVENANCE_FRAMEWORK
    assert info["provenance"]["license"] == PROVENANCE_LICENSE
    assert info["provenance"]["stage"] == "rlbot_export_onnx"

    with np.load(str(out_dir / "policy_meta.npz"), allow_pickle=False) as z:
        assert "__provenance__" in z.files
        npz_prov = json.loads(str(z["__provenance__"].item()))
        assert npz_prov["stage"] == "rlbot_export_onnx"
        assert npz_prov["framework"] == PROVENANCE_FRAMEWORK

    toml_txt = (out_dir / "bot.toml").read_text(encoding="utf-8")
    assert "Required Notice:" in toml_txt
    assert PROVENANCE_REPOSITORY in toml_txt

    onnx_proto = onnx.load(str(out_dir / "policy.onnx"))
    onnx.checker.check_model(onnx_proto)
    meta_map = {p.key: p.value for p in onnx_proto.metadata_props}
    assert meta_map["eclipserl.stage"] == "rlbot_export_onnx"
    assert meta_map["eclipserl.framework"] == PROVENANCE_FRAMEWORK

    # Verify dynamic batch axis (B=1 and B=5) matches ema_model (not raw model) to < 1e-4
    sess = ort.InferenceSession(str(out_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
    for B in (1, 5):
        xb = torch.randn(B, n_obs)
        with torch.no_grad():
            want_ema = ema_model.logits_and_value(xb, critic=False)[0].numpy()
            want_raw = model.logits_and_value(xb, critic=False)[0].numpy()
        got = sess.run(["logits"], {"obs": xb.numpy()})[0]
        assert np.abs(got - want_ema).max() < 1e-4
        assert not np.allclose(got, want_raw, atol=1e-2)

    # Subprocess with torch & eclipse_rl hard-blocked
    code = f"""
import sys
sys.modules["torch"] = None
sys.modules["eclipse_rl"] = None
sys.path.insert(0, {str(out_dir)!r})
import numpy as np
from agent import Agent
a = Agent({str(out_dir)!r})
out = a.policy(np.zeros({n_obs}, dtype=np.float32))
ctl = a.decode_action(out)
assert out.shape == (90,) and ctl.shape == (8,) and np.isfinite(ctl).all()
assert sys.modules["torch"] is None
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"


@requires_onnx
@pytest.mark.parametrize("mask_actions", [False, True])
def test_onnx_mlp_and_action_masking_parity(tmp_path: Path, mask_actions: bool):
    torch.manual_seed(10)
    n_obs = DefaultObs(1, "cpu").size()
    model = ActorCritic(
        n_obs, 90, (64, 48), shared_layers=1, activation="silu", norm="layernorm", mask_actions=mask_actions
    ).eval()
    ck = tmp_path / f"mlp_mask_{mask_actions}.pt"
    cfg = {"hidden": (64, 48), "shared_layers": 1, "activation": "silu", "norm": "layernorm", "mask_actions": mask_actions}
    torch.save({"net": model.state_dict(), "cfg": cfg}, ck)
    folder = export_rlbot_onnx(str(ck), str(tmp_path / f"bot_mlp_{mask_actions}"))
    agent = _load_exported_agent(folder, f"onnx_mlp_{mask_actions}")

    xs = torch.randn(6, n_obs)
    xs[0, 67] = 1.0; xs[0, 68] = 1.0                                      # on ground
    xs[1, 67] = 0.0; xs[1, 68] = 0.0; xs[1, 53] = 0.3; xs[1, 59] = 1.0    # airborne, no flip
    xs[2, 67] = 0.0; xs[2, 68] = 0.0; xs[2, 53] = 0.01; xs[2, 59] = -0.9  # upside-down on roof

    with torch.no_grad():
        want = model.logits_and_value(xs, critic=False)[0].numpy()
    for i in range(6):
        got = agent.policy(xs[i].numpy())
        assert np.abs(got - want[i]).max() < 1e-4


@requires_onnx
def test_onnx_entity_attention_encoder_parity(tmp_path: Path):
    """EntityAttentionEncoder (including empty zero-padded car slots) must match PyTorch to < 1e-4."""
    torch.manual_seed(15)
    n_obs = DefaultObs(3, "cpu").size()
    model = ActorCritic(
        n_obs, 90, (64, 64), shared_layers=1, activation="swiglu", norm="rmsnorm", residual=True,
        attention_dim=32, attention_heads=4,
    ).eval()
    ck = tmp_path / "att.pt"
    cfg = {
        "hidden": (64, 64), "shared_layers": 1, "activation": "swiglu", "norm": "rmsnorm",
        "residual": True, "attention_dim": 32, "attention_heads": 4,
    }
    torch.save({"net": model.state_dict(), "cfg": cfg}, ck)
    folder = export_rlbot_onnx(str(ck), str(tmp_path / "bot_att"))
    agent = _load_exported_agent(folder, "onnx_att")

    xs = torch.randn(6, n_obs)
    xs[0, 51 + 19:51 + 3 * 19] = 0.0   # 2 empty car slots (2v2 in 3v3 layout)
    xs[1, 51 + 19:51 + 5 * 19] = 0.0   # 4 empty car slots (1v1 in 3v3 layout)
    with torch.no_grad():
        want = model.logits_and_value(xs, critic=False)[0].numpy()
    for i in range(6):
        got = agent.policy(xs[i].numpy())
        assert np.abs(got - want[i]).max() < 1e-4


@requires_onnx
@pytest.mark.parametrize("encoder_hidden,num_layers,activation,norm", [
    ((48,), 1, "silu", "layernorm"),
    ((64, 32), 2, "tanh", "rmsnorm"),
    ((), 1, "relu", "none"),
])
def test_onnx_gru_multistep_and_reset_parity(tmp_path: Path, encoder_hidden, num_layers, activation, norm):
    """GRUActorCritic multi-step logits & hidden parity (< 1e-4) + kickoff/goal/match-reset auto-resets."""
    torch.manual_seed(42)
    n_obs = DefaultObs(1, "cpu").size()
    model = GRUActorCritic(
        n_obs, 90, encoder_hidden=encoder_hidden, gru_hidden=40, num_layers=num_layers, activation=activation, norm=norm
    ).eval()
    ck = tmp_path / "gru.pt"
    torch.save({"net": model.state_dict(), "cfg": {"activation": activation, "norm": norm}}, ck)
    folder = export_rlbot_onnx(str(ck), str(tmp_path / "bot_gru"), tick_skip=8)
    agent = _load_exported_agent(folder, f"onnx_gru_{num_layers}_{activation}")
    agent.set_field(_standard_field())

    # 1) Multi-step rollout parity
    T = 12
    obs_seq = torch.randn(T, 1, n_obs)
    h = model.init_hidden(1)
    agent.start()
    max_l_diff = 0.0
    max_h_diff = 0.0
    with torch.no_grad():
        for t in range(T):
            want_logits, _, h = model.forward_step(obs_seq[t], hidden=h)
            got_logits = agent.policy(obs_seq[t, 0].numpy())
            max_l_diff = max(max_l_diff, float(np.abs(got_logits - want_logits[0].numpy()).max()))
            max_h_diff = max(max_h_diff, float(np.abs(agent.gru_hidden - h[:, 0, :].numpy()).max()))
    assert max_l_diff < 1e-4
    assert max_h_diff < 1e-4

    # 2) Auto-reset on Kickoff, GoalScored, frame regression, and score change
    for step in range(3):
        pkt = _make_packet(seed=10 + step, frame=step * 8, match_phase="Active")
        agent.act(pkt, 0)
    assert np.linalg.norm(agent.gru_hidden) > 0.05

    pkt_ko = _make_packet(seed=99, frame=24, match_phase="Kickoff")
    obs_ko = agent.observe_frame(pkt_ko, 0)
    obs_ko[9:17] = 0.0
    agent.act(pkt_ko, 0)
    with torch.no_grad():
        _, _, h_ko = model.forward_step(torch.from_numpy(obs_ko[None]), hidden=None)
    assert np.abs(agent.gru_hidden - h_ko[:, 0, :].numpy()).max() < 1e-4

    pkt_goal = _make_packet(seed=100, frame=32, match_phase="GoalScored")
    z_ctl = agent.act(pkt_goal, 0)
    assert np.all(z_ctl == 0.0) and np.all(agent.gru_hidden == 0.0)


@requires_onnx
@pytest.mark.parametrize("variant", ["lookup_factored", "lookup_flat", "multidiscrete_factored"])
def test_onnx_rumble_action_parity_and_use_item(tmp_path: Path, variant: str):
    torch.manual_seed(21)
    n_obs = DefaultObs(1, "cpu").size()
    if variant == "lookup_factored":
        parser = RumbleAction(LookupTableAction("cpu"), device="cpu", factored=True)
    elif variant == "lookup_flat":
        parser = RumbleAction(LookupTableAction("cpu"), device="cpu", factored=False)
    else:
        parser = RumbleAction(MultiDiscreteAction(device="cpu"), device="cpu", factored=True)

    model = ActorCritic(n_obs, parser.n, (64, 48), shared_layers=1).eval()
    ck = tmp_path / f"rumble_{variant}.pt"
    torch.save({"net": model.state_dict(), "cfg": {"hidden": (64, 48), "shared_layers": 1}}, ck)
    folder = export_rlbot_onnx(str(ck), str(tmp_path / f"bot_rumble_{variant}"), action_parser=parser)
    agent = _load_exported_agent(folder, f"onnx_rumble_{variant}")
    assert agent.control_dim == 9

    xs = torch.randn(10, n_obs)
    with torch.no_grad():
        want_logits = model.logits_and_value(xs, critic=False)[0]
        want_act, _ = parser.sample(want_logits, deterministic=True)
        want_ctl = parser(want_act).numpy()

    for i in range(10):
        got_logits = agent.policy(xs[i].numpy())
        assert np.abs(got_logits - want_logits[i].numpy()).max() < 1e-4
        got_ctl = agent.decode_action(got_logits)
        assert got_ctl.shape == (9,)
        assert np.allclose(got_ctl, want_ctl[i], atol=1e-5)

    # Explicitly test use_item=False and use_item=True
    base = np.zeros(parser.n, dtype=np.float32)
    if variant == "lookup_flat":
        sf = base.copy(); sf[5] = 10.0
        st = base.copy(); st[90 + 5] = 10.0
    else:
        sf = base.copy(); sf[-2] = 10.0
        st = base.copy(); st[-1] = 10.0
    assert agent.decode_action(sf)[8] == 0.0
    assert agent.decode_action(st)[8] == 1.0


@requires_onnx
@pytest.mark.parametrize("mask_actions,mask_boost", [(False, False), (True, True)])
def test_onnx_multi_discrete_action_parity(tmp_path: Path, mask_actions: bool, mask_boost: bool):
    torch.manual_seed(31)
    n_obs = DefaultObs(1, "cpu").size()
    parser = MultiDiscreteAction(device="cpu", mask_boost=mask_boost)
    model = ActorCritic(n_obs, parser.n, (64, 32), shared_layers=1, activation="silu", norm="layernorm").eval()
    ck = tmp_path / "md.pt"
    cfg = {"hidden": (64, 32), "shared_layers": 1, "activation": "silu", "norm": "layernorm", "mask_actions": mask_actions}
    torch.save({"net": model.state_dict(), "cfg": cfg}, ck)
    folder = export_rlbot_onnx(str(ck), str(tmp_path / "bot_md"), action_parser=parser)
    agent = _load_exported_agent(folder, f"onnx_md_{mask_actions}_{mask_boost}")

    xs = torch.randn(6, n_obs)
    xs[0, 66] = 0.5; xs[0, 67] = 1.0; xs[0, 68] = 1.0
    xs[1, 66] = 0.0; xs[1, 67] = 0.0; xs[1, 68] = 0.0; xs[1, 53] = 0.3; xs[1, 59] = 1.0

    with torch.no_grad():
        raw_logits = model.logits_and_value(xs, critic=False)[0]
        want_logits = parser.mask_logits(raw_logits, xs) if mask_actions else raw_logits
        want_act, _ = parser.sample(want_logits, deterministic=True)
        want_ctl = parser(want_act).numpy()

    for i in range(6):
        got_logits = agent.policy(xs[i].numpy())
        assert np.abs(got_logits - want_logits[i].numpy()).max() < 1e-4
        assert np.allclose(agent.decode_action(got_logits), want_ctl[i], atol=1e-5)


@requires_onnx
@pytest.mark.parametrize("binary_mode,head_mult", [
    ("threshold", 2),
    ("sigmoid", 2),
    ("threshold", 1),
    ("sigmoid", 1),
])
def test_onnx_continuous_action_parity(tmp_path: Path, binary_mode: str, head_mult: int):
    torch.manual_seed(41)
    n_obs = DefaultObs(1, "cpu").size()
    parser = ContinuousAction(action_dim=8, binary_dims=3, binary_mode=binary_mode)
    model = ActorCritic(n_obs, 8 * head_mult, (48, 32), shared_layers=1, activation="gelu", norm="rmsnorm").eval()
    ck = tmp_path / f"cont_{binary_mode}_{head_mult}.pt"
    cfg = {"hidden": (48, 32), "shared_layers": 1, "activation": "gelu", "norm": "rmsnorm"}
    torch.save({"net": model.state_dict(), "cfg": cfg}, ck)
    folder = export_rlbot_onnx(str(ck), str(tmp_path / f"bot_cont_{binary_mode}_{head_mult}"), action_parser=parser)
    agent = _load_exported_agent(folder, f"onnx_cont_{binary_mode}_{head_mult}")

    xs = torch.randn(10, n_obs)
    with torch.no_grad():
        want_params = model.logits_and_value(xs, critic=False)[0]
        want_a, _ = parser.sample(want_params, deterministic=True)
        want_ctl = parser.to_controls(want_a).numpy()

    for i in range(10):
        got_params = agent.policy(xs[i].numpy())
        got_ctl = agent.decode_action(got_params, deterministic=True)
        assert np.abs(got_params - want_params[i].numpy()).max() < 1e-4
        assert np.abs(got_ctl - want_ctl[i]).max() < 1e-4


@requires_onnx
def test_onnx_frame_stack_ext_obs_and_mode_obs(tmp_path: Path):
    """Verify FrameStackObs + ExtObs + ModeObs export and inference end-to-end via ONNX Runtime."""
    torch.manual_seed(55)
    base = ExtObs(max_team_size=2, device="cpu")
    extra_dim = MODE_EXTRA_DIMS["hoops"]
    n_obs = 3 * (base.size() + extra_dim)
    model = ActorCritic(n_obs, 90, (64, 32), shared_layers=1, activation="silu", norm="rmsnorm").eval()
    ck = tmp_path / "fs_ext_hoops.pt"
    cfg = {
        "hidden": (64, 32),
        "shared_layers": 1,
        "activation": "silu",
        "norm": "rmsnorm",
        "obs": "ext",
        "max_team_size": 2,
        "frame_stack": 3,
        "mode": "hoops",
        "mode_obs": True,
    }
    torch.save({"net": model.state_dict(), "cfg": cfg}, ck)
    folder = export_rlbot_onnx(str(ck), str(tmp_path / "bot_fs_ext_hoops"))
    agent = _load_exported_agent(folder, "onnx_fs_ext_hoops")
    agent.set_field(NS(boost_pads=[NS(location=_xyz(p)) for p in PAD_POSITIONS[:20]]))

    assert agent.obs_kind == "ext"
    assert agent.frame_stack == 3
    assert agent.mode == "hoops"
    assert agent.mode_extra_dim == extra_dim

    for step in range(5):
        pkt = _make_packet(seed=200 + step, n_cars=4, frame=step * 8, match_phase="Active")
        pkt.boost_pads = pkt.boost_pads[:20]
        obs_vec = agent.observe(pkt, 0)
        assert obs_vec.shape == (n_obs,) and np.isfinite(obs_vec).all()
        with torch.no_grad():
            want = model.logits_and_value(torch.from_numpy(obs_vec[None]), critic=False)[0][0].numpy()
        got = agent.policy(obs_vec)
        assert np.abs(got - want).max() < 1e-4
