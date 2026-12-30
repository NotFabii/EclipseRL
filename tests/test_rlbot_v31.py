"""CPU-compatible comprehensive test suite for EclipseRL v3.1 Pure-NumPy RLBot v5 Export.

Verifies < 1e-4 float/bit parity between PyTorch models/obs/action parsers and the exported pure-NumPy
RLBot v5 bot (with ZERO PyTorch dependency at inference time) for:
  - GRUActorCritic (single/multi-layer, norms/activations, multi-step sequence + kickoff/goal/reset hidden resets)
  - FrameStackObs (ring-buffer wrap-around, tick-skip stability, reset repeats first frame)
  - RumbleAction (factored lookup 92, flat lookup 180, factored multidiscrete 23, use_item True/False & ControllerState)
  - MultiDiscreteAction (default 21, custom branches, action masking)
  - ContinuousAction (threshold & sigmoid, mean+log_std 16 & mean-only 8)
  - ModeObs (hoops, heatseeker, snowday, rumble, dropshot + safe fallbacks on standard RLBot v5 packets)
"""
from __future__ import annotations

import ast
import importlib.util
import math
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from eclipse_rl import (
    ContinuousAction,
    DefaultObs,
    ExtObs,
    FrameStackObs,
    GRUActorCritic,
    LookupTableAction,
    MultiDiscreteAction,
    RumbleAction,
    export_rlbot,
)
from eclipse_rl.ppo import ActorCritic
from eclipse_rl.rlbot_export import MODE_EXTRA_DIMS
from eclipse_rl.sim import DROPSHOT_TILE_POSITIONS, PAD_POSITIONS, State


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


def _load_agent(folder: str, mod_name: str = "exported_agent_v31"):
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(folder, "agent.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Agent(folder)


def _standard_field():
    return NS(boost_pads=[NS(location=_xyz(p)) for p in PAD_POSITIONS])


def _make_state_and_packet(
    seed: int = 0,
    n_cars: int = 2,
    frame: int = 0,
    match_phase: str | None = "Active",
    teams=None,
    ball_pos=None,
    ball_vel=None,
    ball_ang=None,
    extra_packet_attrs: dict | None = None,
    extra_car_attrs: list[dict] | None = None,
):
    """Build a CPU State [1, ...] and matching RLBot v5 GamePacket mock."""
    rng = np.random.default_rng(seed)
    bp = np.asarray(ball_pos if ball_pos is not None else rng.uniform([-1800, -3000, 120], [1800, 3000, 1200]), dtype=np.float32)
    bv = np.asarray(ball_vel if ball_vel is not None else rng.uniform(-1800, 1800, 3), dtype=np.float32)
    bw = np.asarray(ball_ang if ball_ang is not None else rng.uniform(-5, 5, 3), dtype=np.float32)

    car_pos = rng.uniform([-2500, -3800, 17], [2500, 3800, 600], (n_cars, 3)).astype(np.float32)
    car_vel = rng.uniform(-1500, 1500, (n_cars, 3)).astype(np.float32)
    car_ang = rng.uniform(-4, 4, (n_cars, 3)).astype(np.float32)

    # Orthonormal forward / up per car
    car_fwd = np.zeros((n_cars, 3), dtype=np.float32)
    car_up = np.zeros((n_cars, 3), dtype=np.float32)
    for c in range(n_cars):
        yaw = float(rng.uniform(-math.pi, math.pi))
        pitch = float(rng.uniform(-0.6, 0.6))
        roll = float(rng.uniform(-0.6, 0.6))
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cr, sr = math.cos(roll), math.sin(roll)
        car_fwd[c] = (cp * cy, cp * sy, sp)
        car_up[c] = (-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr)

    boost = rng.uniform(0, 100, n_cars).astype(np.float32)
    on_ground = (rng.random(n_cars) > 0.5).astype(np.float32)
    has_flip = np.where(on_ground > 0.5, 1.0, (rng.random(n_cars) > 0.5).astype(np.float32)).astype(np.float32)
    is_demoed = np.zeros(n_cars, dtype=np.float32)
    team = np.array([0 if c < n_cars // 2 else 1 for c in range(n_cars)], dtype=np.float32)
    touched = np.zeros(n_cars, dtype=np.float32)
    supersonic = (np.linalg.norm(car_vel, axis=-1) > 2200.0).astype(np.float32)
    pads = (rng.random(34) > 0.4).astype(np.float32)

    state = State(
        ball_pos=torch.from_numpy(bp[None]),
        ball_vel=torch.from_numpy(bv[None]),
        ball_ang=torch.from_numpy(bw[None]),
        car_pos=torch.from_numpy(car_pos[None]),
        car_vel=torch.from_numpy(car_vel[None]),
        car_ang=torch.from_numpy(car_ang[None]),
        car_forward=torch.from_numpy(car_fwd[None]),
        car_up=torch.from_numpy(car_up[None]),
        boost=torch.from_numpy(boost[None]),
        on_ground=torch.from_numpy(on_ground[None]),
        has_flip=torch.from_numpy(has_flip[None]),
        is_demoed=torch.from_numpy(is_demoed[None]),
        team=torch.from_numpy(team[None]),
        touched=torch.from_numpy(touched[None]),
        supersonic=torch.from_numpy(supersonic[None]),
        pads=torch.from_numpy(pads[None]),
    )

    cars = []
    for c in range(n_cars):
        g = bool(on_ground[c] > 0.5)
        fl = bool(has_flip[c] > 0.5)
        kw = dict(
            physics=NS(
                location=_xyz(car_pos[c]),
                velocity=_xyz(car_vel[c]),
                angular_velocity=_xyz(car_ang[c]),
                rotation=_angles(car_fwd[c], car_up[c]),
            ),
            air_state="AirState.OnGround" if g else "AirState.InAir",
            has_jumped=not g,
            has_dodged=not g and not fl,
            has_double_jumped=False,
            dodge_timeout=0.5 if (fl and not g) else -1.0,
            demolished_timeout=-1.0,
            boost=float(boost[c]),
            team=int(team[c]),
            latest_touch=None,
        )
        if extra_car_attrs and c < len(extra_car_attrs):
            kw.update(extra_car_attrs[c])
        cars.append(NS(**kw))

    ball = NS(physics=NS(location=_xyz(bp), velocity=_xyz(bv), angular_velocity=_xyz(bw)))
    mi_kw = {"frame_num": frame}
    if match_phase is not None:
        mi_kw["match_phase"] = f"MatchPhase.{match_phase}"
    pkt_kw = dict(
        players=cars,
        balls=[ball],
        match_info=NS(**mi_kw),
        boost_pads=[NS(is_active=bool(pads[i] > 0.5)) for i in range(34)],
    )
    if teams is not None:
        pkt_kw["teams"] = teams
    if extra_packet_attrs:
        pkt_kw.update(extra_packet_attrs)
    return state, NS(**pkt_kw)


# ==============================================================================
# 1. Zero PyTorch dependency check
# ==============================================================================


def test_exported_bot_has_zero_torch_dependency(tmp_path):
    """Exported agent.py and bot.py must never import torch or eclipse_rl (AST + runtime block)."""
    torch.manual_seed(0)
    obs_dim = FrameStackObs(DefaultObs(1, "cpu"), k=3).size()
    model = GRUActorCritic(obs_dim, 92, encoder_hidden=(32,), gru_hidden=32, num_layers=1)
    ck = tmp_path / "gru_rumble.pt"
    torch.save({"net": model.state_dict(), "cfg": {"activation": "silu", "norm": "layernorm", "frame_stack": 3}}, ck)
    folder = export_rlbot(
        str(ck),
        str(tmp_path / "bot"),
        name="ZeroTorchBot",
        obs_builder=FrameStackObs(DefaultObs(1, "cpu"), k=3),
        action_parser=RumbleAction(LookupTableAction("cpu"), device="cpu", factored=True),
    )

    for fname in ("agent.py", "bot.py"):
        tree = ast.parse(open(os.path.join(folder, fname), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("torch", "eclipse_rl"))
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("torch", "eclipse_rl"))

    # Execute exported Agent in a subprocess where importing torch/eclipse_rl raises ImportError
    code = f"""
import sys
sys.modules["torch"] = None
sys.modules["eclipse_rl"] = None
sys.path.insert(0, {folder!r})
import numpy as np
from agent import Agent
a = Agent({folder!r})
out = a.policy(np.zeros({obs_dim}, dtype=np.float32))
ctl = a.decode_action(out)
assert out.shape == (92,) and ctl.shape == (9,) and np.isfinite(ctl).all()
assert "torch" not in sys.modules or sys.modules["torch"] is None
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"


# ==============================================================================
# 2. GRUActorCritic parity + hidden-state resets
# ==============================================================================


@pytest.mark.parametrize("encoder_hidden,num_layers,activation,norm", [
    ((48,), 1, "silu", "layernorm"),
    ((64, 32), 2, "tanh", "rmsnorm"),
    ((), 1, "relu", "none"),
    ((32,), 2, "gelu", "layernorm"),
])
def test_gru_actor_critic_multistep_parity(tmp_path, encoder_hidden, num_layers, activation, norm):
    torch.manual_seed(42)
    n_obs = DefaultObs(1, "cpu").size()
    model = GRUActorCritic(
        n_obs, 90, encoder_hidden=encoder_hidden, gru_hidden=40, num_layers=num_layers, activation=activation, norm=norm
    ).eval()
    ck = tmp_path / "gru.pt"
    torch.save({"net": model.state_dict(), "cfg": {"activation": activation, "norm": norm}}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / "bot"), name="GRUBot")
    agent = _load_agent(folder, f"gru_agent_{num_layers}_{activation}")

    T = 15
    obs_seq = torch.randn(T, 1, n_obs)
    h = model.init_hidden(1)
    agent.start()
    max_diff = 0.0
    max_h_diff = 0.0
    with torch.no_grad():
        for t in range(T):
            want_logits, _, h = model.forward_step(obs_seq[t], hidden=h)
            got_logits = agent.policy(obs_seq[t, 0].numpy())
            max_diff = max(max_diff, float(np.abs(got_logits - want_logits[0].numpy()).max()))
            max_h_diff = max(max_h_diff, float(np.abs(agent.gru_hidden - h[:, 0, :].numpy()).max()))

    assert max_diff < 1e-4, f"GRU logits max_abs_diff={max_diff}"
    assert max_h_diff < 1e-4, f"GRU hidden max_abs_diff={max_h_diff}"


def test_gru_hidden_auto_reset_on_kickoff_goal_pause_and_match_reset(tmp_path):
    torch.manual_seed(7)
    obs_b = DefaultObs(1, "cpu")
    n_obs = obs_b.size()
    model = GRUActorCritic(n_obs, 90, encoder_hidden=(48,), gru_hidden=32, num_layers=2).eval()
    ck = tmp_path / "gru_reset.pt"
    torch.save({"net": model.state_dict(), "cfg": {"activation": "silu", "norm": "layernorm"}}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / "bot"), tick_skip=8)
    agent = _load_agent(folder, "gru_reset_agent")
    agent.set_field(_standard_field())

    # Roll forward 4 active decision ticks so hidden state is strongly non-zero
    for step in range(4):
        _, pkt = _make_state_and_packet(seed=10 + step, frame=step * 8, match_phase="Active")
        agent.act(pkt, 0)
    assert np.linalg.norm(agent.gru_hidden) > 0.1
    saved_h = agent.gru_hidden.copy()

    # 1) Direct Active -> Kickoff transition auto-resets hidden state BEFORE running policy!
    _, pkt_ko = _make_state_and_packet(seed=99, frame=32, match_phase="Kickoff")
    obs_ko_expected = agent.observe_frame(pkt_ko, 0)
    # Zero prev_action because kickoff reset zeroes self.controls first
    obs_ko_expected[9:17] = 0.0
    ctl_ko = agent.act(pkt_ko, 0)
    with torch.no_grad():
        want_fresh, _, h_fresh = model.forward_step(torch.from_numpy(obs_ko_expected[None]), hidden=None)
        want_stale, _, _ = model.forward_step(
            torch.from_numpy(obs_ko_expected[None]),
            hidden=torch.from_numpy(saved_h[:, None, :]),
        )
    assert np.abs(agent.gru_hidden - h_fresh[:, 0, :].numpy()).max() < 1e-4
    assert np.array_equal(ctl_ko, LookupTableAction("cpu").table[int(want_fresh.argmax())].numpy())
    assert not np.allclose(want_fresh.numpy(), want_stale.numpy(), atol=1e-3)

    # 2) GoalScored / Paused / Countdown phase resets hidden state to exact zeros & returns zero controls
    for phase in ("GoalScored", "Countdown", "Paused", "Replay", "Ended"):
        _, p_act = _make_state_and_packet(seed=20, frame=40, match_phase="Active")
        agent.act(p_act, 0)
        assert np.linalg.norm(agent.gru_hidden) > 0.05
        _, p_rst = _make_state_and_packet(seed=21, frame=48, match_phase=phase)
        z_ctl = agent.act(p_rst, 0)
        assert np.all(z_ctl == 0.0)
        assert np.all(agent.gru_hidden == 0.0)

    # 3) Match reset via frame regression resets hidden state
    _, p_hi = _make_state_and_packet(seed=30, frame=200, match_phase="Active")
    agent.act(p_hi, 0)
    assert np.linalg.norm(agent.gru_hidden) > 0.05
    _, p_lo = _make_state_and_packet(seed=31, frame=0, match_phase="Active")
    obs_lo = agent.observe_frame(p_lo, 0)
    obs_lo[9:17] = 0.0
    agent.act(p_lo, 0)
    with torch.no_grad():
        _, _, h_lo = model.forward_step(torch.from_numpy(obs_lo[None]), hidden=None)
    assert np.abs(agent.gru_hidden - h_lo[:, 0, :].numpy()).max() < 1e-4

    # 4) Score change resets hidden state
    _, p_s0 = _make_state_and_packet(seed=40, frame=10, match_phase="Active", teams=[NS(score=0), NS(score=0)])
    agent.act(p_s0, 0)
    _, p_s1 = _make_state_and_packet(seed=41, frame=18, match_phase="Active", teams=[NS(score=1), NS(score=0)])
    obs_s1 = agent.observe_frame(p_s1, 0)
    obs_s1[9:17] = 0.0
    agent.act(p_s1, 0)
    with torch.no_grad():
        _, _, h_s1 = model.forward_step(torch.from_numpy(obs_s1[None]), hidden=None)
    assert np.abs(agent.gru_hidden - h_s1[:, 0, :].numpy()).max() < 1e-4


# ==============================================================================
# 3. FrameStackObs parity + ring-buffer reset
# ==============================================================================


def test_frame_stack_obs_rollout_and_reset_parity(tmp_path):
    torch.manual_seed(11)
    base_obs = DefaultObs(max_team_size=2, device="cpu")
    fs = FrameStackObs(base_obs, k=4)
    model = ActorCritic(fs.size(), 90, (64, 48), shared_layers=1, activation="silu", norm="rmsnorm").eval()
    ck = tmp_path / "fs.pt"
    torch.save({"net": model.state_dict(), "cfg": {"hidden": (64, 48), "shared_layers": 1, "activation": "silu", "norm": "rmsnorm"}}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / "bot"), obs_builder=fs, tick_skip=8)
    agent = _load_agent(folder, "fs_agent")
    agent.set_field(_standard_field())
    assert agent.frame_stack == 4

    fs.reset()
    agent.start()
    prev_t = torch.zeros(1, 2, 8)
    # 8 decision ticks (> k=4 to verify circular ring-buffer wrap-around!)
    for step in range(8):
        state, pkt = _make_state_and_packet(seed=100 + step, n_cars=2, frame=step * 8, match_phase="Active")
        want_obs = fs(state, prev_t)[0].numpy()  # agent 0
        got_obs = agent.observe(pkt, 0)
        assert np.abs(got_obs - want_obs).max() < 1e-4, f"FrameStack obs mismatch at step {step}"
        with torch.no_grad():
            want_logits = model.logits_and_value(torch.from_numpy(want_obs[None]), critic=False)[0][0].numpy()
        got_logits = agent.policy(got_obs)
        assert np.abs(got_logits - want_logits).max() < 1e-4, f"FrameStack logits mismatch at step {step}"

        # Advance controls identically on both sides
        action = int(want_logits.argmax())
        ctl = LookupTableAction("cpu").table[action]
        prev_t[0, 0] = ctl
        agent.controls = ctl.numpy()

    # Reset buffer: next frame must repeat identically across all k=4 slots (zero leakage from previous episode!)
    fs.reset()
    agent.start()
    prev_t.zero_()
    state_r, pkt_r = _make_state_and_packet(seed=999, n_cars=2, frame=0, match_phase="Kickoff")
    want_r = fs(state_r, prev_t)[0].numpy()
    got_r = agent.observe(pkt_r, 0)
    assert np.abs(got_r - want_r).max() < 1e-4
    # Verify all 4 stacked frames are identical to frame 0
    f_dim = base_obs.size()
    for slot in range(4):
        assert np.allclose(got_r[slot * f_dim:(slot + 1) * f_dim], got_r[:f_dim], atol=1e-6)


# ==============================================================================
# 4. RumbleAction parity (use_item True/False & RLBot ControllerState)
# ==============================================================================


@pytest.mark.parametrize("variant", ["lookup_factored", "lookup_flat", "multidiscrete_factored"])
def test_rumble_action_parity_and_use_item(tmp_path, variant):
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
    folder = export_rlbot(str(ck), str(tmp_path / f"bot_{variant}"), action_parser=parser)
    agent = _load_agent(folder, f"rumble_{variant}")
    assert agent.control_dim == 9

    # Test 16 random observations: logits AND 9-channel controls (including use_item) must match PyTorch
    xs = torch.randn(16, n_obs)
    with torch.no_grad():
        want_logits = model.logits_and_value(xs, critic=False)[0]
        want_act, _ = parser.sample(want_logits, deterministic=True)
        want_ctl = parser(want_act).numpy()

    for i in range(16):
        got_logits = agent.policy(xs[i].numpy())
        assert np.abs(got_logits - want_logits[i].numpy()).max() < 1e-4
        got_ctl = agent.decode_action(got_logits)
        assert got_ctl.shape == (9,)
        assert np.allclose(got_ctl, want_ctl[i], atol=1e-5)

    # Explicitly force use_item=False and use_item=True in logits and verify exact boolean parity
    base_scores = np.zeros(parser.n, dtype=np.float32)
    if variant == "lookup_flat":
        scores_false = base_scores.copy(); scores_false[5] = 10.0          # base_idx=5, use_item=0
        scores_true = base_scores.copy(); scores_true[90 + 5] = 10.0       # base_idx=5, use_item=1
    else:
        scores_false = base_scores.copy(); scores_false[-2] = 10.0         # use_item=0
        scores_true = base_scores.copy(); scores_true[-1] = 10.0           # use_item=1

    ctl_f = agent.decode_action(scores_false)
    ctl_t = agent.decode_action(scores_true)
    want_f = parser(parser.sample(torch.from_numpy(scores_false[None]), deterministic=True)[0])[0].numpy()
    want_t = parser(parser.sample(torch.from_numpy(scores_true[None]), deterministic=True)[0])[0].numpy()
    assert ctl_f[8] == 0.0 and want_f[8] == 0.0
    assert ctl_t[8] == 1.0 and want_t[8] == 1.0
    assert np.allclose(ctl_f, want_f, atol=1e-5)
    assert np.allclose(ctl_t, want_t, atol=1e-5)


def test_rumble_bot_controller_state_use_item(tmp_path):
    """Verify bot.py passes use_item=True/False directly onto rlbot.flat.ControllerState."""
    rlbot_flat = pytest.importorskip("rlbot.flat")

    torch.manual_seed(22)
    n_obs = DefaultObs(1, "cpu").size()
    parser = RumbleAction(LookupTableAction("cpu"), device="cpu", factored=True)
    model = ActorCritic(n_obs, parser.n, (32,)).eval()
    ck = tmp_path / "rumble_bot.pt"
    torch.save({"net": model.state_dict(), "cfg": {"hidden": (32,)}}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / "bot"), action_parser=parser)

    # Load exported bot.py in isolation (putting folder on sys.path temporarily)
    sys.path.insert(0, folder)
    try:
        spec = importlib.util.spec_from_file_location("exported_bot_rumble", os.path.join(folder, "bot.py"))
        bot_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bot_mod)
    finally:
        sys.path.remove(folder)

    bot = object.__new__(bot_mod.EclipseBot)
    bot.agent = bot_mod.Agent(folder)
    bot.agent.set_field(_standard_field())
    bot.index = 0

    for want_item in (False, True):
        bot.agent.start()
        forced = np.zeros(92, dtype=np.float32)
        forced[3] = 5.0
        forced[91 if want_item else 90] = 10.0
        bot.agent.policy = lambda obs, f=forced: f
        _, pkt = _make_state_and_packet(seed=5, frame=0, match_phase=None)
        pkt.match_info.match_phase = rlbot_flat.MatchPhase.Active
        cs = bot.get_output(pkt)
        assert isinstance(cs, rlbot_flat.ControllerState)
        assert cs.use_item is want_item


# ==============================================================================
# 5. MultiDiscreteAction parity (default, custom, masking)
# ==============================================================================


@pytest.mark.parametrize("mask_actions,mask_boost", [(False, False), (True, False), (True, True)])
def test_multi_discrete_action_parity_and_masking(tmp_path, mask_actions, mask_boost):
    torch.manual_seed(31)
    n_obs = DefaultObs(1, "cpu").size()
    parser = MultiDiscreteAction(device="cpu", mask_boost=mask_boost)
    model = ActorCritic(n_obs, parser.n, (64, 32), shared_layers=1, activation="silu", norm="layernorm").eval()
    ck = tmp_path / "md.pt"
    cfg = {"hidden": (64, 32), "shared_layers": 1, "activation": "silu", "norm": "layernorm", "mask_actions": mask_actions}
    torch.save({"net": model.state_dict(), "cfg": cfg}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / "bot"), action_parser=parser)
    agent = _load_agent(folder, f"md_{mask_actions}_{mask_boost}")

    xs = torch.randn(6, n_obs)
    # Row 0: on ground, has boost
    xs[0, 66] = 0.5; xs[0, 67] = 1.0; xs[0, 68] = 1.0
    # Row 1: airborne, no flip, no boost, upright
    xs[1, 66] = 0.0; xs[1, 67] = 0.0; xs[1, 68] = 0.0; xs[1, 53] = 0.3; xs[1, 59] = 1.0
    # Row 2: on roof (upside down, low z) -> jump should remain allowed
    xs[2, 66] = 0.2; xs[2, 67] = 0.0; xs[2, 68] = 0.0; xs[2, 53] = 0.01; xs[2, 59] = -0.9

    with torch.no_grad():
        raw_logits = model.logits_and_value(xs, critic=False)[0]
        want_logits = parser.mask_logits(raw_logits, xs) if mask_actions else raw_logits
        want_act, _ = parser.sample(want_logits, deterministic=True)
        want_ctl = parser(want_act).numpy()

    for i in range(6):
        got_logits = agent.policy(xs[i].numpy())
        assert np.abs(got_logits - want_logits[i].numpy()).max() < 1e-4
        got_ctl = agent.decode_action(got_logits)
        assert np.allclose(got_ctl, want_ctl[i], atol=1e-5)


def test_multi_discrete_custom_branches_and_stochastic(tmp_path):
    torch.manual_seed(32)
    n_obs = DefaultObs(1, "cpu").size()
    custom_vals = ((-1.0, -0.5, 0.0, 0.5, 1.0), (-1.0, 0.0, 1.0), (-1.0, 0.0, 1.0), (-1.0, 0.0, 1.0),
                   (-1.0, 0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
    parser = MultiDiscreteAction(branch_values=custom_vals, device="cpu")
    model = ActorCritic(n_obs, parser.n, (32,)).eval()
    ck = tmp_path / "md_custom.pt"
    torch.save({"net": model.state_dict(), "cfg": {"hidden": (32,)}}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / "bot"), action_parser=parser, deterministic=False)
    agent = _load_agent(folder, "md_custom")
    x = torch.randn(1, n_obs)
    got_logits = agent.policy(x[0].numpy())
    with torch.no_grad():
        want_logits = model.logits_and_value(x, critic=False)[0][0].numpy()
    assert np.abs(got_logits - want_logits).max() < 1e-4
    for _ in range(10):
        ctl = agent.decode_action(got_logits, deterministic=False)
        for b_i, allowed in enumerate(custom_vals):
            assert float(ctl[b_i]) in allowed


# ==============================================================================
# 6. ContinuousAction parity (threshold & sigmoid, 16 & 8 outputs)
# ==============================================================================


@pytest.mark.parametrize("binary_mode,head_mult", [
    ("threshold", 2),
    ("sigmoid", 2),
    ("threshold", 1),
    ("sigmoid", 1),
])
def test_continuous_action_parity(tmp_path, binary_mode, head_mult):
    torch.manual_seed(41)
    n_obs = DefaultObs(1, "cpu").size()
    parser = ContinuousAction(action_dim=8, binary_dims=3, binary_mode=binary_mode)
    n_out = 8 * head_mult
    model = ActorCritic(n_obs, n_out, (48, 32), shared_layers=1, activation="gelu", norm="rmsnorm").eval()
    ck = tmp_path / f"cont_{binary_mode}_{head_mult}.pt"
    torch.save({"net": model.state_dict(), "cfg": {"hidden": (48, 32), "shared_layers": 1, "activation": "gelu", "norm": "rmsnorm"}}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / f"bot_{binary_mode}_{head_mult}"), action_parser=parser)
    agent = _load_agent(folder, f"cont_{binary_mode}_{head_mult}")

    xs = torch.randn(16, n_obs)
    with torch.no_grad():
        want_params = model.logits_and_value(xs, critic=False)[0]
        want_a, _ = parser.sample(want_params, deterministic=True)
        want_ctl = parser.to_controls(want_a).numpy()

    max_p_diff = 0.0
    max_c_diff = 0.0
    for i in range(16):
        got_params = agent.policy(xs[i].numpy())
        got_ctl = agent.decode_action(got_params, deterministic=True)
        max_p_diff = max(max_p_diff, float(np.abs(got_params - want_params[i].numpy()).max()))
        max_c_diff = max(max_c_diff, float(np.abs(got_ctl - want_ctl[i]).max()))
        if binary_mode == "threshold":
            assert all(v in (0.0, 1.0) for v in got_ctl[5:])
        else:
            assert np.all((got_ctl[5:] >= 0.0) & (got_ctl[5:] <= 1.0))
        assert np.all(np.abs(got_ctl[:5]) <= 1.0)

        # Stochastic sampling produces valid bounded controls
        s_ctl = agent.decode_action(got_params, deterministic=False)
        assert s_ctl.shape == (8,) and np.isfinite(s_ctl).all()
        assert np.all(np.abs(s_ctl[:5]) <= 1.0)

    assert max_p_diff < 1e-4, f"Continuous params max_abs_diff={max_p_diff}"
    assert max_c_diff < 1e-4, f"Continuous controls max_abs_diff={max_c_diff}"


# ==============================================================================
# 7. ModeObs parity & safe fallbacks across all 5 Extra Modes
# ==============================================================================


def _ref_mode_features(mode: str, state: State, car_idx: int) -> np.ndarray:
    """Reference PyTorch-style ModeObs math (aligned with eclipse_rl/modes_rl.py) for CPU verification."""
    me_team = int(state.team[0, car_idx].item() > 0.5)
    turn = np.array((-1.0, -1.0, 1.0) if me_team == 1 else (1.0, 1.0, 1.0), dtype=np.float32)
    bp = state.ball_pos[0].numpy() * turn
    bv = state.ball_vel[0].numpy() * turn
    bw = state.ball_ang[0].numpy() * turn
    cp = state.car_pos[0, car_idx].numpy() * turn

    if mode == "hoops":
        opp_rim = np.array([0.0, 3232.0, 365.0], dtype=np.float32)
        own_rim = np.array([0.0, -3232.0, 365.0], dtype=np.float32)
        out = []
        for tgt, src in ((opp_rim, cp), (own_rim, cp), (opp_rim, bp), (own_rim, bp)):
            d = tgt - src
            dist = math.sqrt(max(float(np.dot(d, d)), 1e-6))
            out.extend((d / 2300.0).tolist() + [dist / 2300.0])
        out.extend([(float(bp[2]) - 365.0) / 1000.0, (float(cp[2]) - 365.0) / 1000.0])
        return np.array(out, dtype=np.float32)

    if mode == "heatseeker":
        tt = int(state.target_team[0].item()) if state.target_team is not None else -1
        if tt < 0:
            tdir = 0.0
        else:
            tdir = 1.0 if tt != me_team else -1.0
        is_att = 1.0 if tdir > 0.5 else 0.0
        is_def = 1.0 if tdir < -0.5 else 0.0
        spd = min(max(float(np.linalg.norm(bv)) / 4600.0, 0.0), 1.5)
        to_opp = np.array([0.0, 5120.0, 350.0], dtype=np.float32) - bp
        to_own = np.array([0.0, -5120.0, 350.0], dtype=np.float32) - bp
        v_opp = float(np.dot(bv, to_opp / max(float(np.linalg.norm(to_opp)), 1.0))) / 4600.0
        v_own = float(np.dot(bv, to_own / max(float(np.linalg.norm(to_own)), 1.0))) / 4600.0
        return np.array([tdir, is_att, is_def, spd, v_opp, v_own], dtype=np.float32)

    if mode == "snowday":
        spd_xy = math.hypot(float(bv[0]), float(bv[1]))
        hx, hy = (bv[0] / max(spd_xy, 1.0), bv[1] / max(spd_xy, 1.0)) if spd_xy > 10.0 else (0.0, 0.0)
        return np.array([
            hx, hy, min(max(spd_xy / 6000.0, 0.0), 1.5),
            min(max(float(bw[2]) / 6.0, -2.0), 2.0),
            min(max(math.hypot(float(bw[0]), float(bw[1])) / 6.0, 0.0), 2.0),
            min(max(float(bw[0]) / 6.0, -2.0), 2.0),
            min(max(float(bw[1]) / 6.0, -2.0), 2.0),
            min(max((float(bp[2]) - 31.05) / 500.0, 0.0), 4.0),
        ], dtype=np.float32)

    if mode == "dropshot":
        if state.tiles is None and state.ball_charge is None:
            return np.zeros(22, dtype=np.float32)
        pos = DROPSHOT_TILE_POSITIONS.numpy()
        mirror = np.abs(pos[:, None, :] + pos[None, :, :]).sum(-1).argmin(1)
        tiles = state.tiles[0].numpy().astype(np.float32)
        tv = tiles[mirror] if me_team == 1 else tiles
        ch = float(state.ball_charge[0].item())
        own_t, opp_t = tv[:70], tv[70:]
        own_p, opp_p = pos[:70], pos[70:]

        def zones(ts, ps):
            x = ps[:, 0]
            return [float((ts[x < -1152] * 0.5).mean()), float((ts[np.abs(x) <= 1152] * 0.5).mean()), float((ts[x > 1152] * 0.5).mean())]

        def hole(ts, ps):
            m = ts >= 1.5
            if not np.any(m):
                return 0.0, 0.0, 0.0, 0.0, 0.0
            dv = ps[m] - bp[:2]
            ds = np.linalg.norm(dv, axis=-1)
            k = int(np.argmin(ds))
            d = float(ds[k])
            return 1.0, float(dv[k, 0]) / max(d, 1.0), float(dv[k, 1]) / max(d, 1.0), min(max(d / 6000.0, 0.0), 1.5), float(d <= 443.40501)

        ho, ox, oy, od, oo = hole(opp_t, opp_p)
        hw, wx, wy, wd, ow = hole(own_t, own_p)
        return np.array([
            min(max(ch * 0.5, 0.0), 1.0), float(0.5 <= ch < 1.5), float(ch >= 1.5),
            float((opp_t * 0.5).mean()), float((opp_t >= 1.5).mean()),
            float((own_t * 0.5).mean()), float((own_t >= 1.5).mean()),
            *zones(opp_t, opp_p), *zones(own_t, own_p),
            ho, ox, oy, od * ho, hw, wx, wy, wd * hw, oo - ow,
        ], dtype=np.float32)

    if mode == "rumble":
        if state.powerup is None:
            out = np.zeros(24, dtype=np.float32); out[0] = 1.0; return out
        C = state.boost.shape[1]
        pwrs = state.powerup[0].numpy().astype(int)
        tmrs = np.clip(state.powerup_timer[0].numpy() / 10.0, 0.0, 1.0)
        acts = (state.powerup_active[0].numpy() > 0).astype(np.float32)
        teams_a = (state.team[0].numpy() > 0.5).astype(int)
        out = np.zeros(24, dtype=np.float32)
        out[pwrs[car_idx]] = 1.0
        out[12] = tmrs[car_idx]
        out[13] = float(pwrs[car_idx] > 0 and acts[car_idx] == 0.0)
        out[14] = acts[car_idx]
        out[15] = acts[car_idx] * tmrs[car_idx]
        out[16] = float(any(pwrs[j] == 8 and acts[j] > 0.5 for j in range(C)))
        out[17] = float(any(teams_a[j] == me_team and pwrs[j] == 1 and acts[j] > 0.5 for j in range(C)))
        out[18] = float(any(teams_a[j] != me_team and pwrs[j] == 1 and acts[j] > 0.5 for j in range(C)))
        mates = [j for j in range(C) if j != car_idx and teams_a[j] == me_team]
        opps = [j for j in range(C) if teams_a[j] != me_team]
        out[19] = float(np.mean([pwrs[j] > 0 for j in mates])) if mates else 0.0
        out[20] = float(np.mean([acts[j] for j in mates])) if mates else 0.0
        out[21] = float(np.mean([pwrs[j] > 0 for j in opps])) if opps else 0.0
        out[22] = float(np.mean([acts[j] for j in opps])) if opps else 0.0
        out[23] = float(np.max([acts[j] * tmrs[j] for j in opps])) if opps else 0.0
        return out

    return np.zeros(0, dtype=np.float32)


@pytest.mark.parametrize("mode", ["hoops", "heatseeker", "snowday", "dropshot", "rumble"])
def test_mode_obs_parity_and_safe_fallbacks(tmp_path, mode):
    torch.manual_seed(50 + len(mode))
    base_obs = DefaultObs(max_team_size=2, device="cpu")
    extra_dim = MODE_EXTRA_DIMS[mode]
    n_obs = base_obs.size() + extra_dim
    parser = RumbleAction(LookupTableAction("cpu"), device="cpu", factored=True) if mode == "rumble" else LookupTableAction("cpu")

    model = ActorCritic(n_obs, parser.n, (48, 32), shared_layers=1).eval()
    ck = tmp_path / f"{mode}.pt"
    torch.save({"net": model.state_dict(), "cfg": {"hidden": (48, 32), "shared_layers": 1, "mode": mode, "mode_obs": True}}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / f"bot_{mode}"), action_parser=parser)
    agent = _load_agent(folder, f"mode_{mode}")
    assert agent.mode == mode and agent.mode_extra_dim == extra_dim

    # Non-Soccar maps: verify set_field works with 20 pads (Hoops) or 0 pads (Dropshot) without crashing!
    if mode == "dropshot":
        agent.set_field(NS(boost_pads=[]))
    elif mode == "hoops":
        agent.set_field(NS(boost_pads=[NS(location=_xyz(p)) for p in PAD_POSITIONS[:20]]))
    else:
        agent.set_field(_standard_field())

    # 1) Standard RLBot v5 packet (NO private tiles/powerup/target_team attributes) -> NEVER crashes, all finite!
    state_raw, pkt_raw = _make_state_and_packet(seed=60, n_cars=4, frame=0)
    if mode == "dropshot":
        pkt_raw.boost_pads = []
    elif mode == "hoops":
        pkt_raw.boost_pads = pkt_raw.boost_pads[:20]

    for c in range(4):
        agent.start()
        obs_c = agent.observe(pkt_raw, c)
        assert obs_c.shape == (n_obs,) and np.isfinite(obs_c).all()
        logits_c = agent.policy(obs_c)
        ctl_c = agent.decode_action(logits_c)
        assert np.isfinite(logits_c).all() and np.isfinite(ctl_c).all()
        if mode == "dropshot":
            assert np.all(obs_c[-22:] == 0.0)
        elif mode == "rumble":
            assert obs_c[-24] == 1.0 and np.all(obs_c[-23:] == 0.0)

    # 2) Exact parity with PyTorch DefaultObs + reference ModeObs features for BOTH Blue (0) and Orange (2)
    extra_pkt = {}
    extra_cars = None
    state, pkt = _make_state_and_packet(seed=77, n_cars=4, frame=8, ball_vel=[300.0, 2600.0, 200.0])
    if mode == "heatseeker":
        state.target_team = torch.tensor([1], dtype=torch.int32)  # targeting Orange goal -> Blue attacks (+1), Orange defends (-1)
        pkt.target_team = 1
    elif mode == "dropshot":
        rng = np.random.default_rng(77)
        tiles = rng.integers(0, 3, size=(1, 140)).astype(np.uint8)
        state.tiles = torch.from_numpy(tiles)
        state.ball_charge = torch.tensor([2], dtype=torch.int32)
        pkt.tiles = tiles[0]
        pkt.ball_charge = 2
        agent.set_field(_standard_field())
    elif mode == "rumble":
        pwrs = [1, 8, 5, 0]
        tmrs = [4.0, 2.5, 8.0, 6.0]
        acts = [1, 1, 0, 0]
        state.powerup = torch.tensor([pwrs], dtype=torch.int32)
        state.powerup_timer = torch.tensor([tmrs], dtype=torch.float32)
        state.powerup_active = torch.tensor([acts], dtype=torch.uint8)
        for c in range(4):
            pkt.players[c].powerup = pwrs[c]
            pkt.players[c].powerup_timer = tmrs[c]
            pkt.players[c].powerup_active = acts[c]
    elif mode == "hoops":
        agent.set_field(_standard_field())

    prev = torch.zeros(1, 4, 8)
    base_all = base_obs(state, prev).numpy()
    for c in range(4):
        agent.start()
        got_obs = agent.observe(pkt, c)
        want_obs = np.concatenate((base_all[c], _ref_mode_features(mode, state, c)))
        assert np.abs(got_obs - want_obs).max() < 1e-4, f"{mode} car {c} obs max diff = {np.abs(got_obs - want_obs).max()}"
        with torch.no_grad():
            want_logits = model.logits_and_value(torch.from_numpy(want_obs[None]), critic=False)[0][0].numpy()
        got_logits = agent.policy(got_obs)
        assert np.abs(got_logits - want_logits).max() < 1e-4

    # 3) Heatseeker-specific target_team inference via latest_touch AND ball velocity fallback
    if mode == "heatseeker":
        # Latest touch by Blue (player 0) -> Blue attacking (+1), Orange defending (-1)
        _, pkt_hs = _make_state_and_packet(seed=88, n_cars=2, frame=16, ball_vel=[0.0, 2400.0, 100.0])
        pkt_hs.players[0].latest_touch = NS(game_seconds=12.5)
        pkt_hs.players[1].latest_touch = NS(game_seconds=10.0)
        agent.start()
        f_blue = agent.observe(pkt_hs, 0)[-6:]
        assert f_blue[0] == 1.0 and f_blue[1] == 1.0 and f_blue[2] == 0.0
        agent.start()
        f_orange = agent.observe(pkt_hs, 1)[-6:]
        assert f_orange[0] == -1.0 and f_orange[1] == 0.0 and f_orange[2] == 1.0

        # No latest_touch -> infer from ball velocity (+Y = toward Orange goal)
        pkt_hs.players[0].latest_touch = None
        pkt_hs.players[1].latest_touch = None
        agent.start()
        assert agent.observe(pkt_hs, 0)[-6] == 1.0
        agent.start()
        assert agent.observe(pkt_hs, 1)[-6] == -1.0


# ==============================================================================
# 8. Combined v3.1 stress test: GRU + FrameStack + ModeObs + RumbleAction(MultiDiscrete)
# ==============================================================================


def test_combined_gru_framestack_modeobs_rumble_multidiscrete(tmp_path):
    """All v3.1 features active simultaneously with < 1e-4 parity."""
    torch.manual_seed(99)

    class _MockModeObs:
        mode = "hoops"
        extra_dim = 18

        def __init__(self, base):
            self.base_obs = base

        def size(self):
            return self.base_obs.size() + self.extra_dim

    base = DefaultObs(max_team_size=2, device="cpu")
    mobs = _MockModeObs(base)
    fs = FrameStackObs(mobs, k=3)
    parser = RumbleAction(MultiDiscreteAction(device="cpu"), device="cpu", factored=True)
    model = GRUActorCritic(fs.size(), parser.n, encoder_hidden=(64,), gru_hidden=48, num_layers=2, activation="silu", norm="rmsnorm").eval()

    ck = tmp_path / "combo.pt"
    torch.save({"net": model.state_dict(), "cfg": {"activation": "silu", "norm": "rmsnorm"}}, ck)
    folder = export_rlbot(str(ck), str(tmp_path / "bot"), obs_builder=fs, action_parser=parser, tick_skip=8)
    agent = _load_agent(folder, "combo_agent")
    agent.set_field(_standard_field())

    assert agent.arch == "gru"
    assert agent.frame_stack == 3
    assert agent.mode == "hoops"
    assert agent.mode_extra_dim == 18
    assert agent.control_dim == 9

    h = model.init_hidden(1)
    agent.start()
    prev = torch.zeros(1, 2, 8)
    ref_fs = FrameStackObs(mobs, k=3)
    ref_fs.reset()

    with torch.no_grad():
        for step in range(5):
            state, pkt = _make_state_and_packet(seed=200 + step, n_cars=2, frame=step * 8, match_phase="Active")
            raw_frame = np.concatenate((base(state, prev)[0].numpy(), _ref_mode_features("hoops", state, 0)))
            want_obs = ref_fs.push(torch.from_numpy(raw_frame[None]))
            want_logits, _, h = model.forward_step(want_obs, hidden=h)
            want_act, _ = parser.sample(want_logits, deterministic=True)
            want_ctl = parser(want_act)[0].numpy()

            got_ctl = agent.act(pkt, 0)
            assert np.allclose(got_ctl, want_ctl, atol=1e-4)
            assert np.abs(agent.gru_hidden - h[:, 0, :].numpy()).max() < 1e-4
            prev[0, 0] = torch.from_numpy(want_ctl[:8])
