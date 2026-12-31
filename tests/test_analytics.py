"""Tests for Bot Skill Radar Analytics, Automatic Highlight Detection, and Checkpoint Diff."""
from __future__ import annotations

import copy
import json
import math

import pytest
import torch

from eclipse_rl.analytics import (
    SKILL_AXES,
    CheckpointDiff,
    HighlightClip,
    HighlightDetector,
    SkillAnalyzer,
    SkillRadarReport,
    compare_checkpoints,
    compute_policy_divergence,
)
from eclipse_rl.env import DefaultObs, Env, LookupTableAction
from eclipse_rl.ppo import ActorCritic
from eclipse_rl.sim import BALL_W, CAR_W, PADS_W, State


def _make_state(
    n_sims: int = 1,
    n_cars: int = 2,
    *,
    device: str = "cpu",
    ball_pos=(0.0, 0.0, 93.0),
    ball_vel=(0.0, 0.0, 0.0),
) -> State:
    """Build a synthetic batched State tensor on CPU or CUDA."""
    width = BALL_W + n_cars * CAR_W + PADS_W
    raw = torch.zeros(n_sims, width, dtype=torch.float32, device=device)
    st = State.from_tensor(raw, n_cars)
    st.ball_pos[:] = torch.tensor(ball_pos, dtype=torch.float32, device=device)
    st.ball_vel[:] = torch.tensor(ball_vel, dtype=torch.float32, device=device)
    half = n_cars // 2
    for c in range(n_cars):
        is_orange = c >= half
        st.team[:, c] = 1.0 if is_orange else 0.0
        st.car_pos[:, c, :] = torch.tensor(
            [0.0, 2000.0 if is_orange else -2000.0, 17.0], dtype=torch.float32, device=device
        )
        st.car_forward[:, c, :] = torch.tensor(
            [0.0, -1.0 if is_orange else 1.0, 0.0], dtype=torch.float32, device=device
        )
        st.car_up[:, c, :] = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=device)
        st.boost[:, c] = 50.0
        st.on_ground[:, c] = 1.0
        st.has_flip[:, c] = 1.0
    st.pads[:] = 1.0
    return st


def _assert_strict_json(payload: dict) -> dict:
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert isinstance(decoded, dict)
    return decoded


# --------------------------------------------------------------------------- SkillAnalyzer CPU tests
def test_skill_analyzer_empty_report():
    analyzer = SkillAnalyzer(tick_skip=8)
    rep = analyzer.report(team=0)
    assert isinstance(rep, SkillRadarReport)
    assert rep.sample_ticks == 0
    assert rep.goal_share == pytest.approx(0.5)
    assert rep.kickoff_win_rate == pytest.approx(0.5)
    assert rep.aerial_touch_rate == pytest.approx(0.0)
    assert rep.avg_shot_speed_kph == pytest.approx(0.0)
    assert rep.save_rate == pytest.approx(0.0)
    assert rep.boost_efficiency == pytest.approx(0.0)
    assert rep.demo_rate == pytest.approx(0.0)
    assert rep.supersonic_pct == pytest.approx(0.0)

    data = _assert_strict_json(rep.to_dict())
    assert set(data["raw"].keys()) == set(SKILL_AXES)
    assert set(data["radar_scores_0_100"].keys()) == set(SKILL_AXES)
    assert len(data["axes"]) == 8
    for v in data["radar_scores_0_100"].values():
        assert 0.0 <= v <= 100.0


def test_skill_analyzer_kickoff_win_rate():
    analyzer = SkillAnalyzer(tick_skip=8)

    # Kickoff 1: ball starts at center and Blue wins decisively (+600 uu within 2.5s)
    prev = _make_state(n_sims=2, n_cars=2, ball_pos=(0.0, 0.0, 93.0), ball_vel=(0.0, 0.0, 0.0))
    nxt = _make_state(n_sims=2, n_cars=2, ball_pos=(0.0, 600.0, 93.0), ball_vel=(0.0, 1200.0, 0.0))
    # Arena 1 goes Orange's way (-600 uu)
    nxt.ball_pos[1, 1] = -600.0
    nxt.ball_vel[1, 1] = -1200.0
    analyzer.update(prev, nxt)

    rep_b = analyzer.report(team=0)
    rep_o = analyzer.report(team=1)
    assert rep_b.summary["kickoffs"] == 2
    assert rep_b.kickoff_win_rate == pytest.approx(0.5)
    assert rep_o.kickoff_win_rate == pytest.approx(0.5)

    # Kickoff 2: both arenas reset to center and Blue wins both by t=2.5s with y=+180 uu
    analyzer.reset()
    cur = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 0.0, 93.0), ball_vel=(0.0, 0.0, 0.0))
    # 38 steps * (8/120) = 2.533s -> crosses 2.5s window with ball at y=+180
    for step in range(38):
        nxt_s = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 180.0 * (step + 1) / 38.0, 93.0), ball_vel=(0.0, 70.0, 0.0))
        analyzer.update(cur, nxt_s)
        cur = nxt_s
    rep_b2 = analyzer.report(team=0)
    rep_o2 = analyzer.report(team=1)
    assert rep_b2.summary["kickoffs"] == 1
    assert rep_b2.kickoff_win_rate == pytest.approx(1.0)
    assert rep_o2.kickoff_win_rate == pytest.approx(0.0)
    assert rep_b2.radar_scores_0_100["kickoff_win_rate"] == pytest.approx(100.0)


def test_skill_analyzer_aerial_touch_rate():
    analyzer = SkillAnalyzer(tick_skip=8)
    # 4 touches for Blue: 2 ground (z=93), 1 aerial by ball z=420, 1 aerial by car z=340
    z_cases = [
        (93.0, 17.0),
        (120.0, 50.0),
        (420.0, 200.0),
        (250.0, 340.0),
    ]
    for bz, cz in z_cases:
        prev = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 0.0, bz))
        nxt = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 0.0, bz))
        nxt.car_pos[0, 0, 2] = cz
        nxt.touched[0, 0] = 1.0
        analyzer.update(prev, nxt)

    rep = analyzer.report(team=0)
    assert rep.summary["touches"] == 4
    assert rep.summary["aerial_touches"] == 2
    assert rep.aerial_touch_rate == pytest.approx(0.5)
    assert rep.radar_scores_0_100["aerial_touch_rate"] == pytest.approx(50.0)


def test_skill_analyzer_avg_shot_speed_kph():
    analyzer = SkillAnalyzer(tick_skip=8)

    # Shot 1: Blue touches ball directly toward Orange net (+Y) at 2500 uu/s -> 90.0 kph
    p1 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 1000.0, 150.0))
    n1 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 1000.0, 150.0), ball_vel=(0.0, 2500.0, 0.0))
    n1.touched[0, 0] = 1.0
    analyzer.update(p1, n1)

    # Shot 2: Blue touches ball directly toward Orange net (+Y) at 3000 uu/s -> 108.0 kph
    p2 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 1500.0, 150.0))
    n2 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 1500.0, 150.0), ball_vel=(0.0, 3000.0, 0.0))
    n2.touched[0, 0] = 1.0
    analyzer.update(p2, n2)

    # Non-shot: Blue touches ball backward toward own net (-Y) -> must NOT affect avg_shot_speed_kph
    p3 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 1000.0, 150.0))
    n3 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 1000.0, 150.0), ball_vel=(0.0, -500.0, 0.0))
    n3.touched[0, 0] = 1.0
    analyzer.update(p3, n3)

    rep = analyzer.report(team=0)
    assert rep.summary["shots"] == 2
    assert rep.avg_shot_speed_kph == pytest.approx(99.0, abs=0.2)
    assert rep.radar_scores_0_100["avg_shot_speed_kph"] == pytest.approx(99.0 / 120.0 * 100.0, abs=0.3)


def test_skill_analyzer_save_rate():
    analyzer = SkillAnalyzer(tick_skip=8)

    # Threat 1: dangerous shot toward Blue goal (-5120) -> Blue clears it away -> SAVE
    p1 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, -3500.0, 180.0), ball_vel=(0.0, -2200.0, 0.0))
    n1 = _make_state(n_sims=1, n_cars=2, ball_pos=(100.0, -3600.0, 220.0), ball_vel=(1400.0, 1100.0, 200.0))
    n1.touched[0, 0] = 1.0
    analyzer.update(p1, n1)

    rep1 = analyzer.report(team=0)
    assert rep1.summary["saves"] == 1
    assert rep1.summary["dangerous_shots"] == 1
    assert rep1.save_rate == pytest.approx(1.0)

    # Threat 2: dangerous shot toward Blue goal -> goes in (goal=2, Orange scores) -> missed save
    p2 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, -4700.0, 150.0), ball_vel=(0.0, -2400.0, 0.0))
    n2 = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, -5200.0, 150.0), ball_vel=(0.0, -2400.0, 0.0))
    analyzer.update(p2, n2, goal=torch.tensor([2], dtype=torch.int32))

    rep2 = analyzer.report(team=0)
    assert rep2.summary["saves"] == 1
    assert rep2.summary["dangerous_shots"] == 2
    assert rep2.save_rate == pytest.approx(0.5)
    assert rep2.radar_scores_0_100["save_rate"] == pytest.approx(50.0)


def test_skill_analyzer_boost_efficiency_and_supersonic():
    analyzer = SkillAnalyzer(tick_skip=8)

    # Step 1: Blue boosts productively (speed=1200 < 2200); Orange wastes boost while supersonic (speed=2260)
    p1 = _make_state(n_sims=1, n_cars=2)
    n1 = _make_state(n_sims=1, n_cars=2)
    p1.car_vel[0, 0, 1] = 1200.0
    n1.car_vel[0, 0, 1] = 1500.0
    p1.boost[0, 0] = 60.0
    n1.boost[0, 0] = 50.0  # used 10 productively

    p1.car_vel[0, 1, 1] = -2260.0
    p1.supersonic[0, 1] = 1.0
    n1.car_vel[0, 1, 1] = -2280.0
    n1.supersonic[0, 1] = 1.0
    p1.boost[0, 1] = 60.0
    n1.boost[0, 1] = 50.0  # wasted 10 while supersonic

    ctl = torch.zeros(1, 2, 8, dtype=torch.float32)
    ctl[0, 0, 6] = 1.0
    ctl[0, 1, 6] = 1.0
    analyzer.update(p1, n1, actions=ctl)

    rep_b = analyzer.report(team=0)
    rep_o = analyzer.report(team=1)
    assert rep_b.boost_efficiency == pytest.approx(1.0)
    assert rep_o.boost_efficiency == pytest.approx(0.0)
    assert rep_b.supersonic_pct == pytest.approx(0.0)
    assert rep_o.supersonic_pct == pytest.approx(100.0)

    # Step 2 (without actions arg): Blue wastes 10 while supersonic -> Blue becomes 50% efficient & 50% supersonic
    p2 = _make_state(n_sims=1, n_cars=2)
    n2 = _make_state(n_sims=1, n_cars=2)
    p2.car_vel[0, 0, 1] = 2250.0
    p2.supersonic[0, 0] = 1.0
    n2.car_vel[0, 0, 1] = 2250.0
    n2.supersonic[0, 0] = 1.0
    p2.boost[0, 0] = 50.0
    n2.boost[0, 0] = 40.0  # wasted 10
    analyzer.update(p2, n2)

    rep_b2 = analyzer.report(team=0)
    assert rep_b2.boost_efficiency == pytest.approx(0.5)
    assert rep_b2.supersonic_pct == pytest.approx(50.0)


def test_skill_analyzer_demo_rate_and_goal_share():
    # Use tick_skip=120 -> 1.0 second per step so match_seconds math is exact
    analyzer = SkillAnalyzer(tick_skip=120)

    # 30 steps = 30s = 0.1 of a 5-min match -> 1 demo = 10.0 demos per 5-min match
    for step in range(30):
        p = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 2000.0, 93.0))
        n = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 2000.0, 93.0))
        g = torch.tensor([0], dtype=torch.int32)
        if step == 5:
            # Orange car gets demoed -> credited to Blue
            n.is_demoed[0, 1] = 1.0
        if step in (10, 15, 20):
            g[0] = 1  # Blue scores 3
        if step == 25:
            # Test automatic goal inference when goal=None (ball crosses -5120 -> Orange scores 1)
            p.ball_pos[0, 1] = -5050.0
            n.ball_pos[0, 1] = -5200.0
            analyzer.update(p, n)
            continue
        analyzer.update(p, n, goal=g)

    rep_b = analyzer.report(team=0)
    rep_o = analyzer.report(team=1)
    assert rep_b.summary["demos"] == 1
    assert rep_o.summary["demos"] == 0
    assert rep_b.demo_rate == pytest.approx(10.0, rel=1e-4)
    assert rep_o.demo_rate == pytest.approx(0.0)
    assert rep_b.summary["goals_for"] == 3
    assert rep_b.summary["goals_against"] == 1
    assert rep_b.goal_share == pytest.approx(0.75)
    assert rep_o.goal_share == pytest.approx(0.25)

    data = _assert_strict_json(rep_b.to_dict())
    assert data["sample_ticks"] == 30 * 120


# --------------------------------------------------------------------------- HighlightDetector CPU tests
def test_highlight_detector_ranking_and_viewer3d_schema():
    detector = HighlightDetector(
        tick_skip=8,
        window_pre_steps=4,
        window_post_steps=4,
        max_buffer_steps=200,
        top_arenas=1,
        mode="soccar",
    )

    for step in range(80):
        p = _make_state(n_sims=2, n_cars=2, ball_pos=(0.0, 0.0, 93.0))
        n = _make_state(n_sims=2, n_cars=2, ball_pos=(0.0, 100.0, 93.0))
        g = torch.tensor([0, 0], dtype=torch.int32)

        if step == 12:
            # Event 1: Demo (40 pts)
            n.is_demoed[0, 1] = 1.0
        elif step == 32:
            # Event 2: High aerial touch at z=650 uu (~61 pts)
            n.ball_pos[0, 2] = 650.0
            n.car_pos[0, 0, 2] = 620.0
            n.touched[0, 0] = 1.0
        elif step == 58:
            # Event 3: Aerial 110 kph goal (~100 + 27.5 + 55 + 62 = 240+ pts) -> MUST rank #1!
            n.ball_pos[0, :] = torch.tensor([0.0, 5200.0, 480.0])
            n.ball_vel[0, :] = torch.tensor([0.0, 3100.0, 0.0])  # 111.6 kph
            n.car_pos[0, 0, 2] = 460.0
            n.touched[0, 0] = 1.0
            g[0] = 1

        detector.update(p, n, goal=g)

    clips = detector.top_highlights(k=3)
    assert len(clips) == 3
    assert all(isinstance(c, HighlightClip) for c in clips)

    # Top clip is the goal/aerial play
    assert clips[0].kind == "goal"
    assert clips[0].score > clips[1].score > clips[2].score
    assert clips[1].kind == "aerial_touch"
    assert clips[2].kind == "demo"

    # Non-overlapping windows verified
    for i in range(len(clips)):
        assert clips[i].start_tick <= clips[i].peak_tick <= clips[i].end_tick
        assert len(clips[i].frames) >= 1
        for j in range(i + 1, len(clips)):
            assert clips[i].end_tick < clips[j].start_tick or clips[j].end_tick < clips[i].start_tick

    # Verify viewer3d.js ArenaFrame compatibility and strict JSON serialization
    payload = _assert_strict_json(detector.to_dict(k=3))
    assert payload["count"] == 3
    frame0 = payload["highlights"][0]["frames"][0]
    for key in ("t", "mode", "score", "ball_pos", "ball_vel", "ball", "cars", "pads"):
        assert key in frame0
    assert len(frame0["ball"]["pos"]) == 3
    assert len(frame0["ball"]["vel"]) == 3
    assert len(frame0["cars"]) == 2
    assert len(frame0["pads"]) == 34
    for car in frame0["cars"]:
        for ckey in ("id", "team", "pos", "vel", "fwd", "up", "boost", "on_ground", "supersonic", "demoed"):
            assert ckey in car


def test_highlight_detector_non_overlapping_suppression():
    detector = HighlightDetector(tick_skip=8, window_pre_steps=5, window_post_steps=5)
    for step in range(25):
        p = _make_state(n_sims=1, n_cars=2)
        n = _make_state(n_sims=1, n_cars=2)
        g = torch.tensor([0], dtype=torch.int32)
        if step == 10:
            n.is_demoed[0, 1] = 1.0  # demo at step 10
        if step == 12:
            g[0] = 1  # goal 2 steps later (overlaps step 10's window!)
        detector.update(p, n, goal=g)

    clips = detector.top_highlights(k=5)
    assert len(clips) == 1
    assert clips[0].kind == "goal"
    assert "demo" in clips[0].events and "goal" in clips[0].events


def test_highlight_detector_save_and_high_speed_shot():
    detector = HighlightDetector(tick_skip=8, window_pre_steps=3, window_post_steps=3)
    for step in range(50):
        p = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 0.0, 93.0))
        n = _make_state(n_sims=1, n_cars=2, ball_pos=(0.0, 0.0, 93.0))
        if step == 10:
            # High-speed shot > 90 kph (2800 uu/s = 100.8 kph) toward Orange goal (+Y)
            n.ball_pos[0, :] = torch.tensor([0.0, 1500.0, 150.0])
            n.ball_vel[0, :] = torch.tensor([0.0, 2800.0, 0.0])
            n.touched[0, 0] = 1.0
        elif step == 35:
            # Save: incoming dangerous shot toward Blue goal (-5120) cleared by Blue
            p.ball_pos[0, :] = torch.tensor([0.0, -3500.0, 160.0])
            p.ball_vel[0, :] = torch.tensor([0.0, -2200.0, 0.0])
            n.ball_pos[0, :] = torch.tensor([200.0, -3600.0, 200.0])
            n.ball_vel[0, :] = torch.tensor([1500.0, 1200.0, 150.0])
            n.touched[0, 0] = 1.0
        detector.update(p, n)

    clips = detector.top_highlights(k=2)
    assert len(clips) == 2
    kinds = {c.kind for c in clips}
    assert kinds == {"save", "high_speed_shot"}
    assert clips[0].kind == "save"  # 65 pts > ~56.5 pts for 100.8 kph shot


# --------------------------------------------------------------------------- CheckpointDiff CPU tests
def test_compare_checkpoints_cpu_identical_and_perturbed(tmp_path):
    torch.manual_seed(123)
    obs_size = DefaultObs(max_team_size=3, device="cpu").size()
    n_actions = LookupTableAction(device="cpu").n

    net_a = ActorCritic(obs_size, n_actions, hidden=(64, 64))
    net_b = copy.deepcopy(net_a)
    net_c = copy.deepcopy(net_a)
    with torch.no_grad():
        for p in net_c.policy.parameters():
            p.add_(0.25 * torch.randn_like(p))

    path_a = tmp_path / "ckpt_a.pt"
    path_b = tmp_path / "ckpt_b.pt"
    path_c = tmp_path / "ckpt_c.pt"
    cfg_dict = {"hidden": (64, 64), "shared_layers": 0, "activation": "relu", "norm": "none"}
    torch.save({"net": net_a.state_dict(), "cfg": cfg_dict, "steps": 1000}, path_a)
    torch.save({"net": net_b.state_dict(), "cfg": cfg_dict, "steps": 1000}, path_b)
    torch.save({"net": net_c.state_dict(), "cfg": cfg_dict, "steps": 2000}, path_c)

    obs_batch = torch.randn(256, obs_size)

    # Identical checkpoints -> 0.0 KL and 100% agreement
    diff_same = compare_checkpoints(path_a, path_b, obs_batch=obs_batch, device="cpu")
    assert isinstance(diff_same, CheckpointDiff)
    assert diff_same.mean_policy_kl == pytest.approx(0.0, abs=1e-7)
    assert diff_same.action_agreement_pct == pytest.approx(100.0)
    assert diff_same.goal_share_a == pytest.approx(0.5)
    assert diff_same.kl_samples == 256
    same_json = _assert_strict_json(diff_same.to_dict())
    assert same_json["name_a"] == "ckpt_a.pt"
    assert same_json["name_b"] == "ckpt_b.pt"
    assert set(same_json["deltas"].keys()) == set(SKILL_AXES)

    # Perturbed checkpoint -> strictly positive KL and < 100% agreement
    diff_pert = compare_checkpoints(path_a, path_c, obs_batch=obs_batch, device="cpu")
    assert diff_pert.mean_policy_kl > 1e-4
    assert diff_pert.action_agreement_pct < 100.0
    pert_json = _assert_strict_json(diff_pert.to_dict())
    assert pert_json["mean_policy_kl"] > 0.0

    # Auto-generated deterministic obs_batch when omitted
    d1 = compare_checkpoints(net_a, net_c, seed=7, n_obs_samples=128, device="cpu")
    d2 = compare_checkpoints(net_a, net_c, seed=7, n_obs_samples=128, device="cpu")
    assert d1.mean_policy_kl == pytest.approx(d2.mean_policy_kl, abs=1e-7)
    assert d1.action_agreement_pct == pytest.approx(d2.action_agreement_pct, abs=1e-7)

    agree, kl = compute_policy_divergence(net_a, net_b, obs_batch)
    assert agree == pytest.approx(100.0)
    assert kl == pytest.approx(0.0, abs=1e-7)


# --------------------------------------------------------------------------- GPU Sim integration test
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for live Env analytics test")
def test_analytics_live_gpu_env(meshes):
    torch.manual_seed(0)
    env = Env(meshes, n_sims=8, team_size=1, tick_skip=8, seed=42, device="cuda")
    try:
        net_a = ActorCritic(env.obs_size, env.actions.n, hidden=(64, 64)).cuda().eval()
        net_b = copy.deepcopy(net_a)
        net_c = copy.deepcopy(net_a)
        with torch.no_grad():
            for p in net_c.policy.parameters():
                p.add_(0.5 * torch.randn_like(p))

        # 1. Identical policies on deterministic GPU arenas -> 0.0 KL, 100% agreement, zero NaNs
        diff_same = compare_checkpoints(
            net_a,
            net_b,
            env=env,
            seconds=3.5,
            seed=42,
            deterministic=True,
            record_highlights=True,
            top_highlights=3,
        )
        assert diff_same.mean_policy_kl == pytest.approx(0.0, abs=1e-6)
        assert diff_same.action_agreement_pct == pytest.approx(100.0)
        assert diff_same.kl_samples > 0
        assert diff_same.radar_a.sample_ticks > 0
        assert diff_same.radar_b.sample_ticks > 0
        same_json = _assert_strict_json(diff_same.to_dict())
        for ax in SKILL_AXES:
            assert math.isfinite(same_json["radar_a"]["raw"][ax])
            assert math.isfinite(same_json["radar_b"]["raw"][ax])
            assert 0.0 <= same_json["radar_a"]["radar_scores_0_100"][ax] <= 100.0
            assert 0.0 <= same_json["radar_b"]["radar_scores_0_100"][ax] <= 100.0

        # 2. Perturbed policies on GPU arenas -> >0 KL, valid SkillRadar + HighlightDetector
        diff_pert = compare_checkpoints(
            net_a,
            net_c,
            env=env,
            seconds=3.5,
            seed=42,
            deterministic=True,
            record_highlights=True,
            top_highlights=3,
        )
        assert diff_pert.mean_policy_kl > 0.0
        assert diff_pert.action_agreement_pct < 100.0
        _assert_strict_json(diff_pert.to_dict())

        # 3. Direct SkillAnalyzer + HighlightDetector on live GPU rollout
        analyzer = SkillAnalyzer(tick_skip=env.sim.tick_skip)
        detector = HighlightDetector(tick_skip=env.sim.tick_skip, top_arenas=2)
        obs = env.reset()
        prev = State.from_tensor(env.sim.state.clone(), env.n_cars)
        for step_i in range(45):
            act, _ = net_a.act(obs, deterministic=True)
            ctl = env.actions(act).view(env.n_sims, env.n_cars, -1)
            obs, _, term, trunc, goal = env.step(act)
            done = (term | trunc).view(env.n_sims, env.n_cars)[:, 0]
            final_s = env.sim.final_view()
            analyzer.update(prev, final_s, actions=ctl, goal=goal, done=done)
            detector.update(prev, final_s, goal=goal, step_idx=step_i)
            prev = State.from_tensor(env.sim.state.clone(), env.n_cars)

        rep0 = analyzer.report(team=0)
        rep1 = analyzer.report(team=1)
        assert rep0.sample_ticks == 45 * env.sim.tick_skip
        assert rep1.sample_ticks == 45 * env.sim.tick_skip
        _assert_strict_json(rep0.to_dict())
        _assert_strict_json(rep1.to_dict())
        _assert_strict_json(detector.to_dict(k=3))

        # 4. Deterministic seed repeatability via mesh_dir=
        d_run1 = compare_checkpoints(net_a, net_c, mesh_dir=meshes, n_sims=4, seconds=1.5, seed=99)
        d_run2 = compare_checkpoints(net_a, net_c, mesh_dir=meshes, n_sims=4, seconds=1.5, seed=99)
        assert d_run1.goals_a == d_run2.goals_a
        assert d_run1.goals_b == d_run2.goals_b
        assert d_run1.mean_policy_kl == pytest.approx(d_run2.mean_policy_kl, abs=1e-6)
        assert d_run1.radar_a.raw == d_run2.radar_a.raw
    finally:
        env.sim.close()
