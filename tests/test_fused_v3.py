"""Tests for EclipseRL v3.0 fused CUDA kernels (esim_ext_obs & esim_configurable_reward).

Covers:
  - FusedExtObs numerical parity (<1e-5) vs ExtObs across 1v1, 2v2, 3v3, asymmetric teams
  - FP32 and BF16 outputs, CPU fallback, missing-DLL fallback, non-contiguous StateExt fallback
  - ConfigurableReward numerical parity (<1e-5) across all 14 terms, team_spirit, zero_sum
  - Parity with DefaultReward, block_sums determinism, State & StateExt compatibility
  - Zero-NaN stress tests (degenerate positions, respawns, 1v0/0v1, adversarial NaN/Inf inputs)
  - CUDA graph capture compatibility & live Sim integration (when ECLIPSE_MESHES is set)
"""
from __future__ import annotations

import math

import pytest
import torch

import eclipse_rl.fused_v3 as fused_v3
from eclipse_rl.env import DefaultReward, Env, ExtObs, LookupTableAction
from eclipse_rl.fused_v3 import (
    ConfigurableReward,
    FusedExtObs,
    REWARD_TERM_NAMES,
    RewardWeights,
    has_v3_kernels,
)
from eclipse_rl.sim import BALL_W, CAR_EXT_W, CAR_W, PADS_W, Sim, State, StateExt

CUDA_OK = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not CUDA_OK, reason="CUDA device required")


def _make_random_ext_state(n_sims: int, n_cars: int, n_blue: int, device: str | torch.device, seed: int = 0) -> torch.Tensor:
    """Create a realistic random StateExt raw tensor [n_sims, 9 + n_cars*42 + 34]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    w = BALL_W + n_cars * CAR_EXT_W + PADS_W
    s = torch.zeros((n_sims, w), dtype=torch.float32)

    # Ball pos, vel, ang
    s[:, 0] = (torch.rand(n_sims, generator=g) * 2 - 1) * 4000.0
    s[:, 1] = (torch.rand(n_sims, generator=g) * 2 - 1) * 5100.0
    s[:, 2] = torch.rand(n_sims, generator=g) * 1950.0 + 93.0
    s[:, 3:6] = (torch.rand((n_sims, 3), generator=g) * 2 - 1) * 3500.0
    s[:, 6:9] = (torch.rand((n_sims, 3), generator=g) * 2 - 1) * 6.0

    cars = s[:, BALL_W:BALL_W + n_cars * CAR_EXT_W].view(n_sims, n_cars, CAR_EXT_W)
    cars[..., 0] = (torch.rand((n_sims, n_cars), generator=g) * 2 - 1) * 4000.0
    cars[..., 1] = (torch.rand((n_sims, n_cars), generator=g) * 2 - 1) * 5000.0
    cars[..., 2] = torch.rand((n_sims, n_cars), generator=g) * 1800.0 + 17.0
    cars[..., 3:6] = (torch.rand((n_sims, n_cars, 3), generator=g) * 2 - 1) * 2300.0
    cars[..., 6:9] = (torch.rand((n_sims, n_cars, 3), generator=g) * 2 - 1) * 5.5
    fwd = torch.randn((n_sims, n_cars, 3), generator=g)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    up = torch.randn((n_sims, n_cars, 3), generator=g)
    up = up / up.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cars[..., 9:12] = fwd
    cars[..., 12:15] = up
    cars[..., 15] = torch.rand((n_sims, n_cars), generator=g) * 100.0
    cars[..., 16] = (torch.rand((n_sims, n_cars), generator=g) > 0.35).float()   # on_ground
    cars[..., 17] = (torch.rand((n_sims, n_cars), generator=g) > 0.4).float()    # has_flip
    cars[..., 18] = (torch.rand((n_sims, n_cars), generator=g) > 0.9).float()    # is_demoed
    for c in range(n_cars):
        cars[:, c, 19] = 0.0 if c < n_blue else 1.0                              # team
    cars[..., 20] = (torch.rand((n_sims, n_cars), generator=g) > 0.8).float()    # touched
    cars[..., 21] = (torch.rand((n_sims, n_cars), generator=g) > 0.7).float()    # supersonic

    # Extended fields (distinct patterns so is_jumping vs is_flipping swaps are immediately caught!)
    cars[..., 22] = (torch.rand((n_sims, n_cars), generator=g) > 0.5).float()    # has_jumped
    cars[..., 23] = (torch.rand((n_sims, n_cars), generator=g) > 0.7).float()    # has_double_jumped
    cars[..., 24] = (torch.rand((n_sims, n_cars), generator=g) > 0.6).float()    # has_flipped
    cars[..., 25] = (torch.rand((n_sims, n_cars), generator=g) > 0.85).float()   # is_flipping
    cars[..., 26] = (torch.rand((n_sims, n_cars), generator=g) > 0.25).float()   # is_jumping
    cars[..., 27] = torch.rand((n_sims, n_cars), generator=g) * 1.5              # air_time_since_jump
    cars[..., 28] = torch.rand((n_sims, n_cars), generator=g) * 0.2              # jump_time
    cars[..., 29] = torch.rand((n_sims, n_cars), generator=g) * 0.65             # flip_time
    cars[..., 30] = torch.rand((n_sims, n_cars), generator=g)                    # handbrake_val

    # Pad cooldowns including edge values (<0, 0, mid, 10, >10)
    pads = torch.rand((n_sims, PADS_W), generator=g) * 12.0 - 1.0
    s[:, BALL_W + n_cars * CAR_EXT_W:] = pads
    return s.to(device=device)


def _make_random_std_state(n_sims: int, n_cars: int, n_blue: int, device: str | torch.device, seed: int = 0) -> torch.Tensor:
    """Create a realistic random standard State raw tensor [n_sims, 9 + n_cars*22 + 34]."""
    ext = _make_random_ext_state(n_sims, n_cars, n_blue, device="cpu", seed=seed)
    w_std = BALL_W + n_cars * CAR_W + PADS_W
    s = torch.zeros((n_sims, w_std), dtype=torch.float32)
    s[:, :BALL_W] = ext[:, :BALL_W]
    ext_cars = ext[:, BALL_W:BALL_W + n_cars * CAR_EXT_W].view(n_sims, n_cars, CAR_EXT_W)
    std_cars = s[:, BALL_W:BALL_W + n_cars * CAR_W].view(n_sims, n_cars, CAR_W)
    std_cars.copy_(ext_cars[..., :CAR_W])
    s[:, BALL_W + n_cars * CAR_W:] = (ext[:, BALL_W + n_cars * CAR_EXT_W:] <= 0.0).float()
    return s.to(device=device)


def _make_prev_action(n_sims: int, n_cars: int, device: str | torch.device, seed: int = 10) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.rand((n_sims, n_cars, 8), generator=g) * 2 - 1).to(device=device)


# ---------------------------------------------------------------- availability & fallback
@requires_cuda
def test_has_v3_kernels_loaded():
    assert has_v3_kernels(), "eclipse_sim.dll should export v3 kernels after build.ps1"


def test_missing_dll_fallback(monkeypatch):
    monkeypatch.setattr(fused_v3, "_try_get_lib", lambda: None)
    monkeypatch.setattr(fused_v3, "_bound_lib_id", None)
    assert not has_v3_kernels()

    dev = "cuda" if CUDA_OK else "cpu"
    raw_ext = _make_random_ext_state(32, 4, 2, device=dev, seed=1)
    pa = _make_prev_action(32, 4, device=dev, seed=2)
    ref = ExtObs(max_team_size=3, device=dev)(StateExt.from_tensor(raw_ext, 4), pa, n_blue=2)
    got = FusedExtObs(max_team_size=3, device=dev)(StateExt.from_tensor(raw_ext, 4), pa, n_blue=2)
    assert torch.allclose(got, ref, atol=1e-6, rtol=0.0)

    cur = _make_random_std_state(32, 4, 2, device=dev, seed=3)
    prev = _make_random_std_state(32, 4, 2, device=dev, seed=4)
    goal = torch.randint(0, 3, (32,), dtype=torch.int32, device=dev)
    w = RewardWeights(goal=10.0, concede=-10.0, touch=1.0, hard_touch=2.0, air_touch=0.5,
                      ball_to_goal=0.5, to_ball=0.2, face_ball=0.1, air=0.05,
                      boost_pickup=0.3, boost_held=0.02, bump=1.0, demo=3.0, demoed=-3.0,
                      team_spirit=0.5, zero_sum=1.0)
    rew = ConfigurableReward(w)
    r_got = rew(cur, prev, goal, n_blue=2)
    r_ref = rew.reference(cur, prev, goal, n_blue=2)
    assert torch.allclose(r_got, r_ref, atol=1e-6, rtol=0.0)


# ---------------------------------------------------------------- FusedExtObs parity tests
@requires_cuda
@pytest.mark.parametrize("n_blue,n_orange", [
    (1, 1),   # 1v1
    (2, 2),   # 2v2
    (3, 3),   # 3v3
    (1, 2),   # asymmetric
    (2, 1),   # asymmetric
    (1, 3),   # asymmetric
    (2, 3),   # asymmetric
    (3, 1),   # asymmetric
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_ext_obs_parity(n_blue, n_orange, dtype):
    assert has_v3_kernels()
    n_sims = 128
    n_cars = n_blue + n_orange
    raw_ext = _make_random_ext_state(n_sims, n_cars, n_blue, device="cuda", seed=100 + n_blue * 10 + n_orange)
    pa = _make_prev_action(n_sims, n_cars, device="cuda", seed=200 + n_cars)
    s_ext = StateExt.from_tensor(raw_ext, n_cars)

    ref_builder = ExtObs(max_team_size=3, device="cuda")
    fused_builder = FusedExtObs(max_team_size=3, device="cuda", dtype=dtype)

    ref_fp32 = ref_builder(s_ext, pa, n_blue=n_blue)
    got_view = fused_builder(s_ext, pa, n_blue=n_blue)
    got_raw = fused_builder(raw_ext, pa, n_blue=n_blue)

    assert got_view.dtype == dtype and got_raw.dtype == dtype
    assert got_view.shape == (n_sims * n_cars, ref_builder.size())
    assert torch.equal(got_view, got_raw)
    assert torch.isfinite(got_view).all()

    if dtype == torch.float32:
        max_err = (got_view - ref_fp32).abs().max().item()
        assert max_err < 1e-5, f"ExtObs FP32 max_err={max_err} for {n_blue}v{n_orange}"
    else:
        ref_bf16 = ref_fp32.to(torch.bfloat16)
        # Allow at most 1 BF16 ULP difference due to FP32 multiply rounding before BF16 cast
        diff = (got_view.float() - ref_bf16.float()).abs()
        tol = ref_bf16.float().abs() * 1e-2 + 1e-5
        assert (diff <= tol).all(), f"ExtObs BF16 mismatch max_diff={diff.max().item()} for {n_blue}v{n_orange}"

    # Verify unused_inputs are strictly zero
    unused = fused_builder.unused_inputs(n_cars, n_blue)
    if unused:
        assert (got_view[:, unused] == 0.0).all()


@requires_cuda
def test_fused_ext_obs_mutated_field_falls_back_safely():
    """If a user replaces a single field on StateExt, FusedExtObs must not read stale raw memory."""
    raw_ext = _make_random_ext_state(16, 4, 2, device="cuda", seed=77)
    pa = _make_prev_action(16, 4, device="cuda", seed=78)
    s_ext = StateExt.from_tensor(raw_ext, 4)
    s_ext.boost = torch.full_like(s_ext.boost, 50.0)  # replaced tensor, no longer in raw buffer

    ref = ExtObs(max_team_size=3, device="cuda")(s_ext, pa, n_blue=2)
    got = FusedExtObs(max_team_size=3, device="cuda")(s_ext, pa, n_blue=2)
    assert torch.allclose(got, ref, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_ext_obs_cpu_fallback(dtype):
    raw_ext = _make_random_ext_state(24, 3, 1, device="cpu", seed=33)
    pa = _make_prev_action(24, 3, device="cpu", seed=34)
    s_ext = StateExt.from_tensor(raw_ext, 3)

    ref = ExtObs(max_team_size=3, device="cpu")(s_ext, pa, n_blue=1).to(dtype)
    got = FusedExtObs(max_team_size=3, device="cpu", dtype=dtype)(s_ext, pa, n_blue=1)
    assert got.device.type == "cpu" and got.dtype == dtype
    assert torch.equal(got, ref)


@requires_cuda
def test_fused_ext_obs_cuda_graph_capture():
    n_sims, n_cars, n_blue = 256, 4, 2
    raw_ext = _make_random_ext_state(n_sims, n_cars, n_blue, device="cuda", seed=41)
    pa = _make_prev_action(n_sims, n_cars, device="cuda", seed=42)
    s_ext = StateExt.from_tensor(raw_ext, n_cars)
    obs_fn = FusedExtObs(max_team_size=3, device="cuda", dtype=torch.bfloat16)
    out = torch.empty((n_sims * n_cars, obs_fn.size()), dtype=torch.bfloat16, device="cuda")

    # Warmup
    obs_fn(s_ext, pa, n_blue=n_blue, out=out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        obs_fn(s_ext, pa, n_blue=n_blue, out=out)

    # Mutate input in-place and replay graph
    new_ext = _make_random_ext_state(n_sims, n_cars, n_blue, device="cuda", seed=99)
    raw_ext.copy_(new_ext)
    g.replay()
    torch.cuda.synchronize()

    ref = ExtObs(max_team_size=3, device="cuda")(StateExt.from_tensor(new_ext, n_cars), pa, n_blue=n_blue).to(torch.bfloat16)
    diff = (out.float() - ref.float()).abs()
    assert (diff <= ref.float().abs() * 1e-2 + 1e-5).all()


# ---------------------------------------------------------------- ConfigurableReward parity tests
@requires_cuda
def test_configurable_reward_matches_default_reward():
    """With matching weights, ConfigurableReward matches DefaultReward to <1e-5."""
    for n_blue, n_orange in [(1, 1), (2, 2), (3, 3), (1, 3), (2, 3)]:
        n_sims, n_cars = 128, n_blue + n_orange
        cur = _make_random_std_state(n_sims, n_cars, n_blue, device="cuda", seed=500 + n_cars)
        goal = torch.randint(0, 3, (n_sims,), dtype=torch.int32, device="cuda")
        s_cur = State.from_tensor(cur, n_cars)

        dr = DefaultReward(w_goal=10.0, w_touch=1.2, w_vel_to_ball=0.25, w_ball_to_goal=0.6, w_face_ball=0.15)
        dr._n_blue = n_blue
        ref = dr(s_cur, goal)

        cr = ConfigurableReward(
            goal=10.0, concede=-10.0, touch=1.2, to_ball=0.25, ball_to_goal=0.6, face_ball=0.15,
            n_blue=n_blue,
        )
        got = cr(s_cur, None, goal)
        max_err = (got - ref).abs().max().item()
        assert max_err < 1e-5, f"DefaultReward parity max_err={max_err} for {n_blue}v{n_orange}"


@requires_cuda
@pytest.mark.parametrize("term_name", REWARD_TERM_NAMES)
def test_configurable_reward_each_term_isolated(term_name):
    """Test every single one of the 14 reward terms in isolation with triggered events."""
    n_sims, n_cars, n_blue = 64, 4, 2
    prev = _make_random_std_state(n_sims, n_cars, n_blue, device="cuda", seed=601)
    cur = _make_random_std_state(n_sims, n_cars, n_blue, device="cuda", seed=602)
    goal = torch.randint(0, 3, (n_sims,), dtype=torch.int32, device="cuda")

    # Guarantee bump and demo events occur in several sims
    p_cars = prev[:, BALL_W:BALL_W + n_cars * CAR_W].view(n_sims, n_cars, CAR_W)
    c_cars = cur[:, BALL_W:BALL_W + n_cars * CAR_W].view(n_sims, n_cars, CAR_W)
    # Sims 0..7: blue car 0 bumps orange car 2 (close + velocity impulse away from car 0)
    p_cars[:8, 0, 0:3] = torch.tensor([0.0, 0.0, 17.0], device="cuda")
    p_cars[:8, 2, 0:3] = torch.tensor([150.0, 0.0, 17.0], device="cuda")
    c_cars[:8, 0, 0:3] = torch.tensor([100.0, 0.0, 17.0], device="cuda")
    c_cars[:8, 2, 0:3] = torch.tensor([260.0, 0.0, 17.0], device="cuda")
    p_cars[:8, 2, 3:6] = torch.tensor([0.0, 0.0, 0.0], device="cuda")
    c_cars[:8, 2, 3:6] = torch.tensor([800.0, 0.0, 100.0], device="cuda")
    p_cars[:8, :, 18] = 0.0
    c_cars[:8, :, 18] = 0.0
    # Sims 8..15: blue car 1 demos orange car 3
    p_cars[8:16, 1, 0:3] = torch.tensor([500.0, 500.0, 17.0], device="cuda")
    p_cars[8:16, 3, 0:3] = torch.tensor([550.0, 500.0, 17.0], device="cuda")
    p_cars[8:16, 0, 0:3] = torch.tensor([-2000.0, -2000.0, 17.0], device="cuda")
    p_cars[8:16, :, 18] = 0.0
    c_cars[8:16, :, 18] = 0.0
    c_cars[8:16, 3, 18] = 1.0

    weight_val = -2.5 if term_name in ("concede", "demoed") else 2.5
    w = RewardWeights(**{k: 0.0 for k in REWARD_TERM_NAMES})
    setattr(w, term_name, weight_val)
    cr = ConfigurableReward(w, n_blue=n_blue)

    got = cr(cur, prev, goal)
    ref = cr.reference(cur, prev, goal)
    assert torch.isfinite(got).all()
    assert got.abs().sum().item() > 0.0, f"term {term_name} did not activate in test fixture"
    max_err = (got - ref).abs().max().item()
    assert max_err < 1e-5, f"term {term_name} max_err={max_err}"

    # Verify exact bump and demo attribution
    if term_name == "bump":
        assert (got[:8, 0] >= weight_val - 1e-5).all()
    if term_name == "demo":
        assert torch.allclose(got[8:16, 1], torch.full((8,), weight_val, device="cuda"))
        assert torch.allclose(got[8:16, 0], torch.zeros(8, device="cuda"))
    if term_name == "demoed":
        assert torch.allclose(got[8:16, 3], torch.full((8,), weight_val, device="cuda"))


@requires_cuda
@pytest.mark.parametrize("n_blue,n_orange", [(1, 1), (2, 2), (3, 3), (1, 2), (2, 3), (3, 1)])
@pytest.mark.parametrize("team_spirit,zero_sum", [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.3, 1.0), (1.0, 1.0)])
@pytest.mark.parametrize("use_ext", [False, True])
def test_configurable_reward_full_parity_and_invariants(n_blue, n_orange, team_spirit, zero_sum, use_ext):
    n_sims, n_cars = 256, n_blue + n_orange
    maker = _make_random_ext_state if use_ext else _make_random_std_state
    prev = maker(n_sims, n_cars, n_blue, device="cuda", seed=700 + n_blue * 7 + n_orange)
    cur = maker(n_sims, n_cars, n_blue, device="cuda", seed=800 + n_blue * 7 + n_orange)
    goal = torch.randint(0, 3, (n_sims,), dtype=torch.int32, device="cuda")

    w = RewardWeights(
        goal=10.0, concede=-10.0, touch=1.0, hard_touch=2.0, air_touch=0.8,
        ball_to_goal=0.5, to_ball=0.2, face_ball=0.1, air=0.05,
        boost_pickup=0.4, boost_held=0.03, bump=1.5, demo=4.0, demoed=-4.0,
        team_spirit=team_spirit, zero_sum=zero_sum,
    )
    cr = ConfigurableReward(w, n_blue=n_blue)

    bs_cuda = torch.empty(cr.block_sums_shape(n_sims), dtype=torch.float64, device="cuda")
    bs_ref = torch.empty_like(bs_cuda)

    view_cls = StateExt if use_ext else State
    got = cr(view_cls.from_tensor(cur, n_cars), view_cls.from_tensor(prev, n_cars), goal, block_sums=bs_cuda)
    ref = cr.reference(cur, prev, goal, block_sums=bs_ref)

    assert torch.isfinite(got).all()
    max_err = (got - ref).abs().max().item()
    assert max_err < 1e-5, f"ConfigurableReward max_err={max_err} ({n_blue}v{n_orange}, ts={team_spirit}, zs={zero_sum})"

    # Block sums parity + determinism
    bs_err = (bs_cuda.sum(0) - bs_ref.sum(0)).abs().max().item()
    assert bs_err < 1e-3, f"block_sums mismatch: {bs_err}"
    bs_cuda_2 = torch.empty_like(bs_cuda)
    got_2 = cr(cur, prev, goal, block_sums=bs_cuda_2)
    assert torch.equal(got, got_2)
    assert torch.equal(bs_cuda, bs_cuda_2)

    # Team spirit invariant: team_spirit == 1 -> identical rewards within each team
    if team_spirit == 1.0:
        if n_blue > 1:
            assert torch.allclose(got[:, :n_blue], got[:, 0:1].expand(n_sims, n_blue), atol=1e-5)
        if n_orange > 1:
            assert torch.allclose(got[:, n_blue:], got[:, n_blue:n_blue + 1].expand(n_sims, n_orange), atol=1e-5)

    # Zero-sum invariant: symmetric teams with zero_sum == 1 -> sum across all cars == 0
    if zero_sum == 1.0 and n_blue == n_orange:
        assert got.sum(dim=1).abs().max().item() < 1e-4


@requires_cuda
def test_configurable_reward_bf16_and_cpu_fallback():
    n_sims, n_cars, n_blue = 128, 4, 2
    prev_cu = _make_random_std_state(n_sims, n_cars, n_blue, device="cuda", seed=901)
    cur_cu = _make_random_std_state(n_sims, n_cars, n_blue, device="cuda", seed=902)
    goal_cu = torch.randint(0, 3, (n_sims,), dtype=torch.int32, device="cuda")

    w = RewardWeights(
        goal=10.0, concede=-10.0, touch=1.0, hard_touch=1.5, air_touch=0.5,
        ball_to_goal=0.5, to_ball=0.2, face_ball=0.1, air=0.05,
        boost_pickup=0.3, boost_held=0.02, bump=1.0, demo=3.0, demoed=-3.0,
        team_spirit=0.4, zero_sum=1.0,
    )
    cr_bf16 = ConfigurableReward(w, n_blue=n_blue, dtype=torch.bfloat16)
    got_bf16 = cr_bf16(cur_cu, prev_cu, goal_cu)
    ref_bf16 = cr_bf16.reference(cur_cu, prev_cu, goal_cu)
    assert got_bf16.dtype == torch.bfloat16 and torch.isfinite(got_bf16).all()
    diff = (got_bf16.float() - ref_bf16.float()).abs()
    assert (diff <= ref_bf16.float().abs() * 1e-2 + 1e-4).all()

    # CPU fallback (FP32 and BF16)
    cr_cpu = ConfigurableReward(w, n_blue=n_blue, dtype=torch.float32)
    got_cpu = cr_cpu(cur_cu.cpu(), prev_cu.cpu(), goal_cu.cpu())
    got_fp32 = ConfigurableReward(w, n_blue=n_blue)(cur_cu, prev_cu, goal_cu)
    assert got_cpu.device.type == "cpu"
    assert (got_cpu - got_fp32.cpu()).abs().max().item() < 1e-5


@requires_cuda
def test_configurable_reward_zero_nans_adversarial():
    """Zero NaNs / Infs on degenerate geometry, respawns, solo teams (1v0/0v1), and NaN/Inf inputs."""
    n_sims, n_cars = 64, 4
    w = RewardWeights(
        goal=10.0, concede=-10.0, touch=1.0, hard_touch=2.0, air_touch=1.0,
        ball_to_goal=1.0, to_ball=1.0, face_ball=1.0, air=1.0,
        boost_pickup=1.0, boost_held=1.0, bump=1.0, demo=5.0, demoed=-5.0,
        team_spirit=0.5, zero_sum=1.0,
    )

    # Case 1: car at exact ball pos, ball at exact goal center, zero vel
    state = torch.zeros((n_sims, BALL_W + n_cars * CAR_W + PADS_W), dtype=torch.float32, device="cuda")
    state[:, 1] = 5120.0
    state[:, 2] = 642.775 * 0.5
    cars = state[:, BALL_W:BALL_W + n_cars * CAR_W].view(n_sims, n_cars, CAR_W)
    cars[..., 0:3] = state[:, None, 0:3]
    goal = torch.zeros(n_sims, dtype=torch.int32, device="cuda")

    for nb in (0, 1, 2, 4):
        cr = ConfigurableReward(w, n_blue=nb)
        r = cr(state, state, goal)
        assert torch.isfinite(r).all(), f"Non-finite output for n_blue={nb}"

    # Case 2: respawn after demo must NOT grant boost_pickup
    prev = state.clone()
    cur = state.clone()
    p_cars = prev[:, BALL_W:BALL_W + n_cars * CAR_W].view(n_sims, n_cars, CAR_W)
    c_cars = cur[:, BALL_W:BALL_W + n_cars * CAR_W].view(n_sims, n_cars, CAR_W)
    p_cars[:, :, 18] = 1.0  # was demoed
    p_cars[:, :, 15] = 0.0
    c_cars[:, :, 18] = 0.0  # respawned
    c_cars[:, :, 15] = 33.3
    cr_bp = ConfigurableReward(RewardWeights(goal=0, concede=0, touch=0, ball_to_goal=0, to_ball=0, boost_pickup=10.0), n_blue=2)
    assert (cr_bp(cur, prev, goal) == 0.0).all()

    # Case 3: adversarial NaN and Inf injected into state
    bad_cur = state.clone()
    bad_cur[0, 3] = float("nan")
    bad_cur[1, 4] = float("inf")
    bad_cur[2, BALL_W + 3] = float("-inf")
    cr_all = ConfigurableReward(w, n_blue=2)
    r_bad = cr_all(bad_cur, prev, goal)
    assert torch.isfinite(r_bad).all(), "Adversarial NaN/Inf leaked into reward output"


@requires_cuda
def test_configurable_reward_cuda_graph_capture():
    n_sims, n_cars, n_blue = 256, 4, 2
    prev = _make_random_std_state(n_sims, n_cars, n_blue, device="cuda", seed=1001)
    cur = _make_random_std_state(n_sims, n_cars, n_blue, device="cuda", seed=1002)
    goal = torch.randint(0, 3, (n_sims,), dtype=torch.int32, device="cuda")
    w = RewardWeights(goal=10.0, concede=-10.0, touch=1.0, hard_touch=1.0, air_touch=0.5,
                      ball_to_goal=0.5, to_ball=0.2, face_ball=0.1, air=0.05,
                      boost_pickup=0.3, boost_held=0.02, bump=1.0, demo=3.0, demoed=-3.0,
                      team_spirit=0.5, zero_sum=1.0)
    cr = ConfigurableReward(w, n_blue=n_blue)
    out = torch.empty((n_sims, n_cars), dtype=torch.float32, device="cuda")
    bs = torch.empty(cr.block_sums_shape(n_sims), dtype=torch.float64, device="cuda")

    cr(cur, prev, goal, out=out, block_sums=bs)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cr(cur, prev, goal, out=out, block_sums=bs)

    new_cur = _make_random_std_state(n_sims, n_cars, n_blue, device="cuda", seed=1003)
    cur.copy_(new_cur)
    g.replay()
    torch.cuda.synchronize()

    ref = cr.reference(new_cur, prev, goal)
    assert (out - ref).abs().max().item() < 1e-5


@requires_cuda
@pytest.mark.parametrize("n_blue,n_orange", [(1, 1), (2, 2), (3, 3), (1, 2)])
def test_live_sim_integration_parity(meshes, n_blue, n_orange):
    """End-to-end parity on live GPU Sim rollouts (ExtObs + ConfigurableReward + Env)."""
    n_sims = 64
    n_cars = n_blue + n_orange
    sim = Sim(meshes, n_sims, n_cars=n_cars, tick_skip=8, seed=42, n_blue=n_blue)
    table = LookupTableAction("cuda").table
    gen = torch.Generator("cuda").manual_seed(123)

    ref_obs = ExtObs(max_team_size=3, device="cuda")
    fused_obs_fp32 = FusedExtObs(max_team_size=3, device="cuda", dtype=torch.float32)
    fused_obs_bf16 = FusedExtObs(max_team_size=3, device="cuda", dtype=torch.bfloat16)

    w = RewardWeights(
        goal=10.0, concede=-10.0, touch=1.0, hard_touch=2.0, air_touch=0.5,
        ball_to_goal=0.5, to_ball=0.2, face_ball=0.1, air=0.05,
        boost_pickup=0.5, boost_held=0.02, bump=1.0, demo=4.0, demoed=-4.0,
        team_spirit=0.5, zero_sum=1.0,
    )
    cr = ConfigurableReward(w, n_blue=n_blue)

    prev_state = sim.state.clone()
    for _ in range(25):
        ctl = table[torch.randint(0, len(table), (n_sims, n_cars), device="cuda", generator=gen)]
        goal, _ = sim.transition(ctl)
        cur_state = sim.final_state

        # Reward parity on real physics transition
        r_fused = cr(cur_state, prev_state, goal)
        r_ref = cr.reference(cur_state, prev_state, goal)
        assert torch.isfinite(r_fused).all()
        assert (r_fused - r_ref).abs().max().item() < 1e-5

        # ExtObs parity on live export_ext()
        ext = sim.export_ext()
        o_ref = ref_obs(ext, ctl, n_blue=n_blue)
        o_fp32 = fused_obs_fp32(ext, ctl, n_blue=n_blue)
        o_bf16 = fused_obs_bf16(ext, ctl, n_blue=n_blue)
        assert (o_fp32 - o_ref).abs().max().item() < 1e-5
        assert ((o_bf16.float() - o_ref.to(torch.bfloat16).float()).abs()
                <= o_ref.to(torch.bfloat16).float().abs() * 1e-2 + 1e-5).all()

        prev_state.copy_(sim.state)

    # Also verify drop-in compatibility with Env
    env = Env(meshes, 32, n_cars=n_cars, n_blue=n_blue, obs_builder=FusedExtObs(device="cuda"),
              reward_fn=ConfigurableReward(w, n_blue=n_blue))
    obs = env.reset()
    assert obs.shape == (32 * n_cars, env.obs_size)
    act = torch.randint(0, env.actions.n, (env.n_agents,), device="cuda", generator=gen)
    obs2, rew, term, trunc, g = env.step(act)
    assert obs2.shape == obs.shape and rew.shape == (32 * n_cars,)
    assert torch.isfinite(obs2).all() and torch.isfinite(rew).all()
