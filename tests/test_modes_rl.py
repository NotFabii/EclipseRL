"""Tests for EclipseRL v3.1 Mode-Specific Obs, Rewards, Presets, and Extra-Mode Starter Bot."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from eclipse_rl import Env, PPO, PPOConfig
from eclipse_rl.actions import RumbleAction
from eclipse_rl.env import DefaultObs, DefaultReward, ExtObs, LookupTableAction, _pad_mirror_index, sum_terms
from eclipse_rl.modes_rl import (
    DROPSHOT_MIRROR_INDEX,
    HOOPS_RIM_Y,
    HOOPS_RIM_Z,
    MODE_EXTRA_DIMS,
    VALID_MODES,
    DropshotReward,
    HeatseekerReward,
    HoopsReward,
    ModeEnv,
    ModeObs,
    ModePreset,
    ObsBuilder,
    RewardFn,
    RumbleReward,
    SnowdayReward,
    make_mode_preset,
)
from eclipse_rl.sim import (
    DROPSHOT_TILE_POSITIONS,
    DROPSHOT_TILES,
    PWR_BOOT,
    PWR_FREEZER,
    PWR_HAYMAKER,
    PWR_NONE,
    PWR_POWER_HITTER,
    PWR_SPIKES,
    State,
    StateExt,
)


def _load_starter():
    path = Path(__file__).resolve().parent.parent / "examples" / "starter_bot.py"
    spec = importlib.util.spec_from_file_location("starter_bot_modes_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_mock_state(
    n_sims: int = 4,
    team_size: int = 2,
    device: str | torch.device = "cpu",
    seed: int = 123,
    with_mode_fields: bool = True,
) -> State:
    g = torch.Generator(device="cpu").manual_seed(seed)
    c = 2 * team_size
    half = team_size

    def rn(*shape, scale=1.0):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(device)

    ball_pos = torch.stack(
        (
            rn(n_sims, scale=1500.0).clamp(-2500.0, 2500.0),
            rn(n_sims, scale=2000.0).clamp(-3200.0, 3200.0),
            (torch.rand((n_sims,), generator=g) * 1200.0 + 40.0).to(device),
        ),
        dim=-1,
    )
    ball_vel = rn(n_sims, 3, scale=1200.0)
    ball_ang = rn(n_sims, 3, scale=3.0)

    car_pos = torch.stack(
        (
            rn(n_sims, c, scale=1500.0).clamp(-2500.0, 2500.0),
            rn(n_sims, c, scale=2000.0).clamp(-3200.0, 3200.0),
            (torch.rand((n_sims, c), generator=g) * 600.0 + 17.0).to(device),
        ),
        dim=-1,
    )
    car_vel = rn(n_sims, c, 3, scale=900.0)
    car_ang = rn(n_sims, c, 3, scale=2.0)

    fwd = rn(n_sims, c, 3)
    fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    up = rn(n_sims, c, 3)
    up = up / up.norm(dim=-1, keepdim=True).clamp_min(1e-3)

    boost = (torch.rand((n_sims, c), generator=g) * 100.0).to(device)
    on_ground = (torch.rand((n_sims, c), generator=g) > 0.3).float().to(device)
    has_flip = (torch.rand((n_sims, c), generator=g) > 0.4).float().to(device)
    is_demoed = (torch.rand((n_sims, c), generator=g) > 0.9).float().to(device)
    team = torch.tensor([0.0] * half + [1.0] * half, dtype=torch.float32, device=device)[None, :].expand(n_sims, c).clone()
    touched = (torch.rand((n_sims, c), generator=g) > 0.7).float().to(device)
    supersonic = (torch.rand((n_sims, c), generator=g) > 0.7).float().to(device)
    pads = (torch.rand((n_sims, 34), generator=g) > 0.4).float().to(device)

    kwargs = {}
    if with_mode_fields:
        tiles = torch.randint(0, 3, (n_sims, DROPSHOT_TILES), generator=g, dtype=torch.uint8).to(device)
        ball_charge = torch.randint(0, 3, (n_sims,), generator=g, dtype=torch.int32).to(device)
        target_team = torch.randint(-1, 2, (n_sims,), generator=g, dtype=torch.int32).to(device)
        powerup = torch.randint(0, 12, (n_sims, c), generator=g, dtype=torch.int32).to(device)
        powerup_timer = (torch.rand((n_sims, c), generator=g) * 10.0).to(device)
        powerup_active = (torch.rand((n_sims, c), generator=g) > 0.65).to(torch.uint8).to(device)
        powerup_active = torch.where(powerup > 0, powerup_active, torch.zeros_like(powerup_active))
        kwargs = dict(
            tiles=tiles,
            ball_charge=ball_charge,
            target_team=target_team,
            powerup=powerup,
            powerup_timer=powerup_timer,
            powerup_active=powerup_active,
        )

    return State(
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        ball_ang=ball_ang,
        car_pos=car_pos,
        car_vel=car_vel,
        car_ang=car_ang,
        car_forward=fwd,
        car_up=up,
        boost=boost,
        on_ground=on_ground,
        has_flip=has_flip,
        is_demoed=is_demoed,
        team=team,
        touched=touched,
        supersonic=supersonic,
        pads=pads,
        **kwargs,
    )


def _flip_state_180(s: State, prev_action: torch.Tensor) -> tuple[State, torch.Tensor]:
    """Rotate world 180 deg around Z and swap Blue <-> Orange cars so Blue[i] maps to Orange[i]."""
    N, C = s.boost.shape
    half = C // 2
    dev = s.boost.device
    swap_idx = torch.tensor(list(range(half, C)) + list(range(0, half)), dtype=torch.long, device=dev)
    flip3 = torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float32, device=dev)
    pad_mirror = _pad_mirror_index().to(dev)

    def _swap_car(t: torch.Tensor) -> torch.Tensor:
        return t.index_select(1, swap_idx)

    tiles = s.tiles.index_select(1, DROPSHOT_MIRROR_INDEX.to(dev)) if s.tiles is not None else None
    ball_charge = s.ball_charge.clone() if s.ball_charge is not None else None
    if s.target_team is not None:
        tt = s.target_team.clone()
        target_team = torch.where(tt < 0, tt, 1 - tt)
    else:
        target_team = None
    powerup = _swap_car(s.powerup) if s.powerup is not None else None
    powerup_timer = _swap_car(s.powerup_timer) if s.powerup_timer is not None else None
    powerup_active = _swap_car(s.powerup_active) if s.powerup_active is not None else None

    team = torch.tensor([0.0] * half + [1.0] * half, dtype=torch.float32, device=dev)[None, :].expand(N, C).clone()
    s_flip = State(
        ball_pos=s.ball_pos * flip3,
        ball_vel=s.ball_vel * flip3,
        ball_ang=s.ball_ang * flip3,
        car_pos=_swap_car(s.car_pos) * flip3,
        car_vel=_swap_car(s.car_vel) * flip3,
        car_ang=_swap_car(s.car_ang) * flip3,
        car_forward=_swap_car(s.car_forward) * flip3,
        car_up=_swap_car(s.car_up) * flip3,
        boost=_swap_car(s.boost),
        on_ground=_swap_car(s.on_ground),
        has_flip=_swap_car(s.has_flip),
        is_demoed=_swap_car(s.is_demoed),
        team=team,
        touched=_swap_car(s.touched),
        supersonic=_swap_car(s.supersonic),
        pads=s.pads.index_select(1, pad_mirror),
        tiles=tiles,
        ball_charge=ball_charge,
        target_team=target_team,
        powerup=powerup,
        powerup_timer=powerup_timer,
        powerup_active=powerup_active,
    )
    prev_flip = _swap_car(prev_action)
    return s_flip, prev_flip


# ------------------------------------------------------------------ 1. CPU ModeObs shape, finiteness, symmetry
@pytest.mark.parametrize("mode", VALID_MODES)
@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_mode_obs_shape_finiteness_and_symmetry_cpu(mode, team_size):
    base = DefaultObs(max_team_size=3, device="cpu")
    obs_builder = ModeObs(base_obs=base, mode=mode, device="cpu")
    assert isinstance(obs_builder, ObsBuilder)
    assert obs_builder.mode == mode
    assert obs_builder.extra_dim == MODE_EXTRA_DIMS[mode]
    assert obs_builder.obs_dim == base.size() + MODE_EXTRA_DIMS[mode]
    assert obs_builder.size() == obs_builder.obs_dim
    assert obs_builder.unused_inputs(2 * team_size) == base.unused_inputs(2 * team_size)

    n_sims = 6
    c = 2 * team_size
    s = _make_mock_state(n_sims=n_sims, team_size=team_size, device="cpu", seed=17 + team_size)
    prev = torch.randn(n_sims, c, 8)

    out = obs_builder(s, prev)
    assert out.shape == (n_sims * c, obs_builder.obs_dim)
    assert torch.isfinite(out).all(), f"{mode} produced non-finite obs"

    # Blue vs Orange 180-degree Z-flip symmetry check
    s_flip, prev_flip = _flip_state_180(s, prev)
    out_flip = obs_builder(s_flip, prev_flip)
    out_v = out.view(n_sims, c, -1)
    flip_v = out_flip.view(n_sims, c, -1)
    # Blue car i in s corresponds to Orange car (team_size + i) in s_flip, and vice versa
    assert torch.allclose(out_v[:, :team_size], flip_v[:, team_size:], atol=1e-5, rtol=1e-5), (
        f"{mode} Blue->Orange symmetry failed: max diff={(out_v[:, :team_size] - flip_v[:, team_size:]).abs().max()}"
    )
    assert torch.allclose(out_v[:, team_size:], flip_v[:, :team_size], atol=1e-5, rtol=1e-5), (
        f"{mode} Orange->Blue symmetry failed: max diff={(out_v[:, team_size:] - flip_v[:, :team_size]).abs().max()}"
    )


@pytest.mark.parametrize("mode", VALID_MODES)
def test_mode_obs_missing_mode_fields_and_degenerate_inputs_cpu(mode):
    """ModeObs must stay finite and crash-free when mode fields are None or vectors are zero."""
    obs_builder = ModeObs(base_obs=DefaultObs(max_team_size=3, device="cpu"), mode=mode, device="cpu")
    s = _make_mock_state(n_sims=3, team_size=2, device="cpu", with_mode_fields=False)
    s.ball_pos.zero_()
    s.ball_vel.zero_()
    s.ball_ang.zero_()
    s.car_pos.zero_()
    s.car_vel.zero_()
    prev = torch.zeros(3, 4, 8)
    out = obs_builder(s, prev)
    assert out.shape == (12, obs_builder.obs_dim)
    assert torch.isfinite(out).all()
    if mode == "rumble":
        # Fallback encodes PWR_NONE one-hot at index 0 of mode block
        extra = out[:, -obs_builder.extra_dim:]
        assert (extra[:, 0] == 1.0).all()
        assert (extra[:, 1:] == 0.0).all()


def test_mode_obs_wraps_ext_obs_cpu():
    ext = ExtObs(max_team_size=3, device="cpu")
    obs_b = ModeObs(base_obs=ext, mode="hoops", device="cpu")
    assert obs_b.uses_ext_state is True
    assert obs_b.obs_dim == ext.size() + MODE_EXTRA_DIMS["hoops"]


def test_mode_obs_semantic_values_cpu():
    # 1. Hoops: ball sitting directly above Orange rim -> opp_rim dist small, ball_dz > 0 for Blue
    s = _make_mock_state(n_sims=1, team_size=1, device="cpu")
    s.ball_pos[0] = torch.tensor([0.0, HOOPS_RIM_Y, HOOPS_RIM_Z + 500.0])
    s.car_pos[0, 0] = torch.tensor([0.0, HOOPS_RIM_Y - 230.0, HOOPS_RIM_Z])
    hoops_obs = ModeObs(mode="hoops", device="cpu")
    mf = hoops_obs.mode_features(s)  # [1, 2, 18]
    assert abs(mf[0, 0, 16].item() - 0.5) < 1e-5  # (ball_z - 365)/1000 == 0.5
    assert mf[0, 0, 11].item() < mf[0, 0, 15].item()  # Blue: ball closer to opp rim than own rim
    assert mf[0, 1, 15].item() < mf[0, 1, 11].item()  # Orange: ball closer to own rim than opp rim

    # 2. Heatseeker: target_team=1 -> Blue attacking (+1), Orange defending (-1)
    s.target_team = torch.tensor([1], dtype=torch.int32)
    hs_obs = ModeObs(mode="heatseeker", device="cpu")
    mf_hs = hs_obs.mode_features(s)
    assert mf_hs[0, 0, 0].item() == 1.0 and mf_hs[0, 0, 1].item() == 1.0 and mf_hs[0, 0, 2].item() == 0.0
    assert mf_hs[0, 1, 0].item() == -1.0 and mf_hs[0, 1, 1].item() == 0.0 and mf_hs[0, 1, 2].item() == 1.0

    # 3. Dropshot: single open hole on Orange half right beneath ball -> over_opp=+1 for Blue, -1 for Orange
    tile_idx = 111
    tx, ty = DROPSHOT_TILE_POSITIONS[tile_idx].tolist()
    s.tiles = torch.zeros((1, DROPSHOT_TILES), dtype=torch.uint8)
    s.tiles[0, tile_idx] = 2
    s.ball_charge = torch.tensor([2], dtype=torch.int32)
    s.ball_pos[0] = torch.tensor([tx, ty, 150.0])
    ds_obs = ModeObs(mode="dropshot", device="cpu")
    mf_ds = ds_obs.mode_features(s)
    assert mf_ds[0, 0, 0].item() == 1.0 and mf_ds[0, 0, 2].item() == 1.0  # charge == 2
    assert mf_ds[0, 0, 13].item() == 1.0 and mf_ds[0, 0, 17].item() == 0.0  # Blue: has opp hole, no own hole
    assert mf_ds[0, 1, 13].item() == 0.0 and mf_ds[0, 1, 17].item() == 1.0  # Orange: no opp hole, has own hole
    assert mf_ds[0, 0, 21].item() == 1.0 and mf_ds[0, 1, 21].item() == -1.0  # over opp vs over own

    # 4. Rumble: Blue has active Spikes, Orange has active Freezer
    s.powerup = torch.tensor([[PWR_SPIKES, PWR_FREEZER]], dtype=torch.int32)
    s.powerup_timer = torch.tensor([[4.0, 2.0]], dtype=torch.float32)
    s.powerup_active = torch.tensor([[1, 1]], dtype=torch.uint8)
    rmb_obs = ModeObs(mode="rumble", device="cpu")
    mf_rmb = rmb_obs.mode_features(s)
    assert mf_rmb[0, 0, PWR_SPIKES].item() == 1.0 and mf_rmb[0, 1, PWR_FREEZER].item() == 1.0
    assert mf_rmb[0, 0, 16].item() == 1.0 and mf_rmb[0, 1, 16].item() == 1.0  # freeze active global
    assert mf_rmb[0, 0, 17].item() == 1.0 and mf_rmb[0, 0, 18].item() == 0.0  # Blue: own spikes
    assert mf_rmb[0, 1, 17].item() == 0.0 and mf_rmb[0, 1, 18].item() == 1.0  # Orange: opp spikes


# ------------------------------------------------------------------ 2. CPU Mode Rewards (finiteness, semantics, symmetry)
@pytest.mark.parametrize(
    "reward_cls",
    [DropshotReward, HoopsReward, RumbleReward, HeatseekerReward, SnowdayReward],
)
def test_mode_rewards_finiteness_and_symmetry_cpu(reward_cls):
    n_sims, team_size = 4, 2
    c = 2 * team_size
    s0 = _make_mock_state(n_sims=n_sims, team_size=team_size, device="cpu", seed=101)
    # Create a continuous next step (small displacement so reset-detector sees valid=1)
    s1 = _make_mock_state(n_sims=n_sims, team_size=team_size, device="cpu", seed=102)
    s1.ball_pos = s0.ball_pos + torch.tensor([20.0, -30.0, 15.0])
    s1.car_pos = s0.car_pos + torch.tensor([10.0, 15.0, 0.0])
    s1.is_demoed = s0.is_demoed.clone()
    goal0 = torch.zeros(n_sims, dtype=torch.int32)
    goal1 = torch.tensor([0, 1, 2, 0], dtype=torch.int32)
    goal1_flip = torch.tensor([0, 2, 1, 0], dtype=torch.int32)

    prev = torch.zeros(n_sims, c, 8)
    s0_flip, _ = _flip_state_180(s0, prev)
    s1_flip, _ = _flip_state_180(s1, prev)

    r_a = reward_cls()
    r_b = reward_cls()
    assert isinstance(r_a, RewardFn)
    assert r_a.recordable is True

    # Warmup step 0 + continuous step 1
    out0_a = r_a(s0, goal0)
    out0_b = r_b(s0_flip, goal0)
    out1_a = r_a(s1, goal1)
    out1_b = r_b(s1_flip, goal1_flip)

    for k in out1_a:
        va, vb = out1_a[k], out1_b[k]
        assert va.shape == (n_sims, c)
        assert torch.isfinite(va).all(), f"{reward_cls.__name__}.{k} non-finite"
        assert torch.allclose(va[:, :team_size], vb[:, team_size:], atol=1e-5, rtol=1e-5), (
            f"{reward_cls.__name__}.{k} Blue->Orange mismatch: max={(va[:, :team_size] - vb[:, team_size:]).abs().max()}"
        )
        assert torch.allclose(va[:, team_size:], vb[:, :team_size], atol=1e-5, rtol=1e-5), (
            f"{reward_cls.__name__}.{k} Orange->Blue mismatch: max={(va[:, team_size:] - vb[:, :team_size]).abs().max()}"
        )
    # Also test total() convenience method
    tot0 = sum_terms(out0_a)
    r_a.reset()
    assert torch.allclose(r_a.total(s0, goal0), tot0, atol=1e-6)


def test_mode_rewards_directional_semantics_cpu():
    # 1. Dropshot: damaging Orange tiles + charging ball + dropping ball over open Orange hole rewards Blue
    ds_r = DropshotReward()
    s0 = _make_mock_state(n_sims=1, team_size=1, device="cpu")
    s0.tiles.zero_()
    s0.ball_charge.zero_()
    s0.touched.zero_()
    s0.is_demoed.zero_()
    tile_idx = 111
    tx, ty = DROPSHOT_TILE_POSITIONS[tile_idx].tolist()
    s0.ball_pos[0] = torch.tensor([tx, ty, 300.0])
    s0.ball_vel[0] = torch.tensor([0.0, 0.0, -1200.0])
    g0 = torch.zeros(1, dtype=torch.int32)
    ds_r(s0, g0)

    s1 = _make_mock_state(n_sims=1, team_size=1, device="cpu")
    s1.ball_pos = s0.ball_pos.clone()
    s1.ball_vel = s0.ball_vel.clone()
    s1.car_pos = s0.car_pos.clone()
    s1.is_demoed.zero_()
    s1.tiles = torch.zeros((1, DROPSHOT_TILES), dtype=torch.uint8)
    s1.tiles[0, tile_idx] = 2  # opened hole on Orange side!
    s1.ball_charge = torch.tensor([1], dtype=torch.int32)
    s1.touched = torch.tensor([[1.0, 0.0]])
    terms = ds_r(s1, g0)
    assert terms["tile_damage"][0, 0].item() > 0.0 and terms["tile_damage"][0, 1].item() < 0.0
    assert terms["ball_charge"][0, 0].item() > 0.0 and terms["ball_charge"][0, 1].item() == 0.0
    assert terms["hole_drop"][0, 0].item() > 0.0 and terms["hole_drop"][0, 1].item() < 0.0

    # 2. Hoops: ball above Orange hoop falling downward -> positive dunk for Blue, negative for Orange
    hp_r = HoopsReward()
    s_hp = _make_mock_state(n_sims=1, team_size=1, device="cpu")
    s_hp.ball_pos[0] = torch.tensor([0.0, HOOPS_RIM_Y, HOOPS_RIM_Z + 50.0])
    s_hp.ball_vel[0] = torch.tensor([0.0, 0.0, -900.0])
    s_hp.touched = torch.tensor([[1.0, 0.0]])
    hp_terms = hp_r(s_hp, g0)
    assert hp_terms["dunk"][0, 0].item() > 0.0 and hp_terms["dunk"][0, 1].item() < 0.0

    # 3. Rumble: activating Haymaker near ball and blasting it toward Orange goal -> positive item_impact for Blue
    rm_r = RumbleReward()
    s_r0 = _make_mock_state(n_sims=1, team_size=1, device="cpu")
    s_r0.ball_pos[0] = torch.tensor([0.0, 0.0, 200.0])
    s_r0.ball_vel[0] = torch.tensor([0.0, 0.0, 0.0])
    s_r0.car_pos[0, 0] = torch.tensor([0.0, -400.0, 17.0])
    s_r0.car_pos[0, 1] = torch.tensor([2000.0, 3000.0, 17.0])
    s_r0.is_demoed.zero_()
    s_r0.powerup = torch.tensor([[PWR_HAYMAKER, PWR_NONE]], dtype=torch.int32)
    s_r0.powerup_active = torch.tensor([[0, 0]], dtype=torch.uint8)
    rm_r(s_r0, g0)

    s_r1 = _make_mock_state(n_sims=1, team_size=1, device="cpu")
    s_r1.ball_pos = s_r0.ball_pos.clone()
    s_r1.ball_vel[0] = torch.tensor([0.0, 2600.0, 200.0])  # blasted toward Orange goal!
    s_r1.car_pos = s_r0.car_pos.clone()
    s_r1.is_demoed.zero_()
    s_r1.touched = torch.tensor([[0.0, 0.0]])
    s_r1.powerup = torch.tensor([[PWR_NONE, PWR_NONE]], dtype=torch.int32)  # Haymaker consumed!
    s_r1.powerup_active = torch.tensor([[0, 0]], dtype=torch.uint8)
    rm_terms = rm_r(s_r1, g0)
    assert rm_terms["item_impact"][0, 0].item() > 0.0 and rm_terms["item_impact"][0, 1].item() == 0.0

    # 4. Heatseeker: fast redirect toward Orange net rewards Blue
    hs_r = HeatseekerReward()
    s_hs = _make_mock_state(n_sims=1, team_size=1, device="cpu")
    s_hs.ball_pos[0] = torch.tensor([0.0, 0.0, 400.0])
    s_hs.ball_vel[0] = torch.tensor([0.0, 3600.0, 0.0])
    s_hs.target_team = torch.tensor([1], dtype=torch.int32)
    s_hs.touched = torch.tensor([[1.0, 0.0]])
    hs_terms = hs_r(s_hs, g0)
    assert hs_terms["redirect_touch"][0, 0].item() > 1.5
    assert hs_terms["homing_pressure"][0, 0].item() > 0.0 and hs_terms["homing_pressure"][0, 1].item() < 0.0

    # 5. Snowday: puck sliding flat on ice toward Orange goal rewards Blue
    sn_r = SnowdayReward()
    s_sn = _make_mock_state(n_sims=1, team_size=1, device="cpu")
    s_sn.ball_pos[0] = torch.tensor([0.0, 0.0, 32.0])
    s_sn.ball_vel[0] = torch.tensor([0.0, 2500.0, 0.0])
    s_sn.touched = torch.tensor([[1.0, 0.0]])
    sn_terms = sn_r(s_sn, g0)
    assert sn_terms["puck_slide"][0, 0].item() > 0.0 and sn_terms["puck_slide"][0, 1].item() < 0.0
    assert sn_terms["puck_touch"][0, 0].item() > 0.8


# ------------------------------------------------------------------ 3. CPU make_mode_preset & starter_bot CLI
@pytest.mark.parametrize("mode", VALID_MODES)
def test_make_mode_preset_cpu(mode):
    preset = make_mode_preset(mode, device="cpu")
    assert isinstance(preset, ModePreset)
    assert preset.mode == mode
    assert isinstance(preset.obs, ModeObs)
    assert preset.obs.mode == mode
    assert preset.tick_skip == 8
    assert preset.team_size in (1, 2, 3)
    if mode == "rumble":
        assert isinstance(preset.action_parser, RumbleAction)
        assert preset.action_parser.control_dim == 9
        assert isinstance(preset.reward, RumbleReward)
        # Verify 9-channel control output with use_item bit
        ctl = preset.action_parser(torch.tensor([0, 90], dtype=torch.long))
        assert ctl.shape == (2, 9)
        assert ctl[0, 8].item() == 0.0 and ctl[1, 8].item() == 1.0
    else:
        assert isinstance(preset.action_parser, LookupTableAction)
        if mode in ("soccar", "custom"):
            assert isinstance(preset.reward, DefaultReward)
        else:
            assert isinstance(preset.reward, RewardFn)


def test_starter_bot_mode_cli_flag_cpu():
    sb = _load_starter()
    ap = sb.build_parser()
    # Default mode is soccar (v3.0.1 compatible)
    args_default = ap.parse_args(["--meshes", "dummy"])
    assert args_default.mode == "soccar"
    assert args_default.modes is None

    # --mode and --modes coexist cleanly
    for mode in ("soccar", "hoops", "dropshot", "snowday", "heatseeker", "rumble"):
        args = ap.parse_args(["--meshes", "dummy", "--mode", mode, "--modes", "1,2"])
        assert args.mode == mode
        assert args.modes == "1,2"


# ------------------------------------------------------------------ 4. GPU end-to-end Sim + ModeEnv + PPO tests
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["soccar", "hoops", "dropshot", "snowday", "heatseeker", "rumble"])
def test_mode_env_and_ppo_cuda_graphs_all_modes(meshes, mode):
    """End-to-end GPU training smoke test across all 6 modes with ModeObs, ModeReward, CUDA graphs, and bootstrap."""
    preset = make_mode_preset(mode, device="cuda", max_team_size=3, tick_skip=8)
    env = ModeEnv(
        meshes,
        n_sims=8,
        team_size=1,
        tick_skip=preset.tick_skip,
        timeout_seconds=1.5,
        obs_builder=preset.obs,
        action_parser=preset.action_parser,
        reward_fn=preset.reward,
        **preset.extra_kwargs,
    )
    cfg = PPOConfig(
        batch_size=256,
        minibatch_size=128,
        epochs=2,
        hidden=(64, 64),
        bootstrap_time_limit=True,
        cuda_graphs=True,
    )
    ppo = PPO([env], cfg)
    try:
        assert env.record_key() is not None, f"{mode} ModeEnv must be CUDA-graph recordable"
        assert env.obs_size == preset.obs.obs_dim
        if mode == "rumble":
            assert isinstance(env.actions, RumbleAction)
            assert env.actions.control_dim == 9
            assert env.actions.n == 180
        for _ in range(3):
            info = ppo.train_iteration()
            for k in ("policy_loss", "value_loss", "entropy", "sps"):
                assert torch.isfinite(torch.tensor(info[k])), f"{mode}: non-finite {k}={info[k]}"
        assert torch.isfinite(ppo.obs[0]).all()
    finally:
        env.sim.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_starter_bot_rumble_wiring_gpu(meshes):
    """Verify starter_bot.build_envs_for_mode('rumble', ...) wires RumbleAction, ModeObs, RumbleReward, and trains."""
    sb = _load_starter()
    envs = sb.build_envs_for_mode("rumble", meshes, n_sims=8, team_sizes=[1], tick_skip=8, seed=42)
    try:
        assert len(envs) == 1
        env = envs[0]
        assert isinstance(env, ModeEnv)
        assert isinstance(env.obs_builder, ModeObs) and env.obs_builder.mode == "rumble"
        assert isinstance(env.reward_fn, RumbleReward)
        assert isinstance(env.actions, RumbleAction) and env.actions.control_dim == 9

        cfg = PPOConfig(batch_size=256, minibatch_size=128, epochs=2, hidden=(64, 64), bootstrap_time_limit=True)
        ppo = PPO(envs, cfg)
        info = ppo.train_iteration()
        lr, vel_w = sb.apply_schedules(ppo, [e.reward_fn for e in envs], 5e-4, 2e-4, 10_000)
        assert lr > 0.0 and vel_w == 0.0
        assert torch.isfinite(torch.tensor(info["policy_loss"]))
        assert "reward_share/item_impact" in info
    finally:
        for e in envs:
            e.sim.close()
