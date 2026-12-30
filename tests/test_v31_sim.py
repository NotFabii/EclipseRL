"""Tests for EclipseRL v3.1 Simulator features:
- Custom & Non-Standard Maps (`arena_path`, `mode="custom"`, `arena.json`, AABB fallback, Rumble override)
- Optional Match Clock (`match_length_s`), Kickoff Pause, 0-Second Keep-Up Rule & Sudden-Death Overtime
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
import torch

from eclipse_rl.sim import (
    BALL_W,
    CAR_W,
    MODE_CUSTOM,
    MODES,
    Mutators,
    Sim,
    SimConfig,
    State,
)

CUDA_REQUIRED = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _write_cmf(path: Path, verts_uu: list[tuple[float, float, float]], tris: list[tuple[int, int, int]]) -> None:
    """Write a RocketSim binary .cmf mesh file (coordinates stored in BT = UU / 50)."""
    scale = 1.0 / 50.0
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", len(tris), len(verts_uu)))
        for i0, i1, i2 in tris:
            f.write(struct.pack("<iii", int(i0), int(i1), int(i2)))
        for x, y, z in verts_uu:
            f.write(struct.pack("<fff", float(x) * scale, float(y) * scale, float(z) * scale))


def _make_box_mesh(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    """Return (verts_uu, tris) for an axis-aligned box."""
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    t = [
        (0, 1, 2), (0, 2, 3),  # bottom
        (4, 6, 5), (4, 7, 6),  # top
        (0, 4, 5), (0, 5, 1),  # -y
        (2, 6, 7), (2, 7, 3),  # +y
        (0, 3, 7), (0, 7, 4),  # -x
        (1, 5, 6), (1, 6, 2),  # +x
    ]
    return v, t


def _set_car(s: torch.Tensor, car_idx: int, pos, vel=(0, 0, 0), fwd=(0, 1, 0), up=(0, 0, 1),
             boost=33.3, on_ground=1.0, team=0.0):
    k = BALL_W + car_idx * CAR_W
    s[:, k:k + 3] = torch.tensor(pos, device=s.device, dtype=torch.float32)
    s[:, k + 3:k + 6] = torch.tensor(vel, device=s.device, dtype=torch.float32)
    s[:, k + 6:k + 9] = 0.0
    s[:, k + 9:k + 12] = torch.tensor(fwd, device=s.device, dtype=torch.float32)
    s[:, k + 12:k + 15] = torch.tensor(up, device=s.device, dtype=torch.float32)
    s[:, k + 15] = boost
    s[:, k + 16] = on_ground
    s[:, k + 17] = 1.0
    s[:, k + 18] = 0.0
    s[:, k + 19] = team
    s[:, k + 20] = 0.0
    s[:, k + 21] = 0.0


# ------------------------------------------------------------------ 1. Pure-Python / CPU-safe checks
def test_v31_api_constants_and_dataclasses_cpu():
    assert MODES["custom"] == MODE_CUSTOM
    cfg = SimConfig(mode="custom", arena_path="/tmp/fake", match_length_s=300.0)
    assert cfg.arena_path == "/tmp/fake"
    assert cfg.match_length_s == 300.0
    t = torch.zeros(2, BALL_W + 2 * CAR_W + 34)
    st = State.from_tensor(t, n_cars=2)
    assert st.time_remaining is None
    assert st.blue_score is None
    assert st.orange_score is None
    assert st.is_overtime is None
    assert st.match_ended is None


# ------------------------------------------------------------------ 2. Custom & Non-Standard Maps
@CUDA_REQUIRED
def test_custom_map_with_arena_json(tmp_path: Path):
    """Custom .cmf + arena.json: bounds, gravity_z, custom spawns, custom boost pads, custom goal boxes, interior pillar."""
    # Floor mesh covering [-2500, 2500] x [-3200, 3200] at z=0
    floor_v = [(-2500, -3200, 0), (2500, -3200, 0), (2500, 3200, 0), (-2500, 3200, 0)]
    floor_t = [(0, 1, 2), (0, 2, 3)]
    _write_cmf(tmp_path / "mesh_00_floor.cmf", floor_v, floor_t)

    # Interior pillar right in the center-right (x in [400, 800], y in [-200, 200], z in [0, 1200])
    pil_v, pil_t = _make_box_mesh(400.0, 800.0, -200.0, 200.0, 0.0, 1200.0)
    _write_cmf(tmp_path / "mesh_01_pillar.cmf", pil_v, pil_t)

    arena_meta = {
        "bounds": {"extent_x": 2500.0, "extent_y": 3200.0, "ceiling_z": 1500.0},
        "gravity_z": -300.0,
        "ball_spawn": [0.0, 0.0, 93.15],
        "goals": {
            "blue": {"min": [-700.0, -3600.0, 0.0], "max": [700.0, -3000.0, 600.0]},
            "orange": {"min": [-700.0, 3000.0, 0.0], "max": [700.0, 3600.0, 600.0]},
        },
        "spawns": {
            "blue": [{"pos": [-1000.0, -1500.0, 17.0], "yaw": 1.5707963}],
            "orange": [{"pos": [1000.0, 1500.0, 17.0], "yaw": -1.5707963}],
        },
        "boost_pads": [
            {"pos": [-1000.0, -1100.0, 73.0], "big": True},
            {"pos": [1000.0, 1100.0, 70.0], "big": False},
        ],
    }
    (tmp_path / "arena.json").write_text(json.dumps(arena_meta), encoding="utf-8")

    sim = Sim("", n_sims=8, n_cars=2, tick_skip=4, seed=1, mode="custom", arena_path=str(tmp_path))
    try:
        # 1. Bounds, gravity, and pad metadata
        assert sim.arena_bounds == (2500.0, 3200.0, 1500.0)
        assert abs(sim.mutators.gravity - (-300.0)) < 1e-4
        assert sim.pad_positions.shape == (2, 3)

        # 2. Custom spawns verified on initial kickoff
        st0 = sim.export()
        assert torch.allclose(st0.car_pos[0, 0, :2], torch.tensor([-1000.0, -1500.0], device="cuda"), atol=2.0)
        assert torch.allclose(st0.car_pos[0, 1, :2], torch.tensor([1000.0, 1500.0], device="cuda"), atol=2.0)
        assert (st0.pads[:, :2] == 1.0).all()
        assert (st0.pads[:, 2:] == 0.0).all()

        # 3. Custom gravity (-300 uu/s^2): ball dropped from z=1000 falls ~150 uu in 1.0s (not ~325 uu)
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 2] = 1000.0
        sim.set_state(s)
        zero = torch.zeros_like(sim.controls)
        for _ in range(30):  # 120 ticks = 1.0s
            sim.step(zero)
        z_after = sim.export().ball_pos[0, 2].item()
        assert 820.0 < z_after < 890.0, f"Expected custom gravity -300 drop to ~850 uu, got {z_after}"

        # 4. Interior pillar mesh collision (proves safe-octagon bypass is disabled on custom maps)
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 0], s[:, 1], s[:, 2] = 100.0, 0.0, 300.0
        s[:, 3] = 2000.0  # flying straight into pillar x=400..800
        sim.set_state(s)
        bounced_back = False
        for _ in range(15):
            sim.step(zero)
            if sim.export().ball_vel[0, 0].item() < -200.0:
                bounced_back = True
                break
        assert bounced_back, "Ball should bounce off custom interior pillar mesh at x=400"

        # 5. Custom boost pad pickup (car 0 drives forward from (-1000, -1500) over big pad at (-1000, -1100))
        sim.reset()
        ctl = torch.zeros_like(sim.controls)
        ctl[:, 0, 0] = 1.0
        picked_up = False
        for _ in range(35):
            sim.step(ctl)
            st = sim.export()
            if (st.boost[:, 0] > 99.0).all() and (st.pads[:, 0] == 0.0).all():
                picked_up = True
                break
        assert picked_up, "Car 0 should pick up custom big boost pad at (-1000, -1100)"

        # 6. Custom goal boxes: inside box scores, outside X range at same Y does NOT score
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:4, 0], s[:4, 1], s[:4, 2], s[:4, 4] = 0.0, 2900.0, 250.0, 1500.0      # enters Orange box -> Blue scores (1)
        s[4:, 0], s[4:, 1], s[4:, 2], s[4:, 4] = -1500.0, 2900.0, 250.0, 1500.0  # misses X range [-700, 700] -> no goal
        sim.set_state(s)
        g_tot = torch.zeros(8, dtype=torch.int32, device="cuda")
        for _ in range(10):
            g = sim.step(zero)
            g_tot = torch.where(g_tot == 0, g, g_tot)
        assert (g_tot[:4] == 1).all(), f"Expected Blue goals inside custom Orange box, got {g_tot[:4]}"
        assert (g_tot[4:] == 0).all(), f"Ball outside custom goal X range must not score, got {g_tot[4:]}"
    finally:
        sim.close()


@CUDA_REQUIRED
def test_custom_map_missing_arena_json_fallback(tmp_path: Path):
    """Folder with only .cmf meshes and NO arena.json infers bounds from mesh AABB and falls back to Soccar defaults."""
    v, t = _make_box_mesh(-3000.0, 3000.0, -4000.0, 4000.0, 0.0, 1600.0)
    # Keep only floor & ceiling triangles so interior is open
    floor_ceil_t = t[:4]
    _write_cmf(tmp_path / "arena_shell.cmf", v, floor_ceil_t)

    sim = Sim(str(tmp_path), n_sims=8, n_cars=2, tick_skip=8, seed=2, mode="custom")
    try:
        assert sim.arena_bounds == (3000.0, 4000.0, 1600.0)
        assert sim.pad_positions.shape == (34, 3)  # standard Soccar pads fallback
        ctl = torch.zeros_like(sim.controls)
        ctl[..., 0] = 1.0
        for _ in range(25):
            sim.step(ctl)
        st = sim.export()
        assert torch.isfinite(sim.state).all()
        assert (st.car_pos[..., 0].abs() <= 3050.0).all()
    finally:
        sim.close()


@CUDA_REQUIRED
def test_custom_map_double_goal_and_rumble_override(tmp_path: Path):
    """arena_path overrides mode meshes (e.g. Rumble on a Double Goal non-standard map with 4 goal boxes)."""
    floor_v = [(-3500, -4500, 0), (3500, -4500, 0), (3500, 4500, 0), (-3500, 4500, 0)]
    floor_t = [(0, 1, 2), (0, 2, 3)]
    _write_cmf(tmp_path / "double_goal.cmf", floor_v, floor_t)
    arena_meta = {
        "bounds": {"extent_x": 3500.0, "extent_y": 4500.0, "ceiling_z": 2000.0},
        "goals": {
            "blue": [
                {"min": [-2000.0, -4800.0, 0.0], "max": [-600.0, -4300.0, 650.0]},
                {"min": [600.0, -4800.0, 0.0], "max": [2000.0, -4300.0, 650.0]},
            ],
            "orange": [
                {"min": [-2000.0, 4300.0, 0.0], "max": [-600.0, 4800.0, 650.0]},
                {"min": [600.0, 4300.0, 0.0], "max": [2000.0, 4800.0, 650.0]},
            ],
        },
    }
    (tmp_path / "arena.json").write_text(json.dumps(arena_meta), encoding="utf-8")

    sim = Sim("", n_sims=6, n_cars=2, tick_skip=12, seed=5, mode="rumble", arena_path=str(tmp_path))
    try:
        # Rumble powerups charge normally on custom map
        st0 = sim.export()
        assert st0.powerup is not None and (st0.powerup == 0).all()
        zero = torch.zeros_like(sim.controls)
        for _ in range(105):  # 10.5s -> powerups granted
            sim.step(zero)
        assert (sim.export().powerup >= 1).all()

        # Left goal box (sims 0..1), right goal box (sims 2..3), center divider (sims 4..5)
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[0:2, 0], s[0:2, 1], s[0:2, 2], s[0:2, 4] = -1200.0, 4150.0, 200.0, 2000.0
        s[2:4, 0], s[2:4, 1], s[2:4, 2], s[2:4, 4] =  1200.0, 4150.0, 200.0, 2000.0
        s[4:6, 0], s[4:6, 1], s[4:6, 2], s[4:6, 4] =     0.0, 4150.0, 200.0, 2000.0
        sim.set_state(s)
        g_tot = torch.zeros(6, dtype=torch.int32, device="cuda")
        for _ in range(4):
            g = sim.step(zero)
            g_tot = torch.where(g_tot == 0, g, g_tot)
        assert (g_tot[0:4] == 1).all(), f"Both Double Goal orange boxes should score, got {g_tot[0:4]}"
        assert (g_tot[4:6] == 0).all(), f"Center divider between boxes must not score, got {g_tot[4:6]}"
    finally:
        sim.close()


# ------------------------------------------------------------------ 3. Match Clock, 0-Second Rule & Overtime
@CUDA_REQUIRED
def test_match_clock_disabled_by_default(meshes):
    """Default match_length_s=0.0 keeps all match tensors None and 100% identical v3.0 behavior."""
    a = Sim(meshes, n_sims=16, n_cars=2, tick_skip=8, seed=11)
    b = Sim(meshes, n_sims=16, n_cars=2, tick_skip=8, seed=11, match_length_s=0.0)
    try:
        st = a.export()
        assert st.time_remaining is None
        assert st.blue_score is None
        assert st.orange_score is None
        assert st.is_overtime is None
        assert st.match_ended is None
        ctl = torch.zeros_like(a.controls)
        ctl[..., 0] = 1.0
        for _ in range(20):
            assert torch.equal(a.step(ctl), b.step(ctl))
            assert torch.equal(a.export().ball_pos, b.export().ball_pos)
    finally:
        a.close()
        b.close()


@CUDA_REQUIRED
def test_match_clock_kickoff_pause_and_countdown(meshes):
    """Clock stays paused at kickoff until ball moves, then counts down at 120 Hz."""
    sim = Sim(meshes, n_sims=8, n_cars=2, tick_skip=6, seed=3, match_length_s=10.0)
    try:
        st0 = sim.export()
        assert torch.allclose(st0.time_remaining, torch.full((8,), 10.0, device="cuda"))
        assert (st0.blue_score == 0).all() and (st0.orange_score == 0).all()
        assert (st0.is_overtime == 0).all() and (st0.match_ended == 0).all()

        # Idle cars on kickoff -> ball never moves -> clock stays paused at 10.0s!
        zero = torch.zeros_like(sim.controls)
        for _ in range(20):  # 1.0s
            sim.step(zero)
        assert torch.allclose(sim.view().time_remaining, torch.full((8,), 10.0, device="cuda"))

        # Move ball on sims 0..3 only -> only sims 0..3 start counting down!
        s = sim.state.clone()
        s[:4, 3] = 500.0
        sim.set_state(s)
        for _ in range(20):  # 120 ticks = exactly 1.0s
            sim.step(zero)
        tr = sim.view().time_remaining
        assert torch.allclose(tr[:4], torch.full((4,), 9.0, device="cuda"), atol=1e-3), f"got {tr[:4]}"
        assert torch.allclose(tr[4:], torch.full((4,), 10.0, device="cuda"), atol=1e-5), f"got {tr[4:]}"
    finally:
        sim.close()


@CUDA_REQUIRED
def test_zero_second_keepup_and_floor_touch_end(meshes):
    """When regulation hits 0:00 with scores differing, match stays alive while ball is airborne and ends on floor touch."""
    sim = Sim(meshes, n_sims=8, n_cars=2, tick_skip=4, seed=7, match_length_s=5.0)
    try:
        zero = torch.zeros_like(sim.controls)
        # First score a real Blue goal so blue_score = 1, orange_score = 0
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 1], s[:, 2], s[:, 4] = 4950.0, 250.0, 3000.0
        sim.set_state(s)
        scored = False
        for _ in range(10):
            if (sim.step(zero) == 1).all():
                scored = True
                break
        assert scored
        st = sim.export()
        assert (st.blue_score == 1).all() and (st.orange_score == 0).all()
        assert (st.match_ended == 0).all() and (st.is_overtime == 0).all()

        # Put ball high in the air with 0.25s left on clock so clock hits 0:00 while ball is still airborne
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 2] = 1500.0
        s[:, 5] = 300.0
        sim.set_state(s)
        sim.set_match_state(time_remaining=torch.full((8,), 0.25, device="cuda"))

        # Step 0.5s (15 steps of 4 ticks = 60 ticks): clock is 0.0, ball is still airborne (z > 500) -> match MUST stay alive!
        for _ in range(15):
            sim.step(zero)
        st_air = sim.export()
        assert (st_air.time_remaining == 0.0).all()
        assert (st_air.ball_pos[:, 2] > 500.0).all()
        assert (st_air.match_ended == 0).all(), "0-second rule: match must stay alive while ball is airborne"
        assert (st_air.is_overtime == 0).all()

        # Continue stepping until ball touches floor -> match ends!
        ended = False
        for _ in range(150):
            sim.step(zero)
            st = sim.export()
            if (st.match_ended == 1).all():
                ended = True
                break
        assert ended, "Match must end when ball touches floor at 0:00 with differing scores"
        assert (st.is_overtime == 0).all()
        assert (st.blue_score == 1).all() and (st.orange_score == 0).all()

        # Masked reset resets ONLY masked arenas (clock, scores, overtime, match_ended)
        half = torch.arange(8, device="cuda") < 4
        st_rst = sim.reset(half)
        assert torch.allclose(st_rst.time_remaining[half], torch.full((4,), 5.0, device="cuda"))
        assert (st_rst.blue_score[half] == 0).all() and (st_rst.orange_score[half] == 0).all()
        assert (st_rst.match_ended[half] == 0).all() and (st_rst.is_overtime[half] == 0).all()
        assert (st_rst.match_ended[~half] == 1).all() and (st_rst.blue_score[~half] == 1).all()
    finally:
        sim.close()


@CUDA_REQUIRED
def test_tied_zero_second_to_overtime_and_golden_goal(meshes):
    """Tied at 0:00 -> floor touch enters overtime + kickoff reset -> floor touch in OT does not end -> next goal ends match."""
    sim = Sim(meshes, n_sims=8, n_cars=2, tick_skip=4, seed=13, match_length_s=5.0)
    try:
        zero = torch.zeros_like(sim.controls)
        # Tied 0-0, ball high in air with 0.2s remaining
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 0], s[:, 1], s[:, 2], s[:, 5] = 800.0, 900.0, 1200.0, 100.0
        sim.set_state(s)
        sim.set_match_state(time_remaining=torch.full((8,), 0.20, device="cuda"))

        # Pass 0:00 while airborne -> not yet in overtime
        for _ in range(10):  # 0.33s
            sim.step(zero)
        st_air = sim.export()
        assert (st_air.time_remaining == 0.0).all()
        assert (st_air.ball_pos[:, 2] > 400.0).all()
        assert (st_air.is_overtime == 0).all() and (st_air.match_ended == 0).all()

        # Wait until ball touches floor -> enters overtime and resets to kickoff!
        entered_ot = False
        for _ in range(150):
            sim.step(zero)
            st = sim.export()
            if (st.is_overtime == 1).all():
                entered_ot = True
                break
        assert entered_ot, "Tied 0:00 floor touch must trigger overtime"
        assert (st.match_ended == 0).all()
        assert torch.allclose(st.ball_pos[:, :2], torch.zeros(8, 2, device="cuda"), atol=1.0), "OT entry must reset to kickoff"

        # Floor touch during overtime must NOT end the match
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 2] = 93.15
        s[:, 3] = 200.0  # rolling on floor
        sim.set_state(s)
        for _ in range(20):
            sim.step(zero)
        st_ot = sim.export()
        assert (st_ot.is_overtime == 1).all() and (st_ot.match_ended == 0).all()

        # Sudden-death golden goal by Orange (-Y goal) -> increments orange_score and sets match_ended=1!
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 1], s[:, 2], s[:, 4] = -4950.0, 250.0, -3000.0
        sim.set_state(s)
        golden = False
        for _ in range(10):
            g = sim.step(zero)
            if (g == 2).all():
                golden = True
                break
        assert golden
        st_end = sim.export()
        assert (st_end.orange_score == 1).all() and (st_end.blue_score == 0).all()
        assert (st_end.is_overtime == 1).all() and (st_end.match_ended == 1).all()

        # Subsequent steps stay frozen (goal=0, score unchanged) until reset
        g_after = sim.step(zero)
        assert (g_after == 0).all()
        assert (sim.view().orange_score == 1).all() and (sim.view().match_ended == 1).all()
    finally:
        sim.close()


@CUDA_REQUIRED
def test_zero_second_equalizer_enters_overtime(meshes):
    """Scoring a 0-second equalizer while trailing 0-1 ties the game at 1-1 and starts sudden-death overtime."""
    sim = Sim(meshes, n_sims=4, n_cars=2, tick_skip=4, seed=19, match_length_s=5.0)
    try:
        zero = torch.zeros_like(sim.controls)
        # Orange leads 1-0, clock at 0.0, ball flying airborne into Orange goal (+Y)
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 1], s[:, 2], s[:, 4] = 4900.0, 300.0, 3000.0
        sim.set_state(s)
        sim.set_match_state(
            time_remaining=torch.zeros(4, device="cuda"),
            blue_score=torch.zeros(4, dtype=torch.int32, device="cuda"),
            orange_score=torch.ones(4, dtype=torch.int32, device="cuda"),
        )
        scored = False
        for _ in range(10):
            if (sim.step(zero) == 1).all():
                scored = True
                break
        assert scored
        st = sim.export()
        assert (st.blue_score == 1).all() and (st.orange_score == 1).all()
        assert (st.is_overtime == 1).all() and (st.match_ended == 0).all()
    finally:
        sim.close()


@CUDA_REQUIRED
def test_match_clock_with_transition(meshes):
    """transition() updates scores/clock properly and resets full match state when match_ended triggers."""
    sim = Sim(meshes, n_sims=4, n_cars=2, tick_skip=4, seed=23, match_length_s=2.0)
    try:
        zero = torch.zeros_like(sim.controls)
        # Shoot a goal during transition -> done=1, blue_score increments to 1, match continues
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 1], s[:, 2], s[:, 4] = 4950.0, 250.0, 3000.0
        sim.set_state(s)
        for _ in range(8):
            g, d = sim.transition(zero)
            if (g == 1).all():
                break
        assert (g == 1).all() and (d == 1).all()
        assert (sim.view().blue_score == 1).all() and (sim.view().match_ended == 0).all()

        # Run down remaining clock on floor -> match ends -> transition sets done=2 and resets match for next episode
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 2], s[:, 3] = 93.15, 200.0
        sim.set_state(s)
        sim.set_match_state(time_remaining=torch.full((4,), 0.05, device="cuda"))
        done_seen = False
        for _ in range(10):
            g, d = sim.transition(zero)
            if (d == 2).all():
                done_seen = True
                break
        assert done_seen, "Match end via 0-second floor touch must signal done=2 in transition()"
        assert (sim.view().blue_score == 0).all()
        assert torch.allclose(sim.view().time_remaining, torch.full((4,), 2.0, device="cuda"))
    finally:
        sim.close()
