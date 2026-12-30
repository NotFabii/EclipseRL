"""Comprehensive GPU tests for EclipseRL v3.0 Extra Modes & Mutators.

Covers all 6 modes (soccar, heatseeker, hoops, snowday, dropshot, rumble), all 9 mutators,
all 11 Rumble powerups, procedural Hoops/Dropshot geometry out of the box with only soccar meshes,
bit-exact determinism, and zero NaNs/Infs under stress on GPU.
"""
from __future__ import annotations

import pytest
import torch

from eclipse_rl.env import LookupTableAction
from eclipse_rl.sim import (
    CAR_W,
    DEMO_DISABLED,
    DEMO_NORMAL,
    DEMO_ON_CONTACT,
    DROPSHOT_TILE_POSITIONS,
    DROPSHOT_TILES,
    MODES,
    PWR_BOOT,
    PWR_DISRUPTOR,
    PWR_FREEZER,
    PWR_GRAPPLE,
    PWR_HAYMAKER,
    PWR_MAGNET,
    PWR_NONE,
    PWR_PLUNGER,
    PWR_POWER_HITTER,
    PWR_SPIKES,
    PWR_SWAPPER,
    PWR_TORNADO,
    Mutators,
    Sim,
    SimConfig,
)


def _rand_controls(sim: Sim, table: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    return table[torch.randint(0, len(table), (sim.n_sims, sim.n_cars), device="cuda", generator=gen)]


def _set_car(s: torch.Tensor, car_idx: int, pos, vel=(0, 0, 0), fwd=(0, 1, 0), up=(0, 0, 1),
             boost=33.3, on_ground=1.0, team=0.0, supersonic=0.0):
    k = 9 + car_idx * CAR_W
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
    s[:, k + 21] = supersonic


# ------------------------------------------------------------------ 1. All 6 modes stress + zero NaNs + determinism
@pytest.mark.parametrize("mode", ["soccar", "heatseeker", "hoops", "snowday", "dropshot", "rumble"])
def test_all_modes_stress_and_determinism(meshes, mode):
    """Every mode steps 150 steps (1200 ticks = 10s) with random controls, zero NaNs, and bit-exact determinism."""
    n = 64
    table = LookupTableAction().table
    gen = torch.Generator("cuda").manual_seed(42)
    a = Sim(meshes, n, n_cars=4, tick_skip=8, seed=7, mode=mode)
    b = Sim(meshes, n, n_cars=4, tick_skip=8, seed=7, mode=mode)
    try:
        for step_idx in range(150):
            ctl = _rand_controls(a, table, gen)
            if mode == "rumble":
                use_item = (torch.rand((n, 4), device="cuda", generator=gen) > 0.85).float().unsqueeze(-1)
                ctl = torch.cat([ctl, use_item], dim=-1)
            ga, da = a.transition(ctl, max_ticks=600)
            gb, db = b.transition(ctl, max_ticks=600)
            assert torch.equal(ga, gb), f"{mode} goal mismatch at step {step_idx}"
            assert torch.equal(da, db), f"{mode} done mismatch at step {step_idx}"
            assert torch.equal(a.state, b.state), f"{mode} state mismatch at step {step_idx}"
            assert torch.isfinite(a.state).all(), f"{mode} NaN/Inf in state at step {step_idx}"
            assert torch.isfinite(a.final_state).all(), f"{mode} NaN/Inf in final_state at step {step_idx}"
            if mode == "dropshot":
                assert torch.equal(a.tiles, b.tiles)
                assert ((a.tiles >= 0) & (a.tiles <= 2)).all()
            elif mode == "rumble":
                assert torch.equal(a.powerup, b.powerup)
                assert torch.isfinite(a.powerup_timer).all()
                assert ((a.powerup >= 0) & (a.powerup <= 11)).all()
        # Masked reset works cleanly
        mask = torch.arange(n, device="cuda") < (n // 2)
        st = a.reset(mask)
        assert torch.isfinite(a.state).all()
        if mode == "dropshot":
            assert (st.tiles[mask] == 0).all()
    finally:
        a.close()
        b.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mode", ["hoops", "dropshot"])
def test_procedural_modes_work_without_mode_cmf(meshes, tmp_path, mode):
    """Hoops and Dropshot work out of the box with procedural geometry even when folder has no .cmf files."""
    _ = meshes  # require built GPU simulator environment
    sim = Sim(str(tmp_path), 16, n_cars=2, tick_skip=8, seed=1, mode=mode)
    try:
        ctl = torch.zeros(16, 2, 8, device="cuda")
        ctl[..., 0] = 1.0
        for _ in range(30):
            sim.step(ctl)
        st = sim.export()
        assert torch.isfinite(sim.state).all()
        assert (st.car_pos[..., 2] >= -5.0).all()
    finally:
        sim.close()


# ------------------------------------------------------------------ 2. All 9 Mutators
def test_mutator_gravity(meshes):
    """Low gravity falls slower, high gravity falls faster, positive gravity floats upward."""
    low = Sim(meshes, 8, 2, tick_skip=8, mutators=Mutators(gravity=-200.0))
    std = Sim(meshes, 8, 2, tick_skip=8, mutators=Mutators(gravity=-650.0))
    pos = Sim(meshes, 8, 2, tick_skip=8, mutators=Mutators(gravity=+300.0))
    try:
        for sim in (low, std, pos):
            s = sim.state.clone()
            s[:, 0:9] = 0.0
            s[:, 2] = 1000.0
            sim.set_state(s)
            for _ in range(6):
                sim.step(torch.zeros_like(sim.controls))
            sim.export()
        z_low = low.view().ball_pos[0, 2].item()
        z_std = std.view().ball_pos[0, 2].item()
        z_pos = pos.view().ball_pos[0, 2].item()
        assert z_pos > 1020.0, f"positive gravity should lift ball, got z={z_pos}"
        assert z_low > z_std + 20.0, f"low gravity ({z_low}) should stay higher than std ({z_std})"
    finally:
        low.close()
        std.close()
        pos.close()


def test_mutator_ball_radius_and_restitution_and_max_speed(meshes):
    """Custom ball_radius, ball_restitution, and ball_max_speed alter resting height, bounce, and speed cap."""
    small = Sim(meshes, 8, 2, tick_skip=8, mutators=Mutators(ball_radius=55.0))
    big = Sim(meshes, 8, 2, tick_skip=8, mutators=Mutators(ball_radius=130.0))
    dead = Sim(meshes, 8, 2, tick_skip=4, mutators=Mutators(ball_restitution=0.05))
    bouncy = Sim(meshes, 8, 2, tick_skip=4, mutators=Mutators(ball_restitution=1.15))
    capped = Sim(meshes, 8, 2, tick_skip=1, mutators=Mutators(ball_max_speed=1500.0))
    try:
        assert small.view().ball_pos[0, 2].item() < 65.0
        assert big.view().ball_pos[0, 2].item() > 125.0

        # Bounce height comparison from drop at z=800
        for sim in (dead, bouncy):
            s = sim.state.clone()
            s[:, 0:9] = 0.0
            s[:, 2] = 800.0
            s[:, 5] = -500.0
            sim.set_state(s)
        dead_max_after = 0.0
        bouncy_max_after = 0.0
        for step in range(45):
            dead.step(torch.zeros_like(dead.controls))
            bouncy.step(torch.zeros_like(bouncy.controls))
            dead.export()
            bouncy.export()
            if step >= 18:
                dead_max_after = max(dead_max_after, dead.view().ball_pos[0, 2].item())
                bouncy_max_after = max(bouncy_max_after, bouncy.view().ball_pos[0, 2].item())
        assert bouncy_max_after > dead_max_after + 350.0, f"bouncy={bouncy_max_after}, dead={dead_max_after}"

        # Ball max speed cap
        s = capped.state.clone()
        s[:, 0:9] = 0.0
        s[:, 2] = 500.0
        s[:, 4] = 4000.0
        capped.set_state(s)
        capped.step(torch.zeros_like(capped.controls))
        spd = capped.export().ball_vel[0].norm().item()
        assert spd <= 1505.0, f"expected speed <= 1500, got {spd}"
    finally:
        for sim in (small, big, dead, bouncy, capped):
            sim.close()


def test_mutator_boost_and_car_max_speed(meshes):
    """boost_strength, boost_recharge, infinite_boost, car_max_speed, and live set_mutators all work."""
    strong = Sim(meshes, 8, 2, tick_skip=8, config=SimConfig(mutators=Mutators(boost_strength=2.5, infinite_boost=True, car_max_speed=3200.0)))
    weak = Sim(meshes, 8, 2, tick_skip=8, mutators=Mutators(boost_strength=0.4, car_max_speed=1200.0))
    rech = Sim(meshes, 8, 2, tick_skip=8, mutators=Mutators(boost_recharge=25.0))
    try:
        for sim in (strong, weak, rech):
            s = sim.state.clone()
            s[:, 0:9] = 0.0
            s[:, 0] = 3000.0
            s[:, 2] = 93.15
            _set_car(s, 0, (-1000, -3500, 17.01), boost=100.0 if sim is strong else 50.0, team=0.0)
            _set_car(s, 1, (1000, 3500, 17.01), fwd=(0, -1, 0), boost=10.0, team=1.0)
            sim.set_state(s)

        boost_ctl = torch.zeros(8, 2, 8, device="cuda")
        boost_ctl[:, 0, 0] = 1.0
        boost_ctl[:, 0, 6] = 1.0
        for _ in range(30):
            strong.step(boost_ctl)
            weak.step(boost_ctl)
            rech.step(torch.zeros_like(boost_ctl))
        st_s = strong.export()
        st_w = weak.export()
        st_r = rech.export()

        spd_s = st_s.car_vel[0, 0].norm().item()
        spd_w = st_w.car_vel[0, 0].norm().item()
        assert spd_s > 2600.0 and spd_s <= 3210.0, f"strong car_max_speed=3200 got {spd_s}"
        assert spd_w <= 1210.0, f"weak car_max_speed=1200 got {spd_w}"
        assert st_s.boost[0, 0].item() >= 99.9, "infinite_boost should never drain"
        assert st_r.boost[0, 1].item() > 50.0, f"boost_recharge=25/s over 2s from 10 should exceed 50, got {st_r.boost[0, 1].item()}"

        # Live set_mutators changes car_max_speed cap cleanly
        strong.set_mutators(Mutators(car_max_speed=1400.0, infinite_boost=True))
        strong.step(boost_ctl)
        assert strong.export().car_vel[0, 0].norm().item() <= 1410.0
    finally:
        strong.close()
        weak.close()
        rech.close()


def test_mutator_demo_modes(meshes):
    """demo_mode=1 demolishes on slow contact; demo_mode=2 prevents supersonic demos; demo_mode=0 normal."""
    def run_collision(demo_mode: int, speed: float) -> bool:
        sim = Sim(meshes, 4, 2, tick_skip=1, mutators=Mutators(demo_mode=demo_mode))
        try:
            s = sim.state.clone()
            s[:, 0:9] = 0.0
            s[:, 0] = 3000.0
            s[:, 2] = 93.15
            sup = 1.0 if speed >= 2200.0 else 0.0
            _set_car(s, 0, (0, -250, 17.01), vel=(0, speed, 0), fwd=(0, 1, 0), team=0.0, supersonic=sup)
            _set_car(s, 1, (0, 250, 17.01), vel=(0, 0, 0), fwd=(0, -1, 0), team=1.0, supersonic=0.0)
            sim.set_state(s)
            ctl = torch.zeros(4, 2, 8, device="cuda")
            ctl[:, 0, 0] = 1.0
            ctl[:, 0, 6] = 1.0 if sup else 0.0
            demoed = False
            for _ in range(90):
                sim.step(ctl)
                if (sim.export().is_demoed[:, 1] > 0.5).any():
                    demoed = True
                    break
            return demoed
        finally:
            sim.close()

    assert run_collision(DEMO_ON_CONTACT, 700.0), "DEMO_ON_CONTACT must demo on slow contact"
    assert not run_collision(DEMO_NORMAL, 700.0), "DEMO_NORMAL must NOT demo at 700 uu/s"
    assert run_collision(DEMO_NORMAL, 2250.0), "DEMO_NORMAL must demo at supersonic speed"
    assert not run_collision(DEMO_DISABLED, 2250.0), "DEMO_DISABLED must NOT demo even at supersonic speed"


# ------------------------------------------------------------------ 3. Heatseeker
def test_heatseeker_homing_escalation_and_backboard(meshes):
    """Heatseeker tracks target_team, homes toward opponent goal, escalates speed, and flips on backboard."""
    sim = Sim(meshes, 8, 2, tick_skip=4, seed=3, mode="heatseeker")
    try:
        st0 = sim.export()
        assert st0.target_team is not None
        assert (st0.target_team == -1).all()

        # Place Blue car right behind ball driving into it -> targets Orange goal (+Y, target_team=1)
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 1] = -200.0
        s[:, 2] = 93.15
        _set_car(s, 0, (0, -450, 17.01), vel=(0, 1600, 0), fwd=(0, 1, 0), team=0.0)
        _set_car(s, 1, (2500, 3500, 17.01), fwd=(0, -1, 0), team=1.0)  # out of the way
        sim.set_state(s)

        ctl = torch.zeros(8, 2, 8, device="cuda")
        ctl[:, 0, 0] = 1.0
        ctl[:, 0, 6] = 1.0
        hit_target = False
        scored_blue = False
        for _ in range(120):
            g = sim.step(ctl)
            st = sim.export()
            if (st.target_team == 1).all():
                hit_target = True
            if (g == 1).all():
                scored_blue = True
                break
        assert hit_target, "Blue hit should set heatseeker target_team=1 (Orange goal)"
        assert scored_blue, "Homing ball should curve into Orange goal (+Y) and score"
        assert (sim.export().target_team == -1).all(), "Goal reset should clear target_team to -1"

        # Test backboard bounce flips target_team (1 -> 0) and escalates speed
        s2 = sim.state.clone()
        s2[:, 0:9] = 0.0
        # Blue car taps ball high & wide toward Orange backboard (x=2200, z=900, y=4200)
        s2[:, 0], s2[:, 1], s2[:, 2] = 2200.0, 4000.0, 900.0
        _set_car(s2, 0, (2200, 3780, 900), vel=(0, 1800, 0), fwd=(0, 1, 0), on_ground=0.0, team=0.0)
        _set_car(s2, 1, (-2500, -3500, 17.01), fwd=(0, 1, 0), team=1.0)
        sim.set_state(s2)
        saw_one = False
        flipped_to_zero = False
        speed_before_flip = 0.0
        speed_after_flip = 0.0
        after_steps = 0
        for _ in range(110):
            sim.step(torch.zeros_like(ctl))
            st = sim.export()
            tt = st.target_team[0].item()
            spd = st.ball_vel[0].norm().item()
            if tt == 1:
                saw_one = True
                speed_before_flip = max(speed_before_flip, spd)
            elif saw_one and tt == 0:
                flipped_to_zero = True
                speed_after_flip = max(speed_after_flip, spd)
                after_steps += 1
                if after_steps >= 25:
                    break
        assert saw_one, "Should acquire target_team=1 on initial blue touch"
        assert flipped_to_zero, "Backboard bounce off Orange wall should flip target_team to 0 (Blue goal)"
        assert speed_after_flip > 2700.0, f"Expected escalated homing speed > 2700 after backboard bounce, got {speed_after_flip}"
    finally:
        sim.close()


# ------------------------------------------------------------------ 4. Hoops
def test_hoops_popup_bounds_bounce_and_vertical_goal(meshes):
    """Hoops has pop-up kickoff, tighter court bounds, higher bounce, and downward-only through-hoop goals."""
    hoops = Sim(meshes, 8, 2, tick_skip=4, seed=5, mode="hoops")
    soccar = Sim(meshes, 8, 2, tick_skip=4, seed=5, mode="soccar")
    try:
        # 1. Pop-up kickoff & court bounds
        st0 = hoops.export()
        assert st0.ball_vel[0, 2].item() > 800.0, f"Hoops kickoff should pop ball upward, got vz={st0.ball_vel[0, 2].item()}"
        assert (st0.car_pos[..., 0].abs() < 2966.0).all()
        assert (st0.car_pos[..., 1].abs() < 3581.0).all()

        # 2. Hoops ball bounce matches real 120 Hz RL restitution (0.600) with larger radius (96.38 vs 91.25 uu)
        for sim in (hoops, soccar):
            s = sim.state.clone()
            s[:, 0:9] = 0.0
            s[:, 2] = 600.0
            s[:, 5] = -500.0
            sim.set_state(s)
        h_bounced, s_bounced = False, False
        h_max, s_max = 0.0, 0.0
        for _ in range(85):
            hoops.step(torch.zeros_like(hoops.controls))
            soccar.step(torch.zeros_like(soccar.controls))
            hoops.export()
            soccar.export()
            if hoops.view().ball_vel[0, 2].item() > 50.0:
                h_bounced = True
            if soccar.view().ball_vel[0, 2].item() > 50.0:
                s_bounced = True
            if h_bounced:
                h_max = max(h_max, hoops.view().ball_pos[0, 2].item())
            if s_bounced:
                s_max = max(s_max, soccar.view().ball_pos[0, 2].item())
        assert h_bounced and s_bounced
        assert h_max > s_max and abs(h_max - s_max) < 15.0, (
            f"Hoops ball should match RL 0.600 restitution with larger radius ({h_max} vs {s_max})"
        )

        # 3. Downward-through-hoop scores (Blue on +Y hoop, Orange on -Y hoop)
        s = hoops.state.clone()
        s[:, 0:9] = 0.0
        s[:4, 1], s[:4, 2], s[:4, 5] = 3232.0, 420.0, -700.0     # falling into Orange hoop (+Y) -> Blue scores (1)
        s[4:, 1], s[4:, 2], s[4:, 5] = -3232.0, 420.0, -700.0    # falling into Blue hoop (-Y) -> Orange scores (2)
        hoops.set_state(s)
        g_tot = torch.zeros(8, dtype=torch.int32, device="cuda")
        for _ in range(15):
            g = hoops.step(torch.zeros_like(hoops.controls))
            g_tot = torch.where(g_tot == 0, g, g_tot)
        assert (g_tot[:4] == 1).all(), f"Expected blue goals on +Y hoop, got {g_tot[:4]}"
        assert (g_tot[4:] == 2).all(), f"Expected orange goals on -Y hoop, got {g_tot[4:]}"

        # 4. Upward motion inside hoop does NOT score
        s2 = hoops.state.clone()
        s2[:, 0:9] = 0.0
        s2[:, 1], s2[:, 2], s2[:, 5] = 3232.0, 260.0, +700.0
        hoops.set_state(s2)
        g_up = hoops.step(torch.zeros_like(hoops.controls))
        assert (g_up == 0).all(), f"Upward motion through hoop must NOT score, got {g_up}"

        # 5. Ground shot into outer net skirt does NOT score horizontally
        s3 = hoops.state.clone()
        s3[:, 0:9] = 0.0
        s3[:, 1], s3[:, 2], s3[:, 4] = 2400.0, 97.0, 2000.0
        hoops.set_state(s3)
        for _ in range(25):
            g_gnd = hoops.step(torch.zeros_like(hoops.controls))
            assert (g_gnd == 0).all(), "Ground shot into Hoops net skirt must NOT score"
    finally:
        hoops.close()
        soccar.close()


# ------------------------------------------------------------------ 5. Snowday
def test_snowday_puck_physics(meshes):
    """Snowday puck has low profile height, low bounce, upright angular stability, and ice slide."""
    snow = Sim(meshes, 8, 2, tick_skip=4, seed=9, mode="snowday")
    soc = Sim(meshes, 8, 2, tick_skip=4, seed=9, mode="soccar")
    try:
        # 1. Low-profile resting height (~31.75 uu vs 93.15 uu)
        assert snow.view().ball_pos[0, 2].item() < 40.0
        assert soc.view().ball_pos[0, 2].item() > 90.0

        # 2. Low bounce + upright torque stability
        s_snow = snow.state.clone()
        s_snow[:, 0:9] = 0.0
        s_snow[:, 2] = 600.0
        s_snow[:, 5] = -500.0
        s_snow[:, 6], s_snow[:, 7], s_snow[:, 8] = 5.0, -5.0, 4.0  # tumble + yaw spin
        snow.set_state(s_snow)

        s_soc = soc.state.clone()
        s_soc[:, 0:9] = 0.0
        s_soc[:, 2] = 600.0
        s_soc[:, 5] = -500.0
        soc.set_state(s_soc)

        snow_bounced, soc_bounced = False, False
        snow_bounce_z, soc_bounce_z = 0.0, 0.0
        for _ in range(85):
            snow.step(torch.zeros_like(snow.controls))
            soc.step(torch.zeros_like(soc.controls))
            snow.export()
            soc.export()
            if snow.view().ball_vel[0, 2].item() > 20.0:
                snow_bounced = True
            if soc.view().ball_vel[0, 2].item() > 50.0:
                soc_bounced = True
            if snow_bounced:
                snow_bounce_z = max(snow_bounce_z, snow.view().ball_pos[0, 2].item())
            if soc_bounced:
                soc_bounce_z = max(soc_bounce_z, soc.view().ball_pos[0, 2].item())
        assert snow_bounced and soc_bounced
        assert snow_bounce_z < 80.0 and soc_bounce_z > snow_bounce_z + 200.0, f"snow={snow_bounce_z}, soc={soc_bounce_z}"
        ang = snow.view().ball_ang[0]
        assert abs(ang[0].item()) < 0.05 and abs(ang[1].item()) < 0.05, f"puck tumble should damp out, got {ang}"
        assert abs(ang[2].item()) > 1.0, f"puck yaw spin should persist, got {ang[2].item()}"

        # 3. Puck scores in Soccar goal
        s_goal = snow.state.clone()
        s_goal[:, 0:9] = 0.0
        s_goal[:, 1], s_goal[:, 2], s_goal[:, 4] = 4800.0, 32.0, 2500.0
        snow.set_state(s_goal)
        scored = False
        for _ in range(15):
            if (snow.step(torch.zeros_like(snow.controls)) == 1).all():
                scored = True
                break
        assert scored, "Snowday puck should score in +Y goal"
    finally:
        snow.close()
        soc.close()


# ------------------------------------------------------------------ 6. Dropshot
def test_dropshot_tiles_charge_damage_and_hole_goal(meshes):
    """Dropshot exposes 140 hex tiles, charges ball on car touches, damages/breaks tiles on bounce, scores through holes."""
    sim = Sim(meshes, 8, 2, tick_skip=4, seed=11, mode="dropshot")
    try:
        st = sim.export()
        assert st.tiles is not None and st.tiles.shape == (8, DROPSHOT_TILES) and st.tiles.dtype == torch.uint8
        assert DROPSHOT_TILE_POSITIONS.shape == (DROPSHOT_TILES, 2)
        assert (st.tiles == 0).all()
        assert (st.ball_charge == 0).all()

        # 1. Passive boost recharge (Dropshot = 10 boost/s)
        s = sim.state.clone()
        _set_car(s, 0, (-1000, -2000, 17.01), boost=20.0, team=0.0)
        _set_car(s, 1, (1000, 2000, 17.01), fwd=(0, -1, 0), boost=20.0, team=1.0)
        sim.set_state(s)
        for _ in range(30):  # 1 second
            sim.step(torch.zeros_like(sim.controls))
        assert sim.export().boost[0, 0].item() > 28.0, "Dropshot passive boost recharge should increase boost"

        # 2. Tile damage on bounce (charge 0 -> 1 tile, charge 1 -> ~7 tiles, charge 2 -> ~19 tiles)
        # Pick an interior Orange tile (row 3, center -> index 70 + 36 + 5 = 111)
        tile_idx = 111
        tx, ty = DROPSHOT_TILE_POSITIONS[tile_idx].tolist()
        for charge, expected_min in ((0, 1), (1, 6), (2, 16)):
            sim.reset()
            s = sim.state.clone()
            s[:, 0:9] = 0.0
            s[:, 0], s[:, 1], s[:, 2] = tx, ty, 260.0
            s[:, 5] = -700.0
            _set_car(s, 0, (-2500, -2500, 17.01), team=0.0)
            _set_car(s, 1, (2500, 2500, 17.01), fwd=(0, -1, 0), team=1.0)
            sim.set_state(s)
            sim.set_dropshot_state(
                tiles=torch.zeros(8, DROPSHOT_TILES, dtype=torch.uint8, device="cuda"),
                ball_charge=torch.full((8,), charge, dtype=torch.int32, device="cuda"),
                last_team=torch.zeros(8, dtype=torch.int32, device="cuda"),  # Blue last touched -> damages Orange (+Y)
            )
            for _ in range(15):
                sim.step(torch.zeros_like(sim.controls))
            damaged = int((sim.export().tiles[0] > 0).sum().item())
            assert damaged >= expected_min, f"charge={charge}: expected >= {expected_min} damaged tiles, got {damaged}"

        # 3. Floor-hole goal scoring + tile reset on kickoff + cars do NOT fall through holes
        tiles_hole = torch.zeros(8, DROPSHOT_TILES, dtype=torch.uint8, device="cuda")
        tiles_hole[:, tile_idx] = 2  # broken hole on Orange half (+Y)
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 0], s[:, 1], s[:, 2] = tx, ty, 180.0
        s[:, 5] = -500.0
        # Park Orange car right on top of the broken tile -> must NOT fall through!
        _set_car(s, 0, (-2000, -2000, 17.01), team=0.0)
        _set_car(s, 1, (tx, ty + 220.0, 17.01), fwd=(0, -1, 0), team=1.0)
        sim.set_state(s)
        sim.set_dropshot_state(tiles=tiles_hole)

        scored = False
        for _ in range(30):
            g = sim.step(torch.zeros_like(sim.controls))
            st = sim.export()
            assert (st.car_pos[:, 1, 2] > 0.0).all(), "Cars must NOT fall through broken Dropshot tiles"
            if (g == 1).all():
                scored = True
                break
        assert scored, "Ball falling through broken Orange tile must score for Blue (goal=1)"
        assert (sim.export().tiles == 0).all(), "All 140 Dropshot tiles must reset to 0 after goal"

        # 4. Car touch charges the ball
        sim.reset()
        s = sim.state.clone()
        s[:, 0:9] = 0.0
        s[:, 2] = 102.0
        _set_car(s, 0, (0, -260, 17.01), vel=(0, 2100, 0), fwd=(0, 1, 0), team=0.0)
        _set_car(s, 1, (2000, 2000, 17.01), fwd=(0, -1, 0), team=1.0)
        sim.set_state(s)
        ctl = torch.zeros(8, 2, 8, device="cuda")
        ctl[:, 0, 0] = 1.0
        ctl[:, 0, 6] = 1.0
        max_charge = 0
        for _ in range(25):
            sim.step(ctl)
            max_charge = max(max_charge, int(sim.export().ball_charge[0].item()))
        # Also verify second hard touch reaches charge >= 1
        s2 = sim.state.clone()
        s2[:, 0:9] = 0.0
        s2[:, 2] = 102.0
        _set_car(s2, 0, (0, -240, 17.01), vel=(0, 2200, 0), fwd=(0, 1, 0), team=0.0)
        sim.set_state(s2)
        for _ in range(15):
            sim.step(ctl)
            max_charge = max(max_charge, int(sim.export().ball_charge[0].item()))
        assert max_charge >= 1, f"Hard car touches should charge Dropshot ball to >= 1, got {max_charge}"
    finally:
        sim.close()


# ------------------------------------------------------------------ 7. Rumble (timer + ALL 11 powerups!)
def test_rumble_charge_timer_and_all_11_powerups(meshes):
    """Tests 10s charge timer, distribution across all 11 powerups, 9th control channel, and EVERY powerup's physics."""
    # A. 10-second charge timer grants all 11 powerups across 128 sims
    sim_big = Sim(meshes, 128, 2, tick_skip=12, seed=21, mode="rumble")
    try:
        st0 = sim_big.export()
        assert (st0.powerup == PWR_NONE).all()
        assert torch.allclose(st0.powerup_timer, torch.full_like(st0.powerup_timer, 10.0))
        assert (st0.powerup_active == 0).all()

        zero = torch.zeros(128, 2, 8, device="cuda")
        for _ in range(102):  # 10.2 seconds at 12 ticks/step (0.1s/step)
            sim_big.step(zero)
        st1 = sim_big.export()
        assert (st1.powerup >= 1).all() and (st1.powerup <= 11).all()
        unique_pwrs = set(st1.powerup.cpu().flatten().tolist())
        assert unique_pwrs == set(range(1, 12)), f"Expected all 11 powerups to appear, got {unique_pwrs}"
    finally:
        sim_big.close()

    # B. Test EVERY SINGLE ONE of the 11 powerups' physics effects individually!
    sim = Sim(meshes, 4, 2, tick_skip=4, seed=31, mode="rumble")
    try:
        def setup(ball_pos, ball_vel=(0, 0, 0), c0_pos=(0, -500, 17.01), c0_vel=(0, 0, 0),
                  c1_pos=(0, 500, 17.01), c1_vel=(0, 0, 0), pwr0=PWR_NONE, pwr1=PWR_NONE):
            s = sim.state.clone()
            s[:, 0:3] = torch.tensor(ball_pos, device="cuda", dtype=torch.float32)
            s[:, 3:6] = torch.tensor(ball_vel, device="cuda", dtype=torch.float32)
            s[:, 6:9] = 0.0
            _set_car(s, 0, c0_pos, vel=c0_vel, fwd=(0, 1, 0), team=0.0)
            _set_car(s, 1, c1_pos, vel=c1_vel, fwd=(0, -1, 0), team=1.0)
            sim.set_state(s)
            p = torch.tensor([[pwr0, pwr1]] * 4, dtype=torch.int32, device="cuda")
            t = torch.zeros(4, 2, dtype=torch.float32, device="cuda")
            a = torch.zeros(4, 2, dtype=torch.uint8, device="cuda")
            sim.set_rumble_state(powerup=p, timer=t, active=a)

        trigger0 = torch.tensor([[1, 0]] * 4, dtype=torch.uint8, device="cuda")
        zero8 = torch.zeros(4, 2, 8, device="cuda")

        # 1. SPIKES: attaches ball to car and carries it as car drives forward (via 9th control channel!)
        setup(ball_pos=(0, -340, 100), c0_pos=(0, -500, 17.01), c0_vel=(0, 1200, 0), c1_pos=(2500, 2500, 17.01), pwr0=PWR_SPIKES)
        ctl9 = torch.zeros(4, 2, 9, device="cuda")
        ctl9[:, 0, 0] = 1.0
        ctl9[:, 0, 8] = 1.0  # trigger via 9th control channel!
        sim.step(ctl9)
        assert (sim.export().powerup_active[:, 0] == 1).all()
        ctl9[:, 0, 8] = 0.0
        for _ in range(18):
            sim.step(ctl9)
        st = sim.export()
        dist_spiked = (st.ball_pos[0] - st.car_pos[0, 0]).norm().item()
        assert dist_spiked < 260.0 and st.ball_pos[0, 1].item() > 100.0, f"Spikes failed: dist={dist_spiked}, y={st.ball_pos[0, 1].item()}"

        # 2. PLUNGER: pulls ball toward car 0 (-Y)
        setup(ball_pos=(0, 400, 300), c0_pos=(0, -600, 17.01), c1_pos=(2500, 2500, 17.01), pwr0=PWR_PLUNGER)
        sim.step(zero8, use_item=trigger0)
        for _ in range(10):
            sim.step(zero8)
        assert sim.export().ball_vel[0, 1].item() < -300.0, "Plunger should pull ball strongly toward car (-Y)"

        # 3. HAYMAKER: punches ball away from car 0 (+Y) after spring travel delay and resets to charging
        setup(ball_pos=(0, 0, 200), c0_pos=(0, -600, 17.01), c1_pos=(2500, 2500, 17.01), pwr0=PWR_HAYMAKER)
        sim.step(zero8, use_item=trigger0)
        for _ in range(4):  # ~0.13s covers 600 uu spring travel
            sim.step(zero8)
        st = sim.export()
        assert st.ball_vel[0, 1].item() > 2000.0, f"Haymaker should punch ball +Y, got vy={st.ball_vel[0, 1].item()}"
        assert (st.powerup[:, 0] == PWR_NONE).all() and (st.powerup_timer[:, 0] > 9.0).all()

        # 4. BOOT: kicks opponent car 1 away (+Y) and upward (+Z) after travel delay
        setup(ball_pos=(2500, 0, 93.15), c0_pos=(0, -400, 17.01), c1_pos=(0, 400, 17.01), pwr0=PWR_BOOT)
        sim.step(zero8, use_item=trigger0)
        for _ in range(4):  # ~0.13s covers 800 uu boot travel
            sim.step(zero8)
        st = sim.export()
        assert st.car_vel[0, 1, 1].item() > 1400.0 and st.car_vel[0, 1, 2].item() > 500.0, f"Boot failed: v={st.car_vel[0, 1]}"

        # 5. MAGNET: attracts nearby ball toward car 0 (-Y)
        setup(ball_pos=(0, 200, 250), c0_pos=(0, -500, 17.01), c1_pos=(2500, 2500, 17.01), pwr0=PWR_MAGNET)
        sim.step(zero8, use_item=trigger0)
        for _ in range(12):
            sim.step(zero8)
        assert sim.export().ball_vel[0, 1].item() < -250.0, "Magnet should attract ball toward car"

        # 6. GRAPPLE: reels car 0 rapidly toward ball (+Y, +Z) after rope travel delay
        setup(ball_pos=(0, 1500, 700), c0_pos=(0, -500, 17.01), c1_pos=(2500, 2500, 17.01), pwr0=PWR_GRAPPLE)
        sim.step(zero8, use_item=trigger0)
        for _ in range(14):
            sim.step(zero8)
        st = sim.export()
        assert st.car_vel[0, 0, 1].item() > 1400.0 and st.car_pos[0, 0, 1].item() > -100.0, f"Grapple failed: v={st.car_vel[0, 0]}"

        # 7. DISRUPTOR: forces opponent car 1 to boost forward (-Y) with 100 boost even with zero controls
        setup(ball_pos=(2500, 0, 93.15), c0_pos=(0, -1000, 17.01), c1_pos=(0, 1000, 17.01), pwr0=PWR_DISRUPTOR)
        sim.step(zero8, use_item=trigger0)
        for _ in range(15):
            sim.step(zero8)
        st = sim.export()
        assert st.car_vel[0, 1, 1].item() < -800.0, f"Disruptor should force opponent to boost forward (-Y), got v={st.car_vel[0, 1]}"

        # 8. FREEZER: linearly decelerates mid-air ball over 0.50s zero-g ramp, then holds completely stationary
        setup(ball_pos=(0, 0, 800), ball_vel=(1200, 1200, 500), c0_pos=(-1000, -1000, 17.01), c1_pos=(1500, 1500, 17.01), pwr0=PWR_FREEZER)
        sim.step(zero8, use_item=trigger0)
        for _ in range(17):  # >0.50s ramp completes
            sim.step(zero8)
        z_frozen = sim.export().ball_pos[0, 2].item()
        for _ in range(10):
            sim.step(zero8)
        st = sim.export()
        assert st.ball_vel[0].norm().item() < 1e-3, f"Freezer should hold ball stationary after 0.5s ramp, got vel={st.ball_vel[0]}"
        assert abs(st.ball_pos[0, 2].item() - z_frozen) < 1e-2

        # 9. POWER_HITTER: demolishes opponent on slow contact (700 uu/s)
        setup(ball_pos=(2500, 0, 93.15), c0_pos=(0, -240, 17.01), c0_vel=(0, 700, 0), c1_pos=(0, 240, 17.01), pwr0=PWR_POWER_HITTER)
        sim.step(zero8, use_item=trigger0)
        drive0 = zero8.clone()
        drive0[:, 0, 0] = 1.0
        demoed = False
        for _ in range(25):
            sim.step(drive0)
            if (sim.export().is_demoed[:, 1] > 0.5).all():
                demoed = True
                break
        assert demoed, "Power Hitter must demolish opponent on slow contact"

        # 10. SWAPPER: swaps car 0 and car 1 positions after 0.75s wind-up
        setup(ball_pos=(2500, 0, 93.15), c0_pos=(-1200, -1500, 17.01), c1_pos=(1400, 1600, 17.01), pwr0=PWR_SWAPPER)
        sim.step(zero8, use_item=trigger0)
        for _ in range(24):  # 0.80s > 0.75s wind-up
            sim.step(zero8)
        st = sim.export()
        assert st.car_pos[0, 0, 0].item() > 1000.0 and st.car_pos[0, 0, 1].item() > 1200.0, f"Swapper car 0 pos={st.car_pos[0, 0]}"
        assert st.car_pos[0, 1, 0].item() < -900.0 and st.car_pos[0, 1, 1].item() < -1200.0, f"Swapper car 1 pos={st.car_pos[0, 1]}"

        # 11. TORNADO: lifts and swirls nearby ball and opponent upward inside real 400 uu vortex radius
        setup(ball_pos=(320, 0, 150), c0_pos=(0, 0, 17.01), c1_pos=(-320, 0, 17.01), pwr0=PWR_TORNADO)
        sim.step(zero8, use_item=trigger0)
        for _ in range(25):
            sim.step(zero8)
        st = sim.export()
        assert st.ball_pos[0, 2].item() > 260.0 and st.ball_vel[0].norm().item() > 400.0, f"Tornado ball effect weak: pos={st.ball_pos[0]}, vel={st.ball_vel[0]}"
        assert st.car_pos[0, 1, 2].item() > 60.0, f"Tornado should lift opponent car, got z={st.car_pos[0, 1, 2].item()}"
    finally:
        sim.close()
