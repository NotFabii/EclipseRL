"""120 Hz Real-Rocket-League Extra-Mode Accuracy Regression Tests.

Replays real 120 Hz Rocket League recordings packed in ``tests/data/extra_modes.npz``
across all 5 Extra Modes — Hoops, Dropshot, Snow Day, Heatseeker, and all 11 Rumble
powerups — starting from tick 0 with only recorded controls fed in thereafter.
"""
from __future__ import annotations

import os
from collections import defaultdict

import numpy as np
import pytest
import torch

from eclipse_rl import Sim

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "extra_modes.npz")
SSL_EVERY = 10  # ticks between stored SSL reference positions

RUMBLE_POWERUP_ORDER = (
    "haymaker",
    "boot",
    "plunger",
    "grapple",
    "magnet",
    "spikes",
    "freezer",
    "swapper",
    "disruptor",
    "power_hitter",
    "tornado",
)


@pytest.fixture(scope="module")
def extra_data():
    return np.load(DATA_PATH)


def _has_cmf(folder: str) -> bool:
    return os.path.isdir(folder) and any(name.lower().endswith(".cmf") for name in os.listdir(folder))


def _require_mode_meshes(mesh_dir: str, mode: str) -> None:
    if not mesh_dir or not os.path.isdir(mesh_dir):
        pytest.skip(f"collision mesh folder not found: {mesh_dir!r}")
    if mode in ("hoops", "dropshot"):
        sub = os.path.join(mesh_dir, mode)
        if not _has_cmf(sub):
            pytest.skip(f"{mode} collision meshes (*.cmf) not found in {sub}")
    elif not (_has_cmf(os.path.join(mesh_dir, "soccar")) or _has_cmf(mesh_dir)):
        pytest.skip(f"soccar collision meshes (*.cmf) not found in {mesh_dir}")


def _replay_real_mode(meshes: str, data, mode: str) -> dict[str, dict]:
    """Replay all packed controlled 1v1 clips for `mode` at 120 Hz and return per-clip metrics."""
    modes = data["real_mode"]
    indices = np.nonzero(modes == mode)[0]
    assert len(indices) > 0, f"No packed real clips for mode={mode}"

    steps_all = data["real_steps"].astype(int)
    ends = np.cumsum(steps_all)
    starts_off = ends - steps_all

    results: dict[str, dict] = {}
    for idx in indices:
        name = str(data["real_name"][idx])
        n_steps = int(steps_all[idx])
        s0, s1 = int(starts_off[idx]), int(ends[idx])
        goal_expected = int(data["real_goal_step"][idx])

        dt_arr = data["real_dt"][s0:s1]
        ctrls = data["real_controls"][s0:s1]       # [n_steps, 2, 8]
        real_b = data["real_ball_pos"][s0:s1]      # [n_steps, 3]
        real_c0 = data["real_car0_pos"][s0:s1]     # [n_steps, 3]
        real_bst = data["real_car0_boost"][s0:s1]  # [n_steps]

        sim = Sim(meshes, 1, 2, tick_skip=1, mode=mode)
        try:
            st0 = torch.from_numpy(data["real_start"][idx]).unsqueeze(0).cuda()
            sim.set_state(st0)

            ball_errs = np.empty(n_steps, dtype=np.float32)
            car0_errs = np.empty(n_steps, dtype=np.float32)
            boost_errs = np.empty(n_steps, dtype=np.float32)
            sim_goal_step = -1
            sim_goal_team = 0
            max_ball_spd = 0.0
            final_target_team = -1

            ctrl_gpu = torch.zeros(1, 2, 8, dtype=torch.float32, device="cuda")
            for i in range(n_steps):
                ctrl_gpu[0].copy_(torch.from_numpy(ctrls[i]))
                for _ in range(int(dt_arr[i])):
                    g = int(sim.step(ctrl_gpu)[0].item())
                    if g != 0 and sim_goal_step < 0:
                        sim_goal_step = i + 1
                        sim_goal_team = g
                st = sim.export()
                sb = st.ball_pos[0].cpu().numpy()
                sv = st.ball_vel[0].cpu().numpy()
                sc0 = st.car_pos[0, 0].cpu().numpy()
                sbst = float(st.boost[0, 0].item())
                ball_errs[i] = float(np.linalg.norm(sb - real_b[i]))
                car0_errs[i] = float(np.linalg.norm(sc0 - real_c0[i]))
                boost_errs[i] = abs(sbst - float(real_bst[i]))
                spd = float(np.linalg.norm(sv))
                if spd > max_ball_spd:
                    max_ball_spd = spd
                if st.target_team is not None:
                    final_target_team = int(st.target_team[0].item())

            # For goal-swish clips where the goal triggers right at the end of the fall, step up to 5 extra ticks
            if goal_expected >= 0 and sim_goal_step < 0:
                for extra in range(1, 6):
                    g = int(sim.step(ctrl_gpu)[0].item())
                    if g != 0:
                        sim_goal_step = n_steps + extra
                        sim_goal_team = g
                        break

            results[name] = {
                "steps": n_steps,
                "ball_errs": ball_errs,
                "car0_errs": car0_errs,
                "boost_errs": boost_errs,
                "goal_expected": goal_expected,
                "goal_sim_step": sim_goal_step,
                "goal_sim_team": sim_goal_team,
                "max_ball_spd": max_ball_spd,
                "target_team": final_target_team,
            }
        finally:
            sim.close()

    return results


def _replay_ssl_mode(meshes: str, data, mode: str) -> tuple[list[str], np.ndarray]:
    """Replay all packed 1.0s 2v2 SSL clips for `mode` in one GPU batch; returns (names, ball_err_at_1s)."""
    modes = data["ssl_mode"]
    indices = np.nonzero(modes == mode)[0]
    assert len(indices) > 0, f"No packed SSL clips for mode={mode}"

    names = [str(data["ssl_name"][i]) for i in indices]
    bodies = np.unique(data["ssl_body"][indices])
    assert len(bodies) == 1
    n = len(indices)
    starts = torch.from_numpy(data["ssl_start"][indices]).cuda()
    ctrls = torch.from_numpy(data["ssl_controls"][indices]).cuda()  # [N, 120, 4, 8]
    ref_b = data["ssl_ball_pos"][indices]                           # [N, 12, 3]

    sim = Sim(meshes, n, 4, tick_skip=1, mode=mode, body=int(bodies[0]))
    try:
        sim.set_state(starts)
        err_series = np.zeros((n, ref_b.shape[1]), dtype=np.float32)
        for t in range(ctrls.shape[1]):
            sim.step(ctrls[:, t])
            if (t + 1) % SSL_EVERY == 0:
                k = (t + 1) // SSL_EVERY - 1
                sb = sim.export().ball_pos.cpu().numpy()
                err_series[:, k] = np.linalg.norm(sb - ref_b[:, k], axis=1)
        return names, err_series
    finally:
        sim.close()


def _at(arr: np.ndarray, idx: int) -> float:
    return float(arr[min(idx, len(arr) - 1)])


# ------------------------------------------------------------------ 1. HOOPS
def test_hoops_real_accuracy(meshes, extra_data):
    """Hoops 120 Hz accuracy against real 1v1 controlled scenes (bounce, rim, swish goal) & 2v2 SSL clips."""
    _require_mode_meshes(meshes, "hoops")
    real = _replay_real_mode(meshes, extra_data, "hoops")
    ssl_names, ssl_errs = _replay_ssl_mode(meshes, extra_data, "hoops")
    ssl_1s = ssl_errs[:, -1]

    print("\n[HOOPS 120 Hz Real RL Accuracy]")
    for name, r in real.items():
        be, ce = r["ball_errs"], r["car0_errs"]
        extra = f" | goal={r['goal_sim_step']} (team={r['goal_sim_team']})" if r["goal_expected"] >= 0 else ""
        print(f"  {name:26s}: ball@0.5s={_at(be, 59):5.2f}uu  ball@1.0s={_at(be, 119):5.2f}uu  end={be[-1]:5.2f}uu | car0@1.0s={_at(ce, 119):4.2f}uu{extra}")
    print(f"  SSL 2v2 ({len(ssl_names)} clips, 1.0s): median={np.median(ssl_1s):.2f}uu  max={ssl_1s.max():.2f}uu")

    # Tight regression bounds (~20-25% headroom over measured accuracy)
    assert _at(real["hoops_kickoff_popup"]["ball_errs"], 119) < 0.50
    assert real["hoops_kickoff_popup"]["ball_errs"][-1] < 0.50

    assert _at(real["hoops_ball_floor_wall"]["ball_errs"], 119) < 0.70
    assert real["hoops_ball_floor_wall"]["ball_errs"][-1] < 1.25

    assert _at(real["hoops_rim_and_backboard"]["ball_errs"], 119) < 0.70
    assert real["hoops_rim_and_backboard"]["ball_errs"][-1] < 1.10

    swish = real["hoops_goal_swish"]
    assert swish["ball_errs"].max() < 0.60
    assert swish["goal_sim_team"] == 1
    assert abs(swish["goal_sim_step"] - swish["goal_expected"]) <= 2

    assert _at(real["hoops_car_drive_flip"]["car0_errs"], 119) < 0.60
    assert _at(real["hoops_car_hit_ball"]["ball_errs"], 119) < 52.0
    assert _at(real["hoops_car_hit_ball"]["car0_errs"], 119) < 0.60

    assert float(np.median(ssl_1s)) < 0.80
    assert float(ssl_1s.max()) < 5.50


# ------------------------------------------------------------------ 2. DROPSHOT
def test_dropshot_real_accuracy(meshes, extra_data):
    """Dropshot 120 Hz accuracy against real 1v1 floor/tile smashes, passive boost recharge, & 2v2 SSL clips."""
    _require_mode_meshes(meshes, "dropshot")
    real = _replay_real_mode(meshes, extra_data, "dropshot")
    ssl_names, ssl_errs = _replay_ssl_mode(meshes, extra_data, "dropshot")
    ssl_1s = ssl_errs[:, -1]

    print("\n[DROPSHOT 120 Hz Real RL Accuracy]")
    for name, r in real.items():
        be, bste = r["ball_errs"], r["boost_errs"]
        print(
            f"  {name:30s}: ball@0.5s={_at(be, 59):5.2f}uu  ball@1.0s={_at(be, 119):5.2f}uu  "
            f"end={be[-1]:5.2f}uu | boost_end_err={bste[-1]:.3f} (max={bste.max():.2f})"
        )
    print(f"  SSL 2v2 ({len(ssl_names)} clips, 1.0s): median={np.median(ssl_1s):.2f}uu  max={ssl_1s.max():.2f}uu")

    assert _at(real["dropshot_wall_floor_bounce"]["ball_errs"], 119) < 0.70
    assert real["dropshot_wall_floor_bounce"]["ball_errs"][-1] < 1.25
    # Real RL increments Dropshot passive boost in discrete +1 steps every 12 ticks (0.1s),
    # while EclipseRL integrates smoothly (+10/120 per tick): exact at 0.1s boundaries, <=0.833 mid-step.
    assert float(real["dropshot_wall_floor_bounce"]["boost_errs"][-1]) < 0.10
    assert float(real["dropshot_wall_floor_bounce"]["boost_errs"].max()) < 1.10

    assert _at(real["dropshot_high_smash"]["ball_errs"], 119) < 0.50
    assert real["dropshot_high_smash"]["ball_errs"][-1] < 0.70

    assert _at(real["dropshot_car_hit_and_recharge"]["ball_errs"], 119) < 6.00
    assert real["dropshot_car_hit_and_recharge"]["ball_errs"][-1] < 20.0
    assert float(real["dropshot_car_hit_and_recharge"]["boost_errs"][-1]) < 3.50

    assert float(np.median(ssl_1s)) < 0.70
    assert float(ssl_1s.max()) < 2.20


# ------------------------------------------------------------------ 3. SNOW DAY
def test_snowday_real_accuracy(meshes, extra_data):
    """Snow Day 120 Hz puck accuracy against real floor slide, drop bounce, wall climb, and car-hit clips."""
    _require_mode_meshes(meshes, "soccar")
    real = _replay_real_mode(meshes, extra_data, "snowday")

    print("\n[SNOW DAY 120 Hz Real RL Accuracy]")
    for name, r in real.items():
        be = r["ball_errs"]
        print(f"  {name:26s}: puck@0.5s={_at(be, 59):6.2f}uu  puck@1.0s={_at(be, 119):6.2f}uu  end={be[-1]:6.2f}uu")

    assert _at(real["snowday_puck_slide"]["ball_errs"], 119) < 3.80
    assert real["snowday_puck_slide"]["ball_errs"][-1] < 4.80

    assert _at(real["snowday_puck_drop"]["ball_errs"], 119) < 0.80
    assert real["snowday_puck_drop"]["ball_errs"][-1] < 125.0

    assert _at(real["snowday_puck_wall_bounce"]["ball_errs"], 59) < 3.60
    assert _at(real["snowday_puck_wall_bounce"]["ball_errs"], 119) < 155.0
    assert real["snowday_puck_wall_bounce"]["ball_errs"][-1] < 200.0

    assert _at(real["snowday_car_hit_puck"]["ball_errs"], 59) < 7.00
    assert _at(real["snowday_car_hit_puck"]["ball_errs"], 119) < 185.0


# ------------------------------------------------------------------ 4. HEATSEEKER
def test_heatseeker_real_accuracy(meshes, extra_data):
    """Heatseeker 120 Hz car-touch -> homing curve accuracy over 2.0s against real Rocket League."""
    _require_mode_meshes(meshes, "soccar")
    real = _replay_real_mode(meshes, extra_data, "heatseeker")
    r = real["heatseeker_car_touch_homing"]
    be, ce = r["ball_errs"], r["car0_errs"]

    print("\n[HEATSEEKER 120 Hz Real RL Accuracy]")
    print(
        f"  heatseeker_car_touch_homing: ball@1.0s={_at(be, 119):.2f}uu  @1.5s={_at(be, 179):.2f}uu  "
        f"@2.0s={be[-1]:.2f}uu | car0@1.0s={_at(ce, 119):.2f}uu | max_spd={r['max_ball_spd']:.1f} target_team={r['target_team']}"
    )

    assert _at(be, 119) < 5.50
    assert _at(be, 179) < 5.00
    assert float(be[-1]) < 9.00
    assert _at(ce, 119) < 0.50
    assert r["target_team"] == 1
    assert r["max_ball_spd"] > 2900.0


# ------------------------------------------------------------------ 5. RUMBLE (ALL 11 POWERUPS)
def test_rumble_all_11_powerups_real_accuracy(meshes, extra_data):
    """Rumble 120 Hz accuracy across ALL 11 powerups replayed in parallel against real RL clips."""
    _require_mode_meshes(meshes, "soccar")

    names = extra_data["rumble_name"]
    pwrs = extra_data["rumble_powerup"]
    pwr_ids = extra_data["rumble_powerup_id"].astype(np.int32)
    entities = extra_data["rumble_entity"]
    eval_steps = extra_data["rumble_eval_step"].astype(int)
    steps_arr = extra_data["rumble_steps"].astype(int)
    demo_expected = extra_data["rumble_car1_demo"].astype(int)
    starts = extra_data["rumble_start"]

    ctrls_flat = extra_data["rumble_controls"]
    bpos_flat = extra_data["rumble_ball_pos"]
    c0pos_flat = extra_data["rumble_car0_pos"]
    c1pos_flat = extra_data["rumble_car1_pos"]

    n = len(names)
    max_s = int(steps_arr.max())
    ends = np.cumsum(steps_arr)
    starts_off = ends - steps_arr

    # Build padded [max_s, N, 2, 9] control tensor on CPU once
    ctrls_pad = np.zeros((max_s, n, 2, 9), dtype=np.float32)
    for i in range(n):
        s_len = int(steps_arr[i])
        ctrls_pad[:s_len, i, 0, :] = ctrls_flat[starts_off[i]:ends[i]]

    sim = Sim(meshes, n_sims=n, n_cars=2, tick_skip=1, mode="rumble", body="octane")
    try:
        sim.set_state(torch.from_numpy(starts).cuda())
        pwr_t = torch.zeros(n, 2, dtype=torch.int32, device="cuda")
        tmr_t = torch.zeros(n, 2, dtype=torch.float32, device="cuda")
        act_t = torch.zeros(n, 2, dtype=torch.uint8, device="cuda")
        pwr_t[:, 0] = torch.from_numpy(pwr_ids).cuda()
        tmr_t[:, 1] = 99.0
        sim.set_rumble_state(pwr_t, tmr_t, act_t)

        sim_b = np.zeros((n, max_s, 3), dtype=np.float32)
        sim_c0 = np.zeros((n, max_s, 3), dtype=np.float32)
        sim_c1 = np.zeros((n, max_s, 3), dtype=np.float32)
        sim_c1_demo = np.zeros((n, max_s), dtype=np.float32)

        ctl_gpu = torch.zeros(n, 2, 9, dtype=torch.float32, device="cuda")
        for s in range(max_s):
            ctl_gpu.copy_(torch.from_numpy(ctrls_pad[s]))
            # 60 Hz packet cadence -> 2 ticks at 120 Hz; pulse use_item only on tick 1
            sim.step(ctl_gpu)
            ctl_gpu[:, :, 8] = 0.0
            sim.step(ctl_gpu)
            exp = sim.export()
            sim_b[:, s] = exp.ball_pos.cpu().numpy()
            sim_c0[:, s] = exp.car_pos[:, 0].cpu().numpy()
            sim_c1[:, s] = exp.car_pos[:, 1].cpu().numpy()
            sim_c1_demo[:, s] = exp.is_demoed[:, 1].cpu().numpy()
    finally:
        sim.close()

    per_pwr_errs: dict[str, list[float]] = defaultdict(list)
    per_pwr_entity: dict[str, str] = {}
    demo_checks: list[tuple[str, int, int]] = []

    for i in range(n):
        pwr = str(pwrs[i])
        ent = str(entities[i])
        ev = int(eval_steps[i]) - 1  # 0-based index into steps 1..S
        ref_idx = int(starts_off[i]) + ev

        if ent == "demo":
            got_demo = int(sim_c1_demo[i, :int(steps_arr[i])].max() > 0.5)
            demo_checks.append((str(names[i]), int(demo_expected[i]), got_demo))
            continue

        per_pwr_entity[pwr] = ent
        if ent == "ball":
            err = float(np.linalg.norm(sim_b[i, ev] - bpos_flat[ref_idx]))
        elif ent == "car0":
            err = float(np.linalg.norm(sim_c0[i, ev] - c0pos_flat[ref_idx]))
        else:
            err = float(np.linalg.norm(sim_c1[i, ev] - c1pos_flat[ref_idx]))
        per_pwr_errs[pwr].append(err)

    print("\n[RUMBLE 120 Hz Real RL Accuracy — ALL 11 Powerups]")
    print(f"  {'Powerup':14s} | {'N':>2s} | {'Entity':6s} | {'Median':>9s} | {'Max':>9s}")
    print("  " + "-" * 50)
    for pwr in RUMBLE_POWERUP_ORDER:
        errs = per_pwr_errs[pwr]
        extra = ""
        if pwr == "power_hitter":
            ok = sum(1 for _, exp_d, got_d in demo_checks if exp_d == got_d)
            extra = f" (demo {ok}/{len(demo_checks)})"
        print(f"  {pwr:14s} | {len(errs):2d} | {per_pwr_entity[pwr]:6s} | {np.median(errs):7.2f}uu | {max(errs):7.2f}uu{extra}")

    assert set(per_pwr_errs.keys()) == set(RUMBLE_POWERUP_ORDER), "Missing Rumble powerups in dataset"

    # Per-powerup tight regression bounds: (max_median_uu, max_clip_uu) with ~20-25% headroom over measured values
    bounds: dict[str, tuple[float, float]] = {
        "haymaker": (32.0, 58.0),       # measured med=24.77uu, max=45.80uu
        "boot": (118.0, 290.0),         # measured med=93.34uu, max=233.70uu
        "plunger": (66.0, 118.0),       # measured med=53.13uu, max=94.12uu
        "grapple": (28.0, 35.0),        # measured med=21.59uu, max=26.76uu
        "magnet": (90.0, 250.0),        # measured med=71.02uu, max=201.27uu
        "spikes": (112.0, 260.0),       # measured med=88.52uu, max=206.95uu (@1.5s)
        "freezer": (1.5, 2.5),          # measured med=0.62uu,  max=1.33uu
        "swapper": (3.0, 10.0),         # measured med=1.62uu,  max=7.52uu
        "disruptor": (17.5, 18.0),      # measured med=13.53uu, max=13.56uu
        "power_hitter": (50.0, 132.0),  # measured med=39.82uu, max=105.56uu
        "tornado": (78.0, 160.0),       # measured med=61.17uu, max=128.20uu
    }

    failures = []
    for pwr, (med_lim, max_lim) in bounds.items():
        errs = per_pwr_errs[pwr]
        med_v, max_v = float(np.median(errs)), float(max(errs))
        if med_v > med_lim or max_v > max_lim:
            failures.append(f"{pwr}: med={med_v:.2f}uu (lim {med_lim}), max={max_v:.2f}uu (lim {max_lim})")
    assert not failures, "Rumble accuracy regression: " + "; ".join(failures)

    assert len(demo_checks) >= 1
    for cname, exp_d, got_d in demo_checks:
        assert got_d == exp_d, f"{cname}: expected car1 demo={exp_d}, got {got_d}"
