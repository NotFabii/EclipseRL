"""Simulator and environment. Needs a GPU, the built library and ECLIPSE_MESHES."""
import pytest
import torch

from eclipse_rl import Env, LookupTableAction, Sim

N = 512


def random_controls(sim, table, gen):
    return table[torch.randint(0, len(table), (sim.n_sims, sim.n_cars), device="cuda", generator=gen)]


def shoot(sim, sims, side=1.0):
    """Ball flying into a goal in the given matches: side +1 = blue scores."""
    s = sim.state.clone()
    s[:, 0:9] = 0
    s[:, 1], s[:, 2], s[:, 4] = side * 4900.0, 300.0, side * 3000.0
    mask = torch.zeros(sim.n_sims, dtype=torch.bool, device="cuda")
    mask[sims] = True
    sim.set_state(s, mask)
    return mask


@pytest.mark.parametrize("n_cars", [2, 4, 6])
def test_transition_matches_step(meshes, n_cars):
    """Until a match scores, transition() and step() are the same physics, bit for bit."""
    a, b = (Sim(meshes, N, n_cars, 8, seed=3) for _ in range(2))
    table, gen = LookupTableAction().table, torch.Generator("cuda").manual_seed(0)
    same = torch.ones(N, dtype=torch.bool, device="cuda")
    for _ in range(300):
        ctl = random_controls(a, table, gen)
        goal_a = a.step(ctl)
        a.export()
        goal_b, done = b.transition(ctl)
        assert torch.equal(goal_a[same], goal_b[same])
        assert torch.equal(done, (goal_b > 0).to(torch.uint8))
        same &= goal_a == 0
        assert torch.equal(a.state[same], b.state[same])
    assert same.sum() > N // 2


def test_goal_keeps_final_state(meshes):
    sim = Sim(meshes, N, 2, 8)
    blue, orange = shoot(sim, slice(0, 100), 1.0), shoot(sim, slice(100, 200), -1.0)
    before = sim.state.clone()
    for _ in range(4):
        goal, done = sim.transition(torch.zeros_like(sim.controls))
        if goal.any():
            break
    assert torch.equal(goal == 1, blue) and torch.equal(goal == 2, orange)
    assert torch.equal(done == 1, blue | orange)
    assert (sim.final_view().ball_pos[blue, 1] > 5120).all() and (sim.final_view().ball_pos[orange, 1] < -5120).all()
    assert (sim.view().ball_pos[blue | orange, :2] == 0).all()              # new kickoff
    running = ~(blue | orange)
    assert torch.equal(sim.final_state[running], sim.state[running])
    assert before.shape == sim.state.shape


def test_time_limits(meshes):
    sim = Sim(meshes, N, 2, 8)
    zero = torch.zeros_like(sim.controls)
    for i in range(1, 11):
        _, done = sim.transition(zero, max_ticks=80)
        assert (done == (2 if i == 10 else 0)).all()
    for i in range(1, 6):                                                    # both counters started again
        _, done = sim.transition(zero, max_ticks=80, no_touch_ticks=40)
        assert (done == (2 if i == 5 else 0)).all()
    half = torch.arange(N, device="cuda") < N // 2
    sim.transition(zero, no_touch_ticks=16)
    sim.reset(half)
    _, done = sim.transition(zero, no_touch_ticks=16)
    assert torch.equal(done == 2, ~half)


def test_touch_restarts_no_touch_limit(meshes):
    sim = Sim(meshes, N, 2, 8)
    ctl = torch.zeros_like(sim.controls)
    ctl[..., 0] = ctl[..., 6] = 1.0                                          # kickoff: everybody drives at the ball
    since, touched_ever = torch.zeros(N, device="cuda"), torch.zeros(N, dtype=torch.bool, device="cuda")
    for _ in range(80):
        _, done = sim.transition(ctl, no_touch_ticks=400)
        touched = sim.final_view().touched.any(1)
        since = torch.where(touched, 0.0, since + 8)
        assert torch.equal(done == 2, (since >= 400) & (done != 1))
        since[done > 0] = 0
        touched_ever |= touched
    assert touched_ever.float().mean() > 0.2


def test_ball_prediction(meshes):
    """Prediction against the real simulation with the cars parked far away from the ball."""
    sim = Sim(meshes, N, 2, 8)
    gen = torch.Generator("cuda").manual_seed(1)
    s = sim.state.clone()
    u = torch.rand(N, 9, device="cuda", generator=gen) * 2 - 1
    s[:, 0:9] = u * torch.tensor([2500, 3500, 0, 1500, 1500, 800, 3, 3, 3], device="cuda")
    s[:, 2] = 900 + 600 * u[:, 2]
    sim.set_state(s)
    before = sim.state.clone()
    path = sim.predict_ball(60)
    sim.export()
    assert torch.equal(sim.state, before)
    assert torch.equal(path[:, 0], before[:, :9])
    clean = torch.ones(N, dtype=torch.bool, device="cuda")
    err = []
    for k in range(1, 61):
        goal, _ = sim.transition(torch.zeros_like(sim.controls))
        clean &= (sim.final_view().touched.sum(1) == 0) & (goal == 0)
        err.append((sim.final_state[:, :3] - path[:, k, :3]).norm(dim=1)[clean].max().item())
    assert clean.sum() > N // 2
    assert max(err) < 2.0, max(err)


def test_env_final_obs(meshes):
    env = Env(meshes, N, team_size=2, timeout_seconds=1.0)
    env.reset()
    for i in range(15):
        assert not env.can_truncate
        act = torch.randint(0, env.actions.n, (env.n_agents,), device="cuda")
        obs, r, term, trunc, goal = env.step(act)
    assert env.can_truncate and trunc.all() and not term.any()
    sims = torch.tensor([5, 0, 77], device="cuda")
    ref = env.obs_builder(env.sim.final_view(), env.sim.controls).view(N, 4, -1)[sims]
    assert torch.equal(env.final_obs(sims), ref.reshape(12, -1))
    assert not torch.equal(env.final_obs(sims), obs.view(N, 4, -1)[sims].reshape(12, -1))
    assert (env.prev_action == 0).all()


@pytest.mark.parametrize("team, n", [(1, 4096), (3, 2048)])
def test_equal_runs_are_bit_identical(meshes, team, n):
    table = LookupTableAction().table
    rng = torch.Generator("cuda").manual_seed(0)
    sims = [Sim(meshes, n, 2 * team, seed=1) for _ in range(3)]
    for _ in range(200):
        controls = table[torch.randint(len(table), (n, 2 * team), generator=rng, device="cuda")]
        for s in sims:
            s.transition(controls, max_ticks=3600)
        assert all(torch.equal(sims[0].final_state, s.final_state) and torch.equal(sims[0].state, s.state) for s in sims[1:])


@pytest.mark.parametrize("n_blue, n_orange", [(1, 2), (1, 3), (2, 3)])
def test_asymmetric_teams(meshes, n_blue, n_orange):
    """Asymmetric M vs N arenas assign teams, spawn kickoffs, step, and reset properly."""
    n_cars = n_blue + n_orange
    sim = Sim(meshes, N, n_cars=n_cars, tick_skip=8, seed=7, n_blue=n_blue)
    assert sim.n_blue == n_blue and sim.n_cars == n_cars
    v = sim.view()
    assert (v.team[:, :n_blue] == 0.0).all()
    assert (v.team[:, n_blue:] == 1.0).all()
    assert (v.car_pos[:, :n_blue, 1] < 0.0).all()
    assert (v.car_pos[:, n_blue:, 1] > 0.0).all()

    table, gen = LookupTableAction().table, torch.Generator("cuda").manual_seed(11)
    for _ in range(25):
        goal = sim.step(random_controls(sim, table, gen))
        assert torch.isfinite(sim.export().car_pos).all()
        assert ((goal >= 0) & (goal <= 2)).all()

    half = torch.arange(N, device="cuda") < N // 2
    v = sim.reset(half)
    assert (v.team[:, :n_blue] == 0.0).all()
    assert (v.team[:, n_blue:] == 1.0).all()
    assert (v.car_pos[half, :n_blue, 1] < 0.0).all()
    assert (v.car_pos[half, n_blue:, 1] > 0.0).all()


def test_export_set_state_ext_roundtrip(meshes):
    """Lazy allocation, fields 0..21 parity with export(), and bit-exact set_state_ext() round-trip."""
    from eclipse_rl.sim import CAR_EXT_W, CAR_W

    sim = Sim(meshes, N, 4, tick_skip=8, seed=5)
    assert sim._ext_state is None and sim._prev_controls is None

    table, gen = LookupTableAction().table, torch.Generator("cuda").manual_seed(19)
    for _ in range(60):
        sim.step(random_controls(sim, table, gen))

    std = sim.export()
    ext = sim.export_ext()
    assert sim._ext_state is not None
    assert torch.equal(sim.state[:, :9], sim.ext_state[:, :9])
    for c in range(4):
        s0 = 9 + c * CAR_W
        e0 = 9 + c * CAR_EXT_W
        assert torch.equal(sim.state[:, s0:s0 + CAR_W], sim.ext_state[:, e0:e0 + CAR_W])
    assert torch.equal(std.pads, (ext.pad_cooldowns <= 0.0).float())
    assert (ext.pad_cooldowns > 0.0).any() and (ext.has_jumped > 0.5).any()

    snap = sim.ext_state.clone()
    for _ in range(20):
        sim.step(random_controls(sim, table, gen))

    # Masked restore restores only selected half (touched bit offset 20 is cleared on restore; 1-ULP BT<->UU tolerance)
    half = torch.arange(N, device="cuda") < N // 2
    after_step = sim.export_ext().pad_cooldowns.clone()
    restored = sim.set_state_ext(snap, half)
    keep_cols = [c for c in range(sim.ext_width) if c not in {9 + k * CAR_EXT_W + 20 for k in range(4)}]
    assert torch.allclose(sim.ext_state[half][:, keep_cols], snap[half][:, keep_cols], atol=1e-2, rtol=1e-5)
    assert (restored.touched[half] == 0.0).all()
    assert torch.equal(restored.pad_cooldowns[~half], after_step[~half])

    # Full restore yields bit-identical subsequent steps between two sims restored from the same snapshot
    ref = Sim(meshes, N, 4, tick_skip=8, seed=99)
    sim.set_state_ext(snap)
    ref.set_state_ext(snap)
    assert torch.equal(sim.ext_state, ref.ext_state)
    for _ in range(15):
        ctl = random_controls(sim, table, gen)
        g1 = sim.step(ctl)
        g2 = ref.step(ctl)
        assert torch.equal(g1, g2)
        assert torch.equal(sim.export_ext().pad_cooldowns, ref.export_ext().pad_cooldowns)
        assert torch.equal(sim.ext_state, ref.ext_state)


@pytest.mark.parametrize("latency", [0, 1, 3, 8])
def test_latency_apis_match_tick_by_tick(meshes, latency):
    """step_latency(), transition_latency(), and step_latency_freeze() match tick-skip=1 stepping."""
    ts = 8
    ref = Sim(meshes, N, 2, tick_skip=1, seed=13)
    s_step = Sim(meshes, N, 2, tick_skip=ts, seed=13)
    s_trn = Sim(meshes, N, 2, tick_skip=ts, seed=13)
    s_frz = Sim(meshes, N, 2, tick_skip=ts, seed=13)
    s_frz_ref = Sim(meshes, N, 2, tick_skip=1, seed=13)

    table, gen = LookupTableAction().table, torch.Generator("cuda").manual_seed(23)
    prev = random_controls(s_step, table, gen)
    # Warm up into active play so cars and ball are moving
    for _ in range(12):
        ctl = random_controls(s_step, table, gen)
        s_step.step(ctl)
        prev = ctl
    ext_snap = s_step.export_ext()
    _ = ext_snap
    ext_buf = s_step.ext_state.clone()
    ref.set_state_ext(ext_buf)
    s_step.set_state_ext(ext_buf)
    s_trn.set_state_ext(ext_buf)
    s_frz.set_state_ext(ext_buf)
    s_frz_ref.set_state_ext(ext_buf)

    # Inject a guaranteed goal into sims 0..31 for freeze verification
    shoot(s_frz, slice(0, 32), 1.0)
    shoot(s_frz_ref, slice(0, 32), 1.0)

    active = torch.ones(N, dtype=torch.bool, device="cuda")
    for _ in range(6):
        cur = random_controls(s_step, table, gen)
        g_ref = torch.zeros(N, dtype=torch.int32, device="cuda")
        for t in range(ts):
            gt = ref.step(prev if t < latency else cur)
            g_ref = torch.where((g_ref == 0) & (gt > 0), gt, g_ref)
        ref_state = ref.export().pads
        _ = ref_state

        g_step = s_step.step_latency(prev, cur, latency=latency)
        s_step.export()
        g_trn, done_trn = s_trn.transition_latency(prev, cur, latency=latency)

        assert torch.equal(g_step[active], g_ref[active])
        assert torch.equal(g_trn[active], g_ref[active])
        assert torch.equal(done_trn[active], (g_ref[active] > 0).to(torch.uint8))
        active &= g_ref == 0
        assert torch.equal(s_step.state[active], ref.state[active])
        assert torch.equal(s_trn.state[active], ref.state[active])
        prev = cur

    # Freeze check on injected blue goals (sims 0..31): ball stays past goal line (no auto-reset)
    zero = torch.zeros_like(s_frz.controls)
    for _ in range(3):
        g_frz, ext_frz = s_frz.step_latency_freeze(zero, zero, latency=latency)
        g_frz_ref = torch.zeros(N, dtype=torch.int32, device="cuda")
        for t in range(ts):
            gt = s_frz_ref.step(zero)
            g_frz_ref = torch.where((g_frz_ref == 0) & (gt > 0), gt, g_frz_ref)
        if g_frz[:32].any():
            break
    assert (g_frz[:32] == 1).all()
    assert (ext_frz.ball_pos[:32, 1] > 5120.0).all()
    # Non-scored sims match tick-by-tick reference
    ok_frz = g_frz_ref == 0
    s_frz_ref.export_ext()
    assert torch.equal(ext_frz.ball_pos[ok_frz], s_frz_ref.ext_view().ball_pos[ok_frz])
    assert torch.equal(ext_frz.car_pos[ok_frz], s_frz_ref.ext_view().car_pos[ok_frz])


def test_predict_ball_live_matches_predict_ball(meshes):
    """predict_ball_live() matches predict_ball()[:, 1:, :6] and respects dirty_mask."""
    sim = Sim(meshes, N, 2, tick_skip=8, seed=17)
    gen = torch.Generator("cuda").manual_seed(29)
    s = sim.state.clone()
    u = torch.rand(N, 9, device="cuda", generator=gen) * 2 - 1
    s[:, 0:9] = u * torch.tensor([2500, 3500, 0, 1500, 1500, 800, 3, 3, 3], device="cuda")
    s[:, 2] = 900 + 600 * u[:, 2]
    sim.set_state(s)

    n_steps = 12
    ref = sim.predict_ball(n_steps, tick_skip=8)[:, 1:, :6]
    out = torch.empty((N, n_steps, 6), device="cuda", dtype=torch.float32)
    sim.predict_ball_live(out, n_steps=n_steps, tick_skip=8)
    assert (out - ref).abs().max().item() < 1e-2

    # Selective dirty_mask leaves unmasked sentinel rows untouched
    out_masked = torch.full((N, n_steps, 6), -999.0, device="cuda", dtype=torch.float32)
    dirty = torch.arange(N, device="cuda") % 2 == 0
    sim.predict_ball_live(out_masked, n_steps=n_steps, tick_skip=8, dirty_mask=dirty)
    assert (out_masked[dirty] - ref[dirty]).abs().max().item() < 1e-2
    assert (out_masked[~dirty] == -999.0).all()

    with pytest.raises(ValueError, match="device"):
        sim.predict_ball_live(torch.empty((N, n_steps, 6), device="cpu"), n_steps=n_steps)


def test_rapid_jump_and_walldash_cooldown(meshes):
    """Rapid jump inputs must not trigger a second ground jump, restart sustain, or bypass the 0.15s grounded cooldown."""
    sim = Sim(meshes, 2, 2, tick_skip=1, seed=41)
    s = torch.ones(2, 87, dtype=torch.float32)
    # Ball far away
    s[:, 0:3] = torch.tensor([-2000.0, 2000.0, 93.15])
    s[:, 3:9] = 0.0
    # Car 1 idle
    s[:, 31:34] = torch.tensor([-2000.0, 3500.0, 17.5])
    s[:, 34:40] = 0.0
    s[:, 40:43] = torch.tensor([1.0, 0.0, 0.0])
    s[:, 43:46] = torch.tensor([0.0, 0.0, 1.0])
    s[:, 46:53] = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0])

    # Sim 0: Car 0 driving on flat ground; test rapid jump-release-jump during takeoff
    s[0, 9:12] = torch.tensor([0.0, -2000.0, 17.01])
    s[0, 12:15] = torch.tensor([0.0, 1400.0, 0.0])
    s[0, 15:18] = 0.0
    s[0, 18:21] = torch.tensor([0.0, 1.0, 0.0])
    s[0, 21:24] = torch.tensor([0.0, 0.0, 1.0])
    s[0, 24:31] = torch.tensor([100.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    # Sim 1: Car 0 slamming into right wall (x=4096, up=[-1,0,0], vx=+380 -> stays grounded with vx>0 after jump!)
    s[1, 9:12] = torch.tensor([4076.0, -2000.0, 900.0])
    s[1, 12:15] = torch.tensor([380.0, 1400.0, 0.0])
    s[1, 15:18] = 0.0
    s[1, 18:21] = torch.tensor([0.0, 1.0, 0.0])
    s[1, 21:24] = torch.tensor([-1.0, 0.0, 0.0])
    s[1, 24:31] = torch.tensor([100.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    sim.set_state(s.cuda())
    ctl = torch.zeros(2, 2, 8, device="cuda", dtype=torch.float32)
    ctl[:, 0, 0] = 1.0  # throttle=1

    # Settle 2 ticks on surface
    for _ in range(2):
        sim.step(ctl)

    # Tick 0: press jump on both sims
    ctl[:, 0, 5] = 1.0
    sim.step(ctl)
    # Tick 1: release jump during JUMP_MIN_TIME
    ctl[:, 0, 5] = 0.0
    sim.step(ctl)
    # Tick 2: re-press jump while JUMP_MIN_TIME still active (must NOT restart sustain!)
    ctl[:, 0, 5] = 1.0
    sim.step(ctl)
    sim.step(ctl)
    # Tick 4: release then re-press on tick 5 while wheels still grounded on takeoff
    ctl[:, 0, 5] = 0.0
    sim.step(ctl)
    ctl[:, 0, 5] = 1.0
    sim.step(ctl)
    ext = sim.export_ext()
    # Sim 0: single jump (~270-310 uu/s), NOT double-jumped (~580 uu/s) and NOT still sustaining jump
    vz0 = sim.export().car_vel[0, 0, 2].item()
    assert 220.0 < vz0 < 340.0, f"unintended 2nd ground jump or sustain restart: vz={vz0:.1f}"
    assert ext.is_jumping[0, 0].item() < 0.5

    # Sim 1: stays grounded on wall; re-pressing at tick +12 and +16 must stay blocked by 0.15s cooldown
    ctl[:, 0, 5] = 0.0
    for t in range(6, 22):
        ctl[1, 0, 5] = 1.0 if t in (12, 16, 20) else 0.0
        sim.step(ctl)
        ext = sim.export_ext()
        if t in (12, 16):
            assert ext.is_jumping[1, 0].item() < 0.5, f"grounded re-jump fired too early at +{t} ticks"
        elif t == 20:
            assert ext.is_jumping[1, 0].item() > 0.5, "grounded re-jump should be allowed at +20 ticks"
    sim.close()
