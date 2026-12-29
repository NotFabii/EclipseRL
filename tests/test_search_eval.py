import json
import math
import statistics

import pytest
import torch

from eclipse_rl import DefaultObs, DefaultReward, ExtObs, LookupTableAction, Sim, Starts
from eclipse_rl.eval_harness import EvalHarness, MatchupResult, compute_bradley_terry_elo
from eclipse_rl.ppo import ActorCritic
from eclipse_rl.search import BatchedLookaheadSearch, SearchResult


# ---------------------------------------------------------------- helpers
def _find_action_indices(table: torch.Tensor) -> tuple[int, int, int]:
    """Return (drive_boost, idle, reverse) indices in LookupTableAction."""
    drive_boost = int(((table[:, 0] == 1) & (table[:, 6] == 1) & (table[:, 1:6] == 0).all(1) & (table[:, 7] == 0)).nonzero()[0])
    idle = int((table == 0).all(1).nonzero()[0])
    reverse = int(((table[:, 0] == -1) & (table[:, 1:] == 0).all(1)).nonzero()[0])
    return drive_boost, idle, reverse


def _penalty_situation(s):
    """Ball at rest in front of orange goal, blue car 0 straight behind it facing the ball."""
    s.ball[:, 0] = 0.0
    s.ball[:, 1] = 4100.0
    s.ball[:, 2] = 93.0
    along = torch.arange(s.n_cars, device=s.device).repeat(s.n, 1) * 500.0
    s.place(slice(None), along, torch.where(along == 0, 3200.0, -4000.0))
    target = s.ball_target().clone()
    target[:, 1:, 1] = -9000.0
    s.face(target)


class _FixedAgent:
    def __init__(self, action_idx: int):
        self.action_idx = int(action_idx)

    def act(self, obs: torch.Tensor):
        return torch.full((obs.shape[0],), self.action_idx, dtype=torch.long, device=obs.device), None


class _UniformModel:
    """Zero-logit, zero-value policy+value callable for pure Q-value lookahead testing."""

    def __init__(self, n_actions: int = 90):
        self.n_actions = n_actions

    def __call__(self, obs: torch.Tensor):
        B = obs.shape[0]
        return (
            torch.zeros(B, self.n_actions, dtype=torch.float32, device=obs.device),
            torch.zeros(B, dtype=torch.float32, device=obs.device),
        )


def _save_dummy_ckpt(path, obs_size: int = 165, n_actions: int = 90, steps: int = 0, seed: int = 0):
    torch.manual_seed(seed)
    net = ActorCritic(obs_size, n_actions, hidden=(64, 64))
    torch.save(
        {
            "net": net.state_dict(),
            "cfg": {"hidden": [64, 64], "shared_layers": 0, "activation": "relu", "norm": "none"},
            "steps": steps,
            "iteration": steps // 1000,
        },
        path,
    )
    return net


# ---------------------------------------------------------------- BatchedLookaheadSearch tests
def test_search_basic_and_zero_nans(meshes):
    torch.manual_seed(0)
    sim = Sim(meshes, n_sims=16, n_cars=2, seed=1)
    try:
        obs_b = DefaultObs(max_team_size=3, device="cuda")
        act_p = LookupTableAction(device="cuda")
        net = ActorCritic(obs_b.size(), act_p.n, hidden=(128, 128)).cuda().eval()

        searcher = BatchedLookaheadSearch(
            sim=sim, model=net, obs_builder=obs_b, action_parser=act_p,
            reward_fn=DefaultReward(), top_k=16, depth=4, n_rollouts=1,
        )
        root = sim.state[:1].clone()
        res = searcher.search(root)

        assert isinstance(res, SearchResult)
        assert res.action.shape == (1,)
        assert res.action.dtype == torch.long
        assert 0 <= int(res.action.item()) < act_p.n
        assert res.action_probs.shape == (1, act_p.n)
        assert res.q_values.shape == (1, act_p.n)
        assert res.root_value.shape == (1,)
        assert res.candidate_actions.shape == (1, 16)
        assert res.candidate_q_values.shape == (1, 16)
        assert torch.isfinite(res.action_probs).all()
        assert torch.isfinite(res.q_values).all()
        assert torch.isfinite(res.root_value).all()
        assert (res.action_probs >= 0.0).all()
        assert abs(float(res.action_probs.sum().item()) - 1.0) < 1e-5
        assert res.elapsed_ms > 0.0
    finally:
        sim.close()


def test_search_preserves_original_sim_state(meshes):
    torch.manual_seed(7)
    sim = Sim(meshes, n_sims=16, n_cars=2, seed=11)
    twin = Sim(meshes, n_sims=16, n_cars=2, seed=11)
    try:
        # Step both sims identically into a rich mid-game state
        ctl = torch.rand(16, 2, 8, device="cuda") * 2.0 - 1.0
        for _ in range(8):
            sim.step(ctl)
            twin.step(ctl)
        sim.export()
        twin.export()

        before_state = sim.state.clone()
        before_final = sim.final_state.clone()
        before_goal = sim.goal.clone()
        before_done = sim.done.clone()
        before_ctl = sim.controls.clone()

        obs_b = DefaultObs(max_team_size=3, device="cuda")
        act_p = LookupTableAction(device="cuda")
        net = ActorCritic(obs_b.size(), act_p.n, hidden=(64, 64)).cuda().eval()

        searcher = BatchedLookaheadSearch(
            sim=sim, model=net, obs_builder=obs_b, action_parser=act_p,
            top_k=16, depth=4, n_rollouts=1,
        )
        res = searcher.search(sim.state[:1])
        assert torch.isfinite(res.q_values).all()

        # Immediate buffers must be identical
        assert torch.equal(sim.state, before_state)
        assert torch.equal(sim.final_state, before_final)
        assert torch.equal(sim.goal, before_goal)
        assert torch.equal(sim.done, before_done)
        assert torch.equal(sim.controls, before_ctl)

        # Exported physics state after restore matches before_state within float32 UU/m precision (< 1e-3 UU)
        sim.export()
        assert (sim.state - before_state).abs().max().item() < 1e-3

        # Stepping forward matches twin restored identically to bit-level precision (0.0) and un-restored twin closely
        twin.export_ext()
        twin.set_state_ext(twin.ext_state.clone())
        next_ctl = torch.rand(16, 2, 8, device="cuda") * 2.0 - 1.0
        sim.step(next_ctl)
        twin.step(next_ctl)
        sim.export()
        twin.export()
        assert torch.equal(sim.state, twin.state)
    finally:
        sim.close()
        twin.close()


def test_search_q_value_ordering_on_penalty(meshes):
    """On an unmirrored penalty shot, driving + boosting toward the ball must have strictly higher Q than idling or reversing."""
    act_p = LookupTableAction(device="cuda")
    drive_boost, idle, reverse = _find_action_indices(act_p.table)

    # Build a deterministic unmirrored penalty start state: ball at (0, 4100, 93), blue car 0 at (0, 3200, 17) facing +Y
    sim_init = Sim(meshes, n_sims=1, n_cars=2, seed=0)
    try:
        root_state = sim_init.state.clone()
        st = sim_init.view()
        st.ball_pos[0] = torch.tensor([0.0, 4100.0, 93.0], device="cuda")
        st.ball_vel[0].zero_()
        st.ball_ang[0].zero_()
        st.car_pos[0, 0] = torch.tensor([0.0, 3200.0, 17.01], device="cuda")
        st.car_vel[0, 0].zero_()
        st.car_ang[0, 0].zero_()
        st.car_forward[0, 0] = torch.tensor([0.0, 1.0, 0.0], device="cuda")
        st.car_up[0, 0] = torch.tensor([0.0, 0.0, 1.0], device="cuda")
        st.boost[0, 0] = 100.0
        st.car_pos[0, 1] = torch.tensor([0.0, -4000.0, 17.01], device="cuda")
        st.car_vel[0, 1].zero_()
        st.car_ang[0, 1].zero_()
        st.car_forward[0, 1] = torch.tensor([0.0, -1.0, 0.0], device="cuda")
        st.car_up[0, 1] = torch.tensor([0.0, 0.0, 1.0], device="cuda")
        root_state = sim_init.state.clone()
    finally:
        sim_init.close()

    # Rollout policy with tiny preference for idle (instead of index 0 reverse) + zero value -> clean Q-value evaluation
    class _IdleBiasedUniformModel:
        def __call__(self, obs: torch.Tensor):
            B = obs.shape[0]
            logits = torch.zeros(B, act_p.n, dtype=torch.float32, device=obs.device)
            logits[:, idle] = 1e-4
            return logits, torch.zeros(B, dtype=torch.float32, device=obs.device)

    model = _IdleBiasedUniformModel()
    opp = _FixedAgent(idle)

    with BatchedLookaheadSearch(
        mesh_dir=meshes, n_cars=2, n_sims=90, model=model, opponent_model=opp,
        action_parser=act_p, reward_fn=DefaultReward(w_goal=10.0, w_touch=1.0, w_vel_to_ball=0.5, w_ball_to_goal=1.0),
        top_k=90, depth=4, n_rollouts=1, prior_weight=0.0, q_scale=6.0,
    ) as searcher:
        res = searcher.search(root_state, agent_idx=0)
        q_drive = float(res.q_values[0, drive_boost].item())
        q_idle = float(res.q_values[0, idle].item())
        q_rev = float(res.q_values[0, reverse].item())

        assert q_drive > q_idle, f"Expected Q(drive+boost)={q_drive:.4f} > Q(idle)={q_idle:.4f}"
        assert q_drive > q_rev, f"Expected Q(drive+boost)={q_drive:.4f} > Q(reverse)={q_rev:.4f}"

        # Chosen action must move forward (throttle > 0) rather than reversing or idling
        chosen_ctl = act_p(res.action)[0]
        assert float(chosen_ctl[0].item()) > 0.0, f"Expected positive throttle, got {chosen_ctl.tolist()}"
        assert float(res.action_probs[0, drive_boost].item()) > float(res.action_probs[0, reverse].item())


@pytest.mark.parametrize("team_size", [1, 2, 3])
def test_search_team_sizes_and_orange_agent(meshes, team_size):
    n_cars = 2 * team_size
    obs_b = DefaultObs(max_team_size=3, device="cuda")
    act_p = LookupTableAction(device="cuda")
    net = ActorCritic(obs_b.size(), act_p.n, hidden=(64, 64)).cuda().eval()

    with BatchedLookaheadSearch(
        mesh_dir=meshes, n_cars=n_cars, n_sims=16, model=net,
        obs_builder=obs_b, action_parser=act_p,
        top_k=8, depth=3, n_rollouts=2, scoring="puct", selection="gumbel_top_k",
        rollout_deterministic=False,
    ) as searcher:
        root = searcher.sim.state[:1].clone()
        # Blue car 0 and last Orange car
        for agent_idx in (0, n_cars - 1):
            res = searcher.search(root, agent_idx=agent_idx)
            assert res.action.shape == (1,)
            assert res.action_probs.shape == (1, act_p.n)
            assert torch.isfinite(res.action_probs).all()
            assert torch.isfinite(res.q_values).all()
            assert abs(float(res.action_probs.sum().item()) - 1.0) < 1e-5


def test_search_batched_chunked_and_ext_obs(meshes):
    """Verify batched root states (B=3), chunking when M > sim.n_sims, and ExtObs support."""
    sim = Sim(meshes, n_sims=8, n_cars=2, seed=5)
    try:
        obs_b = ExtObs(max_team_size=3, device="cuda")
        act_p = LookupTableAction(device="cuda")
        net = ActorCritic(obs_b.size(), act_p.n, hidden=(64, 64)).cuda().eval()

        searcher = BatchedLookaheadSearch(
            sim=sim, model=net, obs_builder=obs_b, action_parser=act_p,
            top_k=6, depth=3, n_rollouts=2,
        )
        # B=3, K=6, R=2 -> M=36 > sim.n_sims=8 (forces 5 chunks!)
        roots = sim.state[:3].clone()
        res = searcher.search(roots)
        assert res.action.shape == (3,)
        assert res.action_probs.shape == (3, act_p.n)
        assert res.q_values.shape == (3, act_p.n)
        assert res.root_value.shape == (3,)
        assert torch.isfinite(res.action_probs).all()
        assert torch.isfinite(res.q_values).all()
        assert torch.allclose(res.action_probs.sum(dim=-1), torch.ones(3, device="cuda"), atol=1e-5)
    finally:
        sim.close()


def test_search_latency_rtx4060(meshes):
    """Measure real RTX 4060 latency for K=16, depth=4, n_rollouts=1 (target < 15 ms)."""
    obs_b = DefaultObs(max_team_size=3, device="cuda")
    act_p = LookupTableAction(device="cuda")
    net = ActorCritic(obs_b.size(), act_p.n, hidden=(256, 256, 256)).cuda().eval()

    with BatchedLookaheadSearch(
        mesh_dir=meshes, n_cars=2, n_sims=16, model=net,
        obs_builder=obs_b, action_parser=act_p,
        top_k=16, depth=4, n_rollouts=1, use_amp=True,
    ) as searcher:
        root = searcher.sim.state[:1].clone()
        # Warmup CUDA kernels & allocator
        for _ in range(3):
            searcher.search(root)
        times = [searcher.search(root).elapsed_ms for _ in range(10)]
        median_ms = statistics.median(times)
        print(f"\n[BatchedLookaheadSearch K=16 depth=4] median={median_ms:.2f}ms min={min(times):.2f}ms max={max(times):.2f}ms")
        assert median_ms < 15.0, f"Search latency {median_ms:.2f}ms exceeded 15ms target"


# ---------------------------------------------------------------- Bradley-Terry Elo tests
def test_bradley_terry_elo_accuracy():
    true = [1000.0, 1150.0, 1400.0, 850.0]
    n = len(true)
    scores = [
        [0.0 if i == j else 20_000.0 / (1.0 + 10.0 ** ((true[j] - true[i]) / 400.0)) for j in range(n)]
        for i in range(n)
    ]
    ratings, stderrs = compute_bradley_terry_elo(scores, anchor=0, anchor_elo=1000.0)
    assert len(ratings) == n and len(stderrs) == n
    assert ratings[0] == pytest.approx(1000.0, abs=1e-9)
    assert stderrs[0] == 0.0
    for r, t in zip(ratings, true):
        assert abs(r - t) < 1.0, f"Expected {t}, got {r}"
    assert all(0.0 < e < 5.0 for e in stderrs[1:])


def test_bradley_terry_elo_edge_cases():
    assert compute_bradley_terry_elo([]) == ([], [])
    assert compute_bradley_terry_elo([[0.0]], anchor_elo=1200.0) == ([1200.0], [0.0])

    # Shutout + disconnected player
    ratings, stderrs = compute_bradley_terry_elo(
        [[0, 0, 0], [500, 0, 0], [0, 0, 0]],
        anchor=0, anchor_elo=1000.0,
    )
    assert ratings[0] == pytest.approx(1000.0)
    assert 1500.0 < ratings[1] < 2500.0
    assert math.isfinite(stderrs[1]) and stderrs[1] > 0.0
    assert stderrs[2] == math.inf


# ---------------------------------------------------------------- EvalHarness tests
def test_eval_harness_real_gpu_match_and_ordering(meshes, tmp_path):
    """On penalty starts, drive+boost beats idle decisively across 1v1 and 2v2 and earns higher Elo."""
    act_p = LookupTableAction(device="cuda")
    drive_boost, idle, _ = _find_action_indices(act_p.table)
    league_file = tmp_path / "league.json"

    with EvalHarness(
        meshes, n_sims=64, seconds=6.0, seed=3,
        starts=Starts(penalty=(1.0, _penalty_situation)),
        league_path=league_file,
    ) as harness:
        harness.register_agent("idle_bot", _FixedAgent(idle), step=0)
        harness.register_agent("boost_bot", _FixedAgent(drive_boost), step=1000)

        data = harness.evaluate(team_sizes=(1, 2))
        assert league_file.exists()

        # Verify Web Control Panel schema
        assert set(("elo_history", "matchups", "checkpoints")).issubset(data.keys())
        assert len(data["matchups"]) == 2
        assert {m["mode"] for m in data["matchups"]} == {"1v1", "2v2"}

        by_id = {c["id"]: c for c in data["checkpoints"]}
        assert by_id["boost_bot"]["elo"] > by_id["idle_bot"]["elo"] + 50.0
        # Half the mirrored starts give boost_bot the immediate penalty (~100% win), half give idle_bot
        # the penalty (~0-0 draw on 6s), so expected winrate is >=0.75 and goal share is nearly 1.0.
        assert by_id["boost_bot"]["winrate"] > 0.65
        assert by_id["boost_bot"]["goal_share"] > 0.85
        assert by_id["boost_bot"]["avg_goals_for"] > by_id["boost_bot"]["avg_goals_against"]
        assert "1v1" in by_id["boost_bot"]["elo_by_mode"]
        assert "2v2" in by_id["boost_bot"]["elo_by_mode"]
        assert by_id["boost_bot"]["eval"]["winrate"] == by_id["boost_bot"]["winrate"]

        # Verify strict JSON (no NaN / Infinity)
        raw = league_file.read_text(encoding="utf-8")
        def _reject_const(c):
            raise ValueError(f"Invalid JSON constant: {c}")
        parsed = json.loads(raw, parse_constant=_reject_const)
        assert len(parsed["elo_history"]) == 2


def test_eval_harness_incremental_checkpoints_and_3v3(meshes, tmp_path, monkeypatch):
    """Verify real .pt checkpoint loading, 1v1/2v2/3v3 support, and incremental updates without re-running old pairs."""
    ck0 = tmp_path / "ckpt_1000.pt"
    ck1 = tmp_path / "ckpt_2000.pt"
    ck2 = tmp_path / "ckpt_3000.pt"
    _save_dummy_ckpt(ck0, steps=1000, seed=1)
    _save_dummy_ckpt(ck1, steps=2000, seed=2)
    _save_dummy_ckpt(ck2, steps=3000, seed=3)

    league_file = tmp_path / "league.json"

    import eclipse_rl.eval_harness as eh_mod
    calls = []
    real_play = eh_mod.play_matches

    def _counting_play(env, a, b, **kwargs):
        calls.append((env.n_cars, kwargs.get("seconds")))
        return real_play(env, a, b, **kwargs)

    monkeypatch.setattr(eh_mod, "play_matches", _counting_play)

    # Round 1: evaluate ck0 vs ck1 across 1v1 and 3v3
    with EvalHarness(meshes, n_sims=16, seconds=2.0, seed=10, league_path=league_file) as h1:
        data1 = h1.evaluate([ck0, ck1], team_sizes=(1, 3))
        assert len(calls) == 2  # (ck0, ck1) x {1v1, 3v3}
        assert len(data1["matchups"]) == 2
        assert len(data1["checkpoints"]) == 2
        assert [x["step"] for x in data1["elo_history"]] == [1000, 2000]

    # Round 2: fresh harness loads league.json, adds ck2 -> must NOT re-run (ck0, ck1)!
    calls.clear()
    with EvalHarness(meshes, n_sims=16, seconds=2.0, seed=10, league_path=league_file) as h2:
        data2 = h2.evaluate([ck0, ck1, ck2], team_sizes=(1, 3))
        # Only 2 new pairs (ck0 vs ck2, ck1 vs ck2) x 2 modes = 4 calls (NOT 6!)
        assert len(calls) == 4, f"Expected 4 incremental match calls, got {len(calls)}"
        assert len(data2["matchups"]) == 6
        assert len(data2["checkpoints"]) == 3
        assert [x["step"] for x in data2["elo_history"]] == [1000, 2000, 3000]
        assert all(math.isfinite(c["elo"]) for c in data2["checkpoints"])

    # Round 3: running evaluate again with same checkpoints executes ZERO GPU matches
    calls.clear()
    with EvalHarness(meshes, n_sims=16, seconds=2.0, seed=10, league_path=league_file) as h3:
        data3 = h3.evaluate([ck0, ck1, ck2], team_sizes=(1, 3))
        assert len(calls) == 0, f"Expected 0 cached match calls, got {len(calls)}"
        assert len(data3["matchups"]) == 6


def test_eval_harness_targeted_opponents_and_wins_metric(meshes, tmp_path):
    """Verify evaluating a candidate against an opponent pool (non-round-robin) with rating_metric='wins'."""
    ck_cand = tmp_path / "ckpt_5000.pt"
    _save_dummy_ckpt(ck_cand, steps=5000, seed=42)

    act_p = LookupTableAction(device="cuda")
    drive_boost, idle, _ = _find_action_indices(act_p.table)
    league_file = tmp_path / "targeted_league.json"

    with EvalHarness(
        meshes, n_sims=16, seconds=2.0, seed=5,
        rating_metric="wins", league_path=league_file,
    ) as harness:
        data = harness.evaluate(
            agents=[ck_cand],
            opponents={"idle": _FixedAgent(idle), "boost": _FixedAgent(drive_boost)},
            team_sizes=(2,),
        )
        # Only candidate vs each opponent (2 pairs, NOT idle vs boost!)
        assert len(data["matchups"]) == 2
        assert all(m["mode"] == "2v2" for m in data["matchups"])
        assert data["rating_metric"] == "wins"
        assert len(data["checkpoints"]) == 3
        for m in data["matchups"]:
            assert m["wins_a"] + m["wins_b"] + m["draws"] == m["matches"]
            assert m["winrate_a"] + m["winrate_b"] == pytest.approx(1.0, abs=1e-6)
            assert m["goal_share_a"] + m["goal_share_b"] == pytest.approx(1.0, abs=1e-6)


def test_search_goal_termination_and_disconnected_league_json(meshes, tmp_path):
    """Verify lookahead terminates cleanly on a goal without double-bootstrapping, and disconnected agents serialize strict JSON."""
    act_p = LookupTableAction(device="cuda")
    sim_init = Sim(meshes, n_sims=1, n_cars=2, seed=0)
    try:
        st = sim_init.view()
        st.ball_pos[0] = torch.tensor([0.0, 5080.0, 120.0], device="cuda")
        st.ball_vel[0] = torch.tensor([0.0, 2000.0, 0.0], device="cuda")
        root = sim_init.state.clone()
    finally:
        sim_init.close()

    # Constant huge leaf critic value (1000.0): if termination masking works, Q should be ~w_goal (10.0), NOT ~1000.0!
    class _HighValueModel:
        def __call__(self, obs: torch.Tensor):
            B = obs.shape[0]
            return (
                torch.zeros(B, act_p.n, dtype=torch.float32, device=obs.device),
                torch.full((B,), 1000.0, dtype=torch.float32, device=obs.device),
            )

    with BatchedLookaheadSearch(
        mesh_dir=meshes, n_cars=2, n_sims=8, model=_HighValueModel(),
        action_parser=act_p, reward_fn=DefaultReward(w_goal=10.0, w_touch=0.0, w_vel_to_ball=0.0, w_ball_to_goal=0.0),
        top_k=8, depth=4, n_rollouts=1, gamma=0.99,
    ) as searcher:
        res = searcher.search(root, agent_idx=0)
        assert torch.isfinite(res.q_values).all()
        # Ball crosses y > 5120 + 92.75 on step 1 -> discounted reward 0.99 * 10.0 = 9.9, leaf 1000.0 masked out!
        assert torch.allclose(res.candidate_q_values, torch.full_like(res.candidate_q_values, 9.9), atol=1e-4)

    # Disconnected agent in EvalHarness must serialize elo_err=None (never Infinity)
    league_file = tmp_path / "disconnected.json"
    harness = EvalHarness(league_path=league_file)
    harness.register_agent("a", _FixedAgent(0), step=0)
    harness.register_agent("b", _FixedAgent(1), step=100)
    harness.register_agent("unplayed", _FixedAgent(2), step=200)
    harness.matchups.append(
        MatchupResult(
            agent_a="a", agent_b="b", mode="1v1", team_size=1, matches=10, seconds=5.0,
            goals_a=10, goals_b=10, wins_a=5, wins_b=5, draws=0,
            winrate_a=0.5, winrate_b=0.5, goal_share_a=0.5, goal_share_b=0.5,
            avg_goals_for_a=1.0, avg_goals_against_a=1.0, timestamp="2026-12-29T00:00:00Z",
        )
    )
    saved_path = harness.save()
    def _reject_const(c):
        raise ValueError(f"Invalid JSON constant: {c}")
    parsed = json.loads(saved_path.read_text(encoding="utf-8"), parse_constant=_reject_const)
    by_id = {c["id"]: c for c in parsed["checkpoints"]}
    assert by_id["unplayed"]["elo_err"] is None
    assert by_id["a"]["elo_err"] == 0.0

