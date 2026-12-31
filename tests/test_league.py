"""CPU-safe unit tests for AlphaStar-style LeagueManager (eclipse_rl.league)."""
from __future__ import annotations

import json
import math
import random
from collections import Counter

import pytest

from eclipse_rl.league import LeagueConfig, LeagueManager, LeaguePlayer, LeagueRole


def test_config_and_player_validation():
    cfg = LeagueConfig()
    assert cfg.pfsp_p == 2.0
    assert cfg.self_play_prob == 0.35
    assert cfg.exploiter_win_threshold == 0.70
    assert cfg.exploiter_min_matches == 20
    assert cfg.exploiter_max_steps == 50_000_000
    assert cfg.max_snapshots == 64

    with pytest.raises(ValueError):
        LeagueConfig(pfsp_p=-0.5)
    with pytest.raises(ValueError):
        LeagueConfig(self_play_prob=0.9, hard_opponent_prob=0.2)
    with pytest.raises(ValueError):
        LeagueConfig(exploiter_min_matches=0)
    with pytest.raises(ValueError):
        LeagueConfig(max_snapshots=0)
    with pytest.raises(ValueError):
        LeaguePlayer(player_id="bad", role="not_a_role")

    p = LeaguePlayer(player_id="main", role="main")
    assert p.role is LeagueRole.MAIN
    assert p.role == "main"


def test_pfsp_concentrates_on_hard_vs_easy_opponents():
    cfg = LeagueConfig(pfsp_p=2.0, self_play_prob=0.35, hard_opponent_prob=0.15, seed=42)
    league = LeagueManager(cfg)
    league.add_main("main", checkpoint_path="ckpts/main.pt", step=10_000)
    league.add_snapshot("hard_opp", checkpoint_path="ckpts/hard.pt", step=5_000, parent_id="main")
    league.add_snapshot("medium_opp", checkpoint_path="ckpts/med.pt", step=6_000, parent_id="main")
    league.add_snapshot("easy_opp", checkpoint_path="ckpts/easy.pt", step=7_000, parent_id="main")

    # main loses strongly to hard_opp (win_rate = 0.15 < 0.3), splits with medium (0.50),
    # and crushes easy_opp (win_rate = 0.95 > 0.9)
    league.record_match("main", "hard_opp", wins_a=6, draws=0, losses_a=34)
    league.record_match("main", "medium_opp", wins_a=20, draws=0, losses_a=20)
    league.record_match("main", "easy_opp", wins_a=38, draws=0, losses_a=2)

    assert league.get_win_rate("main", "hard_opp") < 0.3
    assert league.get_win_rate("main", "easy_opp") > 0.9

    dist = league.matchmaking_distribution("main")
    assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(dist["main"], cfg.self_play_prob, rel_tol=1e-6)
    assert dist["hard_opp"] > 20.0 * dist["easy_opp"]
    assert dist["hard_opp"] > dist["medium_opp"] > dist["easy_opp"]

    # Empirical sampling matches distribution and strongly favors hard_opp
    counts = Counter(league.sample_opponents("main", 2000, rng=random.Random(123)))
    assert counts["hard_opp"] > 15 * counts["easy_opp"]
    assert 0.28 <= counts["main"] / 2000 <= 0.42


def test_main_exploiter_lifecycle_snapshot_reset_and_main_sampling():
    cfg = LeagueConfig(
        pfsp_p=2.0,
        self_play_prob=0.35,
        hard_opponent_prob=0.15,
        exploiter_win_threshold=0.70,
        exploiter_min_matches=20,
        exploiter_max_steps=50_000_000,
        seed=7,
    )
    league = LeagueManager(cfg)
    league.add_main("main", checkpoint_path="ckpts/main_1m.pt", step=1_000_000)
    league.add_snapshot("easy_snap", checkpoint_path="ckpts/easy.pt", step=100_000, parent_id="main")
    league.add_main_exploiter("main_exp", parent_id="main", checkpoint_path="ckpts/exp_init.pt", step=1_000_000)

    # Main crushes easy_snap
    league.record_match("main", "easy_snap", wins_a=19, draws=0, losses_a=1)

    # Before playing enough matches, main_exploiter strictly targets main
    assert league.matchmaking_distribution("main_exp") == {"main": 1.0}
    assert set(league.sample_opponents("main_exp", 50)) == {"main"}

    # High win rate BEFORE min_matches (15/15 = 100%, but 15 < 20) must NOT trigger reset
    league.record_match("main_exp", "main", wins_a=15, draws=0, losses_a=0)
    should_reset, reason = league.should_snapshot_and_reset("main_exp", steps_trained=1_000_000)
    assert should_reset is False
    assert reason == ""

    # Reaching min_matches with >= 70% win rate (16/20 = 80%) triggers snapshot & reset
    league.record_match("main_exp", "main", wins_a=1, draws=0, losses_a=4)
    should_reset, reason = league.should_snapshot_and_reset("main_exp", steps_trained=2_000_000)
    assert should_reset is True
    assert "win_threshold_reached" in reason

    # Freeze exploiter into the pool and reset exploiter tracking
    snap = league.snapshot_player("main_exp", checkpoint_path="ckpts/main_exp_2m.pt", step=2_000_000)
    assert snap.role is LeagueRole.PAST_SNAPSHOT
    assert snap.origin_role is LeagueRole.MAIN_EXPLOITER
    assert snap.parent_id == "main_exp"
    assert snap.active is False
    assert snap.checkpoint_path == "ckpts/main_exp_2m.pt"

    # Exploiter tracking is cleanly reset
    exp = league.get_player("main_exp")
    assert exp.matches_played == 0
    assert exp.steps_trained == 0
    assert exp.generation == 1
    assert league.get_record("main_exp", "main") == (0, 0, 0)
    assert league.should_snapshot_and_reset("main_exp", steps_trained=0) == (False, "")

    # Frozen snapshot inherited the 16-4 exploit record against main
    assert league.get_record("main", snap.player_id) == (4, 0, 16)
    assert league.get_win_rate("main", snap.player_id) == pytest.approx(0.20)

    # Main now strongly samples the newly frozen exploiter snapshot!
    main_dist = league.matchmaking_distribution("main")
    assert snap.player_id in main_dist
    assert main_dist[snap.player_id] > 10.0 * main_dist["easy_snap"]
    draws = Counter(league.sample_opponents("main", 1000, rng=random.Random(99)))
    assert draws[snap.player_id] > 200
    assert draws[snap.player_id] > 10 * draws["easy_snap"]


def test_main_exploiter_bootstraps_when_main_beats_it_over_80_percent():
    cfg = LeagueConfig(
        exploiter_bootstrap_loss_threshold=0.80,
        exploiter_bootstrap_prob=0.50,
        exploiter_bootstrap_min_matches=5,
        seed=11,
    )
    league = LeagueManager(cfg)
    league.add_main("main", step=500_000)
    s1 = league.snapshot_player("main", "ckpts/main_100k.pt", step=100_000)
    s2 = league.snapshot_player("main", "ckpts/main_200k.pt", step=200_000)
    league.add_main_exploiter("main_exp", parent_id="main", step=500_000)

    # Main beats main_exp 70% (<= 80%): still plays 100% against main
    league.record_match("main_exp", "main", wins_a=3, draws=0, losses_a=7)
    assert league.matchmaking_distribution("main_exp") == {"main": 1.0}

    # Main now beats main_exp 90% (2 wins, 18 losses > 80%): bootstraps with main's past snapshots!
    league.record_match("main_exp", "main", wins_a=0, draws=0, losses_a=20)
    dist = league.matchmaking_distribution("main_exp")
    assert math.isclose(dist["main"], 0.50, rel_tol=1e-6)
    assert s1.player_id in dist and s2.player_id in dist
    assert math.isclose(dist[s1.player_id] + dist[s2.player_id], 0.50, rel_tol=1e-6)

    # If main_exp crushes s1 but loses to s2, bootstrap PFSP shifts weight toward s2
    league.record_match("main_exp", s1.player_id, wins_a=18, draws=0, losses_a=2)
    league.record_match("main_exp", s2.player_id, wins_a=2, draws=0, losses_a=18)
    dist2 = league.matchmaking_distribution("main_exp")
    assert dist2[s2.player_id] > 5.0 * dist2[s1.player_id]


def test_exploiter_max_steps_trigger():
    cfg = LeagueConfig(exploiter_min_matches=20, exploiter_max_steps=10_000_000)
    league = LeagueManager(cfg)
    league.add_main("main")
    league.add_main_exploiter("main_exp")
    league.record_match("main_exp", "main", wins_a=5, draws=0, losses_a=15)  # only 25% win rate

    ok, _ = league.should_snapshot_and_reset("main_exp", steps_trained=9_999_999)
    assert ok is False

    ok, reason = league.should_snapshot_and_reset("main_exp", steps_trained=10_000_000)
    assert ok is True
    assert "max_steps_reached" in reason


def test_league_exploiter_samples_across_all_league_snapshots_and_main():
    league = LeagueManager(LeagueConfig(pfsp_p=2.0, exploiter_min_matches=20, exploiter_win_threshold=0.70, seed=5))
    league.add_main("main", step=1_000_000)
    league.add_main_exploiter("main_exp", step=1_000_000)
    league.add_league_exploiter("league_exp", step=1_000_000)

    snap_ids = [
        league.add_snapshot(f"snap_{i}", step=100_000 * (i + 1), parent_id="main").player_id
        for i in range(5)
    ]

    dist = league.matchmaking_distribution("league_exp")
    expected_pool = set(snap_ids) | {"main"}
    assert set(dist.keys()) == expected_pool
    assert "league_exp" not in dist
    assert math.isclose(sum(dist.values()), 1.0, rel_tol=1e-9)

    # All snapshots + main are sampled empirically
    counts = Counter(league.sample_opponents("league_exp", 1200, rng=random.Random(17)))
    assert set(counts.keys()) == expected_pool
    for pid in expected_pool:
        assert counts[pid] > 80

    # When league_exp dominates snap_0..snap_3 but loses to snap_4, PFSP shifts focus to snap_4
    for sid in snap_ids[:4]:
        league.record_match("league_exp", sid, wins_a=18, draws=0, losses_a=2)
    league.record_match("league_exp", snap_ids[4], wins_a=2, draws=0, losses_a=18)

    dist_after = league.matchmaking_distribution("league_exp")
    assert dist_after[snap_ids[4]] > 10.0 * dist_after[snap_ids[0]]

    # League exploiter threshold check aggregates across league matches (74 wins / 100 = 0.74 >= 0.70)
    should_reset, reason = league.should_snapshot_and_reset("league_exp", steps_trained=500_000)
    assert should_reset is True
    assert "win_threshold_reached" in reason


def test_elo_ordering_matches_simulated_win_rate_hierarchy():
    league = LeagueManager(LeagueConfig(anchor_elo=1000.0))
    # True hidden strengths: p0 < p1 < p2 < p3 < p4
    true_strengths = [800.0, 950.0, 1100.0, 1250.0, 1450.0]
    names = [f"tier_{i}" for i in range(len(true_strengths))]
    league.add_main(names[-1], step=500)
    for i, name in enumerate(names[:-1]):
        league.add_snapshot(name, step=100 * (i + 1), parent_id=names[-1])

    # Simulate exact expected Bradley-Terry match counts across all pairs
    n_matches = 200
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            p_ij = 1.0 / (1.0 + 10.0 ** ((true_strengths[j] - true_strengths[i]) / 400.0))
            wins_i = round(n_matches * p_ij)
            losses_i = n_matches - wins_i
            league.record_match(names[i], names[j], wins_a=wins_i, draws=0, losses_a=losses_i, recompute_elo=False)

    elos = league.recompute_elo()
    # Strict monotonic ordering matching true strengths
    for i in range(len(names) - 1):
        assert elos[names[i]] < elos[names[i + 1]]

    # Relative Elo differences match true differences closely
    est_diff = elos[names[-1]] - elos[names[0]]
    true_diff = true_strengths[-1] - true_strengths[0]
    assert abs(est_diff - true_diff) < 25.0


def test_max_snapshots_pruning_keeps_strongest_and_diverse_opponents():
    cfg = LeagueConfig(max_snapshots=5, anchor_elo=1000.0)
    league = LeagueManager(cfg)
    league.add_main("main", step=1_000_000)

    # Create 10 snapshots with a clear skill gradient + a specialist counter against main
    # Register them with high capacity first, play matches to establish Elo, then prune to 5
    league.cfg.max_snapshots = 20
    snaps = []
    for i in range(10):
        origin = [LeagueRole.MAIN, LeagueRole.MAIN_EXPLOITER, LeagueRole.LEAGUE_EXPLOITER][i % 3]
        sid = f"snap_{i}"
        league.add_snapshot(sid, step=10_000 * (i + 1), parent_id="main", origin_role=origin)
        snaps.append(sid)

    # Establish clear Elo hierarchy via matches against main:
    # snap_9 strongest (beats main 18-2), snap_8 second (16-4), snap_7 (14-6), ..., snap_0 weakest (1-19)
    win_table = [1, 2, 3, 4, 6, 8, 10, 14, 16, 18]
    for sid, snap_wins in zip(snaps, win_table):
        league.record_match(sid, "main", wins_a=snap_wins, draws=0, losses_a=20 - snap_wins, recompute_elo=False)
    league.recompute_elo()

    # Now tighten max_snapshots to 5 and prune
    league.cfg.max_snapshots = 5
    pruned = league.prune_snapshots()

    remaining_snaps = league.list_players(role=LeagueRole.PAST_SNAPSHOT)
    remaining_ids = {p.player_id for p in remaining_snaps}
    assert len(remaining_snaps) == 5
    assert len(pruned) == 5
    # Active main is never pruned
    assert "main" in league.players
    # Strongest snapshots are retained
    assert "snap_9" in remaining_ids
    assert "snap_8" in remaining_ids
    # Diverse origin roles are preserved across the surviving snapshots
    surviving_origins = {p.origin_role for p in remaining_snaps}
    assert len(surviving_origins) == 3
    # Elo span across kept snapshots demonstrates diversity (not only clustered at top)
    surviving_elos = [p.elo for p in remaining_snaps]
    assert max(surviving_elos) - min(surviving_elos) > 200.0


def test_summary_state_dict_and_json_round_trip(tmp_path):
    cfg = LeagueConfig(pfsp_p=2.5, self_play_prob=0.40, hard_opponent_prob=0.10, max_snapshots=16, seed=13)
    league = LeagueManager(cfg)
    league.add_main("main", checkpoint_path="ckpts/main.pt", step=500_000)
    league.add_main_exploiter("main_exp", parent_id="main", checkpoint_path="ckpts/mexp.pt", step=500_000)
    league.add_league_exploiter("league_exp", checkpoint_path="ckpts/lexp.pt", step=500_000)
    s1 = league.snapshot_player("main", "ckpts/main_250k.pt", step=250_000)

    league.record_match("main", s1.player_id, wins_a=14, draws=2, losses_a=4)
    league.record_match("main_exp", "main", wins_a=12, draws=1, losses_a=7)
    league.record_match("league_exp", s1.player_id, wins_a=15, draws=0, losses_a=5)
    league.record_goals("main", "league_exp", goals_a=3, goals_b=1)

    # Summary is strictly JSON-serializable (no NaN/Inf) and ready for Web UI League tab
    summary = league.summary()
    raw_summary = json.dumps(summary, allow_nan=False)
    parsed_summary = json.loads(raw_summary)

    assert len(parsed_summary["leaderboard"]) == 4
    assert parsed_summary["leaderboard"][0]["elo"] >= parsed_summary["leaderboard"][-1]["elo"]
    assert len(parsed_summary["active_exploiters"]) == 2
    pm = parsed_summary["payoff_matrix"]
    assert len(pm["player_ids"]) == 4
    assert len(pm["win_rates"]) == 4 and len(pm["win_rates"][0]) == 4
    assert len(pm["matches"]) == 4 and len(pm["records"]) == 4
    # Web UI runner compatibility keys
    assert len(parsed_summary["checkpoints"]) == 4
    assert len(parsed_summary["elo_history"]) == 4
    assert len(parsed_summary["matchups"]) >= 3

    # state_dict / load_state_dict round-trip
    sd = league.state_dict()
    json.dumps(sd, allow_nan=False)
    restored_sd = LeagueManager.from_state_dict(sd)
    assert restored_sd.cfg == league.cfg
    assert set(restored_sd.players.keys()) == set(league.players.keys())
    for pid in league.players:
        assert restored_sd.get_player(pid).elo == pytest.approx(league.get_player(pid).elo, abs=1e-6)
        assert restored_sd.get_player(pid).matches_played == league.get_player(pid).matches_played
    for a in league.players:
        for b in league.players:
            assert restored_sd.get_record(a, b) == league.get_record(a, b)

    # save_json / load_json round-trip (both classmethod and instance method!)
    out_path = tmp_path / "league.json"
    saved = league.save_json(out_path)
    assert saved.exists()
    with open(saved, "r", encoding="utf-8") as f:
        disk_data = json.load(f)
    assert "leaderboard" in disk_data and "payoff_matrix" in disk_data and "state" in disk_data

    # Classmethod call
    loaded_cls = LeagueManager.load_json(out_path)
    assert loaded_cls.cfg == league.cfg
    assert loaded_cls.get_record("main", s1.player_id) == (14, 2, 4)
    assert loaded_cls.get_player("main").elo == pytest.approx(league.get_player("main").elo, abs=1e-6)
    assert loaded_cls.matchmaking_distribution("main") == pytest.approx(league.matchmaking_distribution("main"))

    # Instance method call
    loaded_inst = LeagueManager()
    loaded_inst.load_json(out_path)
    assert loaded_inst.get_record("main_exp", "main") == (12, 1, 7)
    assert loaded_inst.get_record("main", "league_exp") == (1, 0, 0)


def test_edge_cases_disconnected_elo_single_player_and_auto_prune():
    # Empty league summary is valid strict JSON
    empty = LeagueManager()
    parsed_empty = json.loads(json.dumps(empty.summary(), allow_nan=False))
    assert parsed_empty["counts"]["total"] == 0
    assert parsed_empty["leaderboard"] == []

    # Single main plays self-play
    league = LeagueManager(LeagueConfig(max_snapshots=3, seed=21))
    league.add_main("main", checkpoint_path="ckpts/main.pt", step=0)
    assert league.matchmaking_distribution("main") == {"main": 1.0}
    assert league.sample_opponent("main") == "main"

    # Disconnected components both get valid relative Bradley-Terry Elo ratings
    league.add_snapshot("a1", step=100, parent_id="main")
    league.add_snapshot("b1", step=200)
    league.add_snapshot("b2", step=300)
    league.record_match("main", "a1", wins_a=18, draws=0, losses_a=2)
    league.record_match("b1", "b2", wins_a=18, draws=0, losses_a=2)
    league.record_result("b1", "b2", draw=True)
    assert league.get_player("main").elo > league.get_player("a1").elo
    assert league.get_player("b1").elo > league.get_player("b2").elo

    # Summary remains strictly JSON-serializable even with disconnected components
    json.dumps(league.summary(), allow_nan=False)

    # Auto-pruning via snapshot_player enforces max_snapshots and keeps the newly created snapshot
    new_snap = league.snapshot_player("main", "ckpts/main_400.pt", step=400)
    assert len(league.list_players(role=LeagueRole.PAST_SNAPSHOT)) == 3
    assert new_snap.player_id in league.players

    # Opponent checkpoints helper returns sorted (id, path, prob) tuples summing to 1
    ckpts = league.get_opponent_checkpoints("main")
    assert math.isclose(sum(prob for _, _, prob in ckpts), 1.0, rel_tol=1e-9)
    assert ckpts == sorted(ckpts, key=lambda t: (-t[2], t[0]))

