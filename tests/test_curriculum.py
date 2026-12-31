"""CPU-CI safe tests for EclipseRL v3.2 Automated Stat-Driven Curriculum Engine."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from eclipse_rl.curriculum import (
    CurriculumScheduler,
    CurriculumStage,
    StageCondition,
    extract_reward_weights_from_recipe,
    extract_state_weights_from_recipe,
    make_default_curriculum,
)
from eclipse_rl.env import DefaultReward
from eclipse_rl.fused_v3 import ConfigurableReward, RewardWeights
from eclipse_rl.starts import Starts
from eclipse_rl.ui.studio import (
    BUILTIN_REWARD_PRESETS,
    BUILTIN_STATE_PRESETS,
    CombinedReward,
    StudioStore,
    build_reward_from_recipe,
    evaluate_reward_fn,
)


# --------------------------------------------------------------------------- 1. StageCondition & Hysteresis
def test_condition_patience_hysteresis_blocks_noisy_spikes():
    """2 consecutive spikes must not trigger patience=3; 3 consecutive hits advance."""
    s1 = CurriculumStage(
        name="Stage 1",
        reward_weights={"goal": 10.0, "touch": 2.0},
        advance_on=[StageCondition(metric="touch_rate", op=">=", threshold=0.30, patience=3)],
    )
    s2 = CurriculumStage(
        name="Stage 2",
        reward_weights={"goal": 15.0, "touch": 0.5},
    )
    sched = CurriculumScheduler([s1, s2])

    # Two spikes -> streak 1, 2 -> must NOT advance
    r1 = sched.step({"steps": 100, "touch_rate": 0.35})
    assert not r1["transitioned"]
    assert sched.stage_index == 0
    assert s1.advance_on[0].streak == 1

    r2 = sched.step({"steps": 200, "touch_rate": 0.40})
    assert not r2["transitioned"]
    assert sched.stage_index == 0
    assert s1.advance_on[0].streak == 2

    # Drop below threshold -> streak resets to 0
    r3 = sched.step({"steps": 300, "touch_rate": 0.20})
    assert not r3["transitioned"]
    assert sched.stage_index == 0
    assert s1.advance_on[0].streak == 0

    # Another 2 spikes + NaN -> streak resets again
    assert not sched.step({"steps": 400, "touch_rate": 0.50})["transitioned"]
    assert not sched.step({"steps": 500, "touch_rate": 0.50})["transitioned"]
    assert not sched.step({"steps": 600, "touch_rate": float("nan")})["transitioned"]
    assert s1.advance_on[0].streak == 0

    # Now 3 consecutive valid checks -> advances on the 3rd
    assert not sched.step({"steps": 700, "touch_rate": 0.30})["transitioned"]
    assert not sched.step({"steps": 800, "touch_rate": 0.31})["transitioned"]
    r_adv = sched.step({"steps": 900, "touch_rate": 0.32})
    assert r_adv["transitioned"] is True
    assert r_adv["previous_stage"] == "Stage 1"
    assert r_adv["stage_name"] == "Stage 2"
    assert sched.stage_index == 1


def test_condition_operators_and_metric_aliases():
    assert StageCondition("x", ">=", 5.0, patience=1).evaluate({"x": 5.0}) is True
    assert StageCondition("x", ">", 5.0, patience=1).evaluate({"x": 5.0}) is False
    assert StageCondition("x", ">", 5.0, patience=1).evaluate({"x": 5.01}) is True
    assert StageCondition("x", "<=", 2.0, patience=1).evaluate({"x": 2.0}) is True
    assert StageCondition("x", "<", 2.0, patience=1).evaluate({"x": 2.0}) is False
    assert StageCondition("x", "==", 1.5, patience=1).evaluate({"x": 1.5}) is True
    assert StageCondition("x", "!=", 1.5, patience=1).evaluate({"x": 1.5}) is False
    assert StageCondition("x", "!=", 1.5, patience=1).evaluate({"x": 2.0}) is True

    # LiveBridge aliases: ev <-> explained_variance, step <-> steps
    c_ev = StageCondition("explained_variance", ">=", 0.6, patience=1)
    assert c_ev.evaluate({"ev": 0.72}) is True
    assert c_ev.last_value == pytest.approx(0.72)

    c_steps = StageCondition("steps", ">=", 1000, patience=1)
    assert c_steps.evaluate({"step": 1500}) is True

    # Missing metric returns False without crashing
    c_missing = StageCondition("elo", ">=", 1200, patience=1)
    assert c_missing.evaluate({"touch_rate": 0.5}) is False
    assert c_missing.last_value is None


def test_condition_all_of_and_any_of_composition():
    """Nested all_of and any_of update all child streaks cleanly without short-circuiting."""
    cond = StageCondition(
        all_of=[
            StageCondition("touch_rate", ">=", 0.3, patience=2),
            StageCondition(
                any_of=[
                    StageCondition("eval_win_rate", ">=", 0.6, patience=2),
                    StageCondition("elo", ">=", 1200.0, patience=2),
                ]
            ),
        ]
    )

    # Tick 1: touch_rate + elo met -> child streaks become 1, not yet patience=2
    assert cond.evaluate({"touch_rate": 0.4, "eval_win_rate": 0.4, "elo": 1250.0}) is False
    assert cond.all_of[0].streak == 1
    assert cond.all_of[1].any_of[1].streak == 1

    # Tick 2: touch_rate still met, elo still met -> both satisfied!
    assert cond.evaluate({"touch_rate": 0.45, "eval_win_rate": 0.4, "elo": 1260.0}) is True

    # Verify non-short-circuiting: when first child fails, second child STILL gets updated
    cond.reset()
    assert cond.evaluate({"touch_rate": 0.1, "elo": 1300.0}) is False
    assert cond.all_of[0].streak == 0
    assert cond.all_of[1].any_of[1].streak == 1


def test_min_steps_gates_advancement():
    s1 = CurriculumStage(
        name="Early",
        reward_weights={"goal": 10.0},
        min_steps=1000,
        advance_on=[StageCondition("touch_rate", ">=", 0.2, patience=2)],
    )
    s2 = CurriculumStage(name="Next", reward_weights={"goal": 20.0})
    sched = CurriculumScheduler([s1, s2])

    assert not sched.step({"steps": 300, "touch_rate": 0.5})["transitioned"]
    assert not sched.step({"steps": 700, "touch_rate": 0.5})["transitioned"]
    assert sched.stage_index == 0  # patience met, but steps < 1000

    res = sched.step({"steps": 1000, "touch_rate": 0.5})
    assert res["transitioned"] is True
    assert sched.stage_index == 1


# --------------------------------------------------------------------------- 2. Smooth Blending (Linear vs Cosine)
def test_smooth_weight_blending_linear_and_cosine():
    """Verify exact interpolation at alpha=0, 0.25, 0.5, 0.75, 1.0 for linear and cosine."""
    def _make_sched(mode: str) -> CurriculumScheduler:
        s1 = CurriculumStage(
            name="Dense",
            reward_weights={"goal": 10.0, "to_ball": 0.4, "touch": 2.0},
            state_weights={"kickoff": 1.0, "air": 0.0},
            advance_on=[StageCondition("touch_rate", ">=", 0.5, patience=1)],
        )
        s2 = CurriculumStage(
            name="Sparse",
            reward_weights={"goal": 20.0, "air_touch": 4.0},  # to_ball & touch dropped -> decay to 0
            state_weights={"kickoff": 0.4, "air": 0.6},
            blend_steps=1000,
            blend_mode=mode,
        )
        return CurriculumScheduler([s1, s2])

    lin = _make_sched("linear")
    cos = _make_sched("cosine")

    # Trigger transition at step=1000 -> alpha=0.0
    r_lin_0 = lin.step({"steps": 1000, "touch_rate": 0.8})
    r_cos_0 = cos.step({"steps": 1000, "touch_rate": 0.8})
    assert r_lin_0["transitioned"] is True
    assert r_cos_0["transitioned"] is True

    for res in (r_lin_0, r_cos_0):
        assert res["alpha"] == pytest.approx(0.0)
        assert res["blend_weight"] == pytest.approx(0.0)
        assert res["blending"] is True
        assert res["reward_weights"]["goal"] == pytest.approx(10.0)
        assert res["reward_weights"]["to_ball"] == pytest.approx(0.4)
        assert res["reward_weights"]["air_touch"] == pytest.approx(0.0)
        assert res["state_weights"]["kickoff"] == pytest.approx(1.0)
        assert res["state_weights"]["air"] == pytest.approx(0.0)

    # Quarter way (step=1250 -> alpha=0.25): linear=0.25, cosine=0.5*(1 - cos(pi/4)) ~= 0.1464466
    r_lin_q = lin.step({"steps": 1250})
    r_cos_q = cos.step({"steps": 1250})
    cos_q_expected = 0.5 * (1.0 - math.cos(math.pi * 0.25))
    assert r_lin_q["alpha"] == pytest.approx(0.25)
    assert r_lin_q["blend_weight"] == pytest.approx(0.25)
    assert r_cos_q["alpha"] == pytest.approx(0.25)
    assert r_cos_q["blend_weight"] == pytest.approx(cos_q_expected)
    assert r_lin_q["reward_weights"]["goal"] == pytest.approx(12.5)
    assert r_cos_q["reward_weights"]["goal"] == pytest.approx(10.0 + 10.0 * cos_q_expected)
    assert r_cos_q["reward_weights"]["goal"] < r_lin_q["reward_weights"]["goal"]

    # Halfway (step=1500 -> alpha=0.5): both linear & cosine equal 0.5
    r_lin_h = lin.step({"steps": 1500})
    r_cos_h = cos.step({"steps": 1500})
    for res in (r_lin_h, r_cos_h):
        assert res["alpha"] == pytest.approx(0.5)
        assert res["blend_weight"] == pytest.approx(0.5)
        assert res["reward_weights"]["goal"] == pytest.approx(15.0)
        assert res["reward_weights"]["to_ball"] == pytest.approx(0.2)
        assert res["reward_weights"]["touch"] == pytest.approx(1.0)
        assert res["reward_weights"]["air_touch"] == pytest.approx(2.0)
        assert res["state_weights"]["kickoff"] == pytest.approx(0.7)
        assert res["state_weights"]["air"] == pytest.approx(0.3)

    # Three-quarters (step=1750 -> alpha=0.75): cosine > linear
    r_lin_3q = lin.step({"steps": 1750})
    r_cos_3q = cos.step({"steps": 1750})
    cos_3q_expected = 0.5 * (1.0 - math.cos(math.pi * 0.75))
    assert r_cos_3q["blend_weight"] == pytest.approx(cos_3q_expected)
    assert r_cos_3q["reward_weights"]["goal"] > r_lin_3q["reward_weights"]["goal"]

    # Complete (step=2000 and step=2500 -> clamped at alpha=1.0)
    for st in (2000, 2500):
        r_lin_1 = lin.step({"steps": st})
        r_cos_1 = cos.step({"steps": st})
        for res in (r_lin_1, r_cos_1):
            assert res["alpha"] == pytest.approx(1.0)
            assert res["blend_weight"] == pytest.approx(1.0)
            assert res["blending"] is False
            assert res["reward_weights"]["goal"] == pytest.approx(20.0)
            assert res["reward_weights"]["to_ball"] == pytest.approx(0.0)
            assert res["reward_weights"]["touch"] == pytest.approx(0.0)
            assert res["reward_weights"]["air_touch"] == pytest.approx(4.0)
            assert res["state_weights"]["kickoff"] == pytest.approx(0.4)
            assert res["state_weights"]["air"] == pytest.approx(0.6)


def test_mid_blend_transition_preserves_continuity():
    """Advancing to Stage 3 mid-blend from Stage 1->2 snapshots the interpolated weights."""
    sched = CurriculumScheduler([
        CurriculumStage("S1", reward_weights={"goal": 0.0}, advance_on=[StageCondition("m", ">=", 1, patience=1)]),
        CurriculumStage("S2", reward_weights={"goal": 10.0}, blend_steps=100, advance_on=[StageCondition("m", ">=", 2, patience=1)]),
        CurriculumStage("S3", reward_weights={"goal": 20.0}, blend_steps=100),
    ])
    sched.step({"steps": 0, "m": 1})      # S1 -> S2 at step 0 (alpha=0, goal=0)
    r_mid = sched.step({"steps": 50, "m": 2})  # At step 50, S2 blend is at goal=5.0, then transitions to S3!
    assert r_mid["transitioned"] is True
    assert r_mid["stage_name"] == "S3"
    assert r_mid["alpha"] == pytest.approx(0.0)
    assert r_mid["reward_weights"]["goal"] == pytest.approx(5.0)  # No jump!

    r_s3_mid = sched.step({"steps": 100})
    assert r_s3_mid["reward_weights"]["goal"] == pytest.approx(12.5)  # Halfway between 5.0 and 20.0


# --------------------------------------------------------------------------- 3. Studio Recipes & apply_to_reward
def test_studio_json_recipe_loading_and_apply_to_reward(tmp_path: Path):
    """Load Studio exported reward & state recipe JSONs and update rewards in-place."""
    store = StudioStore(runs_dir=tmp_path / "runs")

    # Export a built-in Studio reward recipe and a state recipe to JSON files
    reward_preset_1 = BUILTIN_REWARD_PRESETS[0]  # Starter Balanced 2v2
    reward_preset_2 = BUILTIN_REWARD_PRESETS[2]  # Aerial & Mechanics
    state_preset_1 = BUILTIN_STATE_PRESETS[1]    # 2v2 Mixed Curriculum

    exp_r1 = store.export_recipe("reward", "stage1_starter", reward_preset_1)
    exp_r2 = store.export_recipe("reward", "stage2_aerial", reward_preset_2)
    exp_s1 = store.export_recipe("state", "stage1_states", state_preset_1)

    # Also test disabled component handling in a custom Studio recipe JSON
    custom_recipe_path = tmp_path / "disabled_term_recipe.json"
    custom_recipe_path.write_text(
        json.dumps({
            "schema": "eclipse_rl.reward_recipe.v1",
            "kind": "reward",
            "recipe": {
                "name": "Disabled Check",
                "components": [
                    {"id": "goal", "enabled": True, "weight": 14.0, "params": {}},
                    {"id": "to_ball", "enabled": False, "weight": 0.9, "params": {}},
                ],
            },
        }),
        encoding="utf-8",
    )
    extracted = extract_reward_weights_from_recipe(custom_recipe_path)
    assert extracted["goal"] == pytest.approx(14.0)
    assert extracted["to_ball"] == pytest.approx(0.0)

    # Construct CurriculumStages directly from Studio JSON file paths and raw preset dicts
    st1 = CurriculumStage(
        name="Starter",
        reward_weights=Path(exp_r1["path"]),
        state_weights=Path(exp_s1["path"]),
        advance_on=[StageCondition("touch_rate", ">=", 0.4, patience=1)],
    )
    st2 = CurriculumStage(
        name="Aerial",
        reward_weights=exp_r2["path"],  # string path
        state_weights=BUILTIN_STATE_PRESETS[0],  # raw Studio state preset dict (100% kickoff)
        blend_steps=100,
    )
    sched = CurriculumScheduler([st1, st2])

    assert st1.reward_weights["goal"] == pytest.approx(10.0)
    assert st1.reward_weights["concede"] == pytest.approx(-10.0)
    assert st1.reward_weights["touch"] == pytest.approx(1.0)
    assert st1.reward_weights["boost_pickup"] == pytest.approx(0.25)
    assert st1.reward_weights["team_spirit"] == pytest.approx(0.3)
    assert sum(st1.state_weights.values()) == pytest.approx(1.0)
    assert st1.state_weights["kickoff"] == pytest.approx(0.4)
    assert st1.state_weights["air"] == pytest.approx(0.2)

    # Build valid EclipseRL Starts from Studio-loaded state weights
    starts = sched.build_starts(pool=64)
    assert isinstance(starts, Starts)
    built_states = starts.build(n_cars=4, device="cpu")
    assert built_states.shape[0] >= 60

    # A) Apply in-place to ConfigurableReward
    cfg_rew = ConfigurableReward(RewardWeights(), force_pytorch=True)
    sched.apply_to_reward(cfg_rew)
    assert cfg_rew.weights.goal == pytest.approx(10.0)
    assert cfg_rew.weights.boost_pickup == pytest.approx(0.25)
    assert cfg_rew.weights.team_spirit == pytest.approx(0.3)

    # B) Apply in-place to RewardWeights directly
    rw_obj = RewardWeights()
    sched.apply_to_reward(rw_obj)
    assert rw_obj.boost_pickup == pytest.approx(0.25)

    # C) Apply in-place to CombinedReward compiled from Studio recipe
    combined: CombinedReward = build_reward_from_recipe(reward_preset_1, force_pytorch=True)
    # Transition to Aerial stage and finish blend
    sched.step({"steps": 1000, "touch_rate": 0.5})
    sched.step({"steps": 1100})
    assert sched.alpha == pytest.approx(1.0)
    assert sched.reward_weights["goal"] == pytest.approx(12.0)
    assert sched.reward_weights["air_touch"] == pytest.approx(3.0)
    assert sched.reward_weights["touch"] == pytest.approx(0.0)

    sched.apply_to_reward(cfg_rew)
    assert cfg_rew.weights.goal == pytest.approx(12.0)
    assert cfg_rew.weights.air_touch == pytest.approx(3.0)
    assert cfg_rew.weights.touch == pytest.approx(0.0)

    sched.apply_to_reward(combined)
    entry_map = {k: (sc, fn) for k, sc, fn in combined.entries}
    assert entry_map["goal"][1].weights.goal == pytest.approx(12.0)
    assert entry_map["touch"][1].weights.touch == pytest.approx(0.0)
    # Newly introduced air_touch term was automatically added to CombinedReward!
    assert "air_touch" in entry_map
    assert entry_map["air_touch"][1].weights.air_touch == pytest.approx(3.0)

    # Verify CombinedReward still evaluates cleanly on CPU Studio scenario after in-place update
    eval_res = evaluate_reward_fn(combined, scenario_id="aerial_touch", team_size=2)
    assert eval_res["ok"] is True
    assert eval_res["symmetry_ok"] is True
    assert eval_res["totals"]["air_touch"] > 0.0

    # Verify ConfigurableReward live tensor output changes after in-place update
    cfg_eval_before = evaluate_reward_fn(
        ConfigurableReward(RewardWeights(goal=10.0, concede=-10.0, touch=0.0, ball_to_goal=0.0, to_ball=0.0), force_pytorch=True),
        scenario_id="shot_and_goal",
        team_size=2,
    )
    cfg_live = ConfigurableReward(RewardWeights(goal=10.0, concede=-10.0, touch=0.0, ball_to_goal=0.0, to_ball=0.0), force_pytorch=True)
    sched.apply_to_reward(cfg_live, {"goal": 20.0, "concede": -20.0})
    cfg_eval_after = evaluate_reward_fn(cfg_live, scenario_id="shot_and_goal", team_size=2)
    assert cfg_eval_after["blue_total"] == pytest.approx(cfg_eval_before["blue_total"] * 2.0, rel=1e-4)

    # Verify ModeReward scale update inside CombinedReward (Hoops Dunk preset)
    hoops_preset = next(p for p in BUILTIN_REWARD_PRESETS if p["id"] == "hoops_dunk")
    hoops_combined = build_reward_from_recipe(hoops_preset, force_pytorch=True)
    sched.apply_to_reward(hoops_combined, {"hoops": 2.5, "air_touch": 1.5})
    hoops_entries = {k: (sc, fn) for k, sc, fn in hoops_combined.entries}
    assert hoops_entries["hoops"][0] == pytest.approx(2.5)
    assert hoops_entries["air_touch"][1].weights.air_touch == pytest.approx(1.5)

    # D) Apply in-place to DefaultReward
    def_rew = DefaultReward()
    sched.apply_to_reward(def_rew, {"goal": 15.0, "touch": 0.0, "to_ball": 0.05, "ball_to_goal": 0.9, "face_ball": 0.02})
    assert def_rew.w_goal == pytest.approx(15.0)
    assert def_rew.w_touch == pytest.approx(0.0)
    assert def_rew.w_vel_to_ball == pytest.approx(0.05)
    assert def_rew.w_ball_to_goal == pytest.approx(0.9)
    assert def_rew.w_face_ball == pytest.approx(0.02)

    # E) Apply overrides to PPO / Env-like objects
    mock_ppo = SimpleNamespace(
        cfg=SimpleNamespace(gamma=0.99, ent_coef=0.01, lr=3e-4),
        opt=SimpleNamespace(param_groups=[{"lr": torch.tensor(3e-4)}]),
        _lr=torch.tensor(3e-4),
    )
    mock_env = SimpleNamespace(mask_actions=False)
    applied_ov = sched.apply_overrides(
        ppo=mock_ppo,
        env=mock_env,
        overrides={"gamma": 0.995, "ent_coef": 0.005, "lr": 1e-4, "mask_actions": True},
    )
    assert applied_ov["gamma"] == pytest.approx(0.995)
    assert mock_ppo.cfg.gamma == pytest.approx(0.995)
    assert mock_ppo.cfg.ent_coef == pytest.approx(0.005)
    assert float(mock_ppo._lr.item()) == pytest.approx(1e-4)
    assert mock_env.mask_actions is True


# --------------------------------------------------------------------------- 4. JSON & state_dict Round-Trip
def test_json_and_state_dict_round_trip(tmp_path: Path):
    """to_json/from_json and state_dict/load_state_dict preserve config, streaks, and mid-blend state."""
    sched = make_default_curriculum(blend_mode="cosine")

    # Round-trip JSON string
    json_str = sched.to_json()
    from_str = CurriculumScheduler.from_json(json_str)
    assert from_str.name == sched.name
    assert len(from_str.stages) == 3
    assert [s.name for s in from_str.stages] == [s.name for s in sched.stages]
    assert from_str.stages[1].blend_steps == sched.stages[1].blend_steps
    assert from_str.stages[1].blend_mode == "cosine"

    # Round-trip JSON file path
    json_file = tmp_path / "curriculum.json"
    sched.to_json(json_file)
    from_file = CurriculumScheduler.from_json(json_file)
    assert from_file.to_dict() == sched.to_dict()

    # Advance partially through Stage 1 patience (streak=2 out of 3)
    sched.step({"steps": 1_000_000, "touch_rate": 0.30, "explained_variance": 0.60})
    sched.step({"steps": 1_500_000, "touch_rate": 0.32, "explained_variance": 0.62})
    assert sched.stage_index == 0
    assert sched.current_stage.advance_on[0].streak == 2

    # Save and restore state_dict mid-patience -> next single hit at min_steps must advance!
    ckpt_1 = sched.state_dict()
    resumed_1 = CurriculumScheduler.from_json(json_file)
    resumed_1.load_state_dict(ckpt_1)
    assert resumed_1.current_stage.advance_on[0].streak == 2
    assert resumed_1.current_stage.advance_on[1].streak == 2

    out_orig = sched.step({"steps": 2_000_000, "touch_rate": 0.35, "explained_variance": 0.65})
    out_res = resumed_1.step({"steps": 2_000_000, "touch_rate": 0.35, "explained_variance": 0.65})
    assert out_orig["transitioned"] is True
    assert out_res["transitioned"] is True
    assert out_orig["stage_index"] == out_res["stage_index"] == 1

    # Advance 40% into Stage 2 blend, checkpoint state_dict, resume, and verify exact match
    mid_orig = sched.step({"steps": 2_400_000, "goal_rate": 0.1, "eval_win_rate": 0.3})
    assert mid_orig["alpha"] == pytest.approx(0.4)
    assert mid_orig["blending"] is True

    ckpt_2 = sched.state_dict()
    resumed_2 = CurriculumScheduler.from_json(json_str)
    resumed_2.load_state_dict(ckpt_2)
    assert resumed_2.stage_index == 1
    assert resumed_2.alpha == pytest.approx(0.4)
    assert resumed_2.reward_weights == pytest.approx(sched.reward_weights)
    assert resumed_2.state_weights == pytest.approx(sched.state_weights)

    # Continue both schedulers identically
    next_orig = sched.step({"steps": 2_750_000, "goal_rate": 0.2})
    next_res = resumed_2.step({"steps": 2_750_000, "goal_rate": 0.2})
    assert next_res["alpha"] == pytest.approx(next_orig["alpha"])
    assert next_res["blend_weight"] == pytest.approx(next_orig["blend_weight"])
    assert next_res["reward_weights"] == pytest.approx(next_orig["reward_weights"])
    assert next_res["state_weights"] == pytest.approx(next_orig["state_weights"])

    # Also test to_json(include_state=True) full snapshot round-trip
    snap_path = tmp_path / "curriculum_with_state.json"
    sched.to_json(snap_path, include_state=True)
    snap_loaded = CurriculumScheduler.from_json(snap_path)
    assert snap_loaded.stage_index == sched.stage_index
    assert snap_loaded.alpha == pytest.approx(sched.alpha)
    assert snap_loaded.reward_weights == pytest.approx(sched.reward_weights)


# --------------------------------------------------------------------------- 5. Default Curriculum & Status UI
def test_make_default_curriculum_full_progression_and_status_dict():
    sched = make_default_curriculum()
    assert len(sched.stages) == 3
    assert sched.stages[0].name == "Ball Contact & Speed"
    assert sched.stages[1].name == "Shooting, Kickoffs & Aerials"
    assert sched.stages[2].name == "Full Sparse Competitive"

    # Stage 1 -> Stage 2
    for step in (1_000_000, 1_500_000):
        out = sched.step({"steps": step, "touch_rate": 0.30, "explained_variance": 0.60})
        assert not out["transitioned"]
    out = sched.step({"steps": 2_000_000, "touch_rate": 0.30, "explained_variance": 0.60})
    assert out["transitioned"] is True
    assert out["stage_name"] == "Shooting, Kickoffs & Aerials"
    assert out["overrides"]["opponent_pfsp"] is True

    # Stage 2 -> Stage 3 via goal_rate + elo (testing any_of branch) after min_steps=5M in Stage 2
    for step in (4_000_000, 6_000_000):
        out = sched.step({"steps": step, "goal_rate": 0.40, "eval_win_rate": 0.40, "elo": 1250.0})
        assert not out["transitioned"]
    out = sched.step({"steps": 7_000_000, "goal_rate": 0.42, "eval_win_rate": 0.40, "elo": 1260.0})
    assert out["transitioned"] is True
    assert out["stage_name"] == "Full Sparse Competitive"
    assert sched.is_final_stage is True

    # Final stage blends cleanly and never overflows
    out_end = sched.step({"steps": 10_000_000, "goal_rate": 0.99, "eval_win_rate": 0.99, "elo": 2000.0})
    assert out_end["transitioned"] is False
    assert out_end["alpha"] == pytest.approx(1.0)
    assert out_end["reward_weights"]["goal"] == pytest.approx(15.0)
    assert out_end["reward_weights"]["to_ball"] == pytest.approx(0.0)
    assert out_end["reward_weights"]["team_spirit"] == pytest.approx(0.8)
    assert out_end["reward_weights"]["zero_sum"] == pytest.approx(0.5)

    # status_dict must be cleanly JSON-serializable for Web UI display
    status = sched.status_dict()
    encoded = json.dumps(status)
    decoded = json.loads(encoded)
    assert decoded["stage_index"] == 2
    assert decoded["stage_count"] == 3
    assert decoded["is_final_stage"] is True
    assert len(decoded["history"]) == 2
    assert [s["completed"] for s in decoded["stages"]] == [True, True, False]
    assert [s["active"] for s in decoded["stages"]] == [False, False, True]


def test_implicit_step_counter_blending():
    """Blending works deterministically even when metrics omit 'steps'."""
    sched = CurriculumScheduler([
        CurriculumStage("A", reward_weights={"goal": 10.0}, advance_on=[StageCondition("ok", ">=", 1, patience=1)]),
        CurriculumStage("B", reward_weights={"goal": 20.0}, blend_steps=4, blend_mode="linear"),
    ])
    r0 = sched.step({"ok": 1})
    assert r0["transitioned"] is True
    assert r0["alpha"] == pytest.approx(0.0)
    assert r0["reward_weights"]["goal"] == pytest.approx(10.0)

    r1 = sched.step({})
    assert r1["alpha"] == pytest.approx(0.25)
    assert r1["reward_weights"]["goal"] == pytest.approx(12.5)

    r2 = sched.step({})
    assert r2["alpha"] == pytest.approx(0.5)
    assert r2["reward_weights"]["goal"] == pytest.approx(15.0)

    sched.step({})
    r4 = sched.step({})
    assert r4["alpha"] == pytest.approx(1.0)
    assert r4["reward_weights"]["goal"] == pytest.approx(20.0)


def test_validation_errors():
    with pytest.raises(ValueError):
        StageCondition(metric="", op=">=", threshold=0.5)
    with pytest.raises(ValueError):
        StageCondition(metric="touch_rate", op="~=", threshold=0.5)
    with pytest.raises(ValueError):
        StageCondition(metric="touch_rate", op=">=", threshold=0.5, patience=0)
    with pytest.raises(ValueError):
        StageCondition(all_of=[StageCondition("x")], any_of=[StageCondition("y")])
    with pytest.raises(ValueError):
        StageCondition(metric="x", all_of=[StageCondition("y")])
    with pytest.raises(ValueError):
        CurriculumScheduler([])
    with pytest.raises(ValueError):
        CurriculumStage(name="bad", blend_mode="quadratic")
    with pytest.raises(ValueError):
        extract_state_weights_from_recipe({"kickoff": -0.5})
