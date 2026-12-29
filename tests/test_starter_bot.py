"""Tests for the pre-tuned starter bot template (examples/starter_bot.py)."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import pytest
import torch

from eclipse_rl import Env, OpponentPool, PPO, PPOConfig, Starts, export_rlbot


def _load_starter():
    path = Path(__file__).resolve().parent.parent / "examples" / "starter_bot.py"
    spec = importlib.util.spec_from_file_location("starter_bot", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_starter_helpers_and_presets():
    sb = _load_starter()
    assert sb.parse_steps("500M") == 500_000_000
    assert sb.parse_steps("1.5B") == 1_500_000_000
    assert sb.parse_steps("250k") == 250_000
    assert sb.parse_hidden("256,512,256") == (256, 512, 256)
    assert abs(sb.cosine_decay(0, 5e-4, 2e-4, 100) - 5e-4) < 1e-12
    assert abs(sb.cosine_decay(100, 5e-4, 2e-4, 100) - 2e-4) < 1e-12
    assert abs(sb.cosine_decay(500, 5e-4, 2e-4, 100) - 2e-4) < 1e-12
    for name in ("fast", "balanced", "long"):
        assert name in sb.PRESETS


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_starter_reward_and_ppo_smoke(meshes, tmp_path):
    sb = _load_starter()
    rew = sb.StarterReward(device="cuda", gamma=0.99, vel_decay_steps=10_000)
    assert rew.recordable is True
    assert abs(rew.set_step(0) - rew.w_vel_start) < 1e-6
    assert abs(rew.set_step(10_000) - rew.w_vel_end) < 1e-6
    rew.set_step(0)

    env = Env(
        meshes,
        n_sims=16,
        team_size=1,
        tick_skip=8,
        starts=Starts(air=0.10, wall=0.05, shot=0.10, dribble=0.05),
        reward_fn=rew,
        seed=7,
    )
    cfg = PPOConfig(
        batch_size=512,
        minibatch_size=256,
        epochs=2,
        hidden=(128, 128),
        bootstrap_time_limit=True,
    )
    pool = OpponentPool(0.2, save_every=1, swap_every=1, size=4, seed=7)
    ppo = PPO([env], cfg, opponents=pool)
    try:
        for _ in range(2):
            info = ppo.train_iteration()
            lr, vel_w = sb.apply_schedules(ppo, [rew], 5e-4, 2e-4, 10_000)
            assert lr > 0.0 and vel_w > 0.0
            for k in ("policy_loss", "value_loss", "entropy", "sps"):
                assert torch.isfinite(torch.tensor(info[k])), f"non-finite {k}: {info[k]}"
            for term in ("goal", "pbrs", "power_touch", "vel_to_ball", "demo", "boost"):
                assert f"reward_share/{term}" in info
        ckpt = tmp_path / "ckpt_test.pt"
        ppo.save(str(ckpt))
        bot_dir = tmp_path / "exported_bot"
        export_rlbot(str(ckpt), str(bot_dir), name="StarterTest")
        assert (bot_dir / "policy.npz").is_file()
        assert (bot_dir / "bot.toml").is_file()
    finally:
        env.sim.close()
