"""Comprehensive CPU & CUDA test suite for EclipseRL v3.2 Auto-Tuner & Learner Upgrades."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from eclipse_rl.learner_v32 import (
    AutoTuner,
    AutoTunerConfig,
    GNSMonitor,
    HLGaussCritic,
    PopArtValueNorm,
    clip_advantages,
    compute_explained_variance,
    compute_model_health,
    decode_hl_gauss,
    dual_clip_ppo_loss,
    hl_gauss_loss,
    hl_gauss_targets,
    spo_loss,
    symexp,
    symlog,
)
from eclipse_rl.ppo import ActorCritic, PPO, PPOConfig

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


class _AsymmetricDummyEnv:
    """Minimal CPU/CUDA env stub supporting optional privileged critic observations."""

    can_truncate = False

    def __init__(
        self,
        obs_size: int = 16,
        critic_obs_size: int | None = None,
        n_actions: int = 9,
        n_sims: int = 4,
        n_cars: int = 2,
        device: str = "cpu",
    ):
        self.obs_size = obs_size
        self._critic_obs_size = critic_obs_size
        self.n_sims = n_sims
        self.n_cars = n_cars
        self.n_agents = n_sims * n_cars
        self.device = torch.device(device)
        self._g = torch.Generator(device=self.device).manual_seed(123)

        class _Act:
            n = n_actions

        self.actions = _Act()
        self._cur_obs = torch.zeros(self.n_agents, obs_size, device=self.device)
        self._cur_cobs = (
            torch.zeros(self.n_agents, critic_obs_size, device=self.device)
            if critic_obs_size is not None
            else None
        )

    def reset(self) -> torch.Tensor:
        self._cur_obs = torch.randn(self.n_agents, self.obs_size, device=self.device, generator=self._g)
        if self._cur_cobs is not None:
            self._cur_cobs = torch.randn(
                self.n_agents, self._critic_obs_size, device=self.device, generator=self._g
            )
        return self._cur_obs

    def critic_obs(self) -> torch.Tensor:
        assert self._cur_cobs is not None
        return self._cur_cobs


def _fill_rollout_buffers(ppo: PPO, seed: int = 0) -> None:
    """Populate PPO rollout buffers with synthetic data (works on CPU without simulator)."""
    g = torch.Generator(device=ppo.device).manual_seed(seed)
    all_d, bufs = ppo._slots[0]
    b = bufs[0]
    T, A = ppo.horizon, ppo.n_learning[0]
    n_actions = ppo.net.n_actions
    b["obs"].copy_(torch.randn(T, A, b["obs"].shape[-1], device=ppo.device, generator=g).to(b["obs"].dtype))
    if "critic_obs" in b:
        b["critic_obs"].copy_(
            torch.randn(T, A, b["critic_obs"].shape[-1], device=ppo.device, generator=g).to(b["critic_obs"].dtype)
        )
    b["act"].copy_(torch.randint(0, n_actions, (T, A), device=ppo.device, generator=g))
    with torch.no_grad():
        c_in = b["critic_obs"].reshape(T * A, -1) if "critic_obs" in b else None
        logits, vals = ppo.net.logits_and_value(b["obs"].reshape(T * A, -1), critic_obs=c_in)
        lp_all = torch.nn.functional.log_softmax(logits, dim=-1)
        lp = lp_all.gather(-1, b["act"].reshape(-1, 1)).squeeze(-1)
        b["logp"].copy_(lp.view(T, A))
        b["val"][:T].copy_(vals.view(T, A))
        b["val"][T].copy_(vals.view(T, A)[-1])
    b["rew"].copy_(torch.randn(T, A, device=ppo.device, generator=g))
    b["done"].copy_((torch.rand(T, A, device=ppo.device, generator=g) < 0.1).float())
    all_d["boot"].zero_()


# ==============================================================================
# 1. AutoTuner Tests
# ==============================================================================


def test_auto_tuner_kl_high_low_bounds_and_warmup():
    cfg = AutoTunerConfig(
        kl_target=0.015,
        kl_tolerance=1.5,
        lr_factor=1.5,
        lr_min=1e-4,
        lr_max=1e-3,
        warmup_steps=2,
        ema_alpha=1.0,
    )
    tuner = AutoTuner(cfg, initial_lr=5e-4)

    # Warmup steps must hold LR constant
    r1 = tuner.step({"approx_kl": 0.10})
    r2 = tuner.step({"approx_kl": 0.10})
    assert r1["lr_action"] == "warmup" and r2["lr_action"] == "warmup"
    assert tuner.lr == pytest.approx(5e-4)

    # High KL -> LR drops and clamps at lr_min
    r3 = tuner.step({"approx_kl": 0.05})
    assert r3["lr_action"] == "decrease"
    assert r3["lr"] < 5e-4
    assert any(e["kind"] == "lr_decrease" for e in r3["events"])

    for _ in range(10):
        tuner.step({"approx_kl": 0.08})
    assert tuner.lr == pytest.approx(cfg.lr_min)

    # Low KL -> LR rises and clamps at lr_max
    r_up = tuner.step({"approx_kl": 0.001})
    assert r_up["lr_action"] == "increase"
    assert r_up["lr"] > cfg.lr_min
    assert any(e["kind"] == "lr_increase" for e in r_up["events"])

    for _ in range(15):
        tuner.step({"approx_kl": 0.0005})
    assert tuner.lr == pytest.approx(cfg.lr_max)


def test_auto_tuner_clip_frac_ev_boost_entropy_and_plateau(tmp_path):
    cfg = AutoTunerConfig(
        kl_target=0.015,
        kl_tolerance=2.0,
        clip_frac_high=0.25,
        lr_factor=1.5,
        ema_alpha=1.0,
        ev_low_threshold=0.25,
        ev_patience=2,
        critic_boost_epochs=2,
        critic_lr_boost=1.5,
        entropy_low_threshold=0.2,
        plateau_patience=3,
    )
    tuner = AutoTuner(cfg, initial_lr=5e-4)

    # High clip_frac dampens LR even when KL is right on target
    res_clip = tuner.step({"approx_kl": 0.015, "clip_frac": 0.40})
    assert res_clip["lr_action"] == "decrease"
    assert res_clip["lr"] < 5e-4

    # 1st low EV step does not trigger yet (patience=2); 2nd triggers critic boost
    r_ev1 = tuner.step({"approx_kl": 0.015, "clip_frac": 0.05, "explained_variance": 0.10})
    assert r_ev1["extra_critic_epochs"] == 0 and r_ev1["critic_lr_scale"] == pytest.approx(1.0)
    r_ev2 = tuner.step({"approx_kl": 0.015, "clip_frac": 0.05, "explained_variance": 0.05})
    assert r_ev2["extra_critic_epochs"] == 2
    assert r_ev2["critic_lr_scale"] == pytest.approx(1.5)
    assert any(e["kind"] == "critic_boost" for e in r_ev2["events"])

    # EV recovery clears critic boost
    r_rec = tuner.step({"approx_kl": 0.015, "clip_frac": 0.05, "explained_variance": 0.65})
    assert r_rec["extra_critic_epochs"] == 0 and r_rec["critic_lr_scale"] == pytest.approx(1.0)
    assert any(e["kind"] == "critic_boost_cleared" for e in r_rec["events"])

    # Low entropy alert + eval_elo plateau detection
    r_ent = tuner.step({"approx_kl": 0.015, "entropy": 0.05, "eval_elo": 1200.0})
    assert any(e["kind"] == "low_entropy" for e in r_ent["events"])
    tuner.record_eval(eval_elo=1201.0)
    tuner.record_eval(eval_elo=1199.0)
    plat = tuner.record_eval(eval_elo=1202.0)
    assert any(e["kind"] == "eval_plateau" for e in plat)

    # state_dict / load_state_dict round-trip (including torch.save weights_only=True)
    sd = tuner.state_dict()
    ckpt = tmp_path / "tuner.pt"
    torch.save(sd, ckpt)
    loaded_sd = torch.load(ckpt, map_location="cpu", weights_only=True)

    tuner2 = AutoTuner()
    tuner2.load_state_dict(loaded_sd)
    assert tuner2.lr == pytest.approx(tuner.lr)
    assert tuner2.step_count == tuner.step_count
    assert tuner2.kl_ema == pytest.approx(tuner.kl_ema)
    assert tuner2.ev_ema == pytest.approx(tuner.ev_ema)
    assert tuner2.tuner_events == tuner.tuner_events


# ==============================================================================
# 2. GNSMonitor & Model Health Tests
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_gns_monitor_signal_noise_and_bcrit(device):
    torch.manual_seed(0)
    D = 4096

    # 1) Identical gradients -> ~100% signal share, b_crit == 0
    mon = GNSMonitor(D, device=device)
    g_const = torch.randn(D, device=device)
    for _ in range(8):
        mon.record_flat(g_const)
    res_sig = mon.compute(minibatch_size=256)
    assert res_sig["signal_share_pct"] == pytest.approx(100.0, abs=1e-3)
    assert math.isfinite(res_sig["b_simple"]) and res_sig["b_simple"] == pytest.approx(0.0, abs=1e-5)
    assert math.isfinite(res_sig["grad_snr"])

    # 2) Pure opposite gradients -> 0% signal share, finite b_crit
    mon.reset()
    mon.record_flat(g_const)
    mon.record_flat(-g_const)
    res_opp = mon.compute(minibatch_size=256)
    assert res_opp["signal_share_pct"] == pytest.approx(0.0, abs=1e-5)
    assert math.isfinite(res_opp["b_simple"]) and res_opp["b_simple"] > 0.0

    # 3) Zero-mean i.i.d. random noise -> very low signal share, finite b_crit
    mon.reset()
    for _ in range(16):
        mon.record_flat(torch.randn(D, device=device))
    res_noise = mon.compute(minibatch_size=256)
    assert res_noise["signal_share_pct"] < 10.0
    assert math.isfinite(res_noise["b_simple"]) and res_noise["b_simple"] > 0.0

    # 4) Mixed signal + noise -> intermediate signal share; higher noise raises b_crit
    def measure_mix(noise_scale: float) -> dict[str, float]:
        mon.reset()
        base = torch.ones(D, device=device)
        for _ in range(16):
            mon.record_flat(base + noise_scale * torch.randn(D, device=device))
        return mon.compute(minibatch_size=128)

    mix_low = measure_mix(0.5)
    mix_high = measure_mix(2.0)
    assert 50.0 < mix_low["signal_share_pct"] < 95.0
    assert 5.0 < mix_high["signal_share_pct"] < mix_low["signal_share_pct"]
    assert mix_high["b_simple"] > mix_low["b_simple"]


def test_compute_model_health_weight_norm_and_dormant_frac():
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.0)
    expected_norm = math.sqrt(sum(p.numel() for p in model.parameters()))
    h0 = compute_model_health(model)
    assert h0["weight_norm"] == pytest.approx(expected_norm, rel=1e-5)
    assert "dormant_frac" not in h0

    # Half the neurons completely dead, half active at 1.0 -> dormant_frac == 0.5
    act = torch.zeros(32, 8)
    act[:, :4] = 1.0
    h1 = compute_model_health(model, last_activations=act)
    assert h1["dormant_frac"] == pytest.approx(0.5)

    # All-zero layer -> dormant_frac == 1.0
    h2 = compute_model_health(model, last_activations=[torch.zeros(16, 8)])
    assert h2["dormant_frac"] == pytest.approx(1.0)


# ==============================================================================
# 3. HLGaussCritic + Symlog / Symexp Tests
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_symlog_symexp_roundtrip(device):
    x = torch.tensor([-1e5, -100.0, -1.5, -0.01, 0.0, 0.01, 1.5, 100.0, 1e5], device=device)
    y = symlog(x)
    x_rec = symexp(y)
    assert torch.allclose(x_rec, x, rtol=1e-5, atol=1e-5)
    # Overflow guard on extreme inputs
    assert torch.isfinite(symexp(torch.tensor([-500.0, 500.0], device=device))).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_symlog", [False, True])
def test_hl_gauss_targets_decode_and_convergence(device, use_symlog):
    torch.manual_seed(7)
    critic = HLGaussCritic(in_features=16, num_bins=51, v_min=-10.0, v_max=10.0, symlog_targets=use_symlog).to(device)

    # Exact expectation round-trip for interior targets
    vals = torch.tensor([-5.0, -1.25, 0.0, 2.5, 6.0], device=device)
    if use_symlog:
        vals = torch.tensor([-500.0, -12.0, 0.0, 15.0, 1000.0], device=device)
    probs = critic.hl_gauss_targets(vals)
    assert probs.shape == (len(vals), 51)
    assert (probs >= 0.0).all()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(len(vals), device=device), atol=1e-5)

    # Feeding log(probs) back through decode_value recovers exact targets
    decoded = critic.decode_value(probs.clamp_min(1e-12).log())
    tol_r = 2e-2 if use_symlog else 1e-3
    assert torch.allclose(decoded, vals, rtol=tol_r, atol=5e-2 if use_symlog else 1e-3)

    # Also verify standalone functional API matches module methods
    fn_probs = hl_gauss_targets(vals, num_bins=51, use_symlog=use_symlog)
    assert torch.allclose(fn_probs, probs, atol=1e-6)
    fn_dec = decode_hl_gauss(probs.clamp_min(1e-12).log(), critic.centers, use_symlog=use_symlog)
    assert torch.allclose(fn_dec, decoded, atol=1e-6)

    # Convergence on synthetic regression problem (2-layer MLP trunk + HLGaussCritic head)
    trunk = nn.Sequential(nn.Linear(16, 64), nn.SiLU()).to(device)
    head = HLGaussCritic(in_features=64, num_bins=51, v_min=-10.0, v_max=10.0, symlog_targets=use_symlog).to(device)
    X = torch.randn(256, 16, device=device)
    w_true = torch.randn(16, device=device)
    y_true = (X @ w_true) * (20.0 if use_symlog else 1.5)
    y_true = y_true.clamp(-500.0, 500.0) if use_symlog else y_true.clamp(-7.0, 7.0)

    opt = torch.optim.Adam(list(trunk.parameters()) + list(head.parameters()), lr=1e-2)
    with torch.no_grad():
        init_mae = (head.predict_value(trunk(X)) - y_true).abs().mean().item()
    for _ in range(200):
        logits = head(trunk(X))
        loss = head.hl_gauss_loss(logits, y_true)
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        assert torch.isfinite(head.head.weight.grad).all()
        opt.step()
    with torch.no_grad():
        final_mae = (head.predict_value(trunk(X)) - y_true).abs().mean().item()
    assert final_mae < init_mae * 0.25


# ==============================================================================
# 4. PopArtValueNorm Tests
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_popart_preserves_unnormalized_output_precisely(device):
    torch.manual_seed(11)
    layer = nn.Linear(32, 1).to(device)
    popart = PopArtValueNorm(beta=0.1).to(device)
    h = torch.randn(64, 32, device=device)

    for returns in (
        torch.randn(512, device=device) * 2.0 + 1.0,
        torch.randn(512, device=device) * 10.0 + 25.0,    # sudden curriculum reward shift!
        torch.randn(512, device=device) * 0.25 - 15.0,    # sudden negative/scale shift!
    ):
        with torch.no_grad():
            v_before = popart.denormalize(layer(h).squeeze(-1))
        popart.update(returns, layer)
        with torch.no_grad():
            v_after = popart.denormalize(layer(h).squeeze(-1))
        max_err = (v_after - v_before).abs().max().item()
        assert max_err < 1e-5, f"PopArt output drifted by {max_err}"

    # Verify exact invariance even under extreme 250x shifts in float64 precision
    layer64 = nn.Linear(32, 1, dtype=torch.float64, device=device)
    popart64 = PopArtValueNorm(beta=0.1).to(device)
    h64 = h.double()
    v0 = popart64.denormalize(layer64(h64).squeeze(-1))
    popart64.update(torch.randn(512, device=device) * 50.0 + 250.0, layer64)
    v1 = popart64.denormalize(layer64(h64).squeeze(-1))
    assert (v1 - v0).abs().max().item() < 1e-11

    # Verify normalize / denormalize exact round-trip & state_dict
    raw = torch.randn(32, device=device) * 100.0
    assert torch.allclose(popart.denormalize(popart.normalize(raw)), raw, atol=1e-4, rtol=1e-5)

    popart2 = PopArtValueNorm().to(device)
    popart2.load_state_dict(popart.state_dict())
    assert torch.equal(popart.mean, popart2.mean) and torch.equal(popart.std, popart2.std)


# ==============================================================================
# 5. Noise-Filtering Policy Losses (Dual-Clip, SPO, Advantage Clamping)
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_dual_clip_spo_and_adv_clip(device):
    torch.manual_seed(13)

    # clip_advantages
    adv_raw = torch.tensor([-10.0, -2.0, 0.5, 12.0], device=device)
    assert torch.equal(clip_advantages(adv_raw, 0.0), adv_raw)
    assert torch.equal(clip_advantages(adv_raw, 3.0), torch.tensor([-3.0, -2.0, 0.5, 3.0], device=device))

    # Dual-Clip PPO prevents negative-advantage explosion when ratio >> 1 + clip
    logp_old = torch.zeros(4, device=device)
    logp_big = torch.full((4,), math.log(10.0), device=device, requires_grad=True)  # ratio = 10
    adv_neg = torch.full((4,), -2.0, device=device)
    loss_dc, kl_dc, cf_dc = dual_clip_ppo_loss(logp_big, logp_old, adv_neg, clip=0.2, dual_clip_c=3.0)
    # Standard PPO would give -min(10*(-2), 1.2*(-2)) = +20.0; Dual-Clip caps at -max(-20, 3*(-2)) = +6.0!
    assert loss_dc.item() == pytest.approx(6.0, abs=1e-4)
    assert kl_dc.item() > 0.0 and cf_dc.item() == pytest.approx(1.0)
    loss_dc.backward()
    assert torch.isfinite(logp_big.grad).all()

    # For positive advantages, Dual-Clip matches standard PPO clip exactly
    adv_pos = torch.full((4,), 2.0, device=device)
    logp_p = torch.full((4,), math.log(1.5), device=device)
    loss_dc_pos, _, _ = dual_clip_ppo_loss(logp_p, logp_old, adv_pos, clip=0.2, dual_clip_c=3.0)
    assert loss_dc_pos.item() == pytest.approx(-1.2 * 2.0, abs=1e-5)

    # SPO optimum peaks at r = 1 + clip for adv > 0 and r = 1 - clip for adv < 0
    eps = 0.2
    r_grid = torch.tensor([0.6, 0.8, 1.0, 1.2, 1.4], device=device)
    lp_grid = r_grid.log()
    losses_pos = [spo_loss(lp_grid[i:i+1], torch.zeros(1, device=device), torch.ones(1, device=device), clip=eps)[0].item()
                  for i in range(len(r_grid))]
    losses_neg = [spo_loss(lp_grid[i:i+1], torch.zeros(1, device=device), -torch.ones(1, device=device), clip=eps)[0].item()
                  for i in range(len(r_grid))]
    assert int(torch.tensor(losses_pos).argmin().item()) == 3  # r = 1.2
    assert int(torch.tensor(losses_neg).argmin().item()) == 1  # r = 0.8

    # SPO gradients are finite and non-zero even outside [1-eps, 1+eps]
    lp_out = torch.tensor([math.log(1.5)], device=device, requires_grad=True)
    l_spo, kl_spo, _ = spo_loss(lp_out, torch.zeros(1, device=device), torch.ones(1, device=device), clip=eps)
    l_spo.backward()
    assert torch.isfinite(lp_out.grad).all() and lp_out.grad.abs().item() > 0.0 and kl_spo.item() > 0.0


# ==============================================================================
# 6. ActorCritic & PPO End-to-End CPU/CUDA Integration Tests (CI-Safe!)
# ==============================================================================


def test_actor_critic_asymmetric_hl_gauss_and_popart_roundtrip():
    # Privileged / asymmetric critic + HL-Gauss + symlog
    cfg = dict(
        hidden=(32, 32), shared_layers=1, activation="silu", norm="rmsnorm",
        critic_obs_size=40, critic_type="hl_gauss", hl_gauss_bins=31, symlog_targets=True,
    )
    net = ActorCritic(16, 9, **cfg)
    rebuilt = ActorCritic.from_weights(net.state_dict(), cfg)
    obs = torch.randn(8, 16)
    c_obs = torch.randn(8, 40)
    lg1, v1 = net.logits_and_value(obs, critic_obs=c_obs)
    lg2, v2 = rebuilt.logits_and_value(obs, critic_obs=c_obs)
    assert lg1.shape == (8, 9) and v1.shape == (8,)
    assert torch.allclose(lg1, lg2, atol=1e-6) and torch.allclose(v1, v2, atol=1e-6)
    # Direct value() with privileged obs
    assert torch.allclose(net.value(c_obs), v1, atol=1e-6)

    # PopArt round-trip
    cfg_p = dict(hidden=(24,), use_popart=True)
    net_p = ActorCritic(16, 9, **cfg_p)
    net_p.popart.update(torch.randn(128) * 10.0 + 5.0, net_p.critic_output_linear())
    rebuilt_p = ActorCritic.from_weights(net_p.state_dict(), cfg_p)
    assert torch.allclose(net_p.value(obs), rebuilt_p.value(obs), atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_ppo_v32_auto_tuner_hl_gauss_dual_clip_decoupled_critic(tmp_path, device):
    env = _AsymmetricDummyEnv(obs_size=16, critic_obs_size=28, n_actions=9, device=device)
    cfg = PPOConfig(
        batch_size=64,
        minibatch_size=32,
        epochs=2,
        hidden=(32, 32),
        shared_layers=1,
        auto_tuner=True,
        kl_target=0.015,
        lr=5e-4,
        lr_min=1e-5,
        lr_max=3e-3,
        track_gns=True,
        critic_type="hl_gauss",
        hl_gauss_bins=31,
        symlog_targets=True,
        critic_lr=2e-3,
        critic_epochs=2,
        policy_loss="dual_clip",
        dual_clip_c=3.0,
        adv_clip=5.0,
        critic_obs_size=28,
        cuda_graphs=False,
    )
    ppo = PPO([env], cfg, device=device)
    assert ppo._critic_opt is not None
    assert ppo.auto_tuner is not None

    # Verify critic-only gradient step modifies critic weights while leaving policy weights untouched
    _fill_rollout_buffers(ppo, seed=1)
    ppo._update_enqueue(0)
    pol_before = [p.detach().clone() for p in ppo.net.policy.parameters()]
    crit_before = [p.detach().clone() for p in ppo.net.critic.parameters()]
    ppo._idx[:32].copy_(torch.arange(32, device=ppo.device))
    ppo._critic_gradient(32, do_opt=True, slot=0)
    assert all(torch.equal(a, b) for a, b in zip(pol_before, ppo.net.policy.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(crit_before, ppo.net.critic.parameters()))

    # Full update returns all finite v3.2 telemetry keys
    _fill_rollout_buffers(ppo, seed=2)
    info = ppo.update(0)
    for key in ("policy_loss", "value_loss", "entropy", "clip_frac", "approx_kl",
                "signal_share_pct", "grad_snr", "b_crit", "weight_norm",
                "explained_variance", "lr", "critic_lr"):
        assert key in info, f"missing key {key}"
        assert math.isfinite(info[key]), f"non-finite {key}={info[key]}"
    assert 0.0 <= info["signal_share_pct"] <= 100.0

    # Checkpoint save & load round-trip (weights_only=True safe)
    ckpt = str(tmp_path / "v32_ck.pt")
    ppo.save(ckpt)
    ppo2 = PPO([_AsymmetricDummyEnv(obs_size=16, critic_obs_size=28, n_actions=9, device=device)], cfg, device=device)
    ppo2.load(ckpt)
    assert all(torch.equal(a, b) for a, b in zip(ppo.net.parameters(), ppo2.net.parameters()))
    assert ppo2.auto_tuner.lr == pytest.approx(ppo.auto_tuner.lr)
    assert ppo2.auto_tuner.step_count == ppo.auto_tuner.step_count


@pytest.mark.parametrize("device", DEVICES)
def test_ppo_v32_popart_spo_and_muon_critic_lr(tmp_path, device):
    env = _AsymmetricDummyEnv(obs_size=32, n_actions=9, device=device)
    cfg = PPOConfig(
        batch_size=64,
        minibatch_size=32,
        epochs=2,
        hidden=(64, 64),
        optimizer="muon",
        muon_lr=0.01,
        lr=3e-4,
        critic_lr=1e-3,
        critic_epochs=1,
        use_popart=True,
        policy_loss="spo",
        adv_clip=4.0,
        cuda_graphs=False,
    )
    ppo = PPO([env], cfg, device=device)
    _fill_rollout_buffers(ppo, seed=5)
    info = ppo.update(0)
    assert all(math.isfinite(v) for v in info.values())
    assert ppo.net.popart._debias.item() > 0.0

    ckpt = str(tmp_path / "popart_spo_muon.pt")
    ppo.save(ckpt)
    ppo2 = PPO([_AsymmetricDummyEnv(obs_size=32, n_actions=9, device=device)], cfg, device=device)
    ppo2.load(ckpt)
    assert torch.equal(ppo.net.popart.mean, ppo2.net.popart.mean)
    assert torch.equal(ppo.net.popart.std, ppo2.net.popart.std)


def test_explained_variance_helper():
    y = torch.linspace(-5.0, 5.0, 100)
    assert compute_explained_variance(y, y).item() == pytest.approx(1.0, abs=1e-5)
    assert compute_explained_variance(torch.zeros_like(y), y).item() == pytest.approx(0.0, abs=1e-5)
    assert compute_explained_variance(-y, y).item() < 0.0


# ==============================================================================
# 7. Real GPU Simulator Integration Tests (Guarded for CPU-only CI)
# ==============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU simulator test")
@pytest.mark.parametrize("mode", ["hl_gauss_dual_clip_tuner", "popart_spo"])
def test_ppo_v32_gpu_sim_with_cuda_graphs(meshes, tmp_path, mode):
    from eclipse_rl import Env

    env = Env(meshes, 64, team_size=1, seed=29, timeout_seconds=2.0)
    if mode == "hl_gauss_dual_clip_tuner":
        cfg = PPOConfig(
            batch_size=1024,
            minibatch_size=512,
            epochs=2,
            hidden=(64, 64),
            shared_layers=1,
            auto_tuner=True,
            kl_target=0.015,
            track_gns=True,
            critic_type="hl_gauss",
            hl_gauss_bins=51,
            symlog_targets=True,
            critic_lr=1e-3,
            critic_epochs=1,
            policy_loss="dual_clip",
            dual_clip_c=3.0,
            adv_clip=5.0,
            cuda_graphs=True,
        )
    else:
        cfg = PPOConfig(
            batch_size=1024,
            minibatch_size=512,
            epochs=2,
            hidden=(64, 64),
            track_gns=True,
            use_popart=True,
            policy_loss="spo",
            adv_clip=5.0,
            cuda_graphs=True,
        )

    ppo = PPO([env], cfg, device="cuda")
    for _ in range(4):
        info = ppo.train_iteration()
        assert all(math.isfinite(v) for v in info.values()), f"Non-finite values in {info}"
        assert 0.0 <= info["signal_share_pct"] <= 100.0
        assert info["weight_norm"] > 0.0

    ckpt = str(tmp_path / f"gpu_{mode}.pt")
    ppo.save(ckpt)
    env2 = Env(meshes, 64, team_size=1, seed=29, timeout_seconds=2.0)
    ppo2 = PPO([env2], cfg, device="cuda")
    ppo2.load(ckpt)
    info2 = ppo2.train_iteration()
    assert all(math.isfinite(v) for v in info2.values())
    env.sim.close()
    env2.sim.close()
