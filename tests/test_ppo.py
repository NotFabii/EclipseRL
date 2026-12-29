"""Learner details that do not need a simulator."""
import pytest
import torch

from eclipse_rl import DefaultObs, DefaultReward, Env, OpponentPool, PPO, PPOConfig
from eclipse_rl.ppo import ActorCritic, RunningStd


def test_running_std_equals_all_samples_at_once():
    x = torch.randn(10_000, dtype=torch.float64) * 3 + 2
    r = RunningStd("cpu")
    for part in x.split([1000, 5000, 4000]):
        r.update(len(part), part.sum(), part.square().sum())
    assert abs(r.std.item() - x.std(unbiased=False).item()) < 1e-3
    assert abs(r.mean.item() - x.mean().item()) < 1e-3


class CutEnv:
    """All matches end at the same time limit. Observations are 0 while playing and 1 in final states."""
    obs_size, n_cars, n_sims, n_agents, can_truncate = 1, 2, 100, 200, True

    class actions:
        n = 3

    def reset(self):
        return torch.zeros(200, 1)

    def final_obs(self, sims):
        return torch.ones(len(sims) * 2, 1)


def test_time_limit_uses_value_of_final_state():
    env = CutEnv()
    ppo = PPO([env], PPOConfig(batch_size=200, hidden=()), device="cpu")
    with torch.no_grad():
        ppo.net.critic[0].weight.fill_(5.0)
        ppo.net.critic[0].bias.fill_(2.0)                 # V(final) = 7, V(playing) = 2
    val = ppo._values(torch.zeros(200, 1))
    few = torch.zeros(100, dtype=torch.bool)
    few[[3, 50, 99]] = True
    boot = ppo._final_values(env, val, few.repeat_interleave(2)).view(100, 2)
    assert (boot[few] == 7).all() and (boot[~few] == 0).all()
    boot = ppo._final_values(env, val, torch.ones(200, dtype=torch.bool)).view(100, 2)[:, 0]
    assert (boot == 7).sum() == PPO.TRUNCATION_SLOTS and (boot == 2).sum() == 100 - PPO.TRUNCATION_SLOTS


class PythonReward(DefaultReward):
    """Not marked as recordable, so step() runs as Python code."""


@pytest.mark.parametrize("own_code, shared", [(False, 0), (True, 0), (False, 1)])
def test_recorded_training_is_bit_identical(meshes, own_code, shared):
    def train(graphs):
        torch.manual_seed(3)
        torch.cuda.manual_seed(3)
        envs = [Env(meshes, 256, team_size=t, seed=t, timeout_seconds=1.0, reward_fn=PythonReward() if own_code else None)
                for t in (1, 2)]
        cfg = PPOConfig(batch_size=9000, minibatch_size=4000, hidden=(64, 64), shared_layers=shared, bootstrap_time_limit=True,
                        cuda_graphs=graphs)
        ppo = PPO(envs, cfg, opponents=OpponentPool(0.2, save_every=2, swap_every=2))
        infos = []
        for i in range(8):
            if i == 5:                                    # all of this has to reach the recorded steps
                ppo.opt.param_groups[0]["lr"] = 1e-4
                cfg.ent_coef, cfg.clip = 0.05, 0.1
                envs[0].reward_fn.w_touch = 3.0
            infos.append({k: v for k, v in ppo.train_iteration().items() if k not in ("sps", "collect_s", "update_s")})
        assert (len(ppo._run_grad.graphs) > 0) == graphs and (len(ppo._run_step.graphs) > 0) == (graphs and not own_code)
        return infos, [p.detach().clone() for p in ppo.net.parameters()], [o.clone() for o in ppo.obs]

    (i0, w0, o0), (i1, w1, o1) = train(False), train(True)
    assert i0 == i1
    assert all(torch.equal(a, b) for a, b in zip(w0 + o0, w1 + o1))


def test_checkpoint_continues_exactly(meshes, tmp_path):
    def make():
        return PPO([Env(meshes, 128, seed=1)], PPOConfig(batch_size=2048, minibatch_size=1024, hidden=(32,)))

    a, b = make(), make()
    for _ in range(3):
        a.train_iteration()
        b.train_iteration()                               # b has recordings from before load()
    a.save(tmp_path / "c.pt")
    b.load(tmp_path / "c.pt")
    for src, dst in zip([a.obs[0], *a._all.values(), *a._bufs[0].values()], [b.obs[0], *b._all.values(), *b._bufs[0].values()]):
        dst.copy_(src)
    b._std.copy_(a._std)
    for p in (a, b):
        torch.cuda.manual_seed(0)
        p.update()
        p.update()
    assert all(torch.equal(x, y) for x, y in zip(a.net.parameters(), b.net.parameters()))


@pytest.mark.parametrize("shared", [0, 1, 2])
def test_network_comes_back_from_its_weights(shared):
    net = ActorCritic(20, 9, (16, 8), shared)
    again = ActorCritic.from_weights(net.state_dict())
    x = torch.randn(5, 20)
    for a, b in zip(net.logits_and_value(x), again.logits_and_value(x)):
        assert torch.equal(a, b)
    assert len(net.shared) == 2 * shared


@pytest.mark.parametrize("team", [1, 2, 3])
def test_unused_inputs_are_exactly_the_empty_ones(meshes, team):
    env = Env(meshes, 64, team_size=team, seed=2)
    seen = env.reset().abs().amax(0)
    for _ in range(60):
        seen = torch.maximum(seen, env.step(torch.randint(90, (env.n_agents,), device="cuda"))[0].abs().amax(0))
    slots = env.obs_size - env.obs_builder.CAR * 6                  # where the cars begin
    zero = [i for i in (seen == 0).nonzero().flatten().tolist() if i >= slots and (i - slots) % 19 != 18]
    assert zero == [i for i in env.unused_inputs if (i - slots) % 19 != 18]        # without is_demoed, which is rare
    assert len(env.unused_inputs) == 19 * (6 - 2 * team)


@pytest.mark.parametrize("shared", [0, 1])
def test_leaving_out_unused_inputs_changes_nothing(meshes, shared):
    env = Env(meshes, 64)
    obs = env.reset()
    for _ in range(20):
        obs, *_ = env.step(torch.randint(90, (env.n_agents,), device="cuda"))
    torch.manual_seed(0)
    net = ActorCritic(env.obs_size, 90, (32, 32), shared).cuda()

    def run(x):
        net.zero_grad(set_to_none=True)
        logits, val = net.logits_and_value(x)
        (logits.square().sum() + val.sum()).backward()
        return [logits, val] + [p.grad.clone() for p in net.parameters()]

    whole = run(obs)
    net.skip_inputs(env.unused_inputs)
    small = net.compact(obs)
    assert small.shape[1] == env.obs_size - 76
    for a, b in zip(whole, run(small)):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)


def test_own_observations_keep_all_inputs(meshes):
    class MyObs(DefaultObs):
        def __call__(self, s, prev_action):
            return super().__call__(s, prev_action) + 1.0

    env = Env(meshes, 8, obs_builder=MyObs())
    assert env.unused_inputs == []
    assert PPO([env], PPOConfig(batch_size=64, hidden=(8,))).net.inputs is None


@pytest.mark.parametrize("activation", ["relu", "silu", "gelu"])
@pytest.mark.parametrize("norm", ["none", "layernorm", "rmsnorm"])
def test_network_norms_and_activations(activation, norm):
    net = ActorCritic(20, 9, (16, 12), shared_layers=1, activation=activation, norm=norm)
    again = ActorCritic.from_weights(net.state_dict(), {"activation": activation, "norm": norm})
    x = torch.randn(5, 20)
    for a, b in zip(net.logits_and_value(x), again.logits_and_value(x)):
        assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("n_actions", [5, 90, 200])
@pytest.mark.parametrize("bf16", [False, True])
def test_fused_ppo_loss_and_sample_match_pytorch(meshes, n_actions, bf16):
    from eclipse_rl.sim import fused_ppo_loss, fused_sample_logits, has_fused_ppo

    if not has_fused_ppo():
        pytest.skip("fused PPO CUDA kernels not built")
    if bf16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 not supported on this GPU")
    torch.manual_seed(0)
    B = 256
    dtype = torch.bfloat16 if bf16 else torch.float32
    logits = torch.randn(B, n_actions, device="cuda", dtype=dtype)
    act = torch.randint(0, n_actions, (B,), device="cuda")
    logp_old = torch.randn(B, device="cuda")
    adv = torch.randn(B, device="cuda")
    val = torch.randn(B, device="cuda")
    ret = torch.randn(B, device="cuda")
    hyper = torch.tensor([0.2, 0.7, 0.015, 0.5], device="cuda")

    # Reference PyTorch autograd (computed in FP32 from the exact same quantized logits)
    lg_ref = logits.float().detach().requires_grad_(True)
    v_ref = val.detach().requires_grad_(True)
    lp_all = torch.nn.functional.log_softmax(lg_ref, -1)
    lp = lp_all.gather(-1, act[:, None]).squeeze(-1)
    ent = -(lp_all.exp() * lp_all).sum(-1)
    ratio = (lp - logp_old).exp()
    pg = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    vloss = (v_ref - ret).square()
    (pg.mean() + 0.7 * vloss.mean() - 0.015 * ent.mean()).backward()

    dlogits = torch.empty_like(logits)
    dval = torch.empty_like(val)
    rl = torch.empty(B, 4, device="cuda")
    fused_ppo_loss(logits, act, logp_old, adv, val, ret, hyper, dlogits, dval, rl)

    tol = 2e-3 if bf16 else 1e-5
    assert torch.allclose(dlogits.float(), lg_ref.grad, atol=tol, rtol=1e-2 if bf16 else 1e-4)
    assert torch.allclose(dval, v_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(rl[:, 0], pg.detach(), atol=1e-4)
    assert torch.allclose(rl[:, 1], vloss.detach(), atol=1e-4)
    assert torch.allclose(rl[:, 2], ent.detach(), atol=1e-4)

    # Sampling: deterministic argmax and stochastic logp parity
    a_det = torch.empty(B, dtype=torch.long, device="cuda")
    lp_det = torch.empty(B, device="cuda")
    fused_sample_logits(logits, None, a_det, lp_det)
    assert torch.equal(a_det, lg_ref.detach().argmax(-1))
    assert torch.allclose(lp_det, lp_all.detach().gather(-1, a_det[:, None]).squeeze(-1), atol=1e-4)

    u = torch.rand(B, device="cuda")
    a_sto = torch.empty(B, dtype=torch.long, device="cuda")
    lp_sto = torch.empty(B, device="cuda")
    fused_sample_logits(logits, u, a_sto, lp_sto)
    assert ((a_sto >= 0) & (a_sto < n_actions)).all()
    assert torch.allclose(lp_sto, lp_all.detach().gather(-1, a_sto[:, None]).squeeze(-1), atol=1e-4)


def test_ext_obs_asymmetric_latency_schedules_and_ema(meshes, tmp_path):
    from eclipse_rl import ExtObs

    env = Env(meshes, 64, n_cars=3, n_blue=1, seed=7, obs_builder=ExtObs(), latency=1, timeout_seconds=2.0)
    assert env.n_cars == 3 and env.n_blue == 1 and env.obs_size == ExtObs().size()
    assert len(env.unused_inputs) == ExtObs.CAR * 2  # slot 2 (2nd mate) and slot 5 (3rd opp) are empty for all cars in 1v2
    cfg = PPOConfig(batch_size=768, minibatch_size=256, hidden=(32, 32), shared_layers=1,
                    activation="silu", norm="rmsnorm", lr=5e-4, lr_end=1e-4,
                    ent_coef=0.02, ent_coef_end=0.005, schedule_steps=2000, ema_decay=0.9,
                    bootstrap_time_limit=True)
    ppo = PPO([env], cfg)
    for _ in range(4):
        info = ppo.train_iteration()
        assert all(torch.isfinite(torch.tensor(v)) for v in info.values())
    assert float(ppo._lr.item()) < 5e-4 and ppo.cfg.ent_coef < 0.02
    assert ppo.ema_net is not None
    # EMA weights differ from live weights after updates and survive save/load
    assert any(not torch.equal(a, b) for a, b in zip(ppo.net.parameters(), ppo.ema_net.parameters()))
    ck = str(tmp_path / "ck.pt")
    ppo.save(ck)
    ppo2 = PPO([Env(meshes, 64, n_cars=3, n_blue=1, seed=7, obs_builder=ExtObs(), latency=1, timeout_seconds=2.0)], cfg)
    ppo2.load(ck)
    assert all(torch.equal(a, b) for a, b in zip(ppo.ema_net.parameters(), ppo2.ema_net.parameters()))


@pytest.mark.parametrize("n_cars, n_blue", [(2, 1), (3, 1), (6, 3)])
def test_fused_default_obs_and_reward_match_pytorch(meshes, n_cars, n_blue):
    from eclipse_rl.sim import State, has_fused_env

    if not has_fused_env():
        pytest.skip("fused env CUDA kernels not built")
    rf = DefaultReward(w_goal=10.0, w_touch=1.2, w_vel_to_ball=0.3, w_ball_to_goal=0.5, w_face_ball=0.15)
    env = Env(meshes, 64, n_cars=n_cars, n_blue=n_blue, seed=11, reward_fn=rf)
    env.reset()
    for _ in range(10):
        obs_fused, rew_fused, _, _, goal = env.step(torch.randint(90, (env.n_agents,), device="cuda"))
    # Compare fused DefaultObs vs pure-PyTorch path (State without _raw triggers PyTorch fallback)
    s_view = env.sim.view()
    s_no_raw = State(**{f: getattr(s_view, f) for f in State.__dataclass_fields__})
    obs_ref = env.obs_builder(s_no_raw, env.prev_action)
    assert torch.allclose(obs_fused, obs_ref, atol=1e-5, rtol=1e-5)
    # Compare fused DefaultReward + term_sums vs pure-PyTorch DefaultReward.terms()
    env.term_sums.zero_()
    rew_fused2 = env._reward(goal)
    sums_fused = env.term_sums[:, :len(env.term_names)].clone()
    terms_ref = rf.terms(env.sim.final_view(), goal)
    rew_ref = sum(terms_ref.values())
    assert env.term_names == tuple(terms_ref.keys())
    assert torch.allclose(rew_fused2, rew_ref, atol=1e-5, rtol=1e-5)
    parts_ref = torch.stack(tuple(terms_ref.values()))
    sums_ref = torch.stack((parts_ref.sum((1, 2), dtype=torch.float64), parts_ref.abs().sum((1, 2), dtype=torch.float64)))
    assert torch.allclose(sums_fused, sums_ref, atol=1e-5, rtol=1e-5)


def test_swiglu_residual_and_entity_attention_roundtrip():
    obs_size = DefaultObs(device="cpu").size()
    for kwargs in (
        dict(activation="swiglu", norm="rmsnorm", residual=True),
        dict(activation="relu", norm="layernorm", residual=True),
        dict(activation="swiglu", norm="rmsnorm", residual=True, attention_dim=32, attention_heads=4, mask_actions=True),
    ):
        cfg = dict(hidden=(32, 32), shared_layers=1, **kwargs)
        net = ActorCritic(obs_size, 90, **cfg)
        again = ActorCritic.from_weights(net.state_dict(), cfg)
        x = torch.randn(6, obs_size)
        x[:, 51 + 19 * 2:] = 0.0  # empty car slots (1v1)
        for a, b in zip(net.logits_and_value(x), again.logits_and_value(x)):
            assert torch.allclose(a, b, atol=1e-5)


def test_action_masking_rules_and_roof_recovery():
    obs_size = DefaultObs(device="cpu").size()
    net = ActorCritic(obs_size, 90, (32,), mask_actions=True)
    x = torch.zeros(3, obs_size)
    # Row 0: on ground -> air-only jump=0 actions (indices >= 24 with jump=0) masked
    x[0, 67] = 1.0
    x[0, 68] = 1.0
    # Row 1: airborne, no flip, high up -> jump=1 actions masked
    x[1, 53] = 500.0 / 2300.0
    x[1, 59] = 1.0
    x[1, 67] = 0.0
    x[1, 68] = 0.0
    # Row 2: upside-down on roof, no flip -> jump=1 actions MUST stay allowed!
    x[2, 53] = 20.0 / 2300.0
    x[2, 59] = -0.95
    x[2, 67] = 0.0
    x[2, 68] = 0.0
    logits, _ = net.logits_and_value(x)
    g_inv = net._mask_ground_invalid
    nf_inv = net._mask_noflip_invalid
    assert (logits[0, g_inv] <= -9e3).all() and (logits[0, ~g_inv] > -1e3).all()
    assert (logits[1, nf_inv] <= -9e3).all() and (logits[1, ~nf_inv] > -1e3).all()
    assert (logits[2] > -1e3).all()


def test_muon_attention_target_entropy_and_play_ahead(meshes, tmp_path):
    env = Env(meshes, 64, team_size=1, seed=19)
    cfg = PPOConfig(
        batch_size=1024, minibatch_size=512, epochs=2,
        hidden=(64, 64), shared_layers=1,
        activation="swiglu", norm="rmsnorm", residual=True,
        attention_dim=32, attention_heads=4,
        optimizer="muon", muon_lr=0.01, lr=3e-4, weight_decay=1e-4,
        target_entropy=1.0, target_entropy_lr=0.1,
        mask_actions=True, play_ahead=True,
    )
    ppo = PPO([env], cfg)
    ent0 = cfg.ent_coef
    for _ in range(6):
        info = ppo.train_iteration()
        assert all(torch.isfinite(torch.tensor(v)) for v in info.values())
    # Initial policy entropy (~4.0) > target_entropy (1.0), so ent_coef should have adapted downward
    assert cfg.ent_coef < ent0
    ck = str(tmp_path / "muon_att.pt")
    ppo.save(ck)
    env2 = Env(meshes, 64, team_size=1, seed=19)
    ppo2 = PPO([env2], cfg)
    ppo2.load(ck)
    assert all(torch.equal(a, b) for a, b in zip(ppo.net.parameters(), ppo2.net.parameters()))
    info2 = ppo2.train_iteration()
    assert all(torch.isfinite(torch.tensor(v)) for v in info2.values())
    env.sim.close()
    env2.sim.close()


@pytest.mark.parametrize("D", [32, 256, 768])
@pytest.mark.parametrize("bf16", [False, True])
def test_fused_rmsnorm_matches_pytorch(meshes, D, bf16):
    from eclipse_rl.ppo import RMSNorm
    from eclipse_rl.sim import has_fused_rmsnorm

    if not has_fused_rmsnorm():
        pytest.skip("fused RMSNorm CUDA kernel not built")
    if bf16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 not supported on this GPU")
    torch.manual_seed(42)
    dtype = torch.bfloat16 if bf16 else torch.float32
    x = torch.randn(1024, D, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(1024, D, device="cuda", dtype=dtype)
    norm = RMSNorm(D).cuda()
    y = norm(x)
    y.backward(dy)

    x_ref = x.detach().float().requires_grad_(True)
    w_ref = norm.weight.detach().float().requires_grad_(True)
    inv = torch.rsqrt(x_ref.square().mean(-1, keepdim=True) + norm.eps)
    y_ref = x_ref * inv * w_ref
    y_ref.backward(dy.float())

    tol = 2e-2 if bf16 else 1e-4
    assert torch.allclose(y.float(), y_ref.detach(), atol=tol, rtol=tol)
    assert torch.allclose(x.grad.float(), x_ref.grad, atol=tol, rtol=tol)
    assert torch.allclose(norm.weight.grad, w_ref.grad, atol=5e-2 if bf16 else 1e-3, rtol=1e-2 if bf16 else 1e-3)
