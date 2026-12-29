"""Comprehensive GPU (RTX 4060) and CPU test suite for EclipseRL v3.0 ML features:
- eclipse_rl/actions.py: MultiDiscreteAction, ContinuousAction, RumbleAction
- eclipse_rl/fp8.py: FP8Linear, convert_to_fp8, dynamic scaling, 50-step stability, speedup vs BF16
- eclipse_rl/replay_starts.py: ReplayStartPool (.npz/.pt/tensor/from_sim_rollout), tag filtering, sim.set_state
- eclipse_rl/recurrent.py: FrameStackObs ring buffer, GRUActorCritic rollout & sequence PPO updates
"""
from __future__ import annotations

import os
import pytest
import torch
import torch.nn as nn

from eclipse_rl.actions import ContinuousAction, MultiDiscreteAction, RumbleAction
from eclipse_rl.env import DefaultObs, Env, LookupTableAction
from eclipse_rl.fp8 import FP8Linear, convert_to_fp8, fp8_supported, quantize_fp8_e4m3
from eclipse_rl.ppo import PPO, PPOConfig
from eclipse_rl.recurrent import FrameStackObs, GRUActorCritic, recurrent_ppo_loss
from eclipse_rl.replay_starts import ReplayStartPool
from eclipse_rl.sim import BALL_W, CAR_W, N_PADS, Sim, State
from eclipse_rl.starts import Starts

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
DEFAULT_MESHES = "C:/Users/guldi/.gemini/antigravity/brain/ea6a21e9-078d-4733-a6d5-63deeab85eed/scratch/meshes"


def _mesh_dir() -> str:
    path = os.environ.get("ECLIPSE_MESHES", DEFAULT_MESHES)
    if not os.path.isdir(path):
        pytest.skip(f"Soccar meshes not found at {path}")
    return path


# ==============================================================================
# 1. Action Parsers (eclipse_rl/actions.py)
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_multi_discrete_action_core_and_gradients(device):
    torch.manual_seed(0)
    parser = MultiDiscreteAction(device=device)
    assert parser.n_branches == 8
    assert parser.branch_sizes == (3, 3, 3, 3, 3, 2, 2, 2)
    assert parser.n == 21

    B = 128
    logits = torch.randn(B, 21, device=device, requires_grad=True)
    actions, logp_s = parser.sample(logits)
    assert actions.shape == (B, 8)
    assert actions.dtype == torch.long
    assert logp_s.shape == (B,)

    logp, ent = parser.log_prob_entropy(logits, actions)
    assert torch.allclose(logp, logp_s, atol=1e-5)
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all()
    assert (ent > 0).all()

    controls = parser(actions)
    assert controls.shape == (B, 8) and controls.dtype == torch.float32
    assert controls[:, :5].abs().max() <= 1.0
    assert ((controls[:, 5:] == 0.0) | (controls[:, 5:] == 1.0)).all()

    # Deterministic matches argmax per branch
    det_act, det_lp = parser.sample(logits.detach(), deterministic=True)
    det_lp_check, _ = parser.log_prob_entropy(logits.detach(), det_act)
    assert torch.allclose(det_lp, det_lp_check, atol=1e-5)

    # Gradients flow cleanly with zero NaNs
    loss = -(logp + 0.01 * ent).mean()
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


@pytest.mark.parametrize("device", DEVICES)
def test_multi_discrete_action_masking(device):
    torch.manual_seed(1)
    parser = MultiDiscreteAction(device=device, mask_boost=True)
    B = 64
    logits = torch.randn(B, 21, device=device, requires_grad=True)

    # Half on ground with boost, half airborne with no flip and no boost
    on_ground = torch.zeros(B, dtype=torch.bool, device=device)
    on_ground[: B // 2] = True
    has_flip = torch.zeros(B, dtype=torch.bool, device=device)
    has_flip[: B // 2] = True
    boost = torch.zeros(B, device=device)
    boost[: B // 2] = 50.0

    masked = parser.mask_logits(logits, {"on_ground": on_ground, "has_flip": has_flip, "boost": boost})
    for _ in range(10):
        act, lp = parser.sample(masked)
        ctl = parser(act)
        # On ground -> pitch (2) and roll (4) must be 0.0
        assert (ctl[: B // 2, 2] == 0.0).all()
        assert (ctl[: B // 2, 4] == 0.0).all()
        # Airborne no flip & no boost -> jump (5) == 0.0 and boost (6) == 0.0
        assert (ctl[B // 2 :, 5] == 0.0).all()
        assert (ctl[B // 2 :, 6] == 0.0).all()
        assert torch.isfinite(lp).all()

    lp2, ent2 = parser.log_prob_entropy(masked, act)
    assert torch.isfinite(lp2).all() and torch.isfinite(ent2).all()
    (-(lp2 + 0.01 * ent2).mean()).backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_multi_discrete_sim_and_cuda_graph():
    meshes = _mesh_dir()
    sim = Sim(meshes, n_sims=32, n_cars=2, tick_skip=8, seed=0, device="cuda")
    obs_builder = DefaultObs(device="cuda")
    parser = MultiDiscreteAction(device="cuda")

    s = sim.reset()
    obs = obs_builder(s, torch.zeros(32, 2, 8, device="cuda"))
    logits = torch.randn(64, 21, device="cuda")

    # Mask using both State and DefaultObs tensor
    m_state = parser.mask_logits(logits, s)
    m_obs = parser.mask_logits(logits, obs)
    assert torch.equal(m_state, m_obs)

    # Step sim with parsed controls
    act, _ = parser.sample(m_state)
    ctl = parser(act).view(32, 2, 8)
    goal = sim.step(ctl)
    assert goal.shape == (32,) and torch.isfinite(sim.export().ball_pos).all()

    # CUDA graph capture + replay
    out_ctl = torch.empty(64, 8, device="cuda")
    out_lp = torch.empty(64, device="cuda")
    # Warmup
    a0, lp0 = parser.sample(parser.mask_logits(logits, obs))
    out_ctl.copy_(parser(a0))
    out_lp.copy_(lp0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ml = parser.mask_logits(logits, obs)
        a_g, lp_g = parser.sample(ml)
        out_ctl.copy_(parser(a_g))
        out_lp.copy_(lp_g)
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out_ctl).all() and torch.isfinite(out_lp).all()
    sim.close()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("binary_mode", ["threshold", "sigmoid"])
def test_continuous_action_core_and_stability(device, binary_mode):
    torch.manual_seed(2)
    parser = ContinuousAction(binary_mode=binary_mode)
    assert parser.n == 16 and parser.action_dim == 8 and parser.control_dim == 8

    B = 128
    params = torch.randn(B, 16, device=device, requires_grad=True)
    actions, logp_s = parser.sample(params)
    assert actions.shape == (B, 8)
    assert actions.abs().max() <= 1.0
    assert torch.isfinite(logp_s).all()

    logp, ent = parser.log_prob_entropy(params, actions)
    assert torch.allclose(logp, logp_s, atol=1e-4)
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all()

    ctl = parser(actions)
    assert ctl.shape == (B, 8)
    assert ctl[:, :5].abs().max() <= 1.0
    if binary_mode == "threshold":
        assert ((ctl[:, 5:] == 0.0) | (ctl[:, 5:] == 1.0)).all()
    else:
        assert (ctl[:, 5:] >= 0.0).all() and (ctl[:, 5:] <= 1.0).all()

    # Extreme mean values must still yield finite log_prob and gradients (zero NaNs!)
    extreme = torch.cat((torch.full((B, 8), 25.0, device=device), torch.full((B, 8), -4.0, device=device)), dim=-1)
    extreme.requires_grad_(True)
    ext_act, ext_lp = parser.sample(extreme)
    ext_lp2, ext_ent = parser.log_prob_entropy(extreme, ext_act)
    assert torch.isfinite(ext_lp).all() and torch.isfinite(ext_lp2).all() and torch.isfinite(ext_ent).all()
    (-(ext_lp2 + 0.01 * ext_ent).mean()).backward()
    assert torch.isfinite(extreme.grad).all()

    # Tuple (mean, log_std) interface + gradients
    (-(logp + 0.01 * ent).mean()).backward()
    assert torch.isfinite(params.grad).all() and params.grad.abs().sum() > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("factored", [True, False])
def test_rumble_action_lookup_and_multidiscrete(device, factored):
    torch.manual_seed(3)
    base = LookupTableAction(device=device)
    rumble = RumbleAction(base, device=device, factored=factored)
    B = 96

    if factored:
        assert rumble.n == 92 and rumble.branch_sizes == (90, 2)
    else:
        assert rumble.n == 180 and rumble.branch_sizes == (180,)

    logits = torch.randn(B, rumble.n, device=device, requires_grad=True)
    has_item = torch.zeros(B, dtype=torch.bool, device=device)
    has_item[: B // 2] = True
    masked = rumble.mask_logits(logits, has_item=has_item)

    actions, lp_s = rumble.sample(masked)
    lp, ent = rumble.log_prob_entropy(masked, actions)
    assert torch.allclose(lp, lp_s, atol=1e-5)
    assert torch.isfinite(lp).all() and torch.isfinite(ent).all()

    ctl = rumble(actions)
    assert ctl.shape == (B, 9)
    assert ((ctl[:, 8] == 0.0) | (ctl[:, 8] == 1.0)).all()
    # Agents without an item must never fire use_item
    assert (ctl[B // 2 :, 8] == 0.0).all()

    # First 8 channels match base parser exactly
    base_idx = actions[:, 0] if factored else (actions % base.n)
    assert torch.equal(ctl[:, :8], base(base_idx))

    (-(lp + 0.01 * ent).mean()).backward()
    assert torch.isfinite(logits.grad).all()

    # Also test wrapping MultiDiscreteAction in factored mode
    if factored:
        md = MultiDiscreteAction(device=device)
        rumble_md = RumbleAction(md, device=device, factored=True)
        assert rumble_md.n == 23 and rumble_md.n_branches == 9
        lg_md = torch.randn(B, 23, device=device, requires_grad=True)
        a_md, lp_md = rumble_md.sample(lg_md)
        lp_md2, ent_md = rumble_md.log_prob_entropy(lg_md, a_md)
        assert torch.allclose(lp_md, lp_md2, atol=1e-5)
        ctl_md = rumble_md(a_md)
        assert ctl_md.shape == (B, 9)
        (-(lp_md2 + 0.01 * ent_md).mean()).backward()
        assert torch.isfinite(lg_md.grad).all()


# ==============================================================================
# 2. FP8 Linear & Conversion (eclipse_rl/fp8.py)
# ==============================================================================


def test_fp8_cpu_and_unaligned_fallback():
    assert not fp8_supported("cpu")
    lin = FP8Linear(37, 19, bias=True)
    x = torch.randn(13, 37, requires_grad=True)
    y = lin(x)
    assert y.shape == (13, 19) and torch.isfinite(y).all()
    y.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.isfinite(lin.weight.grad).all() and torch.isfinite(lin.bias.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_quantize_and_linear_accuracy_gpu():
    torch.manual_seed(4)
    assert fp8_supported("cuda")

    # Zero tensor and extreme values -> zero NaNs
    for t in (
        torch.zeros(64, 64, device="cuda", dtype=torch.bfloat16),
        torch.randn(64, 64, device="cuda", dtype=torch.bfloat16) * 5000.0,
        torch.randn(64, 64, device="cuda", dtype=torch.float32) * 50.0,
    ):
        q, s = quantize_fp8_e4m3(t)
        assert q.dtype == torch.float8_e4m3fn
        assert torch.isfinite(q.float()).all() and torch.isfinite(s).all() and s.item() > 0

    # Compare FP8Linear forward + backward against nn.Linear BF16 reference
    M, K, N = 256, 256, 256
    ref = nn.Linear(K, N, device="cuda", dtype=torch.bfloat16)
    fp8 = FP8Linear.from_linear(ref)
    x_ref = torch.randn(M, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_fp8 = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)

    y_ref = ref(x_ref)
    y_fp8 = fp8(x_fp8)
    assert torch.isfinite(y_fp8).all()
    # Cosine similarity should be very high (> 0.99)
    cos_y = torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_fp8.float().flatten(), dim=0)
    assert cos_y > 0.99

    y_ref.backward(dy)
    y_fp8.backward(dy)
    for g_ref, g_fp8 in ((x_ref.grad, x_fp8.grad), (ref.weight.grad, fp8.weight.grad), (ref.bias.grad, fp8.bias.grad)):
        assert torch.isfinite(g_fp8).all()
        cos = torch.nn.functional.cosine_similarity(g_ref.float().flatten(), g_fp8.float().flatten(), dim=0)
        assert cos > 0.98

    # Unaligned dimensions on CUDA fall back cleanly
    unaligned = FP8Linear(30, 18, device="cuda", dtype=torch.bfloat16)
    xu = torch.randn(11, 30, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    yu = unaligned(xu)
    assert yu.shape == (11, 18) and torch.isfinite(yu).all()
    yu.sum().backward()
    assert torch.isfinite(xu.grad).all() and torch.isfinite(unaligned.weight.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_convert_to_fp8_and_50_opt_steps_zero_nans():
    torch.manual_seed(5)

    class PolicyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Linear(128, 512)   # in_features < 256 -> stays nn.Linear
            self.h1 = nn.Linear(512, 512)           # -> FP8Linear
            self.h2 = nn.Linear(512, 512)           # -> FP8Linear
            self.policy_head = nn.Linear(512, 512)  # explicitly skipped!
            self.value_head = nn.Linear(512, 1)     # explicitly skipped & < min_dim

        def forward(self, x):
            h = torch.nn.functional.silu(self.input_proj(x))
            h = torch.nn.functional.silu(self.h1(h))
            h = torch.nn.functional.silu(self.h2(h))
            return self.policy_head(h), self.value_head(h)

    model = PolicyNet().to("cuda")
    convert_to_fp8(model, min_dim=256, skip_names=("policy_head", "value_head"))
    assert type(model.input_proj) is nn.Linear
    assert type(model.h1) is FP8Linear
    assert type(model.h2) is FP8Linear
    assert type(model.policy_head) is nn.Linear
    assert type(model.value_head) is nn.Linear

    # Train 50 optimization steps under BF16 autocast: zero NaNs, loss strictly decreases
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(512, 128, device="cuda")
    target_p = torch.randn(512, 512, device="cuda")
    target_v = torch.randn(512, 1, device="cuda")

    losses = []
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, v = model(x)
            loss = torch.nn.functional.mse_loss(p.float(), target_p) + torch.nn.functional.mse_loss(v.float(), target_v)
        assert torch.isfinite(loss).all()
        loss.backward()
        for param in model.parameters():
            assert param.grad is not None and torch.isfinite(param.grad).all()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        for param in model.parameters():
            assert torch.isfinite(param).all()
        losses.append(loss.item())

    assert losses[-1] < losses[0] * 0.5, f"Expected loss to decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_speedup_vs_bf16_16384x512():
    """Verify real FP8 speedup vs BF16 at 16384x512->512 on SM >= 89 (RTX 4060)."""
    if not fp8_supported("cuda"):
        pytest.skip("SM >= 89 required for FP8 speedup test")

    M, K, N = 16384, 512, 512
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    bf16_lin = nn.Linear(K, N, device="cuda", dtype=torch.bfloat16)
    fp8_lin = FP8Linear.from_linear(bf16_lin)

    def bench(fn, iters=100, warmup=30):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
        return s.elapsed_time(e) / iters

    t_bf16 = bench(lambda: bf16_lin(x))
    t_fp8 = bench(lambda: fp8_lin(x))
    speedup = t_bf16 / t_fp8
    assert speedup > 1.05, f"Expected FP8 speedup > 1.05x at 16384x512->512, got {speedup:.2f}x (BF16={t_bf16:.4f}ms, FP8={t_fp8:.4f}ms)"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fp8_cuda_graph_and_ppo_integration():
    """Verify FP8Linear works inside CUDA graphs (including weight updates) and live PPO training."""
    # 1. CUDA graph capture + replay reflects updated weights
    lin = FP8Linear(256, 256, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    y_buf = torch.empty(256, 256, device="cuda", dtype=torch.bfloat16)
    _ = lin(x)  # warmup
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_buf.copy_(lin(x))
    g.replay()
    y1 = y_buf.clone()
    with torch.no_grad():
        lin.weight.mul_(2.0)
    g.replay()
    y2 = y_buf.clone()
    assert not torch.allclose(y1, y2, atol=1e-2)
    assert torch.isfinite(y2).all()

    # 2. Live PPO integration with FP8 hidden layers
    meshes = _mesh_dir()
    env = Env(meshes, n_sims=64, team_size=1, seed=7)
    ppo = PPO(
        [env],
        PPOConfig(batch_size=1024, minibatch_size=512, epochs=2, hidden=(256, 256), shared_layers=1, cuda_graphs=True, use_amp=True),
    )
    convert_to_fp8(ppo.net, min_dim=256)
    # Re-bind flat_grad after swapping modules
    params = list(ppo.net.parameters())
    ppo.flat_grad = torch.zeros(sum(p.numel() for p in params), device=ppo.device)
    for p, g_slice in zip(params, ppo.flat_grad.split([p.numel() for p in params])):
        p.grad = g_slice.view_as(p)
    ppo.opt = torch.optim.Adam(ppo.net.parameters(), lr=ppo._lr, eps=1e-5, fused=True, capturable=True)
    for _ in range(3):
        info = ppo.train_iteration()
        assert all(torch.isfinite(torch.tensor(info[k])) for k in ("policy_loss", "value_loss", "entropy"))
    env.sim.close()


# ==============================================================================
# 3. Replay Start Pool (eclipse_rl/replay_starts.py)
# ==============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_replay_start_pool_rollout_tags_io_and_sim(tmp_path):
    meshes = _mesh_dir()
    sim = Sim(meshes, n_sims=64, n_cars=2, tick_skip=8, seed=11, device="cuda")

    # Harvest diverse states directly from Sim
    pool = ReplayStartPool.from_sim_rollout(sim, n_samples=512, steps_between=6, seed=11)
    assert len(pool) == 512
    assert pool.states.device.type == "cuda"
    assert pool.state_dim == BALL_W + 2 * CAR_W + N_PADS
    assert pool.n_cars == 2

    counts = pool.tag_counts()
    assert counts["all"] == 512
    assert counts["kickoff"] > 0
    assert counts["aerial"] > 0
    assert counts["wall"] > 0
    assert counts["shot"] > 0

    # Zero-copy GPU sampling directly compatible with sim.set_state(states, mask=mask)
    sampled_all = pool.sample(sim.n_sims, device="cuda", tag="all", swap_prob=0.5)
    assert sampled_all.shape == (64, pool.state_dim) and sampled_all.is_cuda
    mask = torch.zeros(64, dtype=torch.bool, device="cuda")
    mask[:32] = True
    s_before = sim.state.clone()
    sim.set_state(sampled_all, mask=mask)
    assert torch.allclose(sim.state[32:], s_before[32:], atol=1e-4)
    # Masked sims match sampled ball positions
    st_sampled = State.from_tensor(sampled_all, 2)
    assert torch.allclose(sim.view().ball_pos[:32], st_sampled.ball_pos[:32], atol=0.05)

    # Tag-filtered sampling: aerial states must have high ball or high car
    aerial_batch = pool.sample(64, device="cuda", tag="aerial")
    st_air = State.from_tensor(aerial_batch, 2)
    is_air = (st_air.ball_pos[:, 2] >= 500.0) | ((st_air.car_pos[..., 2] >= 300.0) & (st_air.on_ground < 0.5)).any(dim=1)
    assert is_air.all()

    # Sub-pool filter
    kick_pool = pool.filter("kickoff")
    assert len(kick_pool) == counts["kickoff"]
    st_k = State.from_tensor(kick_pool.sample(32, device="cuda"), 2)
    assert (st_k.ball_pos[:, :2].abs() < 50.0).all()

    # Save / load round-trip for both .pt and .npz (and raw tensor .pt)
    pt_path = str(tmp_path / "replays.pt")
    npz_path = str(tmp_path / "replays.npz")
    raw_pt_path = str(tmp_path / "raw_states.pt")
    pool.save(pt_path)
    pool.save(npz_path)
    torch.save(pool.states.cpu(), raw_pt_path)

    loaded_pt = ReplayStartPool.load(pt_path, device="cuda")
    loaded_npz = ReplayStartPool.load(npz_path, device="cuda")
    loaded_raw = ReplayStartPool.load(raw_pt_path, device="cpu")
    assert torch.allclose(loaded_pt.states, pool.states)
    assert torch.allclose(loaded_npz.states, pool.states)
    assert loaded_pt.tag_counts() == counts
    assert loaded_npz.tag_counts() == counts
    assert loaded_raw.states.device.type == "cpu" and len(loaded_raw) == 512

    # Env(..., starts=pool.as_starts(...)) integration
    env = Env(meshes, n_sims=32, team_size=1, starts=pool.as_starts(share=1.0, tag="aerial"))
    obs = env.reset()
    assert torch.isfinite(obs).all()
    env.sim.close()
    sim.close()


def test_replay_start_pool_explicit_save_and_custom_tags_cpu():
    # Construct synthetic states on CPU including an explicit save situation + custom tag
    states = Starts(pool=32, shot=0.5, air=0.5).build(2, "cpu")
    # Force first 4 states to be explicit save situations: ball close to orange goal moving toward +y with orange defender
    st = State.from_tensor(states, 2)
    st.ball_pos[:4] = torch.tensor([200.0, 4200.0, 200.0])
    st.ball_vel[:4] = torch.tensor([0.0, 1200.0, 0.0])
    st.car_pos[:4, 1] = torch.tensor([0.0, 4600.0, 17.0])
    st.team[:4, 1] = 1.0

    custom_tags = ["clutch" if i < 6 else "normal" for i in range(32)]
    pool = ReplayStartPool(states, tags=custom_tags, device="cpu", auto_tag=True)
    assert pool.tag_counts()["save"] >= 4
    assert pool.tag_counts()["clutch"] == 6
    s_save = pool.sample(16, device="cpu", tag="save")
    assert s_save.shape == (16, states.shape[1])


# ==============================================================================
# 4. Recurrent & FrameStack Wrappers (eclipse_rl/recurrent.py)
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_frame_stack_obs_ring_buffer_and_done_reset(device):
    class DummyObs:
        def size(self):
            return 4

        def __call__(self, s, prev_action):
            return s

    fs = FrameStackObs(DummyObs(), k=4)
    assert fs.size() == 16

    A = 6
    # Step 0: initial frame should fill all k=4 slots identically
    f0 = torch.arange(A, device=device, dtype=torch.float32).unsqueeze(1).expand(A, 4) + 1.0
    out0 = fs.push(f0)
    assert out0.shape == (A, 16)
    assert torch.equal(out0, f0.repeat(1, 4))

    # Steps 1..5 (exceeds k=4 to verify circular ring-buffer wrap-around!)
    frames = [f0]
    for step in range(1, 6):
        f = f0 + 100.0 * step
        frames.append(f)
        out = fs.push(f)
        expected = torch.cat(
            [frames[max(0, step - 3)], frames[max(0, step - 2)], frames[max(0, step - 1)], frames[step]],
            dim=-1,
        )
        assert torch.equal(out, expected), f"Ring buffer order mismatch at step {step}"

    # Step 6 with done mask on agents 1 and 4: ONLY those agents reset all 4 slots to f6!
    f6 = torch.full((A, 4), 999.0, device=device)
    done = torch.tensor([False, True, False, False, True, False], device=device)
    out6 = fs.push(f6, done=done)
    for a in range(A):
        if done[a]:
            assert torch.equal(out6[a], f6[a].repeat(4))
        else:
            exp_a = torch.cat((frames[3][a], frames[4][a], frames[5][a], f6[a]), dim=-1)
            assert torch.equal(out6[a], exp_a)


@pytest.mark.parametrize("device", DEVICES)
def test_gru_actor_critic_step_vs_sequence_equivalence(device):
    torch.manual_seed(9)
    obs_dim, n_act = 32, 90
    model = GRUActorCritic(obs_dim, n_act, encoder_hidden=(64,), gru_hidden=64, num_layers=2).to(device)
    model.eval()

    T, B = 12, 16
    obs_seq = torch.randn(T, B, obs_dim, device=device)
    done_seq = (torch.rand(T, B, device=device) < 0.2)
    done_seq[0] = False
    h0 = torch.randn(2, B, 64, device=device)

    # Single-step rollout loop
    h = h0.clone()
    step_logits, step_vals = [], []
    with torch.no_grad():
        for t in range(T):
            lg, v, h = model.forward_step(obs_seq[t], hidden=h, done=done_seq[t])
            step_logits.append(lg)
            step_vals.append(v)
    step_logits = torch.stack(step_logits, dim=0)
    step_vals = torch.stack(step_vals, dim=0)

    # Sequence forward must match step-by-step rollout!
    with torch.no_grad():
        seq_logits, seq_vals, seq_h = model.forward_sequence(obs_seq, hidden=h0, done_seq=done_seq)

    assert torch.allclose(step_logits, seq_logits, atol=1e-4)
    assert torch.allclose(step_vals, seq_vals, atol=1e-4)
    assert torch.allclose(h, seq_h, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_recurrent_framestack_and_gru_ppo_training_loop_gpu():
    """End-to-end GPU rollout + recurrent PPO minibatch update on live EclipseRL Env with zero NaNs."""
    torch.manual_seed(10)
    meshes = _mesh_dir()
    base_obs = DefaultObs(max_team_size=3, device="cuda")
    fs_obs = FrameStackObs(base_obs, k=4)
    env = Env(meshes, n_sims=32, team_size=1, seed=10, timeout_seconds=5.0)

    obs_dim = fs_obs.size()
    md_action = MultiDiscreteAction(device="cuda")
    model = GRUActorCritic(
        obs_size=obs_dim,
        n_actions=md_action.n,
        encoder_hidden=(256, 256),
        gru_hidden=256,
        num_layers=1,
        norm="rmsnorm",
    ).to("cuda")

    # Verify convert_to_fp8 converts the large hidden encoder layer while preserving heads!
    convert_to_fp8(model, min_dim=256, skip_names=("policy_head", "value_head"))
    assert type(model.policy_head) is nn.Linear
    assert type(model.value_head) is nn.Linear
    assert any(isinstance(m, FP8Linear) for m in model.encoder.modules())

    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    A = env.n_agents
    T = 16

    raw_obs = env.reset()
    fs_obs.reset()
    stacked = fs_obs.push(raw_obs)
    h = model.init_hidden(A, device="cuda")
    prev_done = torch.zeros(A, dtype=torch.bool, device="cuda")

    for _ in range(10):
        obs_buf, act_buf, logp_buf, rew_buf, done_in_buf, val_buf = [], [], [], [], [], []
        h_init = h.detach().clone()

        with torch.no_grad():
            for _t in range(T):
                act, logp, val, h = model.act_and_value(stacked, hidden=h, done=prev_done, action_parser=md_action)
                obs_buf.append(stacked)
                act_buf.append(act)
                logp_buf.append(logp)
                val_buf.append(val)
                done_in_buf.append(prev_done)

                # Step simulator using MultiDiscreteAction controls
                ctl = md_action(act).view(env.n_sims, env.n_cars, 8)
                goal, done_sim = env.sim.transition(ctl, env.max_ticks, env.no_touch_ticks)
                rew = env._reward(goal).reshape(-1)
                done_a = (done_sim > 0)[:, None].expand(env.n_sims, env.n_cars).reshape(-1)
                env.prev_action.copy_(ctl).masked_fill_((done_sim > 0)[:, None, None], 0.0)
                raw_obs = base_obs(env.sim.view(), env.prev_action)
                stacked = fs_obs.push(raw_obs, done=done_a)
                rew_buf.append(rew)
                prev_done = done_a

        obs_seq = torch.stack(obs_buf, dim=0)         # [T, A, obs_dim]
        act_seq = torch.stack(act_buf, dim=0)         # [T, A, 8]
        old_lp_seq = torch.stack(logp_buf, dim=0)     # [T, A]
        ret_seq = torch.stack(rew_buf, dim=0)         # [T, A]
        val_seq = torch.stack(val_buf, dim=0)         # [T, A]
        adv_seq = ret_seq - val_seq
        adv_seq = (adv_seq - adv_seq.mean()) / (adv_seq.std() + 1e-8)
        done_seq = torch.stack(done_in_buf, dim=0)    # [T, A]

        opt.zero_grad(set_to_none=True)
        loss, metrics = recurrent_ppo_loss(
            model, obs_seq, act_seq, old_lp_seq, adv_seq, ret_seq,
            init_hidden=h_init, done_seq=done_seq, action_parser=md_action,
        )
        assert torch.isfinite(loss).all()
        assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()

    env.sim.close()
