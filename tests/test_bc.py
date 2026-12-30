"""CPU & CUDA test suite for Behavioral Cloning and BC KL-Anchor regularization (eclipse_rl/bc.py)."""
from __future__ import annotations

import json
import time

import numpy as np
import pytest
import torch

from eclipse_rl.actions import ContinuousAction, MultiDiscreteAction, RumbleAction
from eclipse_rl.bc import (
    BCAnchor,
    BCConfig,
    BehavioralCloning,
    ReplayDataset,
    bc_kl_loss,
    controls_to_action_indices,
)
from eclipse_rl.env import LookupTableAction
from eclipse_rl.ppo import ActorCritic, PPO, PPOConfig
from eclipse_rl.recurrent import GRUActorCritic

DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


class _DummyEnv:
    """Minimal PPO-compatible environment stub (no meshes required, works on CPU & CUDA)."""

    can_truncate = False

    def __init__(self, obs_size: int = 32, n_actions: int = 90, n_sims: int = 4, n_cars: int = 2, device: str = "cpu"):
        self.obs_size = obs_size
        self.n_sims = n_sims
        self.n_cars = n_cars
        self.n_agents = n_sims * n_cars
        self.device = torch.device(device)

        class _Act:
            n = n_actions

        self.actions = _Act()

    def reset(self) -> torch.Tensor:
        return torch.zeros(self.n_agents, self.obs_size, device=self.device)


def _make_separable_discrete(n: int, obs_dim: int, n_classes: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate cleanly separable synthetic `(obs, labels)` for fast deterministic BC convergence tests."""
    g = torch.Generator().manual_seed(seed)
    # Assign each class a distinct prototype vector in R^{obs_dim}
    protos = torch.randn(n_classes, obs_dim, generator=g) * 2.5
    labels = torch.randint(0, n_classes, (n,), generator=g)
    obs = protos[labels] + 0.15 * torch.randn(n, obs_dim, generator=g)
    return obs, labels


# ==============================================================================
# 1. ReplayDataset loading (.npz, .jsonl, dict, .pt), control mapping, split, flip
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_replay_dataset_npz_and_dict_and_pt(tmp_path, device):
    rng = np.random.default_rng(42)
    N, D = 120, 16
    obs = rng.standard_normal((N, D)).astype(np.float32)
    actions = rng.integers(0, 90, size=(N,), dtype=np.int64)
    weights = rng.uniform(0.5, 2.0, size=(N,)).astype(np.float32)
    masks = np.ones((N, 90), dtype=bool)
    masks[:, 0] = False

    # .npz
    npz_path = tmp_path / "replays.npz"
    np.savez(npz_path, obs=obs, actions=actions, weights=weights, masks=masks)
    ds_npz = ReplayDataset.from_npz(npz_path, device=device)
    assert len(ds_npz) == N
    assert ds_npz.obs.device.type == device
    assert ds_npz.actions.dtype == torch.long
    assert ds_npz.weights is not None and ds_npz.masks is not None
    assert ds_npz.masks.dtype == torch.bool and not ds_npz.masks[:, 0].any()

    # dict (numpy & tensors)
    ds_dict = ReplayDataset.from_dict(
        {"obs": obs, "actions": actions, "weights": weights, "masks": masks},
        device=device,
    )
    assert torch.allclose(ds_npz.obs, ds_dict.obs)
    assert torch.equal(ds_npz.actions, ds_dict.actions)
    assert torch.allclose(ds_npz.weights, ds_dict.weights)
    assert torch.equal(ds_npz.masks, ds_dict.masks)

    # unified .load() for .npz and .pt
    ds_load = ReplayDataset.load(npz_path, device=device)
    assert torch.equal(ds_load.actions, ds_npz.actions)

    pt_path = tmp_path / "replays.pt"
    torch.save({"obs": torch.from_numpy(obs), "actions": torch.from_numpy(actions)}, pt_path)
    ds_pt = ReplayDataset.load(pt_path, device=device)
    assert len(ds_pt) == N and ds_pt.obs.device.type == device


@pytest.mark.parametrize("device", DEVICES)
def test_replay_dataset_jsonl_discrete_and_raw_controls(tmp_path, device):
    lookup = LookupTableAction(device="cpu")
    table = lookup.table  # [90, 8]

    # 1) Discrete index JSONL
    disc_path = tmp_path / "discrete.jsonl"
    chosen = [0, 5, 17, 42, 89, 12, 33, 71]
    with open(disc_path, "w", encoding="utf-8") as f:
        for i, a in enumerate(chosen):
            rec = {"obs": [float(i), float(a) * 0.01, -0.5, 0.25], "action": int(a), "weight": 1.0 + 0.1 * i}
            f.write(json.dumps(rec) + "\n")
    ds_disc = ReplayDataset.from_jsonl(disc_path, device=device)
    assert len(ds_disc) == len(chosen)
    assert ds_disc.obs.shape == (len(chosen), 4)
    assert ds_disc.actions.tolist() == chosen
    assert ds_disc.weights is not None and len(ds_disc.weights) == len(chosen)

    # 2) Raw 8-dim controls JSONL mapped to nearest LookupTableAction index
    ctl_path = tmp_path / "controls.jsonl"
    with open(ctl_path, "w", encoding="utf-8") as f:
        for i, a in enumerate(chosen):
            # Add slight perturbation (well within nearest-neighbor Voronoi cell)
            noisy_ctl = (table[a] + 0.02 * ((i % 3) - 1)).tolist()
            rec = {"obs": [float(i), 0.1, 0.2, 0.3], "controls": noisy_ctl}
            f.write(json.dumps(rec) + "\n")
    ds_ctl = ReplayDataset.from_jsonl(ctl_path, device=device, action_parser=lookup)
    assert ds_ctl.actions.dtype == torch.long
    assert ds_ctl.actions.tolist() == chosen

    # 3) Raw 9-dim controls mapped to RumbleAction (both factored & joint) and MultiDiscreteAction
    rumble_f = RumbleAction(LookupTableAction(device="cpu"), device="cpu", factored=True)
    rumble_j = RumbleAction(LookupTableAction(device="cpu"), device="cpu", factored=False)
    md = MultiDiscreteAction(device="cpu")

    ctl9 = torch.zeros(len(chosen), 9)
    for i, a in enumerate(chosen):
        ctl9[i, :8] = table[a]
        ctl9[i, 8] = float(i % 2)
    idx_rf = controls_to_action_indices(ctl9, rumble_f)
    assert idx_rf.shape == (len(chosen), 2)
    assert idx_rf[:, 0].tolist() == chosen
    assert idx_rf[:, 1].tolist() == [i % 2 for i in range(len(chosen))]

    idx_rj = controls_to_action_indices(ctl9, rumble_j)
    assert idx_rj.shape == (len(chosen),)
    assert idx_rj.tolist() == [a + (i % 2) * 90 for i, a in enumerate(chosen)]

    idx_md = controls_to_action_indices(ctl9[:, :8], md)
    assert idx_md.shape == (len(chosen), 8)
    assert torch.allclose(md(idx_md), ctl9[:, :8])


def test_replay_dataset_split_and_flip_hook():
    N = 100
    obs = torch.arange(N * 4, dtype=torch.float32).view(N, 4)
    actions = torch.arange(N, dtype=torch.long) % 10

    def flip_fn(o: torch.Tensor, a: torch.Tensor):
        return -o, (9 - a)

    ds = ReplayDataset(obs, actions, flip_fn=flip_fn, flip_prob=1.0)
    tr1, va1 = ds.split(val_frac=0.2, seed=7)
    tr2, va2 = ds.split(val_frac=0.2, seed=7)
    assert len(tr1) == 80 and len(va1) == 20
    assert torch.equal(tr1.obs, tr2.obs) and torch.equal(va1.obs, va2.obs)
    # Disjointness
    all_rows = torch.cat([tr1.obs[:, 0], va1.obs[:, 0]]).sort().values
    assert torch.equal(all_rows, obs[:, 0])
    # Flip active on train batch, disabled on val split
    idx = torch.arange(10)
    o_f, a_f, _, _, _ = tr1.batch(idx, apply_flip=True)
    assert torch.equal(o_f, -tr1.obs[:10])
    assert torch.equal(a_f, 9 - tr1.actions[:10])
    assert va1.flip_fn is None
    o_v, a_v, _, _, _ = va1.batch(idx, apply_flip=True)
    assert torch.equal(o_v, va1.obs[:10]) and torch.equal(a_v, va1.actions[:10])


# ==============================================================================
# 2. BehavioralCloning convergence across all action spaces & models
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_bc_convergence_lookup_table(device):
    t0 = time.perf_counter()
    torch.manual_seed(0)
    obs, labels = _make_separable_discrete(n=1200, obs_dim=24, n_classes=90, seed=10)
    parser = LookupTableAction(device=device)
    ds = ReplayDataset(obs, labels, device=device, action_parser=parser)
    train_ds, val_ds = ds.split(val_frac=0.15, seed=0)

    net = ActorCritic(obs_size=24, n_actions=parser.n, hidden=(128, 128), activation="silu", norm="layernorm")
    cfg = BCConfig(epochs=15, batch_size=128, lr=3e-3, lr_end=3e-4, optimizer="adamw", label_smoothing=0.05, seed=0)
    bc = BehavioralCloning(net, action_parser=parser, cfg=cfg, device=device)

    init_val = bc.evaluate(val_ds)
    history = bc.fit(train_ds, val_ds)
    final_val = history[-1]

    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"LookupTable BC took {elapsed:.2f}s (> 5s)"
    assert final_val["val_loss"] < init_val["loss"] * 0.25
    assert final_val["val_top1"] > 0.90
    assert final_val["val_top5"] >= final_val["val_top1"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("factored", [True, False])
def test_bc_convergence_rumble(device, factored):
    t0 = time.perf_counter()
    torch.manual_seed(1)
    parser = RumbleAction(LookupTableAction(device=device), device=device, factored=factored)

    g = torch.Generator().manual_seed(20 if factored else 21)
    obs, base_a = _make_separable_discrete(n=1000, obs_dim=20, n_classes=24, seed=20 if factored else 21)
    item_a = torch.randint(0, 2, (1000,), generator=g)
    # Encode separable item signal into last feature with clean margin
    obs = obs.clone()
    obs[:, -1] = (item_a.float() * 2.0 - 1.0) * 3.0 + 0.15 * torch.randn(1000, generator=g)
    if factored:
        actions = torch.stack((base_a, item_a), dim=-1)
    else:
        actions = base_a + item_a * 90

    ds = ReplayDataset(obs, actions, device=device, action_parser=parser)
    train_ds, val_ds = ds.split(val_frac=0.15, seed=1)

    net = ActorCritic(obs_size=20, n_actions=parser.n, hidden=(128, 128), activation="silu", norm="layernorm")
    cfg = BCConfig(epochs=15, batch_size=128, lr=3e-3, lr_end=3e-4, optimizer="adamw", seed=1)
    bc = BehavioralCloning(net, action_parser=parser, cfg=cfg, device=device)

    init_val = bc.evaluate(val_ds)
    history = bc.fit(train_ds, val_ds)
    final_val = history[-1]

    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Rumble BC (factored={factored}) took {elapsed:.2f}s (> 5s)"
    assert final_val["val_loss"] < init_val["loss"] * 0.25
    assert final_val["val_top1"] > 0.90


@pytest.mark.parametrize("device", DEVICES)
def test_bc_convergence_multi_discrete(device):
    t0 = time.perf_counter()
    torch.manual_seed(2)
    parser = MultiDiscreteAction(device=device)
    g = torch.Generator().manual_seed(30)
    N, D = 1500, 16
    # Cleanly separable per-branch clusters with clear margin
    obs = 0.15 * torch.randn(N, D, generator=g)
    cols = []
    for i, sz in enumerate(parser.branch_sizes):
        c = torch.randint(0, sz, (N,), generator=g)
        centers = torch.linspace(-2.5, 2.5, sz)
        obs[:, i] = centers[c] + 0.15 * torch.randn(N, generator=g)
        cols.append(c)
    actions = torch.stack(cols, dim=-1)  # [N, 8]

    ds = ReplayDataset(obs, actions, device=device, action_parser=parser)
    train_ds, val_ds = ds.split(val_frac=0.15, seed=2)

    net = ActorCritic(obs_size=D, n_actions=parser.n, hidden=(128, 128), activation="silu", norm="layernorm")
    cfg = BCConfig(epochs=20, batch_size=128, lr=4e-3, lr_end=4e-4, optimizer="adamw", seed=2)
    bc = BehavioralCloning(net, action_parser=parser, cfg=cfg, device=device)

    init_val = bc.evaluate(val_ds)
    history = bc.fit(train_ds, val_ds)
    final_val = history[-1]

    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"MultiDiscrete BC took {elapsed:.2f}s (> 5s)"
    assert final_val["val_loss"] < init_val["loss"] * 0.25
    assert final_val["val_branch_top1"] > 0.95
    assert final_val["val_top1"] > 0.90


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cont_loss", ["nll", "mse"])
def test_bc_convergence_continuous(device, cont_loss):
    t0 = time.perf_counter()
    torch.manual_seed(3)
    parser = ContinuousAction(action_dim=8)
    g = torch.Generator().manual_seed(40)
    N, D = 1200, 16
    obs = torch.randn(N, D, generator=g)
    W = torch.randn(D, 8, generator=g) * 0.6
    actions = torch.tanh(obs @ W) * 0.9  # smooth targets in (-0.9, 0.9)

    ds = ReplayDataset(obs, actions, device=device, action_parser=parser)
    train_ds, val_ds = ds.split(val_frac=0.15, seed=3)

    net = ActorCritic(obs_size=D, n_actions=parser.n, hidden=(128, 128), activation="silu", norm="layernorm")
    cfg = BCConfig(
        epochs=20,
        batch_size=128,
        lr=4e-3,
        lr_end=4e-4,
        optimizer="adamw",
        continuous_loss=cont_loss,
        seed=3,
    )
    bc = BehavioralCloning(net, action_parser=parser, cfg=cfg, device=device)

    init_val = bc.evaluate(val_ds)
    history = bc.fit(train_ds, val_ds)
    final_val = history[-1]

    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Continuous BC ({cont_loss}) took {elapsed:.2f}s (> 5s)"
    assert final_val["val_mse"] < init_val["mse"] * 0.15
    assert final_val["val_mse"] < 0.05
    if cont_loss == "nll":
        assert final_val["val_nll"] < init_val["nll"] - 0.5


@pytest.mark.parametrize("device", DEVICES)
def test_bc_gru_actor_critic_single_step_and_sequence(device):
    torch.manual_seed(4)
    # 1) Single-step 2D dataset with GRUActorCritic
    obs_2d, labels_2d = _make_separable_discrete(n=600, obs_dim=16, n_classes=12, seed=50)
    ds_2d = ReplayDataset(obs_2d, labels_2d, device=device)
    tr_2d, va_2d = ds_2d.split(val_frac=0.2, seed=4)
    gru = GRUActorCritic(obs_size=16, n_actions=12, encoder_hidden=(64,), gru_hidden=64)
    bc_2d = BehavioralCloning(gru, cfg=BCConfig(epochs=15, batch_size=64, lr=5e-3, seed=4), device=device)
    hist_2d = bc_2d.fit(tr_2d, va_2d)
    assert hist_2d[-1]["val_top1"] > 0.90

    # 2) Sequence 3D dataset [N_seq, T, D] with dones
    N_seq, T, D = 128, 6, 12
    g = torch.Generator().manual_seed(51)
    b0 = torch.randint(0, 2, (N_seq, T), generator=g)
    b1 = torch.randint(0, 2, (N_seq, T), generator=g)
    labels_3d = b0 + 2 * b1
    obs_3d = 0.15 * torch.randn(N_seq, T, D, generator=g)
    obs_3d[..., 0] = (b0.float() * 2.0 - 1.0) * 2.5 + 0.15 * torch.randn(N_seq, T, generator=g)
    obs_3d[..., 1] = (b1.float() * 2.0 - 1.0) * 2.5 + 0.15 * torch.randn(N_seq, T, generator=g)
    dones_3d = torch.zeros(N_seq, T)
    dones_3d[:, 3] = 1.0
    ds_3d = ReplayDataset(obs_3d, labels_3d, dones=dones_3d, device=device)
    tr_3d, va_3d = ds_3d.split(val_frac=0.2, seed=4)
    gru_seq = GRUActorCritic(obs_size=D, n_actions=4, encoder_hidden=(64,), gru_hidden=64)
    bc_3d = BehavioralCloning(gru_seq, cfg=BCConfig(epochs=15, batch_size=32, lr=5e-3, seed=4), device=device)
    hist_3d = bc_3d.fit(tr_3d, va_3d)
    assert hist_3d[-1]["val_top1"] > 0.90


@pytest.mark.parametrize("device", DEVICES)
def test_bc_muon_optimizer_and_amp_modes(device):
    torch.manual_seed(5)
    obs, labels = _make_separable_discrete(n=512, obs_dim=32, n_classes=16, seed=60)
    ds = ReplayDataset(obs, labels, device=device)
    tr, va = ds.split(val_frac=0.2, seed=5)

    # Muon optimizer with hidden width >= 32 so Muon gets 2D matrices
    net_m = ActorCritic(obs_size=32, n_actions=16, hidden=(64, 64), activation="silu", norm="rmsnorm")
    bc_m = BehavioralCloning(
        net_m,
        cfg=BCConfig(epochs=12, batch_size=64, lr=3e-3, muon_lr=0.02, optimizer="muon", warmup_epochs=1.0, seed=5),
        device=device,
    )
    hist_m = bc_m.fit(tr, va)
    assert hist_m[-1]["val_top1"] > 0.90

    # FP16 GradScaler path on CUDA
    if device == "cuda":
        net_fp16 = ActorCritic(obs_size=32, n_actions=16, hidden=(64, 64))
        bc_fp16 = BehavioralCloning(
            net_fp16,
            cfg=BCConfig(epochs=10, batch_size=64, lr=4e-3, optimizer="adamw", amp="fp16", seed=5),
            device="cuda",
        )
        hist_fp16 = bc_fp16.fit(tr, va)
        assert hist_fp16[-1]["val_top1"] > 0.90


# ==============================================================================
# 3. Checkpoint compatibility: BC save_checkpoint -> PPO.load()
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("optimizer", ["adam", "muon"])
def test_save_checkpoint_loads_into_ppo(tmp_path, device, optimizer):
    torch.manual_seed(6)
    obs_dim, n_act = 32, 90
    hidden = (64, 64)
    obs, labels = _make_separable_discrete(n=256, obs_dim=obs_dim, n_classes=n_act, seed=70)
    ds = ReplayDataset(obs, labels, device=device)

    net = ActorCritic(
        obs_size=obs_dim,
        n_actions=n_act,
        hidden=hidden,
        shared_layers=1,
        activation="silu",
        norm="rmsnorm",
        residual=True,
    )
    bc_opt = "muon" if optimizer == "muon" else "adamw"
    bc = BehavioralCloning(
        net,
        action_parser=LookupTableAction(device=device),
        cfg=BCConfig(epochs=3, batch_size=64, lr=1e-3, optimizer=bc_opt, seed=6),
        device=device,
    )
    bc.fit(ds, val_dataset=None)

    ckpt_path = tmp_path / f"bc_{optimizer}_{device}.pt"
    bc.save_checkpoint(ckpt_path)

    # 1) Direct load into EclipseRL PPO via PPO.load()
    env = _DummyEnv(obs_size=obs_dim, n_actions=n_act, device=device)
    ppo_cfg = PPOConfig(
        batch_size=32,
        minibatch_size=16,
        hidden=hidden,
        shared_layers=1,
        activation="silu",
        norm="rmsnorm",
        residual=True,
        optimizer=optimizer,
        cuda_graphs=False,
    )
    ppo = PPO([env], ppo_cfg, device=device)
    ppo.load(str(ckpt_path))

    for p_bc, p_ppo in zip(bc.model.parameters(), ppo.net.parameters()):
        assert torch.equal(p_bc.detach(), p_ppo.detach())

    # 2) Verify PPO optimizer can immediately take a gradient step after loading
    sample_obs = torch.randn(8, obs_dim, device=device)
    logits, val = ppo.net.logits_and_value(sample_obs)
    ppo.flat_grad.zero_()
    (logits.square().mean() + val.square().mean()).backward()
    ppo._optimize()
    assert all(torch.isfinite(p).all() for p in ppo.net.parameters())

    # 3) Verify ActorCritic.from_weights() also reconstructs the saved checkpoint cleanly
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    rebuilt = ActorCritic.from_weights(ck["net"], ck["cfg"])
    x_cpu = torch.randn(4, obs_dim)
    lg_a, v_a = bc.model.cpu().logits_and_value(x_cpu)
    lg_b, v_b = rebuilt.logits_and_value(x_cpu)
    assert torch.allclose(lg_a, lg_b, atol=1e-6)
    assert torch.allclose(v_a, v_b, atol=1e-6)


# ==============================================================================
# 4. BCAnchor & bc_kl_loss: exact zero KL, positive KL on perturbation, gradients
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_bc_kl_loss_all_action_types(device):
    torch.manual_seed(7)
    B = 64

    # 1) Discrete categorical
    p_d = torch.randn(B, 90, device=device, requires_grad=True)
    q_d = p_d.detach().clone()
    kl_zero = bc_kl_loss(p_d, q_d, action_type="discrete")
    assert abs(kl_zero.item()) < 1e-6

    p_d2 = (q_d + 0.5 * torch.randn_like(q_d)).detach().requires_grad_(True)
    kl_pos = bc_kl_loss(p_d2, q_d, action_type="discrete")
    assert kl_pos.item() > 1e-3
    kl_pos.backward()
    assert p_d2.grad is not None and torch.isfinite(p_d2.grad).all() and p_d2.grad.abs().sum() > 0

    # 2) Multi-discrete (MultiDiscreteAction & factored RumbleAction)
    md = MultiDiscreteAction(device=device)
    p_md = torch.randn(B, md.n, device=device, requires_grad=True)
    q_md = p_md.detach().clone()
    assert abs(bc_kl_loss(p_md, q_md, action_type="multi_discrete", action_parser=md).item()) < 1e-6
    p_md2 = (q_md + 0.4 * torch.randn_like(q_md)).detach().requires_grad_(True)
    kl_md = bc_kl_loss(p_md2, q_md, action_type="multi_discrete", branch_sizes=md.branch_sizes)
    assert kl_md.item() > 1e-3
    kl_md.backward()
    assert torch.isfinite(p_md2.grad).all() and p_md2.grad.abs().sum() > 0

    # 3) Continuous diagonal Gaussian (flat tensor and (mean, log_std) tuple)
    cont = ContinuousAction(action_dim=8)
    p_c = torch.randn(B, cont.n, device=device, requires_grad=True)
    q_c = p_c.detach().clone()
    assert abs(bc_kl_loss(p_c, q_c, action_type="continuous", action_parser=cont).item()) < 1e-6
    p_c2 = (q_c + 0.3 * torch.randn_like(q_c)).detach().requires_grad_(True)
    kl_c = bc_kl_loss(p_c2, q_c, action_type="continuous", action_parser=cont)
    assert kl_c.item() > 1e-3
    # Verify exact agreement with torch.distributions.Normal KL
    mu_p, lstd_p = cont._split_params(p_c2.detach())
    mu_q, lstd_q = cont._split_params(q_c)
    ref_kl = torch.distributions.kl_divergence(
        torch.distributions.Normal(mu_p, lstd_p.exp()),
        torch.distributions.Normal(mu_q, lstd_q.exp()),
    ).sum(dim=-1).mean()
    assert torch.allclose(kl_c.detach(), ref_kl, atol=1e-5, rtol=1e-5)
    kl_c.backward()
    assert torch.isfinite(p_c2.grad).all() and p_c2.grad.abs().sum() > 0

    # Tuple form & Distribution form
    kl_tup = bc_kl_loss((mu_p, lstd_p), (mu_q, lstd_q), action_type="continuous", action_parser=cont)
    assert torch.allclose(kl_tup, ref_kl, atol=1e-5)
    kl_dist = bc_kl_loss(
        torch.distributions.Categorical(logits=p_d2.detach()),
        torch.distributions.Categorical(logits=q_d),
    )
    assert torch.allclose(kl_dist, kl_pos.detach(), atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_bc_anchor_from_checkpoint_frozen_and_gradients(tmp_path, device):
    torch.manual_seed(8)
    obs_dim, n_act = 24, 90
    policy = ActorCritic(obs_size=obs_dim, n_actions=n_act, hidden=(64, 64), activation="silu", norm="layernorm").to(device)
    bc = BehavioralCloning(policy, action_parser=LookupTableAction(device=device), cfg=BCConfig(epochs=1), device=device)
    ckpt = tmp_path / "anchor.pt"
    bc.save_checkpoint(ckpt)

    # Load anchor with template (must NOT freeze or mutate `policy`)
    anchor = BCAnchor.from_checkpoint(ckpt, model_template=policy, device=device)
    assert not anchor.model.training
    assert all(not p.requires_grad for p in anchor.model.parameters())
    assert all(p.requires_grad for p in policy.parameters())

    obs = torch.randn(32, obs_dim, device=device)
    logits_same, _ = policy.logits_and_value(obs, critic=False)
    kl_same = anchor.kl_loss(obs, logits_same)
    assert abs(kl_same.item()) < 1e-6

    # Perturb policy weights -> strictly positive KL, gradients flow ONLY to policy
    with torch.no_grad():
        for p in policy.policy.parameters():
            p.add_(0.25 * torch.randn_like(p))
    policy.zero_grad(set_to_none=True)
    logits_pert, _ = policy.logits_and_value(obs, critic=False)
    kl_pert = anchor(obs, logits_pert)
    assert kl_pert.item() > 1e-3
    (0.1 * kl_pert).backward()

    policy_grad_norm = sum(p.grad.abs().sum().item() for p in policy.policy.parameters() if p.grad is not None)
    assert policy_grad_norm > 0.0
    assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
    assert all(p.grad is None for p in anchor.model.parameters())

    # Auto-reconstruct anchor when model_template=None
    anchor_auto = BCAnchor.from_checkpoint(ckpt, model_template=None, device=device)
    assert torch.allclose(anchor.logits(obs), anchor_auto.logits(obs), atol=1e-6)

    # GRUActorCritic anchor support
    gru = GRUActorCritic(obs_size=16, n_actions=12, encoder_hidden=(32,), gru_hidden=32).to(device)
    bc_gru = BehavioralCloning(gru, cfg=BCConfig(epochs=1), device=device)
    gru_ckpt = tmp_path / "gru_anchor.pt"
    bc_gru.save_checkpoint(gru_ckpt)
    gru_anchor = BCAnchor.from_checkpoint(gru_ckpt, model_template=gru, device=device)
    obs_seq = torch.randn(8, 5, 16, device=device)
    gru_logits, _, _ = gru.forward_sequence(obs_seq.transpose(0, 1))
    kl_gru_zero = gru_anchor.kl_loss(obs_seq, gru_logits.transpose(0, 1))
    assert abs(kl_gru_zero.item()) < 1e-6
