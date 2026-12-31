"""CPU & CUDA test suite for Policy Distillation & Architecture Migration (eclipse_rl/distill.py)."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from eclipse_rl.actions import ContinuousAction, MultiDiscreteAction, RumbleAction
from eclipse_rl.distill import DistillConfig, PolicyDistiller, distill_kl_loss
from eclipse_rl.env import DefaultObs, Env, LookupTableAction
from eclipse_rl.ppo import ActorCritic, PPO, PPOConfig
from eclipse_rl.provenance import PROVENANCE_FRAMEWORK, PROVENANCE_LICENSE
from eclipse_rl.recurrent import GRUActorCritic
from eclipse_rl.rlbot_export import export_rlbot


# ------------------------------------------------------------------------------ synthetic helpers
class _SyntheticEnv:
    """Lightweight deterministic vector env (CPU/CUDA, no meshes required) for DAgger tests."""

    can_truncate = False

    def __init__(
        self,
        obs_size: int = 24,
        action_parser=None,
        n_sims: int = 8,
        n_cars: int = 2,
        device: str = "cpu",
        seed: int = 0,
        bias: float = 0.0,
        mode: str = "soccar",
    ):
        self.obs_size = int(obs_size)
        self.n_sims = int(n_sims)
        self.n_cars = int(n_cars)
        self.n_blue = self.n_cars // 2
        self.n_agents = self.n_sims * self.n_cars
        self.device = torch.device(device)
        self.actions = action_parser if action_parser is not None else LookupTableAction(device=self.device)
        self.mode = mode
        self._bias = float(bias)
        self._rng = torch.Generator(device="cpu").manual_seed(seed)
        self._step_count = 0
        self._state = torch.zeros(self.n_agents, self.obs_size, device=self.device)

    def reset(self) -> torch.Tensor:
        self._step_count = 0
        s = torch.randn(self.n_agents, self.obs_size, generator=self._rng).to(self.device) * 0.5 + self._bias
        self._state.copy_(s)
        return self._state.clone()

    def step(self, actions: torch.Tensor):
        ctl = self.actions(actions).float()
        self._step_count += 1
        noise = torch.randn(self.n_agents, self.obs_size, generator=self._rng).to(self.device) * 0.1
        # Smooth state evolution driven by controls
        proj = torch.zeros_like(self._state)
        c_dim = min(ctl.shape[-1], self.obs_size)
        proj[:, :c_dim] = ctl[:, :c_dim] * 0.25
        self._state = (0.85 * self._state + proj + noise).clamp(-3.0, 3.0) + 0.15 * self._bias
        term = torch.zeros(self.n_agents, dtype=torch.bool, device=self.device)
        trunc = torch.full((self.n_agents,), (self._step_count % 12 == 0), dtype=torch.bool, device=self.device)
        if trunc.any():
            fresh = torch.randn(self.n_agents, self.obs_size, generator=self._rng).to(self.device) * 0.5 + self._bias
            self._state = torch.where(trunc[:, None], fresh, self._state)
        rew = torch.zeros(self.n_agents, device=self.device)
        goal = torch.zeros(self.n_sims, dtype=torch.long, device=self.device)
        return self._state.clone(), rew, term, trunc, goal


def _make_structured_teacher(
    obs_size: int,
    n_actions: int,
    hidden: tuple[int, ...] = (128, 128),
    *,
    seed: int = 0,
    logit_scale: float = 5.0,
    activation: str = "silu",
    norm: str = "none",
    continuous: bool = False,
) -> ActorCritic:
    """Create a smooth, trained-scale teacher with crisp, non-degenerate action preferences."""
    torch.manual_seed(seed)
    teacher = ActorCritic(obs_size, n_actions, hidden=hidden, activation=activation, norm=norm)
    with torch.no_grad():
        for m in teacher.policy:
            if isinstance(m, nn.Linear):
                m.weight.mul_(2.0)
        last_linear = teacher.policy[-1]
        assert isinstance(last_linear, nn.Linear)
        if continuous:
            d = n_actions // 2
            last_linear.weight[:d].mul_(2.0)
            last_linear.weight[d:].mul_(0.2)
            last_linear.bias[d:].fill_(-0.5)
        else:
            last_linear.weight.mul_(logit_scale)
        for m in teacher.critic:
            if isinstance(m, nn.Linear):
                m.weight.mul_(2.0)
    teacher.eval()
    return teacher


def _make_obs_batch(n: int, obs_size: int, seed: int = 0, rank: int = 4) -> torch.Tensor:
    """Generate structured low-rank observations resembling game state manifolds."""
    g = torch.Generator().manual_seed(seed)
    basis = torch.randn(rank, obs_size, generator=g) / math.sqrt(rank)
    latents = torch.randn(n, rank, generator=g)
    return latents @ basis


# ==============================================================================
# 1. Core KL / JS divergence math across all 4 action spaces
# ==============================================================================


def test_distill_kl_loss_properties_all_action_spaces():
    torch.manual_seed(0)
    B = 32
    cases = [
        ("discrete", LookupTableAction(device="cpu"), 90),
        ("multi_discrete", MultiDiscreteAction(device="cpu"), 21),
        ("multi_discrete", RumbleAction(LookupTableAction(device="cpu"), device="cpu", factored=True), 92),
        ("discrete", RumbleAction(LookupTableAction(device="cpu"), device="cpu", factored=False), 180),
        ("continuous", ContinuousAction(), 16),
    ]
    for atype, parser, n_out in cases:
        t_lg = torch.randn(B, n_out)
        s_lg = torch.randn(B, n_out, requires_grad=True)
        for mode in ("forward", "reverse", "js"):
            # Self-divergence is zero
            zero_div = distill_kl_loss(t_lg, t_lg, action_type=atype, action_parser=parser, kl_mode=mode)
            assert zero_div.item() < 1e-5, f"{atype}/{mode} self-divergence={zero_div.item()}"
            # Positive divergence with valid finite gradients
            div = distill_kl_loss(t_lg, s_lg, action_type=atype, action_parser=parser, kl_mode=mode, temperature=1.5)
            assert torch.isfinite(div) and div.item() > 0.0
            grad = torch.autograd.grad(div, s_lg, retain_graph=False)[0]
            assert torch.isfinite(grad).all() and grad.abs().sum().item() > 0.0


# ==============================================================================
# 2. Larger ActorCritic -> Smaller ActorCritic across ALL 4 action spaces (CPU < 5s)
# ==============================================================================


@pytest.mark.parametrize(
    "name,parser_fn",
    [
        ("lookup", lambda: LookupTableAction(device="cpu")),
        ("rumble_factored", lambda: RumbleAction(LookupTableAction(device="cpu"), device="cpu", factored=True)),
        ("rumble_flat", lambda: RumbleAction(LookupTableAction(device="cpu"), device="cpu", factored=False)),
        ("multi_discrete", lambda: MultiDiscreteAction(device="cpu")),
        ("continuous", lambda: ContinuousAction()),
    ],
)
def test_distill_offline_all_action_spaces_cpu(name: str, parser_fn):
    parser = parser_fn()
    obs_size = 24
    is_cont = isinstance(parser, ContinuousAction)
    teacher = _make_structured_teacher(
        obs_size, parser.n, hidden=(128, 128), seed=10, continuous=is_cont
    )
    teacher_before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}

    torch.manual_seed(11)
    student = ActorCritic(obs_size, parser.n, hidden=(64, 64), activation="silu", norm="none")
    g = torch.Generator().manual_seed(12)
    rank = 3 if name == "multi_discrete" else 4
    n_train = 1536 if name == "multi_discrete" else 1024
    basis = torch.randn(rank, obs_size, generator=g) / math.sqrt(rank)
    obs_train = torch.randn(n_train, rank, generator=g) @ basis
    obs_val = torch.randn(256, rank, generator=g) @ basis

    cfg = DistillConfig(
        lr=1.2e-2,
        lr_end=3e-4,
        epochs=45 if name == "multi_discrete" else 28,
        minibatch_size=192 if name == "multi_discrete" else 128,
        temperature=1.0,
        kl_mode="forward",
        value_coef=0.5,
        optimizer="adamw",
        amp="none",
        grad_clip=1.0,
        seed=0,
    )
    distiller = PolicyDistiller(student, teacher, action_parser=parser, cfg=cfg, device="cpu")
    init_metrics = distiller.evaluate(obs_val)
    t0 = time.perf_counter()
    hist = distiller.distill_offline(obs_train)
    elapsed = time.perf_counter() - t0
    final_metrics = distiller.evaluate(obs_val)
    assert elapsed < 5.0, f"{name} distillation took {elapsed:.2f}s (> 5s)"
    assert final_metrics["kl"] < init_metrics["kl"] * 0.10, (
        f"{name}: KL did not drop cleanly ({init_metrics['kl']:.4f} -> {final_metrics['kl']:.4f})"
    )
    assert final_metrics["top1_agreement"] > 0.90, (
        f"{name}: top1_agreement={final_metrics['top1_agreement']:.3f} <= 0.90"
    )
    assert final_metrics["value_mse"] < init_metrics["value_mse"] * 0.10
    assert all(math.isfinite(r["kl"]) and math.isfinite(r["loss"]) for r in hist)

    # Frozen teacher weights must be bit-for-bit untouched
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, teacher_before[k]), f"Teacher parameter {k} was mutated!"


def test_distill_kl_modes_and_muon_optimizer_cpu():
    parser = LookupTableAction(device="cpu")
    obs_size = 24
    obs = _make_obs_batch(1024, obs_size, seed=21, rank=4)
    teacher = _make_structured_teacher(obs_size, parser.n, hidden=(96, 96), seed=22)

    for kl_mode, opt_name in (("reverse", "adamw"), ("js", "adamw"), ("forward", "muon")):
        torch.manual_seed(23)
        student = ActorCritic(obs_size, parser.n, hidden=(64, 64), activation="silu", norm="none")
        cfg = DistillConfig(
            lr=6e-3,
            lr_end=3e-4,
            epochs=40,
            minibatch_size=96,
            kl_mode=kl_mode,
            temperature=1.5 if kl_mode == "forward" else 1.0,
            optimizer=opt_name,
            muon_lr=0.02,
            amp="none",
        )
        distiller = PolicyDistiller(student, teacher, action_parser=parser, cfg=cfg, device="cpu")
        m0 = distiller.evaluate(obs)
        distiller.distill_offline(obs)
        m1 = distiller.evaluate(obs)
        assert m1["kl"] < m0["kl"] * 0.15
        assert m1["top1_agreement"] > 0.90


# ==============================================================================
# 3. Architecture Migration: MLP -> GRUActorCritic & EntityAttention -> MLP
# ==============================================================================


def test_architecture_migration_mlp_to_gru_cpu():
    parser = LookupTableAction(device="cpu")
    obs_size = 24
    teacher = _make_structured_teacher(obs_size, parser.n, hidden=(128, 128), seed=30)

    torch.manual_seed(31)
    student = GRUActorCritic(
        obs_size=obs_size,
        n_actions=parser.n,
        encoder_hidden=(64, 64),
        gru_hidden=64,
        num_layers=1,
        activation="silu",
        norm="none",
    )

    # 3D sequence dataset [N_seq, T, obs_size] of smooth trajectories with realistic episode resets
    g = torch.Generator().manual_seed(32)
    rank = 3
    basis = torch.randn(rank, obs_size, generator=g) / math.sqrt(rank)

    def _make_traj(n_s: int, t_len: int) -> torch.Tensor:
        z = torch.empty(n_s, t_len, rank)
        z[:, 0] = torch.randn(n_s, rank, generator=g)
        for t in range(1, t_len):
            z[:, t] = 0.85 * z[:, t - 1] + 0.4 * torch.randn(n_s, rank, generator=g)
        return z @ basis

    n_seq, seq_len = 512, 4
    obs_seq = _make_traj(n_seq, seq_len)
    dones_seq = torch.zeros(n_seq, seq_len, dtype=torch.float32)
    dones_seq[::4, 2] = 1.0

    val_seq = _make_traj(64, seq_len)
    val_dones = torch.zeros(64, seq_len, dtype=torch.float32)
    val_dones[::4, 2] = 1.0

    cfg = DistillConfig(
        lr=1e-2,
        lr_end=3e-4,
        epochs=35,
        minibatch_size=64,
        kl_mode="forward",
        value_coef=0.5,
        amp="none",
        seed=3,
    )
    distiller = PolicyDistiller(student, teacher, action_parser=parser, cfg=cfg, device="cpu")
    m0 = distiller.evaluate(val_seq, dones=val_dones)
    t0 = time.perf_counter()
    distiller.distill_offline({"obs": obs_seq, "dones": dones_seq})
    elapsed = time.perf_counter() - t0
    m1 = distiller.evaluate(val_seq, dones=val_dones)
    assert elapsed < 5.0, f"MLP -> GRU distillation took {elapsed:.2f}s (> 5s)"
    assert m1["kl"] < m0["kl"] * 0.15
    assert m1["top1_agreement"] > 0.90, f"MLP -> GRU top1_agreement={m1['top1_agreement']:.3f}"


def test_architecture_migration_attention_to_compact_mlp_cpu():
    parser = LookupTableAction(device="cpu")
    obs_size = DefaultObs(max_team_size=3, device="cpu").size()  # 165
    torch.manual_seed(40)
    teacher = ActorCritic(
        obs_size, parser.n, hidden=(64,), activation="silu", norm="rmsnorm", attention_dim=32, attention_heads=4
    )
    with torch.no_grad():
        teacher.policy[-1].weight.mul_(4.0)
    student = ActorCritic(obs_size, parser.n, hidden=(96, 96), activation="silu", norm="layernorm")

    g = torch.Generator().manual_seed(41)
    basis = torch.randn(4, obs_size, generator=g) / 2.0
    obs_tr = torch.randn(1024, 4, generator=g) @ basis
    obs_va = torch.randn(256, 4, generator=g) @ basis
    cfg = DistillConfig(lr=6e-3, lr_end=5e-4, epochs=30, minibatch_size=128, amp="none", seed=4)
    distiller = PolicyDistiller(student, teacher, action_parser=parser, cfg=cfg, device="cpu")
    m0 = distiller.evaluate(obs_va)
    distiller.distill_offline(obs_tr)
    m1 = distiller.evaluate(obs_va)

    assert m1["kl"] < m0["kl"] * 0.15
    assert m1["top1_agreement"] > 0.90


# ==============================================================================
# 4. Multi-Specialist Teachers -> 1 Unified Student (Offline & On-Policy)
# ==============================================================================


def test_multi_specialist_teachers_to_unified_student_cpu():
    t0 = time.perf_counter()
    parser = LookupTableAction(device="cpu")
    obs_size = 24

    teacher_1v1 = _make_structured_teacher(obs_size, parser.n, hidden=(96, 96), seed=50)
    teacher_2v2 = _make_structured_teacher(obs_size, parser.n, hidden=(96, 96), seed=51)

    # Distinct state subspaces (mimicking 1v1 zero-padded teammate slots vs 2v2 active teammate slots)
    g = torch.Generator().manual_seed(52)
    b1 = torch.randn(4, obs_size, generator=g) / 2.0
    b2 = torch.randn(4, obs_size, generator=g) / 2.0
    obs_1v1_tr = torch.randn(768, 4, generator=g) @ b1
    obs_1v1_tr[:, -2:] = torch.tensor([2.5, -2.5])
    obs_2v2_tr = torch.randn(768, 4, generator=g) @ b2
    obs_2v2_tr[:, -2:] = torch.tensor([-2.5, 2.5])

    obs_1v1_va = torch.randn(192, 4, generator=g) @ b1
    obs_1v1_va[:, -2:] = torch.tensor([2.5, -2.5])
    obs_2v2_va = torch.randn(192, 4, generator=g) @ b2
    obs_2v2_va[:, -2:] = torch.tensor([-2.5, 2.5])

    torch.manual_seed(56)
    student = ActorCritic(obs_size, parser.n, hidden=(96, 96), activation="silu", norm="none")
    cfg = DistillConfig(lr=8e-3, lr_end=5e-4, epochs=35, minibatch_size=128, amp="none", seed=5)
    distiller = PolicyDistiller(
        student,
        teachers={"1v1": teacher_1v1, "2v2": teacher_2v2},
        action_parser=parser,
        cfg=cfg,
        device="cpu",
    )

    m0 = distiller.evaluate({"1v1": obs_1v1_va, "2v2": obs_2v2_va})
    distiller.distill_offline({"1v1": obs_1v1_tr, "2v2": obs_2v2_tr})
    m1_all = distiller.evaluate({"1v1": obs_1v1_va, "2v2": obs_2v2_va})
    m1_1v1 = distiller.evaluate(obs_1v1_va, teacher_ids=["1v1"] * len(obs_1v1_va))
    m1_2v2 = distiller.evaluate(obs_2v2_va, teacher_ids=["2v2"] * len(obs_2v2_va))

    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Multi-specialist distillation took {elapsed:.2f}s (> 5s)"
    assert m1_all["kl"] < m0["kl"] * 0.2
    assert m1_1v1["top1_agreement"] > 0.90, f"1v1 specialist agreement={m1_1v1['top1_agreement']:.3f}"
    assert m1_2v2["top1_agreement"] > 0.90, f"2v2 specialist agreement={m1_2v2['top1_agreement']:.3f}"

    # Also verify on-policy DAgger with multi-specialist envs + beta_teacher annealing 1.0 -> 0.0
    env_1v1 = _SyntheticEnv(obs_size=obs_size, action_parser=parser, n_sims=4, n_cars=2, bias=0.5, seed=60)
    env_2v2 = _SyntheticEnv(obs_size=obs_size, action_parser=parser, n_sims=4, n_cars=4, bias=-0.5, seed=61)
    on_cfg = DistillConfig(
        lr=3e-3,
        lr_end=5e-4,
        total_steps=384,
        batch_size=96,
        minibatch_size=48,
        update_epochs=2,
        beta_teacher=(1.0, 0.0),
        amp="none",
        seed=6,
    )
    on_distiller = PolicyDistiller(
        ActorCritic(obs_size, parser.n, hidden=(64, 64), activation="silu", norm="layernorm"),
        teachers={"1v1": teacher_1v1, "2v2": teacher_2v2},
        action_parser=parser,
        cfg=on_cfg,
        device="cpu",
    )
    on_hist = on_distiller.distill_on_policy({"1v1": env_1v1, "2v2": env_2v2}, steps=384)
    assert len(on_hist) >= 3
    assert math.isclose(on_hist[0]["beta_teacher"], 1.0, abs_tol=1e-6)
    assert math.isclose(on_hist[-1]["beta_teacher"], 0.0, abs_tol=1e-6)
    assert on_hist[-1]["kl"] < on_hist[0]["kl"]
    assert all(math.isfinite(r["kl"]) and r["sps"] > 0.0 for r in on_hist)


def test_on_policy_dagger_gru_student_cpu():
    parser = MultiDiscreteAction(device="cpu")
    obs_size = 20
    teacher = _make_structured_teacher(obs_size, parser.n, hidden=(64, 64), seed=70)
    student = GRUActorCritic(obs_size, parser.n, encoder_hidden=(32,), gru_hidden=32, num_layers=1)
    env = _SyntheticEnv(obs_size=obs_size, action_parser=parser, n_sims=4, n_cars=2, seed=71)

    cfg = DistillConfig(
        lr=5e-3,
        batch_size=128,
        minibatch_size=64,
        update_epochs=3,
        seq_len=8,
        beta_teacher=1.0,
        beta_teacher_end=0.0,
        amp="none",
        seed=7,
    )
    distiller = PolicyDistiller(student, teacher, action_parser=parser, cfg=cfg, device="cpu")
    hist = distiller.distill_on_policy(env, steps=384)
    assert len(hist) >= 3
    assert hist[-1]["kl"] < hist[0]["kl"]
    assert all(math.isfinite(r["kl"]) and math.isfinite(r["top1_agreement"]) for r in hist)


# ==============================================================================
# 5. Checkpoint compatibility: weights_only=True, provenance, PPO.load(), export_rlbot()
# ==============================================================================


def test_checkpoint_provenance_ppo_load_and_export_rlbot_cpu(tmp_path: Path):
    obs_size = DefaultObs(max_team_size=3, device="cpu").size()  # 165
    parser = LookupTableAction(device="cpu")
    obs = _make_obs_batch(128, obs_size, seed=80, rank=8)

    # 1) ActorCritic student checkpoint -> weights_only=True + PPO.load() + export_rlbot()
    teacher = _make_structured_teacher(obs_size, parser.n, hidden=(128, 128), seed=81)
    student_mlp = ActorCritic(obs_size, parser.n, hidden=(64, 64), activation="silu", norm="layernorm")
    dist_mlp = PolicyDistiller(
        student_mlp,
        teacher,
        action_parser=parser,
        cfg=DistillConfig(epochs=2, minibatch_size=64, amp="none", optimizer="adamw"),
        device="cpu",
    )
    dist_mlp.distill_offline(obs)
    ckpt_mlp = tmp_path / "distill_mlp.pt"
    dist_mlp.save_checkpoint(ckpt_mlp)

    loaded = torch.load(str(ckpt_mlp), map_location="cpu", weights_only=True)
    assert loaded["provenance"]["framework"] == PROVENANCE_FRAMEWORK
    assert loaded["provenance"]["license"] == PROVENANCE_LICENSE
    assert loaded["provenance"]["stage"] == "distill"
    assert loaded["distill_meta"]["student_class"] == "ActorCritic"
    assert loaded["distill_meta"]["action_type"] == "discrete"

    # Load into PPO cleanly
    dummy_env = _SyntheticEnv(obs_size=obs_size, action_parser=parser, n_sims=2, n_cars=2, device="cpu")
    ppo_cfg = PPOConfig(**loaded["cfg"])
    ppo = PPO([dummy_env], ppo_cfg, device="cpu")
    ppo.load(str(ckpt_mlp))
    for k, v in student_mlp.state_dict().items():
        assert torch.allclose(ppo.net.state_dict()[k], v)

    # Export to RLBot v5
    out_mlp = tmp_path / "bot_mlp"
    export_rlbot(str(ckpt_mlp), str(out_mlp), name="DistilledMLP")
    info_mlp = json.loads((out_mlp / "agent.json").read_text(encoding="utf-8"))
    assert info_mlp["arch"] == "actor_critic"
    assert info_mlp["action"]["kind"] == "lookup"
    assert (out_mlp / "policy.npz").is_file()
    assert (out_mlp / "bot.toml").is_file()

    # 2) GRUActorCritic migrated student checkpoint -> weights_only=True + export_rlbot()
    student_gru = GRUActorCritic(
        obs_size=obs_size, n_actions=parser.n, encoder_hidden=(64,), gru_hidden=64, activation="relu", norm="layernorm"
    )
    dist_gru = PolicyDistiller(
        student_gru,
        teacher,
        action_parser=parser,
        cfg=DistillConfig(epochs=2, minibatch_size=64, amp="none"),
        device="cpu",
    )
    dist_gru.distill_offline(obs)
    ckpt_gru = tmp_path / "distill_gru.pt"
    dist_gru.save_checkpoint(ckpt_gru)

    loaded_gru = torch.load(str(ckpt_gru), map_location="cpu", weights_only=True)
    assert loaded_gru["provenance"]["stage"] == "distill"
    assert loaded_gru["distill_meta"]["student_class"] == "GRUActorCritic"

    out_gru = tmp_path / "bot_gru"
    export_rlbot(str(ckpt_gru), str(out_gru), name="DistilledGRU")
    info_gru = json.loads((out_gru / "agent.json").read_text(encoding="utf-8"))
    assert info_gru["arch"] == "gru"
    assert info_gru["activation"] == "relu"
    assert info_gru["gru"]["hidden_size"] == 64
    assert (out_gru / "policy.npz").is_file()


# ==============================================================================
# 6. Live GPU On-Policy Distillation inside real EclipseRL Env
# ==============================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for live GPU Env distillation test")
def test_distill_on_policy_live_gpu_env(meshes, tmp_path: Path):
    env = Env(meshes, n_sims=32, team_size=1, tick_skip=8, seed=0, device="cuda")
    obs_size = env.obs_size
    n_actions = env.actions.n

    teacher = _make_structured_teacher(obs_size, n_actions, hidden=(256, 256), seed=90, logit_scale=2.5).cuda()
    teacher_before = {k: v.detach().clone() for k, v in teacher.state_dict().items()}

    torch.manual_seed(91)
    student = ActorCritic(obs_size, n_actions, hidden=(128, 128), activation="silu", norm="layernorm").cuda()

    cfg = DistillConfig(
        lr=3e-3,
        lr_end=5e-4,
        batch_size=2048,
        minibatch_size=512,
        update_epochs=4,
        kl_mode="forward",
        value_coef=0.5,
        beta_teacher=(1.0, 0.0),
        optimizer="adamw",
        amp="bf16",
        grad_clip=1.0,
        seed=0,
    )
    distiller = PolicyDistiller(student, teacher, action_parser=env.actions, cfg=cfg, device="cuda")
    hist = distiller.distill_on_policy(env, steps=12_288)

    assert len(hist) >= 5
    for rec in hist:
        assert math.isfinite(rec["kl"]) and rec["kl"] >= 0.0
        assert math.isfinite(rec["loss"])
        assert math.isfinite(rec["value_mse"]) and rec["value_mse"] >= 0.0
        assert 0.0 <= rec["top1_agreement"] <= 1.0
        assert rec["sps"] > 0.0

    # KL drops and top-1 agreement rises over the live DAgger iterations
    assert hist[-1]["kl"] < hist[0]["kl"] * 0.5, f"KL failed to drop: {hist[0]['kl']:.4f} -> {hist[-1]['kl']:.4f}"
    assert hist[-1]["top1_agreement"] > hist[0]["top1_agreement"], (
        f"Agreement did not rise: {hist[0]['top1_agreement']:.3f} -> {hist[-1]['top1_agreement']:.3f}"
    )
    assert math.isclose(hist[0]["beta_teacher"], 1.0, abs_tol=1e-6)
    assert math.isclose(hist[-1]["beta_teacher"], 0.0, abs_tol=1e-6)

    # Zero NaNs in student weights and teacher completely untouched
    for p in student.parameters():
        assert torch.isfinite(p).all()
    for k, v in teacher.state_dict().items():
        assert torch.equal(v, teacher_before[k])

    # Verify saved checkpoint from GPU run loads and exports cleanly
    ckpt = tmp_path / "gpu_distill.pt"
    distiller.save_checkpoint(ckpt)
    ck = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    assert ck["provenance"]["stage"] == "distill"
    export_rlbot(str(ckpt), str(tmp_path / "gpu_bot"), name="GPUDistillBot")
