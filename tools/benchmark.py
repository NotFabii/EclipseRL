"""Measures the numbers in the README on your own GPU.

    python tools/benchmark.py --meshes path/to/collision_meshes            # simulator + PPO, 1v1 / 2v2 / 3v3
    python tools/benchmark.py --meshes ... --only sim --sims 8192,16384
    torchrun --standalone --nproc_per_node=4 tools/benchmark.py --meshes ... --only ppo      # all GPUs together

Simulator: random controls from the 90-entry action table, new ones every step. One arena tick = one 120 Hz physics
tick of one whole match. PPO: complete training iterations (rollout + update) with the baseline learner.
Close other programs that use the GPU first.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402

from eclipse_rl import Env, ExtObs, LookupTableAction, PPO, PPOConfig, Sim, init_distributed  # noqa: E402


def bench_sim(meshes: str, n_sims: int, team: int, tick_skip: int, seconds: float) -> float:
    """Arena ticks per second."""
    sim = Sim(meshes, n_sims, 2 * team, tick_skip)
    table = LookupTableAction().table
    # Pre-generated so that the random number generator is not part of the measurement.
    controls = [table[torch.randint(0, len(table), (n_sims, 2 * team), device="cuda")] for _ in range(64)]

    def run(steps: int) -> float:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(steps):
            sim.step(controls[i % 64])
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    run(450)                                        # 30 s of play: leave the synchronized kickoff behind
    steps = max(64, int(seconds * 200 / run(200)))
    rate = n_sims * tick_skip * steps / run(steps)
    sim.close()
    return rate


def bench_ppo(meshes: str, n_agents: int, team: int, minibatch: int, iterations: int, dist,
              shared_layers: int = 0, activation: str = "relu", norm: str = "none",
              residual: bool = False, attention_dim: int = 0, optimizer: str = "adam",
              ext_obs: bool = False, latency: int = 0, fused_loss: bool = True,
              play_ahead: bool = False, mask_actions: bool = False) -> tuple:
    """(agent steps per second, rollout ms, update ms)"""
    env = Env(meshes, n_agents // (2 * team), team_size=team, seed=dist.rank,
              obs_builder=ExtObs() if ext_obs else None, latency=latency)
    cfg = PPOConfig(batch_size=8 * env.n_agents, minibatch_size=minibatch, shared_layers=shared_layers,
                    activation=activation, norm=norm, residual=residual, attention_dim=attention_dim,
                    optimizer=optimizer, fused_loss=fused_loss, play_ahead=play_ahead, mask_actions=mask_actions)
    ppo = PPO([env], cfg, dist=dist)
    for _ in range(6 if play_ahead else 3):
        ppo.train_iteration()
    t0 = time.perf_counter()
    infos = [ppo.train_iteration() for _ in range(iterations)]
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    collect = sum(i["collect_s"] for i in infos)
    update = sum(i["update_s"] for i in infos)
    steps = iterations * ppo.agent_steps * dist.world_size
    env.sim.close()
    return steps / wall, 1000 * collect / iterations, 1000 * update / iterations


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meshes", required=True, help="folder with the dumped Soccar collision meshes (.cmf)")
    ap.add_argument("--only", choices=["sim", "ppo"])
    ap.add_argument("--sims", default="8192,16384", help="matches per simulator measurement")
    ap.add_argument("--modes", default="1,2,3")
    ap.add_argument("--agents", type=int, default=16384, help="agents in the PPO measurement")
    ap.add_argument("--minibatch", type=int, default=32768, help="PPO minibatch per GPU")
    ap.add_argument("--tick-skip", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=3.0, help="length of one simulator measurement")
    ap.add_argument("--shared-layers", type=int, default=0)
    ap.add_argument("--activation", default="relu", choices=["relu", "silu", "gelu", "swiglu"])
    ap.add_argument("--norm", default="none", choices=["none", "layernorm", "rmsnorm"])
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--attention-dim", type=int, default=0)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "muon"])
    ap.add_argument("--ext-obs", action="store_true")
    ap.add_argument("--latency", type=int, default=0)
    ap.add_argument("--play-ahead", action="store_true")
    ap.add_argument("--mask-actions", action="store_true")
    ap.add_argument("--no-fused", action="store_true", help="disable fused CUDA PPO loss/sampling kernels")
    args = ap.parse_args()
    modes = [int(m) for m in args.modes.split(",")]

    dist = init_distributed()
    if dist.enabled and args.only != "ppo":
        ap.error("several GPUs are only measured with --only ppo")
    if not dist.is_main:
        sys.stdout = open(os.devnull, "w")
    print(f"{dist.world_size} x {torch.cuda.get_device_name()}, PyTorch {torch.__version__}\n")
    if args.only != "ppo":
        print("| Mode | Arenas | Arena ticks/s | Agent steps/s | x real time |\n|---|---:|---:|---:|---:|")
        for n in (int(s) for s in args.sims.split(",")):
            for m in modes:
                r = bench_sim(args.meshes, n, m, args.tick_skip, args.seconds)
                print(f"| {m}v{m} | {n:,} | {r / 1e6:.2f}M | {r * 2 * m / args.tick_skip / 1e6:.2f}M | {r / 120:,.0f} |",
                      flush=True)
        print()
    if args.only != "sim":
        print(f"PPO: 8 steps per agent and iteration, 3 epochs, minibatch {args.minibatch:,}\n")
        print("| Mode | Agents | Training agent steps/s | Rollout | PPO update |\n|---|---:|---:|---:|---:|")
        for m in modes:
            sps, c, u = bench_ppo(args.meshes, args.agents, m, args.minibatch, 20, dist,
                                  shared_layers=args.shared_layers, activation=args.activation, norm=args.norm,
                                  residual=args.residual, attention_dim=args.attention_dim, optimizer=args.optimizer,
                                  ext_obs=args.ext_obs, latency=args.latency, fused_loss=not args.no_fused,
                                  play_ahead=args.play_ahead, mask_actions=args.mask_actions)
            print(f"| {m}v{m} | {args.agents // (2 * m) * 2 * m * dist.world_size:,} | {sps / 1e3:.0f}k | {c:.1f} ms | {u:.1f} ms |", flush=True)
    dist.close()


if __name__ == "__main__":
    main()
