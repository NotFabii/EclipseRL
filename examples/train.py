"""Self-play PPO with the baseline obs/actions/rewards.

    python examples/train.py --meshes path/to/collision_meshes --sims 2048 --modes 1,2,3
    torchrun --standalone --nproc_per_node=4 examples/train.py --meshes ...      # 4 GPUs, see README for clusters

--sims, --batch and --minibatch are per GPU.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from eclipse_rl import (  # noqa: E402
    CurriculumScheduler, Env, ExtObs, OpponentPool, PPO, PPOConfig, Starts, TrainLog,
    find_sims, init_distributed, make_default_curriculum, make_mode_preset,
)
from eclipse_rl.ui.live_bridge import LiveBridge, state_to_arena_frame  # noqa: E402
from eclipse_rl.ui.studio import (  # noqa: E402
    build_reward_from_recipe,
    build_state_setter_from_recipe,
    load_recipe_json,
)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", default="", help="folder with the dumped Soccar collision meshes (.cmf)")
    ap.add_argument("--sims", default="2048", help="matches per mode (and GPU), or 'auto' to measure the fastest number")
    ap.add_argument("--modes", default="1", help="team sizes, e.g. 1 or 1,2,3 (one env per mode, trained together)")
    ap.add_argument("--mode", default="soccar",
                    choices=["soccar", "heatseeker", "hoops", "snowday", "dropshot", "rumble", "custom"],
                    help="game mode to simulate (default: soccar)")
    ap.add_argument("--arena", default=None,
                    help="custom map folder containing .cmf collision meshes (and optional arena.json)")
    ap.add_argument("--match-length", type=float, default=0.0,
                    help="optional match clock length in seconds (0 = disabled, e.g. 300 for 5-min match + OT)")
    ap.add_argument("--mode-obs", action="store_true",
                    help="use mode-specific ModeObs, mode reward, and RumbleAction (when --mode rumble)")
    ap.add_argument("--bc-anchor", default=None,
                    help="path to a BC/PPO checkpoint for frozen KL-anchor regularization during PPO fine-tuning")
    ap.add_argument("--bc-kl-coef", type=float, default=0.0,
                    help="weight of KL(pi_current || pi_anchor) regularization when --bc-anchor is set")
    ap.add_argument("--tick-skip", type=int, default=8)
    ap.add_argument("--batch", type=int, default=100_000)
    ap.add_argument("--minibatch", type=int, default=12_500, help="samples per gradient step")
    ap.add_argument("--shared-layers", type=int, default=0,
                    help="hidden layers (of 3) that policy and critic use together: faster, see docs/training.md")
    ap.add_argument("--activation", default="relu", choices=["relu", "silu", "gelu", "swiglu"])
    ap.add_argument("--norm", default="none", choices=["none", "layernorm", "rmsnorm"])
    ap.add_argument("--residual", action="store_true", help="residual skip connections on equal-width hidden layers")
    ap.add_argument("--attention-dim", type=int, default=0, help=">0 enables entity attention over ball, cars, and boost pads")
    ap.add_argument("--attention-heads", type=int, default=4)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "muon"])
    ap.add_argument("--muon-lr", type=float, default=0.02, help="Muon learning rate for 2D matrix weights")
    ap.add_argument("--target-entropy", type=float, default=None, help="adaptive entropy bonus target (e.g. 0.5)")
    ap.add_argument("--mask-actions", action="store_true", help="mask impossible jump/air actions")
    ap.add_argument("--play-ahead", action="store_true", help="overlap next rollout & current update on two CUDA streams")
    ap.add_argument("--fp8", action="store_true", help="use FP8Linear (float8_e4m3fn) for qualifying hidden layers on SM >= 89")
    ap.add_argument("--ext-obs", action="store_true",
                    help="use ExtObs (continuous boost pad cooldowns and jump/flip/handbrake timers)")
    ap.add_argument("--latency", type=int, default=0,
                    help="action latency in physics ticks (e.g. 1 to match RLBot input delay)")
    ap.add_argument("--lr-end", type=float, default=None, help="cosine decay target learning rate")
    ap.add_argument("--ent-end", type=float, default=None, help="linear decay target entropy coefficient")
    ap.add_argument("--schedule-steps", type=int, default=0, help="agent steps for lr/entropy schedules")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA weight decay (e.g. 0.995, 0 = off)")
    ap.add_argument("--iterations", type=int, default=1_000_000)
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-touch", type=float, default=0.0, help="end an episode after so many seconds without a touch")
    ap.add_argument("--old-opponents", type=float, default=0.0,
                    help="share of the matches against older versions of the agent, e.g. 0.2")
    ap.add_argument("--pfsp", type=float, default=0.0,
                    help="PFSP exponent for --old-opponents (e.g. 2.0 samples harder snapshots more often)")
    ap.add_argument("--starts", default=None,
                    help="start situations and their shares, e.g. air=0.2,wall=0.1,shot=0.1 (rest: kickoffs)")
    ap.add_argument("--reward-recipe", default=None,
                    help="path to a Reward Studio JSON recipe file")
    ap.add_argument("--state-recipe", default=None,
                    help="path to a State Setter Studio JSON recipe file")
    ap.add_argument("--auto-tuner", action="store_true",
                    help="enable KL-targeted AutoTuner (adaptive LR, explained-variance & plateau hooks)")
    ap.add_argument("--kl-target", type=float, default=0.015,
                    help="target approx_kl for --auto-tuner")
    ap.add_argument("--critic-type", default="scalar", choices=["scalar", "hl_gauss"],
                    help="critic value head: standard scalar MSE or HL-Gauss categorical distribution")
    ap.add_argument("--symlog-targets", action="store_true",
                    help="apply DreamerV3 symlog compression to critic value targets")
    ap.add_argument("--popart", action="store_true",
                    help="enable PopArt adaptive value normalization")
    ap.add_argument("--critic-lr", type=float, default=None,
                    help="decoupled critic learning rate (default: share policy lr)")
    ap.add_argument("--critic-epochs", type=int, default=0,
                    help="extra critic-only update epochs per iteration")
    ap.add_argument("--policy-loss", default="ppo", choices=["ppo", "dual_clip", "spo"],
                    help="policy loss objective: ppo, dual_clip, or spo")
    ap.add_argument("--adv-clip", type=float, default=0.0,
                    help="clamp normalized advantages to [-adv_clip, adv_clip] (0 = off)")
    ap.add_argument("--curriculum", default=None,
                    help="automated curriculum: 'default' for built-in 3-stage RL curriculum, or path to curriculum JSON")
    ap.add_argument("--tensorboard", action="store_true", help="also log for TensorBoard (pip install tensorboard)")
    ap.add_argument("--live-bridge", action="store_true",
                    help="emit live metrics/arena snapshots and poll live_tune.json for the EclipseRL Control Panel")
    return ap


def load_studio_recipes(
    reward_recipe_path: str | None = None,
    state_recipe_path: str | None = None,
    starts_spec: str | None = None,
):
    """Load optional Studio JSON recipes into ``(reward_recipe_dict, starts_obj)``."""
    reward_recipe = load_recipe_json(reward_recipe_path) if reward_recipe_path else None
    if state_recipe_path:
        state_recipe = load_recipe_json(state_recipe_path)
        starts = build_state_setter_from_recipe(state_recipe)
    else:
        starts = Starts.parse(starts_spec) if starts_spec else None
    return reward_recipe, starts


def load_curriculum(spec: str | None) -> CurriculumScheduler | None:
    """Load an automated ``CurriculumScheduler`` from ``'default'`` or a JSON file path."""
    if not spec:
        return None
    if spec.strip().lower() == "default":
        return make_default_curriculum()
    return CurriculumScheduler.from_json(spec)


def main():
    ap = build_arg_parser()
    args = ap.parse_args()
    if not args.meshes and not args.arena and args.mode not in ("hoops", "dropshot"):
        ap.error("--meshes is required unless --arena is set or using procedural hoops/dropshot")
    if args.sims != "auto" and not args.sims.isdigit():
        ap.error("--sims must be a number or 'auto'")
    try:
        reward_recipe, starts = load_studio_recipes(
            args.reward_recipe, args.state_recipe, args.starts,
        )
        curriculum = load_curriculum(args.curriculum)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    if curriculum is not None and starts is None:
        starts = curriculum.build_starts()

    dist = init_distributed()
    torch.manual_seed(args.seed)

    modes = [int(m) for m in args.modes.split(",")]
    cfg = PPOConfig(batch_size=args.batch, minibatch_size=args.minibatch, shared_layers=args.shared_layers,
                    activation=args.activation, norm=args.norm, residual=args.residual,
                    attention_dim=args.attention_dim, attention_heads=args.attention_heads,
                    optimizer=args.optimizer, muon_lr=args.muon_lr, target_entropy=args.target_entropy,
                    mask_actions=args.mask_actions, play_ahead=args.play_ahead, fp8=args.fp8,
                    lr_end=args.lr_end, ent_coef_end=args.ent_end,
                    schedule_steps=args.schedule_steps, ema_decay=args.ema,
                    bc_anchor_path=args.bc_anchor, bc_kl_coef=args.bc_kl_coef,
                    auto_tuner=args.auto_tuner, kl_target=args.kl_target,
                    critic_type=args.critic_type, symlog_targets=args.symlog_targets,
                    use_popart=args.popart, critic_lr=args.critic_lr,
                    critic_epochs=args.critic_epochs, policy_loss=args.policy_loss,
                    adv_clip=args.adv_clip)

    def make_envs(n_sims):
        built = []
        for m in modes:
            base_obs = ExtObs() if args.ext_obs else None
            obs_builder = base_obs
            action_parser = None
            reward_fn = None
            if args.mode_obs:
                preset = make_mode_preset(
                    args.mode,
                    base_obs=base_obs,
                    max_team_size=max(3, m),
                    tick_skip=args.tick_skip,
                )
                obs_builder = preset.obs
                action_parser = preset.action_parser
                reward_fn = preset.reward
            if reward_recipe is not None:
                reward_fn = build_reward_from_recipe(reward_recipe)
            built.append(Env(
                args.meshes, n_sims, team_size=m, tick_skip=args.tick_skip,
                no_touch_seconds=args.no_touch,
                seed=args.seed + 1000 * m + 100_003 * dist.rank,
                starts=starts,
                obs_builder=obs_builder,
                action_parser=action_parser,
                reward_fn=reward_fn,
                latency=args.latency,
                mode=args.mode,
                arena_path=args.arena,
                match_length_s=args.match_length,
            ))
        return built

    if args.sims == "auto":
        report = (lambda n, sps: print(f"{n:6d} matches per mode: {sps:>9,.0f} steps/s", flush=True)) if dist.is_main else None
        sims = dist.broadcast_object(find_sims(make_envs, cfg, report=report))
        torch.manual_seed(args.seed)
    else:
        sims = int(args.sims)
    envs = make_envs(sims)
    if curriculum is not None:
        for e in envs:
            curriculum.apply_to_reward(e.reward_fn)
    pool = OpponentPool(args.old_opponents, seed=args.seed, pfsp=args.pfsp) if args.old_opponents > 0 else None
    ppo = PPO(envs, cfg, dist=dist, opponents=pool)
    if args.resume:
        ppo.load(args.resume)

    bridge = None
    bridge_dir = os.environ.get("ECLIPSE_LIVE_BRIDGE_DIR") or (args.out if args.live_bridge else None)
    t_bridge0 = time.monotonic()

    def _publish_live_frame(env, *, force: bool = False):
        if bridge is None:
            return
        if not force and not bridge.should_publish_frame():
            return
        st = env.sim.view()
        b_sc = int(st.blue_score[0].item()) if st.blue_score is not None else 0
        o_sc = int(st.orange_score[0].item()) if st.orange_score is not None else 0
        frame = state_to_arena_frame(
            st, mode=args.mode, score=(b_sc, o_sc),
            t=time.monotonic() - t_bridge0, arena_idx=0,
        )
        frame["step"] = int(ppo.total_steps)
        bridge.publish_frame(frame, force=force)

    if dist.is_main:
        log = TrainLog(args.out, ppo.iteration, args.tensorboard)
        if bridge_dir:
            bridge = LiveBridge(bridge_dir)
            bridge.set_status("running", mode=args.mode, steps=ppo.total_steps)
            bridge.emit_arena_from_state(envs[0].sim.view(), mode=args.mode, score=(0, 0), arena_idx=0, force=True)
            _publish_live_frame(envs[0], force=True)
            ppo._on_rollout_step = _publish_live_frame
        print(f"mode {args.mode}, team sizes {modes} with {sims} matches each, {dist.world_size} GPU(s) with "
              f"{sum(e.n_agents for e in envs)} agents each, horizon {ppo.horizon}, "
              f"params {sum(p.numel() for p in ppo.net.parameters()):,}")
    t_start = time.time()
    try:
        for it in range(args.iterations):
            if bridge is not None:
                tune = bridge.apply_tune(ppo=ppo, reward_fn=envs[0].reward_fn)
                if tune and isinstance(tune.get("reward_weights"), dict):
                    for extra_env in envs[1:]:
                        rf = extra_env.reward_fn
                        weights_obj = getattr(rf, "weights", None)
                        for k, v in tune["reward_weights"].items():
                            fv = float(v)
                            if isinstance(weights_obj, dict):
                                weights_obj[k] = fv
                            elif weights_obj is not None and hasattr(weights_obj, k):
                                setattr(weights_obj, k, fv)
                            elif hasattr(rf, k):
                                setattr(rf, k, fv)
                            elif hasattr(rf, f"w_{k}"):
                                setattr(rf, f"w_{k}", fv)
            info = ppo.train_iteration()
            if curriculum is not None:
                cur_state = curriculum.step(info)
                for e in envs:
                    curriculum.apply_to_reward(e.reward_fn, cur_state["reward_weights"])
                info["curriculum_stage"] = cur_state["stage_index"]
            if dist.is_main:
                log_info = dict(info)
                tuner_events = log_info.get("tuner_events") or getattr(ppo, "_last_tuner_events", None)
                if tuner_events:
                    log_info["tuner_events"] = tuner_events
                log.write(ppo.iteration, log_info)
                if bridge is not None:
                    bridge.emit_metrics(info["steps"], {
                        "iteration": ppo.iteration,
                        "lr": float(ppo.cfg.lr),
                        "ent_coef": float(ppo.cfg.ent_coef),
                        **log_info,
                    })
                    bridge.emit_arena_from_state(envs[0].sim.view(), mode=args.mode, score=(0, 0), arena_idx=0)
                    _publish_live_frame(envs[0])
                old = f"old {info['old_goals_for']}:{info['old_goals_against']}  " if pool else ""
                bckl = f"bckl {info['bc_kl']:.4f}  " if "bc_kl" in info else ""
                parts = " ".join(f"{k[13:]} {v:.0%}" for k, v in info.items() if k.startswith("reward_share/"))
                parts = f"[{parts}]  " if parts else ""
                print(f"it {ppo.iteration:6d}  steps {info['steps']:>12,}  sps {info['sps']:>9,.0f}  "
                      f"rew {info['reward']:+.4f}  goals {info['goals']:5d}  touches {info['touches']:7.0f}  "
                      f"ent {info['entropy']:.3f}  vloss {info['value_loss']:.3f}  clip {info['clip_frac']:.3f}  {bckl}{old}"
                      f"{parts}[collect {info['collect_s']:.2f}s update {info['update_s']:.2f}s]", flush=True)
            if ppo.iteration % args.save_every == 0:
                ppo.save(os.path.join(args.out, f"ckpt_{ppo.iteration}.pt"))
        ppo.save(os.path.join(args.out, "ckpt_final.pt"))
        if dist.is_main and bridge is not None:
            bridge.set_status("completed", steps=ppo.total_steps)
    finally:
        if dist.is_main:
            if bridge is not None:
                bridge.close()
            log.close()
            print(f"done in {time.time() - t_start:.0f}s")
        dist.close()


if __name__ == "__main__":
    main()
