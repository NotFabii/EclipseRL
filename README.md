# EclipseRL

**A Rocket League simulator that runs entirely on the GPU, with a PPO learner that never leaves it.**

![A 2v2 goal up close, then the camera rises above hundreds of matches running at the same time](docs/media/matches.webp)

*768 matches of 2v2, simulated in one batch on one RTX 4060 and shown in real time. The cars are driven by a private agent
that is not part of this repository. Drawn with [`examples/render.py`](examples/render.py), which does the same with your own
checkpoints.*

Self-play reinforcement learning needs billions of steps, and physics on the CPU is usually the bottleneck. EclipseRL
puts physics, observations, rewards, policy and PPO on one CUDA stream, so no training data passes through the CPU.
One consumer GPU is enough for real multi-agent experiments.

- **Fast:** 20 million arena ticks per second in 1v1 on an RTX 4060, about 167,000 times real time.
  On an RTX 5060 Ti it runs 1.9x to 3.4x as fast as RocketGPU.
- **Trains quickly:** up to 1.28 million agent steps per second end to end on an RTX 4060 (**1.59M** with shared layers and `play_ahead`), updates included.
- **Accurate:** [measured against recordings of the real game](docs/accuracy.md), typically less than 1 uu off after a second.
  Includes 4-wheel flip resets and all six hitboxes.
- **Reproducible:** the same start and the same controls give bit-identical matches in every run on the same GPU and build.
- **Scales out:** one GPU, several GPUs or a cluster with the same script. Two RTX 5090 train at up to 8 million steps per second.
- **Hackable:** observations, actions, rewards and start situations are plain PyTorch on batched tensors. Swap any of them.
- **Into the game:** export a trained agent as a bot for [RLBot v5](docs/rlbot.md).

Up to version 2.0.0 the project was called Bathysphere. [Switching](docs/getting-started.md#coming-from-bathysphere) takes a few replacements.

**[Documentation](docs/README.md):** [getting started](docs/getting-started.md), [simulator](docs/simulator.md),
[extra modes](docs/extra-modes.md), [control panel](docs/control-panel.md), [training](docs/training.md), [in the real game](docs/rlbot.md), [several GPUs](docs/multi-gpu.md)

## Quick start

You need an NVIDIA GPU (RTX 20 series or newer), Python 3.10+, a CUDA build of [PyTorch](https://pytorch.org), the
CUDA Toolkit 12.x (12.8+ for RTX 50) and CMake 3.24+. On Windows also Visual Studio 2022 (C++ workload) and Ninja, on
Linux gcc or clang.

**1. Get the arena collision meshes.** They are game data and not included. Dump them from your own copy of the game with
[RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper); you need `collision_meshes/soccar/mesh_*.cmf`.

**2. Build and install.** If there is a wheel for your system in the [releases](https://github.com/NotFabii/EclipseRL/releases),
install that with `pip` instead: it needs no CUDA Toolkit and no build tools.

```powershell
# Windows
git clone https://github.com/NotFabii/EclipseRL
cd EclipseRL
.\build.ps1 -Fmad
pip install -e .
```
```bash
# Linux
git clone https://github.com/NotFabii/EclipseRL
cd EclipseRL
bash build.sh -DESIM_FMAD=ON
pip install -e .
```

**3. Train an agent** by self-play in 1v1, 2v2 and 3v3 at once

```bash
python examples/train.py --meshes path/to/collision_meshes --sims 4096 --modes 1,2,3 --batch 393216 --minibatch 32768
```

**4. Watch it**, or [play against it](docs/rlbot.md)

```bash
pip install pillow
python examples/render.py --meshes path/to/collision_meshes --ckpt runs/default/ckpt_100.pt --out wall.webp
```

Coming from version 1? Build the library again, see [Changes in version 2](#changes-in-version-2).

<details>
<summary>More build options</summary>

`-Fmad` / `-DESIM_FMAD=ON` allows fused multiply-add. It is faster, but results are then no longer bit-identical between
builds. By default the library is built only for the GPU in your machine.

```powershell
.\build.ps1 -Arch "89;120"     # RTX 40 + RTX 50
.\build.ps1 -Arch all          # Turing to Blackwell
```
```bash
bash build.sh -DCMAKE_CUDA_ARCHITECTURES="75;86;89;90;100;120"
```

The library is written to `eclipse_rl/lib/`.
</details>

## Use the simulator on its own

```python
import torch
from eclipse_rl import Sim

sim = Sim("path/to/collision_meshes", n_sims=4096, n_cars=2, tick_skip=8, body="octane")
state = sim.reset()                                  # random kickoffs

controls = torch.zeros(4096, 2, 8, device="cuda")    # throttle steer pitch yaw roll jump boost handbrake
controls[..., 0] = 1
goal = sim.step(controls)                            # [n_sims]: 0 none, 1 blue scored, 2 orange scored

state = sim.export()                                 # views into one GPU tensor, in Unreal units
state.ball_pos, state.car_pos, state.boost, state.touched, state.pads

custom = sim.state.clone()
custom[:, 2] = 500.0                                 # ball height
sim.set_state(custom)                                # write any state, optionally with mask=...
```

For training there is `transition()`. It also ends episodes on time limits and keeps the state in which they ended:

```python
goal, done = sim.transition(controls, max_ticks=36_000, no_touch_ticks=3_600)   # done: 0 running, 1 goal, 2 time limit
sim.final_view()                                     # state at the end of the step: use it for rewards
sim.view()                                           # state to act on next: finished matches have a new kickoff

path = sim.predict_ball(n_steps=60)                  # [n_sims, 61, 9]: ball flight if no car touches it
```

With `step()`, a match with a goal starts its next kickoff inside the same step. Cars `[0, n_cars/2)` are blue. Hitboxes: `octane`,
`dominus`, `plank`, `breakout`, `hybrid`, `merc`.

## Bring your own agent

`Env` turns the simulator into a self-play environment. Pass your own parts to replace the defaults:

```python
from eclipse_rl import Env, PPO, PPOConfig

def my_reward(state, goal):                          # returns [n_sims, n_cars]
    return state.touched

env = Env("path/to/collision_meshes", n_sims=4096, team_size=2, reward_fn=my_reward)
ppo = PPO([env], PPOConfig(batch_size=131_072, minibatch_size=32_768))
info = ppo.train_iteration()
```

| Part | Default |
|---|---|
| `obs_builder` | `DefaultObs`: ball, previous action, pads, self, teammates, opponents; mirrored for orange, padded to 3v3 |
| `action_parser` | `LookupTableAction`: the common 90-entry discrete action table |
| `reward_fn` | `DefaultReward`: goal, touch, speed toward the ball, ball speed toward the goal |
| Learner | PPO with separate 3 x 256 MLPs for policy and critic, GAE, return normalisation, BF16 autocast |

The defaults are a plain baseline to build on, not a tuned bot.

`Env(..., starts=Starts(air=0.2, shot=0.1))` lets some of the matches start with a ball in the air or a shot on goal
instead of a kickoff, so that rare situations get trained too. [More about that](docs/training.md#start-situations).

`Env(..., no_touch_seconds=30)` also ends matches in which nobody touches the ball. By default a time
limit counts as the end of the game, like a goal. `PPOConfig(bootstrap_time_limit=True)` counts the value of the final
state instead, because the game would have gone on. That is the unbiased way, but with a 20 second limit the first 16
million steps learned more slowly in our test. It also calls the `obs_builder` with a few selected matches, so that must
not depend on the number of matches then.

## Several GPUs and clusters

Start the same script with `torchrun`, one process per GPU. `torchrun` does not work on Windows; use
`python -m eclipse_rl.launch` there:

```bash
# one machine with 4 GPUs
torchrun --standalone --nproc_per_node=4 examples/train.py --meshes path/to/collision_meshes --sims 4096 --modes 1,2,3 --batch 393216 --minibatch 32768

# two machines with 8 GPUs each: run on both, with --node_rank=0 on the first and --node_rank=1 on the second
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 --master_addr=<address of the first machine> --master_port=29500 examples/train.py ...

# the same on Windows
python -m eclipse_rl.launch --gpus 4 examples/train.py ...
```

Every GPU simulates its own matches; only gradients and a few statistics travel between them. `--sims`, `--batch` and
`--minibatch` are per GPU. Own scripts, sizes and troubleshooting: [Several GPUs and clusters](docs/multi-gpu.md).

## Performance

Measure your own GPU with `python tools/benchmark.py --meshes path/to/collision_meshes`.

**Simulator** (RTX 4060, random controls, `tick_skip = 8`, FMA on). One arena tick is one 120 Hz physics tick of a whole match.

| Mode | Arenas | Arena ticks/s | Agent steps/s | x real time |
|---|---:|---:|---:|---:|
| 1v1 | 8,192 | 15.64M | 3.91M | 130,336 |
| 2v2 | 8,192 | 9.04M | 4.52M | 75,329 |
| 3v3 | 8,192 | 6.35M | 4.76M | 52,903 |
| 1v1 | 16,384 | 20.08M | 5.02M | 167,331 |
| 2v2 | 16,384 | 10.55M | 5.27M | 87,881 |
| 3v3 | 16,384 | 7.02M | 5.27M | 58,507 |

**Compared with [RocketGPU](https://github.com/thecosmicskye/RocketGPU)** (CUDA), both on the same RTX 5060 Ti, measured with version 1:

| Mode, arenas | EclipseRL | RocketGPU | Speedup |
|---|---:|---:|---:|
| 1v1, 8,192 | 16.39M ticks/s | 8.56M ticks/s | **1.9x** |
| 2v2, 8,192 | 10.54M ticks/s | 4.44M ticks/s | **2.4x** |
| 3v3, 8,192 | 8.04M ticks/s | 2.86M ticks/s | **2.8x** |
| 1v1, 16,384 | 23.64M ticks/s | 6.91M ticks/s | **3.4x** |
| 2v2, 16,384 | 13.70M ticks/s | 4.11M ticks/s | **3.3x** |

At 16,384 arenas in 3v3, RocketGPU spilled over the card's 8 GB, so that case is left out.

**Training end to end** (RTX 4060, baseline `3 x 256` separate policy/critic MLPs, 8 steps per agent and iteration, 3 epochs, minibatch 32,768):

| Mode | Agents | Training agent steps/s | Rollout | PPO update |
|---|---:|---:|---:|---:|
| 1v1 | 16,384 | 1,284k | 40.4 ms | 61.7 ms |
| 2v2 | 16,384 | 1,213k | 43.0 ms | 65.0 ms |
| 3v3 | 16,380 | 1,121k | 46.9 ms | 70.0 ms |

With `--shared-layers 2 --play-ahead` (overlapping rollout and update on two CUDA streams): **1,589k** steps/s in 1v1, **1,499k** in 2v2, and **1,415k** in 3v3 on the same RTX 4060. With the full modern stack (`--shared-layers 2 --activation swiglu --norm rmsnorm --residual --optimizer muon --mask-actions --play-ahead`, 702k params): **541k** (1v1), **533k** (2v2), and **530k** (3v3).

**Compared with [GoofPPO](https://github.com/Animentors/GoofPPO) 1.2** (`--features cuda`, cuBLASLt + CUDA graphs + auto-tuned `play_ahead`). Both measured on the exact same PC
(RTX 4060, AMD Ryzen 5 5500, Windows 11), 1v1 training in agent steps per second:

| Cars | EclipseRL 2.2 | GoofPPO 1.2 (CPU physics) | GoofPPO 1.2 (EclipseRL physics*) | Speedup vs CPU / EclipseRL |
|---:|---:|---:|---:|---:|
| 2,048 | **424k** | 325k | 355k | **1.30x** / **1.19x** |
| 4,096 | **517k** | 354k | 461k | **1.46x** / **1.12x** |
| 8,192 | **568k** | 337k | 544k | **1.68x** / **1.04x** |
| 16,384 | **609k** | 323k | 530k | **1.89x** / **1.15x** |

<sub>* GoofPPO 1.2's optional `physics = "gpu"` mode embeds EclipseRL's CUDA simulator (`crates/sim`).</sub>

<details>
<summary>Conditions</summary>

- Same for both: shared 512 x 3, policy and critic 512 x 2 each, ReLU, no normalization, 131,072 steps per update, 2 epochs,
  minibatch 16,384, Adam (`weight_decay = 0`), learning rate 3e-4, `tick_skip = 8`, self-play, kickoffs only, 150 s time limit,
  `play_ahead` enabled. This network (1.7M parameters) is much larger than EclipseRL's default.
- GoofPPO 1.2 was built with `--features cuda` (CUDA 12.8, cuBLASLt, CUDA graphs) and measured with its own `bench` after
  auto-tuning to this PC, for both `run.physics = "cpu"` (RocketSim on 12 CPU threads) and `run.physics = "gpu"`.
- Not the same: observations (GoofPPO's bot has 272 inputs vs EclipseRL's 165) and rewards.
- This is about speed only, not about which agent learns more per step.

</details>

**Two GPUs** (2 x RTX 5090 in one machine, Linux, NCCL, 65,536 agents per GPU, otherwise the same settings, measured before the
last speedup of the physics):

| Mode | 1 GPU | 2 GPUs | Speedup |
|---|---:|---:|---:|
| 1v1 | 4.37M steps/s | 7.99M steps/s | 1.83x |
| 2v2 | 4.23M steps/s | 7.63M steps/s | 1.80x |
| 3v3 | 4.03M steps/s | 7.29M steps/s | 1.81x |

## Accuracy

EclipseRL is measured against recordings of the real game: 306 scenes at 120 Hz. The simulator gets the first tick and the
controls, the rest is its own prediction. Distance to the game after 1 second, median over the scenes, in Unreal units (a car
is about 118 uu long):

| Scenes | EclipseRL | RocketSim 2.2.1 |
|---|---:|---:|
| Driving, jumps, flips, landing | 0.08 | 3.33 |
| Car and ball | 0.24 | 1.13 |
| Ball alone | 0.15 | 0.65 |
| Car on its roof | 0.87 | 21.01 |
| Cars hitting cars | 0.21 | 22.28 |
| Random controls | 0.30 | 15.55 |

Contacts multiply small differences, so single scenes drift further apart, most of all when cars collide. The physics rules
were found with the same recordings. [Accuracy](docs/accuracy.md) has the spread, what was learned about the game and the known
differences. `tests/test_accuracy.py` replays the recordings on your GPU.

EclipseRL started as a CUDA port of [RocketSim](https://github.com/ZealanL/RocketSim) and took over mechanics and constants
documented in RocketGPU, such as wheel contacts with the ball, which make flip resets work. All six hitboxes have their own
wheels, inertia and steering curves.

**Not included:** match clock and overtime.

## Used for training at scale

EclipseRL is the training simulator of a private competitive agent that plays 1v1, 2v2 and 3v3 with one network. Trained
entirely from random weights in EclipseRL, it reached **83% average goal share against Necto** and **34% against Nexto**
within just **2.6 billion agent steps** (run still ongoing):

![Share of goals against Necto and Nexto over 2.6 billion agent steps](docs/media/learning_curve.svg)

| Goals scored at 2.6B steps | 1v1 | 2v2 | 3v3 |
|---|---:|---:|---:|
| against Necto | 73% | 86% | 91% |
| against Nexto | 36% | 36% | 31% |

The agent, its rewards, and its training setup are not part of this repository.

## How it works

Each step is one captured CUDA graph over a bit-packed structure-of-arrays state, small enough to
stay largely in the L2 cache (16,384 arenas: 7.6 MB in 1v1, 18.6 MB in 3v3).

1. **Per car:** wheel raycasts and controls, one thread per car.
2. **Free flight:** one thread per match. Ball flight and the flat parts of the arena are solved in closed form, without
   touching a mesh. Matches with difficult contacts are collected in a compact list.
3. **Cars against the arena:** one thread for every pair of a car and a triangle it is close to, only for matches on that
   list. One car in a corner with a hundred triangles does not hold up all the others.
4. **Solver:** all other contacts and the forces between them, again only for the matches on the list.

A separate kernel then exports the state straight into a PyTorch tensor. The learner has preallocated rollout buffers and
reads statistics back to the CPU only a few times per iteration, never per step. Rollout steps and gradient steps are
recorded as CUDA graphs too and replayed, so the GPU does not wait for Python.

```
eclipse_rl/    Python package: simulator binding, environment, PPO, multi-GPU
sim/           CUDA physics core and C interface
examples/      train.py, render.py
tools/         benchmark.py, evaluate.py (Elo of checkpoints), export_rlbot.py, parity harness against RocketSim
tests/         pytest; set ECLIPSE_MESHES to the mesh folder to include the simulator tests
```

## Changes in version 3

### Version 3.0

- **All 5 Extra Modes + Physics Mutators on GPU:** native GPU simulation for `heatseeker`, `hoops`, `snowday`, `dropshot` (140 hex floor tiles + ball charge), and `rumble` (all 11 powerups + 9th `use_item` control channel), plus customizable `Mutators` (gravity, ball size/restitution/max speed, boost strength/recharge/infinite boost, demo mode, car max speed) with zero Soccar accuracy regression and a global contact-solver workspace that cuts 3v3 VRAM by ~42%. See [Extra modes & mutators](docs/extra-modes.md).
- **Fused v3 CUDA kernels:** single-pass deterministic `FusedExtObs` (up to ~9x faster than PyTorch) and 14-term `ConfigurableReward` + `RewardWeights` with `team_spirit` and `zero_sum` (over 100x faster than PyTorch on RTX 4060, zero atomics, FP32 & BF16, CPU fallback).
- **Web Control Panel (`eclipse-ui`):** zero-dependency offline browser dashboard with live KPIs & Canvas2D charts, visual launch & VRAM estimator, live mid-run tuning (`LiveBridge`), interactive 60 FPS 3D arena viewer across all 6 modes, Bradley-Terry Elo league table, and 1-click RLBot v5 `.zip` export. See [Web Control Panel](docs/control-panel.md).
- **v3 ML & Search building blocks:** `MultiDiscreteAction`, `ContinuousAction`, `RumbleAction`, `FP8Linear` / `convert_to_fp8` (`torch._scaled_mm` on SM >= 89, `--fp8`), `ReplayStartPool`, `FrameStackObs`, `GRUActorCritic`, GPU `BatchedLookaheadSearch`, and automated `EvalHarness` (`compute_bradley_terry_elo`).

## Changes in version 2

### Version 2.2

- **Fused CUDA training kernels:** single-pass deterministic CUDA kernels for discrete PPO loss + analytical backward (`esim_ppo_loss`), warp-scan action sampling (`esim_sample_logits`), `DefaultObs`, `DefaultReward`, and `RMSNorm` forward/backward (`esim_rmsnorm_fwd`/`bwd`), plus L2-cache micro-batching (`16,384`) and cuBLASLt inference fusion — **+19–23% faster** baseline training and **>2x faster** `Res-SwiGLU + RMSNorm + Muon` with bit-identical results.
- **Dual-stream GPU `play_ahead`:** optionally overlaps the next rollout with the current PPO update on two CUDA streams (`play_ahead=True`, up to **1.59M SPS** on an RTX 4060 with `shared_layers=2`).
- **Muon optimizer & modern architectures:** `optimizer="muon"` (Newton-Schulz orthogonalized momentum for 2D hidden matrices + fused AdamW for 1D/heads), **Residual SwiGLU** (`activation="swiglu", residual=True`), `RMSNorm` / `LayerNorm`, `SiLU` / `GELU`, and permutation-invariant **Entity Attention** (`attention_dim`) over the ball, cars, and all 34 boost pads.
- **Training extras:** adaptive `target_entropy`, roof-safe `mask_actions`, **PFSP** league sampling (`OpponentPool(..., pfsp=...)`), **EMA** (`ema_decay`), cosine LR & linear entropy schedules, **`ExtObs`**, asymmetric teams (`n_blue`), and fixed action **`latency`** training.
- **Full RLBot v5 export:** all new architectures (including Residual SwiGLU, Entity Attention, Action Masking, `ExtObs`, and EMA weights) export to standalone pure-NumPy RLBot v5 bots.

### Version 2.0 – 2.1

- Training on several GPUs and clusters.
- Start situations: aerials, wall plays, saves, dribbles, random ones or your own.
- Export to RLBot v5, to play in the real game.
- Training log as a CSV file or for TensorBoard, with the share of every part of the reward. `--sims auto` finds the fastest
  number of matches.
- Older versions of the agent as opponents, and Elo ratings for checkpoints.
- Faster training, most of all with small minibatches: complete rollout and gradient steps run as recorded CUDA graphs. The
  results are bit-identical to running them one by one.
- Faster physics, most of all with cars close to walls and corners: contacts with the arena are searched in stages of their own.
- Reproducible physics. In version 1, cars very close to each other could be processed in a different order in each run.
- `Sim.transition()`: step, episode end, reset and export in one CUDA graph, with the final state of every episode.
- `Sim.predict_ball()` and a time limit without ball touches.
- Rewards now see the state in which a goal was scored. Version 1 showed them the next kickoff.
- Optional: `bootstrap_time_limit`, so that a time limit does not count as the end of the game.
- `examples/render.py` draws your checkpoints in 3D.
- The library has to be built again. Checkpoints from version 1 still load. `Sim.step()` is unchanged; `Env.steps` and
  `Env.max_steps` are gone, the simulator counts now.

## License & Attribution

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). If you build on EclipseRL's CUDA simulator, real-game
physics findings, or 120 Hz recording datasets, please credit EclipseRL (`NotFabii`) — see [CITATION.cff](CITATION.cff).
Parts of `sim/core` reproduce RocketSim and RocketGPU behaviour (MIT) and contain altered ports of Bullet routines
(zlib); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Not affiliated with Psyonix or Epic Games.
