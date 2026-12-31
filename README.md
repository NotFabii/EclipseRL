# EclipseRL

**A GPU-native Rocket League simulator and reinforcement learning framework — all six game modes, fused CUDA training kernels, and a live 3D web control panel, without ever leaving the GPU.**

![A 2v2 goal up close, then the camera rises above hundreds of matches running at the same time](docs/media/matches.webp)

*768 matches of 2v2, simulated in one batch on one RTX 4060 and shown in real time — driven by **Genesis**, a private
competitive agent trained on EclipseRL (not part of this repository). Rendered with [`examples/render.py`](examples/render.py),
which does the same with your own checkpoints.*

---

Self-play reinforcement learning takes billions of steps, and CPU physics is usually the bottleneck. EclipseRL keeps
physics, observations, rewards, policy inference, and PPO updates on CUDA so no training data bounces through the CPU.
One consumer GPU is enough for full multi-agent training — and the same script scales across multi-GPU machines and
clusters over NCCL.

- **All 6 Rocket League modes, Custom Maps & Match Clock on GPU:** `soccar`, `heatseeker`, `hoops`, `snowday`, `dropshot` (140 destructible hex tiles + ball charge), `rumble` (all 11 powerups), arbitrary `.cmf` + `arena.json` [custom/Workshop maps](docs/custom-maps.md), optional 5-minute match clock with 0-second keep-up & sudden-death overtime (`match_length_s`), and configurable physics `Mutators`.
- **Blazing fast (+ 3x faster CUDA builds):** **20.08M** arena ticks/s in 1v1 on an RTX 4060 (~167,000x real time), **1.59M** training agent steps/s end-to-end on one RTX 4060, up to **7.99M** steps/s on 2x RTX 5090, and **~3x faster** clean `nvcc` compile times in v3.1.
- **Fused v3 CUDA kernels:** deterministic zero-atomic kernels for `PPO` loss, action sampling, `RMSNorm`, **`FusedExtObs` (~9x faster)**, and 14-term **`ConfigurableReward` (>100x faster)**, plus optional **`FP8Linear`** on RTX 40/50 & Hopper/Blackwell.
- **Measured against the real game:** [306 Soccar scenes](docs/accuracy.md) plus a permanent **78-clip 120 Hz extra-mode accuracy regression suite** (`tests/test_extra_modes_accuracy.py`) covering Hoops (`0.41 uu` SSL median), Dropshot (`0.32 uu` SSL median), Snow Day, Heatseeker, and all 11 Rumble powerups — including 4-wheel flip resets and all six hitboxes.
- **Stats-Driven Learner, Automated Curriculum & Policy Distillation (v3.2):** KL-targeted `AutoTuner` + `GNSMonitor` (`signal_share_pct`, `grad_snr`, `B_crit`), `HLGaussCritic`, `PopArtValueNorm`, DreamerV3 `symlog` targets, `Dual-Clip` / `SPO` policy objectives, decoupled `critic_lr` / `critic_epochs`, automated stat-driven `CurriculumScheduler` (`--curriculum`), and GPU on-policy `PolicyDistiller` for architecture migration.
- **Offline Web Control Panel (`eclipse-ui`) with Live 3D Stream, Studio, Skill Radar & Custom CSS:** zero-dependency local dashboard with live KPIs, GNS Learner Health diagnostics, on-the-fly hyperparameter & reward tuning, live VRAM/parameter estimator, **Reward & State Setter Studio**, **Live Training 3D Stream** + Checkpoint Playback across all 6 modes & custom maps, **8-Axis Skill Radar & Checkpoint Diff**, **Theme Switcher & Live Custom CSS**, Bradley-Terry Elo league table, and 1-click RLBot v5 `.zip` export.
- **Mode-Specific RL, Replays, Behavioral Cloning, League & NumPy/ONNX RLBot v5 Export:** `ModeObs` / `make_mode_preset` + dedicated rewards for every extra mode (`examples/starter_bot.py --mode ...`), real Rocket League `.replay` import (`tools/import_replays.py`, `export_start_pool`, `export_bc_dataset`), supervised [`BehavioralCloning` + frozen `BCAnchor` KL regularization](docs/bc.md), multi-agent `LeagueManager` (Main / Main Exploiter / League Exploiter + PFSP), `SkillAnalyzer` & `HighlightDetector`, GPU `BatchedLookaheadSearch`, `EvalHarness`, and **zero-PyTorch [RLBot v5 export](docs/rlbot.md)** with both pure-NumPy (`backend="numpy"`) and optional **ONNX Runtime (`backend="onnx"`, `export_rlbot_onnx`)** backends.
- **1-Click Cloud Training & Battle-Tested:** prebuilt PyPI/Release wheels, [Google Colab notebook & RunPod/Vast.ai startup](docs/cloud-training.md), bit-identical physics runs on the same GPU/build, and 600+ automated tests.

**[Documentation](docs/README.md):** [Getting started](docs/getting-started.md) · [Starter bot](docs/starter-bot.md) · [Simulator](docs/simulator.md) ·
[Extra modes & mutators](docs/extra-modes.md) · [Custom maps & clock](docs/custom-maps.md) · [Behavioral cloning](docs/bc.md) ·
[Web Control Panel](docs/control-panel.md) · [Training](docs/training.md) · [Real-game accuracy](docs/accuracy.md) ·
[RLBot v5](docs/rlbot.md) · [Cloud training](docs/cloud-training.md) · [Multi-GPU & clusters](docs/multi-gpu.md)

---

## Quick start

You need an NVIDIA GPU (RTX 20 series or newer), Python 3.10+, and a CUDA build of [PyTorch](https://pytorch.org).
If you build from source instead of installing a release wheel, you also need CUDA Toolkit 12.x (12.8+ for RTX 50),
CMake 3.24+, and Visual Studio 2022 + Ninja (Windows) or gcc/clang (Linux).

**1. Dump the arena collision meshes.** Meshes are game assets and are not included in this repository. Dump them from
your own copy of Rocket League with [RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper)
(`soccar/mesh_*.cmf` is required; optional `hoops/` and `dropshot/` folders are loaded automatically when present, with
built-in procedural arena geometry as fallback).

**2. Install** from a prebuilt wheel in [Releases](https://github.com/NotFabii/EclipseRL/releases), or build from source:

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

**3. Launch the Web Control Panel** (zero extra packages, 100% offline):

```bash
eclipse-ui --meshes path/to/collision_meshes
# or: python -m eclipse_rl.ui --meshes path/to/collision_meshes
```

Open `http://127.0.0.1:8765` to configure runs, watch live 3D previews in all 6 modes, tune hyperparameters mid-run, or
export RLBot v5 bots with one click.

**4. Or train straight from the CLI** (minimal baseline or the [pre-tuned starter bot](docs/starter-bot.md)):

```bash
# Minimal baseline
python examples/train.py --meshes path/to/collision_meshes --sims 4096 --modes 1,2,3 --batch 393216 --minibatch 32768

# Pre-tuned multi-mode starter bot (fast / balanced / long presets)
python examples/starter_bot.py --meshes path/to/collision_meshes --preset balanced --modes 1,2,3
```

**5. Render a 3D clip** or [export to RLBot v5](docs/rlbot.md):

```bash
pip install pillow
python examples/render.py --meshes path/to/collision_meshes --ckpt runs/default/ckpt_100.pt --out wall.webp
```

<details>
<summary>More build options (multi-architecture, deterministic builds)</summary>

`-Fmad` / `-DESIM_FMAD=ON` enables fused multiply-add for slightly higher speed, though bit-identity is only guaranteed
within the same build. By default the library compiles natively for the GPU installed in your machine.

```powershell
.\build.ps1 -Arch "89;120"     # RTX 40 + RTX 50
.\build.ps1 -Arch all          # Turing to Blackwell
```
```bash
bash build.sh -DCMAKE_CUDA_ARCHITECTURES="75;86;89;90;100;120"
```

The compiled native library is written to `eclipse_rl/lib/`.
</details>

---

## Web Control Panel

EclipseRL v3 ships with a built-in, zero-dependency local web cockpit (`eclipse-ui` / `python -m eclipse_rl.ui`) powered
by Python's stdlib HTTP/SSE server and offline Canvas2D/3D rendering:

![EclipseRL v3.0 Web Control Panel showing live telemetry charts, KPI cards, and on-the-fly hyperparameter tuning](docs/media/control_panel.png)

- **Dashboard & Live Tuning:** real-time KPIs (`SPS`, rollout/update ms, critic EV, policy entropy, KL, GPU VRAM/temp), interactive charts, and **on-the-fly tuning** (`LiveBridge`) to adjust LR, entropy, and reward weights mid-run without restarting.
- **Launch & Config Builder:** visual selector for all 6 modes, team sizes, mutators, architectures (`MLP`, `Res-SwiGLU`, `Entity Attention`, `GRU`), `Muon`, and `FP8` — with a live **Parameter & VRAM Gauge** and copyable CLI command.
- **Reward & State Setter Studio:** clickable visual Creator for composing `ConfigurableReward` terms, mode rewards, and weighted `Starts` / `CustomScenarioSetter` mixtures; searchable built-in & user Pool with JSON import/export and Python codegen; **Live Reward Tester** across 8 canonical multi-tick scenarios with automatic 180-degree Blue/Orange symmetry & dominance/exploit warnings; and an interactive **3D State Sampler** (single or 10x cloud with bounds, wall-clip, and overlap checks) that exports directly to `--reward-recipe` / `--state-recipe` in the Launch tab.
- **Live 3D Arena Viewer:** smooth 60 FPS interactive 3D view (`Orbital`, `Ball Cam`, `Top-Down`, `Car Follow`) running on real GPU physics across all 6 modes, including Dropshot hex tile damage, Hoops rims & backboards, Snowday puck, Heatseeker homing trail, and Rumble powerup badges.
- **League & 1-Click RLBot Export:** Bradley-Terry Elo progression, checkpoint winrates, and 1-click download as a ready-to-play **RLBot v5 `.zip`**.
- **Benchmarks & Logs:** live streaming terminal console and built-in GPU benchmark runner.

See [Web Control Panel](docs/control-panel.md) for CLI options and `LiveBridge` integration.

---

## All 6 Game Modes & Mutators

Every Rocket League extra mode runs natively on the GPU inside the same CUDA simulator, with zero Soccar accuracy
regression:

| Mode | Key GPU Mechanics | Meshes |
|---|---|---|
| `soccar` | Standard 1v1 / 2v2 / 3v3 & asymmetric teams (`n_blue`), all 6 hitboxes, 4-wheel flip resets | `soccar/*.cmf` |
| `heatseeker` | Homing ball curve toward opponent goal, speed escalation on touches & backboards, `state.target_team` | `soccar/*.cmf` |
| `hoops` | Hoops court (`[-2966,2966] x [-3581,3581]`), raised rims & backboards, pop-up kickoff, downward hoop scoring | `hoops/*.cmf` or built-in |
| `snowday` | Flat cylinder puck (`r=118.37, h=66.5`), ice sliding friction, low bounce, upright torque stability | `soccar/*.cmf` |
| `dropshot` | Hexagonal arena + **140 GPU hex floor tiles** (`state.tiles`), ball charge `0/1/2` (`state.ball_charge`), floor-hole scoring | `dropshot/*.cmf` or built-in |
| `rumble` | All **11 powerups** (Spikes, Plunger, Haymaker, Boot, Magnet, Grapple, Disruptor, Freezer, Power Hitter, Swapper, Tornado), 10s timer, 9th `use_item` control channel | `soccar/*.cmf` |

```python
import torch
from eclipse_rl import Sim, Mutators

mutators = Mutators(gravity=-450.0, infinite_boost=True, demo_mode=1)  # low grav, infinite boost, demo on contact
ds = Sim("path/to/collision_meshes", n_sims=64, n_cars=2, mode="dropshot", mutators=mutators)
ds_state = ds.reset()
ds.step(torch.zeros(64, 2, 8, device="cuda"))
ds_tiles = ds.export().tiles                                           # [64, 140] uint8 tile damage (0/1/2)
del ds
```

See [Extra modes & mutators](docs/extra-modes.md) for all mutator fields, powerup IDs, and mode details.

---

## Use the simulator on its own

```python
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

For training there is `transition()`, which handles time limits and preserves the terminal state for rewards:

```python
goal, done = sim.transition(controls, max_ticks=36_000, no_touch_ticks=3_600)   # done: 0 running, 1 goal, 2 time limit
sim.final_view()                                     # state at the end of the step: use it for rewards
sim.view()                                           # state to act on next: finished matches have a new kickoff

path = sim.predict_ball(n_steps=60)                  # [n_sims, 61, 9]: ball flight if no car touches it
```

Cars `[0, n_blue)` are blue (defaults to `n_cars // 2`; pass `n_blue` for asymmetric teams like 1v2 or 2v3).
Supported hitboxes: `octane`, `dominus`, `plank`, `breakout`, `hybrid`, `merc`.

---

## Bring your own agent

`Env` turns the simulator into a GPU self-play environment. Swap any component with your own PyTorch code — or combine
the built-in v3 modules:

```python
from eclipse_rl import Env, PPO, PPOConfig

def my_reward(state, goal):                          # returns [n_sims, n_cars]
    return state.touched

env = Env("path/to/collision_meshes", n_sims=4096, team_size=2, reward_fn=my_reward)
ppo = PPO([env], PPOConfig(batch_size=131_072, minibatch_size=32_768))
info = ppo.train_iteration()
```

| Category | Built-in Components |
|---|---|
| **Observations** | `DefaultObs` (fused CUDA), `ExtObs` / **`FusedExtObs`** (~9x faster CUDA), `FrameStackObs`, **`ModeObs`** (all 6 modes) |
| **Actions** | `LookupTableAction` (90-entry), **`MultiDiscreteAction`** (21 logits -> 8 controls), **`ContinuousAction`**, **`RumbleAction`** (+ `use_item`), roof-safe `mask_actions` |
| **Rewards** | `DefaultReward` (fused CUDA), **`ConfigurableReward` + `RewardWeights`** (14 RL terms + `team_spirit` + `zero_sum` in 1 CUDA kernel), **`DropshotReward` / `HoopsReward` / `RumbleReward` / `HeatseekerReward` / `SnowdayReward`** + `make_mode_preset` |
| **Pretraining, Distillation & Replays** | **`ReplayDataset`** (`.npz`/`.jsonl`/dicts), **`.replay` Importer** (`export_start_pool`, `export_bc_dataset`), **`BehavioralCloning`**, frozen **`BCAnchor`**, GPU **`PolicyDistiller`** & `distill_kl_loss` |
| **Architectures & Value Heads** | MLP, **Residual SwiGLU**, fused CUDA **RMSNorm** / LayerNorm, **Entity Attention** (`L=8`), **`GRUActorCritic`**, **`HLGaussCritic`**, **`PopArtValueNorm`**, `symlog` targets, optional **`FP8Linear`** (`--fp8`) |
| **Optimizers, Learner & Curriculum** | AdamW, **`MuonWithAuxAdam`**, **`AutoTuner`** & **`GNSMonitor`** (`--auto-tuner`), **`Dual-Clip` / `SPO`**, decoupled `critic_lr`/`critic_epochs`, **`CurriculumScheduler`** (`--curriculum`), dual-stream `play_ahead`, `ema_decay` |
| **Starts, League & Analytics** | `Starts`, **`ReplayStartPool`**, **`OpponentPool`** (PFSP), **`LeagueManager`** (Main / Main Exploiter / League Exploiter), **`EvalHarness`** (Bradley-Terry Elo), **`SkillAnalyzer`**, **`HighlightDetector`**, **`compare_checkpoints`** |
| **Search & Deployment** | GPU **`BatchedLookaheadSearch`** (PUCT / Gumbel lookahead), zero-PyTorch **RLBot v5 export** (`export_rlbot` pure-NumPy & optional **ONNX Runtime** `backend="onnx"` / `export_rlbot_onnx`) |

The defaults in `examples/train.py` are intentionally a clean baseline to build on. If you want a pre-tuned
out-of-the-box training recipe with anti-plateau PBRS shaping, `Starts`, PFSP `OpponentPool`, cosine LR, and
`fast`/`balanced`/`long` presets, start with [`examples/starter_bot.py`](examples/starter_bot.py) — see
[Starter bot](docs/starter-bot.md) and [Training](docs/training.md).

---

## Several GPUs and clusters

Scale the exact same script across GPUs or multi-node clusters via PyTorch DDP + **NCCL** (direct GPU-to-GPU AllReduce).
On Windows use `python -m eclipse_rl.launch`:

```bash
# one machine with 4 GPUs
torchrun --standalone --nproc_per_node=4 examples/train.py --meshes path/to/collision_meshes --sims 4096 --modes 1,2,3 --batch 393216 --minibatch 32768

# two machines with 8 GPUs each: run on both, with --node_rank=0 on the first and --node_rank=1 on the second
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 --master_addr=<address of the first machine> --master_port=29500 examples/train.py ...

# the same on Windows
python -m eclipse_rl.launch --gpus 4 examples/train.py ...
```

Every GPU simulates its own matches; `--sims`, `--batch`, and `--minibatch` are per GPU. Details and troubleshooting:
[Several GPUs and clusters](docs/multi-gpu.md).

---

## Performance

Measure your own GPU with `python tools/benchmark.py --meshes path/to/collision_meshes`.

**Simulator** (RTX 4060, random controls, `tick_skip = 8`, FMA on). One arena tick is one 120 Hz physics tick of a whole match.
In v3.0, moving the slow-path contact solver from thread stacks to a global SM-sized workspace also cuts 3v3 VRAM by **~42%**
(`1,338 MB -> 772 MB` at 4,096 sims) and speeds up heavy-contact 3v3 steps by **+48%**.

| Mode | Arenas | Arena ticks/s | Agent steps/s | x real time |
|---|---:|---:|---:|---:|
| 1v1 | 8,192 | 15.64M | 3.91M | 130,336 |
| 2v2 | 8,192 | 9.04M | 4.52M | 75,329 |
| 3v3 | 8,192 | 6.35M | 4.76M | 52,903 |
| 1v1 | 16,384 | 20.08M | 5.02M | 167,331 |
| 2v2 | 16,384 | 10.55M | 5.27M | 87,881 |
| 3v3 | 16,384 | 7.02M | 5.27M | 58,507 |

**Compared with [RocketGPU](https://github.com/thecosmicskye/RocketGPU)** (CUDA), both on the same RTX 5060 Ti:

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

With `--shared-layers 2 --play-ahead` (overlapping rollout and update on two CUDA streams): **1,589k** steps/s in 1v1,
**1,499k** in 2v2, and **1,415k** in 3v3 on the same RTX 4060. With the full modern stack
(`--shared-layers 2 --activation swiglu --norm rmsnorm --residual --optimizer muon --mask-actions --play-ahead`, 702k params):
**541k** (1v1), **533k** (2v2), and **530k** (3v3).

**v3.0 Fused Kernels, FP8 & GPU Search** (RTX 4060, 16,384 agents):

| Kernel / Module | Reference (PyTorch / BF16) | EclipseRL v3.0 | Speedup / Latency |
|---|---:|---:|---:|
| `FusedExtObs` (FP32 / BF16) | 535–811 us | 59–92 us | **7.1x – 9.7x** (`0.00e+00` err) |
| `ConfigurableReward` (14 terms + `team_spirit` + `zero_sum`) | 6,372–7,816 us | 50–73 us | **101x – 156x** (`<6e-6` err) |
| `FP8Linear` (`16384 x 512 -> 512` .. `2048`, fwd) | 0.45 – 5.02 ms | 0.34 – 2.98 ms | **1.35x – 1.68x** |
| `BatchedLookaheadSearch` (`K=16, depth=4`, idle GPU) | — | **8.6 – 11.1 ms** | real-time lookahead |

**Compared with GoofPPO 1.2** (`--features cuda`, cuBLASLt + CUDA graphs + auto-tuned `play_ahead`).
Both measured on the exact same PC (RTX 4060, AMD Ryzen 5 5500, Windows 11), 1v1 training in agent steps per second:

| Cars | EclipseRL 2.2 | GoofPPO 1.2 (CPU physics) | GoofPPO 1.2 (EclipseRL physics*) | Speedup vs CPU / EclipseRL |
|---:|---:|---:|---:|---:|
| 2,048 | **424k** | 325k | 355k | **1.30x** / **1.19x** |
| 4,096 | **517k** | 354k | 461k | **1.46x** / **1.12x** |
| 8,192 | **568k** | 337k | 544k | **1.68x** / **1.04x** |
| 16,384 | **609k** | 323k | 530k | **1.89x** / **1.15x** |

<sub>* GoofPPO 1.2's optional `physics = "gpu"` mode embeds EclipseRL's CUDA simulator (`crates/sim`).</sub>

<details>
<summary>Benchmark conditions</summary>

- Same for both: shared 512 x 3, policy and critic 512 x 2 each, ReLU, no normalization, 131,072 steps per update, 2 epochs,
  minibatch 16,384, Adam (`weight_decay = 0`), learning rate 3e-4, `tick_skip = 8`, self-play, kickoffs only, 150 s time limit,
  `play_ahead` enabled. This network (1.7M parameters) is much larger than EclipseRL's default.
- GoofPPO 1.2 was built with `--features cuda` (CUDA 12.8, cuBLASLt, CUDA graphs) and measured with its own `bench` after
  auto-tuning to this PC, for both `run.physics = "cpu"` (RocketSim on 12 CPU threads) and `run.physics = "gpu"`.
- Not the same: observations (GoofPPO's bot has 272 inputs vs EclipseRL's 165) and rewards.
- This is about speed only, not about which agent learns more per step.

</details>

**Two GPUs** (2 x RTX 5090 in one machine, Linux, NCCL, 65,536 agents per GPU):

| Mode | 1 GPU | 2 GPUs | Speedup |
|---|---:|---:|---:|
| 1v1 | 4.37M steps/s | 7.99M steps/s | 1.83x |
| 2v2 | 4.23M steps/s | 7.63M steps/s | 1.80x |
| 3v3 | 4.03M steps/s | 7.29M steps/s | 1.81x |

---

## Real-game accuracy

EclipseRL is verified against **306 scenes recorded at 120 Hz in the real game**. The simulator receives only the first
tick and the recorded controls; everything after is its own prediction. Median distance to the real game after 1 second,
in Unreal units (a car is ~118 uu long):

| Scenes | EclipseRL | RocketSim 2.2.1 |
|---|---:|---:|
| Driving, jumps, flips, landing | **0.08** | 3.33 |
| Car and ball | **0.24** | 1.13 |
| Ball alone | **0.15** | 0.65 |
| Car on its roof | **0.87** | 21.01 |
| Cars hitting cars | **0.21** | 22.28 |
| Random controls | **0.30** | 15.55 |

[Accuracy](docs/accuracy.md) details the spread, what was measured in the game, and known differences. Run
`pytest tests/test_accuracy.py` to replay all 306 recordings on your own GPU.

**Extra modes (all 5 calibrated against real 120 Hz Rocket League & live 2v2 SSL matches):**

| Mode | Real-game 120 Hz validation | Median error @ 1s |
|---|---|---:|
| **Hoops** | 68 clean 1s clips from real 2v2 SSL matches (`Swishy`) | **0.67 uu** (`0.73 uu` on arena/rim bounces) |
| **Dropshot** | 64 clean 1s clips from real 2v2 SSL matches (`Droppy`) | **0.49 uu** (`0.34 uu` on arena/floor bounces) |
| **Snow Day** | Controlled 120 Hz puck slide & wall bounce | **2.88 uu** |
| **Heatseeker** | Controlled 120 Hz car-touch homing curve | **4.20 uu** (`6.90 uu` @ 2s) |
| **Rumble** | 149 clean 120 Hz clips across all 11 powerups (from 262 trials) | **29.81 uu** overall (Freezer `1.08 uu`, Swapper `3.19 uu`, Disruptor `13.53 uu`, Grapple `26.76 uu`, Haymaker `28.44 uu`, Power Hitter `29.40 uu`) |

EclipseRL began as a CUDA port of [RocketSim](https://github.com/ZealanL/RocketSim) and incorporates mechanics and
constants documented in RocketGPU (such as wheel-ball contacts for flip resets). All six hitboxes have their own
wheels, inertia, and steering curves, and an optional match clock with 0-second keep-up and sudden-death overtime can
be enabled per simulation via `match_length_s`.

---

## Proven at scale: Genesis

EclipseRL is the training simulator behind **Genesis**, a private competitive Rocket League agent that plays 1v1, 2v2,
and 3v3 with a single model. Trained entirely from random weights on EclipseRL, Genesis passed **83% average goal share
against Necto** and **34% against Nexto** by **2.6 billion steps**, and went on to reach **50% goal share against Nexto
within 10 billion steps**:

![Genesis early progression: share of goals against Necto and Nexto over the first 2.6 billion agent steps](docs/media/learning_curve.svg)

| Genesis goals scored at 2.6B steps | 1v1 | 2v2 | 3v3 |
|---|---:|---:|---:|
| against Necto | 73% | 86% | 91% |
| against Nexto | 36% | 36% | 31% |

*Genesis — including its weights, architecture, observations, rewards, and training setup — is private and not part of
this repository.*

---

## How it works

Each simulation step is one captured CUDA graph over a bit-packed structure-of-arrays state compact enough to stay
largely in L2 cache (16,384 arenas: 7.6 MB in 1v1, 18.6 MB in 3v3):

1. **Per car:** wheel raycasts and controls, one thread per car.
2. **Free flight:** one thread per match; ball flight and flat arena bounds are solved analytically without touching a mesh, while matches with complex contacts are compacted into a worklist.
3. **Cars against the arena:** one thread per nearby `(car, triangle)` pair only for matches on the worklist.
4. **Solver:** all remaining contacts and impulses solved in an SM-sized global workspace, again only for matches on the worklist.

State exports straight into GPU PyTorch tensors; rollouts and gradient updates are captured as CUDA graphs and replayed
with zero per-step CPU syncs.

```
eclipse_rl/    Python package: simulator bindings, env, PPO, Muon, FP8, search, Elo harness, RLBot v5 export
  ui/          Offline Web Control Panel (HTTP/SSE server, LiveBridge, dark SPA, 60 FPS 3D arena viewer)
sim/           CUDA physics core (all 6 modes + mutators), host arena loader, and fused C/CUDA kernels
examples/      train.py, starter_bot.py, render.py
tools/         benchmark.py, evaluate.py, export_rlbot.py, parity harness against RocketSim
tests/         450+ pytest tests (set ECLIPSE_MESHES to run GPU simulator & 120 Hz accuracy suites)
```

---

## Release history

### Version 3.2

- **Stats-Driven Auto-Tuner & Step-Efficiency Learner Upgrades (`eclipse_rl/learner_v32.py`):** opt-in KL-targeted `AutoTuner` (`--auto-tuner`, `--kl-target`) with explained-variance & plateau hooks, lightweight `GNSMonitor` (`signal_share_pct`, `grad_snr`, `b_crit`, `weight_norm`), `HLGaussCritic` (`--critic-type hl_gauss`), `PopArtValueNorm` (`--popart`), DreamerV3 `symlog` value targets (`--symlog-targets`), `Dual-Clip` & `SPO` policy objectives (`--policy-loss`), `--adv-clip`, decoupled `critic_lr` / `critic_epochs`, and asymmetric critic observations.
- **Automated Stat-Driven Curriculum Engine (`eclipse_rl/curriculum.py`):** `CurriculumStage`, hysteresis `StageCondition`, `CurriculumScheduler`, and `make_default_curriculum()` with smooth `linear`/`cosine` reward & state-setter weight blending, JSON serialization, checkpoint state persistence, and `--curriculum` CLI wiring in `examples/train.py`.
- **GPU On-Policy Policy Distillation & Architecture Migration (`eclipse_rl/distill.py`):** `DistillConfig`, `PolicyDistiller`, and `distill_kl_loss` for migrating policies across architectures (e.g. MLP -> Res-SwiGLU / Entity Attention / GRU) with teacher-student KL matching and optional value distillation.
- **Real `.replay` Importer (`eclipse_rl/replay_import.py`, `tools/import_replays.py`):** converts parsed Rocket League replays into GPU `ReplayStartPool` snapshots (`export_start_pool`) and `BehavioralCloning` datasets (`export_bc_dataset`) with automatic kickoff/highlight filtering and Blue/Orange symmetry augmentation.
- **Skill Radar, Highlight Detector & Checkpoint Diff (`eclipse_rl/analytics.py`):** `SkillAnalyzer` & `SkillRadarReport` (8-axis mechanical & tactical radar), `HighlightDetector` (aerials, saves, demos, power shots), and `compare_checkpoints` / `CheckpointDiff` (action agreement, policy KL, head-to-head goal share, and per-axis deltas).
- **AlphaStar-Style Multi-Agent League (`eclipse_rl/league.py`):** `LeagueManager`, `LeagueConfig`, `LeaguePlayer`, and `LeagueRole` (`MAIN`, `MAIN_EXPLOITER`, `LEAGUE_EXPLOITER`) with PFSP matchmaking, automatic exploiter resets, Elo tracking, and checkpoint persistence.
- **Optional ONNX Runtime RLBot v5 Export (`eclipse_rl/onnx_export.py`):** `export_rlbot(..., backend="onnx")` and `export_rlbot_onnx` (`pip install eclipse-rl[onnx]`) exporting feedforward & GRU policies to zero-PyTorch ONNX Runtime RLBot v5 bundles while keeping pure-NumPy (`backend="numpy"`) as the default.
- **v3.2 Control Panel Upgrades:** Theme Switcher (`Default`, `Midnight`, `High Contrast`, `Cyber Cyan`), Live Custom CSS Editor + `--custom-css` server file support (`?nocss=1` escape hatch), GNS Learner Health & Auto-Tuner event card, interactive 8-Axis Skill Radar & Checkpoint Diff (`POST /api/analytics/compare`), and a hidden RGB Gamer Mode easter egg.

### Version 3.1

- **Mode-Specific RL & Starter Presets (`eclipse_rl/modes_rl.py`):** team-symmetric, CUDA-graph-recordable `ModeObs`, dedicated rewards (`DropshotReward`, `HoopsReward`, `RumbleReward`, `HeatseekerReward`, `SnowdayReward`), `make_mode_preset()`, native 9-channel `RumbleAction` support in `Env.step()`, and `examples/starter_bot.py --mode <mode>` across all 6 modes.
- **Full Pure-NumPy RLBot v5 Export:** zero-PyTorch runtime inference for `GRUActorCritic` (with automatic hidden-state resets), `FrameStackObs`, `ModeObs`, `RumbleAction` (wiring `use_item` directly to RLBot `ControllerState`), `MultiDiscreteAction`, and `ContinuousAction` (`<1e-4` float parity vs PyTorch).
- **Custom & Non-Standard Maps + Match Clock & Overtime:** `mode="custom"` / `arena_path` loads arbitrary `.cmf` folders with optional `arena.json` (bounds, gravity, multi-box goals, spawns, boost pads), and optional `match_length_s` adds GPU regulation countdown, 0-second airborne keep-up, and sudden-death golden-goal overtime.
- **Behavioral Cloning & Frozen KL Anchor (`eclipse_rl/bc.py`):** `ReplayDataset` (`.npz`/`.jsonl`/dicts + raw control mapping + GPU preloading + symmetry hook), `BehavioralCloning` (AdamW/Muon, BF16/FP16 AMP, `PPO.load()`-compatible checkpoints), and `BCAnchor` / `bc_kl_loss` wired directly into `PPOConfig` (`bc_anchor_path`, `bc_kl_coef`) and `examples/train.py`.
- **Live 3D Training Stream, Reward & State Setter Studio, & v3.1 Control Panel:** throttled lock-safe `LiveBridge.publish_frame`, `/api/runs/{id}/live3d` SSE streaming, Live Training vs Checkpoint Playback switch in the 3D Arena Viewer, visual **Reward & State Setter Studio** (clickable Creator, searchable Pool with JSON share, Live Reward Tester with Blue/Orange symmetry & dominance checks, interactive 3D State Sampler, and `--reward-recipe` / `--state-recipe` CLI wiring in `examples/train.py`), and v3.1 Launch UI controls (`custom` arena, match clock, `--mode-obs`, `starter_bot.py` presets, BC anchor).
- **~3x Faster CUDA Builds, Cloud Training & Permanent Extra-Mode Accuracy Suite:** `__noinline__` CUDA kernel refactoring cuts clean `nvcc` compile time **3.19x** with zero runtime slowdown; adds 1-click [Google Colab notebook](notebooks/EclipseRL_Colab.ipynb), [RunPod/Vast.ai startup](deploy/runpod_start.sh), PyPI OIDC publish workflow, and a permanent 78-clip 120 Hz extra-mode regression suite (`tests/test_extra_modes_accuracy.py`).

### Version 3.0

- **v3.0.1 — Real 120 Hz Rumble Powerup Calibration:** calibrated all 11 Rumble powerups against 262 real 120 Hz Rocket League recordings (overall median error @ 1 s cut **9.1x** from `272.6 uu` to **`29.81 uu`** across 149 clean clips): exact `8500–8600 uu/s` spring/rope travel delays (`Haymaker`, `Boot`, `Plunger`, `Grapple`), exact `0.75 s` `Swapper` wind-up (`3.19 uu`), `0.50 s` zero-gravity `Freezer` deceleration ramp + `3.50 s` hold (`1.08 uu`), `Plunger` away-speed cancellation + `2400 uu/s²` pull for `1.30 s`, `1.65x` `Power Hitter` total hit impulse, `R=400 / H=650 uu` `Tornado` vortex cylinder, `1850 uu/s²` `Magnetizer` ramp, and exact contact-attach `Spikes` (`4.5 s` carry after attach).
- **All 5 Extra Modes + Mutators on GPU (calibrated against real 120 Hz Rocket League):** `heatseeker` (`4.20 uu` homing @ 1s), `hoops` (`0.67 uu` median on SSL 2v2 matches), `snowday` (`2.88 uu` puck slide @ 1s), `dropshot` (`0.49 uu` median on SSL 2v2 matches, 140 GPU hex floor tiles + ball charge), and `rumble` (all 11 powerups + 9th `use_item` control channel), plus `Mutators`, automatic real `.cmf` loading for `soccar`/`hoops`/`dropshot` with procedural fallback, and a global contact-solver workspace (**-42% 3v3 VRAM**, **+48%** heavy-contact 3v3 speed, zero Soccar accuracy regression).
- **Pre-tuned Starter Bot (`examples/starter_bot.py`):** drop-in multi-mode PPO recipe (`fast`, `balanced`, `long` presets) with CUDA-graph-compatible anti-plateau PBRS `StarterReward`, `Starts`, PFSP `OpponentPool`, cosine LR, and 1-command RLBot v5 export — see [Starter bot](docs/starter-bot.md).
- **Fused v3 CUDA kernels:** deterministic zero-atomic `FusedExtObs` (**~9x** faster than PyTorch) and 14-term `ConfigurableReward` + `RewardWeights` (**>100x** faster than PyTorch, FP32 & BF16, CPU fallback).
- **Web Control Panel (`eclipse-ui`):** zero-dependency offline browser dashboard with live KPIs & charts, visual launch & VRAM estimator, on-the-fly `LiveBridge` tuning, 60 FPS 3D arena viewer across all 6 modes, Bradley-Terry Elo league table, and 1-click RLBot v5 `.zip` export.
- **ML & Search modules:** `MultiDiscreteAction`, `ContinuousAction`, `RumbleAction`, `FP8Linear` / `convert_to_fp8` (`--fp8`), `ReplayStartPool`, `FrameStackObs`, `GRUActorCritic`, GPU `BatchedLookaheadSearch`, and automated `EvalHarness`.

### Version 2.2

- **Fused CUDA training kernels:** single-pass deterministic kernels for discrete PPO loss + backward (`esim_ppo_loss`), warp-scan action sampling (`esim_sample_logits`), `DefaultObs`, `DefaultReward`, and `RMSNorm` (`esim_rmsnorm_fwd`/`bwd`), plus L2 micro-batching and cuBLASLt inference fusion (**+19–23%** baseline speed, **>2x** faster `Res-SwiGLU + RMSNorm + Muon`).
- **Dual-stream GPU `play_ahead`:** overlaps rollout and PPO update on two CUDA streams (up to **1.59M SPS** on RTX 4060).
- **Modern architectures & optimizers:** `MuonWithAuxAdam`, Residual SwiGLU, `RMSNorm`/`LayerNorm`, `EntityAttentionEncoder` (`L=8`), adaptive `target_entropy`, roof-safe `mask_actions`, PFSP `OpponentPool`, `ema_decay`, `ExtObs`, asymmetric teams (`n_blue`), fixed action `latency`, and full pure-NumPy RLBot v5 export.

<details>
<summary>Version 2.0 – 2.1 (formerly Bathysphere)</summary>

- Multi-GPU and multi-node cluster training via `torchrun` / `eclipse_rl.launch`.
- Start situations (`air`, `wall`, `save`, `shot`, `dribble`, `random`), RLBot v5 export, CSV/TensorBoard logs, `--sims auto`, opponent Elo evaluation, and `examples/render.py`.
- Full CUDA-graph rollout & update capture, bit-reproducible physics, `Sim.transition()`, `Sim.predict_ball()`, optional `bootstrap_time_limit`, and 306 real-game 120 Hz accuracy recordings.
- Up to v2.0.0 the project was called Bathysphere ([migration notes](docs/getting-started.md#coming-from-bathysphere)).

</details>

---

## Cheating & Online Matchmaking

EclipseRL is built for reinforcement learning research, offline custom matches, and the [RLBot](https://rlbot.org)
community. Unfortunately, machine learning bots are sometimes abused to cheat in online or ranked Rocket League
matches.

As the creator of EclipseRL, I (`NotFabii`) am **strongly against cheating and online botting** in Rocket League.
EclipseRL is strictly intended for offline RLBot play and research, and I will not support anyone suspected of using it
for online cheating or malicious activity. Commercial use (including selling or monetizing bots trained with EclipseRL)
is also prohibited under the [PolyForm Noncommercial License 1.0.0](LICENSE).

---

## License & Attribution

**PolyForm Noncommercial License 1.0.0 (`PolyForm-Noncommercial-1.0.0`)** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- **Permitted:** personal, hobby, community, academic, and noncommercial research use (including noncommercial open-source bots and projects).
- **Not permitted without a separate commercial license:** any commercial use of EclipseRL — including monetizing, selling, or offering paid bots, services, or products trained with or derived from EclipseRL.
- **Required attribution:** any redistribution or derivative work incorporating EclipseRL code (such as the CUDA physics simulator, extra-mode physics, fused CUDA kernels, or 120 Hz recording datasets) must retain the `Required Notice:` lines in [NOTICE](NOTICE) and prominently credit **EclipseRL (`NotFabii`)** in its primary README, stating which components were derived from EclipseRL — see [NOTICE](NOTICE) and [CITATION.cff](CITATION.cff).
- **Transparent provenance metadata:** checkpoints saved by `PPO` / `BehavioralCloning` and exported RLBot v5 folders (`agent.json`, `policy.npz`, `bot.toml`) include plain, documented `EclipseRL` provenance metadata (`eclipse_rl/provenance.py`).
- **License history:** releases up to v2.2.1 remain under Apache-2.0; v3.0.0–v3.0.1 remain under GPL-3.0-only; v3.1.0+ is under PolyForm-Noncommercial-1.0.0.

Parts of `sim/core` reproduce [RocketSim](https://github.com/ZealanL/RocketSim) and
[RocketGPU](https://github.com/thecosmicskye/RocketGPU) behaviour (MIT) and contain altered ports of
[Bullet](https://github.com/bulletphysics/bullet3) routines (zlib); see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Thanks also to [RLGym](https://github.com/lucas-emery/rocket-league-gym) and GoofPPO by Animentors (which inspired
several v2.2 learner options and config names such as `play_ahead`). Not affiliated with Psyonix or Epic Games.
