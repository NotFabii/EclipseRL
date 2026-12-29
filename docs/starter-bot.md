# Starter bot

[`examples/train.py`](../examples/train.py) is a bare baseline. [`examples/starter_bot.py`](../examples/starter_bot.py)
is a pre-tuned standard-PPO bot that trains one network across 1v1, 2v2 and 3v3, keeps improving past early ballchasing
plateaus, and exports straight to [RLBot v5](rlbot.md) with zero extra setup.

## Quick start

```bash
python examples/starter_bot.py --meshes path/to/collision_meshes
```

By default this runs the `balanced` preset across 1v1, 2v2 and 3v3, picks the fastest `--sims` count for your GPU
automatically, writes checkpoints and `log.csv` to `runs/starter/`, and logs the exact share of each reward term every
iteration.

Set a step budget, choose modes, or resume a run:

```bash
# Train for 300M agent steps on 1v1 + 2v2 with TensorBoard charts
python examples/starter_bot.py --meshes path/to/collision_meshes --modes 1,2 --steps 300M --tensorboard

# Continue from any checkpoint (restores weights, optimizer, opponent pool, LR and reward schedules)
python examples/starter_bot.py --meshes path/to/collision_meshes --resume runs/starter/ckpt_500.pt
```

The same script scales to several GPUs with `torchrun` (Linux) or `eclipse_rl.launch` (Windows), see
[Several GPUs and clusters](multi-gpu.md):

```bash
torchrun --standalone --nproc_per_node=4 examples/starter_bot.py --meshes path/to/collision_meshes --preset long
```
```powershell
python -m eclipse_rl.launch --gpus 4 examples/starter_bot.py --meshes path/to/collision_meshes --preset long
```

## Presets

Pick a profile with `--preset fast|balanced|long`. Any individual setting can still be overridden on the command line (run
`python examples/starter_bot.py --help` for the full list).

| Preset | Modes | Network | Batch / Minibatch (per GPU) | LR / Approach decay | Best for |
|---|---|---|---|---|---|
| `fast` | 1v1, 2v2 | 256 x 3 | 131,072 / 16,384 | 5e-4 -> 2e-4 (150M) / 60M | Quick experiments, lower-end GPUs (~2x SPS) |
| `balanced` *(default)* | 1v1, 2v2, 3v3 | 512 x 3 | 131,072 / 16,384 | 5e-4 -> 2e-4 (200M) / 60M | Single consumer GPU (RTX 3060 / 4060 / 4070+) |
| `long` | 1v1, 2v2, 3v3 | 512 x 3 | 131,072 / 16,384 | 5e-4 -> 1.5e-4 (500M) / 100M | Multi-hundred-million to multi-billion step runs |

All presets share the empirically tuned training defaults: `gamma=0.99`, `epochs=3`, `ent_coef=0.01`,
`bootstrap_time_limit=True`, `timeout_seconds=300`, `no_touch_seconds=0`, light situational starts
(`air=0.10,wall=0.05,shot=0.10,dribble=0.05`), and `OpponentPool(fraction=0.2, save_every=100, swap_every=25)`.
BF16 autocast is enabled automatically on Ampere/Ada/Blackwell GPUs (`cc >= 8.0`) and disabled on Turing (`sm_75`,
where FP32 is faster).

## Evaluate, watch, and play

Because `starter_bot.py` uses `DefaultObs`, `LookupTableAction`, and standard `PPO` checkpoints, every built-in tool works
out of the box:

```bash
# 1. Measure real skill progress (Elo ratings across saved checkpoints)
python tools/evaluate.py --meshes path/to/collision_meshes runs/starter --team 1
python tools/evaluate.py --meshes path/to/collision_meshes runs/starter --team 2

# 2. Render a 3D clip of your bot
pip install pillow
python examples/render.py --meshes path/to/collision_meshes --ckpt runs/starter/ckpt_final.pt --team 2 --out match.webp

# 3. Export as a numpy-only RLBot v5 bot for the real game
python tools/export_rlbot.py runs/starter/ckpt_final.pt --out my_bot --name "My Bot"
pip install -r my_bot/requirements.txt
```

Then add the `my_bot` folder in the RLBot launcher, see [In the real game](rlbot.md).

## What makes it different from `train.py`

- **Anti-plateau reward (`StarterReward`):** `DefaultReward` rewards every touch and approach step equally forever, so by
  100M–200M steps mindless touches swamp the goal signal. `StarterReward` combines:
  - zero-sum **goals** (`±15.0`),
  - exact zero-sum **potential-based shaping (PBRS)** over ball territory, ball velocity toward goal, and closest-car
    possession (terminal potential `0` on goals, sync-free reset detection),
  - **power, directional, and aerial touches** (rewards hard clears, shots on target, and aerials; penalizes own-goal taps),
  - **approach velocity** that decays smoothly from `0.20` to a `0.06` floor over 60M steps (fast step-0 kickoffs without
    long-term ballchasing — and keeping a small non-zero floor prevents entropy collapse under PPO's running return scaling),
  - zero-sum **demos** (`±1.5`) and reset/respawn-safe **boost pickups** (`0.25`).
  Everything is 100% tensor-only with `recordable = True`, adding under 2% overhead vs `DefaultReward` with zero CUDA-graph
  re-recordings.
- **Light start situations (`Starts`):** 30% of episodes start in aerials, wall plays, shots, or dribbles (70% kickoffs),
  which improves even pure kickoff Elo.
- **Historical opponents (`OpponentPool`):** 20% of matches run against earlier snapshots, preventing self-play cycling
  and regression after 50M–100M steps.
- **Capacity, bootstrapping, and cosine LR:** a `512 x 3` network, `bootstrap_time_limit=True`, and cosine LR decay
  (`5e-4 -> 2e-4`, clamped at `2e-4` for arbitrarily long runs) keep `clip_frac` healthy and Elo climbing past 200M+ steps.

## Customizing the bot

All reward weights live right at the top of [`examples/starter_bot.py`](../examples/starter_bot.py) in `StarterReward`.
Edit them directly to change playstyle (for example, raise `w_touch_aerial` for more aerials or `w_demo` for more demos),
or build your own CUDA-graph-recordable reward with `Env` and `PPO`:

```python
import torch
from eclipse_rl import Env, OpponentPool, PPO, PPOConfig, Starts

class CustomStarterReward:
    recordable = True

    def __init__(self, w_goal=15.0, w_touch=0.5):
        self.w_goal, self.w_touch = w_goal, w_touch

    def __call__(self, s, goal):
        sign = 1.0 - 2.0 * s.team  # +1 blue, -1 orange
        goal_diff = (goal == 1).float() - (goal == 2).float()
        return {
            "goal": (self.w_goal * goal_diff[:, None]) * sign,
            "touch": self.w_touch * s.touched,
        }

env = Env(
    "path/to/collision_meshes",
    n_sims=64,
    team_size=1,
    starts=Starts(air=0.10, wall=0.05, shot=0.10, dribble=0.05),
    reward_fn=CustomStarterReward(),
)
ppo = PPO(
    [env],
    PPOConfig(batch_size=1024, minibatch_size=1024, hidden=(256, 256, 256), bootstrap_time_limit=True),
    opponents=OpponentPool(fraction=0.2, save_every=100, swap_every=25),
)
info = ppo.train_iteration()
print(info["reward_share/goal"], info["reward_share/touch"])
```

If you add a weight that changes over training, store it in a GPU tensor updated in place with `.fill_()` instead of a Python
float attribute — otherwise `Env.record_key()` will re-record the CUDA graph every iteration. See [Speed](training.md#speed)
and [Reading the log](training.md#reading-the-log) for details.
