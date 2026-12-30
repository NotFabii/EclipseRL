# Extra Modes, Mutators & v3.0 Features

EclipseRL v3.0 adds all 5 Rocket League Extra Modes and customizable physics mutators directly inside the GPU simulator, while preserving bit-identical Soccar physics when `mode="soccar"` with default mutators.

## Supported Game Modes

All modes run on the GPU out of the box even when you only have Soccar collision meshes (Hoops and Dropshot load `.cmf` meshes if present, and otherwise construct exact procedural court, rim, and hexagonal arena geometry automatically):

| Mode | Key mechanics on GPU | Mode-specific `State` views |
|---|---|---|
| `soccar` | Standard 1v1 / 2v2 / 3v3 / asymmetric arena | — |
| `heatseeker` | Homing ball trajectory toward opponent goal, speed escalation on car & backboard hits | `state.target_team` `[N]` |
| `hoops` | Compact court (`[-2966,2966] x [-3581,3581] x [0,1820]`), raised rims & backboards, pop-up kickoff, downward-only hoop scoring (**0.67 uu** median across 68 real 120 Hz SSL 2v2 clips) | — |
| `snowday` | Real puck dimensions (`r=118.37, h=66.5, m=50 BT`), low restitution, calibrated ice friction (`0.15`) & ground-stick force, upright torque stability (**2.88 uu** @ 1 s slide) | — |
| `dropshot` | Hexagonal arena + 140 hex floor tiles, exact `10.0 boost/s` passive recharge, calibrated `0.245` ball friction, ball charge `0/1/2`, tile damage & floor-hole scoring (**0.49 uu** median across 64 real 120 Hz SSL 2v2 clips) | `state.tiles` `[N, 140]`, `state.ball_charge` `[N]` |
| `rumble` | All 11 powerups (`1=spikes` .. `11=tornado`) calibrated against 262 real 120 Hz Rocket League recordings (travel delays, exact 0.75 s Swapper wind-up, 0.50 s zero-g Freezer ramp + 3.50 s hold, Plunger away-speed cancel + 2400 uu/s² pull, 1.65x Power Hitter, R=400/H=650 Tornado; **29.81 uu** overall median @ 1 s across 149 clean clips), 10 s charge timer, 9th control channel (`use_item`) or `use_item` tensor | `state.powerup`, `state.powerup_timer`, `state.powerup_active` |

```python
import torch
from eclipse_rl import Sim, Mutators

for mode in ("soccar", "heatseeker", "hoops", "snowday", "dropshot", "rumble"):
    sim = Sim("path/to/collision_meshes", n_sims=64, n_cars=2, mode=mode)
    st = sim.reset()
    ch = 9 if mode == "rumble" else 8
    ctl = torch.zeros(64, 2, ch, device="cuda")
    ctl[..., 0] = 1.0
    sim.step(ctl)
    sim.close()
```

## Physics Mutators

Pass a `Mutators` instance to `Sim(..., mutators=...)` or `Env(..., mutators=...)`, or update mutators live with `sim.set_mutators(...)`:

```python
import torch
from eclipse_rl import Sim, Mutators

mut = Mutators(
    gravity=-325.0,          # low gravity (default -650.0)
    ball_radius=120.0,       # giant ball
    ball_restitution=0.85,   # extra bouncy
    infinite_boost=True,
    demo_mode=1,             # 0=normal, 1=on_contact, 2=disabled
    car_max_speed=2600.0,
)
sim = Sim("path/to/collision_meshes", n_sims=32, n_cars=2, mode="soccar", mutators=mut)
sim.reset()
sim.step(torch.zeros(32, 2, 8, device="cuda"))
sim.close()
```

## Fused v3 Kernels (`FusedExtObs` & `ConfigurableReward`)

`FusedExtObs` and `ConfigurableReward` run as single-pass deterministic CUDA kernels (zero atomics, FP32 & BF16 output, automatic PyTorch fallback on CPU):

```python
import torch
from eclipse_rl import Sim, FusedExtObs, ConfigurableReward, RewardWeights

sim = Sim("path/to/collision_meshes", n_sims=64, n_cars=2)
st0 = sim.export_ext()
obs_fn = FusedExtObs()
rew_fn = ConfigurableReward(RewardWeights(goal=10.0, touch=0.2, ball_to_goal=0.1, team_spirit=0.5))

prev_act = torch.zeros(64, 2, 8, device="cuda")
obs = obs_fn(st0, prev_act)
goal = sim.step(prev_act)
rew = rew_fn(sim.export(), goal)
assert obs.shape[0] == 128 and rew.shape == (64, 2)
sim.close()
```

## Action Parsers, FP8, Replay Starts, Recurrent Models & Search

- **Action parsers:** `MultiDiscreteAction` (21 logits -> 8 controls), `ContinuousAction` (tanh-squashed Gaussian), and `RumbleAction` (adds the 9th `use_item` trigger channel).
- **FP8 Linear (`SM >= 89`):** `FP8Linear` and `convert_to_fp8(module)` accelerate hidden linear layers via `torch._scaled_mm` (`float8_e4m3fn`) with automatic BF16/FP32 fallback. Enable in `examples/train.py` with `--fp8` or `PPOConfig(fp8=True)`.
- **Replay start pool:** `ReplayStartPool` stores GPU-resident state snapshots with automatic situation tags (`aerial`, `shot`, `save`, `wall`, `kickoff`, `all`) and zero-copy `sample()`.
- **Temporal wrappers:** `FrameStackObs(obs_builder, k=4)` (zero-sync GPU ring buffer) and `GRUActorCritic`.
- **GPU lookahead search:** `BatchedLookaheadSearch` broadcasts live states across parallel GPU sims via `sim.set_state` to compute improved root policies and Q-values.

```python
import torch
from eclipse_rl import MultiDiscreteAction, ContinuousAction, RumbleAction, LookupTableAction

md = MultiDiscreteAction(device="cuda")
act_md, _ = md.sample(torch.zeros(4, md.n_logits, device="cuda"))
assert md(act_md).shape == (4, 8)

cont = ContinuousAction()
act_c, _ = cont.sample(torch.zeros(4, cont.n, device="cuda"))
assert cont(act_c).shape == (4, 8)

rumble = RumbleAction(LookupTableAction(device="cuda"), device="cuda", factored=False)
assert rumble.n == 180
```
