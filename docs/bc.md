# Behavioral Cloning & Replay Pretraining

EclipseRL v3.1 includes a supervised **Behavioral Cloning (BC)** module (`eclipse_rl.bc`) for pretraining policies on
recorded gameplay or bot trajectories before self-play PPO fine-tuning, plus a frozen **`BCAnchor`** KL regularizer to
prevent catastrophic forgetting during early RL updates.

## Replay Data Formats (`ReplayDataset`)

`ReplayDataset` loads `(obs, actions)` transitions (with optional per-sample `weights` and `masks`) from three sources:

1. **NumPy archives (`.npz`)** — fastest for large replay datasets:
   - `obs`: `float32` array of shape `[N, obs_dim]`
   - `actions`: `int64` `[N]` for `LookupTableAction` / `RumbleAction`, `int64` `[N, n_heads]` for `MultiDiscreteAction`,
     or `float32` `[N, 8]` for `ContinuousAction`
   - `weights` *(optional)*: `float32` `[N]` per-sample loss weights (e.g. upweighting high-MMR or clutch plays)
   - `masks` *(optional)*: `float32` or `bool` `[N]` validity mask
2. **JSON Lines (`.jsonl`)** — convenient for streaming parsers and human inspection. Each line is a JSON object with:
   - `"obs"`: list of floats of length `obs_dim`
   - `"action"`: integer action index (or list of ints/floats for multi-discrete/continuous), **or**
   - `"controls"`: raw 8-dim (or 9-dim for Rumble) controller vector `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake(, use_item)]`,
     which `ReplayDataset` automatically snaps to the nearest discrete index when an `action_parser` is supplied.
3. **In-memory dicts / NumPy arrays / PyTorch tensors** — pass a Python dictionary directly for programmatic pipelines.

Here is a minimal example creating valid `.npz` and `.jsonl` replay files:

```python
import json
import numpy as np

rng = np.random.default_rng(0)
obs = rng.standard_normal((128, 165)).astype(np.float32)
actions = rng.integers(0, 90, size=(128,), dtype=np.int64)
weights = np.ones(128, dtype=np.float32)

# Save .npz archive
np.savez_compressed("replays.npz", obs=obs, actions=actions, weights=weights)
loaded = np.load("replays.npz")
assert loaded["obs"].shape == (128, 165) and loaded["actions"].shape == (128,)

# Save .jsonl file with raw 8-channel controls
with open("replays.jsonl", "w", encoding="utf-8") as f:
    for i in range(4):
        row = {
            "obs": obs[i].tolist(),
            "controls": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        }
        f.write(json.dumps(row) + "\n")
```

### GPU Preloading, Symmetry Augmentation & Splitting

- **GPU preloading:** pass `device="cuda"` when the dataset fits in VRAM to eliminate host-to-device batch transfer
  overhead during BC epochs.
- **Symmetry augmentation:** pass a `flip_fn(obs, actions)` hook to mirror left/right field symmetry on the fly,
  doubling effective replay diversity.
- **Train/validation split:** call `train_ds, val_ds = dataset.split(val_frac=0.05, seed=0)` to hold out a deterministic
  validation split for monitoring overfitting.

## Training with `BehavioralCloning`

`BehavioralCloning` supports all four EclipseRL action spaces (`LookupTableAction`, `RumbleAction`,
`MultiDiscreteAction`, `ContinuousAction`) and both feed-forward (`ActorCritic`) and recurrent (`GRUActorCritic`)
architectures. It reuses EclipseRL's `AdamW` / `Muon` optimizer utilities, supports BF16/FP16 AMP, cosine LR decay,
label smoothing, and gradient clipping, and reports train/validation loss plus top-1 / top-5 accuracy (discrete) or
MSE / NLL (continuous).

```py
import torch
from eclipse_rl import BCConfig, BehavioralCloning, LookupTableAction, ReplayDataset
from eclipse_rl.ppo import ActorCritic

# Load replay data (.npz or .jsonl) and pre-stage on GPU
dataset = ReplayDataset.from_npz("replays.npz", device="cuda")
train_ds, val_ds = dataset.split(val_frac=0.05, seed=0)

# Or map raw 8-dim controls from .jsonl to nearest LookupTableAction index:
# dataset = ReplayDataset.from_jsonl("replays.jsonl", action_parser=LookupTableAction("cuda"))

model = ActorCritic(
    obs_size=train_ds.obs_dim,
    n_actions=90,
    hidden=(512, 512, 512),
).to("cuda")

cfg = BCConfig(
    epochs=20,
    batch_size=4096,
    lr=1e-3,
    lr_end=1e-4,
    optimizer="adamw",      # or "muon"
    label_smoothing=0.02,
    max_grad_norm=1.0,
    amp="bf16",
)

trainer = BehavioralCloning(model, action_parser=LookupTableAction("cuda"), cfg=cfg)
history = trainer.fit(train_ds, val_ds)
print(f"Final val top-1 accuracy: {history[-1]['val_top1']:.2%}")

# Save a 100% PPO-compatible checkpoint (ready for PPO.load() or --resume)
trainer.save_checkpoint("runs/bc/bc_pretrained.pt")
```

## Saving PPO-Compatible Checkpoints & Fine-Tuning

`trainer.save_checkpoint(path)` writes a standard EclipseRL checkpoint (`net`, `cfg`, and metadata matching
`PPO.load()`). You can immediately resume self-play PPO from it:

```bash
python examples/train.py \
  --meshes path/to/collision_meshes \
  --resume runs/bc/bc_pretrained.pt \
  --bc-anchor runs/bc/bc_pretrained.pt \
  --bc-kl-coef 0.05
```

Or configure the same BC anchor in the [Web Control Panel](control-panel.md) Launch tab under **BC Pretraining Anchor**.

## PPO Fine-Tuning with `BCAnchor` (`bc_kl_coef`)

When switching from supervised BC to online PPO, the critic starts uninitialized (high early advantage variance), which
can quickly distort the pretrained policy. **`BCAnchor`** keeps a frozen copy of the pretrained policy in `eval()` mode
under `torch.no_grad()` and adds a reverse KL penalty to the PPO objective:

```text
L_total = L_ppo + bc_kl_coef * KL(pi_current(. | s) || pi_anchor(. | s))
```

Gradients flow strictly through `pi_current` — the frozen anchor parameters receive zero gradients and add negligible
VRAM overhead. `bc_kl_loss` supports categorical discrete, multi-discrete, and diagonal Gaussian continuous policies.

```py
from eclipse_rl import Env, PPO, PPOConfig
from eclipse_rl.bc import BCAnchor, bc_kl_loss

env = Env("path/to/collision_meshes", n_sims=2048, team_size=2)
cfg = PPOConfig(
    batch_size=131_072,
    minibatch_size=16_384,
    hidden=(512, 512, 512),
    bc_anchor_path="runs/bc/bc_pretrained.pt",
    bc_kl_coef=0.05,
)
ppo = PPO([env], cfg)
ppo.load("runs/bc/bc_pretrained.pt")

# Fine-tune with BC KL-anchor regularization active
for _ in range(100):
    info = ppo.train_iteration()
```

### Practical Fine-Tuning Tips

| Parameter | Suggested starting value | Notes |
|---|---|---|
| `bc_kl_coef` | `0.02` – `0.10` | Start higher for small replay sets or noisy critic warmups; decay toward `0.0` once value loss stabilizes |
| `lr` during PPO warmup | `1e-4` – `2e-4` | Lower than from-scratch PPO (`5e-4`) so the critic catches up before policy weights move far |
| `ent_coef` | `0.003` – `0.008` | Pretrained policies already have lower entropy than random initialization |

## Related Docs

- [Training](training.md) — custom observations, actions, rewards, and `PPOConfig` options
- [Starter bot](starter-bot.md) — pre-tuned self-play PPO presets
- [Web Control Panel](control-panel.md) — launching and live-tuning BC-anchored runs
- [In the real game](rlbot.md) — exporting your BC or PPO-fine-tuned checkpoint to RLBot v5
