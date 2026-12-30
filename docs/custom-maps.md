# Custom Maps & Match Clock

EclipseRL v3.1 extends the GPU simulator with arbitrary `.cmf` arena loading (`mode="custom"` / `arena_path`), a
JSON arena descriptor (`arena.json`) for non-standard Rumble and Workshop maps, and an optional Rocket League match
clock with the 0-second keep-up rule and sudden-death overtime.

## Custom & Non-Standard Arenas

### 1. Dumping `.cmf` Collision Meshes

Dump collision meshes from your own copy of Rocket League using
[RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper). Point it at any standard, Rumble
non-standard, or Workshop map to produce a folder of `.cmf` triangle meshes:

```text
custom_arenas/
  underpass/
    mesh_0.cmf
    mesh_1.cmf
    ...
    arena.json          # optional: custom goals, spawns, boost pads, bounds, gravity
```

### 2. Loading a Custom Map

Pass `mode="custom"` and `arena_path` to `Sim` (or `Env`). You can also pass `arena_path` alongside any existing game
mode (for example `mode="rumble"` on a non-standard Rumble arena) to override that mode's collision geometry:

```py
import torch
from eclipse_rl import Sim

# Load a standalone custom/Workshop map folder containing *.cmf (and optional arena.json)
sim = Sim(
    "path/to/collision_meshes",
    n_sims=256,
    n_cars=4,
    mode="custom",
    arena_path="custom_arenas/underpass",
)
state = sim.reset()
sim.step(torch.zeros(256, 4, 8, device="cuda"))
sim.close()

# Or play Rumble rules on a non-standard Rumble arena
rumble_pillars = Sim(
    "path/to/collision_meshes",
    n_sims=256,
    n_cars=4,
    mode="rumble",
    arena_path="custom_arenas/pillars",
)
```

From the CLI or the [Web Control Panel](control-panel.md) Launch tab, pass `--mode custom --arena custom_arenas/underpass`.

If `arena.json` is not present in `arena_path`, EclipseRL infers the arena bounding box automatically from the loaded
`.cmf` triangle mesh AABB and falls back to standard Soccar goals, kickoff spawns, and boost pads.

### 3. Complete `arena.json` Schema

Place an `arena.json` file inside your custom arena folder to override goals, kickoff spawns, boost pad positions, arena
bounds, or gravity. All spatial coordinates use Rocket League **Unreal Units (uu)** (`+y` is Orange's goal, `-y` is
Blue's goal, `+z` is up):

```json
{
  "name": "Underpass",
  "bounds": {
    "extent_x": 4096.0,
    "extent_y": 5120.0,
    "ceiling_z": 2044.0
  },
  "gravity_z": -650.0,
  "goals": {
    "blue": {
      "y_plane": -5120.0,
      "min": [-892.755, -6000.0, 0.0],
      "max": [892.755, -5120.0, 642.775]
    },
    "orange": {
      "y_plane": 5120.0,
      "min": [-892.755, 5120.0, 0.0],
      "max": [892.755, 6000.0, 642.775]
    }
  },
  "spawns": {
    "blue": [
      {"pos": [-2048.0, -2560.0, 17.0], "yaw": 0.7854},
      {"pos": [2048.0, -2560.0, 17.0], "yaw": 2.3562},
      {"pos": [0.0, -4608.0, 17.0], "yaw": 1.5708}
    ],
    "orange": [
      {"pos": [2048.0, 2560.0, 17.0], "yaw": -2.3562},
      {"pos": [-2048.0, 2560.0, 17.0], "yaw": -0.7854},
      {"pos": [0.0, 4608.0, 17.0], "yaw": -1.5708}
    ]
  },
  "boost_pads": [
    {"pos": [-3072.0, -4096.0, 73.0], "is_big": true},
    {"pos": [3072.0, -4096.0, 73.0], "is_big": true},
    {"pos": [0.0, -2816.0, 70.0], "is_big": false},
    {"pos": [-3072.0, 4096.0, 73.0], "is_big": true},
    {"pos": [3072.0, 4096.0, 73.0], "is_big": true},
    {"pos": [0.0, 2816.0, 70.0], "is_big": false}
  ]
}
```

| Key | Type | Default (when omitted) | Description |
|---|---|---|---|
| `bounds` | object | Inferred from `.cmf` AABB | Outer playfield half-extents (`extent_x`, `extent_y`) and ceiling height (`ceiling_z`) in uu |
| `gravity_z` | float | `-650.0` | Vertical gravity acceleration in uu/s² (e.g. `-325.0` for low-gravity Workshop maps) |
| `goals` | object | Standard Soccar nets (`y = ±5120`) | `blue` and `orange` goal scoring volumes (`min`/`max` box or `y_plane` threshold) |
| `spawns` | object | Standard Soccar kickoff spawns | Lists of `{pos: [x, y, z], yaw: radians}` spawn points for `blue` and `orange` cars |
| `boost_pads` | list | Standard 34 Soccar pads | List of `{pos: [x, y, z], is_big: bool}` boost pads (up to 34 pads; big = 100 boost / 10 s respawn, small = 12 boost / 4 s) |

You can generate and validate an `arena.json` programmatically before loading it:

```python
import json
from pathlib import Path

arena_cfg = {
    "bounds": {"extent_x": 4096.0, "extent_y": 5120.0, "ceiling_z": 2044.0},
    "gravity_z": -650.0,
    "goals": {
        "blue": {"min": [-893.0, -6000.0, 0.0], "max": [893.0, -5120.0, 643.0]},
        "orange": {"min": [-893.0, 5120.0, 0.0], "max": [893.0, 6000.0, 643.0]},
    },
    "spawns": {
        "blue": [{"pos": [0.0, -4608.0, 17.0], "yaw": 1.5708}],
        "orange": [{"pos": [0.0, 4608.0, 17.0], "yaw": -1.5708}],
    },
    "boost_pads": [
        {"pos": [-3072.0, -4096.0, 73.0], "is_big": True},
        {"pos": [3072.0, 4096.0, 73.0], "is_big": True},
    ],
}

out = Path("arena.json")
out.write_text(json.dumps(arena_cfg, indent=2), encoding="utf-8")
loaded = json.loads(out.read_text(encoding="utf-8"))
assert loaded["bounds"]["ceiling_z"] == 2044.0
assert len(loaded["boost_pads"]) == 2
```

### 4. Rumble Non-Standard & Workshop Maps

- **Rumble non-standard maps** (*Underpass*, *Pillars*, *Double Goal*, *Throwback Stadium*, *Badlands*): dump the map's
  `.cmf` meshes, set `goals` and `boost_pads` in `arena.json` (for example shifted goal depth on *Throwback Stadium* or
  dual goal boxes on *Double Goal*), and launch with `mode="rumble", arena_path=...` so all 11 Rumble powerups run on
  the custom geometry.
- **Workshop maps** (aerial rings, dribble challenges, custom training arenas): set `bounds` large enough to enclose the
  entire course, place `spawns` at the start platform, and set `goals` to the finish gate (or omit goals when training
  with a custom reward function).

---

## Match Clock, 0-Second Keep-Up Rule & Sudden-Death Overtime

By default `match_length_s=0.0`, which disables the match clock and keeps 100% v3.0 simulator behavior. Pass a positive
duration in seconds (e.g. `match_length_s=300.0` for a standard 5-minute Rocket League match) to enable full regulation
clock tracking, scoreboards, the 0-second keep-up rule, and sudden-death overtime on the GPU:

```py
import torch
from eclipse_rl import Sim

sim = Sim(
    "path/to/collision_meshes",
    n_sims=128,
    n_cars=4,
    mode="soccar",
    match_length_s=300.0,
)
state = sim.reset()
print(state.time_remaining[0], state.blue_score[0], state.orange_score[0])

controls = torch.zeros(128, 4, 8, device="cuda")
controls[..., 0] = 1.0
sim.step(controls)
st = sim.export()
ended = st.match_ended.bool()
if ended.any():
    sim.reset(ended)
sim.close()
```

### Match Clock `State` Tensors

When `match_length_s > 0`, `sim.view()` and `sim.export()` expose five read-only per-arena GPU tensors:

| Field | Shape | Dtype | Meaning |
|---|---|---|---|
| `state.time_remaining` | `[N]` | `float32` | Seconds left in regulation (counts down at 120 Hz once the ball moves after kickoff) |
| `state.blue_score` | `[N]` | `int32` | Goals scored by Blue in the current match |
| `state.orange_score` | `[N]` | `int32` | Goals scored by Orange in the current match |
| `state.is_overtime` | `[N]` | `uint8` | `1` once sudden-death overtime has started, `0` during regulation |
| `state.match_ended` | `[N]` | `uint8` | `1` when the match has finished (regulation end with non-tied score, or overtime golden goal) |

### Rules Implemented on GPU

1. **Kickoff pause:** At kickoff, `time_remaining` pauses until a car moves the ball, matching Rocket League's match clock.
2. **0-second keep-up rule:** When `time_remaining` reaches `0.0`, the match does **not** end while the ball is in the air.
   Play continues until either a goal is scored or the ball touches the floor (`ball_pos.z <= ball_radius + 2.0` uu).
3. **Regulation finish vs. sudden-death overtime:** When the 0-second ball touches the floor:
   - If `blue_score != orange_score`, `match_ended` is set to `1`.
   - If `blue_score == orange_score`, `is_overtime` is set to `1` and the arena resets to a sudden-death kickoff.
4. **Overtime golden goal:** While `is_overtime == 1`, the next goal increments the scoring team's score and immediately
   sets `match_ended = 1`.
5. **Arena reset:** Calling `sim.reset()` or `sim.reset(mask)` resets `time_remaining` to `match_length_s`, zeroes both
   scores, and clears `is_overtime` and `match_ended` for the reset arenas.

From the CLI or [Web Control Panel](control-panel.md), pass `--match-length 300` to enable the 5-minute clock during
training or live 3D inspection.

## Related Docs

- [Simulator](simulator.md) — core `Sim` API, `State` tensors, and `set_state()`
- [Extra modes & mutators](extra-modes.md) — Hoops, Dropshot, Snow Day, Heatseeker, Rumble, and `Mutators`
- [Web Control Panel](control-panel.md) — live 3D viewer and Launch UI controls
