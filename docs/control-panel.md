# Web Control Panel

EclipseRL v3.0 includes a local, zero-dependency Web Control Panel for configuring training runs, monitoring GPU telemetry and metrics in real time, tuning hyperparameters live, inspecting a 3D arena preview across all 6 modes, tracking Bradley-Terry Elo leagues, and exporting checkpoints to RLBot v5 `.zip` archives.

Everything runs locally via Python's standard library (`ThreadingHTTPServer`, REST JSON, and Server-Sent Events) with zero external CDN dependencies.

## Launching the Control Panel

Start the server with the installed `eclipse-ui` command or `python -m eclipse_rl.ui`:

```bash
eclipse-ui --meshes path/to/collision_meshes --runs-dir runs --port 8765
```

```bash
python -m eclipse_rl.ui --meshes path/to/collision_meshes --host 127.0.0.1 --port 8765 --no-browser
```

Open `http://127.0.0.1:8765` in your browser.

## Tabs

- **Dashboard:** Live KPI cards (SPS, total steps, rollout/update timing, critic EV, policy entropy, GPU VRAM/temp), interactive Canvas2D charts, and a **Live Tuning** panel for adjusting learning rate, entropy coefficient, target entropy, and reward weights mid-run.
- **Launch & Config:** Visual builder for game mode (`soccar`, `heatseeker`, `hoops`, `snowday`, `dropshot`, `rumble`), team size (`1v1`, `2v2`, `3v3`, asymmetric), mutators, architecture (`MLP`, `Res-SwiGLU`, `Entity Attention`, `GRU`), optimizer (`Adam`, `Muon`), FP8/play-ahead/EMA toggles, start-situation mix, live parameter & VRAM estimator, copyable CLI command, and one-click run launch.
- **3D Arena:** Offline 60 FPS 3D viewer supporting orbital, ball, top-down, and car-follow cameras. Run a live 20 Hz GPU preview of any game mode or attach to an active training run's arena stream.
- **League & Export:** Bradley-Terry Elo progression chart from `league.json`, checkpoint table, and one-click RLBot v5 `.zip` download per checkpoint.
- **Benchmarks & Logs:** Background GPU benchmark runner and live scrolling log console.

## Connecting Custom Training Scripts (`LiveBridge`)

`examples/train.py --live-bridge` (or any run started from the Control Panel) automatically streams metrics and arena frames and polls `live_tune.json`. You can wire `LiveBridge` into your own training loop in a few lines:

```python
from eclipse_rl.ui.live_bridge import LiveBridge

with LiveBridge("runs/demo") as bridge:
    bridge.emit_metrics(step=1000, info={"sps": 1_200_000, "reward": 0.12, "entropy": 3.4})
    LiveBridge.write_tune("runs/demo", {"lr": 3e-4, "ent_coef": 0.005})
    tune = bridge.poll_tune()
    assert tune["lr"] == 3e-4
```

Overhead is under 0.1 ms per iteration: metrics append to `metrics.jsonl`, arena snapshots are rate-limited to 20 Hz via `time.monotonic()`, and `live_tune.json` is checked with a single `os.stat()` call.

## Automated League Evaluation (`EvalHarness`)

Generate `league.json` for the **League & Export** tab with `EvalHarness` or `compute_bradley_terry_elo`:

```python
from eclipse_rl import compute_bradley_terry_elo

ratings, stderrs = compute_bradley_terry_elo([[0, 12, 20], [8, 0, 15], [4, 5, 0]])
assert ratings[0] > ratings[1] > ratings[2]
```
