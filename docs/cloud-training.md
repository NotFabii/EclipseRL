# Cloud Training (Google Colab, RunPod, Vast.ai & PyPI)

You do not need a local workstation to train with EclipseRL. Prebuilt CUDA wheels bundle the compiled GPU simulator for
NVIDIA Turing (`sm_75`) through Blackwell (`sm_120`), so you can launch training or the [Web Control Panel](control-panel.md)
on cloud GPUs in under two minutes with zero local C++/CUDA compilation.

## Installing Prebuilt Wheels (PyPI & GitHub Releases)

Install a CUDA-enabled build of [PyTorch](https://pytorch.org) first, then install `eclipse-rl`:

```bash
# 1. PyTorch with CUDA (skip on cloud images that already bundle CUDA PyTorch)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. EclipseRL from PyPI (includes optional RLBot export & TensorBoard extras)
pip install "eclipse-rl[rlbot,tensorboard]"
```

If you want a specific build or pre-release wheel from [GitHub Releases](https://github.com/NotFabii/EclipseRL/releases),
install the `.whl` URL directly:

```bash
pip install https://github.com/NotFabii/EclipseRL/releases/latest/download/<wheel-filename>.whl
```

To also run the standalone scripts (`examples/starter_bot.py`, `examples/train.py`, `tools/export_rlbot.py`), clone the
repository alongside the installed wheel:

```bash
git clone https://github.com/NotFabii/EclipseRL.git
cd EclipseRL
```

## Google Colab (1-Click Notebook)

Open the bundled notebook [`notebooks/EclipseRL_Colab.ipynb`](../notebooks/EclipseRL_Colab.ipynb) directly in Google Colab:

1. Select **Runtime -> Change runtime type -> Hardware accelerator -> GPU** (`T4`, `L4`, or `A100`).
2. **Cell 1 (Verify GPU):** confirms `nvidia-smi` and `torch.cuda.is_available()`.
3. **Cell 2 (Install EclipseRL):** installs `eclipse-rl` from PyPI (with automatic fallback to the latest GitHub Release wheel)
   and clones the `examples/` scripts.
4. **Cell 3 (Collision Meshes):** choose one of three options:
   - **`procedural`** — zero uploads required; immediately trains built-in procedural **Hoops** or **Dropshot** arenas.
   - **`upload`** — upload your dumped `soccar/mesh_0.cmf`..`mesh_15.cmf` archive directly from your browser via `google.colab.files`.
   - **`drive`** — mount Google Drive (`/content/drive/MyDrive/collision_meshes`) so meshes and checkpoints persist across sessions.
5. **Cell 4 (Train):** runs [`examples/starter_bot.py`](../examples/starter_bot.py) with selectable `--mode`
   (`soccar`, `hoops`, `dropshot`, `snowday`, `heatseeker`, `rumble`) and step budget (`--steps`).
6. **Cell 5 (Metrics & RLBot Export):** reads `log.csv`, exports the latest checkpoint to a pure-NumPy [RLBot v5](rlbot.md)
   folder, zips it, and downloads it straight to your PC.

### Recommended Colab GPU Settings

| Colab GPU | VRAM | Suggested `--preset` | Suggested `--sims` | Notes |
|---|---:|---|---|---|
| Tesla T4 (`sm_75`) | 15 GB | `fast` | `auto` (or `2048`) | FP32 is used automatically on Turing (`cc < 8.0`) |
| NVIDIA L4 (`sm_89`) | 24 GB | `balanced` | `auto` (or `4096`) | Native BF16 + FP8 support |
| NVIDIA A100 (`sm_80`) | 40 / 80 GB | `balanced` or `long` | `auto` (or `8192`) | High-throughput multi-mode self-play |

## RunPod & Vast.ai (`deploy/runpod_start.sh`)

Use any official PyTorch CUDA image (for example `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`) with a
persistent `/workspace` volume and start the container with [`deploy/runpod_start.sh`](../deploy/runpod_start.sh):

```bash
git clone https://github.com/NotFabii/EclipseRL.git /workspace/EclipseRL
bash /workspace/EclipseRL/deploy/runpod_start.sh
```

On boot, `runpod_start.sh`:

1. Installs or upgrades `eclipse-rl` (or installs `ECLIPSE_WHEEL_URL` if set).
2. Auto-detects `/workspace/collision_meshes` and exports `ECLIPSE_MESHES`.
3. Optionally launches TensorBoard (`TENSORBOARD_PORT`) and/or a background training job (`AUTO_TRAIN_ARGS`).
4. Starts the [Web Control Panel](control-panel.md) on `0.0.0.0:${PORT:-8000}` with `--no-browser`.

### Startup Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8000` | Web Control Panel HTTP port |
| `HOST` | `0.0.0.0` | Bind address inside the container |
| `WORKSPACE_DIR` | `/workspace` | Persistent volume root |
| `ECLIPSE_MESHES` | `/workspace/collision_meshes` | Path to dumped `.cmf` meshes (auto-detected if present) |
| `RUNS_DIR` | `/workspace/runs` | Persistent output directory for checkpoints and logs |
| `ECLIPSE_PACKAGE` | `eclipse-rl[rlbot,tensorboard]` | PyPI package spec to install on startup |
| `ECLIPSE_WHEEL_URL` | *(unset)* | Direct `.whl` URL (overrides `ECLIPSE_PACKAGE`) |
| `SKIP_PIP_INSTALL` | `0` | Set to `1` to skip pip install on container restart |
| `TENSORBOARD_PORT` | *(unset)* | If set (e.g. `6006`), starts TensorBoard serving `RUNS_DIR` |
| `AUTO_TRAIN_ARGS` | *(unset)* | Optional flags passed to `AUTO_TRAIN_SCRIPT` in the background (e.g. `--mode soccar --preset balanced --steps 300M`) |
| `AUTO_TRAIN_SCRIPT` | `examples/starter_bot.py` | Script launched when `AUTO_TRAIN_ARGS` is non-empty |

Example RunPod / Vast.ai launch with automatic training + TensorBoard + Control Panel:

```bash
export PORT=8000
export TENSORBOARD_PORT=6006
export AUTO_TRAIN_ARGS="--mode soccar --preset balanced --modes 1,2 --steps 300M --tensorboard"
bash /workspace/EclipseRL/deploy/runpod_start.sh
```

For multi-GPU cloud pods (e.g. 4x or 8x RTX 4090 / H100), launch with `torchrun` as documented in
[Several GPUs and clusters](multi-gpu.md).

## Port Forwarding (Web Control Panel & TensorBoard)

### RunPod HTTP Proxy

1. In your RunPod template, expose HTTP ports **`8000`** (Web Control Panel) and optionally **`6006`** (TensorBoard).
2. Open the pod's **Connect -> HTTP Service [Port 8000]** link in your browser to access the dashboard, 3D viewer,
   live tuning, and 1-click RLBot `.zip` export.

### SSH Tunneling (Vast.ai & Generic Cloud VMs)

If you prefer not to expose container ports directly, keep the services bound to localhost (`HOST=127.0.0.1`) and forward
both ports over SSH:

```bash
ssh -N -L 8765:127.0.0.1:8765 -L 6006:127.0.0.1:6006 root@<cloud-host> -p <ssh-port>
```

Then open:

- **Web Control Panel:** `http://127.0.0.1:8765`
- **TensorBoard:** `http://127.0.0.1:6006`

> **Security note:** The built-in Web Control Panel has no built-in login screen. Only bind `--host 0.0.0.0` behind an
> authenticated proxy (such as RunPod's private HTTP proxy or a VPN/Tailscale interface); on open public VMs, bind
> `--host 127.0.0.1` and use SSH port forwarding.

## Related Docs

- [Getting started](getting-started.md) — local installation and dumping collision meshes
- [Starter bot](starter-bot.md) — `fast` / `balanced` / `long` presets and reward tuning
- [Web Control Panel](control-panel.md) — live tuning, 3D arena viewer, and `LiveBridge`
- [Several GPUs and clusters](multi-gpu.md) — scaling to multi-GPU cloud nodes with `torchrun`
