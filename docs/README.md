# Documentation

| Page | For |
|---|---|
| [Getting started](getting-started.md) | Install, train a first agent, watch it, fix common errors |
| [Simulator](simulator.md) | Use the physics on their own: state, controls, resets, ball prediction |
| [Extra modes & mutators](extra-modes.md) | Heatseeker, Hoops, Snow Day, Dropshot, Rumble, mutators, fused v3 kernels & ML modules |
| [Custom maps & match clock](custom-maps.md) | Arbitrary `.cmf` + `arena.json` custom/Workshop maps, 0-second keep-up rule & sudden-death overtime |
| [Web Control Panel](control-panel.md) | Local browser dashboard, live tuning, live 3D training stream, Elo league & RLBot export |
| [Accuracy](accuracy.md) | How close the physics are to the real game, and how that is measured |
| [Training](training.md) | Your own observations, actions and rewards; start situations; PPO settings; reading the log |
| [Behavioral cloning](bc.md) | Replay pretraining (`ReplayDataset`, `BehavioralCloning`) & frozen `BCAnchor` KL regularization |
| [Starter bot](starter-bot.md) | Pre-tuned standard-PPO bot (`examples/starter_bot.py`) across all 6 modes, presets & RLBot export |
| [In the real game](rlbot.md) | Pure-NumPy RLBot v5 export (MLP, GRU, FrameStack, ModeObs, Rumble, MultiDiscrete & Continuous) |
| [Cloud training & PyPI](cloud-training.md) | Prebuilt wheels, 1-click Google Colab notebook, RunPod / Vast.ai startup & port forwarding |
| [Several GPUs and clusters](multi-gpu.md) | Start on many GPUs, choose sizes, fix hangs |

The Python examples on these pages are run by `tests/test_docs.py`.
