"""Comprehensive tests for EclipseRL v3.0 Web Control Panel backend."""
from __future__ import annotations

import io
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from eclipse_rl.ppo import ActorCritic
from eclipse_rl.ui import (
    MODES,
    VERSION,
    LiveBridge,
    create_server,
    estimate_config,
)


# --------------------------------------------------------------------------- Helpers
def _http_request(url: str, method: str = "GET", body: dict | None = None, timeout: float = 10.0):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _http_json(url: str, method: str = "GET", body: dict | None = None, timeout: float = 10.0):
    status, headers, raw = _http_request(url, method=method, body=body, timeout=timeout)
    return status, headers, json.loads(raw.decode("utf-8"))


def _read_sse_events(url: str, count: int = 3, timeout: float = 6.0) -> list[dict]:
    """Connect to an SSE endpoint and collect `count` parsed JSON data events."""
    events: list[dict] = []
    req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
    deadline = time.monotonic() + timeout
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        ctype = resp.headers.get("Content-Type", "")
        assert "text/event-stream" in ctype
        while len(events) < count and time.monotonic() < deadline:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    events.append(json.loads(payload))
    return events


# --------------------------------------------------------------------------- Fixtures
@pytest.fixture
def dummy_train_script(tmp_path: Path) -> Path:
    """Fast real subprocess script that exercises LiveBridge metrics, arena frames, logs, and live tuning."""
    script = tmp_path / "dummy_train.py"
    script.write_text(
        '''import argparse, os, sys, time
sys.path.insert(0, os.getcwd())
from eclipse_rl.ui.live_bridge import LiveBridge

ap = argparse.ArgumentParser()
ap.add_argument("--meshes", default="")
ap.add_argument("--out", required=True)
ap.add_argument("--sims", default="64")
ap.add_argument("--modes", default="1")
ap.add_argument("--batch", type=int, default=1000)
ap.add_argument("--minibatch", type=int, default=250)
ap.add_argument("--iterations", type=int, default=200)
ap.add_argument("--live-bridge", action="store_true")
args, _ = ap.parse_known_args()

bridge = LiveBridge(args.out, arena_hz=40.0)
lr = 5e-4
ent_coef = 0.01
print("dummy_train starting", flush=True)
try:
    for it in range(1, args.iterations + 1):
        tuned = bridge.poll_tune()
        if tuned:
            lr = float(tuned.get("lr", lr))
            ent_coef = float(tuned.get("ent_coef", ent_coef))
            print(f"tuned lr={lr} ent_coef={ent_coef}", flush=True)
        step = it * 1000
        bridge.emit_metrics(step, {
            "iteration": it,
            "sps": 50000.0 + it * 100.0,
            "collect_s": 0.012,
            "update_s": 0.008,
            "reward": 0.1 * it,
            "entropy": 2.5 - 0.01 * it,
            "kl": 0.015,
            "ev": 0.65,
            "grad_norm": 0.42,
            "policy_loss": -0.02,
            "value_loss": 0.11,
            "lr": lr,
            "ent_coef": ent_coef,
            "reward_share/goal": 0.6,
            "reward_share/touch": 0.4,
        })
        bridge.emit_arena({
            "t": round(it * 0.05, 3),
            "mode": "soccar",
            "score": [1, 0],
            "ball": {"pos": [float(it * 10), 0.0, 93.0], "vel": [100.0, 0.0, 0.0], "charge": 0, "target_team": 0},
            "cars": [{
                "id": 0, "team": 0, "pos": [-500.0, -1000.0, 17.0], "vel": [0.0, 500.0, 0.0],
                "fwd": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0],
                "boost": 50.0, "on_ground": True, "supersonic": False, "demoed": False,
                "powerup": 0, "powerup_active": False,
            }],
            "pads": [1] * 34,
        }, force=True)
        print(f"it {it:6d}  steps {step:>12,}  sps {50000:>9,}  rew +0.1000  goals 1  touches 5  ent 2.400  vloss 0.110  clip 0.050  [collect 0.01s update 0.01s]", flush=True)
        time.sleep(0.05)
finally:
    bridge.close()
''',
        encoding="utf-8",
    )
    return script


@pytest.fixture
def ui_server(tmp_path: Path, dummy_train_script: Path):
    runs_dir = tmp_path / "runs"
    static_dir = tmp_path / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    (static_dir / "index.html").write_text("<html><body>EclipseRL UI Test</body></html>", encoding="utf-8")
    (static_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    # Create a pre-existing run on disk with log.csv, league.json, and a real ActorCritic checkpoint
    disk_run = runs_dir / "existing_soccar"
    disk_run.mkdir(parents=True, exist_ok=True)
    (disk_run / "config.json").write_text(json.dumps({"mode": "soccar", "sims": 1024}), encoding="utf-8")
    (disk_run / "status.json").write_text(json.dumps({"status": "completed", "mode": "soccar", "started_at": 1700000000.0}), encoding="utf-8")
    (disk_run / "log.csv").write_text(
        "iteration,steps,sps,reward,entropy,value_loss,policy_loss,clip_frac,collect_s,update_s,reward_share/goal,reward_share/touch\n"
        "1,100000,250000,0.25,3.1,0.18,-0.01,0.04,0.20,0.15,0.7,0.3\n"
        "2,200000,260000,0.42,2.9,0.14,-0.02,0.05,0.19,0.14,0.75,0.25\n",
        encoding="utf-8",
    )
    (disk_run / "train.log").write_text("line 1\nline 2\nline 3\n", encoding="utf-8")
    (disk_run / "league.json").write_text(
        json.dumps({
            "elo_history": [{"step": 100000, "elo": 1000.0}, {"step": 200000, "elo": 1125.5}],
            "matchups": [{"a": "ckpt_200.pt", "b": "ckpt_100.pt", "winrate": 0.68}],
            "checkpoints": [{"name": "ckpt_200.pt", "elo": 1125.5, "eval": {"goals_for": 3.2, "goals_against": 1.4}}],
        }),
        encoding="utf-8",
    )
    torch.manual_seed(0)
    net = ActorCritic(165, 90, (64, 64), shared_layers=1, activation="relu", norm="rmsnorm")
    torch.save(
        {
            "net": net.state_dict(),
            "cfg": {"hidden": (64, 64), "shared_layers": 1, "activation": "relu", "norm": "rmsnorm"},
            "steps": 200_000,
            "iteration": 200,
        },
        disk_run / "ckpt_200.pt",
    )

    server = create_server(
        host="127.0.0.1",
        port=0,  # ephemeral free port
        runs_dir=runs_dir,
        default_meshes="C:/fake/meshes",
        static_dir=static_dir,
        train_script=dummy_train_script,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        yield SimpleNamespace(url=base_url, runs_dir=runs_dir, server=server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


# --------------------------------------------------------------------------- Static & Health
def test_static_serving_and_security(ui_server):
    status, headers, raw = _http_request(f"{ui_server.url}/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    assert b"EclipseRL UI Test" in raw

    status, headers, raw = _http_request(f"{ui_server.url}/app.js")
    assert status == 200
    assert "javascript" in headers.get("Content-Type", "")

    status, _, _ = _http_request(f"{ui_server.url}/nonexistent.js")
    assert status == 404


def test_health_endpoint(ui_server):
    status, _, data = _http_json(f"{ui_server.url}/api/health")
    assert status == 200
    assert data["ok"] is True
    assert data["version"] == VERSION == "3.2.0"
    assert data["modes"] == MODES
    assert data["default_meshes"] == "C:/fake/meshes"
    gpu = data["gpu"]
    for key in ("name", "vram_total_mb", "vram_used_mb", "util_pct", "temp_c", "cuda"):
        assert key in gpu
    assert isinstance(gpu["cuda"], bool)


# --------------------------------------------------------------------------- Estimate
@pytest.mark.parametrize("cfg_kw", [
    {"hidden": [256, 256, 256], "shared_layers": 0, "activation": "relu", "norm": "none", "residual": False, "attention_dim": 0},
    {"hidden": [256, 256, 256], "shared_layers": 1, "activation": "swiglu", "norm": "rmsnorm", "residual": True, "attention_dim": 0},
    {"hidden": [128, 128], "shared_layers": 1, "activation": "silu", "norm": "layernorm", "residual": True, "attention_dim": 64},
])
def test_estimate_exact_param_parity_and_endpoint(ui_server, cfg_kw):
    net = ActorCritic(
        165, 90,
        hidden=tuple(cfg_kw["hidden"]),
        shared_layers=cfg_kw["shared_layers"],
        activation=cfg_kw["activation"],
        norm=cfg_kw["norm"],
        residual=cfg_kw["residual"],
        attention_dim=cfg_kw["attention_dim"],
    )
    expected_params = sum(p.numel() for p in net.parameters())

    payload = {
        "mode": "heatseeker",
        "team_size": 2,
        "n_blue": 2,
        "sims": 2048,
        "batch_size": 100000,
        "minibatch_size": 12500,
        "optimizer": "muon",
        "fp8": True,
        "recurrent": False,
        "play_ahead": True,
        **cfg_kw,
    }
    status, _, res = _http_json(f"{ui_server.url}/api/estimate", method="POST", body=payload)
    assert status == 200
    assert res["params"] == expected_params
    assert res["vram_sim_mb"] > 0
    assert res["vram_model_mb"] > 0
    assert abs(res["vram_total_mb"] - (res["vram_sim_mb"] + res["vram_model_mb"])) < 0.1
    assert "examples/train.py" in res["cli_command"]
    assert "--mode heatseeker" in res["cli_command"]
    assert "--play-ahead" in res["cli_command"]
    assert isinstance(res["warnings"], list)


def test_estimate_recurrent_and_warnings():
    res = estimate_config({
        "mode": "soccar",
        "team_size": 1,
        "sims": 1024,
        "batch_size": 10_000,
        "minibatch_size": 20_000,
        "hidden": [128, 128],
        "recurrent": True,
    })
    assert res["params"] > 0
    assert any("minibatch_size" in w for w in res["warnings"])


def test_frontend_dict_starts_and_mutators_compat(ui_server, capsys):
    from eclipse_rl.ui.runner import _ProceduralArena, _is_default_mutators

    # 1. Dict `starts` formatting in /api/estimate & RunManager._build_train_cmd
    status, _, est = _http_json(
        f"{ui_server.url}/api/estimate",
        method="POST",
        body={
            "mode": "soccar",
            "starts": {"air": 0.15, "wall": 0.1, "shot": 0.1, "dribble": 0.05, "random": 0.0},
        },
    )
    assert status == 200
    assert "--starts air=0.15,wall=0.1,shot=0.1,dribble=0.05" in est["cli_command"]
    assert "random" not in est["cli_command"]
    assert "{" not in est["cli_command"]

    # All-zero starts dict should omit --starts
    status, _, est_zero = _http_json(
        f"{ui_server.url}/api/estimate",
        method="POST",
        body={"mode": "soccar", "starts": {"air": 0.0, "wall": 0.0}},
    )
    assert status == 200
    assert "--starts" not in est_zero["cli_command"]

    # 2. Frontend mutators payload (multipliers + string demo_mode) on /api/preview/start
    frontend_default_mutators = {
        "gravity": 1.0,
        "ball_size": 1.0,
        "bounciness": 1.0,
        "infinite_boost": False,
        "demo_mode": "default",
    }
    assert _is_default_mutators(frontend_default_mutators) is True
    assert _is_default_mutators({**frontend_default_mutators, "demo_mode": "on_contact"}) is False
    assert _is_default_mutators({**frontend_default_mutators, "gravity": 0.5}) is False

    arena_mult = _ProceduralArena("soccar", mutators={"gravity": 0.5, "ball_size": 1.5, "bounciness": 1.2, "demo_mode": "on_contact"})
    assert arena_mult.gravity == pytest.approx(-325.0)
    assert arena_mult.ball_r == pytest.approx(92.75 * 1.5)
    assert arena_mult.restitution == pytest.approx(0.60 * 1.2)
    assert arena_mult.demo_mode == 1

    arena_raw = _ProceduralArena("soccar", mutators={"gravity": -1300.0, "demo_mode": "disabled"})
    assert arena_raw.gravity == pytest.approx(-1300.0)
    assert arena_raw.demo_mode == 2

    status, _, started = _http_json(
        f"{ui_server.url}/api/preview/start",
        method="POST",
        body={"mode": "soccar", "team_size": 2, "mutators": frontend_default_mutators},
    )
    assert status == 200
    assert started["mode"] == "soccar"
    frames = _read_sse_events(f"{ui_server.url}/api/preview/stream", count=2, timeout=4.0)
    assert len(frames) == 2
    _http_json(f"{ui_server.url}/api/preview/stop", method="POST", body={})

    # 3. ControlPanelServer.handle_error silently ignores client disconnect errors
    try:
        raise ConnectionResetError("client closed SSE")
    except ConnectionResetError:
        ui_server.server.handle_error(None, ("127.0.0.1", 12345))
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err


# --------------------------------------------------------------------------- Runs, Metrics, Logs, Tune, Checkpoints, League, Export
def test_disk_run_discovery_and_endpoints(ui_server):
    status, _, data = _http_json(f"{ui_server.url}/api/runs")
    assert status == 200
    runs = {r["id"]: r for r in data["runs"]}
    assert "existing_soccar" in runs
    r = runs["existing_soccar"]
    assert r["mode"] == "soccar"
    assert r["steps"] == 200000
    assert r["sps"] == 260000.0
    assert r["latest_metrics"]["reward"] == pytest.approx(0.42)

    # Metrics from log.csv
    status, _, mdata = _http_json(f"{ui_server.url}/api/runs/existing_soccar/metrics")
    assert status == 200
    assert len(mdata["history"]) == 2
    assert mdata["history"][1]["rollout_ms"] == pytest.approx(190.0)
    assert mdata["history"][1]["update_ms"] == pytest.approx(140.0)
    assert mdata["history"][1]["reward_parts"]["goal"] == pytest.approx(0.75)

    # Logs from train.log
    status, _, ldata = _http_json(f"{ui_server.url}/api/runs/existing_soccar/logs")
    assert status == 200
    assert ldata["lines"] == ["line 1", "line 2", "line 3"]

    # League
    status, _, league = _http_json(f"{ui_server.url}/api/runs/existing_soccar/league")
    assert status == 200
    assert len(league["elo_history"]) == 2
    assert league["matchups"][0]["winrate"] == pytest.approx(0.68)

    # Checkpoints (merged with league Elo & eval)
    status, _, ckpts = _http_json(f"{ui_server.url}/api/runs/existing_soccar/checkpoints")
    assert status == 200
    assert len(ckpts["checkpoints"]) == 1
    ck = ckpts["checkpoints"][0]
    assert ck["name"] == "ckpt_200.pt"
    assert ck["step"] == 200
    assert ck["size_mb"] > 0
    assert ck["elo"] == pytest.approx(1125.5)
    assert ck["eval"]["goals_for"] == pytest.approx(3.2)

    # RLBot v5 zip export!
    status, headers, raw_zip = _http_request(
        f"{ui_server.url}/api/runs/existing_soccar/export_rlbot",
        method="POST",
        body={"checkpoint": "ckpt_200.pt"},
    )
    assert status == 200
    assert "application/zip" in headers.get("Content-Type", "")
    with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
        names = set(zf.namelist())
        for required in ("bot.toml", "bot.py", "agent.py", "agent.json", "policy.npz", "loadout.toml", "requirements.txt"):
            assert required in names, f"Missing {required} in RLBot export zip: {names}"
        agent_meta = json.loads(zf.read("agent.json").decode("utf-8"))
        assert agent_meta["norm"] == "rmsnorm"
        assert agent_meta["obs"] == "default"

    # Path traversal blocked on export_rlbot
    status, _, _ = _http_json(
        f"{ui_server.url}/api/runs/existing_soccar/export_rlbot",
        method="POST",
        body={"checkpoint": "../outside.pt"},
    )
    assert status == 400


def test_empty_league_structure(ui_server):
    empty_run = ui_server.runs_dir / "no_league_run"
    empty_run.mkdir(parents=True, exist_ok=True)
    (empty_run / "status.json").write_text('{"status":"idle"}', encoding="utf-8")
    status, _, league = _http_json(f"{ui_server.url}/api/runs/no_league_run/league")
    assert status == 200
    assert league == {"elo_history": [], "matchups": [], "checkpoints": []}


def test_live_run_lifecycle_tune_sse_and_arena_stream(ui_server):
    # 1. Start a managed run
    status, _, started = _http_json(
        f"{ui_server.url}/api/runs/start",
        method="POST",
        body={"name": "live-test", "config": {"mode": "soccar", "sims": 64, "iterations": 200}},
    )
    assert status == 200
    assert started["status"] == "running"
    assert started["pid"] > 0
    run_id = started["id"]

    try:
        # 2. Wait briefly for metrics & arena frames from LiveBridge
        deadline = time.monotonic() + 5.0
        history = []
        while time.monotonic() < deadline:
            _, _, mdata = _http_json(f"{ui_server.url}/api/runs/{run_id}/metrics")
            history = mdata["history"]
            if len(history) >= 2:
                break
            time.sleep(0.1)
        assert len(history) >= 2
        assert history[-1]["step"] >= 2000
        assert history[-1]["reward_parts"]["goal"] == pytest.approx(0.6)

        # 3. Live tune via REST and verify subprocess receives it!
        status, _, tune_res = _http_json(
            f"{ui_server.url}/api/runs/{run_id}/tune",
            method="POST",
            body={
                "lr": 1.25e-4,
                "ent_coef": 0.005,
                "target_entropy": 0.8,
                "reward_weights": {"goal": 12.0, "touch": 0.5},
            },
        )
        assert status == 200
        assert tune_res["ok"] is True
        assert tune_res["applied"]["lr"] == pytest.approx(1.25e-4)
        assert tune_res["applied"]["reward_weights"]["goal"] == pytest.approx(12.0)

        # Verify live_tune.json was written atomically and picked up by subprocess
        tune_file = ui_server.runs_dir / run_id / "live_tune.json"
        assert tune_file.is_file()
        deadline = time.monotonic() + 4.0
        saw_tuned_log = False
        while time.monotonic() < deadline:
            _, _, ldata = _http_json(f"{ui_server.url}/api/runs/{run_id}/logs")
            if any("tuned lr=0.000125" in line for line in ldata["lines"]):
                saw_tuned_log = True
                break
            time.sleep(0.1)
        assert saw_tuned_log, "Subprocess did not pick up live_tune.json update"

        # 4. SSE /api/runs/{id}/stream
        sse_events = _read_sse_events(f"{ui_server.url}/api/runs/{run_id}/stream", count=4, timeout=5.0)
        assert len(sse_events) >= 3
        types = {ev["type"] for ev in sse_events}
        assert "status" in types
        assert "gpu" in types
        assert types & {"metrics", "log"}

        # 5. SSE /api/runs/{id}/arena_stream
        arena_frames = _read_sse_events(f"{ui_server.url}/api/runs/{run_id}/arena_stream", count=2, timeout=5.0)
        assert len(arena_frames) >= 2
        assert arena_frames[0]["mode"] == "soccar"
        assert len(arena_frames[0]["pads"]) == 34
        assert arena_frames[1]["t"] > arena_frames[0]["t"]
    finally:
        # 6. Gracefully stop run
        status, _, stopped = _http_json(f"{ui_server.url}/api/runs/{run_id}/stop", method="POST", body={})
        assert status == 200
        assert stopped == {"id": run_id, "status": "stopped"}


# --------------------------------------------------------------------------- 20 Hz Preview for ALL 6 Modes
@pytest.mark.parametrize("mode", MODES)
def test_preview_all_6_modes(ui_server, mode):
    status, _, started = _http_json(
        f"{ui_server.url}/api/preview/start",
        method="POST",
        body={"mode": mode, "team_size": 2, "mutators": {"infinite_boost": True}},
    )
    assert status == 200
    assert started["mode"] == mode
    assert started["backend"] in ("cuda", "fallback")
    assert started["preview_id"]

    frames = _read_sse_events(f"{ui_server.url}/api/preview/stream", count=3, timeout=4.0)
    assert len(frames) == 3
    for fr in frames:
        assert fr["mode"] == mode
        assert isinstance(fr["t"], (int, float))
        assert len(fr["score"]) == 2
        assert len(fr["ball"]["pos"]) == 3
        assert len(fr["ball"]["vel"]) == 3
        assert "charge" in fr["ball"] and "target_team" in fr["ball"]
        assert len(fr["cars"]) == 4
        c0 = fr["cars"][0]
        for k in ("id", "team", "pos", "vel", "fwd", "up", "boost", "on_ground", "supersonic", "demoed", "powerup", "powerup_active"):
            assert k in c0
        assert len(fr["pads"]) == 34
        if mode == "dropshot":
            assert "tiles" in fr and len(fr["tiles"]) == 140
            assert all(t in (0, 1, 2) for t in fr["tiles"])
    assert frames[-1]["t"] >= frames[0]["t"]

    status, _, stopped = _http_json(f"{ui_server.url}/api/preview/stop", method="POST", body={})
    assert status == 200
    assert stopped["ok"] is True


def test_preview_invalid_mode_returns_400(ui_server):
    status, _, data = _http_json(
        f"{ui_server.url}/api/preview/start",
        method="POST",
        body={"mode": "quidditch"},
    )
    assert status == 400
    assert data["ok"] is False


# --------------------------------------------------------------------------- Benchmark Endpoint
def test_benchmark_endpoints(ui_server):
    status, _, st = _http_json(f"{ui_server.url}/api/benchmark/status")
    assert status == 200
    assert st["status"] == "idle"

    status, _, started = _http_json(
        f"{ui_server.url}/api/benchmark/start",
        method="POST",
        body={"force_micro": True},
    )
    assert status == 200
    assert started["status"] in ("running", "completed")

    deadline = time.monotonic() + 20.0
    final_st = started
    while time.monotonic() < deadline:
        _, _, final_st = _http_json(f"{ui_server.url}/api/benchmark/status")
        if final_st["status"] in ("completed", "failed"):
            break
        time.sleep(0.15)
    assert final_st["status"] == "completed", f"Benchmark failed: {final_st.get('error')}"
    assert len(final_st["results"]) >= 3
    assert len(final_st["output"]) >= 3


# --------------------------------------------------------------------------- LiveBridge Unit & Overhead Tests
def test_live_bridge_overhead_and_apply_tune(tmp_path: Path):
    run_dir = tmp_path / "bench_bridge"
    bridge = LiveBridge(run_dir, arena_hz=20.0)
    try:
        # Warm up
        bridge.emit_metrics(1, {"sps": 100000.0, "reward": 0.5, "entropy": 2.0})
        bridge.poll_tune()

        # Measure 1000 iterations of emit_metrics + poll_tune (no file change)
        t0 = time.perf_counter()
        for i in range(1000):
            bridge.emit_metrics(i, {"sps": 120000.0, "reward": 0.2, "entropy": 2.1, "collect_s": 0.01, "update_s": 0.01})
            assert bridge.poll_tune() is None
        per_iter_ms = ((time.perf_counter() - t0) / 1000.0) * 1000.0
        # Generous CI threshold (< 0.5 ms on Windows NTFS; typically ~0.04 ms)
        assert per_iter_ms < 0.5, f"LiveBridge overhead too high: {per_iter_ms:.3f} ms/iter"

        # Test apply_tune on mock PPO + reward_fn
        lr_tensor = torch.tensor(5e-4)
        mock_ppo = SimpleNamespace(
            cfg=SimpleNamespace(lr=5e-4, ent_coef=0.01, target_entropy=None),
            opt=SimpleNamespace(param_groups=[{"lr": lr_tensor, "is_muon": False}, {"lr": 0.02, "is_muon": True}]),
            _lr=lr_tensor,
        )
        mock_reward = SimpleNamespace(weights={"goal": 5.0, "touch": 0.1})

        LiveBridge.write_tune(run_dir, {"lr": 2e-4, "ent_coef": 0.003, "target_entropy": 0.6, "reward_weights": {"goal": 9.5}})
        applied = bridge.apply_tune(ppo=mock_ppo, reward_fn=mock_reward)
        assert applied is not None
        assert mock_ppo.cfg.lr == pytest.approx(2e-4)
        assert float(mock_ppo._lr.item()) == pytest.approx(2e-4)
        assert mock_ppo.opt.param_groups[1]["lr"] == pytest.approx(0.02)  # Muon group untouched
        assert mock_ppo.cfg.ent_coef == pytest.approx(0.003)
        assert mock_ppo.cfg.target_entropy == pytest.approx(0.6)
        assert mock_reward.weights["goal"] == pytest.approx(9.5)
        assert mock_reward.weights["touch"] == pytest.approx(0.1)
    finally:
        bridge.close()
