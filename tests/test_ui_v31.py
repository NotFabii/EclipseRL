"""CPU-safe tests for EclipseRL v3.1 Live 3D Training Stream & UI Launch Controls."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from eclipse_rl.ui.live_bridge import LiveBridge, read_live_frame
from eclipse_rl.ui.runner import RunManager, estimate_config
from eclipse_rl.ui.server import create_server


# --------------------------------------------------------------------------- HTTP helpers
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
    events: list[dict] = []
    req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
    deadline = time.monotonic() + timeout
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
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


def _sample_v31_frame(step: int = 1000, mode: str = "soccar", **overrides) -> dict:
    frame = {
        "ball_pos": [120.5, -450.0, 93.0],
        "ball_vel": [400.0, 650.0, 120.0],
        "cars": [
            {
                "id": 0,
                "team": 0,
                "pos": [-500.0, -1200.0, 17.0],
                "rot": [0.0, 1.57, 0.0],
                "vel": [0.0, 1200.0, 0.0],
                "boost": 64.0,
                "powerup": 3 if mode == "rumble" else 0,
            },
            {
                "id": 1,
                "team": 1,
                "pos": [500.0, 1200.0, 17.0],
                "rot": [0.0, -1.57, 0.0],
                "vel": [0.0, -1100.0, 0.0],
                "boost": 48.0,
                "powerup": 5 if mode == "rumble" else 0,
            },
        ],
        "mode": mode,
        "step": step,
        "time_remaining": 284.5,
        "blue_score": 2,
        "orange_score": 1,
        "is_overtime": False,
    }
    if mode == "dropshot":
        frame["dropshot_tiles"] = [0] * 100 + [1] * 25 + [2] * 15
    frame.update(overrides)
    return frame


# --------------------------------------------------------------------------- Server fixture
@pytest.fixture
def ui_v31_server(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    server = create_server(
        host="127.0.0.1",
        port=0,
        runs_dir=runs_dir,
        default_meshes="C:/fake/meshes",
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{port}", runs_dir=runs_dir, server=server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


# --------------------------------------------------------------------------- 1. LiveBridge.publish_frame tests
def test_live_bridge_publish_frame_atomic_and_read(tmp_path: Path):
    run_dir = tmp_path / "run_atomic"
    assert read_live_frame(run_dir) is None

    bridge = LiveBridge(run_dir, arena_hz=20.0)
    try:
        frame = _sample_v31_frame(
            step=42_000,
            mode="dropshot",
            ball_pos=[torch.tensor(10.0), float("nan"), float("inf")],
            is_overtime=True,
            time_remaining=0.0,
        )
        wrote = bridge.publish_frame(frame)
        assert wrote is True
        assert (run_dir / "live_frame.json").is_file()

        loaded = read_live_frame(run_dir)
        assert loaded is not None
        assert loaded["step"] == 42_000
        assert loaded["mode"] == "dropshot"
        assert loaded["blue_score"] == 2
        assert loaded["orange_score"] == 1
        assert loaded["is_overtime"] is True
        assert loaded["time_remaining"] == 0.0
        assert loaded["ball_pos"] == [10.0, 0.0, 0.0]
        assert len(loaded["dropshot_tiles"]) == 140
        assert len(loaded["cars"]) == 2
        assert "ts" in loaded and isinstance(loaded["ts"], float)
        # Static helper also works
        assert LiveBridge.read_live_frame(run_dir)["step"] == 42_000
        # No leftover .tmp files
        assert not list(run_dir.glob("*.tmp"))
    finally:
        bridge.close()


def test_live_bridge_publish_frame_throttling(tmp_path: Path):
    run_dir = tmp_path / "run_throttle"
    bridge = LiveBridge(run_dir, arena_hz=15.0)
    try:
        # First write always succeeds immediately
        assert bridge.publish_frame(_sample_v31_frame(step=1)) is True
        # Rapid subsequent writes within 1/15s (~66.7ms) are throttled
        assert bridge.publish_frame(_sample_v31_frame(step=2)) is False
        assert bridge.publish_frame(_sample_v31_frame(step=3)) is False
        assert read_live_frame(run_dir)["step"] == 1

        # force=True bypasses throttle
        assert bridge.publish_frame(_sample_v31_frame(step=4), force=True) is True
        assert read_live_frame(run_dir)["step"] == 4

        # After waiting > 1/15s, normal publish succeeds again
        time.sleep(0.08)
        assert bridge.publish_frame(_sample_v31_frame(step=5)) is True
        assert read_live_frame(run_dir)["step"] == 5
    finally:
        bridge.close()


def test_live_bridge_publish_frame_lock_resilience_and_bad_read(tmp_path: Path):
    run_dir = tmp_path / "run_lock"
    bridge = LiveBridge(run_dir, arena_hz=20.0)
    try:
        # Simulate Windows file lock PermissionError during os.replace -> MUST NOT crash!
        with mock.patch("eclipse_rl.ui.live_bridge.os.replace", side_effect=PermissionError("locked by reader")):
            ok = bridge.publish_frame(_sample_v31_frame(step=99), force=True)
            assert ok is False
        # Temp file cleaned up even when replace failed
        assert not list(run_dir.glob("*.tmp"))

        # Corrupt JSON on disk returns None without raising
        (run_dir / "live_frame.json").write_text("{truncated", encoding="utf-8")
        assert read_live_frame(run_dir) is None
    finally:
        bridge.close()


# --------------------------------------------------------------------------- 2. Server /live3d/frame & /live3d SSE tests
def test_live3d_frame_endpoint(ui_v31_server):
    # Unknown run -> 404
    status, _, _ = _http_json(f"{ui_v31_server.url}/api/runs/does_not_exist/live3d/frame")
    assert status == 404

    # Existing run without any frame yet -> 204 No Content
    run_dir = ui_v31_server.runs_dir / "live_run_1"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "status.json").write_text(json.dumps({"status": "running", "mode": "hoops"}), encoding="utf-8")

    status, _, raw = _http_request(f"{ui_v31_server.url}/api/runs/live_run_1/live3d/frame")
    assert status == 204
    assert raw == b""

    # Publish frame -> 200 JSON with exact snapshot
    bridge = LiveBridge(run_dir, arena_hz=20.0)
    try:
        bridge.publish_frame(_sample_v31_frame(step=12345, mode="hoops", blue_score=4, orange_score=3), force=True)
    finally:
        bridge.close()

    status, _, data = _http_json(f"{ui_v31_server.url}/api/runs/live_run_1/live3d/frame")
    assert status == 200
    assert data["step"] == 12345
    assert data["mode"] == "hoops"
    assert data["blue_score"] == 4
    assert data["orange_score"] == 3


def test_live3d_sse_stream_pushes_updates_and_closes_on_stop(ui_v31_server):
    # Unknown run -> 404 before SSE headers
    status, _, _ = _http_json(f"{ui_v31_server.url}/api/runs/missing_run/live3d")
    assert status == 404

    run_dir = ui_v31_server.runs_dir / "sse_live_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    status_path.write_text(json.dumps({"status": "running", "mode": "rumble"}), encoding="utf-8")

    bridge = LiveBridge(run_dir, arena_hz=40.0)
    bridge.publish_frame(_sample_v31_frame(step=100, mode="rumble"), force=True)

    def _producer():
        try:
            for step in (200, 300, 400):
                time.sleep(0.08)
                bridge.publish_frame(
                    _sample_v31_frame(step=step, mode="rumble", time_remaining=max(0.0, 300.0 - step * 0.1)),
                    force=True,
                )
            time.sleep(0.12)
            status_path.write_text(json.dumps({"status": "stopped", "mode": "rumble"}), encoding="utf-8")
        finally:
            bridge.close()

    t = threading.Thread(target=_producer, daemon=True)
    t.start()

    # Collect frames until stream closes cleanly when status becomes "stopped"
    received: list[dict] = []
    req = urllib.request.Request(
        f"{ui_v31_server.url}/api/runs/sse_live_run/live3d?hz=25",
        headers={"Accept": "text/event-stream"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        assert resp.status == 200
        assert "text/event-stream" in resp.headers.get("Content-Type", "")
        while time.monotonic() - t0 < 5.0:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("data:"):
                received.append(json.loads(line[5:].strip()))

    t.join(timeout=2.0)
    steps = [f["step"] for f in received]
    assert len(received) >= 3, f"Expected >=3 streamed frames, got {steps}"
    assert steps[0] == 100
    assert steps[-1] == 400
    assert steps == sorted(steps)
    assert received[-1]["mode"] == "rumble"
    # Verify stream closed promptly after run stopped (not waiting for full 5s timeout)
    assert (time.monotonic() - t0) < 3.5


# --------------------------------------------------------------------------- 3. v3.1 runner.py CLI flag generation
def test_runner_cli_clean_defaults(tmp_path: Path):
    rm = RunManager(tmp_path / "runs", default_meshes="C:/meshes")
    cmd = rm._build_train_cmd(tmp_path / "runs" / "r1", {"mode": "soccar", "sims": 1024}, "C:/meshes")
    cmd_str = " ".join(cmd)
    assert "train.py" in cmd_str
    for absent in ("--arena", "--match-length", "--mode-obs", "--bc-anchor", "--bc-kl-coef", "--preset", "--mode "):
        assert absent not in cmd_str

    # Also verify estimate_config keeps CLI clean with default/zero v3.1 values
    est = estimate_config({
        "mode": "soccar",
        "arena": "",
        "match_length": 0,
        "mode_obs": False,
        "bc_anchor": "",
        "bc_kl_coef": 0.1,
    })
    for absent in ("--arena", "--match-length", "--mode-obs", "--bc-anchor", "--bc-kl-coef", "--preset"):
        assert absent not in est["cli_command"]


def test_runner_cli_all_v31_flags(tmp_path: Path):
    rm = RunManager(tmp_path / "runs", default_meshes="C:/meshes")
    cfg = {
        "mode": "custom",
        "arena": "C:/maps/rings_arena",
        "match_length": 300,
        "mode_obs": True,
        "bc_anchor": "runs/bc/policy_bc.pt",
        "bc_kl_coef": 0.15,
        "sims": 2048,
        "team_size": 2,
    }
    cmd = rm._build_train_cmd(tmp_path / "runs" / "r_v31", cfg, "C:/meshes")

    def _flag_val(flag: str) -> str:
        idx = cmd.index(flag)
        return cmd[idx + 1]

    assert _flag_val("--mode") == "custom"
    assert _flag_val("--arena") == "C:/maps/rings_arena"
    assert _flag_val("--match-length") == "300"
    assert "--mode-obs" in cmd
    assert _flag_val("--bc-anchor") == "runs/bc/policy_bc.pt"
    assert _flag_val("--bc-kl-coef") == "0.15"

    # Matching estimate_config CLI
    est = estimate_config(cfg, default_meshes="C:/meshes")
    cli = est["cli_command"]
    assert "examples/train.py" in cli
    assert "--mode custom" in cli
    assert "--arena C:/maps/rings_arena" in cli
    assert "--match-length 300" in cli
    assert "--mode-obs" in cli
    assert "--bc-anchor runs/bc/policy_bc.pt" in cli
    assert "--bc-kl-coef 0.15" in cli
    assert not any("without a Custom Map Folder" in w for w in est["warnings"])

    # Warning when custom mode lacks --arena
    est_warn = estimate_config({"mode": "custom", "arena": ""})
    assert any("--arena" in w for w in est_warn["warnings"])


def test_runner_cli_starter_bot_presets(tmp_path: Path):
    rm = RunManager(tmp_path / "runs", default_meshes="C:/meshes")

    cmd_fast = rm._build_train_cmd(
        tmp_path / "runs" / "sb_fast",
        {
            "script": "starter_bot",
            "starter_preset": "fast",
            "mode": "rumble",
            "mode_obs": True,
            "match_length": 180,
            "shared_layers": 2,
            "optimizer": "muon",
        },
        "C:/meshes",
    )
    assert any(tok.endswith("starter_bot.py") for tok in cmd_fast)
    assert cmd_fast[cmd_fast.index("--preset") + 1] == "fast"
    assert cmd_fast[cmd_fast.index("--mode") + 1] == "rumble"
    assert "--mode-obs" in cmd_fast
    assert cmd_fast[cmd_fast.index("--match-length") + 1] == "180"
    # train.py-only flags omitted for starter_bot.py
    assert "--shared-layers" not in cmd_fast
    assert "--optimizer" not in cmd_fast

    # Default balanced preset omits --preset to keep CLI clean
    cmd_bal = rm._build_train_cmd(
        tmp_path / "runs" / "sb_bal",
        {"script": "starter_bot", "starter_preset": "balanced"},
        "C:/meshes",
    )
    assert any(tok.endswith("starter_bot.py") for tok in cmd_bal)
    assert "--preset" not in cmd_bal

    est_long = estimate_config({"script": "starter_bot", "starter_preset": "long", "mode": "hoops", "mode_obs": True})
    assert "examples/starter_bot.py" in est_long["cli_command"]
    assert "--preset long" in est_long["cli_command"]
    assert "--mode hoops" in est_long["cli_command"]
    assert "--mode-obs" in est_long["cli_command"]


def test_custom_mode_preview_and_static_ui_english(ui_v31_server):
    # Custom mode preview works over SSE
    status, _, started = _http_json(
        f"{ui_v31_server.url}/api/preview/start",
        method="POST",
        body={"mode": "custom", "team_size": 1},
    )
    assert status == 200
    assert started["mode"] == "custom"
    frames = _read_sse_events(f"{ui_v31_server.url}/api/preview/stream", count=2, timeout=4.0)
    assert len(frames) == 2
    assert frames[0]["mode"] == "custom"
    _http_json(f"{ui_v31_server.url}/api/preview/stop", method="POST", body={})

    # Verify real static index.html & JS contain v3.1 English UI labels and zero German strings
    status, _, raw_html = _http_request(f"{ui_v31_server.url}/")
    assert status == 200
    html = raw_html.decode("utf-8")
    for expected in (
        "Live Training",
        "Checkpoint Playback",
        "Custom Map Folder",
        "Match Clock",
        "Mode-Specific Obs",
        "Behavioral Cloning Anchor",
        "Starter Bot",
    ):
        assert expected in html, f"Missing expected English label in index.html: {expected}"

    for forbidden_german in ("Einstellungen", "Starten", "Abbrechen", "Vorschau", "Spielfeld", "Uhrzeit"):
        assert forbidden_german not in html
