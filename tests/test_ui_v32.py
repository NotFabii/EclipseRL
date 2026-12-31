"""CPU-safe tests for EclipseRL v3.2 Web Control Panel upgrades.

Covers:
1. Secret MLG RGB Gamer Mode transparent WebP assets & path-traversal protection
2. Custom CSS (`--custom-css` + live reload at `GET /api/custom-css`) & Theme Switcher
3. v3.2 Learner Health (GNS/SNR/Auto-Tuner) metrics preservation
4. `POST /api/analytics/compare` validation, mocked analytics integration & fallback
5. Clean English UI, zero CDNs, zero static gamer asset preloading, zero private leaks
"""
from __future__ import annotations

import json
import re
import sys
import threading
import types
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from eclipse_rl.ui import __main__ as ui_main
from eclipse_rl.ui.server import create_server

_GAMER_ASSETS = (
    "bg_gamer.webp",
    "doge_rgb.webp",
    "nyan_cat.webp",
    "mlg_dew.webp",
    "nacho_chip.webp",
    "pixel_shades.webp",
    "pixel_flame.webp",
)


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


@pytest.fixture
def ui_v32_server(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    css_file = tmp_path / "user_custom.css"
    css_file.write_text(":root { --accent: #ff00aa; }\n", encoding="utf-8")

    server = create_server(
        host="127.0.0.1",
        port=0,
        runs_dir=runs_dir,
        default_meshes="",
        custom_css=css_file,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(
            url=f"http://127.0.0.1:{port}",
            runs_dir=runs_dir,
            css_file=css_file,
            server=server,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


@pytest.fixture
def ui_v32_server_nocss(tmp_path: Path):
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    server = create_server(host="127.0.0.1", port=0, runs_dir=runs_dir, default_meshes="")
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{port}", runs_dir=runs_dir, server=server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


# --------------------------------------------------------------------------- 1. Gamer WebP assets & traversal
def test_gamer_webp_assets_served_and_compact(ui_v32_server):
    gamer_dir = Path(__file__).resolve().parents[1] / "eclipse_rl" / "ui" / "static" / "gamer"
    assert gamer_dir.is_dir(), "Missing eclipse_rl/ui/static/gamer/ directory"

    total_bytes = 0
    for name in _GAMER_ASSETS:
        fp = gamer_dir / name
        assert fp.is_file(), f"Missing gamer asset: {name}"
        raw = fp.read_bytes()
        assert len(raw) > 200, f"Asset suspiciously small: {name}"
        assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP", f"Not a valid WEBP: {name}"
        total_bytes += len(raw)

        # Served via both /gamer/<name> and /static/gamer/<name>
        for route in (f"/gamer/{name}", f"/static/gamer/{name}"):
            status, headers, body = _http_request(f"{ui_v32_server.url}{route}")
            assert status == 200, f"Expected 200 for {route}, got {status}"
            ct = headers.get("Content-Type", headers.get("content-type", ""))
            assert ct == "image/webp", f"Expected image/webp for {route}, got {ct!r}"
            assert body == raw

    assert total_bytes <= 460 * 1024, f"Gamer assets too large: {total_bytes / 1024:.1f} KB (>460 KB)"


@pytest.mark.parametrize(
    "bad_path",
    [
        "/gamer/../../server.py",
        "/static/gamer/../../server.py",
        "/gamer/%2e%2e/%2e%2e/server.py",
        "/gamer/%252e%252e/%252e%252e/server.py",
        "/gamer/..%5c..%5cserver.py",
        "/static/../../pyproject.toml",
    ],
)
def test_static_path_traversal_rejected(ui_v32_server, bad_path: str):
    status, _, _ = _http_request(f"{ui_v32_server.url}{bad_path}")
    assert status == 403, f"Expected 403 Forbidden for {bad_path}, got {status}"


# --------------------------------------------------------------------------- 2. Custom CSS & CLI flag
def test_custom_css_endpoint_live_reload_and_unset(ui_v32_server, ui_v32_server_nocss):
    # Unset -> 200 empty string
    status, headers, raw = _http_request(f"{ui_v32_server_nocss.url}/api/custom-css")
    assert status == 200
    assert "text/css" in headers.get("Content-Type", "")
    assert raw.decode("utf-8") == ""

    # Configured -> serves live CSS text
    status, headers, raw = _http_request(f"{ui_v32_server.url}/api/custom-css")
    assert status == 200
    assert "text/css" in headers.get("Content-Type", "")
    assert "--accent: #ff00aa;" in raw.decode("utf-8")

    # Edit file on disk -> live reload reflects change immediately
    ui_v32_server.css_file.write_text(":root { --accent: #00ff99; --bg: #020308; }\n", encoding="utf-8")
    status, _, raw2 = _http_request(f"{ui_v32_server.url}/api/custom-css")
    assert status == 200
    assert "--accent: #00ff99;" in raw2.decode("utf-8")


def test_cli_custom_css_flag_forwarded(tmp_path: Path):
    css_path = tmp_path / "theme.css"
    css_path.write_text(":root { --accent: #38bdf8; }", encoding="utf-8")
    with mock.patch.object(ui_main, "run_server") as run_mock:
        ui_main.main(["--port", "9999", "--no-browser", "--custom-css", str(css_path)])
    run_mock.assert_called_once()
    _, kwargs = run_mock.call_args
    assert kwargs["custom_css"] == str(css_path)
    assert kwargs["open_browser"] is False
    assert kwargs["port"] == 9999


# --------------------------------------------------------------------------- 3. v3.2 Learner Health / GNS metrics
def test_v32_health_metrics_preserved_on_api(ui_v32_server):
    run_dir = ui_v32_server.runs_dir / "gns_demo_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "step": 250000,
        "sps": 84200,
        "reward": 1.42,
        "entropy": 1.15,
        "kl": 0.012,
        "ev": 0.87,
        "grad_norm": 0.64,
        "signal_share_pct": 61.5,
        "b_crit": 48000,
        "grad_snr": 1.59,
        "weight_norm": 24.8,
        "dormant_frac": 0.032,
        "lr": 0.00025,
        "tuner_events": [{"kind": "lr_adjust", "reason": "kl_target", "lr": 0.00025}],
    }
    (run_dir / "metrics.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps({"status": "running", "mode": "soccar"}), encoding="utf-8")

    status, _, data = _http_json(f"{ui_v32_server.url}/api/runs/gns_demo_run/metrics")
    assert status == 200
    hist = data["history"]
    assert len(hist) == 1
    row = hist[0]
    assert row["signal_share_pct"] == pytest.approx(61.5)
    assert row["b_crit"] == pytest.approx(48000)
    assert row["grad_snr"] == pytest.approx(1.59)
    assert row["weight_norm"] == pytest.approx(24.8)
    assert row["dormant_neurons_pct"] == pytest.approx(3.2)
    assert row["lr"] == pytest.approx(0.00025)
    assert isinstance(row["tuner_events"], list) and len(row["tuner_events"]) == 1


# --------------------------------------------------------------------------- 4. POST /api/analytics/compare
def test_analytics_compare_validation_and_mocked_integration(ui_v32_server, tmp_path: Path):
    url = f"{ui_v32_server.url}/api/analytics/compare"

    # Missing fields -> 400
    status, _, err = _http_json(url, method="POST", body={})
    assert status == 400
    assert err["ok"] is False

    status, _, err = _http_json(url, method="POST", body={"ckpt_a": "only_a.pt"})
    assert status == 400
    assert err["ok"] is False

    # Missing files -> 404
    status, _, err = _http_json(
        url,
        method="POST",
        body={"ckpt_a": str(tmp_path / "missing_a.pt"), "ckpt_b": str(tmp_path / "missing_b.pt")},
    )
    assert status == 404
    assert err["ok"] is False

    # Path traversal in run_id -> 400
    status, _, _ = _http_json(
        url,
        method="POST",
        body={"run_id": "../escape", "ckpt_a": "a.pt", "ckpt_b": "b.pt"},
    )
    assert status == 400

    # Create two dummy checkpoint files
    ckpt_a = tmp_path / "ckpt_100k.pt"
    ckpt_b = tmp_path / "ckpt_500k.pt"
    ckpt_a.write_bytes(b"dummy_a")
    ckpt_b.write_bytes(b"dummy_b")

    # Mock eclipse_rl.analytics.compare_checkpoints matching #102 exact signature & schema
    fake_mod = types.ModuleType("eclipse_rl.analytics")
    captured_kwargs = {}

    def _fake_compare(a: str, b: str, *, mesh_dir=None, n_sims=32, team_size=1, seconds=15.0, seed=0, deterministic=True, record_highlights=False):
        captured_kwargs.update({
            "mesh_dir": mesh_dir,
            "n_sims": n_sims,
            "team_size": team_size,
            "seconds": seconds,
            "seed": seed,
            "deterministic": deterministic,
            "record_highlights": record_highlights,
        })
        return SimpleNamespace(
            to_dict=lambda: {
                "name_a": "ckpt_100k.pt",
                "name_b": "ckpt_500k.pt",
                "head_to_head": {
                    "goals_a": 2,
                    "goals_b": 4,
                    "goal_share_a": 0.333,
                    "goal_share_b": 0.667,
                    "n_sims": n_sims,
                    "seconds": seconds,
                    "seed": seed,
                },
                "goals_a": 2,
                "goals_b": 4,
                "goal_share_a": 0.333,
                "goal_share_b": 0.667,
                "action_agreement_pct": 78.4,
                "mean_policy_kl": 0.0412,
                "kl_samples": 1024,
                "seed": seed,
                "highlights": [],
                "radar_a": {
                    "team": 0,
                    "raw": {"aerial_touch_rate": 0.12},
                    "radar_scores_0_100": {
                        "kickoff_win_rate": 48.0,
                        "aerial_touch_rate": 32.0,
                        "avg_shot_speed_kph": 64.0,
                        "save_rate": 55.0,
                        "boost_efficiency": 60.0,
                        "demo_rate": 22.0,
                        "supersonic_pct": 58.0,
                        "goal_share": 33.3,
                    },
                    "axes": [],
                    "summary": {"overall_score": 46.5},
                    "sample_ticks": 225,
                },
                "radar_b": {
                    "team": 1,
                    "raw": {"aerial_touch_rate": 0.24},
                    "radar_scores_0_100": {
                        "kickoff_win_rate": 62.0,
                        "aerial_touch_rate": 54.0,
                        "avg_shot_speed_kph": 79.0,
                        "save_rate": 71.0,
                        "boost_efficiency": 74.0,
                        "demo_rate": 35.0,
                        "supersonic_pct": 70.0,
                        "goal_share": 66.7,
                    },
                    "axes": [],
                    "summary": {"overall_score": 64.0},
                    "sample_ticks": 225,
                },
                "deltas": {"aerial_touch_rate": 0.12},
                "radar_deltas": {
                    "kickoff_win_rate": 14.0,
                    "aerial_touch_rate": 22.0,
                    "avg_shot_speed_kph": 15.0,
                    "save_rate": 16.0,
                    "boost_efficiency": 14.0,
                    "demo_rate": 13.0,
                    "supersonic_pct": 12.0,
                    "goal_share": 33.4,
                },
            }
        )

    fake_mod.compare_checkpoints = _fake_compare

    import eclipse_rl

    with mock.patch.dict(sys.modules, {"eclipse_rl.analytics": fake_mod}), mock.patch.object(
        eclipse_rl, "analytics", fake_mod, create=True
    ):
        status, _, data = _http_json(
            url,
            method="POST",
            body={"ckpt_a": str(ckpt_a), "ckpt_b": str(ckpt_b), "n_sims": 16, "seconds": 10.0, "seed": 7},
        )
    assert status == 200
    assert data["ok"] is True
    assert data["available"] is True
    assert captured_kwargs["n_sims"] == 16
    assert captured_kwargs["seconds"] == 10.0
    assert captured_kwargs["seed"] == 7
    assert data["action_agreement_pct"] == pytest.approx(78.4)
    assert data["mean_policy_kl"] == pytest.approx(0.0412)
    assert data["kl_samples"] == 1024
    assert len(data["scores_a"]) == 8
    assert len(data["scores_b"]) == 8
    assert data["radar_deltas"]["aerial_touch_rate"] == pytest.approx(22.0)
    assert data["deltas"]["aerial_touch_rate"] == pytest.approx(22.0)

    # Fallback when analytics module is absent -> clean 200 with available=False (no 500 crash)
    with mock.patch.dict(sys.modules, {"eclipse_rl.analytics": None}):
        status, _, fb = _http_json(
            url,
            method="POST",
            body={"ckpt_a": str(ckpt_a), "ckpt_b": str(ckpt_b)},
        )
    assert status == 200
    assert fb["ok"] is True
    assert fb["available"] is False


# --------------------------------------------------------------------------- 5. Static frontend cleanliness & easter-egg rules
def test_frontend_english_no_cdn_and_secret_easter_egg(ui_v32_server):
    static_dir = Path(__file__).resolve().parents[1] / "eclipse_rl" / "ui" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    css = (static_dir / "styles.css").read_text(encoding="utf-8")
    gamer_js = (static_dir / "gamer_mode.js").read_text(encoding="utf-8")
    charts_js = (static_dir / "charts.js").read_text(encoding="utf-8")

    # Zero external CDN URLs in HTML (allow only standard XML SVG namespace xmlns="http://www.w3.org/2000/svg")
    assert not re.findall(r'(?:src|href)\s*=\s*["\']https?://', html, flags=re.IGNORECASE)
    assert "cdn." not in html.lower() and "unpkg.com" not in html.lower() and "jsdelivr" not in html.lower()

    # Zero static .webp references in index.html (0 KB loaded until Gamer Mode activated!)
    assert ".webp" not in html

    # Gamer Mode must NOT be openly listed inside the normal #theme-select dropdown
    sel_start = html.index('id="theme-select"')
    sel_end = html.index("</select>", sel_start)
    theme_dropdown = html[sel_start:sel_end]
    assert "gamer" not in theme_dropdown.lower()
    assert "mlg" not in theme_dropdown.lower()

    # Required v3.2 English UI sections present
    for expected in (
        "Theme &amp; Custom CSS",
        "Safe mode (<code>?nocss=1</code>): Custom CSS disabled",
        "Learner Health &amp; Signal Diagnostics",
        "Signal Share % (GNS)",
        "8-Axis Skill Radar &amp; Checkpoint Diff",
        "gamer_mode.js",
    ):
        assert expected in html, f"Missing expected markup in index.html: {expected}"

    # All required CSS variables present in styles.css & gamer_mode.js
    for var in ("--bg", "--surface", "--surface-2", "--border", "--accent", "--accent-2", "--text", "--text-dim", "--ok", "--warn", "--err"):
        assert var in css, f"Missing CSS variable in styles.css: {var}"
        assert var in gamer_js, f"Missing CSS variable in gamer_mode.js: {var}"

    # All 8 Skill Radar axes present
    for axis_label in ("Kickoff", "Aerials", "Shot Speed", "Saves", "Boost Eff.", "Demos", "Supersonic", "Goal Share"):
        assert axis_label in charts_js

    # Zero German strings & zero private leaks across all edited static files
    combined = "\n".join([html, css, gamer_js, charts_js])
    for forbidden in ("Einstellungen", "Abbrechen", "Vorschau", "Spielfeld", "Rocket-MPO", "Genesis"):
        assert forbidden not in combined, f"Forbidden string found: {forbidden}"
