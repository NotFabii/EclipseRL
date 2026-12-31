"""EclipseRL v3.2 Web Control Panel HTTP + SSE server (Python stdlib only)."""
from __future__ import annotations

import importlib
import inspect
import json
import math
import mimetypes
import os
import queue
import sys
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .live_bridge import normalize_metrics_record
from .runner import (
    MODES,
    VERSION,
    BenchmarkManager,
    PreviewManager,
    RunManager,
    estimate_config,
    get_gpu_stats,
)
from .studio import (
    StudioStore,
    generate_reward_code,
    generate_state_code,
    sample_state_recipe,
    test_reward_recipe,
)

_STATIC_DEFAULT = Path(__file__).resolve().parent / "static"

_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".wasm": "application/wasm",
}


_V32_HEALTH_SCALAR_KEYS = (
    "signal_share_pct",
    "b_crit",
    "b_simple",
    "grad_snr",
    "weight_norm",
    "dormant_frac",
    "dormant_neurons_pct",
    "lr",
    "approx_kl",
    "kl",
    "kl_target",
    "critic_lr",
)

_RADAR_AXES = [
    ("kickoff_win_rate", "Kickoff"),
    ("aerial_touch_rate", "Aerials"),
    ("avg_shot_speed_kph", "Shot Speed"),
    ("save_rate", "Saves"),
    ("boost_efficiency", "Boost Eff."),
    ("demo_rate", "Demos"),
    ("supersonic_pct", "Supersonic"),
    ("goal_share", "Goal Share"),
]


def _merge_v32_health_fields(rec: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    """Preserve optional v3.2 learner health, GNS/SNR, and auto-tuner fields on a metrics record."""
    if not isinstance(raw, dict):
        return rec
    for key in _V32_HEALTH_SCALAR_KEYS:
        if key in raw and raw[key] is not None and raw[key] != "":
            try:
                val = float(raw[key])
                if not (math.isnan(val) or math.isinf(val)):
                    rec[key] = val
            except (TypeError, ValueError):
                pass
    if "b_crit" not in rec and "b_simple" in rec:
        rec["b_crit"] = rec["b_simple"]
    if "dormant_neurons_pct" not in rec and "dormant_frac" in rec:
        df = rec["dormant_frac"]
        rec["dormant_neurons_pct"] = df * 100.0 if df <= 1.0 else df
    for ev_key in ("tuner_events", "auto_tuner_events"):
        ev = raw.get(ev_key)
        if isinstance(ev, list):
            rec["tuner_events"] = ev[-20:]
            break
    return rec


def _extract_radar_scores(report: Any) -> dict[str, float]:
    """Extract normalized 0..100 scores keyed by canonical axis names from a SkillRadarReport or dict."""
    if report is None:
        return {}
    if hasattr(report, "to_dict") and callable(report.to_dict):
        report = report.to_dict()
    if not isinstance(report, dict):
        return {}
    scores_src = (
        report.get("radar_scores_0_100")
        or report.get("scores")
        or report.get("radar")
        or report
    )
    out: dict[str, float] = {}
    if isinstance(scores_src, dict):
        for axis_key, label in _RADAR_AXES:
            val = scores_src.get(axis_key)
            if val is None:
                val = scores_src.get(label)
            if val is not None:
                try:
                    fv = float(val)
                    if not (math.isnan(fv) or math.isinf(fv)):
                        out[axis_key] = round(max(0.0, min(100.0, fv)), 2)
                except (TypeError, ValueError):
                    pass
    return out


class ControlPanelApp:
    """Shared application state for the Control Panel HTTP server."""

    def __init__(
        self,
        runs_dir: str | os.PathLike[str] = "runs",
        default_meshes: str = "",
        static_dir: str | os.PathLike[str] | None = None,
        train_script: str | os.PathLike[str] | None = None,
        custom_css: str | os.PathLike[str] | None = None,
    ):
        self.runs_dir = Path(runs_dir).resolve()
        self.default_meshes = str(default_meshes or "")
        self.static_dir = Path(static_dir).resolve() if static_dir else _STATIC_DEFAULT
        self.custom_css_path: Path | None = Path(custom_css).expanduser().resolve() if custom_css else None
        self.runs = RunManager(self.runs_dir, default_meshes=self.default_meshes, train_script=train_script)
        self.preview = PreviewManager(default_meshes=self.default_meshes)
        self.benchmark = BenchmarkManager(default_meshes=self.default_meshes)
        self.studio = StudioStore(self.runs_dir)
        self.shutdown_event = threading.Event()

    def read_custom_css(self) -> tuple[str, bool]:
        """Read configured ``--custom-css`` file live from disk. Returns ``(css_text, active)``."""
        if self.custom_css_path is None:
            return "", False
        try:
            if self.custom_css_path.is_file():
                return self.custom_css_path.read_text(encoding="utf-8", errors="replace"), True
        except OSError:
            pass
        return "", False

    def resolve_checkpoint_path(self, raw_path: str, run_id: str | None = None) -> Path:
        """Resolve a checkpoint path safely (absolute or relative to a run directory / runs_dir)."""
        text = str(raw_path or "").strip()
        if not text:
            raise ValueError("Checkpoint path must not be empty")
        if "\x00" in text:
            raise ValueError("Invalid checkpoint path")
        p = Path(text)
        if p.is_absolute():
            return p.resolve()
        if run_id:
            if "/" in run_id or "\\" in run_id or ".." in run_id:
                raise ValueError(f"Invalid run_id: {run_id!r}")
            run_root = (self.runs_dir / run_id).resolve()
            try:
                run_root.relative_to(self.runs_dir)
            except ValueError as exc:
                raise ValueError(f"Invalid run_id: {run_id!r}") from exc
            cand = (run_root / text).resolve()
            try:
                cand.relative_to(run_root)
            except ValueError as exc:
                raise ValueError("Checkpoint path escapes run directory") from exc
            if cand.is_file():
                return cand
            cand_ckpt = (run_root / "checkpoints" / text).resolve()
            try:
                cand_ckpt.relative_to(run_root)
            except ValueError:
                pass
            else:
                if cand_ckpt.is_file():
                    return cand_ckpt
            return cand
        cand = (self.runs_dir / text).resolve()
        if cand.is_file():
            return cand
        return p.resolve()

    def get_enriched_metrics(self, run_id: str) -> list[dict[str, Any]]:
        """Return run metrics enriched with optional v3.2 GNS/SNR & auto-tuner fields from metrics.jsonl."""
        history = self.runs.get_metrics(run_id)
        try:
            run_dir = (self.runs_dir / run_id).resolve()
            run_dir.relative_to(self.runs_dir)
        except ValueError:
            return history
        metrics_path = run_dir / "metrics.jsonl"
        if not metrics_path.is_file():
            return history
        raw_rows: list[dict[str, Any]] = []
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            raw_rows.append(obj)
                    except json.JSONDecodeError:
                        continue
        except OSError:
            return history
        if not raw_rows:
            return history
        by_step = {}
        for idx, raw in enumerate(raw_rows):
            step_val = raw.get("step", raw.get("steps", raw.get("iteration", idx)))
            try:
                by_step[int(float(step_val))] = raw
            except (TypeError, ValueError):
                pass
        for idx, rec in enumerate(history):
            raw = by_step.get(rec.get("step"))
            if raw is None and idx < len(raw_rows):
                raw = raw_rows[idx]
            if raw is not None:
                _merge_v32_health_fields(rec, raw)
        return history

    def compare_checkpoints_api(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Compare two checkpoints via ``eclipse_rl.analytics.compare_checkpoints`` when available."""
        raw_a = payload.get("ckpt_a") or payload.get("checkpoint_a") or ""
        raw_b = payload.get("ckpt_b") or payload.get("checkpoint_b") or ""
        run_id = payload.get("run_id") or None
        if not str(raw_a).strip() or not str(raw_b).strip():
            raise ValueError("Both 'ckpt_a' and 'ckpt_b' checkpoint paths are required")

        path_a = self.resolve_checkpoint_path(str(raw_a), run_id=run_id)
        path_b = self.resolve_checkpoint_path(str(raw_b), run_id=run_id)
        if not path_a.is_file():
            raise FileNotFoundError(f"Checkpoint A not found: {raw_a}")
        if not path_b.is_file():
            raise FileNotFoundError(f"Checkpoint B not found: {raw_b}")

        compare_fn = None
        try:
            _analytics_mod = importlib.import_module("eclipse_rl.analytics")
            compare_fn = getattr(_analytics_mod, "compare_checkpoints", None)
        except Exception:
            compare_fn = None

        axes_meta = [{"key": k, "label": lbl} for k, lbl in _RADAR_AXES]

        if callable(compare_fn):
            sig = inspect.signature(compare_fn)
            kwargs: dict[str, Any] = {}
            mesh_val = payload.get("mesh_dir") or payload.get("meshes") or self.default_meshes or None
            opt_candidates = {
                "mesh_dir": mesh_val,
                "meshes": mesh_val,
                "meshes_path": mesh_val,
                "mode": payload.get("mode", "soccar"),
                "team_size": int(payload.get("team_size", 1) or 1),
                "n_sims": int(payload.get("n_sims", 32) or 32),
                "seconds": float(payload.get("seconds", 15.0) or 15.0),
                "seed": int(payload.get("seed", 0) or 0),
                "deterministic": bool(payload.get("deterministic", True)),
                "record_highlights": bool(payload.get("record_highlights", False)),
                "steps": int(payload.get("steps", 600) or 600),
                "n_steps": int(payload.get("steps", 600) or 600),
                "num_steps": int(payload.get("steps", 600) or 600),
            }
            for k, v in opt_candidates.items():
                if k in sig.parameters and v is not None:
                    kwargs[k] = v
            res = compare_fn(str(path_a), str(path_b), **kwargs)
            data = res.to_dict() if hasattr(res, "to_dict") and callable(res.to_dict) else (res if isinstance(res, dict) else {})

            rep_a = data.get("radar_a") or data.get("report_a") or data.get("skill_a") or {}
            rep_b = data.get("radar_b") or data.get("report_b") or data.get("skill_b") or {}
            scores_a = _extract_radar_scores(rep_a)
            scores_b = _extract_radar_scores(rep_b)
            # Prefer radar_deltas (0..100 scale matching radar_scores_0_100), fallback to scores_b - scores_a
            radar_deltas_raw = data.get("radar_deltas") if isinstance(data.get("radar_deltas"), dict) else {}
            deltas: dict[str, float] = {}
            for axis_key, _ in _RADAR_AXES:
                if axis_key in radar_deltas_raw:
                    try:
                        deltas[axis_key] = round(float(radar_deltas_raw[axis_key]), 2)
                        continue
                    except (TypeError, ValueError):
                        pass
                if axis_key in scores_a and axis_key in scores_b:
                    deltas[axis_key] = round(scores_b[axis_key] - scores_a[axis_key], 2)

            h2h = data.get("head_to_head") if isinstance(data.get("head_to_head"), dict) else {}
            goals_a = data.get("goals_a", h2h.get("goals_a"))
            goals_b = data.get("goals_b", h2h.get("goals_b"))
            goal_share_a = data.get("goal_share_a", h2h.get("goal_share_a"))
            agreement = data.get("action_agreement_pct", data.get("agreement_pct"))
            mean_kl = data.get("mean_policy_kl", data.get("policy_kl", data.get("mean_kl")))
            return {
                "ok": True,
                "available": True,
                "ckpt_a": data.get("name_a") or path_a.name,
                "ckpt_b": data.get("name_b") or path_b.name,
                "name_a": data.get("name_a") or path_a.name,
                "name_b": data.get("name_b") or path_b.name,
                "axes": axes_meta,
                "scores_a": scores_a,
                "scores_b": scores_b,
                "radar_a": rep_a,
                "radar_b": rep_b,
                "radar_deltas": deltas,
                "deltas": deltas,
                "raw_deltas": data.get("deltas") if isinstance(data.get("deltas"), dict) else {},
                "action_agreement_pct": None if agreement is None else round(float(agreement), 2),
                "mean_policy_kl": None if mean_kl is None else round(float(mean_kl), 6),
                "kl_samples": data.get("kl_samples"),
                "head_to_head": h2h,
                "goals_a": goals_a,
                "goals_b": goals_b,
                "goal_share_a": goal_share_a,
                "highlights": data.get("highlights"),
                "raw": data,
            }

        # Clean fallback when eclipse_rl.analytics is not yet installed/merged
        return {
            "ok": True,
            "available": False,
            "ckpt_a": path_a.name,
            "ckpt_b": path_b.name,
            "axes": axes_meta,
            "scores_a": {},
            "scores_b": {},
            "deltas": {},
            "action_agreement_pct": None,
            "mean_policy_kl": None,
            "goals_a": None,
            "goals_b": None,
            "goal_share_a": None,
            "message": "eclipse_rl.analytics.compare_checkpoints is not available in this environment.",
        }

    def close(self) -> None:
        self.shutdown_event.set()
        self.preview.stop()
        self.runs.shutdown()


class ControlPanelServer(ThreadingHTTPServer):
    """Threaded HTTP/SSE server with clean daemon threads and shutdown coordination."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], app: ControlPanelApp):
        self.app = app
        super().__init__(server_address, _ControlPanelHandler)

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)

    def shutdown(self) -> None:
        self.app.shutdown_event.set()
        super().shutdown()

    def server_close(self) -> None:
        self.app.close()
        super().server_close()


class _ControlPanelHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def app(self) -> ControlPanelApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quiet per-request stderr noise during normal use / tests unless verbose requested
        if os.environ.get("ECLIPSE_UI_VERBOSE"):
            super().log_message(format, *args)

    # ------------------------------------------------------------------ helpers
    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept, Cache-Control")

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json({"ok": False, "error": message}, status=status)

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length")
        if not length_raw:
            return {}
        try:
            length = int(length_raw)
        except ValueError:
            raise ValueError("Invalid Content-Length header")
        if length <= 0:
            return {}
        if length > 10 * 1024 * 1024:
            raise ValueError("Request body too large")
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _begin_sse(self) -> None:
        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _write_sse(self, data: Any) -> bool:
        try:
            line = f"data: {json.dumps(data, separators=(',', ':'), ensure_ascii=False)}\n\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return False

    def _write_sse_comment(self, text: str = "keepalive") -> bool:
        try:
            self.wfile.write(f": {text}\n\n".encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return False

    # ------------------------------------------------------------------ routing
    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        try:
            if path == "/api/health":
                _, css_active = self.app.read_custom_css()
                self._send_json({
                    "ok": True,
                    "version": VERSION,
                    "gpu": get_gpu_stats(),
                    "modes": list(MODES),
                    "default_meshes": self.app.default_meshes,
                    "custom_css_active": css_active,
                })
                return

            if path == "/api/custom-css":
                css_text, css_active = self.app.read_custom_css()
                body = css_text.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self._send_cors_headers()
                self.send_header("Content-Type", "text/css; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Eclipse-Custom-CSS", "1" if css_active else "0")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                return

            if path == "/api/runs":
                self._send_json({"runs": self.app.runs.list_runs()})
                return

            if path == "/api/preview/stream":
                self._handle_preview_stream()
                return

            if path == "/api/benchmark/status":
                self._send_json(self.app.benchmark.status())
                return

            if path == "/api/studio/catalog":
                self._send_json(self.app.studio.get_catalog())
                return

            if path == "/api/studio/rewards/pool":
                self._send_json({"presets": self.app.studio.list_reward_presets()})
                return

            if path == "/api/studio/states/pool":
                self._send_json({"presets": self.app.studio.list_state_presets()})
                return

            if path.startswith("/api/runs/"):
                rest = path[len("/api/runs/"):].split("/")
                if len(rest) == 2:
                    run_id = urllib.parse.unquote(rest[0])
                    action = rest[1]
                    if action == "metrics":
                        self._send_json({"history": self.app.get_enriched_metrics(run_id)})
                        return
                    if action == "logs":
                        limit = int(query.get("limit", ["500"])[0])
                        self._send_json({"lines": self.app.runs.get_logs(run_id, limit=limit)})
                        return
                    if action == "checkpoints":
                        self._send_json({"checkpoints": self.app.runs.get_checkpoints(run_id)})
                        return
                    if action == "league":
                        self._send_json(self.app.runs.get_league(run_id))
                        return
                    if action == "stream":
                        self._handle_run_stream(run_id)
                        return
                    if action == "arena_stream":
                        self._handle_run_arena_stream(run_id)
                        return
                    if action == "live3d":
                        self._handle_run_live3d_stream(run_id, query)
                        return
                elif len(rest) == 3:
                    run_id = urllib.parse.unquote(rest[0])
                    if rest[1] == "live3d" and rest[2] == "frame":
                        self._handle_run_live3d_frame(run_id)
                        return

            if path.startswith("/api/"):
                self._send_error_json(404, f"Unknown API endpoint: {path}")
                return

            self._serve_static(path)
        except FileNotFoundError as exc:
            self._send_error_json(404, str(exc))
        except ValueError as exc:
            self._send_error_json(400, str(exc))
        except Exception as exc:
            self._send_error_json(500, str(exc))

    def do_POST(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == "/api/estimate":
                res = estimate_config(body, default_meshes=self.app.default_meshes)
                self._send_json(res)
                return

            if path == "/api/runs/start":
                res = self.app.runs.start_run(
                    name=body.get("name"),
                    config=body.get("config"),
                    meshes_path=body.get("meshes_path"),
                )
                self._send_json(res)
                return

            if path == "/api/preview/start":
                res = self.app.preview.start(
                    mode=body.get("mode", "soccar"),
                    team_size=body.get("team_size", 2),
                    mutators=body.get("mutators"),
                    meshes_path=body.get("meshes_path"),
                    n_blue=body.get("n_blue"),
                )
                self._send_json(res)
                return

            if path == "/api/preview/stop":
                self._send_json(self.app.preview.stop())
                return

            if path == "/api/benchmark/start":
                self._send_json(self.app.benchmark.start(body))
                return

            if path == "/api/studio/rewards/pool":
                recipe = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                preset = self.app.studio.save_reward_preset(recipe)
                self._send_json({"ok": True, "preset": preset})
                return

            if path == "/api/studio/rewards/test":
                recipe = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                scenario_id = str(body.get("scenario_id") or "shot_and_goal")
                team_size = int(body.get("team_size", 2) or 2)
                self._send_json(test_reward_recipe(recipe, scenario_id=scenario_id, team_size=team_size))
                return

            if path == "/api/studio/rewards/codegen":
                recipe = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                code = generate_reward_code(recipe)
                self._send_json({"ok": True, "code": code, "valid_syntax": True})
                return

            if path == "/api/studio/states/pool":
                recipe = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                preset = self.app.studio.save_state_preset(recipe)
                self._send_json({"ok": True, "preset": preset})
                return

            if path == "/api/studio/states/sample":
                recipe = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                count = int(body.get("count", 10) or 10)
                team_size = body.get("team_size")
                seed = body.get("seed")
                self._send_json(sample_state_recipe(recipe, count=count, team_size=team_size, seed=seed))
                return

            if path == "/api/studio/states/codegen":
                recipe = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                code = generate_state_code(recipe)
                self._send_json({"ok": True, "code": code, "valid_syntax": True})
                return

            if path == "/api/studio/export_recipe":
                kind = str(body.get("kind") or "")
                name = body.get("name")
                recipe = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                self._send_json(self.app.studio.export_recipe(kind=kind, name=name, recipe=recipe))
                return

            if path == "/api/analytics/compare":
                self._send_json(self.app.compare_checkpoints_api(body))
                return

            if path.startswith("/api/runs/"):
                rest = path[len("/api/runs/"):].split("/")
                if len(rest) == 2:
                    run_id = urllib.parse.unquote(rest[0])
                    action = rest[1]
                    if action == "stop":
                        self._send_json(self.app.runs.stop_run(run_id))
                        return
                    if action == "tune":
                        self._send_json(self.app.runs.tune_run(run_id, body))
                        return
                    if action == "export_rlbot":
                        ckpt = body.get("checkpoint", "")
                        bot_name = body.get("name")
                        zip_name, zip_bytes = self.app.runs.export_rlbot_zip(run_id, ckpt, bot_name=bot_name)
                        self.send_response(HTTPStatus.OK)
                        self._send_cors_headers()
                        self.send_header("Content-Type", "application/zip")
                        self.send_header("Content-Disposition", f'attachment; filename="{zip_name}"')
                        self.send_header("Content-Length", str(len(zip_bytes)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        try:
                            self.wfile.write(zip_bytes)
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                            pass
                        return

            self._send_error_json(404, f"Unknown API endpoint: {path}")
        except FileNotFoundError as exc:
            self._send_error_json(404, str(exc))
        except ValueError as exc:
            self._send_error_json(400, str(exc))
        except Exception as exc:
            self._send_error_json(500, str(exc))

    def do_DELETE(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        try:
            if path.startswith("/api/studio/rewards/pool/"):
                preset_id = urllib.parse.unquote(path[len("/api/studio/rewards/pool/"):]).strip("/")
                if not preset_id or "/" in preset_id:
                    raise ValueError(f"Invalid preset id: {preset_id!r}")
                deleted = self.app.studio.delete_reward_preset(preset_id)
                self._send_json({"ok": True, "deleted": deleted})
                return

            if path.startswith("/api/studio/states/pool/"):
                preset_id = urllib.parse.unquote(path[len("/api/studio/states/pool/"):]).strip("/")
                if not preset_id or "/" in preset_id:
                    raise ValueError(f"Invalid preset id: {preset_id!r}")
                deleted = self.app.studio.delete_state_preset(preset_id)
                self._send_json({"ok": True, "deleted": deleted})
                return

            self._send_error_json(404, f"Unknown API endpoint: {path}")
        except FileNotFoundError as exc:
            self._send_error_json(404, str(exc))
        except ValueError as exc:
            self._send_error_json(400, str(exc))
        except Exception as exc:
            self._send_error_json(500, str(exc))

    # ------------------------------------------------------------------ SSE streams
    def _handle_preview_stream(self) -> None:
        self._begin_sse()
        q, latest = self.app.preview.subscribe()
        try:
            if latest is not None:
                if not self._write_sse(latest):
                    return
            last_ping = time.monotonic()
            while not self.app.shutdown_event.is_set():
                try:
                    frame = q.get(timeout=0.5)
                    if not self._write_sse(frame):
                        break
                    last_ping = time.monotonic()
                except queue.Empty:
                    if time.monotonic() - last_ping >= 5.0:
                        if not self._write_sse_comment("keepalive"):
                            break
                        last_ping = time.monotonic()
        finally:
            self.app.preview.unsubscribe(q)

    def _handle_run_live3d_frame(self, run_id: str) -> None:
        frame = self.app.runs.get_run_live3d_frame(run_id)
        if frame is None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        self._send_json(frame)

    @staticmethod
    def _live3d_sig(frame: dict[str, Any]) -> tuple[Any, ...]:
        score = frame.get("score")
        if isinstance(score, (list, tuple)) and len(score) >= 2:
            score_sig = (score[0], score[1])
        else:
            score_sig = (frame.get("blue_score"), frame.get("orange_score"))
        return (
            frame.get("step"),
            frame.get("ts"),
            frame.get("t"),
            frame.get("mode"),
            score_sig,
        )

    def _handle_run_live3d_stream(self, run_id: str, query: dict[str, list[str]] | None = None) -> None:
        # Validate run exists before sending 200 SSE headers
        initial = self.app.runs.get_run_live3d_frame(run_id)
        hz = 20.0
        if query and "hz" in query:
            try:
                hz = max(5.0, min(30.0, float(query["hz"][0])))
            except (TypeError, ValueError, IndexError):
                hz = 20.0
        poll_interval = 1.0 / hz

        self._begin_sse()
        last_sent_sig: tuple[Any, ...] | None = None
        if initial is not None:
            last_sent_sig = self._live3d_sig(initial)
            if not self._write_sse(initial):
                return

        last_ping = time.monotonic()
        terminal_statuses = ("stopped", "completed", "failed")
        while not self.app.shutdown_event.is_set():
            try:
                frame = self.app.runs.get_run_live3d_frame(run_id)
            except FileNotFoundError:
                break
            if frame is not None:
                sig = self._live3d_sig(frame)
                if sig != last_sent_sig:
                    last_sent_sig = sig
                    if not self._write_sse(frame):
                        break
                    last_ping = time.monotonic()

            run_status = self.app.runs.get_run_status(run_id)
            if run_status in terminal_statuses:
                self._write_sse_comment(f"run {run_status}")
                break

            if time.monotonic() - last_ping >= 5.0:
                if not self._write_sse_comment("keepalive"):
                    break
                last_ping = time.monotonic()
            self.app.shutdown_event.wait(poll_interval)

    def _handle_run_arena_stream(self, run_id: str) -> None:
        # Validate run exists before sending 200 SSE headers
        initial = self.app.runs.get_run_arena_frame(run_id)
        self._begin_sse()
        last_sent_sig: tuple[Any, ...] | None = None
        if initial is not None:
            last_sent_sig = (initial.get("t"), initial.get("mode"), tuple(initial.get("score", [])))
            if not self._write_sse(initial):
                return
        last_ping = time.monotonic()
        while not self.app.shutdown_event.is_set():
            try:
                frame = self.app.runs.get_run_arena_frame(run_id)
            except FileNotFoundError:
                break
            if frame is not None:
                sig = (frame.get("t"), frame.get("mode"), tuple(frame.get("score", [])))
                if sig != last_sent_sig:
                    last_sent_sig = sig
                    if not self._write_sse(frame):
                        break
                    last_ping = time.monotonic()
            if time.monotonic() - last_ping >= 5.0:
                if not self._write_sse_comment("keepalive"):
                    break
                last_ping = time.monotonic()
            self.app.shutdown_event.wait(0.05)

    def _handle_run_stream(self, run_id: str) -> None:
        sub_q, run_dir = self.app.runs.subscribe_run(run_id)
        self._begin_sse()
        try:
            # Initial status + GPU snapshot
            runs_now = {r["id"]: r for r in self.app.runs.list_runs()}
            run_info = runs_now.get(run_id, {"id": run_id, "status": "idle"})
            if not self._write_sse({"type": "status", "payload": run_info}):
                return
            if not self._write_sse({"type": "gpu", "payload": get_gpu_stats()}):
                return

            metrics_path = run_dir / "metrics.jsonl"
            file_offset = 0
            if metrics_path.is_file():
                try:
                    file_offset = metrics_path.stat().st_size
                except OSError:
                    file_offset = 0

            last_gpu = time.monotonic()
            last_ping = time.monotonic()
            while not self.app.shutdown_event.is_set():
                sent_any = False

                # 1. Drain managed subprocess queue (logs / status / stdout-parsed metrics)
                if sub_q is not None:
                    while True:
                        try:
                            ev = sub_q.get_nowait()
                        except queue.Empty:
                            break
                        if not self._write_sse(ev):
                            return
                        sent_any = True

                # 2. Tail metrics.jsonl written by LiveBridge
                if metrics_path.is_file():
                    try:
                        size = metrics_path.stat().st_size
                        if size < file_offset:
                            file_offset = 0
                        if size > file_offset:
                            with open(metrics_path, "r", encoding="utf-8") as f:
                                f.seek(file_offset)
                                chunk = f.read()
                                file_offset = f.tell()
                            for line in chunk.splitlines():
                                line = line.strip()
                                if not line:
                                    continue
                                try:
                                    raw = json.loads(line)
                                    if isinstance(raw, dict):
                                        rec = _merge_v32_health_fields(
                                            normalize_metrics_record(raw.get("step"), raw),
                                            raw,
                                        )
                                        if not self._write_sse({"type": "metrics", "payload": rec}):
                                            return
                                        sent_any = True
                                except json.JSONDecodeError:
                                    continue
                    except OSError:
                        pass

                now = time.monotonic()
                if now - last_gpu >= 2.0:
                    if not self._write_sse({"type": "gpu", "payload": get_gpu_stats()}):
                        return
                    last_gpu = now
                    sent_any = True

                if sent_any:
                    last_ping = now
                elif now - last_ping >= 5.0:
                    if not self._write_sse_comment("keepalive"):
                        return
                    last_ping = now

                self.app.shutdown_event.wait(0.15)
        finally:
            self.app.runs.unsubscribe_run(run_id, sub_q)

    # ------------------------------------------------------------------ static files
    def _serve_static(self, req_path: str) -> None:
        raw_unquoted = urllib.parse.unquote(req_path)
        double_unquoted = urllib.parse.unquote(raw_unquoted)
        if "\x00" in raw_unquoted or "\x00" in double_unquoted or "\\" in raw_unquoted or "\\" in double_unquoted:
            self._send_error_json(403, "Forbidden path")
            return
        parts_check = [p for p in double_unquoted.split("/") if p]
        if any(p == ".." for p in parts_check):
            self._send_error_json(403, "Forbidden path")
            return

        rel = raw_unquoted.lstrip("/")
        if rel.startswith("static/"):
            rel = rel[len("static/"):]
        if not rel or rel.endswith("/"):
            rel = rel + "index.html"
        static_root = self.app.static_dir
        target = (static_root / rel).resolve()
        try:
            target.relative_to(static_root)
        except ValueError:
            self._send_error_json(403, "Forbidden path")
            return

        if target.is_file():
            data = target.read_bytes()
            ctype = _MIME_OVERRIDES.get(target.suffix.lower()) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            cache_hdr = "public, max-age=3600" if target.suffix.lower() in (".webp", ".png", ".jpg", ".jpeg", ".ico") else "no-cache"
            self.send_header("Cache-Control", cache_hdr)
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            return

        if rel == "index.html":
            # Minimal fallback when static frontend is not staged yet
            html = (
                "<!doctype html><html><head><meta charset='utf-8'><title>EclipseRL v3.2 Control Panel</title></head>"
                "<body style='background:#090d16;color:#e2e8f0;font-family:system-ui,sans-serif;padding:2rem'>"
                "<h1>EclipseRL v3.2 Control Panel API</h1>"
                "<p>Backend is running. Place frontend assets in <code>eclipse_rl/ui/static/</code>.</p>"
                "</body></html>"
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            try:
                self.wfile.write(html)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            return

        self._send_error_json(404, f"Static file not found: {req_path}")


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    runs_dir: str | os.PathLike[str] = "runs",
    default_meshes: str = "",
    static_dir: str | os.PathLike[str] | None = None,
    train_script: str | os.PathLike[str] | None = None,
    custom_css: str | os.PathLike[str] | None = None,
) -> ControlPanelServer:
    """Create a configured ``ControlPanelServer`` ready to ``serve_forever()``."""
    app = ControlPanelApp(
        runs_dir=runs_dir,
        default_meshes=default_meshes,
        static_dir=static_dir,
        train_script=train_script,
        custom_css=custom_css,
    )
    return ControlPanelServer((host, int(port)), app)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    runs_dir: str | os.PathLike[str] = "runs",
    meshes: str = "",
    open_browser: bool = True,
    custom_css: str | os.PathLike[str] | None = None,
) -> None:
    """Start the Control Panel server and block until KeyboardInterrupt."""
    server = create_server(
        host=host,
        port=port,
        runs_dir=runs_dir,
        default_meshes=meshes,
        custom_css=custom_css,
    )
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    gpu = get_gpu_stats()
    print(f"EclipseRL v{VERSION} Control Panel running at {url}", flush=True)
    print(f"  GPU:  {gpu['name']} ({gpu['vram_used_mb']}/{gpu['vram_total_mb']} MB, CUDA={gpu['cuda']})", flush=True)
    print(f"  Runs: {server.app.runs_dir}", flush=True)
    if meshes:
        print(f"  Meshes: {meshes}", flush=True)
    if server.app.custom_css_path:
        print(f"  Custom CSS: {server.app.custom_css_path}", flush=True)
    if open_browser:
        try:
            import webbrowser
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down EclipseRL Control Panel...", flush=True)
    finally:
        server.server_close()
