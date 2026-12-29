"""EclipseRL v3.0 Web Control Panel backend."""
from .live_bridge import LiveBridge, normalize_metrics_record, state_to_arena_frame
from .runner import (
    MODES,
    VERSION,
    BenchmarkManager,
    PreviewManager,
    RunManager,
    estimate_config,
    get_gpu_stats,
)
from .server import ControlPanelApp, ControlPanelServer, create_server, run_server

__all__ = [
    "MODES",
    "VERSION",
    "LiveBridge",
    "normalize_metrics_record",
    "state_to_arena_frame",
    "RunManager",
    "PreviewManager",
    "BenchmarkManager",
    "estimate_config",
    "get_gpu_stats",
    "ControlPanelApp",
    "ControlPanelServer",
    "create_server",
    "run_server",
]
