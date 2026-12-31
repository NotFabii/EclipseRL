"""CLI entry point for EclipseRL v3.2 Web Control Panel (`python -m eclipse_rl.ui`)."""
from __future__ import annotations

import argparse
import os
from typing import Sequence

from .server import run_server


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="eclipse-ui",
        description="Launch the EclipseRL v3.2 Web Control Panel.",
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    ap.add_argument("--runs-dir", default="runs", help="Directory containing training runs (default: runs)")
    ap.add_argument(
        "--meshes",
        default=os.environ.get("ECLIPSE_MESHES", ""),
        help="Default collision meshes folder (.cmf)",
    )
    ap.add_argument(
        "--custom-css",
        default="",
        help="Optional path to a custom CSS file served live at /api/custom-css",
    )
    ap.add_argument("--no-browser", action="store_true", help="Do not automatically open a web browser")
    args = ap.parse_args(argv)
    run_server(
        host=args.host,
        port=args.port,
        runs_dir=args.runs_dir,
        meshes=args.meshes,
        open_browser=not args.no_browser,
        custom_css=args.custom_css,
    )


if __name__ == "__main__":
    main()
