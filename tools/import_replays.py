"""Import real Rocket League replays (.replay, boxcars/rrrocket .json, or 120 Hz .jsonl)
into EclipseRL ReplayStartPool and Behavioral Cloning ReplayDataset .npz archives.

Examples:
    python tools/import_replays.py --in replays/ --out-starts starts.npz --out-bc bc.npz
    python tools/import_replays.py --in match.json --out-starts aerial_starts.npz --filter aerial --stride 4
    python tools/import_replays.py --in match.replay --out-bc bc_ext.npz --obs ext --rrrocket /path/to/rrrocket
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from eclipse_rl.replay_import import (  # noqa: E402
    VALID_FILTER_MODES,
    VALID_OBS_KINDS,
    export_bc_dataset,
    export_start_pool,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--in",
        dest="inputs",
        nargs="+",
        required=True,
        help="Input replay file(s) or folder(s) (.replay, boxcars/rrrocket .json, or .jsonl)",
    )
    ap.add_argument(
        "--out-starts",
        default=None,
        help="Output .npz path for ReplayStartPool snapshots",
    )
    ap.add_argument(
        "--out-bc",
        default=None,
        help="Output .npz path for Behavioral Cloning ReplayDataset (obs + LookupTableAction indices)",
    )
    ap.add_argument(
        "--filter",
        dest="filter_mode",
        default="all",
        choices=list(VALID_FILTER_MODES),
        help="Event filter mode (default: all)",
    )
    ap.add_argument(
        "--obs",
        dest="obs_kind",
        default="default",
        choices=list(VALID_OBS_KINDS),
        help="Observation builder for --out-bc: default (DefaultObs) or ext (ExtObs)",
    )
    ap.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Frame stride applied to both exports (defaults: 10 for starts, 2 for BC)",
    )
    ap.add_argument(
        "--team-size",
        type=int,
        default=None,
        help="Optional required team size (1, 2, or 3) for --out-starts (auto-inferred if omitted)",
    )
    ap.add_argument(
        "--max-team-size",
        type=int,
        default=3,
        help="Max team size for --out-bc observation padding (default: 3)",
    )
    ap.add_argument(
        "--max-states",
        type=int,
        default=100_000,
        help="Maximum states written to --out-starts (default: 100000)",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=500_000,
        help="Maximum per-car samples written to --out-bc (default: 500000)",
    )
    ap.add_argument(
        "--rrrocket",
        dest="rrrocket_path",
        default=None,
        help="Optional path to the rrrocket CLI executable for parsing raw .replay files",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if not args.out_starts and not args.out_bc:
        ap.error("Specify at least one of --out-starts or --out-bc")

    inputs = args.inputs[0] if len(args.inputs) == 1 else args.inputs

    if args.out_starts:
        st_stride = args.stride if args.stride is not None else 10
        res = export_start_pool(
            inputs,
            args.out_starts,
            filter_mode=args.filter_mode,
            team_size=args.team_size,
            stride=st_stride,
            max_states=args.max_states,
            rrrocket_path=args.rrrocket_path,
        )
        print(
            f"[starts] wrote {res['n_states']} states ({res['n_blue']}v{res['n_orange']}, "
            f"dim={res['state_dim']}, filter={res['filter_mode']}) -> {res['out_npz']}"
        )

    if args.out_bc:
        bc_stride = args.stride if args.stride is not None else 2
        res = export_bc_dataset(
            inputs,
            args.out_bc,
            obs_kind=args.obs_kind,
            max_team_size=args.max_team_size,
            filter_mode=args.filter_mode,
            stride=bc_stride,
            max_samples=args.max_samples,
            rrrocket_path=args.rrrocket_path,
        )
        print(
            f"[bc] wrote {res['n_samples']} samples (obs={res['obs_kind']} dim={res['obs_dim']}, "
            f"filter={res['filter_mode']}) -> {res['out_npz']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
