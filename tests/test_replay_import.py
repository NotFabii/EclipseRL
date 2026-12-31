"""CPU-CI tests for real Rocket League replay import (eclipse_rl/replay_import.py & tools/import_replays.py)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from eclipse_rl.bc import ReplayDataset
from eclipse_rl.env import DefaultObs, ExtObs, LookupTableAction
from eclipse_rl.replay_import import (
    RRROCKET_INSTALL_URL,
    VALID_FILTER_MODES,
    RrrocketNotFoundError,
    euler_to_forward_up,
    export_bc_dataset,
    export_start_pool,
    frame_event_tags,
    load_replay,
    parse_boxcars_json,
    parse_jsonl_recording,
    quat_to_forward_up,
)
from eclipse_rl.replay_starts import ReplayStartPool
from eclipse_rl.sim import BALL_W, CAR_W, N_PADS, PAD_POSITIONS, State


# ------------------------------------------------------------------------------ synthetic fixture builders
def _yaw_quat(yaw_rad: float) -> dict[str, float]:
    """Unit quaternion for a pure yaw rotation around +Z."""
    half = 0.5 * yaw_rad
    return {"x": 0.0, "y": 0.0, "z": math.sin(half), "w": math.cos(half)}


def _rb_attr(
    loc: tuple[float, float, float],
    vel: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ang: tuple[float, float, float] = (0.0, 0.0, 0.0),
    quat: dict[str, float] | None = None,
    sleeping: bool = False,
) -> dict:
    q = quat if quat is not None else {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}
    return {
        "RigidBody": {
            "sleeping": sleeping,
            "location": {"x": loc[0], "y": loc[1], "z": loc[2]},
            "rotation": q,
            "linear_velocity": None if sleeping else {"x": vel[0], "y": vel[1], "z": vel[2]},
            "angular_velocity": None if sleeping else {"x": ang[0], "y": ang[1], "z": ang[2]},
        }
    }


def _build_synthetic_boxcars_replay() -> dict:
    """Build a realistic boxcars / rrrocket -n JSON replay covering every event filter & skip rule."""
    objects = [
        "Archetypes.Ball.Ball_Default",                        # 0
        "Archetypes.Car.Car_Default",                          # 1
        "TAGame.CarComponent_Boost_TA",                        # 2
        "TAGame.CarComponent_Jump_TA",                         # 3
        "TAGame.CarComponent_Dodge_TA",                        # 4
        "TAGame.PRI_TA",                                       # 5
        "Archetypes.Teams.Team0",                              # 6
        "Archetypes.Teams.Team1",                              # 7
        "TAGame.GameEvent_Soccar_TA",                          # 8
        "TAGame.VehiclePickup_Boost_TA",                       # 9
        "TAGame.RBActor_TA:ReplicatedRBState",                 # 10
        "TAGame.Vehicle_TA:ReplicatedThrottle",                # 11
        "TAGame.Vehicle_TA:ReplicatedSteer",                   # 12
        "TAGame.Vehicle_TA:bReplicatedHandbrake",              # 13
        "TAGame.Vehicle_TA:bDriving",                          # 14
        "Engine.Pawn:PlayerReplicationInfo",                   # 15
        "Engine.PlayerReplicationInfo:Team",                   # 16
        "Engine.PlayerReplicationInfo:PlayerName",             # 17
        "TAGame.CarComponent_TA:Vehicle",                      # 18
        "TAGame.CarComponent_TA:ReplicatedActive",             # 19
        "TAGame.CarComponent_Boost_TA:ReplicatedBoostAmount",  # 20
        "TAGame.GameEvent_Soccar_TA:bRoundActive",             # 21
        "TAGame.GameEvent_TA:ReplicatedGameStateTimeRemaining",# 22
        "TAGame.GameEvent_TA:ReplicatedStateName",             # 23
        "Engine.Actor:bHidden",                                # 24
        "TAGame.VehiclePickup_TA:ReplicatedPickupData",        # 25
    ]
    names = ["Countdown", "Active", "GoalScored", "ReplayPlayback"]
    pad0_xy = PAD_POSITIONS[0].tolist()  # (-3584, 0, 73)

    # Actor IDs
    GE, T0, T1 = 1, 2, 3
    PRI_B, PRI_O = 10, 11
    BALL = 20
    CAR_B, CAR_O = 30, 31
    BOOST_B, BOOST_O = 40, 41
    JUMP_B, JUMP_O = 42, 43
    PAD0 = 50

    frames: list[dict] = []
    dt = 0.25  # 4 Hz synthetic timeline (easy exact timestamps)

    # Frame 0..2: Countdown (t = 0.00, 0.25, 0.50) -> MUST BE SKIPPED
    frames.append({
        "time": 0.0,
        "delta": dt,
        "new_actors": [
            {"actor_id": GE, "object_id": 8},
            {"actor_id": T0, "object_id": 6},
            {"actor_id": T1, "object_id": 7},
            {"actor_id": PRI_B, "object_id": 5},
            {"actor_id": PRI_O, "object_id": 5},
            {"actor_id": BALL, "object_id": 0},
            {"actor_id": CAR_B, "object_id": 1},
            {"actor_id": CAR_O, "object_id": 1},
            {"actor_id": BOOST_B, "object_id": 2},
            {"actor_id": BOOST_O, "object_id": 2},
            {"actor_id": JUMP_B, "object_id": 3},
            {"actor_id": JUMP_O, "object_id": 3},
            {
                "actor_id": PAD0,
                "object_id": 9,
                "initial_trajectory": {"location": {"x": pad0_xy[0], "y": pad0_xy[1], "z": pad0_xy[2]}},
            },
        ],
        "deleted_actors": [],
        "updated_actors": [
            {"actor_id": GE, "object_id": 21, "attribute": {"Boolean": False}},
            {"actor_id": GE, "object_id": 22, "attribute": {"Int": 3}},
            {"actor_id": GE, "object_id": 23, "attribute": {"Int": 0}},  # Countdown
            {"actor_id": PRI_B, "object_id": 16, "attribute": {"ActiveActor": {"active": True, "actor": T0}}},
            {"actor_id": PRI_O, "object_id": 16, "attribute": {"ActiveActor": {"active": True, "actor": T1}}},
            {"actor_id": PRI_B, "object_id": 17, "attribute": {"String": "BlueBot"}},
            {"actor_id": PRI_O, "object_id": 17, "attribute": {"String": "OrangeBot"}},
            {"actor_id": CAR_B, "object_id": 15, "attribute": {"ActiveActor": {"active": True, "actor": PRI_B}}},
            {"actor_id": CAR_O, "object_id": 15, "attribute": {"ActiveActor": {"active": True, "actor": PRI_O}}},
            {"actor_id": BOOST_B, "object_id": 18, "attribute": {"ActiveActor": {"active": True, "actor": CAR_B}}},
            {"actor_id": BOOST_O, "object_id": 18, "attribute": {"ActiveActor": {"active": True, "actor": CAR_O}}},
            {"actor_id": JUMP_B, "object_id": 18, "attribute": {"ActiveActor": {"active": True, "actor": CAR_B}}},
            {"actor_id": JUMP_O, "object_id": 18, "attribute": {"ActiveActor": {"active": True, "actor": CAR_O}}},
            {"actor_id": BOOST_B, "object_id": 20, "attribute": {"Byte": 85}},   # ~33.3 boost
            {"actor_id": BOOST_O, "object_id": 20, "attribute": {"Byte": 85}},
            {"actor_id": BALL, "object_id": 10, "attribute": _rb_attr((0.0, 0.0, 92.75), sleeping=True)},
            {"actor_id": CAR_B, "object_id": 10, "attribute": _rb_attr((0.0, -4608.0, 17.01), quat=_yaw_quat(math.pi / 2))},
            {"actor_id": CAR_O, "object_id": 10, "attribute": _rb_attr((0.0, 4608.0, 17.01), quat=_yaw_quat(-math.pi / 2))},
        ],
    })
    for idx, cd in ((1, 2), (2, 1)):
        frames.append({
            "time": idx * dt,
            "delta": dt,
            "new_actors": [],
            "deleted_actors": [],
            "updated_actors": [
                {"actor_id": GE, "object_id": 22, "attribute": {"Int": cd}},
            ],
        })

    # Frame 3..5: Active Kickoff (t = 0.75, 1.00, 1.25) — ball resting at origin, cars boosting forward
    for idx in range(3, 6):
        upds = [
            {"actor_id": BALL, "object_id": 10, "attribute": _rb_attr((0.0, 0.0, 92.75), (0.0, 0.0, 0.0))},
            {"actor_id": CAR_B, "object_id": 10, "attribute": _rb_attr((0.0, -4200.0 + (idx - 3) * 350.0, 17.01), (0.0, 1400.0, 0.0), quat=_yaw_quat(math.pi / 2))},
            {"actor_id": CAR_O, "object_id": 10, "attribute": _rb_attr((0.0, 4200.0 - (idx - 3) * 350.0, 17.01), (0.0, -1400.0, 0.0), quat=_yaw_quat(-math.pi / 2))},
            {"actor_id": CAR_B, "object_id": 11, "attribute": {"Byte": 255}},  # full throttle
            {"actor_id": CAR_B, "object_id": 12, "attribute": {"Byte": 128}},  # straight
            {"actor_id": CAR_B, "object_id": 14, "attribute": {"Boolean": True}},
            {"actor_id": CAR_O, "object_id": 11, "attribute": {"Byte": 255}},
            {"actor_id": CAR_O, "object_id": 12, "attribute": {"Byte": 128}},
            {"actor_id": CAR_O, "object_id": 14, "attribute": {"Boolean": True}},
            {"actor_id": BOOST_B, "object_id": 19, "attribute": {"Byte": 1}},  # odd = active
            {"actor_id": BOOST_O, "object_id": 19, "attribute": {"Byte": 1}},
        ]
        if idx == 3:
            upds.extend([
                {"actor_id": GE, "object_id": 21, "attribute": {"Boolean": True}},
                {"actor_id": GE, "object_id": 22, "attribute": {"Int": 0}},
                {"actor_id": GE, "object_id": 23, "attribute": {"Int": 1}},  # Active
            ])
        if idx == 5:
            # Pick up big pad 0
            upds.append({"actor_id": PAD0, "object_id": 25, "attribute": {"Pickup": {"instigator": CAR_B, "picked_up": True}}})
            upds.append({"actor_id": BOOST_B, "object_id": 20, "attribute": {"Byte": 255}})
        frames.append({"time": idx * dt, "delta": dt, "new_actors": [], "deleted_actors": [], "updated_actors": upds})

    # Frame 6..8: Aerial (ball z >= 300 uu) + Jump active (t = 1.50, 1.75, 2.00)
    for idx in range(6, 9):
        frames.append({
            "time": idx * dt,
            "delta": dt,
            "new_actors": [],
            "deleted_actors": [],
            "updated_actors": [
                {"actor_id": BALL, "object_id": 10, "attribute": _rb_attr((200.0, 400.0, 580.0 + (idx - 6) * 40.0), (150.0, 600.0, 100.0))},
                {"actor_id": CAR_B, "object_id": 10, "attribute": _rb_attr((100.0, -300.0, 320.0), (100.0, 900.0, 350.0), quat=_yaw_quat(math.pi / 2))},
                {"actor_id": CAR_O, "object_id": 10, "attribute": _rb_attr((-300.0, 1500.0, 17.01), (0.0, -600.0, 0.0), quat=_yaw_quat(-math.pi / 2))},
                {"actor_id": CAR_B, "object_id": 14, "attribute": {"Boolean": False}},
                {"actor_id": JUMP_B, "object_id": 19, "attribute": {"Byte": 1}},
                {"actor_id": BOOST_B, "object_id": 19, "attribute": {"Byte": 1}},
                {"actor_id": BOOST_O, "object_id": 19, "attribute": {"Byte": 0}},
                {"actor_id": CAR_O, "object_id": 13, "attribute": {"Boolean": True}},  # handbrake
            ],
        })

    # Frame 9: Corrupt out-of-bounds frame (t = 2.25) -> MUST BE SKIPPED
    frames.append({
        "time": 9 * dt,
        "delta": dt,
        "new_actors": [],
        "deleted_actors": [],
        "updated_actors": [
            {"actor_id": BALL, "object_id": 10, "attribute": _rb_attr((9999.0, 9999.0, 5000.0), (0.0, 0.0, 0.0))},
        ],
    })

    # Frame 10..12: High-speed shot (||ball_vel|| >= 1500) + Save + Goal lead-up (t = 2.50, 2.75, 3.00)
    # Goal occurs at frame 13 (t = 3.25) -> frames 10..12 are within 3.0s before t=3.25!
    for idx in range(10, 13):
        by = 3400.0 + (idx - 10) * 550.0
        frames.append({
            "time": idx * dt,
            "delta": dt,
            "new_actors": [],
            "deleted_actors": [],
            "updated_actors": [
                {"actor_id": BALL, "object_id": 10, "attribute": _rb_attr((150.0, by, 180.0), (50.0, 2200.0, 40.0))},
                {"actor_id": CAR_B, "object_id": 10, "attribute": _rb_attr((0.0, 1800.0, 17.01), (0.0, 2250.0, 0.0), quat=_yaw_quat(math.pi / 2))},
                {"actor_id": CAR_O, "object_id": 10, "attribute": _rb_attr((100.0, 4650.0, 17.01), (0.0, -400.0, 0.0), quat=_yaw_quat(-math.pi / 2))},
                {"actor_id": CAR_B, "object_id": 14, "attribute": {"Boolean": True}},
                {"actor_id": JUMP_B, "object_id": 19, "attribute": {"Byte": 0}},
                {"actor_id": CAR_O, "object_id": 13, "attribute": {"Boolean": False}},
            ],
        })

    # Frame 13..15: Goal scored + ReplayPlayback (t = 3.25, 3.50, 3.75) -> MUST BE SKIPPED
    frames.append({
        "time": 13 * dt,
        "delta": dt,
        "new_actors": [],
        "deleted_actors": [],
        "updated_actors": [
            {"actor_id": GE, "object_id": 21, "attribute": {"Boolean": False}},
            {"actor_id": GE, "object_id": 23, "attribute": {"Int": 2}},  # GoalScored
            {"actor_id": BALL, "object_id": 24, "attribute": {"Boolean": True}},
        ],
    })
    for idx in (14, 15):
        frames.append({
            "time": idx * dt,
            "delta": dt,
            "new_actors": [],
            "deleted_actors": [],
            "updated_actors": [
                {"actor_id": GE, "object_id": 23, "attribute": {"Int": 3}},  # ReplayPlayback
                {"actor_id": BALL, "object_id": 24, "attribute": {"Boolean": False}},
                {"actor_id": BALL, "object_id": 10, "attribute": _rb_attr((0.0, 3000.0, 400.0), (0.0, 2000.0, 0.0))},
            ],
        })

    return {
        "header_size": 1024,
        "major_version": 868,
        "minor_version": 32,
        "net_version": 10,
        "game_type": "TAGame.Replay_Soccar_TA",
        "properties": {
            "TeamSize": 1,
            "Team0Score": 1,
            "Team1Score": 0,
            "MapName": "Stadium_P",
            "RecordFPS": 30.0,
            "Goals": [{"frame": 13, "PlayerName": "BlueBot", "PlayerTeam": 0}],
            "PlayerStats": [
                {"Name": "BlueBot", "Team": 0, "Score": 100},
                {"Name": "OrangeBot", "Team": 1, "Score": 50},
            ],
        },
        "objects": objects,
        "names": names,
        "network_frames": {"frames": frames},
    }


def _write_synthetic_jsonl_recording(path: Path) -> None:
    """Write a realistic 120 Hz EclipseRL / RLBot .jsonl recording fixture."""
    records = []
    # Countdown frame (skipped)
    records.append({
        "time": 0.0,
        "match_phase": "Countdown",
        "ball": {"pos": [0.0, 0.0, 92.75], "vel": [0.0, 0.0, 0.0]},
        "cars": [
            {"id": 0, "team": 0, "pos": [0.0, -4608.0, 17.01], "vel": [0.0, 0.0, 0.0], "rot": {"pitch": 0.0, "yaw": math.pi / 2, "roll": 0.0}, "boost": 33.0, "controls": [0, 0, 0, 0, 0, 0, 0, 0]},
            {"id": 1, "team": 1, "pos": [0.0, 4608.0, 17.01], "vel": [0.0, 0.0, 0.0], "rot": {"pitch": 0.0, "yaw": -math.pi / 2, "roll": 0.0}, "boost": 33.0, "controls": [0, 0, 0, 0, 0, 0, 0, 0]},
        ],
        "scores": [0, 0],
    })

    # Active frames: 0..2 kickoff, 3..5 aerial, 6..8 save + high_speed + goal_leadup
    specs = [
        # (t, bp, bv, b_car_pos, o_car_pos, b_ctl, o_ctl)
        (0.5, [0.0, 0.0, 92.75], [0.0, 0.0, 0.0], [0.0, -4000.0, 17.01], [0.0, 4000.0, 17.01], [1, 0, 0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0, 1, 0]),
        (0.6, [0.0, 0.0, 92.75], [0.0, 0.0, 0.0], [0.0, -3500.0, 17.01], [0.0, 3500.0, 17.01], [1, 0, 0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0, 1, 0]),
        (1.0, [100.0, 200.0, 450.0], [100.0, 500.0, 200.0], [50.0, -500.0, 280.0], [0.0, 2000.0, 17.01], [1, 0, -1, 0, 0, 1, 1, 0], [1, -1, 0, -1, 0, 0, 0, 1]),
        (1.5, [200.0, 500.0, 620.0], [150.0, 700.0, 50.0], [100.0, -100.0, 420.0], [0.0, 2400.0, 17.01], [1, 0, 0, 0, 1, 0, 1, 0], [1, 0, 0, 0, 0, 0, 0, 0]),
        (3.0, [-150.0, -3600.0, 150.0], [0.0, -1900.0, 0.0], [-100.0, -4500.0, 17.01], [0.0, -1500.0, 17.01], [1, 1, 0, 1, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0, 1, 0]),
        (3.5, [-120.0, -4200.0, 140.0], [0.0, -2100.0, 0.0], [-80.0, -4700.0, 17.01], [0.0, -2200.0, 17.01], [1, 0, 0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 0, 1, 0]),
    ]
    for t, bp, bv, cp_b, cp_o, ctl_b, ctl_o in specs:
        records.append({
            "time": t,
            "match_phase": "Active",
            "ball": {"pos": bp, "vel": bv, "ang": [0.0, 0.0, 0.0]},
            "cars": [
                {
                    "id": 0, "team": "blue", "pos": cp_b, "vel": [0.0, 1200.0, 0.0], "ang": [0.0, 0.0, 0.0],
                    "rot": {"pitch": 0.0, "yaw": math.pi / 2, "roll": 0.0},
                    "boost": 60.0, "on_ground": cp_b[2] < 35.0, "has_flip": True,
                    "controls": ctl_b,
                },
                {
                    "id": 1, "team": "orange", "pos": cp_o, "vel": [0.0, -1200.0, 0.0], "ang": [0.0, 0.0, 0.0],
                    "rot": {"pitch": 0.0, "yaw": -math.pi / 2, "roll": 0.0},
                    "boost": 50.0, "on_ground": True, "has_flip": True,
                    "controls": {
                        "throttle": ctl_o[0], "steer": ctl_o[1], "pitch": ctl_o[2], "yaw": ctl_o[3],
                        "roll": ctl_o[4], "jump": bool(ctl_o[5]), "boost": bool(ctl_o[6]), "handbrake": bool(ctl_o[7]),
                    },
                },
            ],
            "pad_cooldowns": [5.0] + [0.0] * 33,
            "scores": [0, 0],
        })

    # Goal scored frame (t=4.0, skipped from output, marks goal_time=4.0 so t=3.0 and t=3.5 are goal_leadup!)
    records.append({
        "time": 4.0,
        "match_phase": "GoalScored",
        "goal": True,
        "scores": [0, 1],
        "ball": {"pos": [0.0, -5300.0, 150.0], "vel": [0.0, -2000.0, 0.0]},
        "cars": [],
    })
    # Replay frame (skipped)
    records.append({
        "time": 5.0,
        "match_phase": "Replay",
        "scores": [0, 1],
        "ball": {"pos": [0.0, -3000.0, 200.0], "vel": [0.0, -1500.0, 0.0]},
        "cars": [
            {"id": 0, "team": 0, "pos": [0.0, -4500.0, 17.01], "vel": [0.0, 0.0, 0.0]},
            {"id": 1, "team": 1, "pos": [0.0, 4500.0, 17.01], "vel": [0.0, 0.0, 0.0]},
        ],
    })

    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------------------ 1. Orientation & math tests
def test_orientation_conversions_orthonormal_and_consistent():
    # Identity
    f0, u0 = quat_to_forward_up(0.0, 0.0, 0.0, 1.0)
    assert np.allclose(f0, [1.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(u0, [0.0, 0.0, 1.0], atol=1e-6)

    # Pure yaw = +pi/2 faces +Y (Blue attacking direction)
    q = _yaw_quat(math.pi / 2)
    f1, u1 = quat_to_forward_up(q["x"], q["y"], q["z"], q["w"])
    fe, ue = euler_to_forward_up(0.0, math.pi / 2, 0.0)
    assert np.allclose(f1, [0.0, 1.0, 0.0], atol=1e-5)
    assert np.allclose(u1, [0.0, 0.0, 1.0], atol=1e-5)
    assert np.allclose(f1, fe, atol=1e-5)
    assert np.allclose(u1, ue, atol=1e-5)

    # Arbitrary unnormalized quaternion -> finite unit orthonormal basis
    fa, ua = quat_to_forward_up(0.3, -0.5, 0.7, 0.9)
    assert math.isclose(float(np.linalg.norm(fa)), 1.0, abs_tol=1e-5)
    assert math.isclose(float(np.linalg.norm(ua)), 1.0, abs_tol=1e-5)
    assert abs(float(np.dot(fa, ua))) < 1e-5

    # Degenerate zero quaternion falls back cleanly without NaN
    fd, ud = quat_to_forward_up(0.0, 0.0, 0.0, 0.0)
    assert np.isfinite(fd).all() and np.isfinite(ud).all()
    assert np.allclose(fd, [1.0, 0.0, 0.0]) and np.allclose(ud, [0.0, 0.0, 1.0])


# ------------------------------------------------------------------------------ 2. Boxcars JSON & JSONL parsing + filtering
def test_parse_boxcars_json_skips_countdown_replay_corrupt_and_tags_events(tmp_path):
    raw = _build_synthetic_boxcars_replay()
    json_path = tmp_path / "match.json"
    json_path.write_text(json.dumps(raw), encoding="utf-8")

    parsed = parse_boxcars_json(json_path)
    assert parsed.team_size == 1
    assert parsed.goal_frames == [13]
    assert len(parsed.goal_times) == 1 and math.isclose(parsed.goal_times[0], 13 * 0.25, abs_tol=1e-6)

    # Expected active frames: 3,4,5 (kickoff), 6,7,8 (aerial), 10,11,12 (save+high_speed+goal_leadup) = 9 frames
    # Frames 0..2 (countdown), 9 (out-of-bounds), 13..15 (goal/replay) MUST be skipped!
    kept_indices = [f.frame_index for f in parsed.frames]
    assert kept_indices == [3, 4, 5, 6, 7, 8, 10, 11, 12]

    # Check car team ordering (Blue=0 first, Orange=1 second) and boost pad pickup on frame 5
    f5 = next(f for f in parsed.frames if f.frame_index == 5)
    assert [c.team for c in f5.cars] == [0, 1]
    assert f5.pads[0] == 0.0 and f5.pad_cooldowns[0] == pytest.approx(10.0, abs=1e-4)
    assert f5.pads[1:].min() == 1.0
    assert f5.cars[0].boost == pytest.approx(100.0, abs=0.5)
    assert f5.cars[0].controls[0] == pytest.approx(1.0, abs=1e-3)  # throttle
    assert f5.cars[0].controls[6] == pytest.approx(1.0, abs=1e-3)  # boost

    # Check pad cooldown ticked down on frame 6 (dt = 0.25)
    f6 = next(f for f in parsed.frames if f.frame_index == 6)
    assert f6.pad_cooldowns[0] == pytest.approx(9.75, abs=1e-4)
    assert f6.cars[0].controls[5] == pytest.approx(1.0, abs=1e-3)  # jump active
    assert f6.cars[1].controls[7] == pytest.approx(1.0, abs=1e-3)  # handbrake active

    # Verify ALL 6 event filters on parsed frames
    tag_hits = {m: 0 for m in VALID_FILTER_MODES}
    for fr in parsed.frames:
        tags = frame_event_tags(fr, goal_times=parsed.goal_times)
        for m, ok in tags.items():
            if ok:
                tag_hits[m] += 1
    assert tag_hits["all"] == 9
    assert tag_hits["kickoff"] == 3      # frames 3, 4, 5
    assert tag_hits["aerial"] == 3       # frames 6, 7, 8
    assert tag_hits["high_speed"] == 3   # frames 10, 11, 12
    assert tag_hits["save"] == 3         # frames 10, 11, 12
    assert tag_hits["goal_leadup"] >= 3  # within 3.0s of t=3.25


def test_parse_jsonl_recording_skips_non_active_and_detects_all_events(tmp_path):
    jsonl_path = tmp_path / "clip.jsonl"
    _write_synthetic_jsonl_recording(jsonl_path)

    parsed = parse_jsonl_recording(jsonl_path)
    assert parsed.team_size == 1
    assert len(parsed.frames) == 6
    assert len(parsed.goal_times) == 1 and math.isclose(parsed.goal_times[0], 4.0, abs_tol=1e-6)

    tag_hits = {m: 0 for m in VALID_FILTER_MODES}
    for fr in parsed.frames:
        tags = frame_event_tags(fr, goal_times=parsed.goal_times)
        for m, ok in tags.items():
            if ok:
                tag_hits[m] += 1

    assert tag_hits["all"] == 6
    assert tag_hits["kickoff"] == 2
    assert tag_hits["aerial"] == 2
    assert tag_hits["high_speed"] == 2
    assert tag_hits["save"] == 2
    assert tag_hits["goal_leadup"] >= 2
    # Pad 0 had cooldown 5.0s -> unavailable
    assert parsed.frames[0].pads[0] == 0.0 and parsed.frames[0].pad_cooldowns[0] == pytest.approx(5.0)


# ------------------------------------------------------------------------------ 3. export_start_pool -> ReplayStartPool
@pytest.mark.parametrize("filter_mode", VALID_FILTER_MODES)
def test_export_start_pool_all_filters_load_into_real_replay_start_pool(tmp_path, filter_mode):
    json_path = tmp_path / "match.json"
    json_path.write_text(json.dumps(_build_synthetic_boxcars_replay()), encoding="utf-8")
    out_npz = tmp_path / f"starts_{filter_mode}.npz"

    summary = export_start_pool(json_path, out_npz, filter_mode=filter_mode, stride=1, max_states=1000)
    assert summary["n_states"] >= 3
    assert summary["n_cars"] == 2
    assert summary["state_dim"] == BALL_W + 2 * CAR_W + N_PADS

    # Load directly into EclipseRL's real ReplayStartPool on CPU
    pool = ReplayStartPool.load(str(out_npz), device="cpu")
    assert len(pool) == summary["n_states"]
    assert pool.n_cars == 2
    assert torch.isfinite(pool.states).all()

    sampled = pool.sample(8, device="cpu")
    assert sampled.shape == (8, BALL_W + 2 * CAR_W + N_PADS)
    st = State.from_tensor(sampled, 2)
    assert (st.team[:, 0] == 0.0).all() and (st.team[:, 1] == 1.0).all()

    # Check filter invariants on exported states
    if filter_mode == "kickoff":
        assert (st.ball_pos[:, :2].abs() < 50.0).all()
        assert (st.ball_vel.norm(dim=-1) < 50.0).all()
    elif filter_mode == "aerial":
        assert (st.ball_pos[:, 2] >= 300.0).all()
    elif filter_mode == "high_speed":
        assert (st.ball_vel.norm(dim=-1) >= 1500.0).all()
    elif filter_mode == "save":
        assert (st.ball_pos[:, 1].abs() >= 3000.0).all()

    # Verify as_starts() builds cleanly on CPU
    starts = pool.as_starts(share=0.5, pool=16)
    built = starts.build(2, "cpu")
    assert built.shape == (16, BALL_W + 2 * CAR_W + N_PADS)


def test_export_start_pool_folder_stride_and_max_states(tmp_path):
    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()
    (replay_dir / "a.json").write_text(json.dumps(_build_synthetic_boxcars_replay()), encoding="utf-8")
    _write_synthetic_jsonl_recording(replay_dir / "b.jsonl")

    out_all = tmp_path / "all.npz"
    res_all = export_start_pool(replay_dir, out_all, filter_mode="all", team_size=1, stride=1)
    assert res_all["files_processed"] == 2
    assert res_all["n_states"] == 9 + 6

    out_capped = tmp_path / "capped.npz"
    res_cap = export_start_pool(replay_dir, out_capped, filter_mode="all", stride=2, max_states=4)
    assert res_cap["n_states"] == 4
    pool = ReplayStartPool.load(str(out_capped), device="cpu")
    assert len(pool) == 4


# ------------------------------------------------------------------------------ 4. export_bc_dataset -> ReplayDataset
@pytest.mark.parametrize("obs_kind", ["default", "ext"])
def test_export_bc_dataset_loads_into_real_replay_dataset(tmp_path, obs_kind):
    replay_dir = tmp_path / "replays"
    replay_dir.mkdir()
    (replay_dir / "match.json").write_text(json.dumps(_build_synthetic_boxcars_replay()), encoding="utf-8")
    _write_synthetic_jsonl_recording(replay_dir / "clip.jsonl")

    out_npz = tmp_path / f"bc_{obs_kind}.npz"
    max_team = 3
    summary = export_bc_dataset(
        replay_dir,
        out_npz,
        obs_kind=obs_kind,
        max_team_size=max_team,
        filter_mode="all",
        stride=1,
        max_samples=10_000,
    )

    expected_obs_dim = (
        ExtObs(max_team_size=max_team, device="cpu").size()
        if obs_kind == "ext"
        else DefaultObs(max_team_size=max_team, device="cpu").size()
    )
    assert summary["obs_dim"] == expected_obs_dim
    assert summary["n_samples"] == (9 + 6) * 2  # 2 cars per frame across both files

    # Load directly into EclipseRL's real ReplayDataset.from_npz on CPU!
    ds = ReplayDataset.from_npz(out_npz, device="cpu")
    assert len(ds) == summary["n_samples"]
    assert ds.obs_size == expected_obs_dim
    assert ds.obs.dtype == torch.float32 and torch.isfinite(ds.obs).all()
    assert ds.actions.dtype == torch.long
    assert int(ds.actions.min()) >= 0 and int(ds.actions.max()) < 90
    assert ds.dones is not None and float(ds.dones.sum()) >= 2.0

    # Verify mapped LookupTableAction rows correspond to actual throttle+boost kickoff controls
    lookup = LookupTableAction(device="cpu")
    kick_act0 = lookup.table[ds.actions[0]]  # first frame blue car had throttle=1, steer=0, boost=1
    assert kick_act0[0].item() == pytest.approx(1.0)
    assert kick_act0[6].item() == pytest.approx(1.0)


def test_export_bc_dataset_exact_obs_parity_with_default_obs(tmp_path):
    jsonl_path = tmp_path / "single.jsonl"
    _write_synthetic_jsonl_recording(jsonl_path)
    out_npz = tmp_path / "bc.npz"

    export_bc_dataset(jsonl_path, out_npz, obs_kind="default", max_team_size=2, filter_mode="all", stride=1)
    ds = ReplayDataset.from_npz(out_npz, device="cpu")

    # Recompute frame 0 manually using DefaultObs(max_team_size=2, device="cpu")
    parsed = parse_jsonl_recording(jsonl_path)
    f0 = parsed.frames[0]
    from eclipse_rl.replay_import import frame_to_state_row

    raw = torch.from_numpy(frame_to_state_row(f0)).unsqueeze(0)
    s0 = State.from_tensor(raw, 2)
    prev0 = torch.zeros(1, 2, 8, dtype=torch.float32)
    expected_obs0 = DefaultObs(max_team_size=2, device="cpu")(s0, prev0, n_blue=1)  # [2, obs_dim]
    assert torch.allclose(ds.obs[:2], expected_obs0, atol=1e-6)


def test_export_bc_dataset_exact_obs_parity_with_ext_obs(tmp_path):
    jsonl_path = tmp_path / "single_ext.jsonl"
    _write_synthetic_jsonl_recording(jsonl_path)
    out_npz = tmp_path / "bc_ext.npz"

    export_bc_dataset(jsonl_path, out_npz, obs_kind="ext", max_team_size=2, filter_mode="all", stride=1)
    ds = ReplayDataset.from_npz(out_npz, device="cpu")

    from eclipse_rl.replay_import import _frames_to_state_and_ext

    parsed = parse_jsonl_recording(jsonl_path)
    s_ext, n_blue = _frames_to_state_and_ext([parsed.frames[0]], "ext")
    prev0 = torch.zeros(1, 2, 8, dtype=torch.float32)
    expected_obs0 = ExtObs(max_team_size=2, device="cpu")(s_ext, prev0, n_blue=n_blue)
    assert torch.allclose(ds.obs[:2], expected_obs0, atol=1e-6)
    # Pad 0 has cooldown 5.0s -> 1 - 5.0 * 0.1 = 0.5 in ExtObs continuous pad slot (index 9 + 8 + 0 = 17)
    assert ds.obs[0, 17].item() == pytest.approx(0.5, abs=1e-5)


def test_boxcars_replicated_boost_struct_and_team_soccar_ta(tmp_path):
    raw = _build_synthetic_boxcars_replay()
    # Replace Archetypes.Teams.Team0/1 with generic TAGame.Team_Soccar_TA + TeamIndex and ReplicatedBoost struct
    raw["objects"][6] = "TAGame.Team_Soccar_TA"
    raw["objects"][7] = "TAGame.Team_Soccar_TA"
    raw["objects"][20] = "TAGame.CarComponent_Boost_TA:ReplicatedBoost"
    raw["objects"].append("Engine.TeamInfo:TeamIndex")
    ti_oid = len(raw["objects"]) - 1

    f0_upds = raw["network_frames"]["frames"][0]["updated_actors"]
    f0_upds.append({"actor_id": 2, "object_id": ti_oid, "attribute": {"Int": 0}})
    f0_upds.append({"actor_id": 3, "object_id": ti_oid, "attribute": {"Int": 1}})
    for fr in raw["network_frames"]["frames"]:
        for u in fr["updated_actors"]:
            if u["object_id"] == 20 and "Byte" in u["attribute"]:
                u["attribute"] = {"ReplicatedBoost": {"grant_count": 1, "boost_amount": u["attribute"]["Byte"]}}

    p = tmp_path / "modern_boxcars.json"
    p.write_text(json.dumps(raw), encoding="utf-8")
    parsed = parse_boxcars_json(p)
    assert len(parsed.frames) == 9
    assert [c.team for c in parsed.frames[0].cars] == [0, 1]
    assert parsed.frames[2].cars[0].boost == pytest.approx(100.0, abs=0.5)


# ------------------------------------------------------------------------------ 5. Raw .replay & missing rrrocket error
def test_raw_replay_without_rrrocket_raises_actionable_error(tmp_path, monkeypatch):
    fake_replay = tmp_path / "ranked_match.replay"
    fake_replay.write_bytes(b"FAKE_REPLAY_BYTES")

    monkeypatch.delenv("RRROCKET_PATH", raising=False)
    monkeypatch.setattr("eclipse_rl.replay_import.shutil.which", lambda _: None)

    with pytest.raises(RrrocketNotFoundError) as exc_info:
        load_replay(fake_replay)
    msg = str(exc_info.value)
    assert RRROCKET_INSTALL_URL in msg
    assert "rrrocket" in msg.lower()
    assert "--rrrocket" in msg


def test_raw_replay_with_mocked_rrrocket_subprocess(tmp_path, monkeypatch):
    fake_replay = tmp_path / "ranked_match.replay"
    fake_replay.write_bytes(b"FAKE_REPLAY_BYTES")
    fake_exe = tmp_path / "rrrocket.exe"
    fake_exe.write_text("stub", encoding="utf-8")

    payload = json.dumps(_build_synthetic_boxcars_replay())
    called_cmd: list[str] = []

    def _fake_run(cmd, **kwargs):
        called_cmd.extend(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")

    monkeypatch.setattr("eclipse_rl.replay_import.subprocess.run", _fake_run)

    out_starts = tmp_path / "from_replay_starts.npz"
    res = export_start_pool(fake_replay, out_starts, stride=1, rrrocket_path=fake_exe)
    assert called_cmd[0] == str(fake_exe.resolve())
    assert "-n" in called_cmd and str(fake_replay) in called_cmd
    assert res["n_states"] == 9
    pool = ReplayStartPool.load(str(out_starts), device="cpu")
    assert len(pool) == 9


# ------------------------------------------------------------------------------ 6. CLI tools/import_replays.py end-to-end
def test_cli_import_replays_end_to_end(tmp_path):
    replay_dir = tmp_path / "in_replays"
    replay_dir.mkdir()
    (replay_dir / "game.json").write_text(json.dumps(_build_synthetic_boxcars_replay()), encoding="utf-8")
    _write_synthetic_jsonl_recording(replay_dir / "clip.jsonl")

    out_starts = tmp_path / "cli_starts.npz"
    out_bc = tmp_path / "cli_bc_ext.npz"
    script = Path(__file__).resolve().parents[1] / "tools" / "import_replays.py"

    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--in", str(replay_dir),
            "--out-starts", str(out_starts),
            "--out-bc", str(out_bc),
            "--filter", "aerial",
            "--obs", "ext",
            "--stride", "1",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "[starts]" in proc.stdout and "[bc]" in proc.stdout

    pool = ReplayStartPool.load(str(out_starts), device="cpu")
    assert len(pool) == 5  # 3 aerial in game.json + 2 aerial in clip.jsonl
    assert (State.from_tensor(pool.states, 2).ball_pos[:, 2] >= 300.0).all()

    ds = ReplayDataset.from_npz(out_bc, device="cpu")
    assert len(ds) == 10  # 5 frames * 2 cars
    assert ds.obs_size == ExtObs(max_team_size=3, device="cpu").size()
    assert int(ds.actions.min()) >= 0 and int(ds.actions.max()) < 90
