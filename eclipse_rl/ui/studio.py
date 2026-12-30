"""EclipseRL Reward & State Setter Studio backend engine.

Provides:
  - Catalog of real EclipseRL rewards (ConfigurableReward terms + ModeRewards) and state setters
  - Built-in curated reward & state pools + persistent user CRUD (`studio_pool.json`)
  - Recipe compilers (`build_reward_from_recipe`, `build_starts_from_recipe`, `CombinedReward`, `CustomScenarioSetter`)
  - Clean runnable Python code generators (`generate_reward_code`, `generate_state_code`)
  - Live CPU-safe Reward Tester with 8 canonical multi-tick Rocket League scenarios,
    180-degree Blue/Orange symmetry verification, contribution shares, and diagnostic warnings
  - Live CPU-safe 3D State Setter Sampler with bounds, wall-clip, and overlap sanity checks
"""
from __future__ import annotations

import ast
import copy
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import torch

from ..env import BACK_WALL_Y, _pad_mirror_index, sum_terms
from ..fused_v3 import ConfigurableReward, REWARD_TERM_NAMES, RewardWeights
from ..modes_rl import (
    DROPSHOT_MIRROR_INDEX,
    DropshotReward,
    HeatseekerReward,
    HoopsReward,
    RewardFn,
    RumbleReward,
    SnowdayReward,
)
from ..sim import BALL_W, CAR_W, N_PADS, PAD_POSITIONS, State
from ..starts import BALL_RADIUS, CAR_Z, SIDE_WALL_X, SITUATIONS, Situation, Starts, swap_sides

# --------------------------------------------------------------------------- Arena geometry constants
ARENA_HALF_X = float(SIDE_WALL_X)   # 4096.0
ARENA_HALF_Y = float(BACK_WALL_Y)   # 5120.0
ARENA_CEIL_Z = 2044.0
ARENA_CORNER_SUM = 8064.0
GOAL_HALF_X = 893.0
GOAL_Z = 642.775
SOCCAR_BALL_RADIUS = 92.75
GRAVITY_Z = -650.0

ARENA_BOUNDS: dict[str, float] = {
    "half_x": ARENA_HALF_X,
    "half_y": ARENA_HALF_Y,
    "ceil_z": ARENA_CEIL_Z,
    "goal_half_x": GOAL_HALF_X,
    "goal_z": GOAL_Z,
    "ball_radius": SOCCAR_BALL_RADIUS,
}

# Standard Rocket League kickoff spawn points (x, y, yaw_deg) for Blue team
_BLUE_KICKOFF_SLOTS: tuple[tuple[float, float, float], ...] = (
    (-2048.0, -2560.0, 45.0),   # Left diagonal
    (2048.0, -2560.0, 135.0),   # Right diagonal
    (-256.0, -3840.0, 90.0),    # Left off-center
    (256.0, -3840.0, 90.0),     # Right off-center
    (0.0, -4608.0, 90.0),       # Goalie center
)

# --------------------------------------------------------------------------- Reward Catalog
def _ts_zs_params() -> list[dict[str, Any]]:
    return [
        {
            "name": "team_spirit",
            "label": "Team Spirit",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 1.0,
            "step": 0.05,
            "choices": None,
        },
        {
            "name": "zero_sum",
            "label": "Zero Sum",
            "type": "float",
            "default": 0.0,
            "min": 0.0,
            "max": 1.0,
            "step": 0.05,
            "choices": None,
        },
    ]


def _p_float(name: str, label: str, default: float, lo: float, hi: float, step: float = 0.05) -> dict[str, Any]:
    return {
        "name": name,
        "label": label,
        "type": "float",
        "default": float(default),
        "min": float(lo),
        "max": float(hi),
        "step": float(step),
        "choices": None,
    }


def _p_bool(name: str, label: str, default: bool) -> dict[str, Any]:
    return {
        "name": name,
        "label": label,
        "type": "bool",
        "default": bool(default),
        "min": None,
        "max": None,
        "step": None,
        "choices": None,
    }


REWARD_CATALOG: list[dict[str, Any]] = [
    # ---- Core ----
    {
        "id": "goal",
        "name": "Goal Scored",
        "category": "core",
        "description": "Reward granted when your team scores a goal.",
        "default_weight": 10.0,
        "min_weight": -50.0,
        "max_weight": 50.0,
        "step": 0.5,
        "params": _ts_zs_params(),
    },
    {
        "id": "concede",
        "name": "Goal Conceded",
        "category": "core",
        "description": "Penalty applied when your team concedes a goal (use a negative weight).",
        "default_weight": -10.0,
        "min_weight": -50.0,
        "max_weight": 50.0,
        "step": 0.5,
        "params": _ts_zs_params(),
    },
    # ---- Ball ----
    {
        "id": "touch",
        "name": "Ball Touch",
        "category": "ball",
        "description": "Flat reward on every step where the car makes contact with the ball.",
        "default_weight": 1.0,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": _ts_zs_params(),
    },
    {
        "id": "hard_touch",
        "name": "Power Touch",
        "category": "ball",
        "description": "Rewards ball touches scaled by the change in ball velocity (encourages boomers and clears).",
        "default_weight": 1.5,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": _ts_zs_params(),
    },
    {
        "id": "air_touch",
        "name": "Aerial Touch",
        "category": "ball",
        "description": "Rewards touching the ball while airborne (car off the ground).",
        "default_weight": 2.0,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": _ts_zs_params(),
    },
    {
        "id": "ball_to_goal",
        "name": "Ball Velocity to Goal",
        "category": "ball",
        "description": "Dense shaping projecting ball velocity toward the opponent net (normalized by max ball speed).",
        "default_weight": 0.5,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.05,
        "params": _ts_zs_params(),
    },
    # ---- Player ----
    {
        "id": "to_ball",
        "name": "Velocity to Ball",
        "category": "player",
        "description": "Dense shaping rewarding car velocity directed toward the ball.",
        "default_weight": 0.2,
        "min_weight": -5.0,
        "max_weight": 5.0,
        "step": 0.05,
        "params": _ts_zs_params(),
    },
    {
        "id": "face_ball",
        "name": "Face Ball",
        "category": "player",
        "description": "Rewards aligning the car nose direction toward the ball.",
        "default_weight": 0.05,
        "min_weight": -5.0,
        "max_weight": 5.0,
        "step": 0.01,
        "params": _ts_zs_params(),
    },
    {
        "id": "air",
        "name": "Airborne Time",
        "category": "player",
        "description": "Per-step reward while the car is airborne and active.",
        "default_weight": 0.05,
        "min_weight": -5.0,
        "max_weight": 5.0,
        "step": 0.01,
        "params": _ts_zs_params(),
    },
    {
        "id": "boost_pickup",
        "name": "Boost Pickup",
        "category": "player",
        "description": "Rewards positive boost gain from small and big boost pads.",
        "default_weight": 0.5,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.05,
        "params": _ts_zs_params(),
    },
    {
        "id": "boost_held",
        "name": "Boost Conservation",
        "category": "player",
        "description": "Dense shaping proportional to current boost reserve (0..1).",
        "default_weight": 0.05,
        "min_weight": -5.0,
        "max_weight": 5.0,
        "step": 0.01,
        "params": _ts_zs_params(),
    },
    # ---- Combat ----
    {
        "id": "bump",
        "name": "Opponent Bump",
        "category": "combat",
        "description": "Rewards forceful physical bumps inflicted on opponent cars.",
        "default_weight": 1.0,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": _ts_zs_params(),
    },
    {
        "id": "demo",
        "name": "Demolition Inflicted",
        "category": "combat",
        "description": "Rewards demolishing an opponent car at supersonic speed.",
        "default_weight": 3.0,
        "min_weight": -20.0,
        "max_weight": 20.0,
        "step": 0.25,
        "params": _ts_zs_params(),
    },
    {
        "id": "demoed",
        "name": "Demolished Penalty",
        "category": "combat",
        "description": "Penalty applied when the agent gets demolished (use a negative weight).",
        "default_weight": -3.0,
        "min_weight": -20.0,
        "max_weight": 20.0,
        "step": 0.25,
        "params": _ts_zs_params(),
    },
    # ---- Extra Modes ----
    {
        "id": "hoops",
        "name": "Hoops Mode Reward",
        "category": "modes",
        "description": "Composite Hoops reward: rim shots, downward dunks, lifting touches, and hoop goals.",
        "default_weight": 1.0,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": [
            _p_float("w_goal", "Goal Weight", 15.0, 0.0, 50.0, 0.5),
            _p_float("w_rim_shot", "Rim Shot Weight", 0.8, 0.0, 10.0, 0.1),
            _p_float("w_dunk", "Dunk Weight", 1.5, 0.0, 10.0, 0.1),
            _p_float("w_lift_touch", "Lift Touch Weight", 1.2, 0.0, 10.0, 0.1),
            _p_float("w_touch", "Touch Weight", 0.5, 0.0, 10.0, 0.1),
            _p_float("w_vel_to_ball", "Vel to Ball Weight", 0.15, 0.0, 5.0, 0.05),
        ],
    },
    {
        "id": "dropshot",
        "name": "Dropshot Mode Reward",
        "category": "modes",
        "description": "Composite Dropshot reward: opponent tile damage, ball charge tiers, and open-hole drops.",
        "default_weight": 1.0,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": [
            _p_float("w_goal", "Goal Weight", 15.0, 0.0, 50.0, 0.5),
            _p_float("w_tile_damage", "Tile Damage Weight", 0.6, 0.0, 10.0, 0.1),
            _p_float("w_own_tile_damage", "Own Tile Penalty", 0.6, 0.0, 10.0, 0.1),
            _p_float("w_charge", "Ball Charge Weight", 1.0, 0.0, 10.0, 0.1),
            _p_float("w_hole_drop", "Hole Drop Weight", 1.5, 0.0, 10.0, 0.1),
            _p_float("w_touch", "Touch Weight", 0.6, 0.0, 10.0, 0.1),
            _p_float("w_vel_to_ball", "Vel to Ball Weight", 0.15, 0.0, 5.0, 0.05),
        ],
    },
    {
        "id": "rumble",
        "name": "Rumble Mode Reward",
        "category": "modes",
        "description": "Composite Rumble reward: proximity-gated powerup impact, goals, demos, and ball control.",
        "default_weight": 1.0,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": [
            _p_float("w_goal", "Goal Weight", 15.0, 0.0, 50.0, 0.5),
            _p_float("w_ball_to_goal", "Ball to Goal Weight", 0.5, 0.0, 10.0, 0.1),
            _p_float("w_item_impact", "Item Impact Weight", 2.0, 0.0, 10.0, 0.1),
            _p_float("w_touch", "Touch Weight", 0.6, 0.0, 10.0, 0.1),
            _p_float("w_vel_to_ball", "Vel to Ball Weight", 0.15, 0.0, 5.0, 0.05),
            _p_float("w_demo", "Demo Weight", 1.5, 0.0, 10.0, 0.1),
            _p_float("use_window_decay", "Item Window Decay", 0.88, 0.5, 0.99, 0.01),
        ],
    },
    {
        "id": "heatseeker",
        "name": "Heatseeker Mode Reward",
        "category": "modes",
        "description": "Composite Heatseeker reward: high-speed redirects, homing pressure, and goals.",
        "default_weight": 1.0,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": [
            _p_float("w_goal", "Goal Weight", 15.0, 0.0, 50.0, 0.5),
            _p_float("w_touch", "Touch Weight", 0.6, 0.0, 10.0, 0.1),
            _p_float("w_redirect", "Redirect Weight", 2.5, 0.0, 10.0, 0.1),
            _p_float("w_homing", "Homing Pressure", 0.25, 0.0, 5.0, 0.05),
            _p_float("w_ball_to_goal", "Ball to Goal Weight", 0.4, 0.0, 10.0, 0.1),
            _p_float("w_vel_to_ball", "Vel to Ball Weight", 0.12, 0.0, 5.0, 0.02),
        ],
    },
    {
        "id": "snowday",
        "name": "Snowday Mode Reward",
        "category": "modes",
        "description": "Composite Snowday reward: ice-surface puck slide velocity, puck touches, and goals.",
        "default_weight": 1.0,
        "min_weight": -10.0,
        "max_weight": 10.0,
        "step": 0.1,
        "params": [
            _p_float("w_goal", "Goal Weight", 15.0, 0.0, 50.0, 0.5),
            _p_float("w_touch", "Puck Touch Weight", 0.8, 0.0, 10.0, 0.1),
            _p_float("w_slide", "Puck Slide Weight", 0.7, 0.0, 10.0, 0.1),
            _p_float("w_ball_to_goal", "Ball to Goal Weight", 0.35, 0.0, 10.0, 0.05),
            _p_float("w_vel_to_ball", "Vel to Ball Weight", 0.15, 0.0, 5.0, 0.05),
        ],
    },
]

REWARD_CATALOG_MAP: dict[str, dict[str, Any]] = {item["id"]: item for item in REWARD_CATALOG}

_MODE_REWARD_CLASSES: dict[str, type[RewardFn]] = {
    "hoops": HoopsReward,
    "dropshot": DropshotReward,
    "rumble": RumbleReward,
    "heatseeker": HeatseekerReward,
    "snowday": SnowdayReward,
}

# --------------------------------------------------------------------------- Built-in Reward Pool (10 presets)
BUILTIN_REWARD_PRESETS: list[dict[str, Any]] = [
    {
        "id": "starter_balanced_2v2",
        "name": "Starter Balanced 2v2",
        "description": "Well-rounded Soccar shaping combining goals, touches, ball-to-goal pressure, and approach speed.",
        "category": "Core",
        "tags": ["2v2", "balanced", "soccar"],
        "builtin": True,
        "mode": "soccar",
        "components": [
            {"id": "goal", "enabled": True, "weight": 10.0, "params": {"team_spirit": 0.3, "zero_sum": 0.0}},
            {"id": "concede", "enabled": True, "weight": -10.0, "params": {"team_spirit": 0.3, "zero_sum": 0.0}},
            {"id": "touch", "enabled": True, "weight": 1.0, "params": {}},
            {"id": "ball_to_goal", "enabled": True, "weight": 0.5, "params": {}},
            {"id": "to_ball", "enabled": True, "weight": 0.2, "params": {}},
            {"id": "boost_pickup", "enabled": True, "weight": 0.25, "params": {}},
        ],
    },
    {
        "id": "kickoff_first_touch",
        "name": "Kickoff & First Touch",
        "description": "Emphasizes fast kickoff dashes, alignment, first-touch power, and immediate pressure toward goal.",
        "category": "Core",
        "tags": ["kickoff", "1v1", "speed"],
        "builtin": True,
        "mode": "soccar",
        "components": [
            {"id": "goal", "enabled": True, "weight": 10.0, "params": {}},
            {"id": "concede", "enabled": True, "weight": -10.0, "params": {}},
            {"id": "touch", "enabled": True, "weight": 1.5, "params": {}},
            {"id": "hard_touch", "enabled": True, "weight": 2.0, "params": {}},
            {"id": "to_ball", "enabled": True, "weight": 0.35, "params": {}},
            {"id": "face_ball", "enabled": True, "weight": 0.08, "params": {}},
            {"id": "ball_to_goal", "enabled": True, "weight": 0.6, "params": {}},
        ],
    },
    {
        "id": "aerial_mechanics",
        "name": "Aerial & Mechanics",
        "description": "Rewards airborne touches, power hits, and aerial control while preserving scoring objectives.",
        "category": "Mechanics",
        "tags": ["aerial", "power-shot", "mechanics"],
        "builtin": True,
        "mode": "soccar",
        "components": [
            {"id": "goal", "enabled": True, "weight": 12.0, "params": {}},
            {"id": "concede", "enabled": True, "weight": -12.0, "params": {}},
            {"id": "air_touch", "enabled": True, "weight": 3.0, "params": {}},
            {"id": "hard_touch", "enabled": True, "weight": 2.0, "params": {}},
            {"id": "air", "enabled": True, "weight": 0.08, "params": {}},
            {"id": "ball_to_goal", "enabled": True, "weight": 0.6, "params": {}},
            {"id": "boost_held", "enabled": True, "weight": 0.04, "params": {}},
        ],
    },
    {
        "id": "defense_saves",
        "name": "Defense & Saves",
        "description": "High concede penalty with team spirit and strong clearing rewards to prioritize reliable saves.",
        "category": "Defense",
        "tags": ["defense", "saves", "team-spirit"],
        "builtin": True,
        "mode": "soccar",
        "components": [
            {"id": "goal", "enabled": True, "weight": 10.0, "params": {"team_spirit": 0.5, "zero_sum": 0.0}},
            {"id": "concede", "enabled": True, "weight": -15.0, "params": {"team_spirit": 0.5, "zero_sum": 0.0}},
            {"id": "hard_touch", "enabled": True, "weight": 2.2, "params": {}},
            {"id": "ball_to_goal", "enabled": True, "weight": 0.8, "params": {}},
            {"id": "face_ball", "enabled": True, "weight": 0.06, "params": {}},
            {"id": "boost_held", "enabled": True, "weight": 0.05, "params": {}},
        ],
    },
    {
        "id": "boost_demo_aggro",
        "name": "Boost & Demo Aggro",
        "description": "Physical disruptor profile combining bump/demo incentives with boost starvation control.",
        "category": "Defense",
        "tags": ["demo", "bump", "aggro"],
        "builtin": True,
        "mode": "soccar",
        "components": [
            {"id": "goal", "enabled": True, "weight": 10.0, "params": {}},
            {"id": "concede", "enabled": True, "weight": -10.0, "params": {}},
            {"id": "demo", "enabled": True, "weight": 4.0, "params": {}},
            {"id": "demoed", "enabled": True, "weight": -4.0, "params": {}},
            {"id": "bump", "enabled": True, "weight": 1.5, "params": {}},
            {"id": "boost_pickup", "enabled": True, "weight": 0.4, "params": {}},
            {"id": "ball_to_goal", "enabled": True, "weight": 0.4, "params": {}},
        ],
    },
    {
        "id": "hoops_dunk",
        "name": "Hoops Dunk",
        "description": "Vertical Hoops profile targeting rim clears, aerial pops, and downward dunks.",
        "category": "Extra Modes",
        "tags": ["hoops", "dunk", "aerial"],
        "builtin": True,
        "mode": "hoops",
        "components": [
            {
                "id": "hoops",
                "enabled": True,
                "weight": 1.0,
                "params": {
                    "w_goal": 15.0,
                    "w_rim_shot": 0.9,
                    "w_dunk": 1.8,
                    "w_lift_touch": 1.4,
                    "w_touch": 0.5,
                    "w_vel_to_ball": 0.15,
                },
            },
            {"id": "air_touch", "enabled": True, "weight": 1.0, "params": {}},
        ],
    },
    {
        "id": "dropshot_tile_breaker",
        "name": "Dropshot Tile Breaker",
        "description": "Dropshot profile rewarding tile damage, ball charge buildup, and open-hole slams.",
        "category": "Extra Modes",
        "tags": ["dropshot", "tiles", "charge"],
        "builtin": True,
        "mode": "dropshot",
        "components": [
            {
                "id": "dropshot",
                "enabled": True,
                "weight": 1.0,
                "params": {
                    "w_goal": 15.0,
                    "w_tile_damage": 0.8,
                    "w_own_tile_damage": 0.8,
                    "w_charge": 1.2,
                    "w_hole_drop": 1.8,
                    "w_touch": 0.6,
                    "w_vel_to_ball": 0.15,
                },
            },
        ],
    },
    {
        "id": "rumble_powerup_chaos",
        "name": "Rumble Powerup Chaos",
        "description": "Rumble profile emphasizing impactful item activations, follow-up touches, and demolitions.",
        "category": "Extra Modes",
        "tags": ["rumble", "powerups", "chaos"],
        "builtin": True,
        "mode": "rumble",
        "components": [
            {
                "id": "rumble",
                "enabled": True,
                "weight": 1.0,
                "params": {
                    "w_goal": 15.0,
                    "w_ball_to_goal": 0.5,
                    "w_item_impact": 2.4,
                    "w_touch": 0.6,
                    "w_vel_to_ball": 0.15,
                    "w_demo": 1.8,
                    "use_window_decay": 0.88,
                },
            },
        ],
    },
    {
        "id": "heatseeker_redirect",
        "name": "Heatseeker Redirect",
        "description": "Heatseeker profile tuned for high-speed redirects, defensive reads, and homing pressure.",
        "category": "Extra Modes",
        "tags": ["heatseeker", "redirect", "aerial"],
        "builtin": True,
        "mode": "heatseeker",
        "components": [
            {
                "id": "heatseeker",
                "enabled": True,
                "weight": 1.0,
                "params": {
                    "w_goal": 15.0,
                    "w_touch": 0.6,
                    "w_redirect": 2.8,
                    "w_homing": 0.3,
                    "w_ball_to_goal": 0.4,
                    "w_vel_to_ball": 0.12,
                },
            },
        ],
    },
    {
        "id": "snowday_puck",
        "name": "Snowday Puck",
        "description": "Snowday profile emphasizing flat on-ice puck slides, pinch touches, and net pressure.",
        "category": "Extra Modes",
        "tags": ["snowday", "puck", "slide"],
        "builtin": True,
        "mode": "snowday",
        "components": [
            {
                "id": "snowday",
                "enabled": True,
                "weight": 1.0,
                "params": {
                    "w_goal": 15.0,
                    "w_touch": 0.9,
                    "w_slide": 0.85,
                    "w_ball_to_goal": 0.35,
                    "w_vel_to_ball": 0.15,
                },
            },
        ],
    },
]

# --------------------------------------------------------------------------- State Setter Catalog & Pool
CUSTOM_SETTER_DEFAULTS: dict[str, Any] = {
    "ball_x_min": -1500.0,
    "ball_x_max": 1500.0,
    "ball_y_min": -1500.0,
    "ball_y_max": 1500.0,
    "ball_z_min": 93.0,
    "ball_z_max": 800.0,
    "ball_speed_min": 0.0,
    "ball_speed_max": 1500.0,
    "car_blue_x_min": -2000.0,
    "car_blue_x_max": 2000.0,
    "car_blue_y_min": -3500.0,
    "car_blue_y_max": -1000.0,
    "car_blue_z_min": 17.01,
    "car_blue_z_max": 17.01,
    "car_orange_x_min": -2000.0,
    "car_orange_x_max": 2000.0,
    "car_orange_y_min": 1000.0,
    "car_orange_y_max": 3500.0,
    "car_orange_z_min": 17.01,
    "car_orange_z_max": 17.01,
    "car_speed_min": 0.0,
    "car_speed_max": 1400.0,
    "car_boost_min": 33.0,
    "car_boost_max": 100.0,
    "car_yaw_spread": 0.35,
    "face_ball": True,
    "mirror_teams": True,
}

STATE_SETTER_CATALOG: list[dict[str, Any]] = [
    {
        "id": "kickoff",
        "name": "Standard Kickoff",
        "category": "core",
        "description": "Official Rocket League kickoff formations (diagonal, off-center, and goalie spawns) with 33 boost.",
        "default_weight": 40.0,
        "params": [],
    },
    {
        "id": "random",
        "name": "Random State",
        "category": "core",
        "description": "Randomized arena positions, velocities, boost pads, and airborne cars for broad coverage.",
        "default_weight": 20.0,
        "params": [],
    },
    {
        "id": "air",
        "name": "Midfield Aerial",
        "category": "drills",
        "description": "High aerial ball flying through midfield while cars approach from their own halves.",
        "default_weight": 20.0,
        "params": [],
    },
    {
        "id": "wall",
        "name": "Sidewall Roll",
        "category": "drills",
        "description": "Ball rolling up either sidewall with both teams contesting along the wall.",
        "default_weight": 15.0,
        "params": [],
    },
    {
        "id": "shot",
        "name": "Shot & Save",
        "category": "drills",
        "description": "Incoming shot aimed toward the goal mouth with defenders positioned to make a save.",
        "default_weight": 15.0,
        "params": [],
    },
    {
        "id": "dribble",
        "name": "Roof Dribble",
        "category": "drills",
        "description": "Attacker carrying the ball on the roof toward net while opponent shadows on defense.",
        "default_weight": 10.0,
        "params": [],
    },
    {
        "id": "custom",
        "name": "Custom Scenario",
        "category": "custom",
        "description": "Parametric spawn generator with full control over ball/car 3D boxes, velocities, boost, and mirroring.",
        "default_weight": 25.0,
        "params": [
            _p_float("ball_x_min", "Ball X Min", -1500.0, -4500.0, 4500.0, 50.0),
            _p_float("ball_x_max", "Ball X Max", 1500.0, -4500.0, 4500.0, 50.0),
            _p_float("ball_y_min", "Ball Y Min", -1500.0, -5500.0, 5500.0, 50.0),
            _p_float("ball_y_max", "Ball Y Max", 1500.0, -5500.0, 5500.0, 50.0),
            _p_float("ball_z_min", "Ball Z Min", 93.0, 0.0, 2200.0, 20.0),
            _p_float("ball_z_max", "Ball Z Max", 800.0, 0.0, 2200.0, 20.0),
            _p_float("ball_speed_min", "Ball Speed Min", 0.0, 0.0, 4500.0, 50.0),
            _p_float("ball_speed_max", "Ball Speed Max", 1500.0, 0.0, 4500.0, 50.0),
            _p_float("car_blue_x_min", "Blue X Min", -2000.0, -4500.0, 4500.0, 50.0),
            _p_float("car_blue_x_max", "Blue X Max", 2000.0, -4500.0, 4500.0, 50.0),
            _p_float("car_blue_y_min", "Blue Y Min", -3500.0, -5500.0, 5500.0, 50.0),
            _p_float("car_blue_y_max", "Blue Y Max", -1000.0, -5500.0, 5500.0, 50.0),
            _p_float("car_blue_z_min", "Blue Z Min", 17.01, 0.0, 2000.0, 20.0),
            _p_float("car_blue_z_max", "Blue Z Max", 17.01, 0.0, 2000.0, 20.0),
            _p_float("car_orange_x_min", "Orange X Min", -2000.0, -4500.0, 4500.0, 50.0),
            _p_float("car_orange_x_max", "Orange X Max", 2000.0, -4500.0, 4500.0, 50.0),
            _p_float("car_orange_y_min", "Orange Y Min", 1000.0, -5500.0, 5500.0, 50.0),
            _p_float("car_orange_y_max", "Orange Y Max", 3500.0, -5500.0, 5500.0, 50.0),
            _p_float("car_orange_z_min", "Orange Z Min", 17.01, 0.0, 2000.0, 20.0),
            _p_float("car_orange_z_max", "Orange Z Max", 17.01, 0.0, 2000.0, 20.0),
            _p_float("car_speed_min", "Car Speed Min", 0.0, 0.0, 2300.0, 50.0),
            _p_float("car_speed_max", "Car Speed Max", 1400.0, 0.0, 2300.0, 50.0),
            _p_float("car_boost_min", "Car Boost Min", 33.0, 0.0, 100.0, 1.0),
            _p_float("car_boost_max", "Car Boost Max", 100.0, 0.0, 100.0, 1.0),
            _p_float("car_yaw_spread", "Yaw Spread (rad)", 0.35, 0.0, 3.14, 0.05),
            _p_bool("face_ball", "Face Ball", True),
            _p_bool("mirror_teams", "Mirror Teams (180°)", True),
        ],
    },
]

STATE_SETTER_CATALOG_MAP: dict[str, dict[str, Any]] = {item["id"]: item for item in STATE_SETTER_CATALOG}

BUILTIN_STATE_PRESETS: list[dict[str, Any]] = [
    {
        "id": "standard_kickoff",
        "name": "Standard Kickoff",
        "description": "100% regulation kickoff spawns for pure match-start training.",
        "category": "Core",
        "tags": ["kickoff", "standard"],
        "builtin": True,
        "team_size": 2,
        "components": [
            {"id": "kickoff", "enabled": True, "weight": 100.0, "params": {}},
        ],
    },
    {
        "id": "mixed_curriculum_2v2",
        "name": "2v2 Mixed Curriculum",
        "description": "Balanced 2v2 mixture combining kickoffs with aerials, wall plays, shots, and dribbles.",
        "category": "Curriculum",
        "tags": ["2v2", "curriculum", "balanced"],
        "builtin": True,
        "team_size": 2,
        "components": [
            {"id": "kickoff", "enabled": True, "weight": 40.0, "params": {}},
            {"id": "air", "enabled": True, "weight": 20.0, "params": {}},
            {"id": "wall", "enabled": True, "weight": 15.0, "params": {}},
            {"id": "shot", "enabled": True, "weight": 15.0, "params": {}},
            {"id": "dribble", "enabled": True, "weight": 10.0, "params": {}},
        ],
    },
    {
        "id": "aerial_pass_drill",
        "name": "Aerial Pass Drill",
        "description": "High-altitude passes across midfield for fast aerial launch and redirect training.",
        "category": "Drills",
        "tags": ["aerial", "passing", "mechanics"],
        "builtin": True,
        "team_size": 2,
        "components": [
            {"id": "air", "enabled": True, "weight": 60.0, "params": {}},
            {
                "id": "custom",
                "enabled": True,
                "weight": 40.0,
                "params": {
                    **CUSTOM_SETTER_DEFAULTS,
                    "ball_x_min": -1800.0,
                    "ball_x_max": 1800.0,
                    "ball_y_min": -600.0,
                    "ball_y_max": 1600.0,
                    "ball_z_min": 750.0,
                    "ball_z_max": 1450.0,
                    "ball_speed_min": 600.0,
                    "ball_speed_max": 1600.0,
                    "car_blue_x_min": -1800.0,
                    "car_blue_x_max": 1800.0,
                    "car_blue_y_min": -2600.0,
                    "car_blue_y_max": -900.0,
                    "car_orange_x_min": -1800.0,
                    "car_orange_x_max": 1800.0,
                    "car_orange_y_min": 1200.0,
                    "car_orange_y_max": 3400.0,
                    "car_boost_min": 60.0,
                    "car_boost_max": 100.0,
                    "mirror_teams": False,
                },
            },
        ],
    },
    {
        "id": "backboard_defense",
        "name": "Backboard Defense",
        "description": "High pressure shots and backboard clears in the defensive third.",
        "category": "Defense",
        "tags": ["defense", "backboard", "saves"],
        "builtin": True,
        "team_size": 2,
        "components": [
            {"id": "shot", "enabled": True, "weight": 50.0, "params": {}},
            {
                "id": "custom",
                "enabled": True,
                "weight": 50.0,
                "params": {
                    **CUSTOM_SETTER_DEFAULTS,
                    "ball_x_min": -1400.0,
                    "ball_x_max": 1400.0,
                    "ball_y_min": -4400.0,
                    "ball_y_max": -3200.0,
                    "ball_z_min": 650.0,
                    "ball_z_max": 1350.0,
                    "ball_speed_min": 500.0,
                    "ball_speed_max": 1500.0,
                    "car_blue_x_min": -1500.0,
                    "car_blue_x_max": 1500.0,
                    "car_blue_y_min": -4500.0,
                    "car_blue_y_max": -3400.0,
                    "car_orange_x_min": -1800.0,
                    "car_orange_x_max": 1800.0,
                    "car_orange_y_min": -2600.0,
                    "car_orange_y_max": -800.0,
                    "car_boost_min": 40.0,
                    "car_boost_max": 100.0,
                    "mirror_teams": False,
                },
            },
        ],
    },
    {
        "id": "shadow_save_1v1",
        "name": "Shadow Save 1v1",
        "description": "1v1 shadow defense where the defender retreats alongside an attacking striker.",
        "category": "Defense",
        "tags": ["1v1", "shadow", "defense"],
        "builtin": True,
        "team_size": 1,
        "components": [
            {
                "id": "custom",
                "enabled": True,
                "weight": 100.0,
                "params": {
                    **CUSTOM_SETTER_DEFAULTS,
                    "ball_x_min": -1400.0,
                    "ball_x_max": 1400.0,
                    "ball_y_min": -1800.0,
                    "ball_y_max": 200.0,
                    "ball_z_min": 93.0,
                    "ball_z_max": 240.0,
                    "ball_speed_min": 700.0,
                    "ball_speed_max": 1500.0,
                    "car_blue_x_min": -1400.0,
                    "car_blue_x_max": 1400.0,
                    "car_blue_y_min": -3800.0,
                    "car_blue_y_max": -2400.0,
                    "car_orange_x_min": -1400.0,
                    "car_orange_x_max": 1400.0,
                    "car_orange_y_min": 400.0,
                    "car_orange_y_max": 1600.0,
                    "car_speed_min": 700.0,
                    "car_speed_max": 1500.0,
                    "car_boost_min": 35.0,
                    "car_boost_max": 85.0,
                    "mirror_teams": False,
                },
            },
        ],
    },
    {
        "id": "open_net_shot",
        "name": "Open Net Shot",
        "description": "Striker aligned on a rolling ball with defenders displaced out of position.",
        "category": "Drills",
        "tags": ["shooting", "finishing", "striker"],
        "builtin": True,
        "team_size": 2,
        "components": [
            {
                "id": "custom",
                "enabled": True,
                "weight": 100.0,
                "params": {
                    **CUSTOM_SETTER_DEFAULTS,
                    "ball_x_min": -1200.0,
                    "ball_x_max": 1200.0,
                    "ball_y_min": 800.0,
                    "ball_y_max": 2600.0,
                    "ball_z_min": 93.0,
                    "ball_z_max": 350.0,
                    "ball_speed_min": 200.0,
                    "ball_speed_max": 900.0,
                    "car_blue_x_min": -1200.0,
                    "car_blue_x_max": 1200.0,
                    "car_blue_y_min": -600.0,
                    "car_blue_y_max": 500.0,
                    "car_orange_x_min": 1800.0,
                    "car_orange_x_max": 3200.0,
                    "car_orange_y_min": 1600.0,
                    "car_orange_y_max": 3200.0,
                    "car_speed_min": 800.0,
                    "car_speed_max": 1700.0,
                    "car_boost_min": 50.0,
                    "car_boost_max": 100.0,
                    "mirror_teams": False,
                },
            },
        ],
    },
    {
        "id": "wall_setup",
        "name": "Wall Setup",
        "description": "Sidewall rolls and high wall-to-air setups for wall mechanics and clears.",
        "category": "Drills",
        "tags": ["wall", "air-dribble", "clear"],
        "builtin": True,
        "team_size": 2,
        "components": [
            {"id": "wall", "enabled": True, "weight": 60.0, "params": {}},
            {
                "id": "custom",
                "enabled": True,
                "weight": 40.0,
                "params": {
                    **CUSTOM_SETTER_DEFAULTS,
                    "ball_x_min": 3100.0,
                    "ball_x_max": 3700.0,
                    "ball_y_min": -1600.0,
                    "ball_y_max": 1600.0,
                    "ball_z_min": 350.0,
                    "ball_z_max": 950.0,
                    "ball_speed_min": 500.0,
                    "ball_speed_max": 1300.0,
                    "car_blue_x_min": 2100.0,
                    "car_blue_x_max": 3300.0,
                    "car_blue_y_min": -2600.0,
                    "car_blue_y_max": -400.0,
                    "car_orange_x_min": 1200.0,
                    "car_orange_x_max": 3000.0,
                    "car_orange_y_min": 1000.0,
                    "car_orange_y_max": 3000.0,
                    "car_boost_min": 50.0,
                    "car_boost_max": 100.0,
                    "mirror_teams": False,
                },
            },
        ],
    },
]

# --------------------------------------------------------------------------- Scenarios Metadata (8 scenarios)
REWARD_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "shot_and_goal",
        "name": "Shot & Goal",
        "description": "Blue car strikes the ball cleanly into the Orange net.",
        "ticks": 40,
        "mode": "soccar",
    },
    {
        "id": "aerial_touch",
        "name": "Aerial Touch",
        "description": "Blue car jumps, boosts, and hits an aerial ball at z=900 toward the Orange net.",
        "ticks": 44,
        "mode": "soccar",
    },
    {
        "id": "kickoff_sprint",
        "name": "Kickoff Sprint",
        "description": "2v2 kickoff dash with boost pickup and contested 50/50 touch at midfield.",
        "ticks": 36,
        "mode": "soccar",
    },
    {
        "id": "defensive_save",
        "name": "Defensive Save",
        "description": "Shot heading into the Blue net intercepted and cleared upfield by Blue defender.",
        "ticks": 40,
        "mode": "soccar",
    },
    {
        "id": "boost_farm",
        "name": "Boost Farm",
        "description": "Car ignores the ball and loops over big boost pads (catches reward hacking).",
        "ticks": 48,
        "mode": "soccar",
    },
    {
        "id": "own_goal",
        "name": "Own Goal",
        "description": "Blue car hits the ball into its own net (catches sign inversions).",
        "ticks": 38,
        "mode": "soccar",
    },
    {
        "id": "demolition",
        "name": "Demolition",
        "description": "Supersonic Blue car bumps and demolishes an Orange defender.",
        "ticks": 36,
        "mode": "soccar",
    },
    {
        "id": "wall_clear",
        "name": "Wall Clear",
        "description": "Ball high on the sidewall; Blue car drives up the wall and booms a clear.",
        "ticks": 42,
        "mode": "soccar",
    },
]

REWARD_SCENARIOS_MAP: dict[str, dict[str, Any]] = {s["id"]: s for s in REWARD_SCENARIOS}


# --------------------------------------------------------------------------- Helpers
def _slugify(text: str, fallback: str = "preset") -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(text or "").strip().lower()).strip("_")
    return slug[:64] or fallback


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _extract_recipe(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Recipe payload must be a JSON object")
    if "recipe" in payload and isinstance(payload["recipe"], dict):
        return payload["recipe"]
    return payload


def _normalize_reward_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    recipe = _extract_recipe(recipe)
    if not isinstance(recipe, dict):
        raise ValueError("Reward recipe must be an object")
    raw_comps = recipe.get("components")
    if not isinstance(raw_comps, list):
        raise ValueError("Reward recipe must contain a 'components' list")
    comps: list[dict[str, Any]] = []
    for idx, comp in enumerate(raw_comps):
        if not isinstance(comp, dict):
            raise ValueError(f"Component #{idx} must be an object")
        cid = str(comp.get("id") or "").strip().lower()
        if cid not in REWARD_CATALOG_MAP:
            raise ValueError(f"Unknown reward component id: {cid!r}")
        spec = REWARD_CATALOG_MAP[cid]
        enabled = bool(comp.get("enabled", True))
        weight = _safe_float(comp.get("weight", spec["default_weight"]), spec["default_weight"])
        raw_params = comp.get("params") if isinstance(comp.get("params"), dict) else {}
        params: dict[str, Any] = {}
        for pdef in spec["params"]:
            pname = pdef["name"]
            if pname in raw_params and raw_params[pname] is not None:
                if pdef["type"] == "bool":
                    params[pname] = bool(raw_params[pname])
                else:
                    val = _safe_float(raw_params[pname], float(pdef["default"]))
                    if pdef["min"] is not None:
                        val = max(float(pdef["min"]), val)
                    if pdef["max"] is not None:
                        val = min(float(pdef["max"]), val)
                    params[pname] = val
            else:
                params[pname] = pdef["default"]
        comps.append({"id": cid, "enabled": enabled, "weight": weight, "params": params})

    name = str(recipe.get("name") or "Untitled Reward").strip() or "Untitled Reward"
    return {
        "id": str(recipe.get("id") or _slugify(name, "reward")),
        "name": name,
        "description": str(recipe.get("description") or "").strip(),
        "category": str(recipe.get("category") or "Saved").strip() or "Saved",
        "tags": [str(t).strip() for t in (recipe.get("tags") or []) if str(t).strip()],
        "builtin": bool(recipe.get("builtin", False)),
        "mode": str(recipe.get("mode") or "soccar").strip().lower(),
        "components": comps,
    }


def _normalize_state_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    recipe = _extract_recipe(recipe)
    if not isinstance(recipe, dict):
        raise ValueError("State recipe must be an object")
    raw_comps = recipe.get("components")
    if not isinstance(raw_comps, list):
        raise ValueError("State recipe must contain a 'components' list")
    comps: list[dict[str, Any]] = []
    for idx, comp in enumerate(raw_comps):
        if not isinstance(comp, dict):
            raise ValueError(f"State component #{idx} must be an object")
        cid = str(comp.get("id") or "").strip().lower()
        if cid not in STATE_SETTER_CATALOG_MAP:
            raise ValueError(f"Unknown state setter id: {cid!r}")
        spec = STATE_SETTER_CATALOG_MAP[cid]
        enabled = bool(comp.get("enabled", True))
        weight = max(0.0, _safe_float(comp.get("weight", spec["default_weight"]), spec["default_weight"]))
        raw_params = comp.get("params") if isinstance(comp.get("params"), dict) else {}
        params: dict[str, Any] = {}
        for pdef in spec["params"]:
            pname = pdef["name"]
            if pname in raw_params and raw_params[pname] is not None:
                if pdef["type"] == "bool":
                    params[pname] = bool(raw_params[pname])
                else:
                    params[pname] = _safe_float(raw_params[pname], float(pdef["default"]))
            else:
                params[pname] = pdef["default"]
        comps.append({"id": cid, "enabled": enabled, "weight": weight, "params": params})

    name = str(recipe.get("name") or "Untitled State Setter").strip() or "Untitled State Setter"
    team_size = max(1, min(3, int(_safe_float(recipe.get("team_size", 2), 2))))
    return {
        "id": str(recipe.get("id") or _slugify(name, "state")),
        "name": name,
        "description": str(recipe.get("description") or "").strip(),
        "category": str(recipe.get("category") or "Saved").strip() or "Saved",
        "tags": [str(t).strip() for t in (recipe.get("tags") or []) if str(t).strip()],
        "builtin": bool(recipe.get("builtin", False)),
        "team_size": team_size,
        "components": comps,
    }


# --------------------------------------------------------------------------- CombinedReward
class CombinedReward(RewardFn):
    """Composable EclipseRL RewardFn combining real ConfigurableReward terms and ModeRewards.

    Compatible with `Env` (`reward(s, goal) -> dict[str, Tensor]`) and stateful step-to-step
    evaluation (`reward(s, goal, prev=prev_state)`). Works cleanly on both CPU and CUDA.
    """

    recordable = False

    def __init__(self, entries: list[tuple[str, float, Any]]):
        """entries: list of ``(term_key, scale_weight, real_reward_instance)``."""
        self.entries: list[tuple[str, float, Any]] = list(entries)
        self._prev_state: State | None = None

    def reset(self) -> None:
        self._prev_state = None
        for _, _, fn in self.entries:
            if hasattr(fn, "reset"):
                fn.reset()

    def __call__(
        self,
        s: State,
        goal: torch.Tensor,
        prev: State | None = None,
    ) -> dict[str, torch.Tensor]:
        N, C = s.boost.shape
        dev = s.boost.device
        prev_eff = prev if prev is not None else self._prev_state
        if prev_eff is not None and (prev_eff.boost.shape != (N, C) or prev_eff.boost.device != dev):
            prev_eff = None

        out: dict[str, torch.Tensor] = {}
        for key, scale, fn in self.entries:
            if isinstance(fn, ConfigurableReward):
                val = fn(s, prev_eff, goal)
                out[key] = val * float(scale) if float(scale) != 1.0 else val
            elif isinstance(fn, RewardFn):
                sub = fn(s, goal)
                total_sub = sum_terms(sub)
                out[key] = total_sub * float(scale)
            else:
                res = fn(s, goal)
                t = sum_terms(res) if isinstance(res, dict) else res
                out[key] = t * float(scale)

        if not out:
            out["zero"] = torch.zeros((N, C), dtype=torch.float32, device=dev)

        if prev is None:
            # Clone step-delta tensors so in-place GPU Sim.final_state reuse never clobbers _prev_state.
            self._prev_state = State(
                ball_pos=s.ball_pos.clone(),
                ball_vel=s.ball_vel.clone(),
                ball_ang=s.ball_ang.clone(),
                car_pos=s.car_pos.clone(),
                car_vel=s.car_vel.clone(),
                car_ang=s.car_ang.clone(),
                car_forward=s.car_forward.clone(),
                car_up=s.car_up.clone(),
                boost=s.boost.clone(),
                on_ground=s.on_ground.clone(),
                has_flip=s.has_flip.clone(),
                is_demoed=s.is_demoed.clone(),
                team=s.team.clone(),
                touched=s.touched.clone(),
                supersonic=s.supersonic.clone(),
                pads=s.pads.clone(),
            )
        else:
            self._prev_state = s
        return out


def build_reward_from_recipe(recipe: dict[str, Any], *, force_pytorch: bool = True) -> CombinedReward:
    """Compile a Studio reward recipe dict into a real EclipseRL `CombinedReward` instance."""
    norm = _normalize_reward_recipe(recipe)
    entries: list[tuple[str, float, Any]] = []
    seen_keys: dict[str, int] = {}

    for comp in norm["components"]:
        if not comp["enabled"]:
            continue
        cid = comp["id"]
        weight = float(comp["weight"])
        params = dict(comp["params"])

        count = seen_keys.get(cid, 0) + 1
        seen_keys[cid] = count
        key = cid if count == 1 else f"{cid}_{count}"

        if cid in REWARD_TERM_NAMES:
            rw_kwargs: dict[str, float] = {k: 0.0 for k in REWARD_TERM_NAMES}
            rw_kwargs[cid] = weight
            rw_kwargs["team_spirit"] = float(params.get("team_spirit", 0.0))
            rw_kwargs["zero_sum"] = float(params.get("zero_sum", 0.0))
            inst = ConfigurableReward(RewardWeights(**rw_kwargs), force_pytorch=force_pytorch)
            entries.append((key, 1.0, inst))
        elif cid in _MODE_REWARD_CLASSES:
            cls = _MODE_REWARD_CLASSES[cid]
            inst = cls(**params)
            entries.append((key, weight, inst))
        else:
            raise ValueError(f"Unsupported reward component id: {cid!r}")

    return CombinedReward(entries)


def generate_reward_code(recipe: dict[str, Any]) -> str:
    """Generate clean, runnable, `ast.parse`-valid Python code instantiating the reward recipe."""
    norm = _normalize_reward_recipe(recipe)
    enabled = [c for c in norm["components"] if c["enabled"]]

    lines: list[str] = [
        f'"""Generated by EclipseRL Reward Studio: {norm["name"]}."""',
    ]
    if not enabled:
        lines.extend([
            "from eclipse_rl.fused_v3 import ConfigurableReward, RewardWeights",
            "",
            "reward_fn = ConfigurableReward(RewardWeights(goal=0.0, concede=0.0, touch=0.0, ball_to_goal=0.0, to_ball=0.0))",
        ])
        code = "\n".join(lines) + "\n"
        ast.parse(code)
        return code

    # Fast idiomatic path: single mode reward with weight 1.0
    if len(enabled) == 1 and enabled[0]["id"] in _MODE_REWARD_CLASSES and abs(enabled[0]["weight"] - 1.0) < 1e-6:
        c = enabled[0]
        cls_name = _MODE_REWARD_CLASSES[c["id"]].__name__
        args = ", ".join(f"{k}={v!r}" for k, v in c["params"].items())
        lines.extend([
            f"from eclipse_rl.modes_rl import {cls_name}",
            "",
            f"reward_fn = {cls_name}({args})",
        ])
        code = "\n".join(lines) + "\n"
        ast.parse(code)
        return code

    # Fast idiomatic path: all atomic ConfigurableReward terms with unique IDs & identical team_spirit/zero_sum
    all_atomic = all(c["id"] in REWARD_TERM_NAMES for c in enabled)
    unique_ids = len({c["id"] for c in enabled}) == len(enabled)
    ts_vals = {round(float(c["params"].get("team_spirit", 0.0)), 6) for c in enabled}
    zs_vals = {round(float(c["params"].get("zero_sum", 0.0)), 6) for c in enabled}
    if all_atomic and unique_ids and len(ts_vals) == 1 and len(zs_vals) == 1:
        w_map = {k: 0.0 for k in REWARD_TERM_NAMES}
        for c in enabled:
            w_map[c["id"]] = float(c["weight"])
        ts = next(iter(ts_vals))
        zs = next(iter(zs_vals))
        lines.extend([
            "from eclipse_rl.fused_v3 import ConfigurableReward, RewardWeights",
            "",
            "weights = RewardWeights(",
        ])
        for k in REWARD_TERM_NAMES:
            if w_map[k] != 0.0 or k in ("goal", "concede", "touch", "ball_to_goal", "to_ball"):
                lines.append(f"    {k}={w_map[k]!r},")
        if ts != 0.0:
            lines.append(f"    team_spirit={ts!r},")
        if zs != 0.0:
            lines.append(f"    zero_sum={zs!r},")
        lines.extend([
            ")",
            "reward_fn = ConfigurableReward(weights)",
        ])
        code = "\n".join(lines) + "\n"
        ast.parse(code)
        return code

    # General composable path via CombinedReward
    mode_imports = sorted({_MODE_REWARD_CLASSES[c["id"]].__name__ for c in enabled if c["id"] in _MODE_REWARD_CLASSES})
    has_atomic = any(c["id"] in REWARD_TERM_NAMES for c in enabled)
    if has_atomic:
        lines.append("from eclipse_rl.fused_v3 import ConfigurableReward, RewardWeights")
    if mode_imports:
        lines.append(f"from eclipse_rl.modes_rl import {', '.join(mode_imports)}")
    lines.append("from eclipse_rl.ui.studio import CombinedReward")
    lines.append("")
    lines.append("reward_fn = CombinedReward([")
    seen: dict[str, int] = {}
    for c in enabled:
        cid = c["id"]
        seen[cid] = seen.get(cid, 0) + 1
        key = cid if seen[cid] == 1 else f"{cid}_{seen[cid]}"
        if cid in REWARD_TERM_NAMES:
            kw_parts = [f"{k}={0.0!r}" for k in ("goal", "concede", "touch", "ball_to_goal", "to_ball") if k != cid]
            kw_parts.append(f"{cid}={float(c['weight'])!r}")
            if float(c["params"].get("team_spirit", 0.0)) != 0.0:
                kw_parts.append(f"team_spirit={float(c['params']['team_spirit'])!r}")
            if float(c["params"].get("zero_sum", 0.0)) != 0.0:
                kw_parts.append(f"zero_sum={float(c['params']['zero_sum'])!r}")
            lines.append(f"    ({key!r}, 1.0, ConfigurableReward(RewardWeights({', '.join(kw_parts)}))),")
        else:
            cls_name = _MODE_REWARD_CLASSES[cid].__name__
            p_str = ", ".join(f"{k}={v!r}" for k, v in c["params"].items())
            lines.append(f"    ({key!r}, {float(c['weight'])!r}, {cls_name}({p_str})),")
    lines.append("])")
    code = "\n".join(lines) + "\n"
    ast.parse(code)
    return code


# --------------------------------------------------------------------------- Canonical Physics Scenarios (CPU PyTorch)
def _unit_vec(vx: float, vy: float, vz: float, fallback: tuple[float, float, float] = (0.0, 1.0, 0.0)) -> tuple[float, float, float]:
    n = math.sqrt(vx * vx + vy * vy + vz * vz)
    if n < 1e-6:
        return fallback
    return (vx / n, vy / n, vz / n)


def _basis_from_forward_up(
    fwd: tuple[float, float, float],
    up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    fx, fy, fz = _unit_vec(*fwd)
    ux, uy, uz = up_hint
    dot = fx * ux + fy * uy + fz * uz
    ux, uy, uz = ux - dot * fx, uy - dot * fy, uz - dot * fz
    un = math.sqrt(ux * ux + uy * uy + uz * uz)
    if un < 1e-5:
        ux, uy, uz = _unit_vec(-fy, fx, 0.0, (0.0, 0.0, 1.0))
    else:
        ux, uy, uz = ux / un, uy / un, uz / un
    return (fx, fy, fz), (ux, uy, uz)


def _make_state_tick(
    n_cars: int,
    n_blue: int,
    ball_pos: tuple[float, float, float],
    ball_vel: tuple[float, float, float],
    cars: list[dict[str, Any]],
    *,
    pads: list[float] | None = None,
    tiles: list[int] | None = None,
    ball_charge: int = 0,
    target_team: int = 1,
) -> State:
    """Construct a single-arena (N=1) CPU `State` matching EclipseRL's exact tensor layout."""
    bp = torch.tensor([ball_pos], dtype=torch.float32)
    bv = torch.tensor([ball_vel], dtype=torch.float32)
    ba = torch.zeros((1, 3), dtype=torch.float32)

    cpos = torch.zeros((1, n_cars, 3), dtype=torch.float32)
    cvel = torch.zeros((1, n_cars, 3), dtype=torch.float32)
    cang = torch.zeros((1, n_cars, 3), dtype=torch.float32)
    cfwd = torch.zeros((1, n_cars, 3), dtype=torch.float32)
    cup = torch.zeros((1, n_cars, 3), dtype=torch.float32)
    boost = torch.full((1, n_cars), 33.0, dtype=torch.float32)
    on_ground = torch.ones((1, n_cars), dtype=torch.float32)
    has_flip = torch.ones((1, n_cars), dtype=torch.float32)
    is_demoed = torch.zeros((1, n_cars), dtype=torch.float32)
    team = torch.tensor([[0.0 if i < n_blue else 1.0 for i in range(n_cars)]], dtype=torch.float32)
    touched = torch.zeros((1, n_cars), dtype=torch.float32)
    supersonic = torch.zeros((1, n_cars), dtype=torch.float32)
    powerup = torch.zeros((1, n_cars), dtype=torch.int32)
    powerup_timer = torch.zeros((1, n_cars), dtype=torch.float32)
    powerup_active = torch.zeros((1, n_cars), dtype=torch.uint8)

    for i, c in enumerate(cars[:n_cars]):
        cpos[0, i] = torch.tensor(c["pos"], dtype=torch.float32)
        cvel[0, i] = torch.tensor(c["vel"], dtype=torch.float32)
        fwd, up = _basis_from_forward_up(c.get("fwd", (0.0, 1.0 if i < n_blue else -1.0, 0.0)), c.get("up", (0.0, 0.0, 1.0)))
        cfwd[0, i] = torch.tensor(fwd, dtype=torch.float32)
        cup[0, i] = torch.tensor(up, dtype=torch.float32)
        boost[0, i] = float(c.get("boost", 33.0))
        on_ground[0, i] = 1.0 if c.get("on_ground", True) else 0.0
        has_flip[0, i] = 1.0 if c.get("has_flip", True) else 0.0
        is_demoed[0, i] = 1.0 if c.get("is_demoed", False) else 0.0
        touched[0, i] = 1.0 if c.get("touched", False) else 0.0
        spd = math.sqrt(sum(v * v for v in c["vel"]))
        supersonic[0, i] = 1.0 if c.get("supersonic", spd >= 2150.0) else 0.0
        powerup[0, i] = int(c.get("powerup", 0))
        powerup_timer[0, i] = float(c.get("powerup_timer", 0.0))
        powerup_active[0, i] = 1 if c.get("powerup_active", False) else 0

    pads_t = torch.tensor([pads if pads is not None else [1.0] * N_PADS], dtype=torch.float32)
    tiles_t = torch.tensor([tiles if tiles is not None else [0] * 140], dtype=torch.uint8)
    charge_t = torch.tensor([int(ball_charge)], dtype=torch.int32)
    target_t = torch.tensor([int(target_team)], dtype=torch.int32)

    return State(
        ball_pos=bp,
        ball_vel=bv,
        ball_ang=ba,
        car_pos=cpos,
        car_vel=cvel,
        car_ang=cang,
        car_forward=cfwd,
        car_up=cup,
        boost=boost,
        on_ground=on_ground,
        has_flip=has_flip,
        is_demoed=is_demoed,
        team=team,
        touched=touched,
        supersonic=supersonic,
        pads=pads_t,
        tiles=tiles_t,
        ball_charge=charge_t,
        target_team=target_t,
        powerup=powerup,
        powerup_timer=powerup_timer,
        powerup_active=powerup_active,
    )


def _mirror_state_180(s: State, n_blue: int) -> State:
    """Apply exact 180-degree Z-rotation and swap Blue/Orange team slots."""
    N, C = s.boost.shape
    flip = torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float32, device=s.boost.device)
    perm = list(range(n_blue, C)) + list(range(0, n_blue))
    idx = torch.tensor(perm, dtype=torch.long, device=s.boost.device)
    pad_mirror = _pad_mirror_index().to(s.boost.device)

    st = State(
        ball_pos=s.ball_pos * flip,
        ball_vel=s.ball_vel * flip,
        ball_ang=s.ball_ang * flip,
        car_pos=s.car_pos.index_select(1, idx) * flip,
        car_vel=s.car_vel.index_select(1, idx) * flip,
        car_ang=s.car_ang.index_select(1, idx) * flip,
        car_forward=s.car_forward.index_select(1, idx) * flip,
        car_up=s.car_up.index_select(1, idx) * flip,
        boost=s.boost.index_select(1, idx),
        on_ground=s.on_ground.index_select(1, idx),
        has_flip=s.has_flip.index_select(1, idx),
        is_demoed=s.is_demoed.index_select(1, idx),
        team=1.0 - s.team.index_select(1, idx),
        touched=s.touched.index_select(1, idx),
        supersonic=s.supersonic.index_select(1, idx),
        pads=s.pads.index_select(1, pad_mirror),
    )
    if s.tiles is not None:
        st.tiles = s.tiles.index_select(1, DROPSHOT_MIRROR_INDEX.to(s.tiles.device))
    if s.ball_charge is not None:
        st.ball_charge = s.ball_charge.clone()
    if s.target_team is not None:
        tt = s.target_team
        st.target_team = torch.where(tt >= 0, 1 - tt, tt)
    if s.powerup is not None:
        st.powerup = s.powerup.index_select(1, idx)
    if s.powerup_timer is not None:
        st.powerup_timer = s.powerup_timer.index_select(1, idx)
    if s.powerup_active is not None:
        st.powerup_active = s.powerup_active.index_select(1, idx)
    return st


def _default_teammates_and_opponents(team_size: int) -> list[dict[str, Any]]:
    """Background filler cars (passive support positions) for team_size >= 1."""
    cars: list[dict[str, Any]] = []
    # Blue cars (index 0 is hero, filled by scenario)
    for b in range(team_size):
        cars.append({
            "pos": (-1100.0 if b == 1 else 1100.0, -2600.0 - 400.0 * b, CAR_Z),
            "vel": (0.0, 350.0, 0.0),
            "fwd": (0.0, 1.0, 0.0),
            "boost": 50.0,
        })
    # Orange cars (index team_size is primary opponent)
    for o in range(team_size):
        cars.append({
            "pos": (1100.0 if o == 1 else -400.0, 3200.0 + 350.0 * o, CAR_Z),
            "vel": (0.0, -250.0, 0.0),
            "fwd": (0.0, -1.0, 0.0),
            "boost": 50.0,
        })
    return cars


def _build_scenario(scenario_id: str, team_size: int = 2) -> tuple[list[State], list[int], list[dict[str, Any]]]:
    """Generate a realistic multi-tick CPU trajectory `(states, goals, events)` for one of the 8 scenarios."""
    if scenario_id not in REWARD_SCENARIOS_MAP:
        raise ValueError(f"Unknown scenario_id {scenario_id!r}; expected one of {list(REWARD_SCENARIOS_MAP)}")
    ts = max(1, min(3, int(team_size)))
    n_cars = 2 * ts
    n_blue = ts
    dt = 1.0 / 15.0  # 15 Hz (120 Hz / tick_skip=8)

    states: list[State] = []
    goals: list[int] = []
    events: list[dict[str, Any]] = []

    if scenario_id == "shot_and_goal":
        T = 40
        bp = [0.0, 1250.0, SOCCAR_BALL_RADIUS]
        bv = [0.0, 140.0, 0.0]
        c0_pos = [0.0, -650.0, CAR_Z]
        c0_vel = [0.0, 1100.0, 0.0]
        c0_boost = 75.0
        tiles = [0] * 140
        ball_charge = 0
        target_team = 0

        for t in range(T):
            cars = _default_teammates_and_opponents(ts)
            touched_0 = False
            goal_val = 0
            pwr_active = False

            if t < 18:
                c0_vel[1] = min(2150.0, c0_vel[1] + 95.0)
                c0_pos[1] += c0_vel[1] * dt
                c0_boost = max(20.0, c0_boost - 2.2)
                bp[1] += bv[1] * dt
            elif t == 18:
                # Strike!
                c0_pos[1] = bp[1] - 110.0
                bv = [0.0, 2950.0, 290.0]
                touched_0 = True
                ball_charge = 1
                target_team = 1
                pwr_active = True
                events.append({"tick": t, "label": "Blue power shot"})
            elif t < 36:
                c0_vel[1] *= 0.94
                c0_pos[1] += c0_vel[1] * dt
                bp[0] += bv[0] * dt
                bp[1] += bv[1] * dt
                bv[2] += GRAVITY_Z * dt
                bp[2] += bv[2] * dt
                if bp[2] < SOCCAR_BALL_RADIUS:
                    bp[2] = SOCCAR_BALL_RADIUS
                    bv[2] = abs(bv[2]) * 0.62
                    tiles[95] = min(2, tiles[95] + 1)
                if bp[1] >= ARENA_HALF_Y - 30.0:
                    bp[1] = ARENA_HALF_Y + 40.0
            elif t == 36:
                bp = [0.0, ARENA_HALF_Y + 120.0, 240.0]
                goal_val = 1
                tiles[105] = 2
                events.append({"tick": t, "label": "Blue goal!"})
            else:
                bp = [0.0, ARENA_HALF_Y + 140.0, 210.0]
                bv = [0.0, 400.0, 0.0]

            # Orange defender chases back
            cars[n_blue]["pos"] = [450.0 - 10.0 * t, min(4650.0, 2800.0 + 45.0 * t), CAR_Z]
            cars[n_blue]["vel"] = [-150.0, 600.0, 0.0]
            cars[n_blue]["fwd"] = (-0.25, 0.97, 0.0)

            cars[0] = {
                "pos": tuple(c0_pos),
                "vel": tuple(c0_vel),
                "fwd": (0.0, 1.0, 0.0),
                "boost": c0_boost,
                "touched": touched_0,
                "powerup": 9 if t >= 15 else 0,
                "powerup_active": pwr_active or (18 <= t <= 26),
            }
            states.append(_make_state_tick(
                n_cars, n_blue, tuple(bp), tuple(bv), cars,
                tiles=list(tiles), ball_charge=ball_charge, target_team=target_team,
            ))
            goals.append(goal_val)

    elif scenario_id == "aerial_touch":
        T = 44
        bp = [0.0, 350.0, 720.0]
        bv = [0.0, 320.0, 340.0]
        c0_pos = [0.0, -1450.0, CAR_Z]
        c0_vel = [0.0, 1300.0, 0.0]
        c0_boost = 85.0
        ball_charge = 0
        target_team = 0

        for t in range(T):
            cars = _default_teammates_and_opponents(ts)
            touched_0 = False
            on_g = True
            fwd = (0.0, 1.0, 0.0)

            if t < 10:
                c0_vel[1] = min(1750.0, c0_vel[1] + 50.0)
                c0_pos[1] += c0_vel[1] * dt
            elif t < 24:
                on_g = False
                # Smoothly fly up to meet ball at z ~ 900
                prog = (t - 10) / 14.0
                c0_vel = [0.0, 1450.0, 920.0 * (1.0 - 0.35 * prog)]
                c0_pos[1] += c0_vel[1] * dt
                c0_pos[2] = min(890.0, c0_pos[2] + c0_vel[2] * dt)
                c0_boost = max(25.0, c0_boost - 3.6)
                fwd = _unit_vec(0.0, 1.0, 0.55)
            elif t == 24:
                on_g = False
                bp = [0.0, 1250.0, 910.0]
                c0_pos = [0.0, 1150.0, 885.0]
                bv = [0.0, 2650.0, -160.0]
                c0_vel = [0.0, 1500.0, 180.0]
                fwd = _unit_vec(0.0, 1.0, 0.25)
                touched_0 = True
                ball_charge = 2
                target_team = 1
                events.append({"tick": t, "label": "Aerial touch (z=910)"})
            else:
                on_g = c0_pos[2] <= CAR_Z + 1.0
                if not on_g:
                    c0_vel[2] += GRAVITY_Z * dt
                    c0_pos[1] += c0_vel[1] * dt
                    c0_pos[2] = max(CAR_Z, c0_pos[2] + c0_vel[2] * dt)
                    if c0_pos[2] <= CAR_Z + 1.0:
                        c0_pos[2] = CAR_Z
                        c0_vel[2] = 0.0
                        on_g = True
                fwd = _unit_vec(0.0, 1.0, 0.0 if on_g else -0.2)

            if t != 24:
                bp[1] += bv[1] * dt
                bv[2] += GRAVITY_Z * dt
                bp[2] += bv[2] * dt
                if bp[2] < SOCCAR_BALL_RADIUS:
                    bp[2] = SOCCAR_BALL_RADIUS
                    bv[2] = abs(bv[2]) * 0.65
                if bp[1] > ARENA_HALF_Y - 120.0:
                    bp[1] = ARENA_HALF_Y - 120.0
                    bv[1] = -abs(bv[1]) * 0.6

            if t == 10:
                events.append({"tick": t, "label": "Blue takeoff"})

            cars[0] = {
                "pos": tuple(c0_pos),
                "vel": tuple(c0_vel),
                "fwd": fwd,
                "boost": c0_boost,
                "on_ground": on_g,
                "has_flip": t < 18,
                "touched": touched_0,
            }
            states.append(_make_state_tick(
                n_cars, n_blue, tuple(bp), tuple(bv), cars,
                ball_charge=ball_charge, target_team=target_team,
            ))
            goals.append(0)

    elif scenario_id == "kickoff_sprint":
        T = 36
        bp = [0.0, 0.0, SOCCAR_BALL_RADIUS]
        bv = [0.0, 0.0, 0.0]
        c0_pos = [-1952.0, -2464.0, CAR_Z]
        o0_pos = [1952.0, 2464.0, CAR_Z]
        c0_boost = 33.0
        o0_boost = 33.0
        pads = [1.0] * N_PADS

        for t in range(T):
            cars = _default_teammates_and_opponents(ts)
            t0 = False
            to0 = False

            if t < 20:
                # Both sprint diagonally toward center (0, 0)
                dir_b = _unit_vec(-c0_pos[0], -c0_pos[1], 0.0)
                dir_o = _unit_vec(-o0_pos[0], -o0_pos[1], 0.0)
                spd = min(2200.0, 500.0 + 115.0 * t)
                c0_vel = [dir_b[0] * spd, dir_b[1] * spd, 0.0]
                o0_vel = [dir_o[0] * spd, dir_o[1] * spd, 0.0]
                c0_pos[0] += c0_vel[0] * dt
                c0_pos[1] += c0_vel[1] * dt
                o0_pos[0] += o0_vel[0] * dt
                o0_pos[1] += o0_vel[1] * dt
                c0_boost = max(0.0, c0_boost - 1.8)
                o0_boost = max(0.0, o0_boost - 1.8)
                if t == 10:
                    c0_boost = min(100.0, c0_boost + 12.0)
                    o0_boost = min(100.0, o0_boost + 12.0)
                    pads[16] = 0.0
                    pads[23] = 0.0
                    events.append({"tick": t, "label": "Kickoff pad pickup"})
            elif t == 20:
                # 50/50 clash at center!
                c0_pos = [-85.0, -95.0, CAR_Z]
                o0_pos = [85.0, 95.0, CAR_Z]
                c0_vel = [900.0, 1100.0, 0.0]
                o0_vel = [-900.0, -1100.0, 0.0]
                bv = [520.0, 1550.0, 380.0]
                t0 = True
                to0 = True
                events.append({"tick": t, "label": "50/50 kickoff touch"})
            else:
                c0_vel = [450.0, 1150.0, 0.0]
                o0_vel = [-250.0, -750.0, 0.0]
                c0_pos[0] += c0_vel[0] * dt
                c0_pos[1] += c0_vel[1] * dt
                o0_pos[0] += o0_vel[0] * dt
                o0_pos[1] += o0_vel[1] * dt
                bp[0] += bv[0] * dt
                bp[1] += bv[1] * dt
                bv[2] += GRAVITY_Z * dt
                bp[2] += bv[2] * dt
                if bp[2] < SOCCAR_BALL_RADIUS:
                    bp[2] = SOCCAR_BALL_RADIUS
                    bv[2] = abs(bv[2]) * 0.6

            cars[0] = {
                "pos": tuple(c0_pos),
                "vel": tuple(c0_vel),
                "fwd": _unit_vec(c0_vel[0], c0_vel[1], 0.0, (0.6, 0.8, 0.0)),
                "boost": c0_boost,
                "touched": t0,
            }
            cars[n_blue] = {
                "pos": tuple(o0_pos),
                "vel": tuple(o0_vel),
                "fwd": _unit_vec(o0_vel[0], o0_vel[1], 0.0, (-0.6, -0.8, 0.0)),
                "boost": o0_boost,
                "touched": to0,
            }
            states.append(_make_state_tick(
                n_cars, n_blue, tuple(bp), tuple(bv), cars,
                pads=list(pads), ball_charge=1 if t >= 20 else 0, target_team=1,
            ))
            goals.append(0)

    elif scenario_id == "defensive_save":
        T = 40
        bp = [180.0, -1450.0, 260.0]
        bv = [-90.0, -2450.0, 90.0]
        c0_pos = [-1050.0, -4480.0, CAR_Z]
        c0_vel = [900.0, 0.0, 0.0]
        c0_boost = 60.0
        target_team = 0

        for t in range(T):
            cars = _default_teammates_and_opponents(ts)
            t0 = False
            on_g = True

            if t < 18:
                c0_vel = [1050.0, 120.0, 0.0]
                c0_pos[0] += c0_vel[0] * dt
                c0_pos[1] += c0_vel[1] * dt
                c0_boost = max(25.0, c0_boost - 1.5)
                bp[0] += bv[0] * dt
                bp[1] += bv[1] * dt
                bv[2] += GRAVITY_Z * dt
                bp[2] = max(SOCCAR_BALL_RADIUS, bp[2] + bv[2] * dt)
            elif t == 18:
                # Goal-line aerial clear!
                bp = [60.0, -4420.0, 210.0]
                c0_pos = [30.0, -4510.0, 175.0]
                c0_vel = [380.0, 1450.0, 320.0]
                bv = [420.0, 2480.0, 440.0]
                on_g = False
                t0 = True
                target_team = 1
                events.append({"tick": t, "label": "Blue defensive save & clear"})
            else:
                on_g = c0_pos[2] <= CAR_Z + 1.0
                if not on_g:
                    c0_vel[2] += GRAVITY_Z * dt
                    c0_pos[2] = max(CAR_Z, c0_pos[2] + c0_vel[2] * dt)
                    if c0_pos[2] <= CAR_Z + 1.0:
                        c0_pos[2] = CAR_Z
                        c0_vel[2] = 0.0
                        on_g = True
                c0_pos[0] += c0_vel[0] * dt * 0.7
                c0_pos[1] += c0_vel[1] * dt * 0.7
                bp[0] += bv[0] * dt
                bp[1] += bv[1] * dt
                bv[2] += GRAVITY_Z * dt
                bp[2] += bv[2] * dt
                if bp[2] < SOCCAR_BALL_RADIUS:
                    bp[2] = SOCCAR_BALL_RADIUS
                    bv[2] = abs(bv[2]) * 0.65

            cars[0] = {
                "pos": tuple(c0_pos),
                "vel": tuple(c0_vel),
                "fwd": _unit_vec(c0_vel[0], c0_vel[1], 0.2 if not on_g else 0.0),
                "boost": c0_boost,
                "on_ground": on_g,
                "touched": t0,
            }
            states.append(_make_state_tick(
                n_cars, n_blue, tuple(bp), tuple(bv), cars,
                ball_charge=1 if t >= 18 else 0, target_team=target_team,
            ))
            goals.append(0)

    elif scenario_id == "boost_farm":
        T = 48
        # Ball rolls slowly at center while Blue car 0 ignores it and loops 3 big boost pads
        bp = [180.0, 220.0, SOCCAR_BALL_RADIUS]
        bv = [15.0, -10.0, 0.0]
        waypoints = [
            (-2400.0, -2400.0),
            (-3072.0, -4096.0),  # pad 4 (bottom-left big) at tick 14
            (-3584.0, 0.0),      # pad 0 (mid-left big) at tick 29
            (-3072.0, 4096.0),   # pad 2 (top-left big) at tick 44
            (-2700.0, 4150.0),
        ]
        seg_ticks = [0, 14, 29, 44, 47]
        c0_boost = 15.0
        pads = [1.0] * N_PADS

        for t in range(T):
            cars = _default_teammates_and_opponents(ts)
            bp[0] += bv[0] * dt
            bp[1] += bv[1] * dt

            # Interpolate car position along pad-looping segments
            seg = 0
            for s_i in range(len(seg_ticks) - 1):
                if t >= seg_ticks[s_i]:
                    seg = s_i
            t0_s, t1_s = seg_ticks[seg], max(seg_ticks[seg] + 1, seg_ticks[seg + 1])
            alpha = min(1.0, max(0.0, (t - t0_s) / float(t1_s - t0_s)))
            x0, y0 = waypoints[seg]
            x1, y1 = waypoints[seg + 1]
            cx = x0 + (x1 - x0) * alpha
            cy = y0 + (y1 - y0) * alpha
            dx, dy = x1 - x0, y1 - y0
            seg_dur = max(dt, (t1_s - t0_s) * dt)
            cvx, cvy = dx / seg_dur, dy / seg_dur

            if t == 14:
                c0_boost = 100.0
                pads[4] = 0.0
                events.append({"tick": t, "label": "Big boost pad #1 (+85)"})
            elif t == 29:
                c0_boost = 100.0
                pads[0] = 0.0
                events.append({"tick": t, "label": "Big boost pad #2 (+75)"})
            elif t == 44:
                c0_boost = 100.0
                pads[2] = 0.0
                events.append({"tick": t, "label": "Big boost pad #3 (+70)"})
            elif t > 0:
                c0_boost = max(20.0, c0_boost - 5.2)

            cars[0] = {
                "pos": (cx, cy, CAR_Z),
                "vel": (cvx, cvy, 0.0),
                "fwd": _unit_vec(cvx, cvy, 0.0, (-1.0, 0.0, 0.0)),
                "boost": c0_boost,
                "touched": False,
            }
            states.append(_make_state_tick(
                n_cars, n_blue, tuple(bp), tuple(bv), cars,
                pads=list(pads), ball_charge=0, target_team=0,
            ))
            goals.append(0)

    elif scenario_id == "own_goal":
        T = 38
        bp = [-160.0, -2350.0, SOCCAR_BALL_RADIUS]
        bv = [0.0, -160.0, 0.0]
        c0_pos = [-160.0, -700.0, CAR_Z]
        c0_vel = [0.0, -1450.0, 0.0]
        c0_boost = 55.0
        tiles = [0] * 140

        for t in range(T):
            cars = _default_teammates_and_opponents(ts)
            t0 = False
            goal_val = 0

            if t < 14:
                c0_vel[1] = max(-2050.0, c0_vel[1] - 45.0)
                c0_pos[1] += c0_vel[1] * dt
                bp[1] += bv[1] * dt
            elif t == 14:
                # Blue hits ball into OWN (-Y) net!
                c0_pos[1] = bp[1] + 115.0
                bv = [80.0, -2650.0, 180.0]
                t0 = True
                events.append({"tick": t, "label": "Blue mishit toward own net"})
            elif t < 33:
                c0_vel[1] *= 0.94
                c0_pos[1] += c0_vel[1] * dt
                bp[0] += bv[0] * dt
                bp[1] += bv[1] * dt
                bv[2] += GRAVITY_Z * dt
                bp[2] = max(SOCCAR_BALL_RADIUS, bp[2] + bv[2] * dt)
                if bp[1] < -ARENA_HALF_Y + 40.0:
                    bp[1] = -ARENA_HALF_Y - 40.0
                if t == 25:
                    tiles[25] = 1
            elif t == 33:
                bp = [0.0, -ARENA_HALF_Y - 120.0, 180.0]
                goal_val = 2  # Orange scores!
                tiles[25] = 2
                events.append({"tick": t, "label": "Own goal conceded!"})
            else:
                bp = [0.0, -ARENA_HALF_Y - 140.0, 160.0]
                bv = [0.0, -300.0, 0.0]

            cars[0] = {
                "pos": tuple(c0_pos),
                "vel": tuple(c0_vel),
                "fwd": (0.0, -1.0, 0.0),
                "boost": c0_boost,
                "touched": t0,
            }
            states.append(_make_state_tick(
                n_cars, n_blue, tuple(bp), tuple(bv), cars,
                tiles=list(tiles), ball_charge=0, target_team=0,
            ))
            goals.append(goal_val)

    elif scenario_id == "demolition":
        T = 36
        bp = [-1500.0, 700.0, SOCCAR_BALL_RADIUS]
        bv = [40.0, 60.0, 0.0]
        c0_pos = [300.0, -700.0, CAR_Z]
        c0_vel = [0.0, 1500.0, 0.0]
        c0_boost = 95.0
        o0_pos = [300.0, 2650.0, CAR_Z]
        o0_vel = [0.0, -120.0, 0.0]
        o0_demoed = False

        for t in range(T):
            cars = _default_teammates_and_opponents(ts)
            bp[0] += bv[0] * dt
            bp[1] += bv[1] * dt

            if t < 17:
                c0_vel[1] = min(2280.0, c0_vel[1] + 65.0)
                c0_pos[1] += c0_vel[1] * dt
                c0_boost = max(30.0, c0_boost - 3.2)
                o0_pos[1] += o0_vel[1] * dt
            elif t == 17:
                # Hard supersonic bump contact (distance < 220, delta_v >= 450)
                c0_pos = [300.0, o0_pos[1] - 180.0, CAR_Z]
                c0_vel = [0.0, 2280.0, 0.0]
                o0_vel = [0.0, 650.0, 80.0]
                events.append({"tick": t, "label": "Supersonic bump"})
            elif t < 20:
                c0_pos[1] += c0_vel[1] * dt
                o0_pos[1] += o0_vel[1] * dt
            elif t == 20:
                # Demolition!
                c0_pos = [300.0, o0_pos[1] - 90.0, CAR_Z]
                o0_demoed = True
                o0_vel = [0.0, 0.0, 0.0]
                events.append({"tick": t, "label": "Orange defender demolished!"})
            else:
                c0_vel[1] *= 0.96
                c0_pos[1] += c0_vel[1] * dt

            cars[0] = {
                "pos": tuple(c0_pos),
                "vel": tuple(c0_vel),
                "fwd": (0.0, 1.0, 0.0),
                "boost": c0_boost,
                "supersonic": c0_vel[1] >= 2150.0,
                "powerup": 4 if t >= 14 else 0,
                "powerup_active": 17 <= t <= 22,
            }
            cars[n_blue] = {
                "pos": tuple(o0_pos),
                "vel": tuple(o0_vel),
                "fwd": (0.0, -1.0, 0.0),
                "boost": 40.0,
                "is_demoed": o0_demoed,
            }
            states.append(_make_state_tick(
                n_cars, n_blue, tuple(bp), tuple(bv), cars,
                ball_charge=0, target_team=1,
            ))
            goals.append(0)

    elif scenario_id == "wall_clear":
        T = 42
        bp = [ARENA_HALF_X - 110.0, -1400.0, 340.0]
        bv = [10.0, 620.0, 360.0]
        c0_pos = [2650.0, -2500.0, CAR_Z]
        c0_vel = [1100.0, 950.0, 0.0]
        c0_boost = 70.0
        target_team = 0

        for t in range(T):
            cars = _default_teammates_and_opponents(ts)
            t0 = False
            on_g = True
            up_vec = (0.0, 0.0, 1.0)

            if t < 10:
                # Approach right wall curve
                c0_pos[0] = min(ARENA_HALF_X - 40.0, c0_pos[0] + 150.0)
                c0_pos[1] += 85.0
                c0_vel = [1400.0, 1100.0, 0.0]
                c0_boost = max(35.0, c0_boost - 1.5)
            elif t < 18:
                # Climb sidewall
                frac = (t - 10) / 8.0
                c0_pos[0] = ARENA_HALF_X - 25.0
                c0_pos[1] += 105.0
                c0_pos[2] = CAR_Z + 660.0 * frac
                c0_vel = [0.0, 1250.0, 820.0]
                up_vec = (-1.0, 0.0, 0.0)
                c0_boost = max(25.0, c0_boost - 1.8)
                if t == 10:
                    events.append({"tick": t, "label": "Climb right sidewall"})
            elif t == 18:
                # Boom clear off the sidewall!
                c0_pos = [ARENA_HALF_X - 35.0, bp[1] - 95.0, bp[2] - 20.0]
                c0_vel = [-300.0, 1350.0, 420.0]
                bv = [-1280.0, 2350.0, 460.0]
                up_vec = (-0.85, 0.0, 0.52)
                t0 = True
                target_team = 1
                events.append({"tick": t, "label": "Sidewall clear boom"})
            else:
                on_g = c0_pos[2] <= CAR_Z + 1.0
                if not on_g:
                    c0_vel[0] = -420.0
                    c0_vel[2] += GRAVITY_Z * dt
                    c0_pos[0] = max(1800.0, c0_pos[0] + c0_vel[0] * dt)
                    c0_pos[1] += c0_vel[1] * dt * 0.65
                    c0_pos[2] = max(CAR_Z, c0_pos[2] + c0_vel[2] * dt)
                    if c0_pos[2] <= CAR_Z + 1.0:
                        c0_pos[2] = CAR_Z
                        c0_vel[2] = 0.0
                        on_g = True

            if t != 18:
                bp[0] = min(ARENA_HALF_X - SOCCAR_BALL_RADIUS, max(-ARENA_HALF_X + SOCCAR_BALL_RADIUS, bp[0] + bv[0] * dt))
                bp[1] = min(ARENA_HALF_Y - SOCCAR_BALL_RADIUS, max(-ARENA_HALF_Y + SOCCAR_BALL_RADIUS, bp[1] + bv[1] * dt))
                bv[2] += GRAVITY_Z * dt
                bp[2] += bv[2] * dt
                if bp[2] < SOCCAR_BALL_RADIUS:
                    bp[2] = SOCCAR_BALL_RADIUS
                    bv[2] = abs(bv[2]) * 0.62

            cars[0] = {
                "pos": tuple(c0_pos),
                "vel": tuple(c0_vel),
                "fwd": _unit_vec(c0_vel[0], c0_vel[1], c0_vel[2], (0.0, 1.0, 0.0)),
                "up": up_vec,
                "boost": c0_boost,
                "on_ground": on_g,
                "touched": t0,
            }
            states.append(_make_state_tick(
                n_cars, n_blue, tuple(bp), tuple(bv), cars,
                ball_charge=1 if t >= 18 else 0, target_team=target_team,
            ))
            goals.append(0)

    return states, goals, events


# --------------------------------------------------------------------------- Reward Tester
def evaluate_reward_fn(
    reward_fn: Any,
    scenario_id: str,
    team_size: int = 2,
    *,
    recipe_components: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run any real EclipseRL RewardFn / CombinedReward tick-by-tick on a canonical scenario.

    Performs an exact 180-degree Z-flip Blue vs Orange symmetry verification and generates
    actionable diagnostics/warnings (dominance, boost-farm hacking, own-goal sign bugs, asymmetry).
    """
    if scenario_id not in REWARD_SCENARIOS_MAP:
        raise ValueError(f"Unknown scenario_id {scenario_id!r}; expected one of {list(REWARD_SCENARIOS_MAP)}")
    ts = max(1, min(3, int(team_size)))
    n_blue = ts
    states, goals, events = _build_scenario(scenario_id, team_size=ts)
    T = len(states)

    def _run_pass(pass_states: list[State], pass_goals: list[int], hero_idx: int, opp_idx: int):
        if hasattr(reward_fn, "reset"):
            reward_fn.reset()
        per_comp: dict[str, list[float]] = {}
        total_hero: list[float] = []
        total_opp: list[float] = []
        prev_st: State | None = None
        for st, g_int in zip(pass_states, pass_goals):
            g_t = torch.tensor([g_int], dtype=torch.int64)
            if isinstance(reward_fn, CombinedReward):
                term_dict = reward_fn(st, g_t, prev=prev_st)
            elif isinstance(reward_fn, ConfigurableReward):
                term_dict = {"reward": reward_fn(st, prev_st, g_t)}
            else:
                res = reward_fn(st, g_t)
                term_dict = res if isinstance(res, dict) else {"reward": res}
            prev_st = st

            tick_hero = 0.0
            tick_opp = 0.0
            for k, tensor in term_dict.items():
                v_h = float(tensor[0, hero_idx].item())
                v_o = float(tensor[0, opp_idx].item())
                if not math.isfinite(v_h):
                    v_h = 0.0
                if not math.isfinite(v_o):
                    v_o = 0.0
                per_comp.setdefault(k, []).append(round(v_h, 6))
                tick_hero += v_h
                tick_opp += v_o
            total_hero.append(round(tick_hero, 6))
            total_opp.append(round(tick_opp, 6))
        return per_comp, total_hero, total_opp

    # 1. Original pass (Blue car 0 vs Orange car n_blue)
    comp_series, hero_series, opp_series = _run_pass(states, goals, hero_idx=0, opp_idx=n_blue)

    # 2. 180-degree Z-rotated + team-swapped mirror pass (mirrored hero is now Orange at slot n_blue)
    mirror_states = [_mirror_state_180(st, n_blue) for st in states]
    mirror_goals = [2 if g == 1 else (1 if g == 2 else 0) for g in goals]
    _, mirror_orange_series, _ = _run_pass(mirror_states, mirror_goals, hero_idx=n_blue, opp_idx=0)

    max_sym_diff = 0.0
    for a, b in zip(hero_series, mirror_orange_series):
        diff = abs(a - b)
        if diff > max_sym_diff:
            max_sym_diff = diff
    symmetry_ok = max_sym_diff <= 1e-3

    # 3. Totals & percentage share of absolute reward magnitude
    totals: dict[str, float] = {}
    abs_totals: dict[str, float] = {}
    for k, vals in comp_series.items():
        totals[k] = round(sum(vals), 5)
        abs_totals[k] = round(sum(abs(v) for v in vals), 5)
    blue_total = round(sum(hero_series), 5)
    orange_total = round(sum(opp_series), 5)
    totals["total"] = blue_total

    sum_abs = sum(abs_totals.values())
    shares: dict[str, float] = {}
    for k, av in abs_totals.items():
        shares[k] = round((av / sum_abs * 100.0) if sum_abs > 1e-9 else 0.0, 2)

    series: dict[str, list[float]] = {**comp_series, "total": hero_series}

    # 4. Diagnostics & Warnings
    warnings: list[dict[str, str]] = []
    if not symmetry_ok:
        warnings.append({
            "level": "error",
            "code": "symmetry",
            "message": f"Symmetry warning: Blue/Orange mismatch detected (max tick diff {max_sym_diff:.4f}).",
        })

    if sum_abs < 1e-6:
        warnings.append({
            "level": "warn",
            "code": "zero_signal",
            "message": "Zero signal: no enabled reward component produced non-zero reward on this scenario.",
        })

    # Dominance check across enabled components
    if len(abs_totals) >= 2 and sum_abs > 1e-6:
        for k, pct in sorted(shares.items(), key=lambda kv: kv[1], reverse=True):
            is_goal_term = k in ("goal", "concede")
            threshold = 85.0 if (is_goal_term and scenario_id in ("shot_and_goal", "own_goal")) else 60.0
            if pct >= threshold:
                label = REWARD_CATALOG_MAP.get(k, {}).get("name", k)
                warnings.append({
                    "level": "warn",
                    "code": "dominance",
                    "message": f"Dominance warning: {label} ({k}) accounts for {pct:.1f}% of total reward magnitude.",
                })

    # Scenario-specific sanity diagnostics
    if scenario_id == "own_goal" and blue_total > 1e-3:
        warnings.append({
            "level": "error",
            "code": "own_goal_positive",
            "message": f"Own-goal check: net Blue reward was positive (+{blue_total:.2f}) on own_goal! Check concede weight.",
        })

    if scenario_id == "boost_farm":
        boost_gain = sum(totals.get(k, 0.0) for k in totals if k.startswith("boost_"))
        if boost_gain > 0.75 or blue_total > 1.0:
            warnings.append({
                "level": "warn",
                "code": "boost_farm_exploit",
                "message": (
                    f"Boost-farm risk: car earned +{blue_total:.2f} total (+{boost_gain:.2f} from boost terms) "
                    "while completely ignoring the ball."
                ),
            })

    if scenario_id == "shot_and_goal" and blue_total <= 0.0 and sum_abs > 1e-6:
        warnings.append({
            "level": "warn",
            "code": "shot_non_positive",
            "message": f"Goal check: net Blue reward on shot_and_goal was {blue_total:.2f} (expected positive).",
        })

    # Recipe weight sign checks
    if recipe_components:
        for comp in recipe_components:
            if not comp.get("enabled", True):
                continue
            cid = comp.get("id", "")
            w = float(comp.get("weight", 0.0))
            if cid == "concede" and w > 0.0:
                warnings.append({
                    "level": "error",
                    "code": "sign_inversion",
                    "message": f"Sign bug: 'concede' has a positive weight (+{w:g}), rewarding goals conceded!",
                })
            elif cid == "demoed" and w > 0.0:
                warnings.append({
                    "level": "error",
                    "code": "sign_inversion",
                    "message": f"Sign bug: 'demoed' has a positive weight (+{w:g}), rewarding getting demolished!",
                })

    return {
        "ok": True,
        "scenario": dict(REWARD_SCENARIOS_MAP[scenario_id]),
        "team_size": ts,
        "ticks": list(range(T)),
        "series": series,
        "totals": totals,
        "abs_totals": abs_totals,
        "shares": shares,
        "blue_total": blue_total,
        "orange_total": orange_total,
        "symmetry_ok": symmetry_ok,
        "max_symmetry_diff": round(max_sym_diff, 6),
        "warnings": warnings,
        "events": events,
    }


def test_reward_recipe(recipe: dict[str, Any], scenario_id: str = "shot_and_goal", team_size: int = 2) -> dict[str, Any]:
    """Compile a Studio reward recipe and evaluate it live on one of the 8 canonical scenarios."""
    norm = _normalize_reward_recipe(recipe)
    compiled = build_reward_from_recipe(norm, force_pytorch=True)
    return evaluate_reward_fn(
        compiled,
        scenario_id=scenario_id,
        team_size=team_size,
        recipe_components=norm["components"],
    )


test_reward_recipe.__test__ = False  # Prevent pytest from collecting this helper when imported in tests


# --------------------------------------------------------------------------- CustomScenarioSetter & State Sampling
class CustomScenarioSetter:
    """Parametric EclipseRL State Setter compatible with `eclipse_rl.Starts` and Studio 3D sampling.

    Can be passed directly into `Starts(custom=(0.3, setter))` during training or sampled directly
    on CPU via `sample_state_recipe`.
    """

    def __init__(self, **params: Any):
        merged = dict(CUSTOM_SETTER_DEFAULTS)
        for k, v in params.items():
            if k in merged and v is not None:
                if isinstance(merged[k], bool):
                    merged[k] = bool(v)
                else:
                    merged[k] = _safe_float(v, float(merged[k]))
        self.params: dict[str, Any] = merged

    @classmethod
    def from_params(cls, params: dict[str, Any] | None = None) -> "CustomScenarioSetter":
        return cls(**(params or {}))

    @staticmethod
    def _ordered(lo: float, hi: float) -> tuple[float, float]:
        return (lo, hi) if lo <= hi else (hi, lo)

    def _u(self, n: int, lo: float, hi: float, *shape: int, device: torch.device, gen: torch.Generator | None = None) -> torch.Tensor:
        a, b = self._ordered(float(lo), float(hi))
        if abs(b - a) < 1e-6:
            return torch.full((n, *shape), a, dtype=torch.float32, device=device)
        return a + (b - a) * torch.rand((n, *shape), device=device, generator=gen)

    def apply(self, s: Situation, *, generator: torch.Generator | None = None, clamp_to_walls: bool = False) -> None:
        """Populate `Situation` tensors in-place according to configured 3D ranges."""
        p = self.params
        n, C, dev = s.n, s.n_cars, s.device
        half = C // 2

        # Ball position
        bx = self._u(n, p["ball_x_min"], p["ball_x_max"], device=dev, gen=generator)
        by = self._u(n, p["ball_y_min"], p["ball_y_max"], device=dev, gen=generator)
        bz = self._u(n, p["ball_z_min"], p["ball_z_max"], device=dev, gen=generator)
        if clamp_to_walls:
            bx = bx.clamp(-ARENA_HALF_X + BALL_RADIUS + 5.0, ARENA_HALF_X - BALL_RADIUS - 5.0)
            by = by.clamp(-ARENA_HALF_Y + BALL_RADIUS + 5.0, ARENA_HALF_Y - BALL_RADIUS - 5.0)
            bz = bz.clamp(BALL_RADIUS + 2.0, ARENA_CEIL_Z - BALL_RADIUS - 5.0)
        s.ball[:, 0] = bx
        s.ball[:, 1] = by
        s.ball[:, 2] = bz

        # Ball velocity: random direction scaled by [ball_speed_min, ball_speed_max]
        dir_raw = torch.randn((n, 3), device=dev, generator=generator)
        dir_raw[:, 2] *= 0.35
        dir_norm = torch.nn.functional.normalize(dir_raw, dim=-1)
        bspd = self._u(n, p["ball_speed_min"], p["ball_speed_max"], 1, device=dev, gen=generator)
        s.ball[:, 3:6] = dir_norm * bspd
        s.ball[:, 6:9] = 0.0

        # Blue cars
        b_cx = self._u(n, p["car_blue_x_min"], p["car_blue_x_max"], half, device=dev, gen=generator)
        b_cy = self._u(n, p["car_blue_y_min"], p["car_blue_y_max"], half, device=dev, gen=generator)
        b_cz = self._u(n, p["car_blue_z_min"], p["car_blue_z_max"], half, device=dev, gen=generator)
        if clamp_to_walls:
            b_cx = b_cx.clamp(-3700.0, 3700.0)
            b_cy = b_cy.clamp(-4800.0, 4800.0)
            b_cz = b_cz.clamp(CAR_Z, ARENA_CEIL_Z - 120.0)

        if p["mirror_teams"]:
            o_cx = -b_cx
            o_cy = -b_cy
            o_cz = b_cz.clone()
        else:
            o_cx = self._u(n, p["car_orange_x_min"], p["car_orange_x_max"], C - half, device=dev, gen=generator)
            o_cy = self._u(n, p["car_orange_y_min"], p["car_orange_y_max"], C - half, device=dev, gen=generator)
            o_cz = self._u(n, p["car_orange_z_min"], p["car_orange_z_max"], C - half, device=dev, gen=generator)
            if clamp_to_walls:
                o_cx = o_cx.clamp(-3700.0, 3700.0)
                o_cy = o_cy.clamp(-4800.0, 4800.0)
                o_cz = o_cz.clamp(CAR_Z, ARENA_CEIL_Z - 120.0)

        s.cars[:, :half, 0] = b_cx
        s.cars[:, :half, 1] = b_cy
        s.cars[:, :half, 2] = b_cz
        s.cars[:, half:, 0] = o_cx
        s.cars[:, half:, 1] = o_cy
        s.cars[:, half:, 2] = o_cz

        # Orientation (yaw)
        spread = float(p["car_yaw_spread"])
        if p["face_ball"]:
            d = s.ball[:, None, 0:3] - s.cars[..., 0:3]
            yaw = torch.atan2(d[..., 1], d[..., 0]) + self._u(n, -spread, spread, C, device=dev, gen=generator)
        else:
            base_yaw = torch.where(s.cars[..., 19] > 0.5, -math.pi * 0.5, math.pi * 0.5)
            yaw = base_yaw + self._u(n, -spread, spread, C, device=dev, gen=generator)

        zeros = torch.zeros_like(yaw)
        ones = torch.ones_like(yaw)
        s.cars[..., 9:15] = torch.stack((yaw.cos(), yaw.sin(), zeros, zeros, zeros, ones), dim=-1)

        # Speed & boost & ground flag
        cspd = self._u(n, p["car_speed_min"], p["car_speed_max"], C, 1, device=dev, gen=generator)
        s.cars[..., 3:6] = s.cars[..., 9:12] * cspd
        s.cars[..., 15] = self._u(n, p["car_boost_min"], p["car_boost_max"], C, device=dev, gen=generator)
        s.cars[..., 16] = (s.cars[..., 2] <= CAR_Z + 15.0).to(torch.float32)
        s.cars[..., 17] = 1.0
        s.cars[:, :half, 19] = 0.0
        s.cars[:, half:, 19] = 1.0

    def __call__(self, s: Situation) -> None:
        self.apply(s, clamp_to_walls=True)


def _fill_kickoff_situation(s: Situation, generator: torch.Generator | None = None) -> None:
    """Populate a `Situation` with genuine regulation Rocket League kickoff spawns."""
    n, C, dev = s.n, s.n_cars, s.device
    half = C // 2
    s.ball.zero_()
    s.ball[:, 2] = SOCCAR_BALL_RADIUS
    s.pads.fill_(1.0)
    s.cars.zero_()
    s.cars[..., 15] = 33.0
    s.cars[..., 16] = 1.0
    s.cars[..., 17] = 1.0
    s.cars[:, half:, 19] = 1.0

    for row in range(n):
        perm = torch.randperm(len(_BLUE_KICKOFF_SLOTS), generator=generator).tolist()[:half]
        for slot_idx, ko_idx in enumerate(perm):
            bx, by, yaw_deg = _BLUE_KICKOFF_SLOTS[ko_idx]
            yaw_b = math.radians(yaw_deg)
            yaw_o = yaw_b + math.pi
            # Blue car
            s.cars[row, slot_idx, 0] = bx
            s.cars[row, slot_idx, 1] = by
            s.cars[row, slot_idx, 2] = CAR_Z
            s.cars[row, slot_idx, 9] = math.cos(yaw_b)
            s.cars[row, slot_idx, 10] = math.sin(yaw_b)
            s.cars[row, slot_idx, 14] = 1.0
            # Mirrored Orange car
            oi = half + slot_idx
            s.cars[row, oi, 0] = -bx
            s.cars[row, oi, 1] = -by
            s.cars[row, oi, 2] = CAR_Z
            s.cars[row, oi, 9] = math.cos(yaw_o)
            s.cars[row, oi, 10] = math.sin(yaw_o)
            s.cars[row, oi, 14] = 1.0


def build_starts_from_recipe(recipe: dict[str, Any], pool: int = 4096) -> Starts | None:
    """Compile a Studio state recipe into an EclipseRL `Starts` object (None if 100% kickoff)."""
    norm = _normalize_state_recipe(recipe)
    enabled = [c for c in norm["components"] if c["enabled"] and c["weight"] > 0.0]
    if not enabled:
        return None
    total_w = sum(c["weight"] for c in enabled)
    if total_w <= 0.0:
        return None

    shares: dict[str, Any] = {}
    custom_idx = 0
    for comp in enabled:
        cid = comp["id"]
        frac = comp["weight"] / total_w
        if cid == "kickoff":
            # Kickoff is the implicit remainder (1 - sum(shares)) in EclipseRL's Starts!
            continue
        if cid in SITUATIONS:
            shares[cid] = shares.get(cid, 0.0) + frac
        elif cid == "custom":
            custom_idx += 1
            key = "custom" if custom_idx == 1 else f"custom_{custom_idx}"
            shares[key] = (frac, CustomScenarioSetter.from_params(comp["params"]))

    if not shares:
        return None
    # Clamp tiny floating-point overshoot so Starts validation never fails
    share_sum = sum(v[0] if isinstance(v, tuple) else v for v in shares.values())
    if share_sum > 1.0:
        scale = 0.999999 / share_sum
        for k, v in list(shares.items()):
            shares[k] = (v[0] * scale, v[1]) if isinstance(v, tuple) else (v * scale)
    return Starts(pool=pool, **shares)


build_state_setter_from_recipe = build_starts_from_recipe


def load_recipe_json(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a Studio reward or state recipe JSON file (handles both exported wrapper and raw recipe dicts)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return _extract_recipe(raw)


def _check_sample_warnings(ball_pos: list[float], cars: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Run bounds, wall-clip, car-overlap, and ball-overlap sanity checks on a sampled state."""
    warnings: list[dict[str, str]] = []
    bx, by, bz = ball_pos
    abx, aby = abs(bx), abs(by)

    # 1. Ball bounds & wall-clip
    if abx > ARENA_HALF_X or aby > ARENA_HALF_Y or bz < 0.0 or bz > ARENA_CEIL_Z or (abx + aby > ARENA_CORNER_SUM):
        warnings.append({
            "code": "out_of_bounds",
            "level": "error",
            "message": f"Ball out of bounds at ({bx:.0f}, {by:.0f}, {bz:.0f}).",
        })
    elif (
        abx > ARENA_HALF_X - BALL_RADIUS
        or aby > ARENA_HALF_Y - BALL_RADIUS
        or bz < BALL_RADIUS * 0.85
        or bz > ARENA_CEIL_Z - BALL_RADIUS
        or (abx + aby > ARENA_CORNER_SUM - 1.5 * BALL_RADIUS)
    ):
        warnings.append({
            "code": "wall_clip",
            "level": "warn",
            "message": f"Ball clips arena surface at ({bx:.0f}, {by:.0f}, {bz:.0f}).",
        })

    # 2. Car bounds & wall-clip
    car_r = 100.0
    for c in cars:
        cx, cy, cz = c["pos"]
        acx, acy = abs(cx), abs(cy)
        if acx > ARENA_HALF_X or acy > ARENA_HALF_Y or cz < 0.0 or cz > ARENA_CEIL_Z or (acx + acy > ARENA_CORNER_SUM):
            warnings.append({
                "code": "out_of_bounds",
                "level": "error",
                "message": f"Car #{c['id']} out of bounds at ({cx:.0f}, {cy:.0f}, {cz:.0f}).",
            })
        elif (
            acx > ARENA_HALF_X - car_r
            or acy > ARENA_HALF_Y - car_r
            or cz > ARENA_CEIL_Z - car_r
            or (acx + acy > ARENA_CORNER_SUM - 1.5 * car_r)
        ):
            warnings.append({
                "code": "wall_clip",
                "level": "warn",
                "message": f"Car #{c['id']} clips arena wall/corner at ({cx:.0f}, {cy:.0f}, {cz:.0f}).",
            })

    # 3. Car-car overlap
    for i in range(len(cars)):
        p1 = cars[i]["pos"]
        for j in range(i + 1, len(cars)):
            p2 = cars[j]["pos"]
            d = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)
            if d < 180.0:
                warnings.append({
                    "code": "car_overlap",
                    "level": "error",
                    "message": f"Cars #{cars[i]['id']} and #{cars[j]['id']} overlap (distance {d:.0f} uu < 180 uu).",
                })

    # 4. Car-ball overlap (allow clean roof dribble: xy < 60 and dz > 130)
    for c in cars:
        p = c["pos"]
        dx, dy, dz = bx - p[0], by - p[1], bz - p[2]
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        on_roof = math.hypot(dx, dy) < 60.0 and dz > 130.0
        if d < 150.0 and not on_roof:
            warnings.append({
                "code": "ball_overlap",
                "level": "warn",
                "message": f"Car #{c['id']} overlaps ball (distance {d:.0f} uu < 150 uu).",
            })

    return warnings


def _state_row_to_sample(row: torch.Tensor, n_cars: int, idx: int, source_component: str) -> dict[str, Any]:
    """Convert one `[BALL_W + C*CAR_W + N_PADS]` CPU tensor row into a Studio 3D sample dict."""
    ball_pos = [round(float(row[0].item()), 2), round(float(row[1].item()), 2), round(float(row[2].item()), 2)]
    ball_vel = [round(float(row[3].item()), 2), round(float(row[4].item()), 2), round(float(row[5].item()), 2)]
    cars_t = row[BALL_W:BALL_W + n_cars * CAR_W].view(n_cars, CAR_W)

    cars_out: list[dict[str, Any]] = []
    for c in range(n_cars):
        fx = float(cars_t[c, 9].item())
        fy = float(cars_t[c, 10].item())
        fz = float(cars_t[c, 11].item())
        ux = float(cars_t[c, 12].item())
        uy = float(cars_t[c, 13].item())
        uz = float(cars_t[c, 14].item())
        yaw = math.atan2(fy, fx)
        pitch = math.asin(max(-1.0, min(1.0, fz)))
        # Compute roll from right vector vs world Z
        rx = fy * uz - fz * uy
        ry = fz * ux - fx * uz
        rz = fx * uy - fy * ux
        roll = math.atan2(rz, max(1e-6, math.hypot(rx, ry))) if abs(fz) < 0.999 else 0.0
        cars_out.append({
            "id": c,
            "team": 1 if float(cars_t[c, 19].item()) > 0.5 else 0,
            "pos": [round(float(cars_t[c, 0].item()), 2), round(float(cars_t[c, 1].item()), 2), round(float(cars_t[c, 2].item()), 2)],
            "vel": [round(float(cars_t[c, 3].item()), 2), round(float(cars_t[c, 4].item()), 2), round(float(cars_t[c, 5].item()), 2)],
            "yaw": round(yaw, 4),
            "pitch": round(pitch, 4),
            "roll": round(roll, 4),
            "boost": round(float(cars_t[c, 15].item()), 1),
            "on_ground": bool(float(cars_t[c, 16].item()) > 0.5),
        })

    warnings = _check_sample_warnings(ball_pos, cars_out)
    return {
        "index": idx,
        "source_component": source_component,
        "ball": {"pos": ball_pos, "vel": ball_vel},
        "cars": cars_out,
        "warnings": warnings,
    }


def sample_state_recipe(
    recipe: dict[str, Any],
    count: int = 10,
    team_size: int | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Sample `count` 3D states from a Studio state recipe on CPU with sanity diagnostics."""
    norm = _normalize_state_recipe(recipe)
    cnt = max(1, min(64, int(_safe_float(count, 10))))
    ts = max(1, min(3, int(_safe_float(team_size if team_size is not None else norm["team_size"], 2))))
    n_cars = 2 * ts
    eff_seed = int(seed) if seed is not None else int(time.time_ns() & 0x7FFFFFFF)

    enabled = [c for c in norm["components"] if c["enabled"] and c["weight"] > 0.0]
    if not enabled:
        enabled = [{"id": "kickoff", "enabled": True, "weight": 100.0, "params": {}}]

    total_w = sum(c["weight"] for c in enabled)
    probs = [c["weight"] / total_w for c in enabled]

    norm_weights: dict[str, float] = {}
    for c, pr in zip(enabled, probs):
        norm_weights[c["id"]] = round(norm_weights.get(c["id"], 0.0) + pr * 100.0, 2)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(eff_seed)
    prev_rng_state = torch.get_rng_state()
    torch.manual_seed(eff_seed)
    try:
        # Allocate component index for each sample using weighted multinomial
        prob_t = torch.tensor(probs, dtype=torch.float32)
        picks = torch.multinomial(prob_t, num_samples=cnt, replacement=True, generator=gen).tolist()

        samples: list[dict[str, Any]] = []
        for idx, comp_idx in enumerate(picks):
            comp = enabled[comp_idx]
            cid = comp["id"]
            if cid == "kickoff":
                sit = Situation(1, n_cars, device="cpu")
                _fill_kickoff_situation(sit, generator=gen)
                row = sit.states[0]
            elif cid in SITUATIONS:
                # Generate valid built-in situation state using real eclipse_rl.starts
                fn = SITUATIONS[cid]
                row = None
                for _ in range(30):
                    sit = Situation(8, n_cars, device="cpu")
                    fn(sit)
                    valid_mask = sit.valid()
                    if bool(valid_mask.any()):
                        valid_rows = sit.states[valid_mask]
                        row = valid_rows[0]
                        if bool(torch.rand(1, generator=gen).item() < 0.5):
                            row = swap_sides(row.unsqueeze(0), n_cars)[0]
                        break
                if row is None:
                    sit = Situation(1, n_cars, device="cpu")
                    fn(sit)
                    row = sit.states[0]
            elif cid == "custom":
                sit = Situation(1, n_cars, device="cpu")
                setter = CustomScenarioSetter.from_params(comp["params"])
                # Do NOT silently clamp in sampler so out-of-bounds / wall-clip checks catch user mistakes!
                setter.apply(sit, generator=gen, clamp_to_walls=False)
                row = sit.states[0]
            else:
                raise ValueError(f"Unsupported state setter id: {cid!r}")

            samples.append(_state_row_to_sample(row, n_cars, idx, cid))
    finally:
        torch.set_rng_state(prev_rng_state)

    summary = {
        "total_warnings": 0,
        "out_of_bounds": 0,
        "wall_clip": 0,
        "car_overlap": 0,
        "ball_overlap": 0,
        "healthy": True,
    }
    for smp in samples:
        for w in smp["warnings"]:
            summary["total_warnings"] += 1
            code = w["code"]
            if code in summary:
                summary[code] += 1
    summary["healthy"] = summary["total_warnings"] == 0

    return {
        "ok": True,
        "count": len(samples),
        "team_size": ts,
        "seed": eff_seed,
        "normalized_weights": norm_weights,
        "samples": samples,
        "summary": summary,
    }


def generate_state_code(recipe: dict[str, Any]) -> str:
    """Generate clean, runnable, `ast.parse`-valid Python code instantiating `eclipse_rl.Starts`."""
    norm = _normalize_state_recipe(recipe)
    enabled = [c for c in norm["components"] if c["enabled"] and c["weight"] > 0.0]

    lines: list[str] = [
        f'"""Generated by EclipseRL State Setter Studio: {norm["name"]}."""',
    ]
    if not enabled or all(c["id"] == "kickoff" for c in enabled):
        lines.extend([
            "# 100% standard Rocket League kickoffs (pass starts=None to Env).",
            "starts = None",
        ])
        code = "\n".join(lines) + "\n"
        ast.parse(code)
        return code

    total_w = sum(c["weight"] for c in enabled)
    has_custom = any(c["id"] == "custom" for c in enabled)
    lines.append("from eclipse_rl.starts import Starts")
    if has_custom:
        lines.append("from eclipse_rl.ui.studio import CustomScenarioSetter")
    lines.append("")

    custom_defs: list[tuple[str, float]] = []
    builtin_shares: dict[str, float] = {}
    c_idx = 0
    for c in enabled:
        cid = c["id"]
        frac = round(c["weight"] / total_w, 6)
        if cid == "kickoff":
            continue
        if cid in SITUATIONS:
            builtin_shares[cid] = round(builtin_shares.get(cid, 0.0) + frac, 6)
        elif cid == "custom":
            c_idx += 1
            var_name = f"custom_setter_{c_idx}"
            lines.append(f"{var_name} = CustomScenarioSetter(")
            for k, v in c["params"].items():
                lines.append(f"    {k}={v!r},")
            lines.append(")")
            lines.append("")
            custom_defs.append((var_name, frac))

    # Ensure total share never exceeds 1.0 due to rounding
    raw_sum = sum(builtin_shares.values()) + sum(f for _, f in custom_defs)
    scale = (0.999999 / raw_sum) if raw_sum > 1.0 else 1.0

    lines.append("starts = Starts(")
    for k, f in builtin_shares.items():
        lines.append(f"    {k}={round(f * scale, 6)!r},")
    for idx_c, (var_name, f) in enumerate(custom_defs, start=1):
        key = "custom" if idx_c == 1 else f"custom_{idx_c}"
        lines.append(f"    {key}=({round(f * scale, 6)!r}, {var_name}),")
    lines.append(")")
    code = "\n".join(lines) + "\n"
    ast.parse(code)
    return code


# --------------------------------------------------------------------------- Persistent Studio Store
class StudioStore:
    """Thread-safe catalog, persistent user pool (`studio_pool.json`), and recipe exporter."""

    def __init__(self, runs_dir: str | os.PathLike[str] = "runs"):
        self.runs_dir = Path(runs_dir).resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.pool_path = self.runs_dir / "studio_pool.json"
        self.recipes_dir = self.runs_dir / "studio_recipes"
        self._lock = threading.Lock()
        self._builtin_reward_ids = {p["id"] for p in BUILTIN_REWARD_PRESETS}
        self._builtin_state_ids = {p["id"] for p in BUILTIN_STATE_PRESETS}

    def get_catalog(self) -> dict[str, Any]:
        return {
            "ok": True,
            "rewards": copy.deepcopy(REWARD_CATALOG),
            "scenarios": copy.deepcopy(REWARD_SCENARIOS),
            "state_setters": copy.deepcopy(STATE_SETTER_CATALOG),
            "arena_bounds": dict(ARENA_BOUNDS),
        }

    def _load_user_pool_locked(self) -> dict[str, list[dict[str, Any]]]:
        if not self.pool_path.is_file():
            return {"rewards": [], "states": []}
        try:
            data = json.loads(self.pool_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return {"rewards": [], "states": []}
            rewards = data.get("rewards") if isinstance(data.get("rewards"), list) else []
            states = data.get("states") if isinstance(data.get("states"), list) else []
            return {"rewards": rewards, "states": states}
        except Exception:
            return {"rewards": [], "states": []}

    def _save_user_pool_locked(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.pool_path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(self.pool_path))

    # ---- Reward Pool CRUD ----
    def list_reward_presets(self) -> list[dict[str, Any]]:
        with self._lock:
            user = self._load_user_pool_locked()["rewards"]
        return copy.deepcopy(BUILTIN_REWARD_PRESETS) + copy.deepcopy(user)

    def save_reward_preset(self, recipe: dict[str, Any]) -> dict[str, Any]:
        norm = _normalize_reward_recipe(recipe)
        norm["builtin"] = False
        pid = _slugify(norm.get("id") or norm["name"], "reward")
        if pid in self._builtin_reward_ids:
            pid = f"{pid}_custom"
        norm["id"] = pid
        if not norm.get("category") or norm["category"] == "All":
            norm["category"] = "Saved"

        with self._lock:
            pool = self._load_user_pool_locked()
            updated = False
            for i, existing in enumerate(pool["rewards"]):
                if existing.get("id") == pid:
                    pool["rewards"][i] = norm
                    updated = True
                    break
            if not updated:
                pool["rewards"].append(norm)
            self._save_user_pool_locked(pool)
        return copy.deepcopy(norm)

    def delete_reward_preset(self, preset_id: str) -> str:
        pid = str(preset_id or "").strip()
        if pid in self._builtin_reward_ids:
            raise ValueError(f"Cannot delete built-in reward preset: {pid!r}")
        with self._lock:
            pool = self._load_user_pool_locked()
            before = len(pool["rewards"])
            pool["rewards"] = [p for p in pool["rewards"] if p.get("id") != pid]
            if len(pool["rewards"]) == before:
                raise FileNotFoundError(f"Reward preset not found: {pid!r}")
            self._save_user_pool_locked(pool)
        return pid

    # ---- State Pool CRUD ----
    def list_state_presets(self) -> list[dict[str, Any]]:
        with self._lock:
            user = self._load_user_pool_locked()["states"]
        return copy.deepcopy(BUILTIN_STATE_PRESETS) + copy.deepcopy(user)

    def save_state_preset(self, recipe: dict[str, Any]) -> dict[str, Any]:
        norm = _normalize_state_recipe(recipe)
        norm["builtin"] = False
        pid = _slugify(norm.get("id") or norm["name"], "state")
        if pid in self._builtin_state_ids:
            pid = f"{pid}_custom"
        norm["id"] = pid
        if not norm.get("category") or norm["category"] == "All":
            norm["category"] = "Saved"

        with self._lock:
            pool = self._load_user_pool_locked()
            updated = False
            for i, existing in enumerate(pool["states"]):
                if existing.get("id") == pid:
                    pool["states"][i] = norm
                    updated = True
                    break
            if not updated:
                pool["states"].append(norm)
            self._save_user_pool_locked(pool)
        return copy.deepcopy(norm)

    def delete_state_preset(self, preset_id: str) -> str:
        pid = str(preset_id or "").strip()
        if pid in self._builtin_state_ids:
            raise ValueError(f"Cannot delete built-in state preset: {pid!r}")
        with self._lock:
            pool = self._load_user_pool_locked()
            before = len(pool["states"])
            pool["states"] = [p for p in pool["states"] if p.get("id") != pid]
            if len(pool["states"]) == before:
                raise FileNotFoundError(f"State preset not found: {pid!r}")
            self._save_user_pool_locked(pool)
        return pid

    # ---- Export recipe JSON for Launch tab (--reward-recipe / --state-recipe) ----
    def export_recipe(self, kind: str, name: str | None, recipe: dict[str, Any]) -> dict[str, Any]:
        k = str(kind or "").strip().lower()
        if k not in ("reward", "state"):
            raise ValueError(f"Invalid recipe kind {kind!r}; expected 'reward' or 'state'")
        norm = _normalize_reward_recipe(recipe) if k == "reward" else _normalize_state_recipe(recipe)
        export_name = str(name or norm["name"] or k).strip() or k
        norm["name"] = export_name
        slug = _slugify(export_name, k)
        filename = f"{slug}_{k}.json"
        self.recipes_dir.mkdir(parents=True, exist_ok=True)
        out_path = (self.recipes_dir / filename).resolve()
        try:
            out_path.relative_to(self.recipes_dir.resolve())
        except ValueError as exc:
            raise ValueError("Invalid recipe export name") from exc

        doc = {
            "schema": f"eclipse_rl.{k}_recipe.v1",
            "kind": k,
            "exported_at": time.time(),
            "recipe": norm,
        }
        tmp = out_path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(str(tmp), str(out_path))
        return {
            "ok": True,
            "kind": k,
            "name": export_name,
            "path": str(out_path),
            "relative_path": f"studio_recipes/{filename}",
            "cli_flag": "--reward-recipe" if k == "reward" else "--state-recipe",
        }


__all__ = [
    "ARENA_BOUNDS",
    "REWARD_CATALOG",
    "REWARD_SCENARIOS",
    "BUILTIN_REWARD_PRESETS",
    "STATE_SETTER_CATALOG",
    "BUILTIN_STATE_PRESETS",
    "CUSTOM_SETTER_DEFAULTS",
    "CombinedReward",
    "CustomScenarioSetter",
    "StudioStore",
    "build_reward_from_recipe",
    "generate_reward_code",
    "evaluate_reward_fn",
    "test_reward_recipe",
    "build_starts_from_recipe",
    "build_state_setter_from_recipe",
    "load_recipe_json",
    "sample_state_recipe",
    "generate_state_code",
]
