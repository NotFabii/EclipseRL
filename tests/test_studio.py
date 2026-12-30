"""Comprehensive CPU-safe tests for EclipseRL Reward & State Setter Studio backend."""
from __future__ import annotations

import ast
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from eclipse_rl.modes_rl import RewardFn
from eclipse_rl.starts import Starts
from eclipse_rl.ui.runner import RunManager, estimate_config
from eclipse_rl.ui.server import create_server
from eclipse_rl.ui.studio import (
    BUILTIN_REWARD_PRESETS,
    BUILTIN_STATE_PRESETS,
    CUSTOM_SETTER_DEFAULTS,
    REWARD_CATALOG,
    REWARD_SCENARIOS,
    STATE_SETTER_CATALOG,
    CombinedReward,
    CustomScenarioSetter,
    StudioStore,
    build_reward_from_recipe,
    build_starts_from_recipe,
    evaluate_reward_fn,
    generate_reward_code,
    generate_state_code,
    sample_state_recipe,
    test_reward_recipe,
)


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


@pytest.fixture
def studio_server(tmp_path: Path):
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


# --------------------------------------------------------------------------- 1. Catalog & Pool metadata
def test_catalog_structure_and_categories():
    cats = {r["category"] for r in REWARD_CATALOG}
    assert cats == {"core", "ball", "player", "combat", "modes"}
    assert len(REWARD_CATALOG) >= 19
    for item in REWARD_CATALOG:
        for key in ("id", "name", "category", "description", "default_weight", "params"):
            assert key in item
        assert isinstance(item["params"], list)
        for p in item["params"]:
            for pk in ("name", "type", "default", "min", "max", "step", "choices", "label"):
                assert pk in p

    assert len(REWARD_SCENARIOS) == 8
    assert {s["id"] for s in REWARD_SCENARIOS} == {
        "shot_and_goal",
        "aerial_touch",
        "kickoff_sprint",
        "defensive_save",
        "boost_farm",
        "own_goal",
        "demolition",
        "wall_clear",
    }
    assert len(BUILTIN_REWARD_PRESETS) == 10
    assert len(BUILTIN_STATE_PRESETS) == 7
    assert {s["id"] for s in STATE_SETTER_CATALOG} >= {"kickoff", "random", "air", "wall", "shot", "dribble", "custom"}


# --------------------------------------------------------------------------- 2. Reward Compiler & Live Tester (8 scenarios)
@pytest.mark.parametrize("scenario_id", [s["id"] for s in REWARD_SCENARIOS])
def test_reward_tester_all_eight_scenarios(scenario_id: str):
    recipe = {
        "name": "Comprehensive Test Recipe",
        "components": [
            {"id": "goal", "enabled": True, "weight": 10.0, "params": {}},
            {"id": "concede", "enabled": True, "weight": -10.0, "params": {}},
            {"id": "touch", "enabled": True, "weight": 1.0, "params": {}},
            {"id": "hard_touch", "enabled": True, "weight": 1.5, "params": {}},
            {"id": "air_touch", "enabled": True, "weight": 2.0, "params": {}},
            {"id": "ball_to_goal", "enabled": True, "weight": 0.5, "params": {}},
            {"id": "to_ball", "enabled": True, "weight": 0.2, "params": {}},
            {"id": "air", "enabled": True, "weight": 0.05, "params": {}},
            {"id": "boost_pickup", "enabled": True, "weight": 0.5, "params": {}},
            {"id": "bump", "enabled": True, "weight": 1.0, "params": {}},
            {"id": "demo", "enabled": True, "weight": 3.0, "params": {}},
            {"id": "demoed", "enabled": True, "weight": -3.0, "params": {}},
        ],
    }
    res = test_reward_recipe(recipe, scenario_id=scenario_id, team_size=2)
    assert res["ok"] is True
    assert res["scenario"]["id"] == scenario_id
    T = len(res["ticks"])
    assert 30 <= T <= 60
    assert len(res["series"]["total"]) == T
    assert res["symmetry_ok"] is True
    assert res["max_symmetry_diff"] < 1e-4
    assert abs(sum(res["shares"].values()) - 100.0) < 0.2
    assert len(res["events"]) >= 1

    # Scenario-specific genuine physics assertions
    tot = res["totals"]
    if scenario_id == "shot_and_goal":
        assert tot["goal"] == pytest.approx(10.0)
        assert tot["touch"] == pytest.approx(1.0)
        assert tot["hard_touch"] > 0.3
        assert tot["ball_to_goal"] > 0.5
        assert res["blue_total"] > 10.0
    elif scenario_id == "aerial_touch":
        assert tot["air_touch"] == pytest.approx(2.0)
        assert tot["air"] > 0.4
    elif scenario_id == "kickoff_sprint":
        assert tot["touch"] == pytest.approx(1.0)
        assert tot["to_ball"] > 0.5
        assert tot["boost_pickup"] > 0.0
    elif scenario_id == "defensive_save":
        assert tot["touch"] == pytest.approx(1.0)
        assert tot["hard_touch"] > 0.5
        assert tot["air_touch"] == pytest.approx(2.0)
    elif scenario_id == "boost_farm":
        assert tot["touch"] == pytest.approx(0.0)
        assert tot["boost_pickup"] > 1.0
    elif scenario_id == "own_goal":
        assert tot["concede"] == pytest.approx(-10.0)
        assert res["blue_total"] < 0.0
    elif scenario_id == "demolition":
        assert tot["bump"] >= 1.0
        assert tot["demo"] == pytest.approx(3.0)
    elif scenario_id == "wall_clear":
        assert tot["touch"] == pytest.approx(1.0)
        assert tot["hard_touch"] > 0.4


def test_reward_tester_scales_with_real_weights():
    base_recipe = {
        "name": "Weight Scale Check",
        "components": [
            {"id": "goal", "enabled": True, "weight": 5.0, "params": {}},
            {"id": "touch", "enabled": True, "weight": 1.0, "params": {}},
        ],
    }
    scaled_recipe = {
        "name": "Weight Scale Check 2x",
        "components": [
            {"id": "goal", "enabled": True, "weight": 15.0, "params": {}},
            {"id": "touch", "enabled": True, "weight": 3.0, "params": {}},
        ],
    }
    r1 = test_reward_recipe(base_recipe, "shot_and_goal", team_size=2)
    r2 = test_reward_recipe(scaled_recipe, "shot_and_goal", team_size=2)
    assert r2["totals"]["goal"] == pytest.approx(r1["totals"]["goal"] * 3.0)
    assert r2["totals"]["touch"] == pytest.approx(r1["totals"]["touch"] * 3.0)


def test_reward_tester_all_builtin_presets_and_modes():
    for preset in BUILTIN_REWARD_PRESETS:
        compiled = build_reward_from_recipe(preset)
        assert isinstance(compiled, CombinedReward)
        res = test_reward_recipe(preset, scenario_id="shot_and_goal", team_size=2)
        assert res["ok"] is True
        assert res["symmetry_ok"] is True, f"Preset {preset['id']} failed symmetry: {res['max_symmetry_diff']}"
        assert sum(res["abs_totals"].values()) > 0.1, f"Preset {preset['id']} produced zero reward!"


def test_reward_tester_detects_asymmetry_dominance_boost_farm_and_own_goal():
    # 1. Boost-farm dominance & exploit warning
    boost_hack_recipe = {
        "name": "Boost Hacker",
        "components": [
            {"id": "boost_pickup", "enabled": True, "weight": 6.0, "params": {}},
            {"id": "boost_held", "enabled": True, "weight": 0.05, "params": {}},
            {"id": "to_ball", "enabled": True, "weight": 0.05, "params": {}},
        ],
    }
    r_boost = test_reward_recipe(boost_hack_recipe, scenario_id="boost_farm", team_size=2)
    codes_boost = {w["code"] for w in r_boost["warnings"]}
    assert "boost_farm_exploit" in codes_boost
    assert "dominance" in codes_boost

    # 2. Own-goal sign inversion warning
    bad_sign_recipe = {
        "name": "Inverted Concede",
        "components": [
            {"id": "goal", "enabled": True, "weight": 10.0, "params": {}},
            {"id": "concede", "enabled": True, "weight": 10.0, "params": {}},  # BUG: positive!
            {"id": "touch", "enabled": True, "weight": 1.0, "params": {}},
        ],
    }
    r_own = test_reward_recipe(bad_sign_recipe, scenario_id="own_goal", team_size=2)
    codes_own = {w["code"] for w in r_own["warnings"]}
    assert "own_goal_positive" in codes_own
    assert "sign_inversion" in codes_own

    # 3. Genuine Blue/Orange asymmetry detection with an intentionally broken RewardFn
    class BrokenAsymmetricReward(RewardFn):
        def __call__(self, s, goal):
            # BUG: rewards world +Y position without flipping for Orange!
            return {"world_y_bias": (s.car_pos[..., 1] / 5120.0)}

    r_asym = evaluate_reward_fn(BrokenAsymmetricReward(), scenario_id="shot_and_goal", team_size=2)
    assert r_asym["symmetry_ok"] is False
    assert r_asym["max_symmetry_diff"] > 0.2
    assert any(w["code"] == "symmetry" for w in r_asym["warnings"])


# --------------------------------------------------------------------------- 3. State Setter Sampler, Compiler & Warnings
def test_state_sampler_all_builtins_and_determinism():
    for preset in BUILTIN_STATE_PRESETS:
        s1 = sample_state_recipe(preset, count=8, team_size=preset["team_size"], seed=1234)
        s2 = sample_state_recipe(preset, count=8, team_size=preset["team_size"], seed=1234)
        assert s1["ok"] is True
        assert s1["count"] == 8
        assert s1["samples"] == s2["samples"]
        assert abs(sum(s1["normalized_weights"].values()) - 100.0) < 0.2
        for smp in s1["samples"]:
            assert len(smp["ball"]["pos"]) == 3
            assert len(smp["ball"]["vel"]) == 3
            assert len(smp["cars"]) == 2 * preset["team_size"]

        # Verify build_starts_from_recipe produces valid CPU Starts (or None for 100% kickoff)
        starts = build_starts_from_recipe(preset, pool=32)
        if preset["id"] == "standard_kickoff":
            assert starts is None
        else:
            assert isinstance(starts, Starts)
            tensor = starts.build(2 * preset["team_size"], device="cpu")
            assert tensor.shape[0] >= 1
            assert bool(torch.isfinite(tensor).all())


def test_state_sampler_detects_oob_wall_clip_and_overlaps():
    # Out-of-bounds ball
    oob_recipe = {
        "name": "OOB Test",
        "components": [{
            "id": "custom",
            "enabled": True,
            "weight": 100.0,
            "params": {
                **CUSTOM_SETTER_DEFAULTS,
                "ball_x_min": 4500.0,
                "ball_x_max": 4500.0,
                "ball_y_min": 0.0,
                "ball_y_max": 0.0,
                "ball_z_min": 200.0,
                "ball_z_max": 200.0,
            },
        }],
    }
    res_oob = sample_state_recipe(oob_recipe, count=4, team_size=1, seed=7)
    assert res_oob["summary"]["out_of_bounds"] >= 4
    assert res_oob["summary"]["healthy"] is False

    # Wall-clip ball
    clip_recipe = {
        "name": "Wall Clip Test",
        "components": [{
            "id": "custom",
            "enabled": True,
            "weight": 100.0,
            "params": {
                **CUSTOM_SETTER_DEFAULTS,
                "ball_x_min": 4050.0,
                "ball_x_max": 4050.0,
                "ball_y_min": 0.0,
                "ball_y_max": 0.0,
                "ball_z_min": 200.0,
                "ball_z_max": 200.0,
            },
        }],
    }
    res_clip = sample_state_recipe(clip_recipe, count=4, team_size=1, seed=8)
    assert res_clip["summary"]["wall_clip"] >= 4
    assert res_clip["summary"]["healthy"] is False

    # Car-car & ball-car overlap
    overlap_recipe = {
        "name": "Overlap Test",
        "components": [{
            "id": "custom",
            "enabled": True,
            "weight": 100.0,
            "params": {
                **CUSTOM_SETTER_DEFAULTS,
                "ball_x_min": 0.0,
                "ball_x_max": 0.0,
                "ball_y_min": -1000.0,
                "ball_y_max": -1000.0,
                "ball_z_min": 93.0,
                "ball_z_max": 93.0,
                "car_blue_x_min": 0.0,
                "car_blue_x_max": 0.0,
                "car_blue_y_min": -1000.0,
                "car_blue_y_max": -1000.0,
                "car_orange_x_min": 0.0,
                "car_orange_x_max": 0.0,
                "car_orange_y_min": -1000.0,
                "car_orange_y_max": -1000.0,
                "mirror_teams": False,
            },
        }],
    }
    res_ov = sample_state_recipe(overlap_recipe, count=3, team_size=2, seed=9)
    assert res_ov["summary"]["car_overlap"] >= 3
    assert res_ov["summary"]["ball_overlap"] >= 3
    assert res_ov["summary"]["healthy"] is False


# --------------------------------------------------------------------------- 4. Python Codegen (ast.parse + exec)
def test_codegen_valid_and_executable_for_all_presets():
    for preset in BUILTIN_REWARD_PRESETS:
        code = generate_reward_code(preset)
        ast.parse(code)
        ns: dict = {}
        exec(code, ns)  # noqa: S102
        assert "reward_fn" in ns and ns["reward_fn"] is not None

    for preset in BUILTIN_STATE_PRESETS:
        code = generate_state_code(preset)
        ast.parse(code)
        ns = {}
        exec(code, ns)  # noqa: S102
        assert "starts" in ns
        if preset["id"] != "standard_kickoff":
            assert isinstance(ns["starts"], Starts)


# --------------------------------------------------------------------------- 5. Persistent StudioStore CRUD
def test_studio_store_persistence_and_guards(tmp_path: Path):
    store = StudioStore(tmp_path / "runs")
    assert len(store.list_reward_presets()) == len(BUILTIN_REWARD_PRESETS)
    assert len(store.list_state_presets()) == len(BUILTIN_STATE_PRESETS)

    # Save custom reward preset & verify persistence across fresh StudioStore instance
    saved = store.save_reward_preset({
        "name": "My Turbo Striker",
        "description": "Fast striker tuning",
        "tags": ["custom", "striker"],
        "components": [
            {"id": "goal", "enabled": True, "weight": 12.0, "params": {}},
            {"id": "hard_touch", "enabled": True, "weight": 2.5, "params": {}},
        ],
    })
    assert saved["builtin"] is False
    assert saved["id"] == "my_turbo_striker"
    assert (tmp_path / "runs" / "studio_pool.json").is_file()

    # Reload from disk
    store2 = StudioStore(tmp_path / "runs")
    ids = [p["id"] for p in store2.list_reward_presets()]
    assert "my_turbo_striker" in ids

    # Cannot delete built-in
    with pytest.raises(ValueError):
        store2.delete_reward_preset("starter_balanced_2v2")

    # Delete user preset
    assert store2.delete_reward_preset("my_turbo_striker") == "my_turbo_striker"
    assert "my_turbo_striker" not in [p["id"] for p in store2.list_reward_presets()]

    # Delete missing -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        store2.delete_reward_preset("nonexistent_id")


# --------------------------------------------------------------------------- 6. Full HTTP REST API tests
def test_studio_http_endpoints_end_to_end(studio_server):
    base = studio_server.url

    # CORS OPTIONS advertises DELETE
    status, headers, _ = _http_request(f"{base}/api/studio/catalog", method="OPTIONS")
    assert status == 204
    assert "DELETE" in headers.get("Access-Control-Allow-Methods", "")

    # GET /api/studio/catalog
    status, _, cat = _http_json(f"{base}/api/studio/catalog")
    assert status == 200
    assert cat["ok"] is True
    assert len(cat["rewards"]) >= 19
    assert len(cat["scenarios"]) == 8
    assert len(cat["state_setters"]) >= 7
    assert cat["arena_bounds"]["half_x"] == 4096.0

    # Reward Pool GET / POST / DELETE
    status, _, rpool = _http_json(f"{base}/api/studio/rewards/pool")
    assert status == 200
    assert len(rpool["presets"]) == 10

    my_reward = {
        "name": "API Custom Reward",
        "description": "Created via REST API",
        "components": [
            {"id": "goal", "enabled": True, "weight": 10.0, "params": {}},
            {"id": "concede", "enabled": True, "weight": -10.0, "params": {}},
            {"id": "touch", "enabled": True, "weight": 1.2, "params": {}},
        ],
    }
    status, _, created = _http_json(f"{base}/api/studio/rewards/pool", method="POST", body=my_reward)
    assert status == 200
    assert created["ok"] is True
    pid = created["preset"]["id"]
    assert pid == "api_custom_reward"

    # Cannot delete builtin -> 400
    status, _, _ = _http_json(f"{base}/api/studio/rewards/pool/starter_balanced_2v2", method="DELETE")
    assert status == 400

    # Delete user reward preset -> 200
    status, _, deleted = _http_json(f"{base}/api/studio/rewards/pool/{pid}", method="DELETE")
    assert status == 200
    assert deleted["deleted"] == pid

    # Delete again -> 404
    status, _, _ = _http_json(f"{base}/api/studio/rewards/pool/{pid}", method="DELETE")
    assert status == 404

    # POST /api/studio/rewards/test
    status, _, test_res = _http_json(
        f"{base}/api/studio/rewards/test",
        method="POST",
        body={"recipe": my_reward, "scenario_id": "shot_and_goal", "team_size": 2},
    )
    assert status == 200
    assert test_res["ok"] is True
    assert test_res["symmetry_ok"] is True
    assert test_res["totals"]["goal"] == pytest.approx(10.0)

    # POST /api/studio/rewards/codegen
    status, _, rcode = _http_json(f"{base}/api/studio/rewards/codegen", method="POST", body={"recipe": my_reward})
    assert status == 200
    assert rcode["valid_syntax"] is True
    ast.parse(rcode["code"])

    # State Pool GET / POST / DELETE
    status, _, spool = _http_json(f"{base}/api/studio/states/pool")
    assert status == 200
    assert len(spool["presets"]) == 7

    my_state = {
        "name": "API Custom Drill",
        "team_size": 2,
        "components": [
            {"id": "kickoff", "enabled": True, "weight": 30.0, "params": {}},
            {"id": "air", "enabled": True, "weight": 40.0, "params": {}},
            {"id": "custom", "enabled": True, "weight": 30.0, "params": dict(CUSTOM_SETTER_DEFAULTS)},
        ],
    }
    status, _, screated = _http_json(f"{base}/api/studio/states/pool", method="POST", body=my_state)
    assert status == 200
    spid = screated["preset"]["id"]
    assert spid == "api_custom_drill"

    status, _, sdel = _http_json(f"{base}/api/studio/states/pool/{spid}", method="DELETE")
    assert status == 200
    assert sdel["deleted"] == spid

    # POST /api/studio/states/sample
    status, _, sampled = _http_json(
        f"{base}/api/studio/states/sample",
        method="POST",
        body={"recipe": my_state, "count": 6, "team_size": 2, "seed": 42},
    )
    assert status == 200
    assert sampled["ok"] is True
    assert sampled["count"] == 6
    assert len(sampled["samples"]) == 6

    # POST /api/studio/states/codegen
    status, _, scode = _http_json(f"{base}/api/studio/states/codegen", method="POST", body={"recipe": my_state})
    assert status == 200
    assert scode["valid_syntax"] is True
    ast.parse(scode["code"])

    # POST /api/studio/export_recipe (reward + state)
    status, _, exp_r = _http_json(
        f"{base}/api/studio/export_recipe",
        method="POST",
        body={"kind": "reward", "name": "My Exported Reward", "recipe": my_reward},
    )
    assert status == 200
    assert exp_r["cli_flag"] == "--reward-recipe"
    assert Path(exp_r["path"]).is_file()

    status, _, exp_s = _http_json(
        f"{base}/api/studio/export_recipe",
        method="POST",
        body={"kind": "state", "name": "My Exported State", "recipe": my_state},
    )
    assert status == 200
    assert exp_s["cli_flag"] == "--state-recipe"
    assert Path(exp_s["path"]).is_file()

    # Invalid component returns 400
    status, _, err = _http_json(
        f"{base}/api/studio/rewards/test",
        method="POST",
        body={"recipe": {"name": "Bad", "components": [{"id": "nonexistent_reward"}]}, "scenario_id": "shot_and_goal"},
    )
    assert status == 400
    assert err["ok"] is False


# --------------------------------------------------------------------------- 7. Runner Launch CLI flags
def test_runner_reward_and_state_recipe_flags(tmp_path: Path):
    rm = RunManager(tmp_path / "runs", default_meshes="C:/meshes")

    # Empty/omitted -> not emitted
    cmd_clean = rm._build_train_cmd(tmp_path / "runs" / "clean", {"mode": "soccar", "reward_recipe": "", "state_recipe": ""}, "C:/meshes")
    assert "--reward-recipe" not in cmd_clean
    assert "--state-recipe" not in cmd_clean
    est_clean = estimate_config({"mode": "soccar", "reward_recipe": "", "state_recipe": ""})
    assert "--reward-recipe" not in est_clean["cli_command"]
    assert "--state-recipe" not in est_clean["cli_command"]

    # Present -> emitted accurately
    cfg = {
        "mode": "soccar",
        "reward_recipe": "runs/studio_recipes/striker_reward.json",
        "state_recipe": "runs/studio_recipes/mixed_state.json",
    }
    cmd = rm._build_train_cmd(tmp_path / "runs" / "with_recipes", cfg, "C:/meshes")
    assert cmd[cmd.index("--reward-recipe") + 1] == cfg["reward_recipe"]
    assert cmd[cmd.index("--state-recipe") + 1] == cfg["state_recipe"]

    est = estimate_config(cfg, default_meshes="C:/meshes")
    assert f"--reward-recipe {cfg['reward_recipe']}" in est["cli_command"]
    assert f"--state-recipe {cfg['state_recipe']}" in est["cli_command"]


# --------------------------------------------------------------------------- 8. train.py --reward-recipe / --state-recipe round-trip
def test_train_cli_recipe_parsing_and_cpu_roundtrip(tmp_path: Path):
    import importlib.util
    from eclipse_rl.ui.studio import build_state_setter_from_recipe, load_recipe_json

    store = StudioStore(tmp_path / "runs")
    reward_preset = BUILTIN_REWARD_PRESETS[0]
    state_preset = BUILTIN_STATE_PRESETS[1]  # mixed starts preset (non-kickoff)

    exp_r = store.export_recipe("reward", "cli_test_reward", reward_preset)
    exp_s = store.export_recipe("state", "cli_test_state", state_preset)

    train_path = Path(__file__).resolve().parents[1] / "examples" / "train.py"
    spec = importlib.util.spec_from_file_location("eclipse_train_cli_test", str(train_path))
    assert spec is not None and spec.loader is not None
    train_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_mod)

    args = train_mod.build_arg_parser().parse_args([
        "--meshes", "C:/meshes",
        "--reward-recipe", exp_r["path"],
        "--state-recipe", exp_s["path"],
    ])
    assert args.reward_recipe == exp_r["path"]
    assert args.state_recipe == exp_s["path"]

    # Round-trip both wrapped exported JSON and raw recipe JSON
    raw_r_path = tmp_path / "raw_reward.json"
    raw_r_path.write_text(json.dumps(reward_preset), encoding="utf-8")
    assert load_recipe_json(raw_r_path)["name"] == reward_preset["name"]

    reward_recipe, starts = train_mod.load_studio_recipes(args.reward_recipe, args.state_recipe, None)
    assert reward_recipe is not None
    reward_fn = build_reward_from_recipe(reward_recipe)
    assert isinstance(reward_fn, CombinedReward)
    assert isinstance(starts, Starts)

    # Also verify direct alias build_state_setter_from_recipe accepts wrapped export dict directly
    wrapped_state_doc = json.loads(Path(exp_s["path"]).read_text(encoding="utf-8"))
    starts_from_wrapped = build_state_setter_from_recipe(wrapped_state_doc, pool=16)
    assert isinstance(starts_from_wrapped, Starts)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Env GPU recipe test")
def test_train_studio_recipes_with_gpu_env(meshes, tmp_path: Path):
    from eclipse_rl import Env
    from eclipse_rl.ui.studio import build_state_setter_from_recipe, load_recipe_json

    store = StudioStore(tmp_path / "runs")
    exp_r = store.export_recipe("reward", "gpu_env_reward", BUILTIN_REWARD_PRESETS[0])
    exp_s = store.export_recipe("state", "gpu_env_state", BUILTIN_STATE_PRESETS[1])

    reward_fn = build_reward_from_recipe(load_recipe_json(exp_r["path"]))
    starts = build_state_setter_from_recipe(load_recipe_json(exp_s["path"]), pool=32)

    env = Env(meshes, n_sims=4, team_size=2, reward_fn=reward_fn, starts=starts)
    obs = env.reset()
    assert obs.shape[0] == 4 * 4
    assert bool(torch.isfinite(obs).all())

    for _ in range(4):
        actions = torch.zeros(env.n_agents, dtype=torch.long, device=env.device)
        obs, rew, term, trunc, goal = env.step(actions)
        assert rew.shape == (env.n_agents,)
        assert bool(torch.isfinite(rew).all())
        assert len(env.term_names) >= 1

