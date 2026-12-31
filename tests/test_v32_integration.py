"""CPU-only integration checks for EclipseRL v3.2.0 shared glue wiring."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import pytest
import torch

import eclipse_rl
from eclipse_rl.log import TrainLog
from eclipse_rl.ppo import ActorCritic
from eclipse_rl.provenance import checkpoint_provenance
from eclipse_rl.ui.live_bridge import LiveBridge, normalize_metrics_record

ROOT = Path(__file__).resolve().parents[1]


def test_v32_public_exports_and_version():
    assert eclipse_rl.__version__ == "3.2.0"
    expected = [
        "AutoTuner",
        "AutoTunerConfig",
        "GNSMonitor",
        "HLGaussCritic",
        "PopArtValueNorm",
        "symlog",
        "symexp",
        "CurriculumStage",
        "StageCondition",
        "CurriculumScheduler",
        "make_default_curriculum",
        "DistillConfig",
        "PolicyDistiller",
        "distill_kl_loss",
        "SkillAnalyzer",
        "SkillRadarReport",
        "HighlightDetector",
        "CheckpointDiff",
        "compare_checkpoints",
        "LeagueManager",
        "LeagueConfig",
        "LeaguePlayer",
        "LeagueRole",
        "export_rlbot",
        "export_rlbot_onnx",
        "export_start_pool",
        "export_bc_dataset",
    ]
    for name in expected:
        assert hasattr(eclipse_rl, name), f"Missing top-level export: {name}"
    assert checkpoint_provenance(stage="ppo")["version"] == "3.2.0"


def test_export_rlbot_backend_dispatch(tmp_path: Path):
    ckpt = tmp_path / "tiny.pt"
    model = ActorCritic(165, 90, hidden=(32,))
    torch.save({"net": model.state_dict(), "cfg": {"hidden": (32,)}}, ckpt)

    out_np = tmp_path / "bot_numpy"
    eclipse_rl.export_rlbot(str(ckpt), str(out_np), name="NumpyBot", backend="numpy")
    assert (out_np / "policy.npz").is_file()
    assert (out_np / "agent.json").is_file()

    with pytest.raises(ValueError, match="Unsupported export backend"):
        eclipse_rl.export_rlbot(str(ckpt), str(tmp_path / "bad"), backend="invalid")

    if importlib.util.find_spec("onnx") is not None:
        out_onnx = tmp_path / "bot_onnx"
        eclipse_rl.export_rlbot(str(ckpt), str(out_onnx), name="OnnxBot", backend="onnx")
        assert (out_onnx / "policy.onnx").is_file()
        info = json.loads((out_onnx / "agent.json").read_text(encoding="utf-8"))
        assert info["backend"] == "onnx"


def test_train_cli_v32_flags_and_curriculum_loader(tmp_path: Path):
    spec = importlib.util.spec_from_file_location("eclipse_train_cli", ROOT / "examples" / "train.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ap = mod.build_arg_parser()
    args = ap.parse_args([
        "--auto-tuner",
        "--kl-target", "0.02",
        "--critic-type", "hl_gauss",
        "--symlog-targets",
        "--popart",
        "--critic-lr", "0.001",
        "--critic-epochs", "2",
        "--policy-loss", "dual_clip",
        "--adv-clip", "5.0",
        "--curriculum", "default",
    ])
    assert args.auto_tuner is True
    assert args.kl_target == pytest.approx(0.02)
    assert args.critic_type == "hl_gauss"
    assert args.symlog_targets is True
    assert args.popart is True
    assert args.critic_lr == pytest.approx(0.001)
    assert args.critic_epochs == 2
    assert args.policy_loss == "dual_clip"
    assert args.adv_clip == pytest.approx(5.0)
    assert args.curriculum == "default"

    sched = mod.load_curriculum("default")
    assert isinstance(sched, eclipse_rl.CurriculumScheduler)
    assert len(sched.stages) >= 3

    cur_file = tmp_path / "cur.json"
    sched.to_json(cur_file)
    loaded = mod.load_curriculum(str(cur_file))
    assert isinstance(loaded, eclipse_rl.CurriculumScheduler)
    assert len(loaded.stages) == len(sched.stages)


def test_v32_gns_and_tuner_events_flow_to_csv_and_live_bridge(tmp_path: Path):
    info = {
        "steps": 100_000,
        "sps": 180_000.0,
        "reward": 1.25,
        "entropy": 1.8,
        "value_loss": 0.12,
        "policy_loss": -0.02,
        "clip_frac": 0.1,
        "approx_kl": 0.015,
        "explained_variance": 0.85,
        "lr": 0.00035,
        "signal_share_pct": 54.2,
        "grad_snr": 1.18,
        "b_crit": 42000.0,
        "weight_norm": 19.4,
        "dormant_frac": 0.025,
        "tuner_events": [{"kind": "lr_adjust", "reason": "kl_target", "lr": 0.00035}],
    }

    log = TrainLog(str(tmp_path), resume_at=0, tensorboard=False)
    log.write(1, info)
    log.close()

    with open(tmp_path / "log.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert float(rows[0]["signal_share_pct"]) == pytest.approx(54.2, rel=1e-4)
    assert float(rows[0]["grad_snr"]) == pytest.approx(1.18, rel=1e-4)
    assert float(rows[0]["b_crit"]) == pytest.approx(42000.0, rel=1e-4)
    assert float(rows[0]["weight_norm"]) == pytest.approx(19.4, rel=1e-4)
    parsed_events = json.loads(rows[0]["tuner_events"])
    assert isinstance(parsed_events, list) and parsed_events[0]["kind"] == "lr_adjust"

    rec = normalize_metrics_record(100_000, info)
    assert rec["signal_share_pct"] == pytest.approx(54.2)
    assert rec["grad_snr"] == pytest.approx(1.18)
    assert rec["b_crit"] == pytest.approx(42000.0)
    assert rec["weight_norm"] == pytest.approx(19.4)
    assert rec["dormant_frac"] == pytest.approx(0.025)
    assert rec["tuner_events"][0]["kind"] == "lr_adjust"

    with LiveBridge(tmp_path) as bridge:
        bridge.emit_metrics(100_000, info)
    lines = (tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    last = json.loads(lines[-1])
    assert last["signal_share_pct"] == pytest.approx(54.2)
    assert last["tuner_events"][0]["kind"] == "lr_adjust"


def test_packaging_and_license_attribution_intact():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "3.2.0"' in pyproject
    assert '"static/gamer/*"' in pyproject
    assert 'onnx = ["onnx", "onnxruntime"]' in pyproject

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "version: 3.2.0" in citation
    assert "date-released: 2026-12-31" in citation

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "### Version 3.2" in readme
    assert "PolyForm-Noncommercial-1.0.0" in readme
    assert "GoofPPO by Animentors" in readme
    assert (ROOT / "LICENSE").is_file()
    assert (ROOT / "NOTICE").is_file()
