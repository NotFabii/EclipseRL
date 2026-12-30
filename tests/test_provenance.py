"""Tests for EclipseRL transparent provenance metadata & PolyForm license packaging."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from eclipse_rl import BCConfig, BehavioralCloning, LookupTableAction, ReplayDataset, export_rlbot
from eclipse_rl.ppo import ActorCritic
from eclipse_rl.provenance import PROVENANCE_FRAMEWORK, PROVENANCE_LICENSE, PROVENANCE_REPOSITORY, checkpoint_provenance


def test_provenance_dict_structure():
    p = checkpoint_provenance(stage="ppo")
    assert p["framework"] == PROVENANCE_FRAMEWORK
    assert p["repository"] == PROVENANCE_REPOSITORY
    assert p["license"] == PROVENANCE_LICENSE
    assert p["stage"] == "ppo"
    assert "Required Notice:" in p["notice"]


def test_bc_checkpoint_and_rlbot_export_embed_provenance(tmp_path: Path):
    obs = torch.randn(32, 165)
    acts = torch.randint(0, 90, (32,))
    ds = ReplayDataset.from_dict({"obs": obs, "actions": acts})
    model = ActorCritic(165, 90, hidden=(32,))
    bc = BehavioralCloning(model, action_parser=LookupTableAction(device="cpu"), cfg=BCConfig(epochs=1, batch_size=16, amp="none"))
    bc.fit(ds)
    ckpt = tmp_path / "bc.pt"
    bc.save_checkpoint(str(ckpt))

    loaded = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    assert loaded["provenance"]["framework"] == PROVENANCE_FRAMEWORK
    assert loaded["provenance"]["license"] == PROVENANCE_LICENSE
    assert loaded["provenance"]["stage"] == "bc"

    out_dir = tmp_path / "bot_export"
    export_rlbot(str(ckpt), str(out_dir), name="ProvBot")
    info = json.loads((out_dir / "agent.json").read_text(encoding="utf-8"))
    assert info["provenance"]["framework"] == PROVENANCE_FRAMEWORK
    assert info["provenance"]["license"] == PROVENANCE_LICENSE
    assert info["provenance"]["stage"] == "rlbot_export"

    with np.load(str(out_dir / "policy.npz"), allow_pickle=False) as z:
        assert "__provenance__" in z.files
        npz_prov = json.loads(str(z["__provenance__"].item()))
        assert npz_prov["framework"] == PROVENANCE_FRAMEWORK
        assert npz_prov["license"] == PROVENANCE_LICENSE

    toml_txt = (out_dir / "bot.toml").read_text(encoding="utf-8")
    assert "Required Notice:" in toml_txt
    assert PROVENANCE_REPOSITORY in toml_txt
