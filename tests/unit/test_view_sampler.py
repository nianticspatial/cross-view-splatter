import json
from pathlib import Path

import pytest
import torch
from dacite import Config, from_dict

from osmsplat.datasets.view_sampler.view_sampler_evaluation import (
    ViewSamplerEvaluation,
    ViewSamplerEvaluationCfg,
    resolve_index_path,
)
from osmsplat.evaluation.types import IndexEntry

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSET_JSONS = sorted((REPO_ROOT / "assets").glob("*.json"))


@pytest.mark.parametrize("path", ASSET_JSONS, ids=[p.name for p in ASSET_JSONS])
def test_evaluation_indices_are_valid_and_portable(path: Path):
    text = path.read_text()
    for token in ("/mnt/", "/home/", "/l/", "/l2/"):
        assert token not in text, f"{path.name} contains an absolute path ({token})"
    index = json.loads(text)
    assert len(index) > 0
    for scene, entry in index.items():
        e = from_dict(IndexEntry, entry, Config(cast=[tuple]))
        assert len(e.context) >= 1, scene
        assert len(set(e.context) & set(e.target)) == 0, f"{scene}: target views overlap context"


def test_resolve_index_path_from_repo_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # relative path does not exist in cwd ...
    p = resolve_index_path("assets/tandt_ideal_sweep_22_15.json")
    assert p.exists()  # ... but is found relative to the repository root
    with pytest.raises(FileNotFoundError):
        resolve_index_path("assets/does_not_exist.json")


def test_evaluation_view_sampler_returns_index_entries():
    cfg = ViewSamplerEvaluationCfg(
        name="evaluation", index_path="assets/tandt_ideal_sweep_22_15.json", num_context_views=2
    )
    sampler = ViewSamplerEvaluation(cfg, "test", False, False, None)
    ctx, tgt, cam = sampler.sample("Barn", torch.eye(4)[None], torch.eye(3)[None])
    assert ctx.dtype == torch.int64 and tgt.dtype == torch.int64
    assert ctx.numel() == 2 and tgt.numel() == 4
    assert cam is None
    with pytest.raises(ValueError):
        sampler.sample("not_a_scene", torch.eye(4)[None], torch.eye(3)[None])
