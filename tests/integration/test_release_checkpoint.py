"""Checks that the exported release checkpoint is equivalent to the original training checkpoint.

Needs the original Lightning checkpoint and the exported one (see
scripts/export_release_checkpoint.py). Skipped when either file is missing.

    OSMSPLAT_ORIG_CKPT=pretrained_weights/epoch_187-step_23500.ckpt \
    OSMSPLAT_RELEASE_CKPT=release/cross_view_splatter_cvpr26.ckpt \
    pytest tests/integration/test_release_checkpoint.py -q
"""

import os
from pathlib import Path

import pytest
import torch

ORIG = Path(os.environ.get("OSMSPLAT_ORIG_CKPT", "pretrained_weights/epoch_187-step_23500.ckpt"))
RELEASE = Path(os.environ.get("OSMSPLAT_RELEASE_CKPT", "release/cross_view_splatter_cvpr26.ckpt"))

needs_release = pytest.mark.skipif(not RELEASE.exists(), reason="release checkpoint not available")
needs_original = pytest.mark.skipif(
    not ORIG.exists(), reason="original training checkpoint not available (maintainers only)"
)


@needs_release
@needs_original
def test_state_dicts_are_identical():
    orig = torch.load(ORIG, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    rel = torch.load(RELEASE, map_location="cpu", weights_only=False, mmap=True)
    assert "pytorch-lightning_version" in rel and "state_dict" in rel
    rel_sd = rel["state_dict"]
    orig_model = {k: v for k, v in orig.items() if not k.startswith("losses.")}
    assert set(orig_model) == set(rel_sd)
    for k, v in orig_model.items():
        assert v.dtype == rel_sd[k].dtype, k
        assert torch.equal(v, rel_sd[k]), k


@needs_release
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_release_checkpoint_loads_with_get_model():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from osmsplat.models import get_model

    configs = str(Path(__file__).resolve().parents[2] / "configs")
    with initialize_config_dir(version_base=None, config_dir=configs):
        cfg = compose(config_name="main", overrides=["+evaluation=tandt_benchmark"])
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    model = get_model(model_cfg=cfg.model, test_cfg=cfg.test, ckpt_path=str(RELEASE))
    n = sum(p.numel() for p in model.parameters())
    assert n > 1.5e9
    assert model.terrain_3dgs_head is not None and model.gaussian_head is not None
