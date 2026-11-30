"""Every shipped Hydra config must compose, resolve and contain no machine-specific paths."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS = REPO_ROOT / "configs"
FORBIDDEN = ("/mnt/", "/home/", "res-intern", "maturk", "/l2/", "'/l/")


def _names(group: str):
    return sorted(p.stem for p in (CONFIGS / group).glob("*.yaml"))


@pytest.fixture(autouse=True)
def _env(monkeypatch, tmp_path):
    monkeypatch.setenv("OSMSPLAT_DATA_ROOT", str(tmp_path / "datasets"))
    monkeypatch.setenv("OSMSPLAT_WEIGHTS_ROOT", str(tmp_path / "weights"))
    monkeypatch.setenv("OSMSPLAT_OUTPUT_ROOT", str(tmp_path / "outputs"))


def _compose(overrides):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        return compose(config_name="main", overrides=overrides)


@pytest.mark.parametrize("name", _names("evaluation"))
def test_evaluation_configs(name, tmp_path):
    cfg = _compose([f"+evaluation={name}"])
    text = str(OmegaConf.to_container(cfg, resolve=True))
    assert not any(tok in text for tok in FORBIDDEN), name
    assert str(cfg.checkpointing.load).endswith("cross_view_splatter_cvpr26.ckpt")
    assert cfg.wandb.mode == "offline"
    model_cfg = instantiate(cfg.model)
    assert model_cfg.name == "vggt"
    for ds_name, ds in cfg.datasets.items():
        assert str(ds.root).startswith(str(tmp_path / "datasets")), (name, ds_name, ds.root)
        if ds.view_sampler.name == "evaluation":
            assert (REPO_ROOT / ds.view_sampler.index_path).exists(), ds.view_sampler.index_path


@pytest.mark.parametrize("name", _names("experiment"))
def test_experiment_configs(name, tmp_path):
    cfg = _compose([f"+experiment={name}"])
    text = str(OmegaConf.to_container(cfg, resolve=True))
    assert not any(tok in text for tok in FORBIDDEN), name
    instantiate(cfg.model)
    for ds in cfg.datasets.values():
        assert str(ds.root).startswith(str(tmp_path / "datasets"))


def test_inference_config():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIGS)):
        cfg = compose(config_name="inference")
    assert "tandt" in cfg.datasets
    assert str(cfg.checkpointing.load).endswith("cross_view_splatter_cvpr26.ckpt")


def test_main_config_defaults_are_relative():
    cfg = _compose([])
    text = str(OmegaConf.to_container(cfg, resolve=True))
    assert not any(tok in text for tok in FORBIDDEN)
