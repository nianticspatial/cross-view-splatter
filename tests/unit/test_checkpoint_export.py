import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from export_release_checkpoint import strip_lightning_checkpoint  # noqa: E402


def _fake_ckpt():
    return {
        "epoch": 3,
        "global_step": 42,
        "pytorch-lightning_version": "2.5.1",
        "state_dict": {
            "aggregator.blocks.0.w": torch.randn(4, 4),
            "depth_head.w": torch.randn(2, 2),
            "losses.0.lpips.net.w": torch.randn(3),
        },
        "optimizer_states": [{"state": {}}],
        "lr_schedulers": [{}],
        "loops": {"fit_loop": {}},
        "callbacks": {"ModelCheckpoint": {}},
    }


def test_strip_keeps_only_model_weights():
    ckpt = _fake_ckpt()
    out = strip_lightning_checkpoint(ckpt, metadata={"paper": "x"})
    assert set(out) == {
        "state_dict",
        "pytorch-lightning_version",
        "epoch",
        "global_step",
        "hyper_parameters",
        "osmsplat_release",
    }
    assert set(out["state_dict"]) == {"aggregator.blocks.0.w", "depth_head.w"}
    assert torch.equal(out["state_dict"]["depth_head.w"], ckpt["state_dict"]["depth_head.w"])
    assert out["pytorch-lightning_version"] == "2.5.1"
    assert out["osmsplat_release"]["paper"] == "x"
    assert out["osmsplat_release"]["num_parameters"] == 16 + 4


def test_strip_bf16_aggregator_only():
    out = strip_lightning_checkpoint(_fake_ckpt(), dtype="bf16-aggregator")
    assert out["state_dict"]["aggregator.blocks.0.w"].dtype == torch.bfloat16
    assert out["state_dict"]["depth_head.w"].dtype == torch.float32


def test_exported_checkpoint_roundtrips_through_torch(tmp_path):
    out = strip_lightning_checkpoint(_fake_ckpt())
    torch.save(out, tmp_path / "x.ckpt")
    loaded = torch.load(tmp_path / "x.ckpt", weights_only=False)
    assert "losses.0.lpips.net.w" not in loaded["state_dict"]
