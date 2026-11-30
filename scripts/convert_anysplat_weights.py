"""Convert AnySplat weights into an osmsplat-compatible state dict (training initialisation).

The Cross-View Splatter model was initialised from AnySplat (which itself fine-tunes VGGT-1B).
This converts the public AnySplat checkpoint to our key names and spherical-harmonics degree so it
can be passed as ``model.pretrained_weights=...`` when training from scratch.

    python scripts/convert_anysplat_weights.py --src anysplat.pth --dst pretrained_weights/anysplat_sh1.pth
"""

from pathlib import Path

import torch
import tyro

from osmsplat.models import convert_anysplat_state_dict


def main(src: Path, dst: Path, sh_degree: int = 1) -> None:
    """Convert an AnySplat checkpoint.

    Args:
        src: AnySplat ``.pth`` / ``.safetensors`` state dict (e.g. from ``hf://lhjiang/anysplat``).
        dst: Output path for the converted state dict.
        sh_degree: Spherical-harmonics degree of the target Gaussian head (1 for the released model).
    """
    if src.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(src))
    else:
        state_dict = torch.load(src, map_location="cpu", weights_only=True)
        state_dict = state_dict.get("state_dict", state_dict)
    converted = convert_anysplat_state_dict(state_dict, sh_degree=sh_degree)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": converted}, dst)
    print(f"Wrote {dst} with {len(converted)} tensors")


if __name__ == "__main__":
    tyro.cli(main)
