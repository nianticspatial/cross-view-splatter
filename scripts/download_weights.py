"""Download the released Cross-View Splatter checkpoint (and optional extras).

    python scripts/download_weights.py                   # released model, from the Hugging Face Hub
    python scripts/download_weights.py --with-vggt       # + VGGT-1B init weights (training only)
    python scripts/download_weights.py --with-skyseg     # + sky segmentation ONNX (data prep only)

Files are stored in $OSMSPLAT_WEIGHTS_ROOT (default ./pretrained_weights); the released
checkpoint is verified against its published sha256.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import tyro

RELEASE_FILE = "cross_view_splatter_cvpr26.ckpt"
RELEASE_SHA256 = "a1097d3ff6624bcf9e788103e3d48d986f8790e71b2921e730644ad983c563d4"
RELEASE_HF_REPO = "NianticSpatial/cross-view-splatter"

VGGT_REPO, VGGT_FILE = "facebook/VGGT-1B", "model.pt"
SKYSEG_REPO, SKYSEG_FILE = "JianyuanWang/skyseg", "skyseg.onnx"


def sha256_of_file(path: Path, chunk_size: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def download_hf(repo_id: str, filename: str, dst_dir: Path, revision: Optional[str]) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo_id, filename=filename, local_dir=str(dst_dir), revision=revision
        )
    )


def main(
    weights_root: Path = Path(os.environ.get("OSMSPLAT_WEIGHTS_ROOT", "./pretrained_weights")),
    with_vggt: bool = False,
    with_skyseg: bool = False,
    revision: Optional[str] = None,
    verify: bool = True,
) -> None:
    """Download model weights from the Hugging Face Hub.

    Args:
        weights_root: Destination directory.
        with_vggt: Also download the VGGT-1B weights used to initialise training.
        with_skyseg: Also download the sky segmentation model used by scripts/data/run_sky_segment.py.
        revision: Optional git revision / tag of the Hugging Face repository.
        verify: Verify the sha256 of the released checkpoint.
    """
    weights_root.mkdir(parents=True, exist_ok=True)

    dst = weights_root / RELEASE_FILE
    if dst.exists() and (not verify or sha256_of_file(dst) == RELEASE_SHA256):
        print(f"{dst} already present")
    else:
        print(f"Downloading {RELEASE_FILE} (6.2 GB) from {RELEASE_HF_REPO} -> {weights_root}/")
        download_hf(RELEASE_HF_REPO, RELEASE_FILE, weights_root, revision)
        if verify:
            digest = sha256_of_file(dst)
            if digest != RELEASE_SHA256:
                raise RuntimeError(f"sha256 mismatch for {dst}: {digest} != {RELEASE_SHA256}")
            print("  sha256 OK")

    extras = []
    if with_vggt:
        extras.append((VGGT_REPO, VGGT_FILE))
    if with_skyseg:
        extras.append((SKYSEG_REPO, SKYSEG_FILE))
    for repo_id, filename in extras:
        print(f"Downloading {repo_id}/{filename} -> {weights_root}/")
        path = download_hf(repo_id, filename, weights_root, None)
        print(f"  saved to {path} ({path.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    tyro.cli(main)
