"""Export a weights-only release checkpoint from a Lightning training checkpoint.

The training checkpoints written by ``python -m osmsplat.main`` contain optimizer state, LR
schedulers, loop state and the weights of the (frozen) LPIPS loss network. This script strips
everything except the model weights so the file can be distributed, while staying loadable by
``osmsplat.models.get_model(ckpt_path=...)`` (Lightning's ``load_from_checkpoint``).

Example:
    python scripts/export_release_checkpoint.py \
        --src pretrained_weights/epoch_187-step_23500.ckpt \
        --dst release/cross_view_splatter_cvpr26.ckpt
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, Literal, Tuple

import torch
import tyro

DROP_PREFIXES = ("losses.",)  # loss networks (LPIPS) are rebuilt at runtime
KEEP_TOP_LEVEL = ("pytorch-lightning_version", "epoch", "global_step")
BF16_PREFIXES = ("aggregator.",)  # cast to bf16 at inference time anyway (see eval.py)


def strip_lightning_checkpoint(
    ckpt: Dict,
    drop_prefixes: Iterable[str] = DROP_PREFIXES,
    dtype: Literal["fp32", "bf16-aggregator"] = "fp32",
    metadata: Dict | None = None,
) -> Dict:
    """Return a minimal checkpoint dict containing only model weights.

    Args:
        ckpt: A Lightning checkpoint dictionary (``torch.load`` of a ``.ckpt`` file).
        drop_prefixes: ``state_dict`` key prefixes to drop.
        dtype: ``fp32`` keeps all tensors as saved; ``bf16-aggregator`` stores the (frozen)
            aggregator weights in bfloat16, halving the file size. Heads always stay fp32.
        metadata: Optional dictionary stored under ``osmsplat_release``.

    Returns:
        A dictionary with ``state_dict``, ``pytorch-lightning_version``, ``epoch``,
        ``global_step``, ``hyper_parameters`` and ``osmsplat_release`` keys.
    """
    state_dict = {
        k: v for k, v in ckpt["state_dict"].items() if not k.startswith(tuple(drop_prefixes))
    }
    if dtype == "bf16-aggregator":
        state_dict = {
            k: (
                v.to(torch.bfloat16) if k.startswith(BF16_PREFIXES) and v.is_floating_point() else v
            )
            for k, v in state_dict.items()
        }
    out = {k: ckpt[k] for k in KEEP_TOP_LEVEL if k in ckpt}
    out.setdefault("pytorch-lightning_version", "2.5.1")
    out["state_dict"] = state_dict
    out["hyper_parameters"] = {}
    out["osmsplat_release"] = dict(metadata or {})
    out["osmsplat_release"]["dtype"] = dtype
    out["osmsplat_release"]["num_parameters"] = int(sum(v.numel() for v in state_dict.values()))
    return out


def sha256_of_file(path: Path, chunk_size: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def main(
    src: Path,
    dst: Path = Path("release/cross_view_splatter_cvpr26.ckpt"),
    dtype: Literal["fp32", "bf16-aggregator"] = "fp32",
    paper: str = "Cross-View Splatter: Feed-Forward View Synthesis with Georeferenced Images (CVPR 2026), arXiv:2605.19656",
) -> Tuple[Path, str]:
    """Export a weights-only checkpoint.

    Args:
        src: Lightning training checkpoint.
        dst: Output path.
        dtype: Storage precision, see ``strip_lightning_checkpoint``.
        paper: Free-text provenance stored inside the checkpoint.
    """
    print(f"Loading {src} ...")
    ckpt = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
    n_before = sum(v.numel() for v in ckpt["state_dict"].values())
    out = strip_lightning_checkpoint(
        ckpt,
        dtype=dtype,
        metadata={
            "paper": paper,
            "source": src.name,
            "epoch": ckpt.get("epoch"),
            "global_step": ckpt.get("global_step"),
        },
    )
    n_after = out["osmsplat_release"]["num_parameters"]
    print(f"Parameters: {n_before / 1e6:.1f}M -> {n_after / 1e6:.1f}M (dropped {DROP_PREFIXES})")
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    digest = sha256_of_file(dst)
    dst.with_suffix(dst.suffix + ".sha256").write_text(f"{digest}  {dst.name}\n")
    info = {
        "file": dst.name,
        "size_bytes": dst.stat().st_size,
        "sha256": digest,
        **out["osmsplat_release"],
    }
    dst.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(f"Wrote {dst} ({dst.stat().st_size / 1e9:.2f} GB), sha256={digest}")
    return dst, digest


if __name__ == "__main__":
    tyro.cli(main)
