"""Download the metadata we host for the benchmarks and training sets.

We host only what we derived ourselves: camera files, sky masks, sparse depths, geo-alignment and
terrain height maps. The original images come from the upstream releases
(``scripts/data/prepare_benchmark.py``) and the satellite rasters from a map provider
(``scripts/data/fetch_satellite.py``).

    python scripts/download_data.py --dataset tandt                    # Tanks and Temples metadata (0.3 GB)
    python scripts/download_data.py --dataset dl3dv_benchmark          # DL3DV-Benchmark metadata (0.5 GB)
    python scripts/download_data.py --dataset tandt dl3dv_benchmark    # both

The file list and checksums live in ``data/hosted_files.json``; the archives are on the Hugging Face
Hub and are extracted into $OSMSPLAT_DATA_ROOT (default ./datasets).
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import tarfile
from pathlib import Path
from typing import List, Literal, Optional

import tyro

MANIFEST = Path(__file__).resolve().parents[1] / "data" / "hosted_files.json"
HF_DATA_REPO = "NianticSpatial/cross-view-splatter-data"
Dataset = Literal["tandt", "dl3dv_benchmark", "vigor_terrain", "vigor_extras"]
NEXT_STEPS = {
    "tandt": [
        "python scripts/data/prepare_benchmark.py tandt   # original images (if not done yet)",
        "python scripts/data/fetch_satellite.py tandt",
    ],
    "dl3dv_benchmark": [
        "python scripts/data/prepare_benchmark.py dl3dv   # original images (if not done yet)",
        "python scripts/data/fetch_satellite.py dl3dv",
    ],
    "vigor_terrain": ["python scripts/data/fetch_satellite.py vigor"],
    "vigor_extras": ["python scripts/data/fetch_satellite.py vigor"],
}


def sha256_of_file(path: Path, chunk_size: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_file(
    name: str, info: dict, source: str, local_source: Optional[Path], cache_dir: Path
) -> Path:
    if source == "local":
        assert local_source is not None, "--local-source is required with --source local"
        return local_source / name
    dst = cache_dir / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and sha256_of_file(dst) == info["sha256"]:
        return dst
    if source == "hf":
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(HF_DATA_REPO, name, repo_type="dataset", local_dir=str(cache_dir))
        )
    raise ValueError(f"Unknown source {source}")


def extract(tarball: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if tarball.suffix == ".zst":
        cmd = f"zstd -dc {shlex.quote(str(tarball))} | tar -C {shlex.quote(str(dest))} -xf -"
        subprocess.run(cmd, shell=True, check=True)
    else:
        with tarfile.open(tarball) as tar:
            tar.extractall(dest)


def main(
    dataset: List[Dataset],
    data_root: Path = Path(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets")),
    source: Literal["hf", "local"] = "hf",
    local_source: Optional[Path] = None,
    keep_archives: bool = False,
    verify: bool = True,
) -> None:
    """Download and extract hosted datasets.

    Args:
        dataset: One or more datasets to download (``--dataset tandt dl3dv_benchmark``).
        data_root: Extraction root (the loaders' ``paths.data_root``).
        source: ``hf`` (Hugging Face dataset repo, default) or ``local``.
        local_source: Directory holding the archives when ``--source local``.
        keep_archives: Keep the downloaded archives after extraction.
        verify: Verify sha256 checksums against ``data/hosted_files.json``.
    """
    manifest = json.loads(MANIFEST.read_text())
    wanted = {name: info for name, info in manifest["files"].items() if info["dataset"] in dataset}
    if not wanted:
        raise SystemExit(f"No files for {dataset} in {MANIFEST}")
    cache_dir = data_root / ".downloads"
    total = sum(i["size_bytes"] for i in wanted.values())
    print(f"{len(wanted)} archives, {total / 1e9:.1f} GB -> {data_root}")
    for name, info in wanted.items():
        print(f"- {name} ({info['size_bytes'] / 1e9:.2f} GB) [{info['license']}]")
        path = fetch_file(name, info, source, local_source, cache_dir)
        if verify:
            digest = sha256_of_file(path)
            if digest != info["sha256"]:
                raise RuntimeError(f"Checksum mismatch for {name}: {digest} != {info['sha256']}")
        extract(path, data_root / info.get("extract_to", "."))
        if not keep_archives and source != "local":
            path.unlink(missing_ok=True)
    print("\nDone. Remaining steps:")
    for step in dict.fromkeys(step for d in dataset for step in NEXT_STEPS[d]):
        print(f"  {step}")


if __name__ == "__main__":
    tyro.cli(main)
