"""Fetch the ORIGINAL benchmark images from their upstream releases and lay them out for the loaders.

We do not redistribute Tanks and Temples or DL3DV images. This script downloads them from the
original authors, places them where the data loaders expect them and verifies that they are the
exact files the paper numbers were computed on (checksums in ``data/benchmark_sources.json``).

    python scripts/data/prepare_benchmark.py tandt    # MVSNet-preprocessed Tanks and Temples (4.6 GB download)
    python scripts/data/prepare_benchmark.py dl3dv    # 40 DL3DV-10K-Benchmark scenes (13 GB, gated: see below)

Tanks and Temples: the 10 outdoor scenes are taken from the undistorted, MVSNet-format release of
Yao et al. (https://github.com/YoYo000/MVSNet#download; ``tankandtemples.zip`` and
``TAT_training_set_input.zip``). If the automatic Google Drive download is refused (quota), download
the two zips in a browser and pass ``--archives-dir <folder>``.

DL3DV: the scenes come from https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark . You must
accept the DL3DV-10K Terms of Use on that page with your own Hugging Face account and run
``hf auth login`` first.

Afterwards download our metadata (cameras, sky masks, sparse depths, geo-alignment) with
``scripts/download_data.py`` and the satellite rasters with ``scripts/data/fetch_satellite.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple, Union

import tyro

SOURCES = Path(__file__).resolve().parents[2] / "data" / "benchmark_sources.json"
DEFAULT_DATA_ROOT = Path(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"))


def load_sources(path: Path = SOURCES) -> Dict:
    return json.loads(path.read_text())


def sha256_of_file(path: Path, chunk_size: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def listing_digest(entries: Iterable[Tuple[str, str]]) -> str:
    """One checksum for a set of files: sha256 over the sorted ``<sha256>  <name>`` lines."""
    h = hashlib.sha256()
    for name, digest in sorted(entries):
        h.update(f"{digest}  {name}\n".encode())
    return h.hexdigest()


def folder_digest(folder: Path) -> Tuple[int, str]:
    """(number of files, listing digest) of the files directly inside ``folder``."""
    files = sorted(p for p in folder.iterdir() if p.is_file())
    return len(files), listing_digest((p.name, sha256_of_file(p)) for p in files)


def check_images(folder: Path, expected: Dict, what: str) -> bool:
    """Compare ``folder`` against the expected image count and digest; print the outcome."""
    if not folder.is_dir():
        print(f"  {what}: MISSING ({folder})")
        return False
    count, digest = folder_digest(folder)
    if count != expected["num_images"] or digest != expected["images_sha256"]:
        print(
            f"  {what}: MISMATCH ({count} images, expected {expected['num_images']}); "
            "these are not the files the benchmark was computed on"
        )
        return False
    print(f"  {what}: ok ({count} images)")
    return True


def _extract_members(zf: zipfile.ZipFile, prefix: str, sub: str, dest: Path) -> int:
    """Extract ``<prefix>/<sub>/*`` (flat) or the single file ``<prefix>/<sub>`` into ``dest``."""
    n = 0
    for info in zf.infolist():
        if info.is_dir():
            continue
        if info.filename == f"{prefix}/{sub}":
            target = dest
        elif info.filename.startswith(f"{prefix}/{sub}/"):
            # flat folders only; the basename keeps a hostile archive from writing outside dest
            target = dest / Path(info.filename).name
        else:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        n += 1
    return n


@dataclass
class Tandt:
    """Tanks and Temples: extract the 10 outdoor scenes from the MVSNet-preprocessed release."""

    data_root: Path = DEFAULT_DATA_ROOT
    """Dataset root (the loaders' ``paths.data_root``)."""
    archives_dir: Optional[Path] = None
    """Folder holding (or receiving) the two upstream zips; default ``<data_root>/.downloads``."""
    download: bool = True
    """Download missing zips from the MVSNet authors' Google Drive."""
    keep_archives: bool = False
    """Keep the zips after extraction."""
    verify_only: bool = False
    """Only verify an existing layout against the checksums."""

    def run(self) -> None:
        spec = load_sources()["tandt"]
        root = self.data_root / spec["root"]
        if not self.verify_only:
            self._extract(spec, root)
        ok = [
            check_images(root / scene / "images", info, scene)
            for scene, info in spec["scenes"].items()
        ]
        if not all(ok):
            raise SystemExit(
                "Tanks and Temples images are incomplete or differ from the benchmark."
            )
        print(
            f"\nTanks and Temples images are ready in {root}. Next:\n"
            "  python scripts/download_data.py --dataset tandt\n"
            "  python scripts/data/fetch_satellite.py tandt"
        )

    def _extract(self, spec: Dict, root: Path) -> None:
        archives_dir = self.archives_dir or (self.data_root / ".downloads")
        archives_dir.mkdir(parents=True, exist_ok=True)
        for name, info in spec["archives"].items():
            path = archives_dir / name
            if not path.exists():
                if not self.download:
                    raise SystemExit(f"{path} not found; download it from {info['url']}")
                self._download(name, info, path)
            print(f"verifying {name} ...")
            if sha256_of_file(path) != info["sha256"]:
                raise SystemExit(
                    f"{path} does not match the expected checksum; re-download it from {info['url']}"
                )
            with zipfile.ZipFile(path) as zf:
                for scene, sinfo in spec["scenes"].items():
                    if sinfo["archive"] != name:
                        continue
                    n = _extract_members(zf, sinfo["prefix"], "images", root / scene / "images")
                    _extract_members(zf, sinfo["prefix"], "cams", root / scene / "cams")
                    _extract_members(zf, sinfo["prefix"], "pair.txt", root / scene / "pair.txt")
                    print(f"  {scene}: {n} images")
            if not self.keep_archives and self.archives_dir is None:
                path.unlink()

    @staticmethod
    def _download(name: str, info: Dict, path: Path) -> None:
        import gdown

        print(f"downloading {name} ({info['size_bytes'] / 1e9:.1f} GB) from {info['url']}")
        if gdown.download(id=info["gdrive_id"], output=str(path), quiet=False) is None:
            raise SystemExit(
                f"Google Drive refused the download of {name} (usually a quota limit).\n"
                f"Download it in a browser from {info['url']} and re-run with --archives-dir <folder>."
            )


@dataclass
class Dl3dv:
    """DL3DV-Benchmark: download the 40 outdoor scenes from the official (gated) Hugging Face repo."""

    data_root: Path = DEFAULT_DATA_ROOT
    """Dataset root (the loaders' ``paths.data_root``)."""
    verify_only: bool = False
    """Only verify an existing layout against the checksums."""
    max_workers: int = 8
    """Parallel downloads."""

    def run(self) -> None:
        spec = load_sources()["dl3dv_benchmark"]
        root = self.data_root / spec["root"]
        if not self.verify_only:
            self._download(spec, root)
        ok = [
            check_images(root / scene / "gaussian_splat" / "images_4", info, scene[:16])
            for scene, info in spec["scenes"].items()
        ]
        if not all(ok):
            raise SystemExit("DL3DV images are incomplete or differ from the benchmark.")
        print(
            f"\nDL3DV-Benchmark images are ready in {root}. Next:\n"
            "  python scripts/download_data.py --dataset dl3dv_benchmark\n"
            "  python scripts/data/fetch_satellite.py dl3dv"
        )

    def _download(self, spec: Dict, root: Path) -> None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError

        patterns = [f"{s}/{p}" for s in spec["scenes"] for p in spec["patterns"]]
        print(f"downloading {len(spec['scenes'])} scenes from {spec['hf_repo']} -> {root}")
        try:
            snapshot_download(
                spec["hf_repo"],
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=str(root),
                max_workers=self.max_workers,
            )
        except (GatedRepoError, LocalTokenNotFoundError) as e:
            raise SystemExit(
                f"Access to {spec['hf_repo']} is gated ({type(e).__name__}).\n"
                f"1. Accept the DL3DV-10K Terms of Use at https://huggingface.co/datasets/{spec['hf_repo']}\n"
                "2. Log in with the same account: hf auth login\n"
                "3. Re-run this command."
            ) from e


Command = Union[Tandt, Dl3dv]

if __name__ == "__main__":
    tyro.cli(tyro.conf.OmitSubcommandPrefixes[Command]).run()
