"""Package the data that we host for download: our own metadata only.

No Tanks and Temples / DL3DV images and no satellite rasters are packaged. Users obtain the images
from the upstream releases with ``scripts/data/prepare_benchmark.py`` and the satellite rasters with
``scripts/data/fetch_satellite.py``. Produces tarballs + a ``manifest.json`` (file, size, sha256,
extraction target) in ``--out``.

    python scripts/release/pack_hosted_data.py tandt  --src /data/tanks_and_temples_outdoor --out release/data
    python scripts/release/pack_hosted_data.py dl3dv  --src /data/DL3DV-Benchmark            --out release/data
    python scripts/release/pack_hosted_data.py vigor-terrain --src /data/VIGOR --out release/data
    python scripts/release/pack_hosted_data.py vigor-extras  --src /data/VIGOR --out release/data
    python scripts/release/pack_hosted_data.py hosted-manifest      # writes data/hosted_files.json
    # checksums of the upstream images, used by prepare_benchmark.py to verify a user's download:
    python scripts/release/pack_hosted_data.py sources --tandt-src ... --tandt-archives ... --dl3dv-src ...
"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple, Union

import numpy as np
import tyro

SATELLITE_EXCLUDES = ("zenith_data", "zenith", "satellite")
MANIFEST_NAME = "manifest.json"


def sha256_of_file(path: Path, chunk_size: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _tar_filter(excludes: Sequence[str]):
    def flt(info: tarfile.TarInfo):
        parts = Path(info.name).parts
        if any(p in excludes for p in parts):
            return None
        return info

    return flt


def make_tarball(
    out: Path, src: Path, members: Sequence[str], arc_root: str, excludes: Sequence[str] = ()
) -> Path:
    """Create ``out`` (``.tar.gz``) containing ``src/<member>`` under ``<arc_root>/<member>``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz", compresslevel=6) as tar:
        for m in members:
            p = src / m
            if not p.exists():
                print(f"  warning: {p} missing, skipped")
                continue
            tar.add(p, arcname=f"{arc_root}/{m}", filter=_tar_filter(excludes))
    return out


def load_manifest(out_dir: Path) -> Dict:
    path = out_dir / MANIFEST_NAME
    return json.loads(path.read_text()) if path.exists() else {"files": {}}


def record(
    out_dir: Path, tarball: Path, dataset: str, extract_to: str, license_note: str, **extra
) -> None:
    manifest = load_manifest(out_dir)
    manifest["files"][tarball.name] = {
        "dataset": dataset,
        "size_bytes": tarball.stat().st_size,
        "sha256": sha256_of_file(tarball),
        "extract_to": extract_to,  # relative to $OSMSPLAT_DATA_ROOT
        "license": license_note,
        **extra,
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2))
    print(
        f"  {tarball.name}: {tarball.stat().st_size / 1e9:.2f} GB, sha256 {manifest['files'][tarball.name]['sha256'][:12]}..."
    )


TANDT_SCENES = (
    "Barn",
    "Courthouse",
    "Family",
    "Francis",
    "Horse",
    "Ignatius",
    "Lighthouse",
    "Playground",
    "Temple",
    "Truck",
)
DERIVED_LICENSE = (
    "Metadata derived by the Cross-View Splatter authors; non-commercial research use, "
    "subject to the terms of the source dataset."
)


@dataclass
class Tandt:
    """Tanks and Temples outdoor metadata: MVSNet cams, pair.txt, sky masks and sparse depths (no images)."""

    src: Path
    out: Path = Path("release/data")
    scenes: Tuple[str, ...] = TANDT_SCENES

    def run(self) -> None:
        members = []
        for s in self.scenes:
            members += [f"{s}/cams", f"{s}/pair.txt", f"sky_masks/{s}", f"sparse_depths/{s}"]
        tarball = make_tarball(
            self.out / "tandt_metadata.tar.gz",
            self.src,
            members,
            "tanks_and_temples_outdoor",
            SATELLITE_EXCLUDES + ("images", "scaled.xms"),
        )
        record(self.out, tarball, "tandt", ".", DERIVED_LICENSE)


@dataclass
class Dl3dv:
    """DL3DV-Benchmark metadata: sky masks, sparse depth maps and the ENU geo-alignment (no images)."""

    src: Path
    out: Path = Path("release/data")
    geo_json: Path = (
        Path(__file__).resolve().parents[2] / "data" / "dl3dv_point_cloud_transform_enu.json"
    )

    def run(self) -> None:
        scenes = [e["fields"]["name"] for e in json.loads(self.geo_json.read_text())]
        members = ["dl3dv_point_cloud_transform_enu.json"]
        for s in scenes:
            members += [
                f"DL3DV-10K-Benchmark_localizable/{s}/gaussian_splat/sparse_depth_maps",
                f"sky_masks/{s}",
            ]
        tarball = make_tarball(
            self.out / "dl3dv_benchmark_metadata.tar.gz",
            self.src,
            members,
            "DL3DV-Benchmark",
            SATELLITE_EXCLUDES + ("images_4", "sparse"),
        )
        record(self.out, tarball, "dl3dv_benchmark", ".", DERIVED_LICENSE)


@dataclass
class HostedManifest:
    """Write the committed ``data/hosted_files.json`` (read by ``download_data.py``) from the manifest."""

    out: Path = Path("release/data")
    dest: Path = Path(__file__).resolve().parents[2] / "data" / "hosted_files.json"
    hf_repo: str = "NianticSpatial/cross-view-splatter-data"

    def run(self) -> None:
        manifest = load_manifest(self.out)
        hosted = {"hf_repo": self.hf_repo, "files": manifest["files"]}
        self.dest.write_text(json.dumps(hosted, indent=1) + "\n")
        print(f"wrote {self.dest} ({len(manifest['files'])} files)")


def _listing_digest(entries) -> str:
    """Same definition as ``scripts/data/prepare_benchmark.py::listing_digest``."""
    h = hashlib.sha256()
    for name, digest in sorted(entries):
        h.update(f"{digest}  {name}\n".encode())
    return h.hexdigest()


@dataclass
class Sources:
    """Write ``data/benchmark_sources.json``: where the original images come from and their checksums."""

    tandt_src: Path
    """Local Tanks and Temples root (verified copy of the upstream scenes)."""
    tandt_archives: Path
    """Folder with ``tankandtemples.zip`` and ``TAT_training_set_input.zip`` from the MVSNet authors."""
    dl3dv_src: Path
    """Local DL3DV-Benchmark root."""
    dest: Path = Path(__file__).resolve().parents[2] / "data" / "benchmark_sources.json"
    dl3dv_repo: str = "DL3DV/DL3DV-10K-Benchmark"

    TANDT_ARCHIVES = {
        "tankandtemples.zip": (
            "1YArOJaX9WVLJh4757uE8AEREYkgszrCo",
            "tankandtemples/{group}/{scene}",
        ),
        "TAT_training_set_input.zip": (
            "1vOfxAMFJUalhZzydzJa1AluRhzG7ZxHS",
            "training_input/{scene}",
        ),
    }
    TANDT_GROUPS = {
        "Temple": "advanced",
        "Family": "intermediate",
        "Francis": "intermediate",
        "Horse": "intermediate",
        "Lighthouse": "intermediate",
        "Playground": "intermediate",
    }

    def run(self) -> None:
        import zipfile

        from huggingface_hub import HfApi

        tandt = {"root": "tanks_and_temples_outdoor", "archives": {}, "scenes": {}}
        for name, (gid, pattern) in self.TANDT_ARCHIVES.items():
            path = self.tandt_archives / name
            tandt["archives"][name] = {
                "gdrive_id": gid,
                "url": f"https://drive.google.com/file/d/{gid}",
                "listed_at": "https://github.com/YoYo000/MVSNet#download",
                "size_bytes": path.stat().st_size,
                "sha256": sha256_of_file(path),
            }
            with zipfile.ZipFile(path) as zf:
                names = set(zf.namelist())
                for scene in TANDT_SCENES:
                    prefix = pattern.format(group=self.TANDT_GROUPS.get(scene, ""), scene=scene)
                    images = sorted(
                        n
                        for n in names
                        if n.startswith(f"{prefix}/images/") and not n.endswith("/")
                    )
                    if not images:
                        continue
                    upstream = [
                        (Path(n).name, hashlib.sha256(zf.read(n)).hexdigest()) for n in images
                    ]
                    local = [
                        (p.name, sha256_of_file(p))
                        for p in sorted((self.tandt_src / scene / "images").iterdir())
                    ]
                    assert upstream == local, f"local {scene} differs from {name}"
                    tandt["scenes"][scene] = {
                        "archive": name,
                        "prefix": prefix,
                        "num_images": len(upstream),
                        "images_sha256": _listing_digest(upstream),
                    }
        assert set(tandt["scenes"]) == set(TANDT_SCENES), sorted(tandt["scenes"])
        tandt["scenes"] = {s: tandt["scenes"][s] for s in TANDT_SCENES}

        api = HfApi()
        geo = Path(__file__).resolve().parents[2] / "data" / "dl3dv_point_cloud_transform_enu.json"
        scenes = sorted(e["fields"]["name"] for e in json.loads(geo.read_text()))
        dl3dv = {
            "root": "DL3DV-Benchmark/DL3DV-10K-Benchmark_localizable",
            "hf_repo": self.dl3dv_repo,
            "patterns": [
                "gaussian_splat/images_4/*",
                "gaussian_splat/sparse/0/*",
                "gaussian_splat/transforms.json",
            ],
            "scenes": {},
        }
        for s in scenes:
            # upstream file list (names and sizes are public even though the files are gated)
            remote = {
                Path(f.path).name: f.size
                for f in api.list_repo_tree(
                    self.dl3dv_repo,
                    repo_type="dataset",
                    path_in_repo=f"{s}/gaussian_splat/images_4",
                )
                if hasattr(f, "size")
            }
            folder = (
                self.dl3dv_src
                / "DL3DV-10K-Benchmark_localizable"
                / s
                / "gaussian_splat"
                / "images_4"
            )
            for name, size in remote.items():
                assert (folder / name).stat().st_size == size, f"{s}/{name} differs from upstream"
            extra = sorted(p.name for p in folder.iterdir() if p.name not in remote)
            if extra:
                print(
                    f"  note: {s[:16]} has {len(extra)} local files that are not upstream: {extra[:3]}"
                )
            dl3dv["scenes"][s] = {
                "num_images": len(remote),
                "images_sha256": _listing_digest((n, sha256_of_file(folder / n)) for n in remote),
            }
            print(f"  {s[:16]}: {len(remote)} images")
        self.dest.write_text(
            json.dumps({"tandt": tandt, "dl3dv_benchmark": dl3dv}, indent=1) + "\n"
        )
        print(f"wrote {self.dest}")


@dataclass
class VigorTerrain:
    """VIGOR terrain height maps (float32 .npy, 512x512 @ 1 px/m) converted to float16 + zstd tarballs."""

    src: Path
    out: Path = Path("release/data")
    cities: Tuple[str, ...] = ("Chicago", "NewYork", "SanFrancisco", "Seattle")
    folder: str = "terrain_512m_1ppm"

    def run(self) -> None:
        for city in self.cities:
            src_dir = self.src / "zenith_data" / city / self.folder
            files = sorted(src_dir.glob("*.npy"))
            print(f"{city}: {len(files)} terrain tiles -> float16")
            with tempfile.TemporaryDirectory() as tmp:
                dst_dir = Path(tmp) / "VIGOR" / "zenith_data" / city / self.folder
                dst_dir.mkdir(parents=True)
                for f in files:
                    np.save(dst_dir / f.name, np.load(f).astype(np.float16))
                tarball = self.out / f"vigor_terrain_{city}.tar.zst"
                self.out.mkdir(parents=True, exist_ok=True)
                cmd = f"tar -C {shlex.quote(str(tmp))} -cf - VIGOR | zstd -T0 -3 -q -o {shlex.quote(str(tarball))} -f"
                subprocess.run(cmd, shell=True, check=True)
            record(
                self.out,
                tarball,
                "vigor_terrain",
                ".",
                "Terrain height maps derived from publicly available lidar DEMs.",
                city=city,
            )


@dataclass
class VigorExtras:
    """VIGOR corrected splits and sky masks (panoramas + UniK3D depths are NOT hosted)."""

    src: Path
    out: Path = Path("release/data")

    def run(self) -> None:
        tarball = make_tarball(
            self.out / "vigor_extras.tar.gz", self.src, ["splits_corrected", "sky_masks"], "VIGOR"
        )
        record(
            self.out,
            tarball,
            "vigor_extras",
            ".",
            "VIGOR (Zhu et al. 2021) derived data; splits from SliceMatch/CCVPE authors.",
        )


Command = Union[Tandt, Dl3dv, VigorTerrain, VigorExtras, HostedManifest, Sources]


def main(cmd: Command) -> None:
    cmd.run()


if __name__ == "__main__":
    tyro.cli(tyro.conf.OmitSubcommandPrefixes[Command]).run()
