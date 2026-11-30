"""Tests for the benchmark preparation tooling (upstream images + hosted metadata)."""

import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "data"))

import prepare_benchmark as pb  # noqa: E402


def test_listing_digest_is_order_independent_and_content_sensitive():
    a = [("b.jpg", "2" * 64), ("a.jpg", "1" * 64)]
    assert pb.listing_digest(a) == pb.listing_digest(reversed(a))
    assert pb.listing_digest(a) != pb.listing_digest([("a.jpg", "1" * 64), ("b.jpg", "3" * 64)])
    assert pb.listing_digest(a) != pb.listing_digest([("a.jpg", "1" * 64), ("c.jpg", "2" * 64)])


def test_sources_cover_both_benchmarks():
    src = pb.load_sources()
    assert len(src["tandt"]["scenes"]) == 10
    assert len(src["dl3dv_benchmark"]["scenes"]) == 40
    assert {s["archive"] for s in src["tandt"]["scenes"].values()} == set(src["tandt"]["archives"])
    for info in list(src["tandt"]["scenes"].values()) + list(
        src["dl3dv_benchmark"]["scenes"].values()
    ):
        assert info["num_images"] > 0 and len(info["images_sha256"]) == 64


def test_hosted_manifest_has_no_image_archives():
    """We host metadata only: no per-scene image archives of Tanks and Temples / DL3DV."""
    files = json.loads((REPO / "data" / "hosted_files.json").read_text())["files"]
    benchmark = {n for n, i in files.items() if i["dataset"] in ("tandt", "dl3dv_benchmark")}
    assert benchmark == {"tandt_metadata.tar.gz", "dl3dv_benchmark_metadata.tar.gz"}
    assert all(len(i["sha256"]) == 64 and i["size_bytes"] > 0 for i in files.values())


def _fake_tandt(tmp_path: Path, monkeypatch, tamper: bool = False) -> Path:
    """A one-scene stand-in for the MVSNet zips plus a matching sources file."""
    images = {"00000000.jpg": b"first image", "00000001.jpg": b"second image"}
    zpath = tmp_path / "archives" / "fake.zip"
    zpath.parent.mkdir()
    with zipfile.ZipFile(zpath, "w") as zf:
        for name, data in images.items():
            zf.writestr(f"set/Barn/images/{name}", data)
        zf.writestr("set/Barn/cams/00000000_cam.txt", "extrinsic")
        zf.writestr("set/Barn/pair.txt", "2")
        zf.writestr("set/Other/images/00000000.jpg", b"not part of the benchmark")
    expected = {
        n: (b"tampered" if tamper and n == "00000001.jpg" else d) for n, d in images.items()
    }
    sources = {
        "tandt": {
            "root": "tanks_and_temples_outdoor",
            "archives": {
                "fake.zip": {
                    "gdrive_id": "x",
                    "url": "https://example.invalid/fake.zip",
                    "size_bytes": zpath.stat().st_size,
                    "sha256": pb.sha256_of_file(zpath),
                }
            },
            "scenes": {
                "Barn": {
                    "archive": "fake.zip",
                    "prefix": "set/Barn",
                    "num_images": len(images),
                    "images_sha256": pb.listing_digest(
                        (n, hashlib.sha256(d).hexdigest()) for n, d in expected.items()
                    ),
                }
            },
        }
    }
    spath = tmp_path / "sources.json"
    spath.write_text(json.dumps(sources))
    monkeypatch.setattr(pb, "SOURCES", spath)
    monkeypatch.setattr(pb, "load_sources", lambda path=spath: json.loads(path.read_text()))
    return zpath.parent


def test_tandt_extracts_and_verifies_benchmark_scenes(tmp_path, monkeypatch):
    archives = _fake_tandt(tmp_path, monkeypatch)
    root = tmp_path / "data"
    pb.Tandt(data_root=root, archives_dir=archives, download=False).run()
    scene = root / "tanks_and_temples_outdoor" / "Barn"
    assert sorted(p.name for p in (scene / "images").iterdir()) == ["00000000.jpg", "00000001.jpg"]
    assert (scene / "cams" / "00000000_cam.txt").read_text() == "extrinsic"
    assert (scene / "pair.txt").read_text() == "2"
    assert not (root / "tanks_and_temples_outdoor" / "Other").exists()
    assert (archives / "fake.zip").exists()  # user-supplied archives are never deleted
    pb.Tandt(data_root=root, verify_only=True).run()


def test_tandt_rejects_images_that_differ_from_the_benchmark(tmp_path, monkeypatch):
    archives = _fake_tandt(tmp_path, monkeypatch, tamper=True)
    with pytest.raises(SystemExit):
        pb.Tandt(data_root=tmp_path / "data", archives_dir=archives, download=False).run()


def test_tandt_rejects_a_corrupt_archive(tmp_path, monkeypatch):
    archives = _fake_tandt(tmp_path, monkeypatch)
    with open(archives / "fake.zip", "ab") as f:
        f.write(b"trailing garbage")
    with pytest.raises(SystemExit):
        pb.Tandt(data_root=tmp_path / "data", archives_dir=archives, download=False).run()


def test_download_data_extracts_metadata_from_a_local_source(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / "scripts"))
    import download_data as dd

    src = tmp_path / "hosted"
    (src / "payload" / "tanks_and_temples_outdoor" / "sky_masks" / "Barn").mkdir(parents=True)
    (src / "payload" / "tanks_and_temples_outdoor" / "sky_masks" / "Barn" / "0.png").write_bytes(
        b"m"
    )
    tarball = src / "tandt_metadata.tar.gz"
    with tarfile.open(tarball, "w:gz") as tar:
        tar.add(src / "payload" / "tanks_and_temples_outdoor", arcname="tanks_and_temples_outdoor")
    manifest = {
        "files": {
            tarball.name: {
                "dataset": "tandt",
                "size_bytes": tarball.stat().st_size,
                "sha256": dd.sha256_of_file(tarball),
                "extract_to": ".",
                "license": "test",
            }
        }
    }
    mpath = tmp_path / "hosted_files.json"
    mpath.write_text(json.dumps(manifest))
    monkeypatch.setattr(dd, "MANIFEST", mpath)
    dd.main(dataset=["tandt"], data_root=tmp_path / "data", source="local", local_source=src)
    assert (
        tmp_path / "data" / "tanks_and_temples_outdoor" / "sky_masks" / "Barn" / "0.png"
    ).exists()
    assert tarball.exists()
