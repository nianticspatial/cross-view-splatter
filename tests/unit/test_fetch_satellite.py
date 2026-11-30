import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "data"))
import fetch_satellite as fs  # noqa: E402

ESRI = fs.PROVIDERS["esri"]


def test_zoom_selection_reaches_requested_resolution():
    # 2 px/m at ~37 deg latitude needs zoom 18 (0.47 m/px); 8 px/m needs zoom 20
    assert fs.zoom_for(2, 37.39, 23) == 18
    assert fs.zoom_for(8, 37.39, 23) == 20
    assert fs.zoom_for(8, 37.39, 19) == 19  # capped by provider


def test_mercator_roundtrip_center_of_tile():
    x, y = fs.latlon_to_mercator_px(np.array([0.0]), np.array([0.0]), zoom=1)
    assert np.allclose([x[0], y[0]], [256.0, 256.0])


def test_tile_spec_folder_names():
    assert fs.TANDT_SPEC.folder(ESRI, legacy_extent_m=1024) == "arcgis_1024m_2ppm"
    assert fs.VIGOR_SPEC.folder(ESRI) == "arcgis_256m_2ppm"
    assert fs.MAPFREE_SPEC.folder(fs.PROVIDERS["google"]) == "google_64m_8ppm"
    assert fs.PROVIDERS["azure"].dirname == "microsoft"


def test_job_layouts_match_data_loaders(tmp_path):
    root = tmp_path
    # Tanks and Temples / DL3DV from the public geo JSONs shipped in data/
    tandt = fs.tandt_jobs(root, ESRI)
    assert len(tandt) == 10
    assert (root / "zenith_data" / "arcgis_1024m_2ppm" / "barn.png") in {j.out for j in tandt}
    dl3dv = fs.dl3dv_jobs(root, ESRI)
    assert len(dl3dv) == 40
    j = dl3dv[0]
    assert j.out.parent.parent.name == "arcgis_1024m_2ppm" and j.out.name == "arcgis_1024m_2ppm.png"
    assert j.out.parents[2].name == "zenith"
    # VIGOR: panorama names carry lat/lon
    split = root / "splits_corrected" / "Chicago"
    split.mkdir(parents=True)
    (split / "same_area_balanced_test__corrected.txt").write_text(
        "abc,41.877949,-87.689396,.jpg satellite_x.png 1 2\n"
    )
    vigor = fs.vigor_jobs(root, ESRI, ["Chicago"])
    assert len(vigor) == 1
    assert (
        vigor[0].out
        == root / "zenith_data" / "Chicago" / "arcgis_256m_2ppm" / "abc,41.877949,-87.689396,.png"
    )
    assert vigor[0].lat == 41.877949 and vigor[0].lon == -87.689396
    # MapFree: first frame lat/lon from frame_metadata.json
    meta = root / "geoloc" / "s1" / "osm"
    meta.mkdir(parents=True)
    (meta / "frame_metadata.json").write_text(
        json.dumps(
            {
                "frame_00001.jpg": {"latlon": [1.0, 2.0]},
                "frame_00000.jpg": {"latlon": [43.4, -80.4]},
            }
        )
    )
    mapfree = fs.mapfree_jobs(root, ESRI)
    assert mapfree[0].out == root / "geoloc" / "s1" / "satellite" / "arcgis_64m_8ppm.png"
    assert (mapfree[0].lat, mapfree[0].lon) == (43.4, -80.4)


def test_run_jobs_writes_png_and_sidecar(tmp_path):
    job = fs.FetchJob(37.39, -121.96, tmp_path / "out" / "barn.png", fs.TileSpec(2, 64))

    def fake_fetch(job):
        return np.full((job.spec.px, job.spec.px, 3), 128, np.uint8), 18

    written = fs.run_jobs([job], ESRI, fetch=fake_fetch)
    assert written == [job.out] and job.out.exists()
    from PIL import Image

    assert Image.open(job.out).size == (64, 64)
    meta = json.loads((tmp_path / "out" / "barn.png.json").read_text())
    assert meta["provider"] == "esri" and meta["pixels_per_meter"] == 2 and meta["north_up"]
    # existing outputs are skipped
    assert fs.run_jobs([job], ESRI, fetch=fake_fetch) == []


def test_tile_loader_resamples_to_metric_grid(monkeypatch):
    loader = fs.TileLoader.__new__(fs.TileLoader)
    loader.provider, loader.tile_size, loader._mem, loader.cache_dir = ESRI, 256, {}, None
    # constant colour tiles with the tile index encoded -> output must be filled (no black borders)
    monkeypatch.setattr(loader, "tile", lambda z, x, y: np.full((256, 256, 3), 200, np.uint8))
    img = loader.load(37.39, -121.96, fs.TileSpec(2, 128), zoom=18)
    assert img.shape == (128, 128, 3) and img.min() == 200
