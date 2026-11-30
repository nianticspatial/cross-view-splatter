# Datasets

All loaders read from `$OSMSPLAT_DATA_ROOT` (default `./datasets`). Set it once:

```bash
export OSMSPLAT_DATA_ROOT=/path/to/datasets
```

Every dataset is assembled from up to three sources:

1. **Original images** are never redistributed by us. For the two benchmarks,
   [`scripts/data/prepare_benchmark.py`](../scripts/data/prepare_benchmark.py) downloads them from the
   upstream authors and verifies them against the checksums in `data/benchmark_sources.json`.
2. **Our metadata** (camera files, sparse depths, sky masks, terrain height maps, geo-alignment) is
   hosted on [Hugging Face](https://huggingface.co/datasets/NianticSpatial/cross-view-splatter-data)
   and downloaded with [`scripts/download_data.py`](../scripts/download_data.py).
3. **Satellite imagery** is never redistributed (licensing). You fetch it yourself with
   [`scripts/data/fetch_satellite.py`](../scripts/data/fetch_satellite.py), which writes north-up
   rasters centred on each scene's reference latitude/longitude in the folder layout the loaders expect.

| Dataset | Used for | Hosted by us | You fetch | Original source |
|---|---|---|---|---|
| Tanks and Temples (outdoor, 10 scenes) | evaluation | `cams/`, `pair.txt`, `sparse_depths/`, `sky_masks/` | images (`prepare_benchmark.py tandt`), satellite | [tanksandtemples.org](https://www.tanksandtemples.org/), undistorted images from the [MVSNet release](https://github.com/YoYo000/MVSNet#download) |
| DL3DV-Benchmark (40 outdoor scenes) | evaluation | `sparse_depth_maps/`, `sky_masks/`, ENU alignment | `images_4/` and COLMAP `sparse/` (`prepare_benchmark.py dl3dv`), satellite | [DL3DV-10K Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark) (gated) |
| VIGOR (4 cities) | training | terrain height maps, corrected splits, sky masks | panoramas (original authors), satellite, UniK3D depths (script) | [VIGOR](https://github.com/Jeff-Zilence/VIGOR) |
| Mapillary Metropolis | training | – | dataset + SDK (satellite/terrain rendered from the dataset's own ortho) | [Metropolis](https://www.mapillary.com/dataset/metropolis) |
| Map-free Relocalization | training | – (see below) | dataset, satellite | [Map-free](https://research.nianticlabs.com/mapfree-reloc-benchmark) |
| Virtual KITTI 2 | training | – | dataset | [vKITTI2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/) |
| DL3DV-10K (CUT3R processed) | training | – | dataset | [CUT3R](https://github.com/CUT3R/CUT3R) |

## Satellite imagery providers

```bash
python scripts/data/fetch_satellite.py --help
```

* `--provider esri` (default): Esri World Imagery, no API key. Written to `arcgis_*` folders.
* `--provider azure`: Azure Maps imagery, needs `AZURE_MAP_KEY`. Written to `microsoft_*` folders.
* `--provider google`: Google Maps satellite tiles, **requires your own Google Maps Platform license**
  and the flag `--i-accept-google-tos`. Written to `google_*` folders. The numbers in the paper were
  obtained with Google imagery; the loaders prefer `google_*` > `arcgis_*` > `microsoft_*` when several
  are present.

Rasters are sampled at 2 px/m (8 px/m for MapFree) on a locally metric, north-up grid centred at the
scene's reference coordinate. Each PNG gets a `<name>.png.json` sidecar with provider, coordinates,
zoom level and attribution. Tiles are fetched one level finer than needed and downsampled.

---

## Tanks and Temples (evaluation)

```bash
python scripts/data/prepare_benchmark.py tandt            # images: 4.6 GB download from the MVSNet authors
python scripts/download_data.py --dataset tandt           # our metadata, 0.3 GB
python scripts/data/fetch_satellite.py tandt              # 10 rasters, a few seconds
python -m osmsplat.eval +evaluation=tandt_benchmark       # 2 context views; also *_1view / *_3view
```

The benchmark uses the undistorted 1920x1080 images of the MVSNet-format preprocessed release
(Yao et al., [download links](https://github.com/YoYo000/MVSNet#download)): `tankandtemples.zip`
(Family, Francis, Horse, Lighthouse, Playground, Temple) and `TAT_training_set_input.zip` (Barn,
Courthouse, Ignatius, Truck). These differ from the raw image sets on tanksandtemples.org, which are
not undistorted. `prepare_benchmark.py` downloads both zips, extracts the 10 scenes and verifies every
image. If Google Drive refuses the download (quota), fetch the zips in a browser and pass
`--archives-dir <folder>`; `--verify-only` re-checks an existing folder.

Layout:

```
tanks_and_temples_outdoor/
├── Barn/ ... Truck/images/*.jpg                        <- prepare_benchmark.py (upstream)
├── Barn/ ... Truck/{cams/*_cam.txt, pair.txt}          <- download_data.py (MVSNet format, identical to upstream)
├── sky_masks/<Scene>/          PNG masks (1 = not sky)                       <- download_data.py
├── sparse_depths/<Scene>/      uint16 PNG, metres * 1000 (depth metrics)     <- download_data.py
└── zenith_data/<provider>_1024m_2ppm/<scene>.png      <- fetch_satellite.py  (1024x1024 px, 2 px/m)
```

The SE(3) + scale transform from COLMAP to the satellite-aligned ENU frame is in
[`data/tanks_and_temples_outdoor_point_cloud_transform_enu.json`](../data/tanks_and_temples_outdoor_point_cloud_transform_enu.json)
(also hard-coded in the loader). Evaluation splits: `assets/tandt_ideal_sweep_*.json`; the same splits
with the camera poses in readable form are in `data/tanks_and_temples_outdoor/cameras/<Scene>.json`
(regenerate with `python data/export_cameras.py tandt --root <root>`).

## DL3DV-Benchmark (evaluation)

The official release is gated. Accept the DL3DV-10K Terms of Use at
<https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark> with your Hugging Face account and run
`hf auth login` once; then:

```bash
python scripts/data/prepare_benchmark.py dl3dv              # images_4, COLMAP sparse/0, transforms.json of 40 scenes (13 GB)
python scripts/download_data.py --dataset dl3dv_benchmark   # our metadata, 0.5 GB
python scripts/data/fetch_satellite.py dl3dv
python -m osmsplat.eval +evaluation=dl3dv_benchmark
```

Layout:

```
DL3DV-Benchmark/
├── DL3DV-10K-Benchmark_localizable/<hash>/gaussian_splat/{images_4, sparse/0, transforms.json}   <- prepare_benchmark.py (upstream)
├── DL3DV-10K-Benchmark_localizable/<hash>/gaussian_splat/sparse_depth_maps/*.npy                 <- download_data.py
├── sky_masks/<hash>/*.png                                                                         <- download_data.py
├── dl3dv_point_cloud_transform_enu.json      (copy of data/dl3dv_point_cloud_transform_enu.json)  <- download_data.py
└── zenith/<provider>_1024m_2ppm/<hash>/<provider>_1024m_2ppm.png   <- fetch_satellite.py
```

The 40 scene hashes are listed in `data/benchmark_sources.json`. The sparse depth maps and sky masks can
also be regenerated: `python -m osmsplat.datasets.utils.colmap_utils` (writes
`gaussian_splat/sparse_depth_maps/*.npy`) and
`python scripts/data/run_sky_segment.py --dataset colmap --root <root>`.
Note that the published DL3DV transform applies after the axis change `(x, y, z) -> (x, z, -y)`
(`_ENU_T_CV` in the loader; `data/DL3DV-Benchmark/README.md`).

## VIGOR (training)

1. Download the panoramas from the [VIGOR authors](https://github.com/Jeff-Zilence/VIGOR)
   (`<City>/panorama/*.jpg`).
2. `python scripts/download_data.py --dataset vigor_extras` → `splits_corrected/`, `sky_masks/`.
3. `python scripts/download_data.py --dataset vigor_terrain` → `zenith_data/<City>/terrain_512m_1ppm/*.npy`
   (float16, 512x512 at 1 px/m, 29 GB compressed / ~50 GB extracted for the four cities).
4. `python scripts/data/fetch_satellite.py vigor` → `zenith_data/<City>/<provider>_256m_2ppm/<pano>.png`
   (~100k rasters; use `--cities` to restrict, `--sleep` to throttle).
5. Monocular depth (~800 GB for all cities, therefore not hosted):
   `python scripts/data/run_unik3d.py --root $OSMSPLAT_DATA_ROOT/VIGOR` → `depth_unik3d/depth_maps/<City>/*.npy`.

```
VIGOR/
├── <City>/panorama/<id>,<lat>,<lon>,.jpg
├── splits_corrected/<City>/{same_area_balanced_train,same_area_balanced_test,pano_label_balanced}__corrected.txt
├── sky_masks/<City>/*.jpg
├── depth_unik3d/depth_maps/<City>/*.npy
└── zenith_data/<City>/{<provider>_256m_2ppm/*.png, terrain_512m_1ppm/terrain,<lat>,<lon>,.npy}
```

## Mapillary Metropolis (training)

Download the dataset and install the SDK (`pip install -e ".[metropolis]"`, GDAL via conda). If GDAL cannot
find the PROJ database, set `PROJ_DATA=$CONDA_PREFIX/share/proj` (the loader sets it from pyproj automatically). The loader
renders satellite crops and terrain height maps on the fly from the dataset's own aerial orthophoto
(`aerial/`) and aerial lidar, caching them under `<root>/cache/`. Sky masks:
`python scripts/data/run_sky_segment.py --dataset metropolis --root <root>`; car masks in `car_masks/`.

## Map-free Relocalization (training)

Requires the official dataset plus derived geo-localisation metadata
(`geoloc/<scene>/osm/frame_metadata.json`, `reconstructions/<scene>/aligned_geoloc`,
`alignments_keyframe.txt`, `depth/`). These derived files are **not part of this release**, so the
mixed-dataset training run cannot be reproduced exactly; the loader is included for reference.
Satellite rasters go to `geoloc/<scene>/satellite/<provider>_64m_8ppm.png` via `fetch_satellite.py mapfree`.

## Virtual KITTI 2 and DL3DV (CUT3R) (training)

Standard layouts: `vkitti/<scene>/frames/{rgb,depth}/Camera_0`, `extrinsic.txt`, `intrinsic.txt`;
`dl3dv_cut3r/{1K..7K}/<scene>/dense/{rgb,depth,cam,sky_mask}` as produced by the CUT3R preprocessing.

---

## Maintainers: packaging hosted data

```bash
python scripts/release/pack_hosted_data.py tandt         --src /data/tanks_and_temples_outdoor --out release/hosted
python scripts/release/pack_hosted_data.py dl3dv         --src /data/DL3DV-Benchmark            --out release/hosted
python scripts/release/pack_hosted_data.py vigor-extras  --src /data/VIGOR                      --out release/hosted
python scripts/release/pack_hosted_data.py vigor-terrain --src /data/VIGOR                      --out release/hosted
python scripts/release/pack_hosted_data.py hosted-manifest --out release/hosted
```

The archives contain our metadata only: no benchmark images and no satellite folders.
`hosted-manifest` writes the committed `data/hosted_files.json` (sizes, sha256) that `download_data.py`
reads. `pack_hosted_data.py sources` regenerates `data/benchmark_sources.json`, the upstream locations
and image checksums that `prepare_benchmark.py` verifies against.
