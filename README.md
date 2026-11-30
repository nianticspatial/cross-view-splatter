<div align="center">

# Cross-View Splatter: Feed-Forward View Synthesis with Georeferenced Images

[Matias Turkulainen](https://maturk.github.io/)<sup>1,3</sup>, Akshay Krishnan<sup>2,3</sup>, Filippo Aleotti<sup>3</sup>, Mohamed Sayed<sup>3</sup>,
Guillermo Garcia-Hernando<sup>3</sup>, Juho Kannala<sup>1,4</sup>, Arno Solin<sup>1,5</sup>, Gabriel Brostow<sup>3,6</sup>, Daniyar Turmukhambetov<sup>3</sup>

<sup>1</sup>Aalto University · <sup>2</sup>Georgia Tech · <sup>3</sup>Niantic Spatial · <sup>4</sup>University of Oulu · <sup>5</sup>ELLIS Institute Finland · <sup>6</sup>UCL

**CVPR 2026**

[![Paper](https://img.shields.io/badge/arXiv-2605.19656-b31b1b)](https://arxiv.org/abs/2605.19656)
[![Project page](https://img.shields.io/badge/Project_Page-green)](https://nianticspatial.github.io/cross-view-splatter/)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-blue)](https://huggingface.co/NianticSpatial/cross-view-splatter)
[![Benchmark metadata](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Benchmark_metadata-blue)](https://huggingface.co/datasets/NianticSpatial/cross-view-splatter-data)

</div>

Cross-View Splatter is a feed-forward model that predicts pixel-aligned 3D Gaussians for outdoor scenes
from a handful of GPS-tagged ground-level photos **and** a north-up satellite image, in one shared metric
frame. Ground and satellite ("terrain") Gaussians are predicted jointly and rendered together, so the
model can synthesise novel views far from the input cameras and fill in what the ground views never saw.

## News

* **[2026-11]** Code, pretrained weights and data-preparation tooling released.
* **[2026-11-06]** Released per-scene camera poses and benchmark splits (`data/`).
* **[2026-03-26]** Released geolocalized Tanks and Temples and DL3DV dataset information (`data/`).

## Installation

Tested with Python 3.10, PyTorch 2.4.1, CUDA 12.4 and gsplat 1.5.3 on Linux. RTX 50 series / Blackwell GPUs need the
CUDA 12.8 variant below. A GPU with ≥ 16 GB is enough
for inference/evaluation; training used 2× A100 80 GB.

```bash
git clone https://github.com/nianticspatial/cross-view-splatter.git
cd cross-view-splatter

# 1. system deps (python, CUDA toolkit for gsplat, GDAL/PROJ for the Metropolis loader)
mamba env create -f environment.yml -n osmsplat && mamba activate osmsplat

# 2. PyTorch + gsplat from their CUDA wheel indices
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install gsplat==1.5.3 --index-url https://docs.gsplat.studio/whl/pt24cu124 --extra-index-url https://pypi.org/simple

# 3. this package (+ optional extras: dev tools, viser viewer, sky-mask data prep, Metropolis SDK)
pip install -e ".[dev,viewer,data]"
```

`make create-mamba-env` runs the same steps. Verify with `python -c "import osmsplat, gsplat, torch; print(torch.cuda.is_available())"`.

If pip reports packages from `~/.local` as already satisfied, set `export PYTHONNOUSERSITE=1` before the
pip steps so that everything is installed into the environment.

<details>
<summary><b>RTX 50 series / RTX PRO Blackwell GPUs</b> (CUDA 12.8, PyTorch 2.7.1)</summary>

PyTorch 2.4.1 / CUDA 12.4 has no kernels for these GPUs (`sm_120`), and there is no prebuilt gsplat wheel
for newer PyTorch, so gsplat is compiled from source against the CUDA 12.8 toolkit of the environment.
Needs an NVIDIA driver ≥ 570.

```bash
mamba env create -f environment-cu128.yml -n osmsplat && mamba activate osmsplat

pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# build gsplat's CUDA extension (takes a few minutes)
export CUDA_HOME=$CONDA_PREFIX CPATH=$CONDA_PREFIX/targets/x86_64-linux/include \
       LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib TORCH_CUDA_ARCH_LIST=12.0
pip install gsplat==1.5.3 --no-binary gsplat --no-build-isolation --no-cache-dir

pip install -e ".[dev,viewer,data]"
```

`make create-mamba-env-cu128` runs the same steps. Tested on an RTX PRO 6000 Blackwell (driver 595, Ubuntu
26.04): the Tanks and Temples benchmark matches the RTX 4090 / PyTorch 2.4.1 numbers to within 0.02 dB PSNR.
</details>

### Paths

All scripts read three environment variables (defaults in parentheses):

| Variable | Purpose |
|---|---|
| `OSMSPLAT_DATA_ROOT` (`./datasets`) | dataset root, see [docs/DATASETS.md](docs/DATASETS.md) |
| `OSMSPLAT_WEIGHTS_ROOT` (`./pretrained_weights`) | checkpoints |
| `OSMSPLAT_OUTPUT_ROOT` (`./outputs`) | evaluation renders, metrics, training runs |

They can also be overridden on the command line, e.g. `paths.data_root=/data`.

## Pretrained weights

```bash
python scripts/download_weights.py              # -> $OSMSPLAT_WEIGHTS_ROOT/cross_view_splatter_cvpr26.ckpt (6.2 GB)
```

The checkpoint is hosted on the Hugging Face Hub at
[NianticSpatial/cross-view-splatter](https://huggingface.co/NianticSpatial/cross-view-splatter)
(sha256 `a1097d3f…`, verified by `scripts/download_weights.py`).
Any `checkpointing.load=...` / `model.pretrained_weights=...` option also accepts a Hub URI, e.g.
`checkpointing.load=hf://NianticSpatial/cross-view-splatter/cross_view_splatter_cvpr26.ckpt`.
Training from scratch additionally needs the VGGT-1B initialisation (`--with-vggt`).

## Data preparation

To run the model on the two benchmarks you need three things per dataset. We host only the second one;
the original images and the satellite imagery are not ours to redistribute, so you fetch them from
their sources with the scripts below.

| | What | Where it comes from | Command |
|---|---|---|---|
| 1 | Original images | Upstream authors: [MVSNet-preprocessed Tanks and Temples](https://github.com/YoYo000/MVSNet#download), [DL3DV-10K Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark) | `scripts/data/prepare_benchmark.py` |
| 2 | Our metadata: cameras, sky masks, sparse depths, geo-alignment | [Hugging Face](https://huggingface.co/datasets/NianticSpatial/cross-view-splatter-data) (0.8 GB) | `scripts/download_data.py` |
| 3 | Satellite rasters | A map provider of your choice (Esri World Imagery by default) | `scripts/data/fetch_satellite.py` |

**Tanks and Temples** (10 outdoor scenes, 4.6 GB download):

```bash
export OSMSPLAT_DATA_ROOT=/path/to/datasets

python scripts/data/prepare_benchmark.py tandt         # 1. images from the MVSNet release, checksum-verified
python scripts/download_data.py --dataset tandt        # 2. our metadata
python scripts/data/fetch_satellite.py tandt           # 3. 10 satellite rasters
```

**DL3DV-Benchmark** (40 outdoor scenes, 13 GB download). The dataset is gated: accept the
[DL3DV-10K Terms of Use](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark) with your own
Hugging Face account and run `hf auth login` once.

```bash
python scripts/data/prepare_benchmark.py dl3dv            # 1. images_4 + COLMAP from the official repo, checksum-verified
python scripts/download_data.py --dataset dl3dv_benchmark # 2. our metadata
python scripts/data/fetch_satellite.py dl3dv              # 3. 40 satellite rasters
```

Notes:

* `prepare_benchmark.py` checks that your images are exactly the files the paper numbers were computed
  on (`data/benchmark_sources.json`); `--verify-only` re-checks an existing folder.
* If the MVSNet authors' Google Drive refuses the automatic Tanks and Temples download (quota), download
  `tankandtemples.zip` and `TAT_training_set_input.zip` from the
  [MVSNet page](https://github.com/YoYo000/MVSNet#download) in a browser and pass `--archives-dir <folder>`.
* `fetch_satellite.py` supports `--provider esri` (default, no key), `--provider azure` (`AZURE_MAP_KEY`)
  and `--provider google` (requires your own Google Maps Platform license; the paper used Google imagery).
* The images stay under the licenses of their sources
  ([Tanks and Temples](https://www.tanksandtemples.org/license/), [DL3DV-10K](https://github.com/DL3DV-10K/Dataset#license));
  see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

With the weights and one prepared dataset you can run the [evaluation](#evaluation) and the
[inference demo](#inference--demo) below. On-disk layouts and the training sets (VIGOR, Metropolis,
Map-free, vKITTI2, DL3DV) are described in **[docs/DATASETS.md](docs/DATASETS.md)**.

## Evaluation

Reproduce the novel-view-synthesis benchmarks (Tables 2 and 3 of the paper) with one command each.
The `*_1view` / `*_3view` variants use 1 or 3 context views; the default is 2.

```bash
python -m osmsplat.eval +evaluation=tandt_benchmark           # Tanks and Temples, 2 context views
python -m osmsplat.eval +evaluation=tandt_benchmark_1view
python -m osmsplat.eval +evaluation=tandt_benchmark_3view
python -m osmsplat.eval +evaluation=dl3dv_benchmark           # DL3DV-Benchmark (also _1view / _3view)
```

Renders and metrics land in `$OSMSPLAT_OUTPUT_ROOT/test/<name>/`:
`{combined,ground,terrain}_nvs_metrics.json` hold PSNR/SSIM/LPIPS for the combined, ground-only and
terrain-only Gaussians (`avg_*_nvs` = novel views, `avg_*_context` = input views), and
`<scene>/{combined,ground,terrain}/color/` the rendered / ground-truth images.

The paper tables were computed from the saved renders with
[`scripts/eval/compute_metrics.py`](scripts/eval/compute_metrics.py), which also prints LaTeX rows.
Use it to compare against the tables below: the `*_nvs_metrics.json` files written during evaluation are a
quick look and are not identical (e.g. Tanks and Temples 2-view LPIPS 0.617 vs 0.600, terrain-only PSNR 8.95 vs 7.35).

```bash
python scripts/eval/compute_metrics.py --dataset tandt \
    --method-root osmsplat=$OSMSPLAT_OUTPUT_ROOT/test/tandt_benchmark_2view \
    --method-root osmsplat_ground=$OSMSPLAT_OUTPUT_ROOT/test/tandt_benchmark_2view \
    --method-root osmsplat_terrain=$OSMSPLAT_OUTPUT_ROOT/test/tandt_benchmark_2view
```

### Expected results (novel views, PSNR ↑ / SSIM ↑ / LPIPS ↓)

"Ours" = combined ground + terrain Gaussians. *Paper* numbers use Google imagery; *reproduced* numbers
were obtained with the released checkpoint on an RTX 4090 with the same Google rasters. Expect ±0.05 PSNR
from GPU non-determinism (bf16 attention, rasterisation), and larger differences with Esri imagery.
With the default Esri imagery (fetched with `fetch_satellite.py`) Tanks and Temples 2-view drops by ~0.4 dB PSNR
because the terrain Gaussians see a different orthophoto. On DL3DV a few scenes fall back to Esri rasters where no Google raster was available, which explains the
slightly lower SSIM there. Terrain-only rows (Table 2/3 of the paper) reproduce within the same tolerance.

| Tanks and Temples | 1 view | 2 views | 3 views |
|---|---|---|---|
| Ours (paper) | 11.13 / 0.3764 / 0.6286 | 11.67 / 0.3725 / 0.5984 | 12.00 / 0.3855 / 0.5699 |
| Ours (reproduced) | 11.07 / 0.3711 / 0.6325 | 11.64 / 0.3717 / 0.5995 | 12.04 / 0.3854 / 0.5691 |
| Ours (reproduced, Esri imagery) | – | 11.28 / 0.3700 / 0.5962 | – |
| Ground only (paper) | 8.92 / 0.3621 / 0.6066 | 9.94 / 0.3615 / 0.5877 | 10.61 / 0.3763 / 0.5631 |
| Ground only (reproduced) | 8.88 / 0.3572 / 0.6104 | 9.95 / 0.3611 / 0.5895 | 10.62 / 0.3756 / 0.5637 |

| DL3DV-Benchmark | 1 view | 2 views | 3 views |
|---|---|---|---|
| Ours (paper) | 11.33 / 0.2741 / 0.6307 | 12.10 / 0.2976 / 0.5940 | 12.61 / 0.3204 / 0.5683 |
| Ours (reproduced) | 11.27 / 0.2610 / 0.6470 | 12.09 / 0.2899 / 0.6023 | 12.54 / 0.3107 / 0.5768 |
| Ground only (paper) | 9.00 / 0.2592 / 0.6191 | 10.05 / 0.2878 / 0.5842 | 10.65 / 0.3103 / 0.5606 |
| Ground only (reproduced) | 8.99 / 0.2440 / 0.6359 | 10.05 / 0.2792 / 0.5920 | 10.63 / 0.3014 / 0.5678 |

Evaluation indices (context/target view ids per scene) are in `assets/*_ideal_sweep_*.json`, with the
same splits and camera poses as readable JSON under `data/<dataset>/cameras/`. The training-set configs
`+evaluation=metropolis` / `+evaluation=vigor` sample random view sets instead.

## Inference / demo

Requires the pretrained weights and the prepared Tanks and Temples data (the three steps under
[Data preparation](#data-preparation)).

```bash
pip install -e ".[viewer]"
python scripts/inference.py                              # runs on Tanks and Temples, opens viser on :8082
python scripts/inference.py datasets.tandt.overfit_to_scene=Barn visualize=False save_outputs=True
```

`scripts/inference.py` renders ground, terrain and combined Gaussians, saves `.ply` splats and BEV renders
to `$OSMSPLAT_OUTPUT_ROOT/inference/`, and streams cameras and splats to a [viser](https://viser.studio)
viewer. `python scripts/data/fetch_satellite.py point --lat <lat> --lon <lon> --out sat.png` fetches a
raster for any location if you want to build your own scene (see the Tanks and Temples layout in
[docs/DATASETS.md](docs/DATASETS.md)).

## Training

```bash
python scripts/download_weights.py --with-vggt          # VGGT-1B initialisation
# optional: convert public AnySplat weights (the released model was initialised from them);
# point model.pretrained_weights=... at the result to use them instead of VGGT-1B
# python scripts/convert_anysplat_weights.py --src anysplat.pth --dst pretrained_weights/anysplat_sh1.pth
python -m osmsplat.main +experiment=exp_metropolis_mapfree_vkitti    # main mixed-dataset run (paper model)
python -m osmsplat.main +experiment=exp_metropolis                   # single dataset
python -m osmsplat.main +experiment=exp_vigor                        # VIGOR fine-tuning
```

The mixed run additionally needs the Map-free Relocalization dataset with our derived geo-alignment
metadata, which is **not released yet** (see [docs/DATASETS.md](docs/DATASETS.md)); the Metropolis-only
and VIGOR runs are fully reproducible with the released tooling.

Experiments are Hydra configs in `configs/experiment/`; anything can be overridden on the command line
(`trainer.max_steps=1000 data_loader.train.batch_size=2 wandb.mode=online wandb.name=my_run`).
Logging is Weights & Biases in offline mode by default (`logger=tensorboard` switches to TensorBoard);
checkpoints and logs go to `$OSMSPLAT_OUTPUT_ROOT/train/<wandb.name>/`. The default experiments (3 context + 2
target views) need an 80 GB GPU; on a 24 GB card use e.g.
`data_loader.train.batch_size=1 datasets.metropolis.view_sampler.num_context_views=2 datasets.metropolis.view_sampler.num_target_views=1`.
`checkpointing.load=<ckpt>` initialises the model weights from a checkpoint (optimizer state is not restored). `train.debug_mode=True` writes intermediate visualisations to
`$OSMSPLAT_OUTPUT_ROOT/debug/`. The paper model was trained for 70k iterations with batch size 10 on
2× A100 (about 4 days).

## Geolocalized benchmark data

We pair 10 outdoor Tanks and Temples scenes and 40 DL3DV-Benchmark scenes with north-up satellite
imagery. The COLMAP reconstructions were registered manually to the satellite view with the
[`geoaligner/`](geoaligner/) web tool. The `data/` folder holds the geo-alignment and camera metadata; images come from the upstream releases:

| | Tanks and Temples | DL3DV-Benchmark |
|---|---|---|
| Per-scene cameras (intrinsics, COLMAP-frame poses, metric georeferenced poses, splits) | [`cameras/`](data/tanks_and_temples_outdoor/cameras/) | [`cameras/`](data/DL3DV-Benchmark/cameras/) |
| Benchmark splits (1 / 2 / 3 context views, 4 targets) | [`splits/`](data/tanks_and_temples_outdoor/splits/) | [`splits/`](data/DL3DV-Benchmark/splits/) |
| Scene list with coordinates | [`scenes.json`](data/tanks_and_temples_outdoor/scenes.json) | [`scenes.json`](data/DL3DV-Benchmark/scenes.json) |
| Raw geoaligner export (COLMAP → satellite transform) | [`tanks_and_temples_outdoor_point_cloud_transform_enu.json`](data/tanks_and_temples_outdoor_point_cloud_transform_enu.json) | [`dl3dv_point_cloud_transform_enu.json`](data/dl3dv_point_cloud_transform_enu.json) |
| Images (not redistributed here) | [MVSNet-preprocessed release](https://github.com/YoYo000/MVSNet#download) (`prepare_benchmark.py tandt`) | official [DL3DV-10K Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark) (`prepare_benchmark.py dl3dv`) |
| Sky masks, sparse depths | `download_data.py --dataset tandt` | `download_data.py --dataset dl3dv_benchmark` |
| Conventions, provenance, protocol | [README](data/tanks_and_temples_outdoor/README.md) | [README](data/DL3DV-Benchmark/README.md) |

Every `cameras/<scene>.json` lists, per frame, the world-to-camera pose in the COLMAP frame
(`qvec_wxyz`, `tvec`, `world_to_camera`) and a metric camera-to-world pose in a local east-north-up
frame (`camera_to_world_enu`: x = east, y = north, z = up, origin at the scene's `latitude` /
`longitude`, z ≈ 0 at ground level). The 4x4 similarity `colmap_to_enu` relates the two:

```python
import json, numpy as np

scene = json.load(open("data/tanks_and_temples_outdoor/cameras/Barn.json"))
T = np.array(scene["colmap_to_enu"])                      # p_enu = T @ p_colmap, 3x3 block = scale * R
for f in scene["frames"][:3]:
    w2c = np.array(f["world_to_camera"])                  # OpenCV, COLMAP frame
    c2w_enu = np.array(f["camera_to_world_enu"])          # metric SE(3), == T @ inv(w2c) with R renormalised
    print(f["file"], "east/north/up [m]:", c2w_enu[:3, 3])
```

<details>
<summary>Building the transform from the raw geoaligner JSON instead</summary>

The raw export stores a quaternion (`_x, _y, _z, _w`, scalar last), a translation and an isotropic
scale; the point cloud is rotated, then scaled, then translated:

```python
import json
import numpy as np
from scipy.spatial.transform import Rotation as R

def colmap_to_geoaligned(scene: dict) -> np.ndarray:
    t = scene["fields"]["transform"]
    q = t["rotation"]
    T = np.eye(4)
    T[:3, :3] = R.from_quat([q["_x"], q["_y"], q["_z"], q["_w"]]).as_matrix() * t["scale"]["x"]
    T[:3, 3] = [t["translation"]["x"], t["translation"]["y"], t["translation"]["z"]]
    return T

# Tanks and Temples: X_enu = T @ X_colmap (homogeneous)
T = colmap_to_geoaligned(json.load(open("data/tanks_and_temples_outdoor_point_cloud_transform_enu.json"))[0])

# DL3DV: the point clouds were aligned after the axis change (x, y, z) -> (x, z, -y), so
M = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
T = colmap_to_geoaligned(json.load(open("data/dl3dv_point_cloud_transform_enu.json"))[0]) @ M
```
</details>

**Benchmark protocol.** Each scene is evaluated with 1, 2 or 3 context (input) views and 4 held-out
target views (`splits/benchmark_{1,2,3}view.json`; the same indices drive `assets/*_ideal_sweep_*.json`
used by the evaluation configs). Frame 0 is always a context view; the other context views are the frames
with COLMAP co-visibility IoU closest to 0.15 to frame 0, and the targets were chosen (from a uniform 20 %
subsample) to have co-visibility IoU closest to 0.1, 0.2, 0.3 and 0.4 with the context set. Images are
resized to a short side of 518 px and centre-cropped to 518x518; PSNR, SSIM and LPIPS are reported on the
target views. `data/export_cameras.py` regenerates the camera JSONs from the datasets.

## Repository layout

```
configs/            Hydra configs (main.yaml, datasets/, evaluation/, experiment/, model/, losses/)
src/osmsplat/       package: datasets/, models/ (VGGT + satellite aggregator), heads/, gaussian_splatting/, losses/, evaluation/
scripts/            download_weights.py, download_data.py, inference.py, export_release_checkpoint.py, convert_anysplat_weights.py
scripts/data/       prepare_benchmark.py (original images), fetch_satellite.py, run_sky_segment.py, run_unik3d.py
scripts/eval/       compute_metrics.py (paper tables from saved renders)
scripts/release/    pack_hosted_data.py (maintainers)
data/               geo-alignment, per-scene cameras and benchmark splits of the 50 benchmark scenes, hosted-file manifest, upstream image checksums
assets/             evaluation indices
tests/              pytest unit tests (CPU) and GPU integration tests
```

Development: `make format-code` (black + isort), `make static-analysis`, `make unit-tests`
(`pytest tests/unit -m "not gpu"` runs in CI without a GPU).

## License

The code and weights are released under the Cross-View Splatter license (Niantic Spatial, non-commercial
use only; the same terms as [MVSAnywhere](https://github.com/nianticlabs/mvsanywhere) and
[ACE-G](https://github.com/nianticspatial/ace-g)), see [LICENSE](LICENSE). The model is fine-tuned from VGGT-1B and AnySplat and the repository contains code
derived from VGGT, DINOv2 and AnySplat; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their
licenses and for the terms of the satellite-imagery providers and datasets.

## Citation

```bibtex
@inproceedings{turkulainen2026crossviewsplatter,
  title     = {{Cross-View Splatter: Feed-Forward View Synthesis with Georeferenced Images}},
  author    = {Turkulainen, Matias and Krishnan, Akshay and Aleotti, Filippo and Sayed, Mohamed and Garcia-Hernando, Guillermo and Kannala, Juho and Solin, Arno and Brostow, Gabriel and Turmukhambetov, Daniyar},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## Acknowledgements

This project builds on [VGGT](https://github.com/facebookresearch/vggt), [AnySplat](https://github.com/OpenRobotLab/AnySplat),
[DINOv2](https://github.com/facebookresearch/dinov2), [gsplat](https://github.com/nerfstudio-project/gsplat) and the
[pixelSplat](https://github.com/dcharatan/pixelsplat)/[NoPoSplat](https://github.com/cvg/NoPoSplat) evaluation tooling, and
on the Tanks and Temples, DL3DV-10K, VIGOR, Mapillary Metropolis, Map-free and Virtual KITTI 2 datasets.
