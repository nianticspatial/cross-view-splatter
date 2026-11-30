# Third-party notices

This repository builds on the following open-source projects, pretrained models and datasets.
Each is subject to its own license, reproduced or linked below. The Cross-View Splatter license
(see `LICENSE`) applies only to the original code and weights of this project.

## Code

| Component | Where | License |
|---|---|---|
| [VGGT](https://github.com/facebookresearch/vggt) (Wang et al., CVPR 2025) — aggregator, DPT/camera heads, RoPE, layers | `src/osmsplat/models/backbone/`, `src/osmsplat/heads/`, `src/osmsplat/layers/`, `src/osmsplat/utils/{pose_enc,rotation,geometry}.py` | [VGGT license](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt) (Meta, non-commercial research use) |
| [DINOv2](https://github.com/facebookresearch/dinov2) — vision transformer layers used for the patch embeddings | `src/osmsplat/layers/` | Apache-2.0 |
| [AnySplat](https://github.com/OpenRobotLab/AnySplat) (Jiang et al., 2025) — Gaussian DPT head design and initial weights | `src/osmsplat/heads/gs_head.py`, `convert_anysplat_state_dict` | MIT |
| [gsplat](https://github.com/nerfstudio-project/gsplat) — Gaussian rasterisation | dependency | Apache-2.0 |
| [PixelSplat / MVSplat / NoPoSplat](https://github.com/dcharatan/pixelsplat) lineage — evaluation index format, view samplers, drawing utilities | `src/osmsplat/datasets/view_sampler/`, `src/osmsplat/visualization/` | MIT |
| [Sky Segmentation](https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing) ONNX model (`JianyuanWang/skyseg` on Hugging Face) | `scripts/data/run_sky_segment.py` | see upstream |
| [UniK3D](https://github.com/lpiccinelli-eth/UniK3D) — monocular depth for VIGOR panoramas | `scripts/data/run_unik3d.py` | see upstream (weights CC BY-NC 4.0) |
| [Metropolis SDK](https://github.com/mapillary/metropolis_sdk) | optional dependency | MIT |

## Model weights

* `cross_view_splatter_cvpr26.ckpt` was fine-tuned from [VGGT-1B](https://huggingface.co/facebook/VGGT-1B)
  and [AnySplat](https://huggingface.co/lhjiang/anysplat) weights. Use of the released weights is therefore also
  subject to the VGGT license (non-commercial research use).
* The satellite patch embedding is initialised from DINOv2 ViT-S/14 (Apache-2.0).

## Datasets

| Dataset | Used for | License / terms |
|---|---|---|
| [Tanks and Temples](https://www.tanksandtemples.org/) (Knapitsch et al., 2017) | benchmark (10 outdoor scenes; images are obtained from the [MVSNet](https://github.com/YoYo000/MVSNet#download) preprocessed release; we host cameras, sparse depths and sky masks only) | [Tanks and Temples license](https://www.tanksandtemples.org/license/) (non-commercial research use, attribution required) |
| [DL3DV-10K Benchmark](https://github.com/DL3DV-10K/Dataset) (Ling et al., 2024) | benchmark (40 outdoor scenes; images and COLMAP models are obtained from the official gated release; we host sky masks, sparse depths and the geo-alignment only) | [DL3DV-10K Terms of Use](https://github.com/DL3DV-10K/Dataset#license) (non-commercial research and educational use) |
| [VIGOR](https://github.com/Jeff-Zilence/VIGOR) (Zhu et al., 2021), corrected splits from [SliceMatch](https://github.com/tudelft-iv/SliceMatch) | training | see upstream (research use) |
| [Mapillary Metropolis](https://www.mapillary.com/dataset/metropolis) | training | Metropolis dataset license |
| [Map-free Relocalization](https://research.nianticlabs.com/mapfree-reloc-benchmark) (Arnold et al., 2022) | training | Niantic dataset license |
| [Virtual KITTI 2](https://europe.naverlabs.com/research/computer-vision/proxy-virtual-worlds-vkitti-2/) | training | CC BY-NC-SA 3.0 |
| Terrain height maps (VIGOR cities) | training | derived from publicly available lidar DEMs (exact source attribution to be added by the maintainers before release) |

## Satellite imagery

Satellite rasters are **not** redistributed. `scripts/data/fetch_satellite.py` downloads them from a
provider of your choice; you are responsible for complying with that provider's terms:

* Esri World Imagery — [Esri terms of use](https://www.esri.com/en-us/legal/terms/full-master-agreement);
  attribution: *Esri, Maxar, Earthstar Geographics, and the GIS User Community*.
* Microsoft Azure Maps — [Azure Maps terms](https://azure.microsoft.com/en-us/support/legal/).
* Google Maps — [Google Maps Platform Terms of Service](https://cloud.google.com/maps-platform/terms).
  The experiments in the paper used Google imagery under a commercial license.
