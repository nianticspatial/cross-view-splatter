---
license: other
license_name: mixed-see-readme
pretty_name: Cross-View Splatter benchmark data
tags:
  - novel-view-synthesis
  - satellite
  - gaussian-splatting
---

# Cross-View Splatter: benchmark metadata and training extras

Metadata for the paper [Cross-View Splatter: Feed-Forward View Synthesis with Georeferenced Images](https://huggingface.co/papers/2605.19656)
(CVPR 2026). Code: <https://github.com/nianticspatial/cross-view-splatter>. Model weights: <https://huggingface.co/NianticSpatial/cross-view-splatter>.
This repository contains only data derived by the authors. It contains **no Tanks and Temples or
DL3DV images and no satellite imagery**. To run the benchmarks you combine three sources, each with
one script from the code repository:

1. **Original images** from the upstream releases: `python scripts/data/prepare_benchmark.py tandt|dl3dv`
   (MVSNet-preprocessed [Tanks and Temples](https://github.com/YoYo000/MVSNet#download); official, gated
   [DL3DV-10K Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-10K-Benchmark)). The script verifies
   that you obtained exactly the files the paper numbers were computed on.
2. **This metadata**: `python scripts/download_data.py --dataset tandt dl3dv_benchmark`
   (checksums in `data/hosted_files.json` of the code repository).
3. **Satellite rasters**: `python scripts/data/fetch_satellite.py tandt|dl3dv` (Esri World Imagery by default).

| Archive | Content | Derived from |
|---|---|---|
| `tandt_metadata.tar.gz` (0.3 GB) | 10 outdoor scenes: MVSNet-format camera files (`cams/`), `pair.txt`, sky masks, sparse depth maps | Tanks and Temples (Knapitsch et al. 2017), [license](https://www.tanksandtemples.org/license/); camera files from the [MVSNet](https://github.com/YoYo000/MVSNet) preprocessed release (Yao et al. 2018) |
| `dl3dv_benchmark_metadata.tar.gz` (0.5 GB) | 40 outdoor scenes: sky masks, sparse depth maps, satellite-aligned ENU transforms | DL3DV-10K (Ling et al. 2024), [Terms of Use](https://github.com/DL3DV-10K/Dataset#license) |
| `vigor_extras.tar.gz` | corrected train/test splits, sky masks | VIGOR (Zhu et al. 2021); splits from SliceMatch (Lentsch et al. 2023) |
| `vigor_terrain_<City>.tar.zst` (×4) | terrain height maps, float16 512×512 @ 1 px/m, one per panorama | derived from publicly available lidar DEMs (source attribution pending) |

The metadata is provided for non-commercial research use. It is derived from the datasets listed
above and remains subject to their terms; by using it together with the original images you agree to
those terms. The Niantic Spatial license of the code and model weights does not extend to the source
datasets. See `THIRD_PARTY_NOTICES.md` in the code repository for details and for the
satellite-imagery provider terms.
