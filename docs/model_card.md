---
license: other
license_name: niantic-spatial-non-commercial
license_link: https://github.com/nianticspatial/cross-view-splatter/blob/main/LICENSE
pipeline_tag: image-to-3d
tags:
  - gaussian-splatting
  - novel-view-synthesis
  - satellite-imagery
  - feed-forward
  - vggt
---

# Cross-View Splatter (CVPR 2026)

Weights for **Cross-View Splatter: Feed-Forward View Synthesis with Georeferenced Images**
(Turkulainen et al., CVPR 2026). [Paper](https://arxiv.org/abs/2605.19656) ·
[Project page](https://nianticspatial.github.io/cross-view-splatter/) ·
[Code](https://github.com/nianticspatial/cross-view-splatter)

| File | Size | Notes |
|---|---|---|
| `cross_view_splatter_cvpr26.ckpt` | 6.2 GB | fp32 weights only (1.55 B parameters), Lightning-compatible |
| `cross_view_splatter_cvpr26.ckpt.sha256` | | checksum |

The model takes 1–3 GPS-tagged ground-level images plus a north-up satellite raster (2 px/m) and
predicts pixel-aligned 3D Gaussians for both the ground views and the satellite view in a shared
metric frame. Backbone: VGGT-1B (frozen frame/global attention), a DINOv2 ViT-S/14 satellite tower and
12 cross-view attention blocks; heads for depth, camera, ground Gaussians and terrain Gaussians.

## Usage

```bash
pip install -e .
python scripts/download_weights.py         # -> pretrained_weights/cross_view_splatter_cvpr26.ckpt
python -m osmsplat.eval +evaluation=tandt_benchmark
# or reference the Hub directly
python -m osmsplat.eval +evaluation=tandt_benchmark \
    checkpointing.load=hf://NianticSpatial/cross-view-splatter/cross_view_splatter_cvpr26.ckpt
```

## Training data

Metropolis, VIGOR, Map-free, Virtual KITTI 2 and DL3DV-10K ground imagery with satellite rasters
from Google Maps / Azure Maps / Esri and terrain height maps from public lidar. Fine-tuned from
[VGGT-1B](https://huggingface.co/facebook/VGGT-1B) and [AnySplat](https://huggingface.co/lhjiang/anysplat);
the weights are therefore subject to the VGGT license (non-commercial research use) in addition to the
project license.

## Citation

```bibtex
@inproceedings{turkulainen2026crossviewsplatter,
  title     = {{Cross-View Splatter: Feed-Forward View Synthesis with Georeferenced Images}},
  author    = {Turkulainen, Matias and Krishnan, Akshay and Aleotti, Filippo and Sayed, Mohamed and Garcia-Hernando, Guillermo and Kannala, Juho and Solin, Arno and Brostow, Gabriel and Turmukhambetov, Daniyar},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```
