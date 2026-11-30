import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from osmsplat.datasets.base_iterable_dataset import BaseDatasetCfg, BaseIterableDataset
from osmsplat.datasets.view_sampler import ViewSampler
from osmsplat.misc.cam_utils import camera_normalization

logger = logging.getLogger("osmsplat.datasets.dl3dv")
logger.setLevel(logging.INFO)


@dataclass
class DatasetDL3DVCfg(BaseDatasetCfg):
    name: str = "dl3dv"
    relative_pose: bool = True


class DatasetDL3DV(BaseIterableDataset):
    cfg: DatasetDL3DVCfg
    """Dataloader for DL3DV dense reconstructions.

    Assumes the dataset is arranged as:
        ROOT/<scene>/<subscene>/dense/{rgb, depth, cam, sky_mask, outlier_mask}

    - rgb: PNG images (N frames)
    - depth: per-frame float32 .npy depth maps
    - cam: per-frame .npz with keys 'intrinsic' (3x3) and 'pose' (4x4, camera-to-world)
    - sky_mask/outlier_mask: PNG masks used to sanitize depth

    Sampling of context/target views is delegated to the configured ViewSampler.
    """

    def __init__(
        self,
        cfg: DatasetDL3DVCfg,
        stage: Literal["train", "test"],
        view_sampler: ViewSampler = None,
        shuffle_train: bool = False,
    ) -> None:
        self.cfg = cfg
        self.root = Path(cfg.root)
        self.input_image_shape = cfg.input_image_shape
        self.stage = stage

        super().__init__(cfg, stage, view_sampler, shuffle_train)

    def _get_terrain_map(self, pano_path: Path, heading: float, shifts) -> Optional[np.ndarray]:
        return None

    def _get_satellite(
        self, satellite_path, heading: float = None, shifts: Optional[np.ndarray] = None
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        return None, None, None

    def _build_samples(self):
        """Scan DL3DV directory for scenes and frames.

        Expected structure:
            ROOT/scene/subscene/dense/{rgb, depth, cam, sky_mask, outlier_mask}
        For each '<scene>/<subscene>' pair we register a sample key and store the
        ordered list of RGB frames found under 'dense/rgb'.
        """
        self.samples = []
        self.samples_to_frames = {}

        if not self.root.exists():
            raise FileNotFoundError(f"DL3DV root not found: {self.root}")

        self.scene_dirs = {}
        for sub_dir in ["1K", "2K", "3K", "4K", "5K", "6K", "7K"]:
            for d in sorted((self.root / sub_dir).iterdir()):
                if d.is_dir():
                    self.scene_dirs[d.name] = str(d.resolve())
        self.scenes = list(self.scene_dirs.keys())

        self.training_cache_filepath = self.root / ".dl3dv_training_cache.json"
        with open(self.training_cache_filepath, "r") as f:
            self.training_cache = json.load(f)

    def _load_data_for_viewsampler(self, scene: str) -> Tuple[
        List[str],  # image_filepaths
        List[torch.Tensor],  # camera_to_worlds
        List[torch.Tensor],  # intrinsics
        List[str],  # depth_filepaths
        List[str],  # sky_mask_filepaths
        List[str],  # outlier_mask_filepaths
    ]:
        scene_dir = Path(self.scene_dirs[scene]) / "dense"
        rgb_dir = scene_dir / "rgb"
        depth_dir = scene_dir / "depth"
        cam_dir = scene_dir / "cam"
        outlier_dir = scene_dir / "outlier_mask"
        sky_mask_dir = scene_dir / "sky_mask"

        image_filepaths: List[str] = []
        depth_filepaths: List[str] = []
        intrinsics_33s: List[torch.Tensor] = []
        camera_to_worlds_44s: List[torch.Tensor] = []
        sky_mask_filepaths: List[str] = []
        outlier_mask_filepaths: List[str] = []

        if self.stage == "train":
            rgb_indices = self.training_cache["timestamp_cache"][scene]
            rgb_paths = [Path(rgb_dir) / f"frame_{idx:05d}.png" for idx in rgb_indices]
        else:
            rgb_paths = sorted(
                [Path(rgb_dir) / f for f in os.listdir(rgb_dir) if f.endswith(".png")]
            )

        for rgb_path in rgb_paths:
            image_filepaths.append(str(rgb_path))
            basename = rgb_path.stem

            depth_path = os.path.join(depth_dir, f"{basename}.npy")
            depth_filepaths.append(str(depth_path))

            sky_mask_path = os.path.join(sky_mask_dir, f"{basename}.png")
            sky_mask_filepaths.append(str(sky_mask_path))

            outlier_mask_path = os.path.join(outlier_dir, f"{basename}.png")
            outlier_mask_filepaths.append(str(outlier_mask_path))

            cam_filepath = os.path.join(cam_dir, f"{basename}.npz")
            cam_data = np.load(cam_filepath)

            # cam_data["intrinsic"]: 3x3, cam_data["pose"]: 4x4 (assumed c2w)
            intrinsic_33 = torch.from_numpy(cam_data["intrinsic"].astype(np.float32))
            camera_to_world_44 = torch.from_numpy(cam_data["pose"].astype(np.float32))

            intrinsics_33s.append(intrinsic_33)
            camera_to_worlds_44s.append(camera_to_world_44)

        return (
            image_filepaths,
            camera_to_worlds_44s,
            intrinsics_33s,
            depth_filepaths,
            sky_mask_filepaths,
            outlier_mask_filepaths,
        )

    def _load_depth(
        self, depth_filepath: Path, sky_mask_filepath: Path, outlier_mask_filepath: Path
    ) -> torch.Tensor:
        """Load and sanitize DL3DV depth map using sky/outlier masks.
        depth:  invalid set to 0
        """

        depth_hw = torch.from_numpy(np.load(depth_filepath)).float()
        outlier_mask_hw = torch.from_numpy(np.array(Image.open(outlier_mask_filepath))) > 127
        sky_mask_hw = torch.from_numpy(np.array(Image.open(sky_mask_filepath))) > 127

        depth_hw[torch.logical_or(outlier_mask_hw, sky_mask_hw)] = 0.0

        return depth_hw

    def __iter__(self):
        while True:
            if self.stage != "test":
                if self.cfg.overfit_to_scene is not None:
                    scene = self.cfg.overfit_to_scene
                else:
                    scenes = self.shuffle(self.scenes) if self.shuffle_train else self.scenes
                    scene = np.random.choice(scenes)

                    if self.debug_mode:
                        scene = "383e52739a0d77e88d52395c8864f89528ce2de39e41799c8de8f1173d2e6ef9"
            else:
                # Test: iterate all scenes sequentially, return all frames as context
                if not hasattr(self, "scene_iter"):
                    self.scene_iter = iter(self.scenes)
                try:
                    scene = next(self.scene_iter)
                except StopIteration:
                    logger.info("No more samples left in the dataset.")
                    return

            (
                image_filepaths,
                camera_to_worlds_44s,
                intrinsics_33s,
                depth_filepaths,
                sky_mask_filepaths,
                outlier_mask_filepaths,
            ) = self._load_data_for_viewsampler(scene)
            camera_to_worlds_b44 = torch.stack(camera_to_worlds_44s).to(torch.float32)
            intrinsics_b33 = torch.stack(intrinsics_33s).to(torch.float32)

            try:
                context_indices, target_indices, camera = self.view_sampler.sample(
                    scene,
                    camera_to_worlds_b44,
                    intrinsics_b33,
                )
                # debug, use fixed indices
                if self.debug_mode:
                    context_indices = torch.tensor(
                        [135, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=torch.int64
                    )
                    target_indices = torch.tensor([0, 1], dtype=torch.int64)
            except ValueError:
                # Skip because the example doesn't have enough frames.
                continue

            num_context_frames = len(context_indices)
            indices = torch.cat([context_indices, target_indices])

            out_images: List[torch.Tensor] = []
            out_extrinsics: List[torch.Tensor] = []
            out_intrinsics: List[torch.Tensor] = []
            out_depth_maps: List[torch.Tensor] = []
            out_fnames: List[str] = []
            out_sky_masks: List[torch.Tensor] = []

            try:
                for idx in indices:
                    idx_i = idx.item()
                    out_fnames.append(Path(image_filepaths[idx_i]).stem)

                    img = self._load_image(image_filepaths[idx_i])
                    K = intrinsics_b33[idx_i]
                    pose = camera_to_worlds_b44[idx_i]

                    processed_img, K = self.resize_and_square_crop(
                        to_pil_image(img), K.numpy(), self.input_image_shape[0]
                    )
                    img = self.to_tensor(processed_img)
                    K = torch.from_numpy(K)

                    processed_sky_mask, _ = self.resize_and_square_crop(
                        np.array(Image.open(sky_mask_filepaths[idx_i])),
                        None,
                        self.input_image_shape[0],
                    )
                    sky_mask_hw = (~(torch.tensor(processed_sky_mask) > 127)).float().squeeze()
                    sky_mask = sky_mask_hw[..., None]

                    out_images.append(img)
                    out_extrinsics.append(pose)
                    out_intrinsics.append(K)
                    out_sky_masks.append(sky_mask)

                    if self.cfg.load_depth:
                        depth_hw = self._load_depth(
                            Path(depth_filepaths[idx_i]),
                            Path(sky_mask_filepaths[idx_i]),
                            Path(outlier_mask_filepaths[idx_i]),
                        )
                        depth_hw, _ = self.resize_and_square_crop(
                            depth_hw.numpy(), None, self.input_image_shape[0]
                        )
                        depth_hw = torch.tensor(depth_hw)
                        out_depth_maps.append(depth_hw)

            except Exception as e:
                logger.warning(f"Skipping scene {scene} due to error: {e}")
                continue

            out_images = torch.stack(out_images, dim=0)
            out_extrinsics = torch.stack(out_extrinsics, dim=0)
            out_intrinsics = torch.stack(out_intrinsics, dim=0)
            out_sky_masks = torch.stack(out_sky_masks, dim=0)

            if self.cfg.load_depth:
                out_depth_maps = torch.stack(out_depth_maps, dim=0)[..., None]

            if self.cfg.relative_pose:
                pivot = out_extrinsics[0:1].clone()
                out_extrinsics = camera_normalization(pivot, out_extrinsics)

            # VGGT style scene normalization
            scale = 1
            max_avg_scale = None
            if self.cfg.load_depth and not self.cfg.keep_metric:
                (
                    out_extrinsics,
                    out_depth_maps,
                    scale,
                ) = self._scene_normalization(
                    extrinsics=out_extrinsics,
                    intrinsics=out_intrinsics,
                    depth_maps=out_depth_maps,
                    max_avg_scale=max_avg_scale,
                )

            example = {
                "context": {
                    "extrinsics_b44": out_extrinsics[:num_context_frames],
                    "intrinsics_b33": out_intrinsics[:num_context_frames],
                    # 0->1
                    "image_b3hw": out_images[:num_context_frames],
                    "index": context_indices,
                    "fname": out_fnames[:num_context_frames],
                    # 0->1. 1 is sky, 0 is not sky
                    "sky_mask_bhw1": out_sky_masks[:num_context_frames],
                    # 0->1. 1 is valid, 0 is invalid. In this case all pixels are valid.
                    "valid_mask_bhw1": torch.ones_like(out_sky_masks[:num_context_frames]),
                },
                "target": {
                    "extrinsics_b44": out_extrinsics[num_context_frames:],
                    "intrinsics_b33": out_intrinsics[num_context_frames:],
                    "image_b3hw": out_images[num_context_frames:],
                    "index": target_indices,
                    "sky_mask_bhw1": out_sky_masks[num_context_frames:],
                    "valid_mask_bhw1": torch.ones_like(out_sky_masks[num_context_frames:]),
                },
                "scene": scene,
                "scale": scale,
            }

            if self.cfg.load_depth:
                example["context"]["depth_bhw1"] = out_depth_maps[:num_context_frames]
                example["target"]["depth_bhw1"] = out_depth_maps[num_context_frames:]

            yield example


if __name__ == "__main__":
    # Minimal smoke test
    from osmsplat.datasets.view_sampler.view_sampler_bounded import (
        ViewSamplerBounded,
        ViewSamplerBoundedCfg,
    )

    view_cfg = ViewSamplerBoundedCfg(
        name="bounded",
        num_context_views=3,
        num_target_views=3,
        min_distance_between_context_views=1,
        max_distance_between_context_views=10,
        min_distance_to_context_views=1,
        warm_up_steps=0,
        initial_min_distance_between_context_views=1,
        initial_max_distance_between_context_views=15,
    )
    view_sampler = ViewSamplerBounded(
        cfg=view_cfg, stage=None, is_overfitting=False, step_tracker=None
    )

    cfg = DatasetDL3DVCfg(
        root=os.path.join(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"), "dl3dv_cut3r"),
        input_image_shape=(518, 518),
        view_sampler=view_cfg,
        load_depth=True,
        keep_metric=False,
    )

    dataset = DatasetDL3DV(cfg, stage="train", view_sampler=view_sampler, shuffle_train=True)
    sample = next(iter(dataset))
    print("Loaded DL3DV sample:", sample["scene"], sample["context"]["image_b3hw"].shape)

    from osmsplat.misc.image_io import save_image, vis_depth_map

    save_image(sample["context"]["image_b3hw"][0], "./scratch/debug_dl3dv_image.png")
    save_image(vis_depth_map(sample["context"]["depth_bhw1"][0]), "./scratch/debug_dl3dv_depth.png")
