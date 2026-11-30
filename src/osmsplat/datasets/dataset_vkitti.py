import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torchvision.transforms.functional import to_pil_image

from osmsplat.datasets.base_iterable_dataset import BaseDatasetCfg, BaseIterableDataset
from osmsplat.datasets.view_sampler import ViewSampler
from osmsplat.misc.image_io import save_image, vis_depth_map

logger = logging.getLogger("osmsplat.datasets.vkitti")
logger.setLevel(logging.INFO)


train_splits = [
    "Scene18/morning",
    "Scene18/30-deg-right",
    "Scene18/rain",
    "Scene18/sunset",
    "Scene18/fog",
    "Scene18/15-deg-right",
    "Scene18/15-deg-left",
    "Scene18/overcast",
    "Scene18/30-deg-left",
    "Scene18/clone",
    "Scene02/morning",
    "Scene02/30-deg-right",
    "Scene02/rain",
    "Scene02/sunset",
    "Scene02/fog",
    "Scene02/15-deg-right",
    "Scene02/15-deg-left",
    "Scene02/overcast",
    "Scene02/30-deg-left",
    "Scene02/clone",
    "Scene20/morning",
    "Scene20/30-deg-right",
    "Scene20/rain",
    "Scene20/sunset",
    "Scene20/fog",
    "Scene20/15-deg-right",
    "Scene20/15-deg-left",
    "Scene20/overcast",
    "Scene20/30-deg-left",
    "Scene20/clone",
    "Scene01/morning",
    "Scene01/30-deg-right",
    "Scene01/rain",
    "Scene01/sunset",
    "Scene01/fog",
    "Scene01/15-deg-right",
    "Scene01/15-deg-left",
    "Scene01/overcast",
    "Scene01/30-deg-left",
    "Scene01/clone",
]

val_splits = [
    "Scene06/morning",
    "Scene06/30-deg-right",
    "Scene06/rain",
    "Scene06/sunset",
    "Scene06/fog",
    "Scene06/15-deg-right",
    "Scene06/15-deg-left",
    "Scene06/overcast",
    "Scene06/30-deg-left",
    "Scene06/clone",
]

test_split = val_splits


@dataclass
class DatasetVKITTICfg(BaseDatasetCfg):
    name: str = "vkitti"
    load_every: int = 1
    relative_pose: bool = True
    load_depth: bool = True
    keep_metric: bool = False
    cameras_are_circular: bool = False
    use_normals: bool = True


class DatasetVKITTI(BaseIterableDataset):
    cfg: DatasetVKITTICfg

    def __init__(
        self,
        cfg: DatasetVKITTICfg,
        stage: str,
        view_sampler: ViewSampler,
        shuffle_train: bool = False,
    ) -> None:
        super().__init__(cfg, stage, view_sampler, shuffle_train)

    def get_full_res_depth_filepath(self, scan_id, frame_id):
        """returns the filepath for a frame's depth file at the native
        resolution in the dataset.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            The full size depth frame from the dataset.

        """
        path = (
            Path(self.root)
            / scan_id
            / "frames"
            / "depth"
            / "Camera_0"
            / f"depth_{int(frame_id):05d}.png"
        )

        return str(path)

    def load_intrinsics(self, scan_id, frame_id=None, flip=False):
        """Loads intrinsics, computes scaled intrinsics, and returns a dict
        with intrinsics matrices for a frame at multiple scales.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame. Not needed for Hypersim as images
            share intrinsics across a scene.

        Returns:
            output_dict: A dict with
                - K_s{i}_b44 (intrinsics) and invK_s{i}_b44
                (backprojection) where i in [0,1,2,3,4]. i=0 provides
                intrinsics at the scale for depth_b1hw.
                - K_full_depth_b44 and invK_full_depth_b44 provides
                intrinsics for the maximum available depth resolution.
                Only provided when include_full_res_depth is true.

        """
        height_pixels, width_pixels = 375, 1242
        intrinsics = np.loadtxt(Path(self.root) / scan_id / "intrinsic.txt", skiprows=1)
        intrinsics = intrinsics[(intrinsics[:, 0] == int(frame_id)) & (intrinsics[:, 1] == 0)][0]

        K = torch.eye(4, dtype=torch.float32)
        K[0, 0] = intrinsics[2]
        K[1, 1] = intrinsics[3]
        K[0, 2] = intrinsics[4]
        K[1, 2] = intrinsics[5]

        return K

        top, left, h, w = self.random_resize_crop.get_params(
            torch.empty((height_pixels, width_pixels)),
            self.random_resize_crop.scale,
            self.random_resize_crop.ratio,
        )
        K[0, 2] = K[0, 2] - left
        K[1, 2] = K[1, 2] - top
        width_pixels = w
        height_pixels = h

        if flip:
            K[0, 2] = float(width_pixels) - K[0, 2]

        output_dict = {}

        # optionally include the intrinsics matrix for the full res depth map.
        if self.include_full_depth_K:
            output_dict["K_full_depth_b44"] = K.clone()
            output_dict["invK_full_depth_b44"] = torch.linalg.inv(K)

        K_matching = K.clone()
        K_matching[0] *= self.matching_width / float(width_pixels)
        K_matching[1] *= self.matching_height / float(height_pixels)
        output_dict["K_matching_b44"] = K_matching
        output_dict["invK_matching_b44"] = torch.linalg.inv(K_matching)

        # scale intrinsics to the dataset's configured depth resolution.
        K[0] *= self.depth_width / float(width_pixels)
        K[1] *= self.depth_height / float(height_pixels)

        # Get the intrinsics of all scales at various resolutions.
        for i in range(self.prediction_num_scales):
            K_scaled = K.clone()
            K_scaled[:2] /= 2**i
            invK_scaled = torch.linalg.inv(K_scaled)
            output_dict[f"K_s{i}_b44"] = K_scaled
            output_dict[f"invK_s{i}_b44"] = invK_scaled

        return output_dict, (left, top, left + width_pixels, top + height_pixels)

    def get_full_res_classgt_filepath(self, scan_id, frame_id):
        """returns the filepath for a frame's depth file at the native
        resolution in the dataset.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            The full size depth frame from the dataset.

        """
        path = (
            Path(self.root)
            / scan_id
            / "frames"
            / "classSegmentation"
            / "Camera_0"
            / f"classgt_{int(frame_id):05d}.png"
        )

        return str(path)

    def _load_depth(self, depth_path, is_float16=True):
        depth = cv2.imread(depth_path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        return depth

    def _get_satellite(
        self, scene: str
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        """Not implemented for VKitti dataset."""
        raise NotImplementedError

    def _load_classgt(self, classgt_path, is_float16=True):
        classgt = cv2.imread(classgt_path)
        return classgt

    def load_target_size_depth_and_mask(self, scan_id, frame_id, crop=None):
        """Loads a depth map at the resolution the dataset is configured for.

        Internally, if the loaded depth map isn't at the target resolution,
        the depth map will be resized on-the-fly to meet that resolution.

        NOTE: This function will place Zeros where depth maps are invalid.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            depth: depth map at the right resolution. Will contain NaNs
                where depth values are invalid.
            mask: a float validity mask for the depth maps. (1.0 where depth
            is valid).
            mask_b: like mask but boolean.
        """
        depth_filepath = self.get_full_res_depth_filepath(scan_id, frame_id)
        classgt_filepath = self.get_full_res_classgt_filepath(scan_id, frame_id)

        depth = self._load_depth(depth_filepath)
        classgt = self._load_classgt(classgt_filepath)
        if crop:
            depth = depth[crop[1] : crop[3], crop[0] : crop[2]]
            classgt = classgt[crop[1] : crop[3], crop[0] : crop[2]]

        # classgt = cv2.resize(
        #    classgt, dsize=(self.depth_width, self.depth_height), interpolation=cv2.INTER_NEAREST
        # )
        # depth = cv2.resize(
        #    depth, dsize=(self.depth_width, self.depth_height), interpolation=cv2.INTER_NEAREST
        # )

        skymask = torch.tensor(np.all(classgt == [255, 200, 90], axis=-1)).unsqueeze(0)
        mask_b = torch.tensor(depth < 65535).bool().unsqueeze(0)
        depth = torch.tensor(depth / 100).float().unsqueeze(0)

        # # Get the float valid mask
        mask_b.float()

        # set invalids to nan
        depth[~mask_b] = torch.tensor(np.nan)

        depth[skymask] = torch.tensor(np.nan)

        depth = torch.nan_to_num(depth, nan=0.0)

        valid_mask = torch.logical_and(mask_b, ~skymask)

        return depth, valid_mask

    def load_pose(self, scan_id, frame_id):
        """Loads a frame's pose file.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            world_T_cam (numpy array): matrix for transforming from the
                camera to the world (pose).
            cam_T_world (numpy array): matrix for transforming from the
                world to the camera (extrinsics).

        """
        extrinsics = np.loadtxt(Path(self.root) / scan_id / "extrinsic.txt", skiprows=1)

        cam_T_world = extrinsics[(extrinsics[:, 0] == int(frame_id)) & (extrinsics[:, 1] == 0)][
            0, 2:
        ]
        cam_T_world = cam_T_world.reshape((4, 4)).astype(np.float32)

        # Other way around?
        world_T_cam = np.linalg.inv(cam_T_world)

        # cam_T_world = np.linalg.inv(cam_T_world)
        # world_T_cam = np.linalg.inv(world_T_cam)

        return world_T_cam, cam_T_world

    def _build_samples(self):
        """Builds the list of sample keys for the dataset."""
        if self.stage == "train":
            samples = train_splits
        elif self.stage == "val":
            samples = val_splits
        elif self.stage == "test":
            samples = test_split
        self.samples = samples

    def _load_data_for_viewsampler(self, scene: str) -> Tuple[
        List[str],  # image_filenames
        List[torch.Tensor],  # camera2worlds
        List[torch.Tensor],  # intrinsics
        Optional[List[str]],  # depth_filenames (optional)
    ]:
        image_path = self.root / scene / "frames" / "rgb" / "Camera_0"

        scene_image_filenames = sorted([str(p) for p in image_path.glob("*.jpg") if p.is_file()])

        filenames = []
        intrinsics = []
        extrinsics = []
        depth_filenames = []
        for frame_id, fname in enumerate(scene_image_filenames[:: self.cfg.load_every]):
            # img = self._load_image(fname)
            c2w, w2c = self.load_pose(scene, frame_id)
            K = self.load_intrinsics(scene, frame_id)

            filenames.append(fname)
            intrinsics.append(K)
            extrinsics.append(self.to_tensor(c2w))
            if self.cfg.load_depth:
                depth_name = self.get_full_res_depth_filepath(scene, frame_id)
                depth_filenames.append(depth_name)

        return scene_image_filenames, extrinsics, intrinsics, depth_filenames

    def __iter__(self):
        while True:
            if self.cfg.overfit_to_scene is not None:
                scene = self.cfg.overfit_to_scene
            else:
                if self.shuffle_train:
                    scenes = self.shuffle(self.samples)
                else:
                    scenes = self.samples
                scene = np.random.choice(scenes)

            image_filenames, extrinsics, intrinsics, depth_filenames = (
                self._load_data_for_viewsampler(scene)
            )

            extrinsics = torch.stack(extrinsics).to(torch.float32).squeeze(1)
            intrinsics = torch.stack(intrinsics).to(torch.float32)

            try:
                context_indices, target_indices, overlap = self.view_sampler.sample(
                    scene,
                    extrinsics,
                    intrinsics,
                )
            except ValueError as e:
                logger.warning(f"Skipping scene {scene} due to error: {e}")
                continue

            num_context_frames = len(context_indices)
            indices = torch.cat([context_indices, target_indices])

            out_images = []
            out_extrinsics = []
            out_intrinsics = []
            out_depth_maps = []
            out_valid_masks = []

            for idx in indices:
                img = self._load_image(
                    image_filenames[idx.item()],
                )
                K = intrinsics[idx.item()]
                pose = extrinsics[idx.item()]

                # resize and crop
                processed_img, K = self.resize_and_square_crop(
                    to_pil_image(img), K.numpy(), self.input_image_shape[0]
                )
                img = self.to_tensor(processed_img).float()
                K = torch.from_numpy(K).float()

                out_images.append(img)
                out_extrinsics.append(pose)
                out_intrinsics.append(K)

                if self.cfg.load_depth:
                    depth, valid_mask = self.load_target_size_depth_and_mask(
                        str(scene), idx.item(), crop=None
                    )
                    depth = depth.squeeze(0)
                    valid_mask = valid_mask.squeeze(0).float()

                    # resize and crop
                    depth, _ = self.resize_and_square_crop(
                        depth.numpy(), K.numpy(), self.input_image_shape[0]
                    )
                    depth = self.to_tensor(depth)
                    valid_mask, _ = self.resize_and_square_crop(
                        valid_mask.numpy(), K.numpy(), self.input_image_shape[0]
                    )
                    valid_mask = self.to_tensor(valid_mask)

                    out_depth_maps.append(depth.permute(1, 2, 0))
                    out_valid_masks.append(valid_mask.permute(1, 2, 0))

            out_images = torch.stack(out_images, dim=0)
            out_extrinsics = torch.stack(out_extrinsics, dim=0)
            out_intrinsics = torch.stack(out_intrinsics, dim=0)[:, :3, :3]

            if self.cfg.load_depth:
                out_depth_maps = torch.stack(out_depth_maps)
                out_valid_masks = torch.stack(out_valid_masks, dim=0).int()

            if self.cfg.relative_pose:
                out_extrinsics = self._relative_pose(out_extrinsics)

            if self.cfg.use_normals:
                assert self.cfg.load_depth, "To use normals, depth must be loaded."
                out_normals = self._load_normals(out_depth_maps, out_intrinsics)

            # VGGT style scene normalization
            scale = 1
            if self.cfg.load_depth and not self.cfg.keep_metric:
                (
                    out_extrinsics,
                    out_depth_maps,
                    scale,
                ) = self._scene_normalization(
                    extrinsics=out_extrinsics,
                    intrinsics=out_intrinsics,
                    depth_maps=out_depth_maps,
                )

            example = {
                "context": {
                    "extrinsics_b44": out_extrinsics[:num_context_frames],
                    "intrinsics_b33": out_intrinsics[:num_context_frames],
                    "image_b3hw": out_images[:num_context_frames],
                    "index": context_indices,
                },
                "target": {
                    "extrinsics_b44": out_extrinsics[num_context_frames:],
                    "intrinsics_b33": out_intrinsics[num_context_frames:],
                    "image_b3hw": out_images[num_context_frames:],
                    "index": target_indices,
                },
                "scene": str(scene),
                "scale": scale,
            }

            if self.cfg.load_depth:
                example["context"]["depth_bhw1"] = out_depth_maps[:num_context_frames]
                example["target"]["depth_bhw1"] = out_depth_maps[num_context_frames:]

                example["context"]["sky_mask_bhw1"] = out_valid_masks[:num_context_frames]
                example["target"]["sky_mask_bhw1"] = out_valid_masks[num_context_frames:]

                # all pixels are valid for vkitti
                example["context"]["valid_mask_bhw1"] = torch.ones_like(
                    out_valid_masks[:num_context_frames]
                )
                example["target"]["valid_mask_bhw1"] = torch.ones_like(
                    out_valid_masks[num_context_frames:]
                )

            if self.cfg.use_normals:
                example["context"]["normal_b3hw"] = out_normals[:num_context_frames]
                example["target"]["normal_b3hw"] = out_normals[num_context_frames:]

            yield example


if __name__ == "__main__":
    # Example usage
    from osmsplat.datasets.view_sampler.view_sampler_bounded import (
        ViewSamplerBounded,
        ViewSamplerBoundedCfg,
    )

    view_cfg = ViewSamplerBoundedCfg(
        name="bounded",
        num_context_views=2,
        num_target_views=2,
        min_distance_between_context_views=1,
        max_distance_between_context_views=5,
        min_distance_to_context_views=0,
        warm_up_steps=0,
        initial_min_distance_between_context_views=1,
        initial_max_distance_between_context_views=5,
    )

    viewsamper = ViewSamplerBounded(
        cfg=view_cfg,
        stage=None,
        is_overfitting=False,
        step_tracker=None,
    )

    dataset_cfg = DatasetVKITTICfg(
        root=os.path.join(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"), "vkitti"),
        view_sampler=view_cfg,
        name="vkitti",
        overfit_to_scene=None,
        use_gps=False,
        load_depth=True,
        keep_metric=False,
    )

    dataset = DatasetVKITTI(
        cfg=dataset_cfg,
        stage="val",
        view_sampler=viewsamper,
        shuffle_train=True,
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,  # Set to 0 for debugging     )
    )

    for batch in dataloader:
        depth = batch["target"]["depth_bhw1"][0]
        normals = batch["target"]["normal_b3hw"][0]
        sky_mask = batch["target"]["sky_mask_bhw1"][0]

        print(batch["scene"])
        print(batch["scale"])
        print(
            batch["context"]["depth_bhw1"].min(),
            batch["context"]["depth_bhw1"].max(),
            batch["context"]["depth_bhw1"].mean(),
        )
        import time

        save_image(
            sky_mask.permute(0, 3, 1, 2).repeat(1, 3, 1, 1),
            "scratch/test_vkitti_sky_mask.png",
        )
        quit()

        time.sleep(1)
        save_image(
            vis_depth_map(depth),
            "scratch/test_vkitti_depth_map.png",
        )
        overlay = 0.7 * batch["context"]["image_b3hw"][0] + 0.3 * vis_depth_map(
            batch["context"]["depth_bhw1"][0].squeeze(1)
        )
        save_image(
            overlay,
            "scratch/test_vkitti_overlay.png",
        )

        save_image((normals + 1) / 2, "scratch/test_vkitti_normals.png")
