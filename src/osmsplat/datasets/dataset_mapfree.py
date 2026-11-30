import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as f
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from osmsplat.datasets.base_iterable_dataset import BaseDatasetCfg, BaseIterableDataset
from osmsplat.datasets.utils.colmap_utils import (
    read_binary_depth_colmap,
    read_colmap_data,
)
from osmsplat.datasets.view_sampler import ViewSampler
from osmsplat.misc.cam_utils import camera_normalization
from osmsplat.misc.image_io import save_image, vis_depth_map
from osmsplat.visualization.vis_tools import cv2_draw_camera_pose

logger = logging.getLogger("osmsplat.datasets.mapfree")
logger.setLevel(logging.INFO)


@dataclass
class DatasetMapFreeCfg(BaseDatasetCfg):
    name: str = "mapfree"
    relative_pose: bool = True
    overfit_to_scene: str | None = None
    load_every: int = 1
    use_gps: bool = False
    load_depth: bool = True
    rotate_90: bool = True
    keep_metric: bool = False  # if True, keep metric scale
    align_heading: bool = True
    augment_satellite: bool = False
    use_normals: bool = True


class DatasetMapFree(BaseIterableDataset):
    cfg: DatasetMapFreeCfg
    view_sampler: ViewSampler

    def __init__(
        self,
        cfg: DatasetMapFreeCfg,
        stage: str,
        view_sampler: ViewSampler,
        shuffle_train: bool = False,
    ) -> None:
        super().__init__(
            cfg=cfg, stage=stage, view_sampler=view_sampler, shuffle_train=shuffle_train
        )
        self.rotate_90 = cfg.rotate_90

        logger.info(
            f"Found {len(self.train_sequences)} train scenes, {len(self.val_sequences)} val scenes, and {len(self.test_sequences)} test scenes in the dataset."
        )

        self.max_depth_percentile = 98
        self.accepted_max_depth = 20

        self.sat_config = "64m_8ppm"

        # map augmentation parameters
        self.max_shift_pixels_u = 50  # pixels
        self.max_shift_pixels_v = 50  # pixels
        self.rotation_range = 20 * np.pi / 180  # 20 degrees

    def _build_samples(self):
        train_indices = np.arange(0, 459 + 1)
        val_indices = np.arange(460, 524 + 1)
        test_indices = np.arange(525, 654 + 1)

        self.private_to_public = {}
        self.train_sequences = []
        self.val_sequences = []
        self.test_sequences = []
        with open(self.root / "alignments_keyframe.txt", "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                seq_name = f"s{idx:05d}"
                private_name = line.split(" ")[0].split("_")
                self.private_to_public[private_name[0]] = seq_name + "/seq0"
                self.private_to_public[private_name[1]] = seq_name + "/seq1"

                if idx in train_indices:
                    self.train_sequences.append(private_name[0])
                    self.train_sequences.append(private_name[1])
                elif idx in val_indices:
                    self.val_sequences.append(private_name[1])
                elif idx in test_indices:
                    # test sequence seq0 has 1 frame, seq2 has trajectory
                    self.test_sequences.append(private_name[1])

        if self.stage == "train":
            self.samples = self.train_sequences
        elif self.stage == "val":
            self.samples = self.val_sequences
        else:
            self.samples = self.test_sequences

    def _load_depth(self, depth_path: Path) -> np.ndarray:
        if depth_path.exists():
            depthmap = read_binary_depth_colmap(depth_path)
            depthmap = depthmap.astype(np.float32)
            max_depth = min(
                np.percentile(depthmap, self.max_depth_percentile),
                self.accepted_max_depth,
            )
            depthmap[depthmap < 0] = 0
            depthmap[depthmap > max_depth] = 0
            depthmap[~np.isfinite(depthmap)] = 0  # invalid
        else:
            depthmap = np.zeros(self.cfg.input_image_shape)
            depthmap = depthmap.astype(np.float32)

        return depthmap

    def _load_data_for_viewsampler(self, scene) -> Tuple[
        List[str],  # image_filenames
        List[torch.Tensor],  # camera2worlds
        List[torch.Tensor],  # intrinsics
        Optional[List[str]],  # depth_filenames (optional)
    ]:
        """(Abstract) Loads data for the view sampler.
        Returns:
            - image_filenames: List of image file paths.
            - camera2worlds: List of camera extrinsics (poses).
            - intrinsics: List of camera intrinsics matrices.
            - depth_maps: Optional list of depth maps (if available).
        """
        scene_path = self.root / "reconstructions" / scene / "images"
        if self.cfg.use_gps:
            colmap_path = self.root / "reconstructions" / scene / "aligned_geoloc"
        else:
            colmap_path = self.root / "reconstructions" / scene / "aligned"
        depth_path = self.root / "depth" / self.private_to_public[scene]

        if not (colmap_path / "cameras.bin").exists():
            raise FileNotFoundError(f"Could not find {colmap_path / 'cameras.bin'}.")

        (
            scene_image_filenames,
            scene_camtoworlds,
            scene_Ks,
            scene_params,
            camtype,
        ) = read_colmap_data(colmap_path)

        scene_image_filenames = scene_image_filenames[:: self.cfg.load_every]
        camera2worlds = scene_camtoworlds[:: self.cfg.load_every]
        Ks = scene_Ks[:: self.cfg.load_every]

        image_filenames = [scene_path / fname for fname in scene_image_filenames]

        if self.cfg.load_depth and self.stage == "train":
            depth_filenames = [
                depth_path / f"{fname}.geometric.bin" for fname in scene_image_filenames
            ]
            return image_filenames, camera2worlds, Ks, depth_filenames

        return image_filenames, camera2worlds, Ks, None

    def _get_satellite(
        self, scene: str
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        """(Abstract) Returns the OSM satellite image and its metadata for a given scene.
        Returns:
            - osm_image: OSM image as a numpy array.
            - satellite_image: Satellite image as a numpy array.
            - metadata: Additional metadata dict about the satellite image.
        """
        scene = scene.replace(".107", "")
        osm = None
        satellite = None

        # frame metadata
        metadata = None
        metadata_path = self.root / "geoloc" / scene / "osm" / "frame_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as fid:
                metadata = json.load(fid)

        # satellite img: <root>/geoloc/<scene>/satellite/<provider>_<spec>.png, first provider found
        satellite_dir = self.root / "geoloc" / scene / "satellite"
        satellite_path = None
        for provider in self.SATELLITE_PROVIDERS:
            candidate = satellite_dir / f"{provider}_{self.sat_config}.png"
            if candidate.exists():
                satellite_path = candidate
                break
        if satellite_path is not None:
            satellite = Image.open(satellite_path)

        if (self.cfg.augment_satellite or self.cfg.align_heading) and satellite is not None:
            # satellite.save("scratch/mapfree_satellite.png")
            first_frame_heading = metadata["frame_00000.jpg"]["theta"]
            first_frame_uv = metadata["frame_00000.jpg"]["uv"]

            if self.cfg.align_heading:
                satellite = self.align_satellite(
                    satellite,
                    shift_u=0,  # Kitti camera_02 shifts
                    shift_v=0,
                    heading=first_frame_heading,
                )

            ### debug
            # satellite.save("scratch/mapfree_satellite_aligned.png")
            # test_pose = np.array(satellite)
            # cv2_draw_camera_pose(
            #    test_pose,
            #    (*first_frame_uv, first_frame_heading if not self.cfg.align_heading else 0.0),
            #    color=(255, 0, 0),
            # )
            # cv2_draw_camera_pose(
            #    test_pose,
            #    (*hund_frame_uv, hund_frame_heading if not self.cfg.align_heading else hund_frame_heading - first_frame_heading),
            #    color=(0, 255, 0),
            # )
            # test_pose= cv2.cvtColor(test_pose, cv2.COLOR_RGB2BGR)
            # cv2.imwrite("scratch/mapfree_satellite_pose.png", test_pose)
            ###

            gt_shift_u_pixels = 0
            gt_shift_v_pixels = 0
            delta_theta = 0.0
            theta = 0.0 if self.cfg.align_heading else first_frame_heading
            if self.cfg.augment_satellite:
                gt_shift_x = np.random.uniform(-1, 1)
                gt_shift_y = np.random.uniform(-1, 1)
                gt_shift_u_pixels = gt_shift_x * self.max_shift_pixels_u  # u to the right
                gt_shift_v_pixels = gt_shift_y * self.max_shift_pixels_v  # v down
                delta_theta = np.random.uniform(-1, 1) * self.rotation_range  # radians

                theta += delta_theta
                satellite = self.augment_satellite(
                    satellite,
                    shift_u=gt_shift_u_pixels,
                    shift_v=gt_shift_v_pixels,
                    theta=delta_theta,
                )

            # change of coordinates due to rotation
            orig_u = gt_shift_u_pixels
            orig_v = gt_shift_v_pixels
            gt_shift_u_pixels = orig_u * np.cos(delta_theta) + orig_v * np.sin(delta_theta)
            gt_shift_v_pixels = -orig_u * np.sin(delta_theta) + orig_v * np.cos(delta_theta)
            # satellite.save("scratch/mapfree_satellite_augmented.png")

            new_first_frame_uv = [
                first_frame_uv[0] - gt_shift_u_pixels,
                first_frame_uv[1] - gt_shift_v_pixels,
            ]
            new_first_frame_theta = theta

            # update metadata uv, theta based on any augmentations
            for frame in metadata:
                if frame == "frame_00000.jpg":
                    metadata[frame]["uv"] = new_first_frame_uv
                    metadata[frame]["theta"] = new_first_frame_theta
                else:
                    prev_shift = metadata[frame]["uv"] - np.array(first_frame_uv)
                    if not self.cfg.align_heading:
                        gt_shift_u_pixels = prev_shift[0] * np.cos(delta_theta) + prev_shift[
                            1
                        ] * np.sin(delta_theta)
                        gt_shift_v_pixels = -prev_shift[0] * np.sin(delta_theta) + prev_shift[
                            1
                        ] * np.cos(delta_theta)
                    else:
                        gt_shift_u_pixels = prev_shift[0] * np.cos(
                            delta_theta - first_frame_heading
                        ) + prev_shift[1] * np.sin(delta_theta - first_frame_heading)
                        gt_shift_v_pixels = -prev_shift[0] * np.sin(
                            delta_theta - first_frame_heading
                        ) + prev_shift[1] * np.cos(delta_theta - first_frame_heading)

                    new_uv = new_first_frame_uv + np.array([gt_shift_u_pixels, gt_shift_v_pixels])
                    metadata[frame]["uv"] = new_uv
                    metadata[frame]["theta"] = (
                        metadata[frame]["theta"] - first_frame_heading + theta
                    )

        if satellite is not None:
            satellite = np.array(satellite)[..., :3]
            satellite = self.to_tensor(satellite)
            satellite = f.resize(
                satellite, (self.cfg.input_image_shape[0], self.cfg.input_image_shape[0])
            )
        return osm, satellite, metadata

    def _rotate_90(self, image: np.ndarray, extrinsics, intrinsics) -> np.ndarray:
        # Unprocessed mapfree dataset is rotated by 90 degrees.
        image = torch.rot90(image, k=-1, dims=[-2, -1])
        rotation_90_cw = torch.tensor(
            [
                [0, 1, 0, 0],
                [-1, 0, 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=torch.float32,
            device=extrinsics.device,
        )

        extrinsics = extrinsics @ rotation_90_cw

        # swap intrinsics axes
        intrinsics = intrinsics.clone()
        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]
        intrinsics[0, 0] = fy
        intrinsics[1, 1] = fx
        intrinsics[0, 2] = cy
        intrinsics[1, 2] = cx
        return image, extrinsics, intrinsics

    def __iter__(self):
        # sample indices
        while True:
            # pick scene based on split
            if self.cfg.overfit_to_scene is not None:
                scene = self.cfg.overfit_to_scene
            else:
                if self.stage == "train" and self.shuffle_train:
                    scenes = self.shuffle(self.samples)
                else:
                    scenes = self.samples
                scene = np.random.choice(scenes)

            if self.cfg.use_gps:
                try:
                    osm, satellite, frame_metadata = self._get_satellite(scene)
                except Exception as e:
                    logger.error(f"Error loading satellite for scene {scene}: {e}")
                    continue
                if satellite is None:
                    logger.debug(f"Skipping scene {scene} because it has no OSM or satellite data.")
                    continue

            try:
                image_filenames, extrinsics, intrinsics, depth_filenames = (
                    self._load_data_for_viewsampler(scene)
                )
            except Exception as e:
                logger.error(f"Error loading data for scene {scene}: {e}")
                continue

            extrinsics = torch.stack([self.to_tensor(i)[0] for i in extrinsics]).to(torch.float32)
            intrinsics = torch.stack([self.to_tensor(i)[0] for i in intrinsics]).to(torch.float32)

            try:
                context_indices, target_indices, overlap = self.view_sampler.sample(
                    scene,
                    extrinsics,
                    intrinsics,
                )
                # context_indices = torch.tensor([0, 50])
                # target_indices = torch.empty(0, dtype=torch.int64)
            except ValueError:
                # Skip because the example doesn't have enough frames.
                continue

            num_context_frames = len(context_indices)
            indices = torch.cat([context_indices, target_indices])

            out_images = []
            out_extrinsics = []
            out_intrinsics = []
            out_depth_maps = []

            try:
                for idx in indices:
                    if idx >= len(image_filenames):
                        logger.debug(
                            f"Skipping index {idx} because it is out of bounds for the image filenames."
                        )
                        continue

                    img = self._load_image(
                        image_filenames[idx.item()],
                    )
                    K = intrinsics[idx.item()]
                    pose = extrinsics[idx.item()]

                    if self.rotate_90:
                        img, pose, K = self._rotate_90(img, pose, K)

                    # resize and crop
                    processed_img, K = self.resize_and_square_crop(
                        to_pil_image(img), K.numpy(), self.input_image_shape[0]
                    )
                    img = self.to_tensor(processed_img).float()
                    K = torch.from_numpy(K).float()

                    out_images.append(img)
                    out_extrinsics.append(pose)
                    out_intrinsics.append(K)

                    if self.cfg.load_depth and self.stage == "train":
                        depth = self._load_depth(Path(depth_filenames[idx.item()]))
                        if depth.shape != (720, 540):
                            raise ValueError(
                                f"Depth map for index {idx} has unexpected shape {depth.shape}. Expected (720, 540)."
                            )
                        # resize and crop
                        depth, _ = self.resize_and_square_crop(
                            depth, K.numpy(), self.input_image_shape[0]
                        )
                        depth = self.to_tensor(depth).float()
                        out_depth_maps.append(depth)

            except Exception as e:
                logger.error(
                    f" loading images for scene {scene} / {self.private_to_public[scene]}: {e}"
                )
                continue

            out_images = torch.stack(out_images, dim=0)
            out_extrinsics = torch.stack(out_extrinsics, dim=0)
            out_intrinsics = torch.stack(out_intrinsics, dim=0)

            if self.cfg.load_depth and self.stage == "train":
                # depths are b,v,h,w,1
                out_depth_maps = torch.stack(out_depth_maps).permute(0, 2, 3, 1)

            # TODO move to base iterable dataset
            if self.cfg.relative_pose:
                pivot = out_extrinsics[0:1].clone()
                out_extrinsics = camera_normalization(pivot, out_extrinsics)

            # VGGT style scene normalization
            scale = 1
            if self.stage == "train" and self.cfg.load_depth and not self.cfg.keep_metric:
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

            if self.cfg.load_depth and self.stage == "train":
                example["context"]["depth_bhw1"] = out_depth_maps[:num_context_frames]
                example["target"]["depth_bhw1"] = out_depth_maps[num_context_frames:]

            if self.cfg.use_normals and self.stage == "train":
                assert self.cfg.load_depth, "To use normals, depth must be loaded."
                out_normals = self._load_normals(out_depth_maps, out_intrinsics)
                example["context"]["normal_b3hw"] = out_normals[:num_context_frames]
                example["target"]["normal_b3hw"] = out_normals[num_context_frames:]

            if self.cfg.use_gps:
                example["meta"] = {"sat": satellite.unsqueeze(0)}
                example["meta"]["pixels_per_meter"] = 8

                if frame_metadata is not None:
                    context_r = []
                    context_uv = []
                    context_latlon = []
                    for idx in context_indices:
                        fname = image_filenames[idx.item()].name
                        meta = frame_metadata[fname]
                        context_r.append(meta["theta"])
                        context_uv.append(meta["uv"])
                        context_latlon.append(meta["latlon"])
                    context_latlon = torch.from_numpy(np.array(context_latlon)).float()
                    context_r = torch.from_numpy(np.array(context_r)).float()
                    context_uv = torch.from_numpy(np.array(context_uv)).float()

                    example["meta"]["context_r"] = context_r
                    example["meta"]["context_uv"] = context_uv
                    example["meta"]["context_latlon"] = context_latlon

            yield example


if __name__ == "__main__":
    from osmsplat.datasets.view_sampler.view_sampler_bounded import (
        ViewSamplerBounded,
        ViewSamplerBoundedCfg,
    )

    view_cfg = ViewSamplerBoundedCfg(
        name="bounded",
        num_context_views=2,
        num_target_views=2,
        min_distance_between_context_views=100,
        max_distance_between_context_views=200,
        min_distance_to_context_views=0,
        warm_up_steps=0,
        initial_min_distance_between_context_views=25,
        initial_max_distance_between_context_views=25,
    )

    viewsamper = ViewSamplerBounded(
        cfg=view_cfg,
        stage=None,
        is_overfitting=False,
        step_tracker=None,
    )

    config = DatasetMapFreeCfg(
        root=os.path.join(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"), "mapfree"),
        view_sampler=view_cfg,
        # overfit_to_scene="cacc15d1d64a47f2b7932fb50332e83e.107",  # "8e83386cac5a4a729a0d350dc707660b.107",
        use_gps=True,
        load_depth=True,
        relative_pose=True,  # TODO check this
        keep_metric=False,  # Keep metric scale for testing]
        augment_satellite=False,  # Augment satellite images
        align_heading=False,  # Align satellite images to the first frame heading
    )
    dataset = DatasetMapFree(
        cfg=config,
        stage="train",
        view_sampler=viewsamper,
        shuffle_train=False,
    )

    # seed
    torch.manual_seed(10)
    np.random.seed(10)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,  # Set to 0 for debugging     )
    )
    for batch in dataloader:
        depth = batch["context"]["depth_bhw1"][0][0]
        save_image(batch["context"]["image_b3hw"][0], "scratch/test_mapfree_image.png")
        overlay = 0.7 * batch["context"]["image_b3hw"][0] + 0.3 * vis_depth_map(
            batch["context"]["depth_bhw1"][0].squeeze(0)
        )
        save_image(
            overlay,
            "scratch/test_mapfree_overlay.png",
        )

        satellite = batch["meta"]["sat"][0][0]
        satellite = np.array(to_pil_image(satellite))

        for view in range(batch["meta"]["context_uv"][0].shape[0]):
            uv = batch["meta"]["context_uv"][0, view]
            theta = batch["meta"]["context_r"][0, view]
            pose = (*uv.cpu().numpy(), theta.cpu().numpy())
            cv2_draw_camera_pose(
                satellite,
                pose,
                color=(255, 0, 0) if view == 0 else (0, 255, 0),
            )
        satellite = cv2.cvtColor(satellite, cv2.COLOR_RGB2BGR)
        cv2.imwrite("scratch/test_mapfree_satellite_pose.png", satellite)

        normals = batch["target"]["normal_b3hw"][0]
        save_image((normals + 1) / 2, "scratch/test_mapfree_normals.png")
        import time

        quit()
        time.sleep(4)
