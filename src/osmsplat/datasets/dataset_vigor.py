import logging
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as f
from PIL import Image
from scipy.ndimage import map_coordinates
from torchvision.transforms.functional import to_pil_image

from osmsplat.datasets.base_iterable_dataset import BaseDatasetCfg, BaseIterableDataset
from osmsplat.datasets.view_sampler import ViewSampler
from osmsplat.misc.image_io import save_image, vis_depth_map
from osmsplat.visualization.vis_tools import cv2_draw_camera_pose

logger = logging.getLogger("osmsplat.datasets.vigor")
logger.setLevel(logging.INFO)


class PanoramaWarper:
    """
    A helper class to handle equirectangular to perspective warping.
    """

    def __init__(self, width: int, height: int, fov_x_degrees: float):
        self.width = width
        self.height = height
        self.fov_x_rad = np.radians(fov_x_degrees)

        # Cache the perspective grid coordinates, centered at (0,0).
        x_pers, y_pers = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        x_remap = (x_pers - width / 2.0).astype(np.float32)
        y_remap = (y_pers - height / 2.0).astype(np.float32)

        f = self.width / (2 * np.tan(self.fov_x_rad / 2))

        # Create 3D direction vectors for each pixel in the perspective image.
        cam_x = x_remap
        cam_y = -y_remap
        cam_z = np.full_like(cam_x, fill_value=f)

        # Combine into a (H, W, 3) matrix of vectors
        self.cam_vectors = np.stack([cam_x, cam_y, cam_z], axis=-1)

    def warp(self, pano_img: np.ndarray, yaw: float, pitch: float) -> Image.Image:
        """
        Warps a panorama to a perspective view given a yaw and pitch.
        """
        h_pano, w_pano, channels = pano_img.shape

        # Create the 3D rotation matrix from yaw and pitch
        yaw_rad = np.radians(yaw)
        pitch_rad = np.radians(pitch)
        cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
        cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)

        R_yaw = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
        R_pitch = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
        R = R_yaw @ R_pitch

        # Rotate the camera vectors into the world coordinate system
        world_vectors = self.cam_vectors @ R.T

        # Convert the 3D world vectors to spherical coordinates
        x_world, y_world, z_world = (
            world_vectors[..., 0],
            world_vectors[..., 1],
            world_vectors[..., 2],
        )

        lon = np.arctan2(x_world, z_world)
        lat = np.arctan2(y_world, np.sqrt(x_world**2 + z_world**2))

        # Convert spherical coordinates to panorama pixel coordinates
        u = (lon / (2 * np.pi) + 0.5) * w_pano
        v = (0.5 - lat / np.pi) * h_pano

        # Perform the warping using interpolation
        coords = np.stack([v, u], axis=-1)
        pers_img = np.zeros(
            (self.height, self.width, channels),
            dtype=np.uint8 if channels == 3 else np.float32,
        )
        for c in range(channels):
            pers_img[..., c] = map_coordinates(
                pano_img[..., c], coords.reshape(-1, 2).T, order=1, mode="wrap"
            ).reshape(self.height, self.width)

        if channels == 3:
            return Image.fromarray(pers_img)
        else:
            return pers_img


@dataclass
class DatasetVIGORCfg(BaseDatasetCfg):
    name: str = "vigor"
    use_gps: bool = True
    relative_pose: bool = True
    align_heading: bool = True
    align_to_direction: Literal["north", "east"] = (
        "north"  # this sets so that first image is pointing up in the satellite image
    )
    augment_satellite: bool = False
    single_satellite_per_scene: bool = True
    cities: List[str] = ("Chicago", "NewYork", "SanFrancisco", "Seattle")
    vigor_train_split_mode: str = "same"  # 'same' or 'cross'
    fov_x: float = 90.0  # pano to perspective FOV
    pitch_max_degrees: float = 0.1  # max pitch for panorama warping
    panorama_rotation_range: float = 360  # sampling range in degrees, for panorama warping
    pano_sampling_strategy: str = "uniform"  # 'random' or 'uniform'
    load_depth: bool = True
    maps_source: Literal["original", "zenith"] = "zenith"
    use_terrain: bool = True
    return_raw_pano: bool = False
    map_extent_meters: int = 224


class DatasetVIGOR(BaseIterableDataset):
    cfg: DatasetVIGORCfg

    def __init__(
        self,
        cfg: DatasetVIGORCfg,
        stage: str,
        view_sampler: ViewSampler = None,  # No view sampler for VIGOR, images are pano.
        shuffle_train: bool = False,
    ) -> None:
        self.cfg = cfg
        self.root = Path(cfg.root)

        self.vigor_train_split_mode = cfg.vigor_train_split_mode
        self.stage = stage

        split_dir = self.root / "splits_corrected"
        self.vigor_metadata = {}

        if self.vigor_train_split_mode == "same":
            self.cities = ["NewYork", "Seattle", "SanFrancisco", "Chicago"]
        elif self.vigor_train_split_mode == "cross":
            if self.stage == "train":
                self.cities = ["NewYork", "Seattle"]
            else:
                self.cities = ["SanFrancisco", "Chicago"]

        self.pano_paths = []
        self.sat_paths = []
        self.shifts = []

        for city in self.cities:
            if self.vigor_train_split_mode == "same":
                if self.stage == "train":
                    split_file = (
                        split_dir / city / f"same_area_balanced_{self.stage}__corrected.txt"
                    )
                else:
                    split_file = split_dir / city / "same_area_balanced_test__corrected.txt"
            elif self.vigor_train_split_mode == "cross":
                split_file = split_dir / city / "pano_label_balanced__corrected.txt"

            if not split_file.exists():
                print(f"Split file not found: {split_file}")
                continue
            with open(split_file, "r") as f:
                for line in f:
                    pano_fname, sat_fname, off_y, off_x = line.strip().split()[:4]

                    shifts = np.array([float(off_x), float(off_y)])
                    self.shifts.append(shifts)
                    self.pano_paths.append(self.root / city / "panorama" / pano_fname)
                    self.sat_paths.append(self.root / city / "satellite" / sat_fname)

                    # TODO: semi-positive satellite images
                    # data = np.array(line.split(' '))
                    # sats_for_pano = []
                    # for i in [1, 4, 7, 10]:
                    #    sats_for_pano.append(data[i])
                    # shifts = np.array([data[2:4], data[5:7], data[8:10], data[11:13]]).astype(float)

        super().__init__(cfg, stage, view_sampler, shuffle_train)

        # When using ViewSamplerEvaluation in test mode, filter & reorder samples
        # to match the JSON index (keyed by pano_id = filename prefix before the
        # first comma). Scenes not in the index are dropped.
        if stage == "test" and hasattr(self.view_sampler, "index"):
            by_id = {
                p.name.split(",")[0]: (p, s, sh)
                for p, s, sh in zip(self.pano_paths, self.sat_paths, self.shifts)
            }
            self.pano_paths, self.sat_paths, self.shifts = [], [], []
            for pano_id in self.view_sampler.index.keys():
                if pano_id not in by_id:
                    logger.warning("Eval index pano_id %s not found in splits, skipping", pano_id)
                    continue
                p, s, sh = by_id[pano_id]
                self.pano_paths.append(p)
                self.sat_paths.append(s)
                self.shifts.append(sh)
            self._build_samples()

        # Sat augmentation parameters
        self.max_shift_pixels_u = 20  # pixels
        self.max_shift_pixels_v = 20  # pixels
        self.rotation_range = 10 * np.pi / 180 * 3  # 10 degrees

        # TODO fix resolution here
        # original resolution of satellite images is 640
        self.meter_per_pixel_dict = {
            "NewYork": 0.113248,
            "Seattle": 0.100817,
            "SanFrancisco": 0.118141,
            "Chicago": 0.111262,
        }

        # Panorama image to perspective
        self.warper = PanoramaWarper(
            height=self.input_image_shape[0],
            width=self.input_image_shape[0],
            fov_x_degrees=self.cfg.fov_x,
        )

    def _get_terrain_map(self, pano_path: Path, heading: float, shifts) -> Optional[np.ndarray]:
        """Get the terrain map for a given panorama path."""
        city, _, name = pano_path.parts[-3:]
        lat, lon = name.split(",")[-3:-1]
        lat = float(lat)
        lon = float(lon)

        if self.cfg.maps_source == "zenith":
            shifts = None

        terrain_map_path = (
            self.root / "zenith_data" / city / "terrain_512m_1ppm" / f"terrain,{lat},{lon},.npy"
        )
        meta_data = {}
        if terrain_map_path.exists():
            terrain_map = np.load(terrain_map_path).astype(np.float32)
            terrain_map = np.rot90(terrain_map, k=1)
            terrain_map = np.ascontiguousarray(terrain_map)

            ## Set invalid to 0
            valid_terrain = np.isfinite(terrain_map)
            terrain_map[~valid_terrain] = 0

            if shifts is not None:
                x, y = (
                    -shifts[0],
                    shifts[1],
                )  # : this is some voodoo how the shifts are saved in VIGOR
            else:
                x, y = 0.0, 0.0

            gt_shift_u_pixels = x
            gt_shift_v_pixels = y

            if self.cfg.align_heading:
                if self.cfg.align_to_direction == "north":
                    first_frame_heading = -(math.pi / 2 - heading)
                else:
                    first_frame_heading = heading

                # align satellite heading to camera heading
                if self.cfg.align_heading:
                    terrain_map = terrain_map[..., np.newaxis]
                    terrain_map = self.align_satellite(
                        torch.from_numpy(terrain_map).permute(2, 0, 1),
                        shift_u=gt_shift_u_pixels,
                        shift_v=gt_shift_v_pixels,
                        heading=first_frame_heading,
                    )
                    terrain_map = terrain_map.permute(1, 2, 0).numpy()[..., 0]

            # resize logic to input image shape
            scene_size = self.cfg.map_extent_meters
            terrain_map = f.center_crop(Image.fromarray(terrain_map), scene_size)
            terrain_map = np.array(terrain_map)
            terrain_map = cv2.resize(
                terrain_map,
                (self.cfg.input_image_shape[0], self.cfg.input_image_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

            ppm = 1 * (self.cfg.input_image_shape[0] / scene_size)
            meta_data["terrain_pixels_per_meter"] = torch.tensor(ppm)
            meta_data["scene_xy_size"] = torch.tensor(scene_size)

            ### Terrain Height Normalization
            # We normalize terrain heights around query point.
            # Set query point to height 1.0.
            terrain_map = terrain_map.astype(np.float32)
            h, w = terrain_map.shape[:2]

            query_height = terrain_map[h // 2, w // 2]
            if query_height == 0.0:
                # If center is 0.0, search a window for the minimum *positive* height
                search_radius = 5

                h_start = max(0, h // 2 - search_radius)
                h_end = min(h, h // 2 + search_radius)
                w_start = max(0, w // 2 - search_radius)
                w_end = min(w, w // 2 + search_radius)

                window = terrain_map[h_start:h_end, w_start:w_end]
                positive_heights = window[window > 0]

                if positive_heights.size > 0:
                    query_height = np.min(positive_heights)

            if query_height == 0.0:
                # this means we have no valid terrain height in the vicinity, lets skip it.
                if not self.debug_mode:
                    return None, None

            query_mask = (terrain_map < query_height) & (terrain_map > 0)
            terrain_map[query_mask] = query_height

            if np.any(query_mask):
                terrain_map = terrain_map - query_height + 1.0
            terrain_map[terrain_map < 0] = 0.0

            if np.count_nonzero(terrain_map > 0) < terrain_map.size * 0.5:
                # too little valid terrain
                if not self.debug_mode:
                    return None, None

            return self.to_tensor(terrain_map).permute(1, 2, 0).float(), meta_data

        return None, None

    def _get_satellite(
        self, satellite_path, heading: float = None, shifts: Optional[np.ndarray] = None
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        """OSM not implemented for vigor dataset."""

        satellite = None
        metadata = None
        if self.cfg.maps_source == "original":
            satellite_path = satellite_path
        else:
            city, _, name = satellite_path.parts[-3:]
            name = Path(name).with_suffix(".png")
            # try microsoft, then google, then default to arcgis
            if (self.root / "zenith_data" / city / "microsoft_256m_2ppm" / name).exists():
                satellite_path = self.root / "zenith_data" / city / "microsoft_256m_2ppm" / name
            elif (self.root / "zenith_data" / city / "google_256m_2ppm" / name).exists():
                satellite_path = self.root / "zenith_data" / city / "google_256m_2ppm" / name
            else:
                satellite_path = self.root / "zenith_data" / city / "arcgis_256m_2ppm" / name
            shifts = None

        if (satellite_path).exists():
            satellite = Image.open(satellite_path).convert("RGB")

            if shifts is not None:
                x, y = (
                    -shifts[0],
                    shifts[1],
                )  # : this is some voodoo how the shifts are saved in VIGOR
            else:
                x, y = 0.0, 0.0

            gt_shift_u_pixels = x
            gt_shift_v_pixels = y

            if self.cfg.align_heading:
                if self.cfg.align_to_direction == "north":
                    theta = math.pi / 2
                    first_frame_heading = -(math.pi / 2 - heading)
                else:
                    first_frame_heading = heading
                    theta = 0.0
            else:
                theta = heading

            # align satellite heading to camera heading
            if self.cfg.align_heading:
                satellite = self.align_satellite(
                    satellite,
                    shift_u=gt_shift_u_pixels,
                    shift_v=gt_shift_v_pixels,
                    heading=first_frame_heading,
                )

                gt_shift_u_pixels = 0
                gt_shift_v_pixels = 0

                # satellite.save("scratch/sat_map_aligned.png")

                # orig_u = gt_shift_u_pixels
                # orig_v = gt_shift_v_pixels

                # gt_shift_u_pixels = orig_u * np.cos(-heading) + orig_v * np.sin(-heading)
                # gt_shift_v_pixels = -orig_u * np.sin(-heading) + orig_v * np.cos(-heading)

            delta_theta = 0.0
            if self.stage == "train" and self.cfg.augment_satellite:
                # GT shifts for augmentation
                delta_x = np.random.uniform(-1, 1)
                delta_y = np.random.uniform(-1, 1)
                delta_x = delta_x * self.max_shift_pixels_u  # u to the right
                delta_y = delta_y * self.max_shift_pixels_v  # v up
                delta_theta = np.random.uniform(-1, 1) * self.rotation_range  # radians

                theta += delta_theta
                satellite = self.augment_satellite(
                    satellite,
                    shift_u=delta_x,
                    shift_v=delta_y,
                    theta=delta_theta,
                )
                # change of coordinates due to rotation
                orig_u = gt_shift_u_pixels - delta_x
                orig_v = gt_shift_v_pixels - delta_y

                gt_shift_u_pixels = orig_u * np.cos(delta_theta) + orig_v * np.sin(delta_theta)
                gt_shift_v_pixels = -orig_u * np.sin(delta_theta) + orig_v * np.cos(delta_theta)

            # center crop final satellite resolution
            if self.cfg.maps_source == "zenith":
                ppm = 2
                size = ppm * self.cfg.map_extent_meters
                satellite = f.center_crop(satellite, size)
                ppm = ppm * self.cfg.input_image_shape[0] / size
                resize_factor = (
                    np.array(satellite).shape[0] / self.cfg.input_image_shape[0]
                )  # 518 / 224
                satellite = f.resize(
                    satellite, (self.cfg.input_image_shape[0], self.cfg.input_image_shape[0])
                )
                ppm = ppm / resize_factor
                gt_shift_u_pixels /= resize_factor
                gt_shift_v_pixels /= resize_factor
            else:
                satellite = f.center_crop(satellite, self.cfg.input_image_shape[0])

            satellite = np.array(satellite)[..., :3]
            satellite = self.to_tensor(satellite)

            # gt shifts are from middle of image
            uv = torch.tensor(
                [
                    self.cfg.input_image_shape[0] // 2 + gt_shift_u_pixels - 1,
                    self.cfg.input_image_shape[0] // 2 + gt_shift_v_pixels - 1,
                ]
            )
            metadata = {
                "uv": uv,
                "theta": torch.tensor(theta),
                "delta_theta": torch.tensor(delta_theta),
            }
            if self.cfg.maps_source == "zenith":
                metadata["ppm"] = torch.tensor(ppm)
        return satellite, metadata

    def _build_samples(self):
        """Builds the list of sample keys for the dataset."""
        self.samples = list(zip(self.pano_paths, self.sat_paths, self.shifts))

    def _load_depth(self, depth_path: Path, yaw: float, pitch: float) -> np.ndarray:
        depthmap = np.load(depth_path)  # meters
        depthmap = depthmap.astype(np.float32)  # depths can be saved in fp16

        # spherical depthmaps can have negative depth
        depthmap = np.where(depthmap < 0.0, -depthmap, depthmap)
        if depthmap.ndim == 2:
            depthmap = depthmap[..., np.newaxis]  # Add channel dimension if missing
        depthmap = self.warper.warp(depthmap, yaw, pitch)
        # depthmap[depthmap < 1] = 0
        return depthmap

    def _load_mask(self, mask_path: Path, yaw: float, pitch: float) -> Optional[np.ndarray]:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = np.array(mask, dtype=np.uint8)
        if mask.ndim == 2:
            mask = mask[..., np.newaxis]  # Add channel dimension if missing

        mask = self.warper.warp(mask, yaw, pitch)  # No yaw/pitch for mask
        mask = mask[..., 0]
        mask[mask > 1] = 1
        mask = ~mask.astype(bool)  # Invert mask to match depthmap
        mask = mask.astype(np.float32)  # Convert to float for multiplication
        return mask

    def _load_data_for_viewsampler(self, scene: str) -> Tuple[
        List[str],  # image_filenames
        List[torch.Tensor],  # camera2worlds
        List[torch.Tensor],  # intrinsics
        Optional[List[str]],  # depth_filenames (optional)
    ]:
        # No view sampler for VIGOR, images are pano.
        pass

    def get_single_frame_data(self, pano: str, yaw: float, pitch: float):
        pano_img = np.array(Image.open(pano).convert("RGB"))
        pers_img = self.warper.warp(pano_img, yaw, pitch)

        pers_tensor = self.to_tensor(pers_img)

        cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
        rot_y = torch.tensor([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]], dtype=torch.float32)
        rot_x = torch.tensor([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=torch.float32)
        rotation = rot_y @ rot_x
        pose = torch.eye(4, dtype=torch.float32)
        pose[:3, :3] = rotation

        fov_x = self.cfg.fov_x
        f = self.cfg.input_image_shape[0] / (2 * math.tan(math.radians(fov_x) / 2))
        K = torch.tensor(
            [
                [f, 0, self.cfg.input_image_shape[0] / 2],
                [0, f, self.cfg.input_image_shape[0] / 2],
                [0, 0, 1],
            ],
            dtype=torch.float32,
        )

        return pers_tensor, pose, K

    def __iter__(self):
        while True:
            if self.stage != "test":
                if self.cfg.overfit_to_scene is not None:
                    scene = self.cfg.overfit_to_scene
                else:
                    if self.shuffle_train:
                        scenes = self.shuffle(self.samples)
                    else:
                        scenes = self.samples

                    scene = random.choice(
                        scenes
                    )  # : this might also need a seed besides torch.seed/np.seed
                    if self.debug_mode:
                        scene = scenes[102]
            else:
                # For test stage, we iterate over all scenes in order
                if not hasattr(self, "scene_iter"):
                    self.scene_iter = iter(self.samples)
                try:
                    scene = next(self.scene_iter)
                except StopIteration:
                    logger.info("No more samples left in the dataset.")
                    return

            # No view sampler for  VIGOR
            pano_path, sat_path, shifts = scene

            s = str(pano_path).split("/")
            city = s[-3]
            lat = s[-1].split(",")[1]
            lon = s[-1].split(",")[2]
            scene_name = city + "/" + lat + "," + lon

            num_context_views = self.view_sampler.num_context_views
            num_target_views = self.view_sampler.num_target_views

            # ViewSamplerEvaluation hardcodes num_target_views=0; honor the
            # per-scene counts from the JSON index instead so NVS eval works.
            eval_entry = None
            if hasattr(self.view_sampler, "index"):
                pano_id = pano_path.name.split(",")[0]
                eval_entry = self.view_sampler.index.get(pano_id)
                if eval_entry is not None:
                    num_context_views = len(eval_entry.context)
                    num_target_views = len(eval_entry.target)

            out_images = []
            out_extrinsics = []
            out_intrinsics = []

            if eval_entry is not None:
                # Deterministic sampling for evaluation: yaws are uniformly
                # spaced over the rotation range using the JSON entry's
                # indices as positional slots. Pitch is fixed at 0.
                eval_context = list(eval_entry.context)
                eval_target = list(eval_entry.target)
                total_slots = max(eval_context + eval_target) + 1
                yaw_table = np.linspace(
                    0,
                    self.cfg.panorama_rotation_range - 1,
                    total_slots,
                    endpoint=False,
                )
                context_yaw = yaw_table[eval_context].astype(np.float64)
                target_yaw = (
                    yaw_table[eval_target].astype(np.float64) if eval_target else np.array([])
                )
                # First context view must be yaw=0 to align with the
                # north-aligned satellite image (matches train-mode behavior
                # where index 0 is always part of context).
                context_yaw[0] = 0.0
                yaw = np.concatenate([context_yaw, target_yaw], axis=0)
                pitch = np.zeros_like(yaw)
                context_indices = np.arange(num_context_views)
                target_indices = np.arange(num_context_views, num_context_views + num_target_views)
            else:
                if num_context_views == 1:
                    yaw = [0]
                    pitch = [0]
                else:
                    if self.cfg.pano_sampling_strategy == "random":
                        yaw = [
                            np.random.uniform(0, self.cfg.panorama_rotation_range - 1)
                            for _ in range(num_context_views + num_target_views)
                        ]
                    elif self.cfg.pano_sampling_strategy == "uniform":
                        yaw = np.linspace(
                            0,
                            self.cfg.panorama_rotation_range - 1,
                            num_context_views + num_target_views,
                            endpoint=False,
                        )
                    pitch = [
                        np.random.uniform(-self.cfg.pitch_max_degrees, self.cfg.pitch_max_degrees)
                        for _ in range(num_context_views + num_target_views)
                    ]

                yaw = np.array(yaw)
                pitch = np.array(pitch)

                # determine context and target indices
                total_views = num_context_views + num_target_views
                all_indices = np.arange(total_views)

                if num_context_views == 1:
                    # If only 1 context view, it MUST be index 0
                    context_indices = np.array([0])
                else:
                    # Always sample index 0 in context views
                    fixed_context_index = np.array([0])
                    other_available_indices = np.arange(1, total_views)
                    num_remaining_to_sample = num_context_views - 1

                    sampled_indices = np.random.choice(
                        other_available_indices, size=num_remaining_to_sample, replace=False
                    )
                    context_indices = np.concatenate([fixed_context_index, sampled_indices])

                target_indices = [i for i in all_indices if i not in context_indices]

                context_yaw = yaw[context_indices]
                context_pitch = pitch[context_indices]

                if num_target_views == 0:
                    target_yaw = np.array([])
                    target_pitch = np.array([])
                else:
                    target_yaw = yaw[target_indices]
                    target_pitch = pitch[target_indices]

                # reorder to have context first, then target
                yaw = np.concatenate([context_yaw, target_yaw], axis=0)
                pitch = np.concatenate([context_pitch, target_pitch], axis=0)
                context_indices = np.arange(num_context_views)
                target_indices = np.arange(num_context_views, num_context_views + num_target_views)

            for i, (y, p) in enumerate(zip(yaw, pitch)):
                img, extrinsics, K = self.get_single_frame_data(pano_path, -y, p)

                if self.cfg.return_raw_pano:
                    if i == 0:
                        raw_pano_img = np.array(Image.open(pano_path).convert("RGB"))
                        raw_pano_img = self.to_tensor(raw_pano_img)
                    else:
                        pass

                out_images.append(img)
                out_extrinsics.append(extrinsics)
                out_intrinsics.append(K)

            out_images = torch.stack(out_images, dim=0)
            out_extrinsics = torch.stack(out_extrinsics, dim=0)
            out_intrinsics = torch.stack(out_intrinsics, dim=0)

            out_satellites = []
            out_uv = []
            out_theta = []
            if self.cfg.use_gps:
                if self.cfg.single_satellite_per_scene:
                    first_img_heading = (90 - yaw[0]) * np.pi / 180
                    if self.cfg.maps_source == "original":
                        sat, meta = self._get_satellite(
                            sat_path, shifts=shifts, heading=first_img_heading
                        )
                    else:
                        sat, meta = self._get_satellite(
                            pano_path, shifts=shifts, heading=first_img_heading
                        )
                    if sat is None:
                        logger.info("Did not find satellite image for %s, skipping", str(pano_path))
                        continue
                    if self.cfg.use_terrain:
                        terrain_map, terrain_meta = self._get_terrain_map(
                            pano_path, heading=first_img_heading, shifts=shifts
                        )
                        if terrain_map is None:
                            logger.info("Skipping terrain map for %s, skipping", str(pano_path))
                            continue

                    out_theta.append(meta["theta"])
                    out_uv.append(meta["uv"])
                    for other_imgs in range(1, num_context_views):
                        other_yaw = (90 - yaw[other_imgs]) * np.pi / 180
                        other_yaw = other_yaw - first_img_heading + out_theta[0]
                        out_theta.append(other_yaw)
                        out_uv.append(meta["uv"])

                    if num_context_views == 1:
                        out_uv = out_uv[0].unsqueeze(0)
                        out_theta = out_theta[0].unsqueeze(0).unsqueeze(0)
                        out_satellites = sat.unsqueeze(0)
                    else:
                        out_uv = torch.stack(out_uv, dim=0)
                        out_theta = torch.stack(out_theta, dim=0)
                        out_satellites = sat.unsqueeze(0)
                else:
                    raise NotImplementedError("Only single_satellite_per_scene is supported now.")

            if self.cfg.load_depth:
                out_depth_maps = []
                out_masks = []
                for y, p in zip(yaw, pitch):
                    depth_path = (
                        Path(self.cfg.root)
                        / "depth_unik3d"
                        / "depth_maps"
                        / city
                        / Path(pano_path.name).with_suffix(".npy")
                    )
                    mask_path = (
                        Path(self.cfg.root)
                        / "sky_masks"
                        / city
                        / Path(pano_path.name).with_suffix(".jpg")
                    )

                    if depth_path.exists() and mask_path.exists():
                        depthmap = self._load_depth(depth_path, -y, p)
                        mask = self._load_mask(mask_path, -y, p)

                        depthmap = depthmap * mask[..., np.newaxis]  # Apply mask to depthmap
                        depthmap, _ = self.resize_and_rectangular_crop(
                            depthmap, None, self.input_image_shape[0]
                        )
                        depthmap = self.to_tensor(depthmap).float()
                        out_depth_maps.append(depthmap)

                        mask, _ = self.resize_and_rectangular_crop(
                            mask, None, self.input_image_shape[0]
                        )
                        mask = self.to_tensor(mask).float()
                        out_masks.append(mask)
                    else:
                        depthmap = torch.zeros(
                            (1, self.input_image_shape[0], self.input_image_shape[0]),
                            dtype=torch.float32,
                        )
                        out_depth_maps.append(depthmap)

                        out_masks.append(
                            torch.ones(
                                (1, self.input_image_shape[0], self.input_image_shape[0]),
                                dtype=torch.float32,
                            )
                        )

                out_depth_maps = torch.stack(out_depth_maps, dim=0)
                out_depth_maps = out_depth_maps.permute(0, 2, 3, 1)  # Move to (B, H, W, 1)

                out_masks = torch.stack(out_masks, dim=0)
                out_masks = out_masks.permute(0, 2, 3, 1)

            if self.cfg.relative_pose:
                out_extrinsics = self._relative_pose(out_extrinsics)

            # VGGT style scene normalization
            scale = 1
            if self.cfg.load_depth:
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
                    "extrinsics_b44": out_extrinsics[context_indices],
                    "intrinsics_b33": out_intrinsics[context_indices],
                    "image_b3hw": out_images[context_indices],
                    "index": context_indices,
                    "fname": [pano_path.stem for _ in range(num_context_views)],
                },
                "target": {
                    "extrinsics_b44": (
                        out_extrinsics[target_indices] if num_target_views > 0 else torch.empty(0)
                    ),
                    "intrinsics_b33": (
                        out_intrinsics[target_indices] if num_target_views > 0 else torch.empty(0)
                    ),
                    "image_b3hw": (
                        out_images[target_indices] if num_target_views > 0 else torch.empty(0)
                    ),
                    "index": (
                        torch.empty(0, dtype=torch.int64)
                        if num_target_views == 0
                        else target_indices
                    ),
                },
                "scene": scene_name,
                "scale": scale,
                "dataset": "vigor",
            }

            if self.cfg.use_gps:
                example["meta"] = {
                    "sat": out_satellites,
                    "context_uv": out_uv,
                    "context_r": out_theta,
                    "pixels_per_meter": (
                        1 / self.meter_per_pixel_dict[city]
                        if self.cfg.maps_source == "original"
                        else meta["ppm"]
                    ),
                }
                if self.cfg.use_terrain:
                    if self.cfg.single_satellite_per_scene:
                        terrain_map = terrain_map.unsqueeze(0)
                    else:
                        raise NotImplementedError(
                            "Only single_satellite_per_scene is supported now."
                        )
                    example["meta"]["terrain_map_bhw1"] = terrain_map / scale
                    example["meta"]["terrain_pixels_per_meter"] = (
                        terrain_meta["terrain_pixels_per_meter"] * scale
                    )
                    example["meta"]["height_off_ground"] = 4 / scale

            if self.cfg.load_depth:
                example["context"]["depth_bhw1"] = out_depth_maps[:num_context_views]
                example["target"]["depth_bhw1"] = (
                    out_depth_maps[num_context_views:] if num_target_views > 0 else torch.empty(0)
                )
                example["context"]["sky_mask_bhw1"] = out_masks[:num_context_views]
                example["target"]["sky_mask_bhw1"] = (
                    out_masks[num_context_views:] if num_target_views > 0 else torch.empty(0)
                )

            if self.cfg.return_raw_pano:
                example["context"]["raw_pano_image"] = raw_pano_img.unsqueeze(0)

            H, W = self.input_image_shape[0], self.input_image_shape[1]
            example["context"]["valid_mask_bhw1"] = torch.ones(
                (num_context_views, H, W, 1), dtype=torch.float32
            )
            example["target"]["valid_mask_bhw1"] = (
                torch.ones((num_target_views, H, W, 1), dtype=torch.float32)
                if num_target_views > 0
                else torch.empty(0)
            )

            yield example


if __name__ == "__main__":
    import argparse

    from torchvision.transforms.functional import to_pil_image

    from osmsplat.datasets.view_sampler.view_sampler_bounded import (
        ViewSamplerBounded,
        ViewSamplerBoundedCfg,
    )
    from osmsplat.visualization.vis_tools import cv2_draw_camera_pose

    parser = argparse.ArgumentParser()
    parser.add_argument("--maps_source", type=str, default="zenith", choices=["original", "zenith"])
    parser.add_argument(
        "--align_heading", action="store_true", help="Align the heading of the satellite image."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=os.path.join(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"), "VIGOR"),
    )
    parser.add_argument("--augment", action="store_true", help="Augment satellite view")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--views", type=int, default=6)
    parser.add_argument("--raw-pano", action="store_true")

    args = parser.parse_args()

    view_cfg = ViewSamplerBoundedCfg(
        name="bounded",
        num_context_views=args.views,
        num_target_views=0,
        min_distance_between_context_views=3,
        max_distance_between_context_views=10,
        min_distance_to_context_views=1,
        warm_up_steps=0,
        initial_min_distance_between_context_views=3,
        initial_max_distance_between_context_views=15,
    )

    viewsamper = ViewSamplerBounded(
        cfg=view_cfg,
        stage=None,
        is_overfitting=False,
        step_tracker=None,
    )

    dataset_cfg = DatasetVIGORCfg(
        root=args.root,
        view_sampler=view_cfg,
        # overfit_to_scene=(
        #    [-69.0, -103.0],
        # ),
        use_gps=True,
        load_depth=True,
        keep_metric=False,
        align_heading=bool(args.align_heading),
        augment_satellite=args.augment,
        maps_source=args.maps_source,
        vigor_train_split_mode="same",
        return_raw_pano=args.raw_pano,
    )

    dataset = DatasetVIGOR(
        cfg=dataset_cfg,
        stage="train",
        view_sampler=viewsamper,
        shuffle_train=True,
    )

    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=1,
    )

    for batch in dataloader:
        print(batch["meta"]["sat"].shape)
        print(batch["meta"]["terrain_pixels_per_meter"])
        print("SCALE :", batch["scale"])
        save_image(
            vis_depth_map(batch["meta"]["terrain_map_bhw1"][0]),
            "scratch/test_vigor_terrain_map.png",
        )
        images = batch["context"]["image_b3hw"][0]
        save_image(
            images,
            "scratch/test_vigor_perspective.png",
        )
        uv = batch["meta"]["context_uv"][0][0]
        theta = batch["meta"]["context_r"][0][0]

        satellite = batch["meta"]["sat"][0][0]

        satellite = np.array(to_pil_image(satellite))

        for view in range(batch["meta"]["context_uv"][0].shape[0]):
            uv = batch["meta"]["context_uv"][0, view]
            theta = batch["meta"]["context_r"][0, view]
            # print(theta)
            pose = (*uv.cpu().numpy(), theta.cpu().numpy())
            color = (50 * view, 50 * view, 50 * view)
            cv2_draw_camera_pose(
                satellite,
                pose,
                color=(0, 255, 0),  # color
            )
            # pose on terrain map
            terrain_map = batch["meta"]["terrain_map_bhw1"][0][0]
            img = np.array(to_pil_image(vis_depth_map(terrain_map.squeeze(-1))))
            cv2_draw_camera_pose(img, pose, color=(0, 255, 0))
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imwrite("scratch/test_vigor_terrain_pose.png", img)

        satellite = cv2.cvtColor(satellite, cv2.COLOR_RGB2BGR)
        cv2.imwrite("scratch/test_vigor_satellite_pose.png", satellite)

        if "depth_bhw1" in batch["context"]:
            depth = batch["context"]["depth_bhw1"][0]
            print(depth.min(), depth.max())
            depth_vis = vis_depth_map(depth)
            save_image(depth_vis, "scratch/test_vigor_depth.png")

            overlay = 0.7 * batch["context"]["image_b3hw"][0] + 0.3 * vis_depth_map(
                batch["context"]["depth_bhw1"][0].squeeze(0)
            )
            save_image(
                overlay,
                "scratch/test_vigor_overlay.png",
            )

        if "terrain_map_bhw1" in batch["meta"]:
            terrain_map = batch["meta"]["terrain_map_bhw1"][0]
            save_image(vis_depth_map(terrain_map), "scratch/test_vigor_terrain_map.png")
            save_image(batch["meta"]["sat"][0][0], "scratch/test_vigor_satellite.png")
            print(
                "terrain map min/max/mean:",
                terrain_map.min(),
                terrain_map.max(),
                terrain_map.mean(),
            )
            from osmsplat.utils.three_d_geometry import (
                height_map_to_gaussians,
                render_height_map_gaussians_to_pose,
            )

            c2ws = batch["context"]["extrinsics_b44"][0]
            Ks = batch["context"]["intrinsics_b33"][0]

            # Gaussians
            gaussians = height_map_to_gaussians(
                terrain_map,
                sat_image=batch["meta"]["sat"][0][0],
                pixels_per_meter=batch["meta"]["terrain_pixels_per_meter"][0].item(),
            )
            gaussians.save_ply("scratch/test_vigor_terrain_gaussians.ply")

            renders = render_height_map_gaussians_to_pose(
                gaussians,
                c2ws,
                Ks,
                img_size=518,
                height_off_ground=batch["meta"]["height_off_ground"][0].item(),
            )
            save_image(renders.color[0], "scratch/test_vigor_terrain_gaussians_renders.png")

            overlay = (
                0.5 * batch["context"]["image_b3hw"][0] + 0.5 * renders.color[0].detach().cpu()
            )
            save_image(overlay, "scratch/test_vigor_terrain_gaussians_overlay.png")

            ## Points
            # points, colors = height_map_to_points(
            #     terrain_map,
            #     sat_image=batch["meta"]["sat"][0][0],
            # )
            # (
            #     pano_depth,
            #     pano_color,
            # ) = render_panorama_from_points(points=points, pano_shape=[1024, 2048], colors=colors)

            # save_image(vis_depth_map(pano_depth), "scratch/test_vigor_pano_points_render.png")

            # print(
            #     pano_depth.shape,
            #     vis_depth_map(pano_depth).shape,
            # )
            # # overlay = 0.5 * pano_depth + 0.5 *
            # save_image(overlay, "test_vigor_pano_depth_overlay.png")

            if args.raw_pano:
                raw_pano = batch["context"]["raw_pano_image"][0]
                save_image(raw_pano, "scratch/test_vigor_raw_pano.png")

                # overlay = 0.5 * raw_pano + 0.5 * vis_depth_map(pano_voxel_render.squeeze(-1))
                # save_image(overlay, "scratch/test_vigor_raw_pano_voxel_overlay.png")

        import time

        quit()
        time.sleep(2)
