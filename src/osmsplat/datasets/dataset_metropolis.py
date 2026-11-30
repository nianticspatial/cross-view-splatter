import logging
import math
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from os import path
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import cv2
import kornia
import numpy as np
import torch
import torchvision.transforms.functional as f
from PIL import Image
from pyquaternion import Quaternion
from scipy.interpolate import griddata
from scipy.stats import binned_statistic_2d
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_pil_image

from osmsplat.datasets.base_iterable_dataset import BaseDatasetCfg, BaseIterableDataset
from osmsplat.datasets.view_sampler import ViewSampler
from osmsplat.misc.cam_utils import camera_normalization
from osmsplat.misc.image_io import save_image, vis_depth_map
from osmsplat.visualization.vis_tools import cv2_draw_camera_pose

try:
    from metropolis import Metropolis
    from metropolis.utils.data_classes import LidarPointCloud
    from metropolis.utils.geo import TopocentricConverter
    from metropolis.utils.geometry_utils import (
        transform_matrix,
    )
except ImportError:
    raise ImportError(
        'The Metropolis SDK is missing: pip install -e ".[metropolis]" (plus GDAL via conda)'
    )

try:
    # GDAL needs to find the PROJ database; point it at pyproj's data dir if not configured.
    if "PROJ_DATA" not in os.environ and "PROJ_LIB" not in os.environ:
        import pyproj

        os.environ["PROJ_DATA"] = pyproj.datadir.get_data_dir()
    from osgeo import gdal, osr

    gdal.DontUseExceptions()
except ImportError:
    raise ImportError(
        "Please install GDAL (conda install -c conda-forge gdal) for the Metropolis loader"
    )

logger = logging.getLogger("osmsplat.datasets.metropolis")
logger.setLevel(logging.INFO)


@dataclass
class DatasetMetropolisCfg(BaseDatasetCfg):
    name: str = "metropolis"
    use_gps: bool = True
    relative_pose: bool = True
    align_heading: bool = True  # TODO
    align_to_direction: Literal["north", "east"] = (
        "north"  # this sets so that first image is pointing up in the satellite image
    )
    augment_satellite: bool = False  # TODO
    single_satellite_per_scene: bool = True
    load_depth: bool = True
    use_terrain: bool = True
    keep_metric: bool = False
    map_extent_meters: int = 224
    use_normals: bool = True


class DatasetMetropolis(BaseIterableDataset):
    cfg: DatasetMetropolisCfg
    view_sampler: ViewSampler

    def __init__(
        self,
        cfg: DatasetMetropolisCfg,
        stage: str,
        view_sampler: ViewSampler = None,
        shuffle_train: bool = False,
    ):
        self.cfg = cfg
        self.root = Path(cfg.root)
        self.stage = stage

        # Note, metropolis dataset has no satellite lidars for test views, so we use the val set for test
        self.metropolis = Metropolis(
            self.stage if self.stage in ["val", "train"] else "val", self.root
        )

        self.converter = TopocentricConverter(
            self.metropolis.geo["reference"]["lat"],
            self.metropolis.geo["reference"]["lon"],
            self.metropolis.geo["reference"]["alt"],
        )

        # half size of the satellite map in meters
        self.map_half_extent_meters = self.cfg.map_extent_meters // 2

        super().__init__(cfg, stage, view_sampler, shuffle_train)
        print(
            f"Initialized MetropolisDataset for split '{stage}' with {len(self.samples)} sequences."
        )

    def _load_depth(self, depth_path: Path) -> np.ndarray:
        if depth_path.exists():
            depthmap = Image.open(depth_path, "r")
            depthmap = np.array(depthmap, dtype=np.float32) / 256.0
            depthmap[depthmap < 0] = 0
            depthmap[~np.isfinite(depthmap)] = 0  # invalid
        else:
            depthmap = np.zeros(self.cfg.input_image_shape)
            depthmap = depthmap.astype(np.float32)
        return depthmap

    def _build_samples(self):
        """ """
        self.scene_to_samples = defaultdict(list)
        for scene in self.metropolis.scene:
            scene_token = scene["token"]
            current_sample_token = scene["first_sample_token"]
            while current_sample_token:
                sample = self.metropolis.get("sample", current_sample_token)
                if "CAM_FRONT" in sample["data"]:
                    self.scene_to_samples[scene_token].append(sample)
                current_sample_token = sample["next_sample"]
        print("num scenes with valid samples", len(self.scene_to_samples.keys()))

        self.samples = list(self.scene_to_samples.keys())

    @lru_cache(maxsize=10000)
    def _load_data_for_viewsampler(self, scene, channel: str, depth_channel: str) -> Tuple[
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

        scene_samples = self.scene_to_samples[scene]

        image_filenames = []
        depth_filenames = []
        camera2worlds = []
        Ks = []

        for sample in scene_samples:
            sample = self.metropolis.get("sample", sample["token"])

            sample_data_token = sample["data"][channel]

            sd_record = self.metropolis.get("sample_data", sample_data_token)

            image_path = self.metropolis.get_sample_data_path(sample["data"][channel])
            depth_path = self.metropolis.get_sample_data_path(sample["data"][depth_channel])

            image_filenames.append(image_path)
            depth_filenames.append(depth_path)

            cs_record = self.metropolis.get(
                "calibrated_sensor", sd_record["calibrated_sensor_token"]
            )

            original_intrinsics = np.array(cs_record["camera_intrinsic"])
            Ks.append(torch.from_numpy(original_intrinsics).float())

            ep_record = self.metropolis.get("ego_pose", sd_record["ego_pose_token"])

            ego_to_world = Quaternion(ep_record["rotation"]).transformation_matrix
            ego_to_world[:3, 3] = ep_record["translation"]
            cam_to_ego = Quaternion(cs_record["rotation"]).transformation_matrix
            cam_to_ego[:3, 3] = cs_record["translation"]
            pose = torch.from_numpy(ego_to_world @ cam_to_ego).float()
            camera2worlds.append(pose)

        return image_filenames, camera2worlds, Ks, depth_filenames

    def get_utm_epsg_code(self, lon, lat):
        """Calculates the UTM zone EPSG code for a given lon/lat."""
        zone_number = int((lon + 180) / 6) + 1
        # Determine if it's Northern or Southern hemisphere
        if lat >= 0:
            epsg_code = 32600 + zone_number
        else:
            epsg_code = 32700 + zone_number
        return f"EPSG:{epsg_code}"

    def _load_mask(self, mask_path: str) -> np.ndarray:
        """Loads sky masks"""
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = np.array(mask, dtype=np.uint8)
        if mask.ndim == 2:
            mask = mask[..., np.newaxis]  # Add channel dimension if missing

        mask[mask > 1] = 1
        mask = ~mask.astype(bool)  # Invert mask to match depthmap
        mask = mask.astype(np.float32)  # Convert to float for multiplication
        return mask

    def _get_satellite(self, scene: str, indices: torch.Tensor, extrinsics: torch.Tensor):
        """Fetch satellite images and height maps for the given scene and indices."""
        scene_samples = self.scene_to_samples[scene]

        # filter indices
        scene_samples = [scene_samples[i] for i in indices]
        extrinsics = [extrinsics[i] for i in indices]

        output_pixels = self.cfg.input_image_shape[0]

        real_world_width_meters = 2 * self.map_half_extent_meters
        pixels_per_meter = output_pixels / real_world_width_meters

        margin = 200
        output_pixels = output_pixels + margin  # margin for any satellite augmentations

        meta = {
            "pixels_per_meter": pixels_per_meter,
        }

        satellite_images = []
        terrain_maps = []

        source_aerial_path = path.join(
            self.metropolis.dataroot, self.metropolis.geo["aerial"]["filename"]
        )
        gdal_dataset = gdal.Open(source_aerial_path, gdal.GA_ReadOnly)
        if gdal_dataset is None:
            raise FileNotFoundError(f"Could not open GDAL dataset at: {source_aerial_path}")

        # Determine the UTM zone and create transformation objects once using the first sample
        first_sample_rec = self.metropolis.get("sample", scene_samples[0]["token"])
        ref_sd_record = self.metropolis.get("sample_data", first_sample_rec["data"]["MVS"])
        pose_record = self.metropolis.get("ego_pose", ref_sd_record["ego_pose_token"])

        center_lat, center_lon, _ = self.converter.to_lla(
            pose_record["translation"][0],
            pose_record["translation"][1],
            pose_record["translation"][2],
        )

        utm_epsg_code = self.get_utm_epsg_code(center_lon, center_lat)
        source_srs = osr.SpatialReference()
        source_srs.ImportFromEPSG(4326)  # WGS84
        dest_srs = osr.SpatialReference()
        dest_srs.ImportFromEPSG(int(utm_epsg_code.split(":")[1]))  # UTM
        source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        dest_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        transform = osr.CoordinateTransformation(source_srs, dest_srs)

        first_sample_utm_center = transform.TransformPoint(float(center_lon), float(center_lat))[:2]
        image_center_uv = (
            self.cfg.input_image_shape[0] / 2,
            self.cfg.input_image_shape[1] / 2,
        )

        uv_locations = []  # relative locations to first sample
        headings_rad = []  # rotations

        for idx, sample_info in enumerate(scene_samples):
            sample = self.metropolis.get("sample", sample_info["token"])
            sd_record = self.metropolis.get("sample_data", sample["data"]["LIDAR_AERIAL"])

            if "-lidar-aerial" == sd_record["previous_sample_data"]:
                # there is a bug in metropolis_sdk
                sd_record["previous_sample_data"] = ""

            # Load and transform pointcloud to world coordinates
            sample_rec = self.metropolis.get("sample", sd_record["sample_token"])

            ref_sd_record = self.metropolis.get("sample_data", sample_rec["data"]["MVS"])
            cs_record = self.metropolis.get(
                "calibrated_sensor", ref_sd_record["calibrated_sensor_token"]
            )
            pose_record = self.metropolis.get("ego_pose", ref_sd_record["ego_pose_token"])

            # Get uv/heading
            center_lat, center_lon, _ = self.converter.to_lla(
                pose_record["translation"][0],
                pose_record["translation"][1],
                pose_record["translation"][2],
            )
            center_lat = float(center_lat)
            center_lon = float(center_lon)
            center_x_utm, center_y_utm, _ = transform.TransformPoint(center_lon, center_lat)

            delta_x_meters = center_x_utm - first_sample_utm_center[0]
            delta_y_meters = center_y_utm - first_sample_utm_center[1]
            delta_u_pixels = delta_x_meters * pixels_per_meter
            delta_v_pixels = delta_y_meters * pixels_per_meter
            u_coord = image_center_uv[0] + delta_u_pixels
            v_coord = image_center_uv[1] - delta_v_pixels
            uv_locations.append(torch.tensor([u_coord, v_coord]))

            # Heading
            rotation_matrix = extrinsics[idx][:3, :3].numpy()
            forward_vector = np.array([1, 0, 0])
            heading_vector_world = rotation_matrix @ forward_vector
            yaw_radians = math.pi / 2 + np.arctan2(heading_vector_world[1], heading_vector_world[0])
            headings_rad.append(yaw_radians)

            if self.cfg.single_satellite_per_scene:
                # skip other frames processing
                if idx > 0:
                    continue

            sens_to_ego = transform_matrix(
                rotation=Quaternion(cs_record["rotation"]),
                translation=np.array(cs_record["translation"]),
            )
            ego_to_world = transform_matrix(
                rotation=Quaternion(pose_record["rotation"]),
                translation=np.array(pose_record["translation"]),
            )
            sens_to_world = np.dot(ego_to_world, sens_to_ego)

            # Aerial point cloud in satellite frame
            pc, _ = LidarPointCloud.from_file_multisweep(
                self.metropolis, sample_rec, sd_record["channel"], "MVS", nsweeps=1
            )
            pc.transform(sens_to_world)

            # Define geographic bounds and create a shared GDAL crop object
            min_x_utm = center_x_utm - (self.map_half_extent_meters + margin / 2 / pixels_per_meter)
            min_y_utm = center_y_utm - (self.map_half_extent_meters + margin / 2 / pixels_per_meter)
            max_x_utm = center_x_utm + (self.map_half_extent_meters + margin / 2 / pixels_per_meter)
            max_y_utm = center_y_utm + (self.map_half_extent_meters + margin / 2 / pixels_per_meter)
            utm_bounds = (min_x_utm, min_y_utm, max_x_utm, max_y_utm)

            crop = gdal.Warp(
                "",  # In-memory VRT
                gdal_dataset,
                dstSRS=utm_epsg_code,
                format="VRT",
                outputBounds=utm_bounds,
                width=output_pixels,
                height=output_pixels,
                resampleAlg="cubic",
            )

            # Height Map Processing
            # Project point cloud into the pixel coordinates of the GDAL crop
            y_p_lla, x_p_lla, _ = self.converter.to_lla(
                pc.points[0, :], pc.points[1, :], pc.points[2, :]
            )
            lla_points = np.vstack((x_p_lla, y_p_lla, np.zeros_like(x_p_lla))).T
            lla_points = lla_points.astype(np.float64)
            utm_points = np.array(transform.TransformPoints(lla_points))
            x_p_utm = utm_points[:, 0]
            y_p_utm = utm_points[:, 1]

            gt = crop.GetGeoTransform()
            R = np.array([[gt[1], gt[2]], [gt[4], gt[5]]])
            t = np.array([[gt[0]], [gt[3]]])
            pixel_points = np.linalg.solve(R, np.vstack([x_p_utm, y_p_utm]) - t)
            z_points = pc.points[2, :]

            # Create height map from projected points
            height_map, _, _, _ = binned_statistic_2d(
                x=pixel_points[0, :],
                y=pixel_points[1, :],
                values=z_points,
                statistic="max",
                bins=[output_pixels, output_pixels],
                range=[[0, output_pixels], [0, output_pixels]],
            )
            height_map = height_map.T

            # set invalid pixels using nearest neighbor interpolation
            valid_mask = ~np.isnan(height_map)
            valid_points = np.argwhere(valid_mask)
            valid_values = height_map[valid_mask]

            h, w = height_map.shape
            grid_y, grid_x = np.mgrid[0:h, 0:w]

            height_map = griddata(
                points=valid_points, values=valid_values, xi=(grid_y, grid_x), method="nearest"
            )
            # height_map = np.nan_to_num(height_map, nan=0.0)

            # Normalize height map
            h, w = height_map.shape[:2]
            query_height = height_map[h // 2, w // 2]
            if query_height == 0:
                search_radius = 10
                query_height = np.min(
                    height_map[
                        h // 2 - search_radius : h // 2 + search_radius,
                        w // 2 - search_radius : w // 2 + search_radius,
                    ][
                        height_map[
                            h // 2 - search_radius : h // 2 + search_radius,
                            w // 2 - search_radius : w // 2 + search_radius,
                        ]
                        > 0
                    ]
                )
            query_mask = (height_map < query_height) & (height_map > 0)
            height_map[query_mask] = query_height
            if np.any(query_mask):
                height_map = height_map - query_height + 1.0
            height_map[height_map < 0] = 0

            terrain_maps.append(self.to_tensor(height_map).permute(1, 2, 0).float())

            # Satellite Image Processing
            img_array = np.stack(
                [crop.GetRasterBand(i + 1).ReadAsArray() for i in range(3)], axis=-1
            )
            img = Image.fromarray(img_array)
            satellite_images.append(self.to_tensor(img).float())

        meta["scene_xy_size"] = real_world_width_meters
        meta["terrain_pixels_per_meter"] = pixels_per_meter

        satellite_images = torch.stack(satellite_images, dim=0)
        terrain_maps = torch.stack(terrain_maps, dim=0)
        uv_locations = torch.stack(uv_locations, dim=0)
        headings_rad = torch.tensor(headings_rad, dtype=torch.float32)

        # alignment logic
        if self.cfg.align_heading:
            # Align the headings
            first_frame_heading = headings_rad[0]
            first_frame_sat = to_pil_image(satellite_images[0])
            # align heading to north or east
            if self.cfg.align_to_direction == "north":
                new_first_frame_heading = torch.tensor(math.pi / 2, dtype=torch.float32)
                first_frame_heading = -(math.pi / 2 - first_frame_heading)
            elif self.cfg.align_to_direction == "east":
                new_first_frame_heading = torch.tensor(0.0, dtype=torch.float32)
            first_frame_sat = self.align_satellite(
                sat_map=first_frame_sat,
                heading=first_frame_heading,
                shift_u=0,
                shift_v=0,
            )
            # first_frame_sat.save("scratch/test_metropolis_align_sat.png")
            satellite_images = (
                self.to_tensor(first_frame_sat).unsqueeze(0).repeat(len(satellite_images), 1, 1, 1)
            )

            # align also terrain map
            first_frame_terrain = terrain_maps[0].permute(2, 0, 1)
            first_frame_terrain = self.align_satellite(
                sat_map=first_frame_terrain,
                heading=first_frame_heading,
                shift_u=0,
                shift_v=0,
            )
            first_frame_terrain = first_frame_terrain.permute(1, 2, 0)
            terrain_maps = first_frame_terrain.unsqueeze(0).repeat(len(terrain_maps), 1, 1, 1)

            # update headings accordingly
            new_uv_locations = []
            new_headings = []
            for i in range(len(headings_rad)):
                if i == 0:
                    new_uv_locations.append(uv_locations[i])
                    new_headings.append(new_first_frame_heading)
                else:
                    relative_heading = headings_rad[i] - first_frame_heading
                    new_headings.append(relative_heading)

                    # rotate uv around first frame uv
                    relative_uv = uv_locations[i] - uv_locations[0]
                    orig_u = relative_uv[0]
                    orig_v = relative_uv[1]

                    gt_shift_u_pixels = orig_u * np.cos(-first_frame_heading) + orig_v * np.sin(
                        -first_frame_heading
                    )
                    gt_shift_v_pixels = -orig_u * np.sin(-first_frame_heading) + orig_v * np.cos(
                        -first_frame_heading
                    )

                    new_u = gt_shift_u_pixels + uv_locations[0][0]
                    new_v = gt_shift_v_pixels + uv_locations[0][1]
                    new_uv_locations.append(torch.tensor([new_u, new_v]))

            uv_locations = torch.stack(new_uv_locations, dim=0)
            headings_rad = torch.stack(new_headings, dim=0)

        satellite_images = f.center_crop(satellite_images, self.cfg.input_image_shape[0])
        terrain_maps = f.center_crop(
            terrain_maps.permute(0, 3, 1, 2), self.cfg.input_image_shape[0]
        ).permute(0, 2, 3, 1)

        meta["context_r"] = headings_rad
        meta["context_uv"] = uv_locations
        return satellite_images, terrain_maps, meta

    def dialate_mask(self, mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
        """Dilate a binary mask using Kornia.
        Input mask has 0s for invalid and 1s for valid pixels.
        """
        assert mask.shape == (self.cfg.input_image_shape[0], self.cfg.input_image_shape[1], 1)
        valid_mask_bhw1 = ~(mask.unsqueeze(0)).bool()
        valid_mask_b1hw = valid_mask_bhw1.permute(0, 3, 1, 2).contiguous()
        mask_dialated = kornia.morphology.dilation(
            valid_mask_b1hw.float().contiguous(),
            kernel=torch.ones((kernel_size, kernel_size), device=mask.device),
            engine="unfold",
        )
        mask_dialated[mask_dialated > 0] = 1
        mask_dialated = mask_dialated.bool()
        mask_dialated = ~mask_dialated.squeeze(0)
        mask_dialated = mask_dialated.permute(1, 2, 0).contiguous().float()
        return mask_dialated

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
                    # DEBUG
                    if self.debug_mode:
                        scene = scenes[2]
            else:
                # For test stage, we iterate over all scenes in order
                if not hasattr(self, "scene_iter"):
                    self.scene_iter = iter(self.samples)
                try:
                    scene = next(self.scene_iter)
                except StopIteration:
                    logger.info("No more samples left in the dataset.")
                    return

            # sample camera channel
            # "CAM_FRONT", "CAM_BACK" have occlusions of the car
            channel_weights = [1, 1, 5, 5]
            channels = ["CAM_FRONT", "CAM_BACK", "CAM_LEFT", "CAM_RIGHT"]
            depth_channels = ["DEPTH_FRONT", "DEPTH_BACK", "DEPTH_LEFT", "DEPTH_RIGHT"]

            if self.stage != "test":
                channel_indices = range(len(channels))
                random_channel_index = random.choices(
                    channel_indices, weights=channel_weights, k=1
                )[0]
            else:
                # Deterministic initial channel for test-time iteration.
                random_channel_index = channels.index("CAM_RIGHT")

            # DEBUG
            if self.debug_mode:
                random_channel_index = channels.index("CAM_RIGHT")

            CHANNEL = channels[random_channel_index]
            DEPTH_CHANNEL = depth_channels[random_channel_index]
            try:
                image_filenames, extrinsics, intrinsics, depth_filenames = (
                    self._load_data_for_viewsampler(scene, CHANNEL, DEPTH_CHANNEL)
                )
            except Exception as e:
                logger.warning(f"Skipping scene {scene} on channel {CHANNEL} due to error: {e}")
                continue

            try:
                # view samplers expect stacked tensors ("view 4 4" / "view 3 3")
                context_indices, target_indices, camera = self.view_sampler.sample(
                    scene,
                    torch.stack(extrinsics).to(torch.float32),
                    torch.stack(intrinsics).to(torch.float32),
                )

                # Evaluation indices can specify an explicit camera to use.
                if camera is not None and camera != CHANNEL:
                    CHANNEL = camera
                    DEPTH_CHANNEL = "DEPTH_" + camera.split("CAM_")[-1]
                    image_filenames, extrinsics, intrinsics, depth_filenames = (
                        self._load_data_for_viewsampler(scene, CHANNEL, DEPTH_CHANNEL)
                    )

                # debug, use fixed indices
                if self.debug_mode:
                    context_indices = torch.tensor([1, 6, 10])
                    # target_indices = torch.empty(0, dtype=torch.int64)
                    target_indices = torch.tensor([5, 7])
            except ValueError:
                # Skip because the example doesn't have enough frames.
                continue
            except Exception as e:
                logger.warning(
                    f"Skipping scene {scene} on channel {CHANNEL} while sampling views: {e}"
                )
                continue

            extrinsics = torch.stack(extrinsics).to(torch.float32)
            intrinsics = torch.stack(intrinsics).to(torch.float32)

            num_context_frames = len(context_indices)
            indices = torch.cat([context_indices, target_indices])

            if self.cfg.use_gps:
                try:
                    satellite_images, terrain_maps, meta_data = self._get_satellite(
                        scene, indices, extrinsics
                    )
                except Exception as e:
                    logger.warning(
                        f"Skipping scene {scene} and indices {indices} due to error in _get_satellite: {e}"
                    )
                    continue

            out_images = []
            out_extrinsics = []
            out_intrinsics = []
            out_depth_maps = []
            out_masks = []

            map_channel_to_name = {
                "CAM_FRONT": "-cam-front",
                "CAM_BACK": "-cam-back",
                "CAM_LEFT": "-cam-left",
                "CAM_RIGHT": "-cam-right",
            }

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
                    depth = self._load_depth(Path(depth_filenames[idx.item()]))
                    depth, _ = self.resize_and_square_crop(
                        depth, K.numpy(), self.input_image_shape[0]
                    )
                    depth = self.to_tensor(depth).float()
                    out_depth_maps.append(depth)

                    # load sky masks
                    mask_token_name = Path(str(image_filenames[idx.item()])).name
                    mask_filepath = (
                        Path(self.root)
                        / "sky_masks"
                        / "sample_data"
                        / Path(CHANNEL)
                        / Path(
                            mask_token_name.split(map_channel_to_name[CHANNEL])[0]
                            + map_channel_to_name[CHANNEL]
                            + ".jpg"
                        )
                    )

                    if mask_filepath.exists():
                        mask = self._load_mask(mask_filepath)
                        mask, _ = self.resize_and_square_crop(mask, None, self.input_image_shape[0])
                        mask = self.to_tensor(mask).float()
                        out_masks.append(mask)
                    else:
                        logger.warning(
                            f"Mask file {mask_filepath} does not exist. Using empty mask."
                        )
                        out_masks.append(
                            torch.ones(
                                (1, self.input_image_shape[0], self.input_image_shape[0]),
                                dtype=torch.float32,
                            )
                        )
                valid_mask = None
                if CHANNEL in ["CAM_FRONT", "CAM_BACK"]:
                    # mask out car in front and back cameras
                    if CHANNEL == "CAM_FRONT":
                        # front camera
                        car_mask_path = self.root / "car_masks" / "CAM_FRONT_MASK.png"
                    else:
                        # back camera
                        car_mask_path = self.root / "car_masks" / "CAM_BACK_MASK.png"

                    valid_mask = self._load_mask(car_mask_path)  # ones are valid, zeros are invalid
                    valid_mask, _ = self.resize_and_square_crop(
                        valid_mask, None, self.input_image_shape[0]
                    )
                    valid_mask = self.to_tensor(valid_mask).float().permute(1, 2, 0)  # HW1
                    # dialate the mask
                    valid_mask = self.dialate_mask(valid_mask, kernel_size=15)

            out_images = torch.stack(out_images, dim=0)
            out_extrinsics = torch.stack(out_extrinsics, dim=0)
            out_intrinsics = torch.stack(out_intrinsics, dim=0)
            out_masks = torch.stack(out_masks, dim=0)

            if self.cfg.load_depth:
                # depths are b,v,h,w,1
                out_depth_maps = torch.stack(out_depth_maps).permute(0, 2, 3, 1)
                out_masks = out_masks.permute(0, 2, 3, 1)

            if self.cfg.use_normals:
                assert self.cfg.load_depth, "To use normals, depth must be loaded."
                out_normals = self._load_normals(out_depth_maps, out_intrinsics)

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
                    "image_b3hw": out_images[:num_context_frames],
                    "index": context_indices,
                },
                "target": {
                    "extrinsics_b44": out_extrinsics[num_context_frames:],
                    "intrinsics_b33": out_intrinsics[num_context_frames:],
                    "image_b3hw": out_images[num_context_frames:],
                    "index": target_indices,
                },
                "scene": scene,
                "scale": scale,
            }

            if valid_mask is not None:
                example["context"]["valid_mask_bhw1"] = valid_mask.unsqueeze(0).repeat(
                    num_context_frames, 1, 1, 1
                )
                if len(target_indices) > 0:
                    example["target"]["valid_mask_bhw1"] = valid_mask.unsqueeze(0).repeat(
                        len(target_indices), 1, 1, 1
                    )
            else:
                example["context"]["valid_mask_bhw1"] = torch.ones(
                    (
                        num_context_frames,
                        self.cfg.input_image_shape[0],
                        self.cfg.input_image_shape[1],
                        1,
                    ),
                    dtype=torch.float32,
                )
                if len(target_indices) > 0:
                    example["target"]["valid_mask_bhw1"] = torch.ones(
                        (
                            len(target_indices),
                            self.cfg.input_image_shape[0],
                            self.cfg.input_image_shape[1],
                            1,
                        ),
                        dtype=torch.float32,
                    )

            if self.cfg.load_depth:
                example["context"]["depth_bhw1"] = out_depth_maps[:num_context_frames]
                example["target"]["depth_bhw1"] = out_depth_maps[num_context_frames:]

                example["context"]["sky_mask_bhw1"] = out_masks[:num_context_frames]
                example["target"]["sky_mask_bhw1"] = out_masks[num_context_frames:]

            if self.cfg.use_normals:
                example["context"]["normal_b3hw"] = out_normals[:num_context_frames]
                example["target"]["normal_b3hw"] = out_normals[num_context_frames:]

            if self.cfg.use_gps:
                satellite = satellite_images

                if self.cfg.single_satellite_per_scene:
                    satellite = satellite[0:1]
                else:
                    raise NotImplementedError("Only single_satellite_per_scene is supported now.")
                example["meta"] = {"sat": satellite}
                example["meta"]["pixels_per_meter"] = meta_data["pixels_per_meter"]

            if self.cfg.use_terrain and self.cfg.use_gps:
                if self.cfg.single_satellite_per_scene:
                    terrain_maps = terrain_maps[0:1]
                else:
                    raise NotImplementedError("Only single_satellite_per_scene is supported now.")
                example["meta"]["terrain_map_bhw1"] = terrain_maps / scale
                example["meta"]["terrain_pixels_per_meter"] = (
                    meta_data["terrain_pixels_per_meter"] * scale
                )
                example["meta"]["context_uv"] = meta_data["context_uv"]
                example["meta"]["context_r"] = meta_data["context_r"]
                example["meta"]["height_off_ground"] = 4 / scale

                if self.cfg.use_normals:
                    # Terrain normals
                    # height map to depth map: Altitude - height = depth
                    terrain_normals = self._load_normals(
                        200 - terrain_maps, None, two_d_normal=True
                    )
                    example["meta"]["terrain_normal_b3hw"] = terrain_normals

            yield example


if __name__ == "__main__":
    import argparse

    import cv2
    from torchvision.transforms.functional import to_pil_image

    from osmsplat.datasets.view_sampler.view_sampler_bounded import (
        ViewSamplerBounded,
        ViewSamplerBoundedCfg,
    )
    from osmsplat.visualization.vis_tools import cv2_draw_camera_pose

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=str,
        default=os.path.join(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"), "metropolis"),
    )
    parser.add_argument("--align_heading", action="store_true", help="Align satellite view")
    parser.add_argument("--align_to_direction", type=str, default="north", help="north or east")
    parser.add_argument("--augment", action="store_true", help="Augment satellite view")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--stage", type=str, default="train")
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--raw-pano", action="store_true")
    parser.add_argument("--no-gps", action="store_true", help="Do not use gps")

    args = parser.parse_args()

    view_cfg = ViewSamplerBoundedCfg(
        name="bounded",
        num_context_views=args.views,
        num_target_views=0,
        min_distance_between_context_views=1,
        max_distance_between_context_views=10,
        min_distance_to_context_views=1,
        warm_up_steps=0,
        initial_min_distance_between_context_views=1,
        initial_max_distance_between_context_views=10,
    )

    viewsamper = ViewSamplerBounded(
        cfg=view_cfg,
        stage=None,
        is_overfitting=False,
        step_tracker=None,
    )

    dataset_cfg = DatasetMetropolisCfg(
        root=args.root,
        view_sampler=view_cfg,
        # overfit_to_scene="ZFyLKDuMCUTVeX39BartEj",
        align_heading=True,
        align_to_direction=args.align_to_direction,
        use_gps=args.no_gps == False,
        load_depth=True,
        keep_metric=False,
    )
    dataset = DatasetMetropolis(
        cfg=dataset_cfg,
        view_sampler=viewsamper,
        stage=args.stage,
    )

    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    data_loader = DataLoader(dataset, batch_size=4, shuffle=False)

    output_scales = []
    output_mean_depths = []
    idx = 0
    for batch in data_loader:
        print(batch["scale"].shape)
        print("sat shape ", batch["meta"]["sat"].shape)
        print("terrain shape ", batch["meta"]["terrain_map_bhw1"].shape)

        print(batch["scene"], batch["context"]["index"][0])
        save_image(batch["context"]["image_b3hw"][0], "scratch/test_metropolis_image.png")
        overlay = 0.7 * batch["context"]["image_b3hw"][0] + 0.3 * vis_depth_map(
            batch["context"]["depth_bhw1"][0].squeeze(0)
        )
        save_image(
            vis_depth_map(batch["context"]["depth_bhw1"][0].squeeze(0)),
            "scratch/test_metropolis_depth.png",
        )

        if "normal_b3hw" in batch["context"]:
            save_image(
                (batch["context"]["normal_b3hw"][0] + 1) / 2,
                "scratch/test_metropolis_normal.png",
            )

        if "terrain_normal_b3hw" in batch["meta"]:
            terrain_normal = batch["meta"]["terrain_normal_b3hw"][0]
            save_image((terrain_normal + 1) / 2, "scratch/test_metropolis_terrain_normal.png")

        if "valid_mask_bhw1" in batch["context"]:
            mask = batch["context"]["valid_mask_bhw1"][0]
            print(mask.shape)
            print(batch["context"]["image_b3hw"][0].shape)
            overlay = 0.7 * batch["context"]["image_b3hw"][0] + 0.3 * mask.repeat(
                1, 1, 1, 3
            ).permute(0, 3, 1, 2)
            save_image(overlay, "scratch/test_metropolis_valid_mask.png")

        if "terrain_map_bhw1" in batch["meta"]:
            terrain_map = batch["meta"]["terrain_map_bhw1"][0]
            satellite = batch["meta"]["sat"][0]

            save_image(
                vis_depth_map(terrain_map.squeeze(-1)),
                "scratch/test_metropolis_terrain.png",
            )
            save_image(
                satellite,
                "scratch/test_metropolis_satellite.png",
            )

            overlay = 0.5 * satellite + 0.5 * vis_depth_map(terrain_map.squeeze(-1))
            save_image(
                overlay,
                "scratch/test_metropolis_terrain_overlay.png",
            )

            print("terrain pixels_per_meter", batch["meta"]["terrain_pixels_per_meter"])

            # satellite poses
            ref_satellite = np.array(to_pil_image(satellite[0]))
            for view in range(batch["meta"]["context_uv"][0].shape[0]):
                uv = batch["meta"]["context_uv"][0, view]
                theta = batch["meta"]["context_r"][0, view]
                pose = (*uv.cpu().numpy(), theta.cpu().numpy())
                cv2_draw_camera_pose(
                    ref_satellite,
                    pose,
                    color=(0, 255, 0),  # ,(255, 0, 0) if view == 0 else (0, 255, 0),
                )
                # pose on terrain map
                img = np.array(to_pil_image(vis_depth_map(terrain_map[0].squeeze(-1))))
                cv2_draw_camera_pose(img, pose, color=(0, 255, 0))
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                cv2.imwrite("scratch/test_metropolis_terrain_pose.png", img)
                break
            ref_satellite = cv2.cvtColor(ref_satellite, cv2.COLOR_RGB2BGR)
            cv2.imwrite("scratch/test_metropolis_satellite_pose.png", ref_satellite)

            # debug terrain maps
            from osmsplat.utils.three_d_geometry import (
                height_map_to_gaussians,
                render_height_map_gaussians_to_pose,
            )

            c2ws = batch["context"]["extrinsics_b44"][0]
            Ks = batch["context"]["intrinsics_b33"][0]
            terrain_map = batch["meta"]["terrain_map_bhw1"][0]

            print(
                "terrain map min/max/mean: ",
                terrain_map.min(),
                terrain_map.max(),
                terrain_map.mean(),
            )
            print(
                "depth map min/max/mean: ",
                batch["context"]["depth_bhw1"][0].min(),
                batch["context"]["depth_bhw1"][0].max(),
                batch["context"]["depth_bhw1"][0].mean(),
            )
            gaussians = height_map_to_gaussians(
                terrain_map,
                sat_image=batch["meta"]["sat"][0][0],
                pixels_per_meter=batch["meta"]["terrain_pixels_per_meter"][0].item(),
            )
            gaussians.save_ply("scratch/test_metropolis_terrain_gaussians.ply")

            renders = render_height_map_gaussians_to_pose(
                gaussians.to("cuda"),
                c2ws.to("cuda"),
                Ks.to("cuda"),
                img_size=518,
                height_off_ground=batch["meta"]["height_off_ground"][0].item(),
            )
            save_image(renders.color[0], "scratch/test_metropolis_terrain_gaussians_renders.png")
            overlay = (
                0.5 * batch["context"]["image_b3hw"][0] + 0.5 * renders.color[0].detach().cpu()
            )
            save_image(overlay, "scratch/test_metropolis_terrain_gaussians_overlay.png")
            quit()
            import time

            time.sleep(2)
