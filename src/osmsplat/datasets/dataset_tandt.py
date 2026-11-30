import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as f
from jaxtyping import Float
from PIL import Image
from scipy.spatial.transform import Rotation as R
from torch import Tensor
from torchvision.transforms.functional import to_pil_image

from osmsplat.datasets.base_iterable_dataset import BaseDatasetCfg, BaseIterableDataset
from osmsplat.datasets.utils.colmap_utils import undistort_images
from osmsplat.datasets.view_sampler import ViewSampler, ViewSamplerCfg
from osmsplat.datasets.view_sampler.view_sampler_bounded import (
    ViewSamplerBounded,
    ViewSamplerBoundedCfg,
)
from osmsplat.misc.cam_utils import camera_normalization
from osmsplat.misc.image_io import save_image
from osmsplat.visualization.vis_tools import cv2_draw_camera_pose

_logger = logging.getLogger("osmsplat.datasets.tandt")

georef = [
    {
        "id": 72,
        "name": "Barn",
        "transform": {
            "rotation": {
                "_x": 0.5213338044735968,
                "_y": 0.47771441710826085,
                "_z": 0.4777144171082609,
                "_w": 0.5213338044735969,
            },
            "translation": {"x": 9.3, "y": 9.7, "z": 2.2},
            "scale": {"x": 6.66, "y": 6.66, "z": 6.66},
        },
        "lat": 37.392664142633386,
        "lon": -121.96199094611531,
    },
    {
        "id": 73,
        "name": "Courthouse",
        "transform": {
            "rotation": {
                "_x": 0.7069990853988242,
                "_y": -0.012340714939826858,
                "_z": -0.012340714939826969,
                "_w": 0.7069990853988243,
            },
            "translation": {"x": 1.6, "y": -12.2, "z": 1.7},
            "scale": {"x": 12.45, "y": 12.45, "z": 12.45},
        },
        "lat": 37.4870631316516,
        "lon": -122.22967140561393,
    },
    {
        "id": 74,
        "name": "Family",
        "transform": {
            "rotation": {
                "_x": -0.03635561008013684,
                "_y": 0.6937063653048389,
                "_z": -0.7183539701426352,
                "_w": 0.037647336314331696,
            },
            "translation": {"x": -7.1, "y": 1.6, "z": 1.9},
            "scale": {"x": 5.55, "y": 5.55, "z": 5.55},
        },
        "lat": 37.348499568209384,
        "lon": -121.9386443134906,
    },
    {
        "id": 75,
        "name": "Francis",
        "transform": {
            "rotation": {
                "_x": 0.38511795495802315,
                "_y": 0.5930296457757824,
                "_z": 0.5930296457757825,
                "_w": 0.3851179549580232,
            },
            "translation": {"x": -3.9, "y": -4.6, "z": 1.5},
            "scale": {"x": 9.31, "y": 9.31, "z": 9.31},
        },
        "lat": 37.77128029232098,
        "lon": -122.46659091081595,
    },
    {
        "id": 76,
        "name": "Horse",
        "transform": {
            "rotation": {
                "_x": 0.05547895863492368,
                "_y": 0.7049270069651072,
                "_z": 0.7049270069651074,
                "_w": 0.055478958634923685,
            },
            "translation": {"x": -2.6, "y": -0.9, "z": 2.1},
            "scale": {"x": 14.2, "y": 14.2, "z": 14.2},
        },
        "lat": 37.34769446329359,
        "lon": -121.93827335999498,
    },
    {
        "id": 77,
        "name": "Ignatius",
        "transform": {
            "rotation": {
                "_x": -0.6532814824381882,
                "_y": -0.27059805007309845,
                "_z": 0.2705980500730985,
                "_w": 0.6532814824381883,
            },
            "translation": {"x": 1.9, "y": 0.2, "z": 1.9},
            "scale": {"x": 4.61, "y": 4.61, "z": 4.61},
        },
        "lat": 37.3488883798771,
        "lon": -121.94021110597701,
    },
    {
        "id": 78,
        "name": "Lighthouse",
        "transform": {
            "rotation": {
                "_x": 0.12278780396897289,
                "_y": -0.6963642403200189,
                "_z": -0.696364240320019,
                "_w": 0.1227878039689729,
            },
            "translation": {"x": 1, "y": 4.8, "z": 1.9},
            "scale": {"x": 9.23, "y": 9.23, "z": 9.23},
        },
        "lat": 36.951457150859845,
        "lon": -122.02670723801154,
    },
    {
        "id": 79,
        "name": "Playground",
        "transform": {
            "rotation": {
                "_x": -0.5043442292812725,
                "_y": -0.4956176937828986,
                "_z": 0.4956176937828987,
                "_w": 0.5043442292812726,
            },
            "translation": {"x": -4.3, "y": -3, "z": 0},
            "scale": {"x": 12.82, "y": 12.82, "z": 12.82},
        },
        "lat": 37.393083612936515,
        "lon": -121.96214943675402,
    },
    {
        "id": 80,
        "name": "Temple",
        "transform": {
            "rotation": {
                "_x": 0.5086500507968373,
                "_y": 0.4911976443595538,
                "_z": 0.4911976443595539,
                "_w": 0.5086500507968374,
            },
            "translation": {"x": 1.5, "y": 3.2, "z": 2.3},
            "scale": {"x": 18.31, "y": 18.31, "z": 18.31},
        },
        "lat": 37.76989160594431,
        "lon": -122.46854009594472,
    },
    {
        "id": 81,
        "name": "Truck",
        "transform": {
            "rotation": {
                "_x": 0.36418691533816433,
                "_y": 0.6061088109378321,
                "_z": 0.6061088109378322,
                "_w": 0.3641869153381644,
            },
            "translation": {"x": -0.3, "y": -1, "z": 1.6},
            "scale": {"x": 3.32, "y": 3.32, "z": 3.32},
        },
        "lat": 37.33689032845215,
        "lon": -121.89434365830597,
    },
]

georef_dict = {item["name"]: {k: v for k, v in item.items() if k != "name"} for item in georef}


def get_geoalign(scene: str, return_scale: bool = False):
    # colmap to geoaligned
    transform_data = georef_dict[scene]["transform"]
    rot = transform_data["rotation"]
    trans = transform_data["translation"]
    scale = transform_data["scale"]["x"]

    if return_scale:
        return scale

    rot = [rot["_x"], rot["_y"], rot["_z"], rot["_w"]]
    translation_vec = [trans["x"], trans["y"], trans["z"]]
    rot = np.array(rot)
    translation_vec = np.array(translation_vec)

    colmap2georef = np.identity(4)
    r = R.from_quat(rot)
    rotation_matrix_3x3 = r.as_matrix()

    colmap2georef[0:3, 0:3] = rotation_matrix_3x3 * scale
    colmap2georef[0:3, 3] = translation_vec
    return colmap2georef


@dataclass
class DatasetTandTCfg(BaseDatasetCfg):
    view_sampler: ViewSamplerCfg
    root: Path
    name: str = "tandt"
    relative_pose: bool = True
    overfit_to_scene: str | None = None
    cameras_are_circular: bool = False
    load_every: int = 1
    input_image_shape: tuple[int, int] = (518, 518)
    use_gps: bool = True
    random_pertub_meters: float = 0.0
    random_pertub_rotation_degrees: float = 0.0


class DatasetTandT(BaseIterableDataset):
    cfg: DatasetTandTCfg
    view_sampler: ViewSampler

    def __init__(
        self,
        cfg: DatasetTandTCfg,
        stage: str,
        view_sampler: ViewSampler,
        normalize: bool = True,
        shuffle_train: bool = False,
    ) -> None:
        super().__init__(cfg=cfg, stage=stage, view_sampler=view_sampler)
        self.cfg = cfg
        self.root = Path(cfg.root)

        self.view_sampler = view_sampler
        self.normalize = normalize
        self.input_image_shape = cfg.input_image_shape

        self.stage = stage
        self.shuffle_train = shuffle_train

        self.scenes = [
            "Horse",
            "Francis",
            "Family",
            "Lighthouse",
            "Playground",
            "Temple",
            "Barn",
            "Courthouse",
            "Ignatius",
            "Truck",
        ]

        self.map_extent_meters = 224

    def _load_depth(self, depth_path: Optional[Path], hw: Tuple[int, int] = None) -> torch.Tensor:
        if depth_path is None:
            # sparse depths are optional for this dataset; return an all-invalid (zero) depth map
            return torch.zeros((1, *hw), dtype=torch.float32)
        depth_scale_factor = 1000.0
        with Image.open(depth_path) as img:
            # Convert the PIL Image to a NumPy array.
            # This will be a (h, w) array with dtype=uint16
            depth_map_uint16 = np.array(img)

        depth_map_float = depth_map_uint16.astype(np.float32)
        depth_map = depth_map_float / depth_scale_factor

        return self.to_tensor(depth_map)

    def _load_data_for_viewsampler(self, scene) -> Dict[str, List]:
        scene_path = self.root / scene / "images"
        cam_path = self.root / scene / "cams"

        image_filenames = {
            name.split(".")[0]: scene_path / Path(name) for name in sorted(os.listdir(scene_path))
        }

        # colmap to geoaligned
        colmap2georef = get_geoalign(scene)

        Ks_dict = {}
        camera2worlds_dict = {}
        for name in sorted(os.listdir(cam_path)):
            if not name.endswith(".txt"):
                continue
            cam_file = cam_path / Path(name)

            K, world2cam = self.read_cam_file(cam_file)
            camera2world = np.linalg.inv(world2cam)

            # align to real georeferenced coordinates
            camera2world = colmap2georef @ camera2world

            K = torch.tensor(K, dtype=torch.float32)
            camera2world = torch.tensor(camera2world, dtype=torch.float32)

            Ks_dict[name.split("_")[0]] = K
            camera2worlds_dict[name.split("_")[0]] = camera2world

        assert len(image_filenames) == len(Ks_dict) == len(camera2worlds_dict)
        assert image_filenames.keys() == Ks_dict.keys() == camera2worlds_dict.keys()

        image_filenames = [image_filenames[k] for k in sorted(image_filenames.keys())]
        extrinsics = [camera2worlds_dict[k] for k in sorted(camera2worlds_dict.keys())]
        intrinsics = [Ks_dict[k] for k in sorted(Ks_dict.keys())]

        # sparse depths
        colmap_path = self.root / "sparse_depths" / scene
        if colmap_path.exists():
            sparse_depth_map_fnames = [
                colmap_path / fname for fname in sorted(os.listdir(colmap_path))
            ]
            for i in range(len(image_filenames)):
                assert image_filenames[i].stem == sparse_depth_map_fnames[i].stem
        else:
            # sparse depths are optional (only used for depth supervision / depth metrics)
            sparse_depth_map_fnames = [None] * len(image_filenames)

        return image_filenames, extrinsics, intrinsics, sparse_depth_map_fnames

    def read_cam_file(self, filename):
        with open(filename) as f:
            lines = [line.rstrip() for line in f.readlines()]
        # extrinsics: line [1,5), 4x4 matrix
        extrinsic = np.fromstring(" ".join(lines[1:5]), dtype=np.float32, sep=" ")
        extrinsic = extrinsic.reshape((4, 4))
        # intrinsics: line [7-10), 3x3 matrix
        intrinsic = np.fromstring(" ".join(lines[7:10]), dtype=np.float32, sep=" ")
        intrinsic = intrinsic.reshape((3, 3))
        # depth_min & depth_interval: line 11
        # depth_min = float(lines[11].split()[0]) * self.scale_factor
        # depth_max = depth_min + float(lines[11].split()[1]) * 192 * self.scale_factor
        # near_far = [depth_min, depth_max]
        return intrinsic, extrinsic  # , near_far

    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]

    def pose_to_uv_heading(self, extrinsics: Float[Tensor, "b 4 4"]) -> Float[Tensor, "b 3"]:
        """Convert extrinsics to (u, v, heading) in image coordinates.
        Args:
            extrinsics: (b, 4, 4) camera to world
        Returns:
            (b, 3) tensor of (u, v, heading) where u is right, v is down, heading is radians from East axis.
        """
        translation_vec = extrinsics[..., 0:3, 3]

        u = translation_vec[..., 0]  # East component
        v = translation_vec[..., 1]  # North component
        look_direction_vec = extrinsics[..., 0:3, 2]

        east_component = look_direction_vec[..., 0]
        north_component = look_direction_vec[..., 1]

        heading_radians = torch.atan2(north_component, east_component)

        uv_heading = torch.stack([u, v, heading_radians], dim=-1)
        return uv_heading

    def _get_satellite(
        self, scene: str, extrinsics: Float[Tensor, "b 4 4"]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        """(Abstract) Returns the OSM satellite image.
        Returns:
            - osm_image: OSM image as a numpy array.
            - satellite_image: Satellite image as a numpy array.
        """
        satellite, ppm = None, None

        # satellite img
        satellite_path = self.find_satellite_image(
            self.root / "zenith_data", f"{str(scene).lower()}.png", "1024m_2ppm"
        )
        if satellite_path is None:
            raise FileNotFoundError(
                f"No satellite raster for scene {scene} under {self.root / 'zenith_data'} "
                "(expected <provider>_1024m_2ppm/<scene>.png). Fetch it with "
                "`python scripts/data/fetch_satellite.py tandt`."
            )
        if satellite_path is not None:
            satellite = Image.open(satellite_path)
            ppm = 2
            uv_theta = self.pose_to_uv_heading(extrinsics)
            first_u, first_v, first_theta = uv_theta[0]

            # center at query pose and align to north
            satellite = self.augment_satellite(
                satellite,
                shift_u=first_u.item() * ppm,
                shift_v=-first_v.item() * ppm,
                theta=(np.pi / 2 - first_theta.item()),
            )

            if self.cfg.random_pertub_meters > 0.0 or self.cfg.random_pertub_rotation_degrees > 0.0:
                # Gaussian noise to mimic GPS noise
                delta_x = np.random.normal(0, self.cfg.random_pertub_meters)
                delta_y = np.random.normal(0, self.cfg.random_pertub_meters)
                delta_theta = (
                    np.random.normal(0, self.cfg.random_pertub_rotation_degrees) * np.pi / 180
                )  # radians

                # satellite.convert('RGB').save("scratch/test_tandt_before_perturb.jpg")
                satellite = self.augment_satellite(
                    satellite,
                    shift_u=delta_x,
                    shift_v=delta_y,
                    theta=delta_theta,
                )
                # satellite.convert('RGB').save("scratch/test_tandt_after_perturb.jpg")

            scene_size = ppm * self.map_extent_meters
            satellite = f.center_crop(Image.fromarray(np.array(satellite)), scene_size)
            satellite = np.array(satellite)[..., :3]

            resize_factor = np.array(satellite).shape[0] / self.cfg.input_image_shape[0]
            satellite = cv2.resize(
                satellite,
                (self.cfg.input_image_shape[0], self.cfg.input_image_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            ppm = ppm / resize_factor

            # ppm = 2
            #    size = ppm * self.cfg.map_extent_meters
            #    satellite = f.center_crop(satellite, size)
            #    ppm = ppm * self.cfg.input_image_shape[0] / size
            #    resize_factor = (
            #        np.array(satellite).shape[0] / self.cfg.input_image_shape[0]
            #    )  # 518 / 224
            #    satellite = f.resize(
            #        satellite, (self.cfg.input_image_shape[0], self.cfg.input_image_shape[0])
            #    )
            #    ppm = ppm / resize_factor
            #    gt_shift_u_pixels /= resize_factor
            #    gt_shift_v_pixels /= resize_factor

            # img = np.array(satellite)
            # cv2_draw_camera_pose(img, (satellite.shape[1] / 2, satellite.shape[0] / 2, np.pi / 2))
            # img = Image.fromarray(img).convert("RGB").save("scratch/test_tandt_cropped_sat.jpg")

        if satellite is not None:
            satellite = np.array(satellite)[..., :3]
            satellite = self.to_tensor(satellite)
        return satellite, ppm

    def _build_samples(self) -> None:
        pass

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

    def __iter__(self):
        # sample indices
        while True:
            if self.shuffle_train and self.stage == "train":
                self.scenes = self.shuffle(self.scenes)

            # pick scene
            if self.cfg.overfit_to_scene is not None:
                scene = self.cfg.overfit_to_scene
                scene = scene.capitalize()
            elif self.stage in ["train", "val"] and self.cfg.view_sampler.name != "all":
                scene = np.random.choice(self.scenes)
            else:
                if not self.scenes:
                    break
                try:
                    scene = self.scenes.pop(0)
                except IndexError:
                    break

            image_filenames, extrinsics, intrinsics, depth_map_filenames = (
                self._load_data_for_viewsampler(scene)
            )

            extrinsics = torch.stack(extrinsics).to(torch.float32)
            intrinsics = torch.stack(intrinsics).to(torch.float32)

            try:
                context_indices, target_indices, overlap = self.view_sampler.sample(
                    scene,
                    extrinsics,
                    intrinsics,
                )
                if self.debug_mode:
                    context_indices = torch.tensor([0, 20])
                    # target_indices = torch.empty(0, dtype=torch.int64)
                    target_indices = torch.tensor([5])
            except Exception as e:
                _logger.error(f"Error sampling views for scene {scene}: {e}")
                continue

            context_images = []
            context_extrinsics = []
            context_intrinsics = []
            context_depth_maps = []
            context_sky_masks = []

            if self.cfg.view_sampler.name == "all":
                context_indices = context_indices[:50]
                target_indices = target_indices[:50]

            try:
                for idx in context_indices:
                    if idx >= len(image_filenames):
                        _logger.warning(
                            f"Skipping index {idx} because it is out of bounds for the image filenames."
                        )
                        continue
                    context_extrinsics.append(extrinsics[idx.item()])

                    img = self._load_image(
                        image_filenames[idx.item()],
                    )
                    K = intrinsics[idx.item()]
                    processed_img, K = self.resize_and_square_crop(
                        to_pil_image(img), K.numpy(), self.input_image_shape[0]
                    )
                    img = self.to_tensor(processed_img).float()
                    K = torch.from_numpy(K).float()
                    context_images.append(img)
                    context_intrinsics.append(K)

                    depthmap = self._load_depth(depth_map_filenames[idx.item()], img.shape[-2:])
                    scale = get_geoalign(scene, return_scale=True)
                    depthmap = depthmap * scale
                    depthmap, _ = self.resize_and_square_crop(
                        depthmap.permute(1, 2, 0).numpy(), None, self.input_image_shape[0]
                    )
                    depthmap = self.to_tensor(depthmap).float()
                    context_depth_maps.append(depthmap)

                    mask_path = (
                        Path(self.cfg.root)
                        / "sky_masks"
                        / scene
                        / image_filenames[idx.item()].name.replace(".jpg", ".png")
                    )
                    sky_mask = self._load_mask(mask_path)
                    sky_mask, _ = self.resize_and_square_crop(
                        sky_mask, None, self.input_image_shape[0]
                    )
                    sky_mask = self.to_tensor(sky_mask).float()
                    context_sky_masks.append(sky_mask)

            except Exception as e:
                _logger.error(f"Error loading images for scene {scene}: {e}")
                self.__iter__()

            if not context_images:
                _logger.warning(f"No context images found for scene {scene}. Skipping.")
                continue
            context_images = torch.stack(context_images).to(torch.float32)
            context_extrinsics = torch.stack(context_extrinsics).to(torch.float32)
            context_intrinsics = torch.stack(context_intrinsics).to(torch.float32).squeeze(1)

            context_depth_maps = torch.stack(context_depth_maps).to(torch.float32)
            context_depth_maps = context_depth_maps.permute(0, 2, 3, 1)  # b 1 h w -> b h w 1
            context_sky_masks = torch.stack(context_sky_masks).permute(0, 2, 3, 1)

            target_extrinsics = []
            target_intrinsics = []
            target_images = []
            target_depth_maps = []
            target_sky_masks = []
            try:
                for idx in target_indices:
                    target_extrinsics.append(extrinsics[idx.item()])

                    img = self._load_image(
                        image_filenames[idx.item()],
                    )
                    K = intrinsics[idx.item()]
                    processed_img, K = self.resize_and_square_crop(
                        to_pil_image(img), K.numpy(), self.input_image_shape[0]
                    )
                    img = self.to_tensor(processed_img).float()
                    K = torch.from_numpy(K).float()
                    target_images.append(img)
                    target_intrinsics.append(K)

                    depthmap = self._load_depth(depth_map_filenames[idx.item()], img.shape[-2:])
                    scale = get_geoalign(scene, return_scale=True)
                    depthmap = depthmap * scale
                    depthmap, _ = self.resize_and_square_crop(
                        depthmap.permute(1, 2, 0).numpy(), None, self.input_image_shape[0]
                    )
                    depthmap = self.to_tensor(depthmap).float()
                    target_depth_maps.append(depthmap)
                    if idx >= len(image_filenames):
                        _logger.warning(
                            f"Skipping index {idx} because it is out of bounds for the image filenames."
                        )
                        continue

                    mask_path = (
                        Path(self.cfg.root)
                        / "sky_masks"
                        / scene
                        / image_filenames[idx.item()].name.replace(".jpg", ".png")
                    )
                    sky_mask = self._load_mask(mask_path)
                    sky_mask, _ = self.resize_and_square_crop(
                        sky_mask, None, self.input_image_shape[0]
                    )
                    sky_mask = self.to_tensor(sky_mask).float()
                    target_sky_masks.append(sky_mask)

            except Exception as e:
                _logger.error(f"Error loading target images for scene {scene}: {e}")
                self.__iter__()

            if not target_images:
                _logger.warning(
                    f"No target images found for scene {scene} with indices {target_indices}. Skipping."
                )
                continue
            target_images = torch.stack(target_images).to(torch.float32)
            target_extrinsics = torch.stack(target_extrinsics).to(torch.float32)
            target_intrinsics = torch.stack(target_intrinsics).to(torch.float32).squeeze(1)
            target_depth_maps = torch.stack(target_depth_maps).to(torch.float32)
            target_depth_maps = target_depth_maps.permute(0, 2, 3, 1)  # b 1 h w -> b h w 1
            target_sky_masks = torch.stack(target_sky_masks).permute(0, 2, 3, 1)

            # get satellite
            if self.cfg.use_gps:
                sat, pixels_per_meter = self._get_satellite(scene, context_extrinsics)
                pre_norm_context_extrinsics = context_extrinsics.clone()

            out_extrinsics = torch.cat([context_extrinsics, target_extrinsics], dim=0)
            out_intrinsics = torch.cat([context_intrinsics, target_intrinsics], dim=0)
            out_depth_maps = torch.cat([context_depth_maps, target_depth_maps], dim=0)

            if self.cfg.relative_pose:
                pivot = out_extrinsics[0:1].clone()
                out_extrinsics = camera_normalization(pivot, out_extrinsics)

            h, w = self.cfg.input_image_shape
            target_intrinsics[:, 0, 2] = h / 2
            target_intrinsics[:, 1, 2] = w / 2
            context_intrinsics[:, 0, 2] = h / 2
            context_intrinsics[:, 1, 2] = w / 2

            # VGGT scaling.
            scale = 1
            out_depth_maps[out_depth_maps < 0] = 0
            (
                out_extrinsics,
                out_depth_maps,
                scale,
            ) = self._scene_normalization(
                extrinsics=out_extrinsics,
                intrinsics=out_intrinsics,
                depth_maps=out_depth_maps,
            )

            num_context_views = len(context_indices)
            context_extrinsics = out_extrinsics[:num_context_views]
            target_extrinsics = out_extrinsics[num_context_views:]
            context_depth_maps = out_depth_maps[:num_context_views]
            target_depth_maps = out_depth_maps[num_context_views:]

            example = {
                "context": {
                    "extrinsics_b44": context_extrinsics,
                    "intrinsics_b33": context_intrinsics,
                    "image_b3hw": context_images,
                    "depth_bhw1": context_depth_maps,
                    "valid_mask_bhw1": torch.ones(
                        self.cfg.input_image_shape[0], self.cfg.input_image_shape[1], 1
                    )
                    .unsqueeze(0)
                    .repeat(context_images.shape[0], 1, 1, 1),
                    "index": context_indices,
                    "sky_mask_bhw1": context_sky_masks,
                },
                "target": {
                    "extrinsics_b44": target_extrinsics,
                    "intrinsics_b33": target_intrinsics,
                    "image_b3hw": target_images,
                    "depth_bhw1": target_depth_maps,
                    "valid_mask_bhw1": torch.ones(
                        self.cfg.input_image_shape[0], self.cfg.input_image_shape[1], 1
                    )
                    .unsqueeze(0)
                    .repeat(target_images.shape[0], 1, 1, 1),
                    "index": np.array(target_indices),
                    "sky_mask_bhw1": target_sky_masks,
                },
                "scene": str(scene),
                "scale": scale,
            }

            if self.cfg.use_gps:
                example["meta"] = {}
                example["meta"]["sat"] = sat.unsqueeze(0).repeat(1, 1, 1, 1)
                example["meta"]["pixels_per_meter"] = pixels_per_meter
                example["meta"]["terrain_pixels_per_meter"] = scale * (
                    self.cfg.input_image_shape[0] / self.map_extent_meters
                )
                example["meta"]["height_off_ground"] = 3 / scale

                if scene == "Barn":
                    example["meta"]["height_off_ground"] = 5 / scale
                if scene == "Playground":
                    example["meta"]["height_off_ground"] = 5 / scale

                # Build context UV/heading to match the aligned satellite map:
                # first context view at image center, facing North.
                uv_theta = self.pose_to_uv_heading(pre_norm_context_extrinsics)
                # pre_norm positions are real metric (geoaligned), so use pixels_per_meter directly
                context_uv = torch.stack(
                    [uv_theta[:, 0] * pixels_per_meter, -uv_theta[:, 1] * pixels_per_meter], dim=-1
                )
                context_r = uv_theta[:, 2]

                heading_delta = torch.tensor(np.pi / 2, dtype=context_r.dtype) - context_r[0]
                relative_uv = context_uv - context_uv[0:1]
                cos_delta = torch.cos(heading_delta)
                sin_delta = torch.sin(heading_delta)
                rotated_uv = torch.stack(
                    [
                        relative_uv[:, 0] * cos_delta + relative_uv[:, 1] * sin_delta,
                        -relative_uv[:, 0] * sin_delta + relative_uv[:, 1] * cos_delta,
                    ],
                    dim=-1,
                )

                image_center = torch.tensor(
                    [self.cfg.input_image_shape[0] / 2, self.cfg.input_image_shape[1] / 2],
                    dtype=rotated_uv.dtype,
                )
                example["meta"]["context_uv"] = rotated_uv + image_center
                example["meta"]["context_r"] = context_r + heading_delta

                # Scale baked into the rotation columns of pre_norm_context_extrinsics
                # Extra debug metadata used by the __main__ visualization.
                example["meta"]["context_extrinsics_pre_norm_b44"] = pre_norm_context_extrinsics

            yield example

    def load_image(self, image_path: str, K, params, camtype: str) -> np.ndarray:
        img = np.array(Image.open(image_path))
        width, height = img.shape[1], img.shape[0]
        # undistort image
        new_img, new_K = undistort_images(
            intrinsics=[
                camtype,
                width,
                height,
                K[0, 0],
                K[1, 1],
                K[0, 2],
                K[1, 2],
                params,
            ],
            rgb=img,
            mask=None,
        )

        new_img = self.to_tensor(new_img)
        return new_img, new_K


if __name__ == "__main__":
    import argparse

    from PIL import Image
    from torchvision.transforms.functional import to_pil_image

    from osmsplat.datasets.view_sampler.view_sampler_bounded import (
        ViewSamplerBounded,
        ViewSamplerBoundedCfg,
    )
    from osmsplat.misc.image_io import save_image, vis_depth_map
    from osmsplat.visualization.vis_tools import (
        cv2_draw_camera_pose,
        render_bev_projected_depth_visualizations,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=str,
        default=os.path.join(
            os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"), "tanks_and_temples_outdoor"
        ),
    )
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--overfit-to-scene", type=str, default="Barn")
    parser.add_argument(
        "--viz-point-radius",
        type=int,
        default=2,
        help="Radius in pixels to thicken sparse projected-depth visualization.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    view_cfg = ViewSamplerBoundedCfg(
        name="bounded",
        num_context_views=2,
        num_target_views=1,
        min_distance_between_context_views=45,
        max_distance_between_context_views=90,
        min_distance_to_context_views=0,
        warm_up_steps=0,
        initial_min_distance_between_context_views=25,
        initial_max_distance_between_context_views=25,
    )

    viewsamper = ViewSamplerBounded(
        cfg=view_cfg,
        stage=None,
        is_overfitting=False,
        cameras_are_circular=False,
        step_tracker=None,
    )

    config = DatasetTandTCfg(
        root=args.root,
        view_sampler=view_cfg,
        overfit_to_scene=args.overfit_to_scene,
        debug_mode=True,
    )
    dataset = DatasetTandT(config, stage="train", view_sampler=viewsamper)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    for batch in dataloader:
        print("scale: ", batch["scale"].item())
        # Visualize the first context view for per-image debug overlays.
        img = batch["context"]["image_b3hw"][0, 0]
        depth = batch["context"]["depth_bhw1"][0, 0]
        save_image(img, "scratch/test_tandt_context.jpg")

        depth_vis = vis_depth_map(depth)
        depth_valid_mask = (depth[..., 0] > 1e-4).cpu().numpy()
        depth_valid_count = int(depth_valid_mask.sum())
        depth_total_count = int(depth_valid_mask.size)
        print(
            f"context depth valid pixels: {depth_valid_count}/{depth_total_count} "
            f"({100.0 * depth_valid_count / max(depth_total_count, 1):.3f}%)"
        )

        # Make sparse context depth points easier to see by dilating valid pixels.
        point_radius = max(int(args.viz_point_radius), 0)
        if point_radius > 0:
            k = 2 * point_radius + 1
            kernel = np.ones((k, k), dtype=np.uint8)
            valid_mask = depth_valid_mask.astype(np.uint8)
            valid_dilated = cv2.dilate(valid_mask, kernel, iterations=1).astype(bool)
            dilated_count = int(valid_dilated.sum())
            print(
                f"context depth dilated visible pixels (radius={point_radius}): "
                f"{dilated_count}/{depth_total_count} "
                f"({100.0 * dilated_count / max(depth_total_count, 1):.3f}%)"
            )

            depth_vis_np = depth_vis.permute(1, 2, 0).cpu().numpy()
            depth_vis_dilated = cv2.dilate(depth_vis_np, kernel, iterations=1)
            depth_vis_np[valid_dilated] = depth_vis_dilated[valid_dilated]
            depth_vis = torch.from_numpy(depth_vis_np).permute(2, 0, 1).to(depth_vis.dtype)

        overlay = 0.1 * img + 0.9 * depth_vis
        save_image(overlay, "scratch/test_tandt_context_depth_overlay.jpg")

        sat = batch["meta"]["sat"][0]
        context_uv = batch["meta"]["context_uv"][0]
        context_r = batch["meta"]["context_r"][0]

        print("terrain pixels per meter: ", batch["meta"]["terrain_pixels_per_meter"])
        print("context_uv/context_r: ", context_uv, context_r)
        print(sat.shape)

        sat_img = np.array(to_pil_image(sat[0].float()))
        sat_pose_img = sat_img.copy()

        cv2_draw_camera_pose(
            sat_pose_img,
            (context_uv[0, 0].item(), context_uv[0, 1].item(), context_r[0].item()),
            color=(0, 255, 0),
        )
        if context_uv.shape[0] > 1:
            cv2_draw_camera_pose(
                sat_pose_img,
                (context_uv[1, 0].item(), context_uv[1, 1].item(), context_r[1].item()),
                color=(0, 0, 255),
            )
        Image.fromarray(sat_pose_img).save("scratch/test_tandt_sat_pose.jpg")

        # Step 2 debug: project sparse depth points into BEV and render reusable outputs.
        bev_outputs = render_bev_projected_depth_visualizations(
            sat_img_rgb=sat_img,
            context_intrinsics_b33=batch["context"]["intrinsics_b33"][0],
            context_depth_bhw1=batch["context"]["depth_bhw1"][0],
            context_extrinsics_pre_norm_b44=batch["meta"]["context_extrinsics_pre_norm_b44"][0],
            context_uv_b2=batch["meta"]["context_uv"][0],
            context_r_b=batch["meta"]["context_r"][0],
            pixels_per_meter=float(batch["meta"]["pixels_per_meter"].reshape(-1)[0].item()),
            meta_scale=batch["scale"],
            context_sky_mask_bhw1=batch["context"]["sky_mask_bhw1"][0],
            viz_point_radius=max(int(args.viz_point_radius), 0),
            sample_step=4,
        )

        stats = bev_outputs["stats"]
        print("BEV projection counts per context camera:")
        for cam_idx, (sampled_n, inside_n) in enumerate(
            zip(stats["sampled_by_camera"], stats["inside_by_camera"])
        ):
            ratio = 100.0 * inside_n / max(sampled_n, 1)
            print(
                f"  cam {cam_idx}: sampled_valid={sampled_n}, inside_bev={inside_n} ({ratio:.2f}%)"
            )
        print(
            f"BEV visible pixels after accumulation: {stats['bev_visible_count']}/{stats['bev_total_count']} "
            f"({100.0 * stats['bev_visible_count'] / max(stats['bev_total_count'], 1):.3f}%)"
        )

        cv2.imwrite(
            "scratch/test_tandt_bev_projected_depth.png", bev_outputs["bev_projected_depth"]
        )
        cv2.imwrite(
            "scratch/test_tandt_bev_depth_sat_overlay.png", bev_outputs["bev_depth_sat_overlay"]
        )
        cv2.imwrite(
            "scratch/test_tandt_bev_projected_depth_with_poses_and_cam_points.png",
            bev_outputs["bev_projected_depth_with_poses_and_cam_points"],
        )

        quit()
