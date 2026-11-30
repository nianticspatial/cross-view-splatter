import abc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms as tvf
import torchvision.transforms.functional as F
from einops import rearrange
from PIL import Image
from torch.utils.data import IterableDataset
from torchvision.transforms import InterpolationMode

from osmsplat.datasets.view_sampler import ViewSampler, ViewSamplerCfg
from osmsplat.misc.cam_utils import camera_normalization
from osmsplat.utils.geometry import (
    normalize_camera_extrinsics_and_points_batch,
    unproject_depth_map_to_point_map,
)
from osmsplat.utils.normals import NormalGenerator, two_d_normal_from_depth


@dataclass
class BaseDatasetCfg:
    view_sampler: ViewSamplerCfg
    root: Path
    name: str = "base_dataset"
    overfit_to_scene: str | None = None
    input_image_shape: tuple[int, int] = (518, 518)  # todo, maybe change to int
    use_gps: bool = False
    load_depth: bool = True
    keep_metric: bool = False  # if True, keep metric scale
    cameras_are_circular: bool = False
    debug_mode: bool = False


class BaseIterableDataset(IterableDataset):
    cfg: BaseDatasetCfg
    view_sampler: ViewSampler

    # Satellite imagery providers, in order of preference. Folder names produced by
    # scripts/data/fetch_satellite.py are "<provider>_<extent>m_<ppm>ppm".
    SATELLITE_PROVIDERS = ("google", "arcgis", "microsoft")

    @classmethod
    def find_satellite_image(cls, base_dir: Path, filename: str, spec: str) -> Optional[Path]:
        """Return the first existing ``<base_dir>/<provider>_<spec>/<filename>`` or None."""
        for provider in cls.SATELLITE_PROVIDERS:
            candidate = Path(base_dir) / f"{provider}_{spec}" / filename
            if candidate.exists():
                return candidate
        return None

    def __init__(
        self,
        cfg: BaseDatasetCfg,
        stage: str,
        view_sampler: ViewSampler,
        shuffle_train: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.shuffle_train = shuffle_train
        self.input_image_shape = cfg.input_image_shape

        if hasattr(cfg, "get"):
            self.debug_mode = bool(cfg.get("debug_mode", False))
        else:
            self.debug_mode = bool(getattr(cfg, "debug_mode", False))

        self.root = Path(cfg.root)

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root {self.cfg.root} does not exist.")

        # Used to convert uint8 formats to float32 tensors
        self.to_tensor = tvf.ToTensor()

        self.normal_generator = NormalGenerator()

        self.samples = []
        self._build_samples()

    @staticmethod
    def resize_and_square_crop(
        image: Image.Image | np.ndarray, intrinsics: np.ndarray, resolution: int
    ) -> Tuple[Image.Image, np.ndarray]:
        """Resize and crop an image or a depth map to a square (518*518) resolution while updating the camera intrinsics."""

        if isinstance(image, Image.Image):
            original_width, original_height = image.size
        elif isinstance(image, np.ndarray):
            original_height, original_width = image.shape[:2]
        else:
            raise TypeError("Image must be a PIL Image or a numpy array.")

        scale_ratio = resolution / min(original_width, original_height)
        scaled_width = int(round(original_width * scale_ratio))
        scaled_height = int(round(original_height * scale_ratio))

        if isinstance(image, Image.Image):
            resized_image = image.resize((scaled_width, scaled_height), Image.Resampling.BICUBIC)
        elif isinstance(image, np.ndarray):
            resized_image = cv2.resize(
                image, dsize=(scaled_width, scaled_height), interpolation=cv2.INTER_NEAREST
            )

        crop_x_start = (scaled_width - resolution) // 2
        crop_y_start = (scaled_height - resolution) // 2
        crop_box = (
            crop_x_start,
            crop_y_start,
            crop_x_start + resolution,
            crop_y_start + resolution,
        )
        if isinstance(image, Image.Image):
            cropped_image = resized_image.crop(crop_box)
        elif isinstance(image, np.ndarray):
            cropped_image = resized_image[
                crop_y_start : crop_y_start + resolution, crop_x_start : crop_x_start + resolution
            ]

        if intrinsics is None:
            return cropped_image, None
        updated_intrinsics = intrinsics.copy()
        updated_intrinsics[0, :] *= scale_ratio
        updated_intrinsics[1, :] *= scale_ratio
        updated_intrinsics[0, 2] -= crop_x_start
        updated_intrinsics[1, 2] -= crop_y_start
        return cropped_image, updated_intrinsics

    @staticmethod
    def resize_and_rectangular_crop(
        image: Image.Image | np.ndarray, intrinsics: np.ndarray, resolution: int, mode="crop"
    ) -> Tuple[Image.Image, np.ndarray]:
        """Resize and crop an image or a depth map to a rectangular resolution where width == resolution, and height is anything, while updating the camera intrinsics."""

        if isinstance(image, Image.Image):
            width, height = image.size
        elif isinstance(image, np.ndarray):
            height, width = image.shape[:2]
        else:
            raise TypeError("Image must be a PIL Image or a numpy array.")

        target_size = resolution

        if mode == "pad":
            # Make the largest dimension 518px while maintaining aspect ratio
            if width >= height:
                new_width = target_size
                new_height = round(height * (new_width / width) / 14) * 14  # Make divisible by 14
            else:
                new_height = target_size
                new_width = round(width * (new_height / height) / 14) * 14  # Make divisible by 14
        else:  # mode == "crop"
            # Original behavior: set width to 518px
            new_width = target_size
            # Calculate height maintaining aspect ratio, divisible by 14
            new_height = round(height * (new_width / width) / 14) * 14

        if isinstance(image, Image.Image):
            resized_image = image.resize((new_width, new_height), Image.Resampling.BICUBIC)
        elif isinstance(image, np.ndarray):
            resized_image = cv2.resize(
                image,
                dsize=(new_width, new_height),
                interpolation=cv2.INTER_NEAREST,  # TODO check if interpolation could be cv2.INTER_LANCZOS4
            )

        y_offset = 0
        if new_height > target_size:
            start_y = (new_height - target_size) // 2
            if isinstance(resized_image, Image.Image):
                resized_image = resized_image.crop((0, start_y, new_width, start_y + target_size))
            else:  # HW or HWC numpy array: crop rows
                resized_image = resized_image[start_y : start_y + target_size]
            y_offset = start_y

        # intrinsics
        scale_ratio = new_width / width

        if intrinsics is None:
            return resized_image, None
        updated_intrinsics = intrinsics.copy()
        updated_intrinsics[0, :] *= scale_ratio  # fx
        updated_intrinsics[1, :] *= scale_ratio  # fy
        updated_intrinsics[1, 2] -= y_offset  # Subtract the vertical offset from cy

        return resized_image, updated_intrinsics

    @staticmethod
    def align_satellite(
        sat_map: Image.Image,
        heading: float,  # radians
        shift_u: float = 0,
        shift_v: float = 0,
    ) -> Image.Image:
        """Aligns the satellite map to the camera view. Note, we use uv coordinates.

        Args:
            sat_map: The satellite map image.
            heading: In Radians, the gt heading angle to align to. From East axis.
            shift_u: (Optional) Horizontal shift in pixels to apply to the satellite map.
            shift_v: (Optional) Vertical shift in pixels to apply to the satellite map.
        Returns:
            The aligned satellite map.
        """

        if isinstance(sat_map, Image.Image):
            sat_map = sat_map.rotate(
                -heading / np.pi * 180, resample=Image.BICUBIC
            )  # convert radians to degrees for PIL rotation

            if shift_u > 0 or shift_v > 0:
                sat_map = sat_map.transform(
                    sat_map.size,
                    Image.AFFINE,
                    (1, 0, shift_u, 0, 1, shift_v),
                    resample=Image.BICUBIC,
                )
        elif isinstance(sat_map, torch.Tensor):
            sat_map = F.rotate(
                sat_map,
                angle=float(-heading / np.pi * 180),
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            if shift_u != 0 or shift_v != 0:
                sat_map = F.affine(
                    sat_map,
                    angle=0,
                    translate=(shift_u, shift_v),
                    scale=1.0,
                    shear=[0.0, 0.0],
                    interpolation=InterpolationMode.BILINEAR,
                    fill=0,
                )
        else:
            raise TypeError("sat_map must be a PIL Image or a torch Tensor.")

        return sat_map

    @staticmethod
    def augment_satellite(
        sat_map: Image.Image,
        shift_u: float = 0.0,
        shift_v: float = 0.0,
        theta: float = 0.0,  # radians
    ) -> Image.Image:
        """Satellite augmentation by shifting and rotating the image. Note, we use uv coordinates.
        Args:
            sat_map: The satellite map image.
            shift_u: Horizontal shift in pixels.
            shift_v: Vertical shift in pixels.
            theta: In Radians, rotation angle.
        Returns:
            The augmented satellite map.
        """
        sat_map = sat_map.transform(
            sat_map.size, Image.AFFINE, (1, 0, shift_u, 0, 1, shift_v), resample=Image.BICUBIC
        )
        sat_map = sat_map.rotate(
            theta / np.pi * 180,
        )
        return sat_map

    @staticmethod
    def _scene_normalization(
        extrinsics,
        intrinsics,
        depth_maps,
        max_avg_scale=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Normalize GT coordinate frame by the average scale of world points"""
        extrinsics = rearrange(
            torch.linalg.inv(extrinsics), "(b v) four_1 four_2-> b v four_1 four_2", b=1
        )  # vggt uses w2c poses in processing
        intrinsics = rearrange(intrinsics, "(b v) three_1 three_2 -> b v three_1 three_2", b=1)
        depth_maps = rearrange(depth_maps, "(b v) h w one -> b v h w one", b=1)

        world_points = unproject_depth_map_to_point_map(
            depth_map=rearrange(depth_maps, "b v h w one -> (b v) h w one"),
            intrinsics_cam=rearrange(
                intrinsics, "b v three_one three_two -> (b v) three_one three_two"
            ),
            extrinsics_cam=rearrange(
                extrinsics, "b v four_one four_two -> (b v) four_one four_two"
            ),
        )

        world_points = torch.from_numpy(world_points).float()
        world_points = rearrange(
            world_points, "(b v) h w c -> b v h w c", b=1, v=world_points.shape[0]
        )

        normalized_extrinsics, _, normalized_world_points, normalized_depths, scale = (
            normalize_camera_extrinsics_and_points_batch(
                extrinsics=extrinsics,
                world_points=world_points,
                depths=depth_maps.squeeze(-1),
                point_masks=depth_maps.squeeze(-1) > 0.01,
                max_avg_scale=max_avg_scale,
            )
        )
        normalized_extrinsics = torch.linalg.inv(normalized_extrinsics)[
            0
        ]  # convert back to c2w poses
        intrinsics = intrinsics[0]
        normalized_depths = rearrange(normalized_depths, "b v h w -> (b v) h w").unsqueeze(-1)

        return (normalized_extrinsics, normalized_depths, scale)

    def _load_image(self, image_path: str) -> np.ndarray:
        img = np.array(Image.open(image_path))
        return self.to_tensor(img).float()

    def _load_normals(
        self,
        depths_bhw1: torch.Tensor,
        intrinsics_b33: Optional[torch.Tensor],
        two_d_normal: bool = False,
    ) -> torch.Tensor:
        assert depths_bhw1.ndim == 4 and depths_bhw1.shape[-1] == 1

        h, w = depths_bhw1.shape[1:3]
        depths_b1hw = rearrange(depths_bhw1, "b h w one -> b one h w ")

        if not two_d_normal:
            assert intrinsics_b33 is not None, "Intrinsics must be provided to compute 3D normals."
            assert intrinsics_b33.ndim == 3 and intrinsics_b33.shape[1:] == (3, 3)

            # to homogeneous intrinsics
            intrinsics_b44 = torch.eye(4).unsqueeze(0).repeat(depths_b1hw.shape[0], 1, 1)
            intrinsics_b44[:, :3, :3] = intrinsics_b33

            normals_b3hw = self.normal_generator(
                depths_b1hw, torch.linalg.inv(intrinsics_b44), h, w
            )
        else:
            # 2D normals from depth map gradients
            normals_b3hw = two_d_normal_from_depth(depths_b1hw)

        return normals_b3hw

    @abc.abstractmethod
    def _load_depth(self, depth_path: Path) -> np.ndarray:
        """(Abstract) Loads a depth map from the given path."""
        raise NotImplementedError

    @staticmethod
    def shuffle(lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]

    @abc.abstractmethod
    def _build_samples(self):
        """(Abstract) Implemented by child class to build the list of sample keys."""
        raise NotImplementedError

    @abc.abstractmethod
    def _load_data_for_viewsampler(self, scene: str) -> Tuple[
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
        raise NotImplementedError

    @abc.abstractmethod
    def _get_satellite(
        self, scene: str
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Dict]]:
        """(Abstract) Returns the OSM satellite image and its metadata for a given scene.
        Returns:
            - osm_image: OSM image as a numpy array.
            - satellite_image: Satellite image as a numpy array.
            - metadata: Additional metadata dict about the satellite image.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def __iter__(self):
        """(Abstract) Returns an iterator over the dataset."""
        raise NotImplementedError

    @staticmethod
    def _relative_pose(extrinsics: list) -> torch.Tensor:
        pivot = extrinsics[0:1].clone()
        extrinsics = camera_normalization(pivot, extrinsics)
        return extrinsics
