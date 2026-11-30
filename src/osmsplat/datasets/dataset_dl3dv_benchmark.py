import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as f
from jaxtyping import Float
from PIL import Image
from scipy.spatial.transform import Rotation
from torch import Tensor
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm

from osmsplat.datasets.base_iterable_dataset import BaseDatasetCfg, BaseIterableDataset
from osmsplat.datasets.utils.dl3dv_colmap_utils import (
    read_cameras_binary,
)
from osmsplat.datasets.utils.dl3dv_colmap_utils import (
    read_images_poses_only_binary as read_images_binary,
)
from osmsplat.datasets.view_sampler import ViewSampler
from osmsplat.misc.cam_utils import camera_normalization

logger = logging.getLogger("osmsplat.datasets.dl3dv_benchmark")
logger.setLevel(logging.INFO)

_ENU_T_CV = np.linalg.inv(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]))


@dataclass
class DatasetDL3DVBenchmarkCfg(BaseDatasetCfg):
    name: str = "dl3dv_benchmark"
    relative_pose: bool = True
    root: str = "./datasets/DL3DV-Benchmark/"
    use_gps: bool = True


class DatasetDL3DVBenchmark(BaseIterableDataset):
    cfg: DatasetDL3DVBenchmarkCfg
    """Dataloader for the georeferenced DL3DV-Benchmark scenes (see docs/DATASETS.md).

    Expects under ``cfg.root`` (``$OSMSPLAT_DATA_ROOT/DL3DV-Benchmark``):
        dl3dv_point_cloud_transform_enu.json                      COLMAP -> ENU alignment per scene
        DL3DV-10K-Benchmark_localizable/<hash>/gaussian_splat/    images_4/, sparse/0/, sparse_depth_maps/
        sky_masks/<hash>/*.png
        zenith/<provider>_1024m_2ppm/<hash>/<provider>_1024m_2ppm.png   (fetch_satellite.py dl3dv)

    Camera poses come from the COLMAP model; the published ENU transform is applied after the axis
    change ``_ENU_T_CV``. Sampling of context/target views is delegated to the configured ViewSampler.
    """

    def __init__(
        self,
        cfg: DatasetDL3DVBenchmarkCfg,
        stage: Literal["test"],
        view_sampler: ViewSampler = None,
        shuffle_train: bool = False,
    ) -> None:
        self.cfg = cfg
        self.root = Path(cfg.root)
        self.metadata_filepath = self.root / "dl3dv_point_cloud_transform_enu.json"

        self.input_image_shape = cfg.input_image_shape
        self.stage = stage
        self.shuffle_train = shuffle_train

        self.map_extent_meters = 224
        super().__init__(cfg, stage, view_sampler)

    def _get_terrain_map(self, pano_path: Path, heading: float, shifts) -> Optional[np.ndarray]:
        return None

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
        self,
        scene_id: str,
        timestamp: int,
        extrinsics: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        """Loads, transforms, and rotates the satellite view for each ground camera."""

        # Construct the path to the single satellite image for the log
        # Assumes config format: satellite_configs: [{"name": "satellite_view_name"}]
        scene_id = str(scene_id).lower()
        # Canonical layout written by scripts/data/fetch_satellite.py:
        #   <root>/zenith/<provider>_1024m_2ppm/<scene>/<provider>_1024m_2ppm.png  (1024x1024 px, 2 px/m)
        candidates = [
            self.root / "zenith" / f"{p}_1024m_2ppm" / scene_id / f"{p}_1024m_2ppm.png"
            for p in self.SATELLITE_PROVIDERS
        ]
        # Legacy layouts used for the paper experiments
        candidates += [
            self.root / "zenith" / "google_128m_4ppm" / scene_id / "google_1024m_2ppm.png",
            self.root / "zenith" / "arcgis_512m_2ppm" / scene_id / "arcgis_512m_2ppm.png",
        ]
        # first existing candidate with the expected 1024x1024 (2 px/m) size wins
        satellite, _satellite_path = None, None
        for candidate in candidates:
            if candidate.exists():
                img = Image.open(candidate)
                if img.size == (1024, 1024):
                    satellite, _satellite_path = img, candidate
                    break
                logger.warning(
                    f"Skipping satellite image {candidate} with size {img.size} != (1024, 1024)"
                )

        if satellite is None:
            raise FileNotFoundError(
                f"No 1024x1024 satellite raster for scene {scene_id} under {self.root / 'zenith'} "
                "(expected <provider>_1024m_2ppm/<scene>/<provider>_1024m_2ppm.png). Fetch it with "
                "`python scripts/data/fetch_satellite.py dl3dv`."
            )

        # Load the single satellite image for the entire scene
        ppm = None
        if satellite is not None:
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

            img = np.array(satellite)
            # cv2_draw_camera_pose(img, (satellite.shape[1] / 2, satellite.shape[0] / 2, np.pi / 2))
            # img = Image.fromarray(img).convert("RGB").save(f"scratch/dl3dv/{scene_id}_test_dl3dv_cropped_sat.jpg")
        if satellite is not None:
            satellite = np.array(satellite)[..., :3]
            satellite = self.to_tensor(satellite)
        return satellite, ppm

    def _load_metadata(self):
        """Loads the scene metadata JSON file."""
        logger.info(f"Loading metadata from {self.metadata_filepath}")
        with open(self.metadata_filepath, "r") as f:
            metadata_list = json.load(f)

        self.metadata = {}
        for item in metadata_list:
            scene_name = item["fields"]["name"]

            transform = item["fields"]["transform"]

            # Create the 4x4 similarity transform matrix: enucolmap_T_enu
            # p_enu = S * R * p_colmap + T
            quat = transform["rotation"]
            # Scipy expects quaternion in (x, y, z, w) format
            r = Rotation.from_quat([quat["_x"], quat["_y"], quat["_z"], quat["_w"]])
            rotation_matrix = r.as_matrix()

            translation_vector = np.array(
                [
                    transform["translation"]["x"],
                    transform["translation"]["y"],
                    transform["translation"]["z"],
                ]
            )

            scale = transform["scale"]["x"]  # Assuming uniform scaling

            enucolmap_T_enu = np.eye(4)
            enucolmap_T_enu[:3, :3] = scale * rotation_matrix
            enucolmap_T_enu[:3, 3] = translation_vector

            self.metadata[scene_name] = {
                "latitude": item["fields"]["latitude"],
                "longitude": item["fields"]["longitude"],
                "enucolmap_T_enu": torch.from_numpy(enucolmap_T_enu).float(),
                "scale": scale,
            }
        logger.info(f"Loaded metadata for {len(self.metadata)} scenes.")

    def _build_samples(self):
        """Scan DL3DV benchmark directory for scenes and frames.
        Pre-loads COLMAP data and caches timestamps to avoid repeated file I/O.
        """
        """Pre-loads COLMAP data and caches timestamps to avoid repeated file I/O."""

        self.scenes = sorted(
            [
                d.name
                for d in (self.root / "DL3DV-10K-Benchmark_localizable").iterdir()
                if d.is_dir() and d.name != ".cache"
            ]
        )
        self._load_metadata()

        self.colmap_data = {}
        self.timestamp_cache = {}  # **CHANGE**: Initialize timestamp cache

        for scene_id in tqdm(self.scenes, desc="Loading DL3DV Benchmark COLMAP data"):
            scene_dir = self.root / "DL3DV-10K-Benchmark_localizable" / scene_id
            if not scene_dir.is_dir():
                logger.warning(f"Scene directory not found for scene {scene_id}. Skipping.")
                continue

            if self.scenes is not None and scene_id not in self.scenes:
                continue
            if scene_id not in self.metadata:
                logger.warning(f"Metadata not found for scene {scene_id}. Skipping.")
                continue

            sparse_dir = scene_dir / "gaussian_splat" / "sparse" / "0"
            if not sparse_dir.exists():
                logger.warning(
                    f"Sparse COLMAP directory not found for scene {sparse_dir}. Skipping."
                )
                continue

            cameras = read_cameras_binary(sparse_dir / "cameras.bin")
            images = read_images_binary(sparse_dir / "images.bin")

            name_to_id = {img.name: img_id for img_id, img in images.items()}
            id_to_name = {img_id: img.name for img_id, img in images.items()}

            self.colmap_data[scene_id] = {
                "cameras": cameras,
                "images": images,
                "name_to_id": name_to_id,
                "id_to_name": id_to_name,
            }

            # **CHANGE**: Populate the timestamp cache for this log_id
            image_names = name_to_id.keys()
            timestamps = sorted([int(name.split("_")[1].split(".")[0]) for name in image_names])
            self.timestamp_cache[scene_id] = timestamps

        logger.info(
            f"Pre-loaded COLMAP data and cached timestamps for {len(self.colmap_data)} scenes."
        )

    def _load_data_for_viewsampler(self, scene: str) -> Tuple[
        List[str],  # image_filepaths
        List[torch.Tensor],  # camera_to_worlds
        List[torch.Tensor],  # intrinsics
        List[str],  # sky_mask_filepaths
    ]:
        """
        WARNING: intrinsics are normalized.
        """
        scene_dir = self.root / "DL3DV-10K-Benchmark_localizable" / scene
        rgb_dir = scene_dir / "gaussian_splat" / "images_4"
        sky_mask_dir = self.root / "sky_masks" / scene

        image_filepaths: List[str] = []
        norm_intrinsics_33s: List[torch.Tensor] = []
        camera_to_worlds_44s: List[torch.Tensor] = []
        sky_mask_filepaths: List[str] = []

        rgb_paths = sorted([f for f in rgb_dir.iterdir() if f.suffix == ".png"])
        depth_filepaths: List[str] = []

        for rgb_path in rgb_paths:
            scene_data = self.colmap_data[scene]
            basename = rgb_path.stem
            image_id = None
            try:
                image_id = scene_data["name_to_id"][f"{basename}.png"]
            except KeyError:
                continue

            image_filepaths.append(str(rgb_path))

            sky_mask_path = sky_mask_dir / f"{basename}.png"
            sky_mask_filepaths.append(str(sky_mask_path))

            image_record = scene_data["images"][image_id]
            camera_record = scene_data["cameras"][image_record.camera_id]

            fx, fy, cx, cy = camera_record.params
            camera_width, camera_height = camera_record.width, camera_record.height
            scale_x = 1 / camera_width
            scale_y = 1 / camera_height

            norm_intrinsics_33 = torch.tensor(
                [[scale_x * fx, 0, scale_x * cx], [0, scale_y * fy, scale_y * cy], [0, 0, 1]],
                dtype=torch.float32,
            )
            norm_intrinsics_33s.append(norm_intrinsics_33)

            qvec = image_record.qvec
            tvec = image_record.tvec

            # COLMAP R is c_R_w, t is c_t_w
            # We need w_T_c, where w_T_c = [w_R_c, w_t_c]
            # w_R_c = (c_R_w).T
            # w_t_c = -(c_R_w).T @ c_t_w
            rotation = Rotation.from_quat(
                [qvec[1], qvec[2], qvec[3], qvec[0]]
            ).as_matrix()  # (x,y,z,w)
            camera_to_opencv_world_44 = np.eye(4, dtype=np.float32)
            camera_to_opencv_world_44[:3, :3] = rotation.T
            camera_to_opencv_world_44[:3, 3] = -rotation.T @ tvec

            enucolmap_T_enu = self.metadata[scene]["enucolmap_T_enu"].numpy()
            camera_to_world_44 = (
                enucolmap_T_enu @ np.linalg.inv(_ENU_T_CV) @ camera_to_opencv_world_44
            )
            camera_to_world_44 = torch.from_numpy(camera_to_world_44).float()

            # cam_data["intrinsic"]: 3x3, cam_data["pose"]: 4x4 (assumed c2w)

            camera_to_worlds_44s.append(camera_to_world_44)

            depth_pth = scene_dir / "gaussian_splat" / "sparse_depth_maps" / f"{basename}.npy"
            depth_filepaths.append(str(depth_pth))

        missing_depths = [p for p in depth_filepaths if not Path(p).exists()]
        if missing_depths:
            raise FileNotFoundError(
                f"Scene {scene}: {len(missing_depths)} sparse depth maps missing, e.g. "
                f"{missing_depths[0]}. Generate them with "
                "`python -m osmsplat.datasets.utils.colmap_utils` (see docs/DATASETS.md)."
            )

        return (
            image_filepaths,
            camera_to_worlds_44s,
            norm_intrinsics_33s,
            sky_mask_filepaths,
            depth_filepaths,
        )

    def _load_depth(self, depth_filepath: Path) -> torch.Tensor:
        depth = np.load(depth_filepath)
        depth = self.to_tensor(depth).permute(1, 2, 0)
        return depth

    def __iter__(self):
        while True:
            if self.stage != "test":
                if self.cfg.overfit_to_scene is not None:
                    scene = self.cfg.overfit_to_scene
                else:
                    scenes = self.shuffle(self.scenes) if self.shuffle_train else self.scenes
                    scene = np.random.choice(scenes)
                if self.debug_mode:
                    scene = "54bf355ca7e08ed1bc86f5772e564ac0f92981ca25dab24d86b694e915fc4c43"
                    # scene = "54bf355ca7e08ed1bc86f5772e564ac0f92981ca25dab24d86b694e915fc4c43"
            else:
                # Test: iterate all scenes sequentially, return all frames as context
                if not hasattr(self, "scene_iter"):
                    self.scene_iter = iter(self.scenes)
                try:
                    scene = next(self.scene_iter)
                except StopIteration:
                    logger.info("No more samples left in the dataset.")
                    return

                if self.debug_mode:
                    # scene = "4ae797d07b6d1644c9db6919c8cc8c0d28d72be45108ac7a3abf8dc21b599d83"
                    # scene = "ff592398657b3dfe94153332861985194a3e3c9d199c4a3a27a0ce4038e81ade"
                    # scene = "165f5af8bfe32f70595a1c9393a6e442acf7af019998275144f605b89a306557"
                    # scene = "d3812aad538261e7f73c75762ff55f23b468bcc76f376d52ac86ca6cf3c44b4b"
                    # scene = "0a485338bbdaf19ba9090b874bb36ef0599a9c9a475a382c22903cf5981c6ea6"
                    # scene = "5a69d1027b477be4d2933b765723d57b272e0ace96be7885306464d54aa2c038"
                    scene = "54bf355ca7e08ed1bc86f5772e564ac0f92981ca25dab24d86b694e915fc4c43"

            (
                image_filepaths,
                camera_to_worlds_44s,
                norm_intrinsics_33s,
                sky_mask_filepaths,
                depth_filepaths,
            ) = self._load_data_for_viewsampler(scene)
            camera_to_worlds_b44 = torch.stack(camera_to_worlds_44s).to(torch.float32)
            norm_intrinsics_b33 = torch.stack(norm_intrinsics_33s).to(torch.float32)

            try:
                if not self.debug_mode:
                    out = self.view_sampler.sample(
                        scene,
                        camera_to_worlds_b44,
                        norm_intrinsics_b33,
                    )
                    context_indices = out[0]
                    target_indices = out[1]
                # debug, use fixed indices
                if self.debug_mode:
                    # context_indices = torch.tensor(
                    #     [135, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=torch.int64
                    # )
                    context_indices = torch.tensor(
                        range(0, len(image_filepaths), 5), dtype=torch.int64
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
            out_fnames: List[str] = []
            out_sky_masks: List[torch.Tensor] = []

            out_depth_maps: List[torch.Tensor] = []

            for idx in indices:
                idx_i = idx.item()
                out_fnames.append(Path(image_filepaths[idx_i]).stem)

                img = self._load_image(image_filepaths[idx_i])
                norm_K = norm_intrinsics_b33[idx_i]
                K = norm_K.clone()
                K[0] *= img.shape[-1]
                K[1] *= img.shape[-2]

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

                sky_mask_hw = (~(torch.tensor(processed_sky_mask) > 127)).bool().squeeze()
                sky_mask = sky_mask_hw[..., None].float()
                out_images.append(img)
                out_extrinsics.append(pose)
                out_intrinsics.append(K)
                out_sky_masks.append(sky_mask)

                depthmap = self._load_depth(
                    Path(depth_filepaths[idx_i]),
                )
                scale = self.metadata[scene]["scale"]
                depthmap = depthmap * scale
                depthmap, _ = self.resize_and_square_crop(
                    depthmap.numpy(), None, self.input_image_shape[0]
                )
                depthmap = self.to_tensor(depthmap).float().permute(1, 2, 0)
                out_depth_maps.append(depthmap)

            out_images = torch.stack(out_images, dim=0)
            out_extrinsics = torch.stack(out_extrinsics, dim=0)
            out_intrinsics = torch.stack(out_intrinsics, dim=0)
            out_sky_masks = torch.stack(out_sky_masks, dim=0)
            out_depth_maps = torch.stack(out_depth_maps, dim=0)

            # get satellite
            if self.cfg.use_gps:
                context_frame_path = image_filepaths[context_indices[0].item()]
                timestamp = int(Path(context_frame_path).stem.split("_")[1].split(".")[0])
                sat, pixels_per_meter = self._get_satellite(scene, timestamp, out_extrinsics)
                pre_norm_context_extrinsics = out_extrinsics[:num_context_frames].clone()

            if self.cfg.relative_pose:
                pivot = out_extrinsics[0:1].clone()
                out_extrinsics = camera_normalization(pivot, out_extrinsics)

            # VGGT style scene normalization
            scale = 1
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
                    "depth_bhw1": out_depth_maps[:num_context_frames],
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
                    "depth_bhw1": out_depth_maps[num_context_frames:],
                    "image_b3hw": out_images[num_context_frames:],
                    "index": target_indices,
                    "fname": out_fnames[num_context_frames:],
                    "sky_mask_bhw1": out_sky_masks[num_context_frames:],
                    "valid_mask_bhw1": torch.ones_like(out_sky_masks[num_context_frames:]),
                },
                "scene": scene,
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

                # Build context UV/heading to match the aligned satellite map:
                # first context view at image center, facing North.
                uv_theta = self.pose_to_uv_heading(pre_norm_context_extrinsics)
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

                # DL3DV uses enucolmap_T_enu which has no scale in rotation, so 1.0.
                # Extra debug metadata used by the __main__ visualization.
                example["meta"]["context_extrinsics_pre_norm_b44"] = pre_norm_context_extrinsics

            yield example


if __name__ == "__main__":
    # Minimal smoke test
    import argparse

    from PIL import Image
    from torchvision.transforms.functional import to_pil_image

    from osmsplat.datasets.view_sampler.view_sampler_evaluation import (
        ViewSamplerEvaluation,
        ViewSamplerEvaluationCfg,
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
        default=os.path.join(os.environ.get("OSMSPLAT_DATA_ROOT", "./datasets"), "DL3DV-Benchmark"),
    )
    parser.add_argument("--index-path", type=str, default="assets/dl3dv_ideal_sweep_22_15.json")
    parser.add_argument("--num-context-views", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--debug-mode", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    view_cfg = ViewSamplerEvaluationCfg(
        name="evaluation",
        index_path=args.index_path,
        num_context_views=args.num_context_views,
    )
    view_sampler = ViewSamplerEvaluation(
        cfg=view_cfg,
        stage=None,
        is_overfitting=False,
        step_tracker=None,
        cameras_are_circular=False,
    )

    cfg = DatasetDL3DVBenchmarkCfg(
        root=args.root,
        input_image_shape=(518, 518),
        view_sampler=view_cfg,
        debug_mode=args.debug_mode,
        overfit_to_scene="0bfdd020cf475b9c68e4b469d1d1a2d0cad303eefe8b78fb2307855afdaac8be",
    )

    dataset = DatasetDL3DVBenchmark(
        cfg, stage="train", view_sampler=view_sampler, shuffle_train=True
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    for batch in dataloader:
        scene = batch["scene"][0]
        print("scene:", scene)
        print("context image shape:", batch["context"]["image_b3hw"].shape)
        print("sat shape:", batch["meta"]["sat"].shape)

        save_image(batch["context"]["image_b3hw"][0], f"scratch/dl3dv/{scene}_context.jpg")

        depth = batch["context"]["depth_bhw1"][0]
        img = batch["context"]["image_b3hw"][0]
        overlay = 0.1 * img + 0.9 * vis_depth_map(depth)
        save_image(overlay, f"scratch/dl3dv/{scene}_context_depth_overlay.jpg")

        sat = batch["meta"]["sat"][0]
        context_uv = batch["meta"]["context_uv"][0]
        context_r = batch["meta"]["context_r"][0]
        print("context_uv/context_r:", context_uv, context_r)

        sat_img = np.array(to_pil_image(sat[0].float()))
        for i in range(context_uv.shape[0]):
            color = (0, 255, 0) if i == 0 else (0, 0, 255)
            cv2_draw_camera_pose(
                sat_img,
                (context_uv[i, 0].item(), context_uv[i, 1].item(), context_r[i].item()),
                color=color,
            )
        Image.fromarray(sat_img).save(f"scratch/dl3dv/{scene}_sat_pose.jpg")

        bev_outputs = render_bev_projected_depth_visualizations(
            sat_img_rgb=sat_img,
            context_intrinsics_b33=batch["context"]["intrinsics_b33"][0],
            context_depth_bhw1=batch["context"]["depth_bhw1"][0],
            context_extrinsics_pre_norm_b44=batch["meta"]["context_extrinsics_pre_norm_b44"][0],
            context_uv_b2=batch["meta"]["context_uv"][0],
            context_r_b=batch["meta"]["context_r"][0],
            pixels_per_meter=float(batch["meta"]["pixels_per_meter"].reshape(-1)[0].item()),
            meta_scale=batch["scale"],
            context_sky_mask_bhw1=None,
            viz_point_radius=0,
            sample_step=4,
        )

        cv2.imwrite(
            f"scratch/dl3dv/{scene}_bev_projected_depth.png", bev_outputs["bev_projected_depth"]
        )
        cv2.imwrite(
            f"scratch/dl3dv/{scene}_bev_projected_depth_with_poses_and_cam_points.png",
            bev_outputs["bev_projected_depth_with_poses_and_cam_points"],
        )
        cv2.imwrite(
            f"scratch/dl3dv/{scene}_bev_depth_sat_overlay.png", bev_outputs["bev_depth_sat_overlay"]
        )

        break
