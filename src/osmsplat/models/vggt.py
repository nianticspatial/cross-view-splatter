# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import math
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional

import numpy as np
import torch
import torch.amp
import torch.nn as nn
from einops import rearrange
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.profilers import PassThroughProfiler, Profiler
from PIL import Image
from tabulate import tabulate
from torch import Tensor
from torchvision.transforms.functional import to_pil_image

from osmsplat.evaluation.depth_metrics import compute_depth_metrics
from osmsplat.evaluation.metrics import (
    compute_lpips,
    compute_psnr,
    compute_r_error,
    compute_ssim,
    compute_uv_error,
)
from osmsplat.gaussian_splatting import (
    GaussianCfg,
    Gaussians,
)
from osmsplat.gaussian_splatting.gaussian_adapter import (
    GaussianAdapter,
    GaussianTerrainDepthAdapter,
)
from osmsplat.gaussian_splatting.gaussian_render import (
    GaussianRenderer,
    GaussianRenderOutput,
)
from osmsplat.heads.camera_head import CameraHead
from osmsplat.heads.dpt_head import DPTHead
from osmsplat.heads.gs_head import GSHead
from osmsplat.heads.sat_camera_head import SatCameraHead, SatCameraHeadConfig
from osmsplat.heads.scale_head import ScaleHead
from osmsplat.misc.image_io import confidence_map, prep_image, save_image, vis_depth_map
from osmsplat.misc.log_utils import visualize_combined
from osmsplat.models.backbone.vggt_aggregator import Aggregator, AggregatorConfig
from osmsplat.models.backbone.vggt_aggregator_sat import (
    AggregatorSat,
    AggregatorSatConfig,
)
from osmsplat.utils.pose_enc import (
    extri_intri_to_pose_encoding,
    pose_encoding_to_extri_intri,
)
from osmsplat.utils.torch_geometry import (
    unproject_depth_map_to_point_map,
)
from osmsplat.visualization.debug_vis import (
    visualize_debug_cameras,
    visualize_debug_model_output,
    visualize_debug_terrain_output,
    visualize_debug_uvr_output,
)
from osmsplat.visualization.vis_tools import (
    cv2_draw_camera_pose,
    render_bev_projected_depth_visualizations,
    visualize_uv_logits,
)

torch.set_float32_matmul_precision("high")

logger = logging.getLogger("osmsplat.models.vggt")


def combine_context_and_target(batch):
    if batch["target"]["image_b3hw"] is not None and batch["target"]["image_b3hw"].shape[1] > 0:
        extrinsics = torch.cat(
            [
                batch["context"]["extrinsics_b44"],
                batch["target"]["extrinsics_b44"],
            ],
            dim=1,
        )
        intrinsics = torch.cat(
            [batch["context"]["intrinsics_b33"], batch["target"]["intrinsics_b33"]], dim=1
        )
        target_gt = torch.cat(
            [batch["context"]["image_b3hw"], batch["target"]["image_b3hw"]], dim=1
        )
        if "depth_bhw1" in batch["context"].keys() and "depth_bhw1" in batch["target"].keys():
            batch["target"]["depth_bhw1"] = torch.cat(
                [batch["context"]["depth_bhw1"], batch["target"]["depth_bhw1"]], dim=1
            )
        batch["target"]["image_b3hw"] = target_gt
        batch["target"]["intrinsics_b33"] = intrinsics
        batch["target"]["extrinsics_b44"] = extrinsics
        if "normal_b3hw" in batch["context"].keys() and "normal_b3hw" in batch["target"].keys():
            batch["target"]["normal_b3hw"] = torch.cat(
                [batch["context"]["normal_b3hw"], batch["target"]["normal_b3hw"]], dim=1
            )
        if "sky_mask_bhw1" in batch["context"].keys() and "sky_mask_bhw1" in batch["target"].keys():
            batch["target"]["sky_mask_bhw1"] = torch.cat(
                [batch["context"]["sky_mask_bhw1"], batch["target"]["sky_mask_bhw1"]], dim=1
            )
        if (
            "valid_mask_bhw1" in batch["context"].keys()
            and "valid_mask_bhw1" in batch["target"].keys()
        ):
            batch["target"]["valid_mask_bhw1"] = torch.cat(
                [batch["context"]["valid_mask_bhw1"], batch["target"]["valid_mask_bhw1"]], dim=1
            )
    else:
        # no target views
        batch["target"]["image_b3hw"] = batch["context"]["image_b3hw"]
        batch["target"]["intrinsics_b33"] = batch["context"]["intrinsics_b33"]
        batch["target"]["extrinsics_b44"] = batch["context"]["extrinsics_b44"]
        if "depth_bhw1" in batch["context"].keys():
            batch["target"]["depth_bhw1"] = batch["context"]["depth_bhw1"]
        if "normal_b3hw" in batch["context"].keys():
            batch["target"]["normal_b3hw"] = batch["context"]["normal_b3hw"]
        if "sky_mask_bhw1" in batch["context"].keys():
            batch["target"]["sky_mask_bhw1"] = batch["context"]["sky_mask_bhw1"]
        if "valid_mask_bhw1" in batch["context"].keys():
            batch["target"]["valid_mask_bhw1"] = batch["context"]["valid_mask_bhw1"]
    return batch


@dataclass(frozen=True, kw_only=True)
class VGGTConfig:
    name: str = "vggt"
    img_size: int = 518
    render_size: int = 518
    patch_size: int = 14
    embed_dim: int = 1024
    backbone: AggregatorConfig = AggregatorConfig()
    heads: Optional[
        List[Literal["camera", "point", "depth", "3dgs", "sat_camera", "terrain_3dgs", "scale"]]
    ] = ("camera", "point", "depth", "sat_camera", "terrain_3dgs", "scale")
    gs_head_type: Literal[
        "3dgs_dpt", "3dgs_dpt_anysplat", "3dgs_token", "2dgs_dpt", "2dgs_token"
    ] = "3dgs_dpt_anysplat"
    predict_gs_from: Literal["point", "depth"] = "depth"
    freeze: Optional[
        List[
            Literal[
                "aggregator.patch_embed",
                "aggregator.global_blocks",
                "aggregator.frame_blocks",
                "aggregator.rope",
                "aggregator.register_token",
                "aggregator.camera_token",
                "depth",
                "point",
                "camera",
                "track",
                "scale",
            ]
        ]
    ] = None
    pretrained_weights: Optional[str] = None
    weights: Optional[str] = None
    gaussian_config: GaussianCfg = GaussianCfg()
    sat_camera_config: SatCameraHeadConfig = SatCameraHeadConfig()
    use_predicted_terrain_height_for_3dgs: bool = True


@dataclass(frozen=True, kw_only=True)
class VGGTSatConfig(VGGTConfig):
    name: str = "vggt_sat"
    backbone: AggregatorConfig = AggregatorSatConfig()


class VGGT(LightningModule):
    def __init__(
        self,
        model_cfg: VGGTConfig = VGGTConfig(),
        optimizer_cfg=None,
        train_cfg=None,
        test_cfg=None,
        step_tracker=None,
        losses=None,
        pl_logger=None,
        profiler: Optional[Profiler] = None,
    ) -> None:
        super().__init__()
        self.cfg = model_cfg
        self.optimizer_cfg = optimizer_cfg
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.profiler = profiler if profiler is not None else PassThroughProfiler()
        self.anysplat_arch = self.cfg.gs_head_type.endswith("_anysplat")
        if self.anysplat_arch:
            assert self.cfg.gaussian_config.num_surfaces == 1
            assert self.cfg.gaussian_config.predict_opacity

        self.step_tracker = step_tracker
        if not isinstance(losses, (list, nn.ModuleList)):
            losses = [losses]

        self.losses = nn.ModuleList(losses)

        self.pl_logger = pl_logger

        self.img_size = self.cfg.img_size
        self.render_size = self.cfg.render_size
        self.patch_size = self.cfg.patch_size
        self.embed_dim = embed_dim = self.cfg.embed_dim

        if self.cfg.backbone.name == "aggregator":
            self.aggregator = Aggregator(
                img_size=self.cfg.img_size,
                patch_size=self.cfg.patch_size,
                embed_dim=embed_dim,
            ).to(torch.bfloat16)
        elif self.cfg.backbone.name == "aggregator_sat":
            self.aggregator = AggregatorSat(
                cfg=self.cfg.backbone,
                img_size=self.cfg.img_size,
                patch_size=self.cfg.patch_size,
                embed_dim=embed_dim,
                aa_order=self.cfg.backbone.aa_order,
            ).to(torch.bfloat16)

        # output heads
        logger.info(f"Creating VGGT with heads: {self.cfg.heads}")
        self.camera_head = CameraHead(dim_in=2 * embed_dim) if "camera" in self.cfg.heads else None

        self.track_head = None  # VGGT point-tracking head is not used in this project

        self.point_head = (
            DPTHead(
                dim_in=2 * embed_dim,
                patch_size=self.cfg.patch_size,
                output_dim=4,
                activation="inv_log",
                conf_activation="expp1",
            )
            if "point" in self.cfg.heads
            else None
        )

        self.depth_head = (
            DPTHead(
                dim_in=2 * embed_dim,
                patch_size=self.cfg.patch_size,
                output_dim=2,
                activation="exp",
                conf_activation="expp1",
            )
            if "depth" in self.cfg.heads
            else None
        )

        self.gaussian_head = None
        if "3dgs" in self.cfg.heads:
            if self.cfg.predict_gs_from == "point":
                assert (
                    self.point_head is not None
                ), "Point head must be defined if Gaussian head from points is used"
            if self.cfg.predict_gs_from == "depth":
                assert (
                    self.depth_head is not None
                ), "Depth head must be defined if Gaussian head from depths is used"
                assert (
                    self.camera_head is not None
                ), "Camera head must be defined if Gaussian head from depths is used"
            self.gaussian_renderer = GaussianRenderer(cfg=self.cfg.gaussian_config)

            self.gaussian_adapter = GaussianAdapter(
                cfg=self.cfg.gaussian_config,
            )
            self.gaussian_head = GSHead(
                dim_in=2 * embed_dim,
                patch_size=self.cfg.patch_size,
                output_dim=self.gaussian_adapter.d_in,
                gs_head_type=self.cfg.gs_head_type,
            )

        self.sat_camera_head = None
        if "sat_camera" in self.cfg.heads:
            self.sat_camera_head = SatCameraHead(
                cfg=self.cfg.sat_camera_config,
            )

        self.scale_head = None
        if self.cfg.backbone.predict_scale:
            self.scale_head = ScaleHead(
                dim_in=embed_dim,
            )

        self.terrain_head = None
        self.terrain_3dgs_head = None
        if "terrain_3dgs" in self.cfg.heads:
            self.terrain_gaussian_adapter = GaussianTerrainDepthAdapter(
                cfg=GaussianCfg(
                    gaussian_scale_max=0.02,  # 0.02 for inference, 0.1 for training?
                    gaussian_scale_min=0.001,
                    sh_degree=self.cfg.gaussian_config.sh_degree,
                )
            )
            self.terrain_head = DPTHead(
                dim_in=embed_dim,
                patch_size=self.aggregator.sat_patch_embed.patch_size,
                output_dim=2,
                activation="exp",  # "exp", "inv_log"
                conf_activation="expp1",
            )
            self.terrain_3dgs_head = GSHead(
                dim_in=embed_dim,
                patch_size=self.aggregator.sat_patch_embed.patch_size,
                output_dim=self.terrain_gaussian_adapter.d_in,
                gs_head_type="3dgs_dpt",
                H=self.img_size,
                W=self.img_size,
                direct_sh0_inject=True,
            )

        if self.train_cfg is not None and self.train_cfg.use_compile:
            # Use torch.compile for performance optimization
            logger.info("Using torch.compile for model optimization.")
            if self.camera_head is not None:
                self.camera_head = torch.compile(self.camera_head)
            if self.point_head is not None:
                self.point_head = torch.compile(self.point_head)
            if self.depth_head is not None:
                self.depth_head = torch.compile(self.depth_head)
            if self.gaussian_head is not None:
                self.gaussian_head = torch.compile(self.gaussian_head)
                self.gaussian_adapter = torch.compile(self.gaussian_adapter)
                self.gaussian_renderer = torch.compile(self.gaussian_renderer)
            if self.sat_camera_head is not None:
                self.sat_camera_head = torch.compile(self.sat_camera_head)

        # mapping between names and learnable model components
        self.model_components = {
            # "aggregator": self.aggregator,
            "aggregator.patch_embed": self.aggregator.patch_embed,
            "aggregator.global_blocks": self.aggregator.global_blocks,
            "aggregator.frame_blocks": self.aggregator.frame_blocks,
            "aggregator.rope": self.aggregator.rope,
            "aggregator.register_token": self.aggregator.register_token,
            "aggregator.camera_token": self.aggregator.camera_token,
            "aggregator.sat_projector": (
                self.aggregator.sat_projector if hasattr(self.aggregator, "sat_projector") else None
            ),
            "depth": self.depth_head if self.depth_head is not None else None,
            "point": self.point_head if self.point_head is not None else None,
            "camera": self.camera_head if self.camera_head is not None else None,
            "track": self.track_head if self.track_head is not None else None,
            "gaussian": self.gaussian_head if self.gaussian_head is not None else None,
            "aggregator.sat_patch_embed": (
                self.aggregator.sat_patch_embed
                if hasattr(self.aggregator, "sat_patch_embed")
                else None
            ),
            "aggregator.meta_blocks": (
                self.aggregator.meta_blocks if hasattr(self.aggregator, "meta_blocks") else None
            ),
            "sat_camera": (self.sat_camera_head if self.sat_camera_head is not None else None),
            "terrain": (self.terrain_head if self.terrain_head is not None else None),
            "terrain_3dgs": (
                self.terrain_3dgs_head if self.terrain_3dgs_head is not None else None
            ),
            "scale": (self.scale_head if self.scale_head is not None else None),
        }

        if self.cfg.freeze is not None:
            self.set_freeze(self.cfg.freeze)

        self.test_step_outputs = []

    def _log_image(self, name: str, images: List[Image.Image], step: int) -> None:
        """
        Log images to the appropriate logger (wandb or tensorboard).

        Args:
            name: Name/key for the logged images
            images: List of PIL images to log
            step: Current training step
        """
        if self.pl_logger is None:
            return

        try:
            # Only WandbLogger has log_image method
            if isinstance(self.pl_logger, WandbLogger):
                self.pl_logger.log_image(name, images, step=step)
            else:
                # For TensorBoard, convert PIL images to tensors and log
                for idx, img in enumerate(images):
                    # Convert PIL image to tensor
                    img_tensor = torch.tensor(np.array(img), dtype=torch.uint8)
                    # Ensure proper shape (H, W, C) -> (C, H, W) for tensorboard
                    if img_tensor.dim() == 3:
                        img_tensor = img_tensor.permute(2, 0, 1)
                    elif img_tensor.dim() == 2:
                        # Grayscale image, add channel dimension
                        img_tensor = img_tensor.unsqueeze(0)

                    img_name = f"{name}/{idx}" if len(images) > 1 else name
                    self.logger.experiment.add_image(img_name, img_tensor, step)
        except Exception as e:
            logger.warning(f"Failed to log image '{name}': {e}")

    def forward(
        self,
        images: torch.Tensor,
        meta: dict = None,
        query_points: torch.Tensor = None,
        visualization_dump: Optional[dict] = None,
        batch: Optional[torch.Tensor] = None,
        mode: str = "train",
    ):
        """
        Forward pass of the VGGT model.

        Args:
            images (torch.Tensor): Input images with shape [S, 3, H, W] or [B, S, 3, H, W], in range [0, 1].
                B: batch size, S: sequence length, 3: RGB channels, H: height, W: width
            query_points (torch.Tensor, optional): Query points for tracking, in pixel coordinates.
                Shape: [N, 2] or [B, N, 2], where N is the number of query points.
                Default: None

        Returns:
            dict: A dictionary containing the following predictions:
                - pose_enc (torch.Tensor): Camera pose encoding with shape [B, S, 9] (from the last iteration)
                - depth (torch.Tensor): Predicted depth maps with shape [B, S, H, W, 1]
                - depth_conf (torch.Tensor): Confidence scores for depth predictions with shape [B, S, H, W]
                - world_points (torch.Tensor): 3D world coordinates for each pixel with shape [B, S, H, W, 3]
                - world_points_conf (torch.Tensor): Confidence scores for world points with shape [B, S, H, W]
                - images (torch.Tensor): Original input images, preserved for visualization

                If query_points is provided, also includes:
                - track (torch.Tensor): Point tracks with shape [B, S, N, 2] (from the last iteration), in pixel coordinates
                - vis (torch.Tensor): Visibility scores for tracked points with shape [B, S, N]
                - conf (torch.Tensor): Confidence scores for tracked points with shape [B, S, N]
        """

        # If without batch dimension, add it
        if len(images.shape) == 4:
            images = images.unsqueeze(0)
        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
            output_aggregator_dict = self.aggregator(
                images.to(torch.bfloat16), meta=meta, visualization_dump=visualization_dump
            )
        aggregated_tokens_list = output_aggregator_dict["output_list"]

        patch_start_idx = output_aggregator_dict["patch_start_idx"]
        sat_camera_token = output_aggregator_dict.get("sat_camera_token", None)
        scale_token = output_aggregator_dict.get("scale_token", None)

        self.num_special_tokens_q = output_aggregator_dict.get("num_special_tokens_q", 0)
        self.num_special_tokens_k = output_aggregator_dict.get("num_special_tokens_k", 0)

        predictions = {}

        with torch.amp.autocast("cuda", enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list[-1]  # pose encoding of the last iteration
                extrinsics, intrinsics = pose_encoding_to_extri_intri(
                    pose_encoding=predictions["pose_enc"],
                    image_size_hw=images.shape[-2:],
                    anysplat_arch=self.anysplat_arch,
                )
                predictions["extrinsics_b44"] = extrinsics
                predictions["intrinsics_b33"] = intrinsics
            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf = self.point_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

            if self.gaussian_head is not None:
                raw_gaussians = self.gaussian_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_start_idx=patch_start_idx,
                )
                if self.cfg.predict_gs_from == "point":
                    means = rearrange(pts3d, "b v h w xyz -> b v (h w) xyz")
                elif self.cfg.predict_gs_from == "depth":
                    b, v, h, w, _ = depth.shape
                    extrinsics = rearrange(extrinsics, "b v i j -> (b v) i j")

                    if self.cfg.gaussian_config.use_gt_intri_for_rendering:
                        # use GT intrinsics for rendering
                        intrinsics = batch["context"]["intrinsics_b33"]

                    if self.cfg.gaussian_config.use_gt_extrinsi_for_rendering:
                        extrinsics = rearrange(
                            torch.linalg.inv(batch["context"]["extrinsics_b44"]),
                            "b v i j -> (b v) i j",
                        )

                    intrinsics = rearrange(intrinsics, "b v i j -> (b v) i j")
                    depth = rearrange(depth, "b v h w one -> (b v) h w one")
                    means = rearrange(
                        unproject_depth_map_to_point_map(depth, extrinsics, intrinsics),
                        "(b v) h w xyz -> b v (h w) xyz",
                        b=b,
                        v=v,
                        h=h,
                        w=w,
                    )
                gaussians: Gaussians = self.gaussian_adapter(
                    means=means,
                    raw_gaussians=raw_gaussians,
                )
                predictions["gaussians"] = gaussians

            if self.sat_camera_head is not None and meta is not None:
                assert sat_camera_token is not None
                sat_outs = self.sat_camera_head(
                    sat_camera_token,
                )
                predictions.update(sat_outs)

        if self.track_head is not None and query_points is not None:
            track_list, vis, conf = self.track_head(
                aggregated_tokens_list,
                images=images,
                patch_start_idx=patch_start_idx,
                query_points=query_points,
            )
            predictions["track"] = track_list[-1]  # track of the last iteration
            predictions["vis"] = vis
            predictions["conf"] = conf
        if scale_token is not None:
            predictions["scale"] = self.scale_head(scale_token)

        if self.terrain_3dgs_head is not None and meta is not None:
            meta_tokens_list = output_aggregator_dict["meta_output_list"]

            # TODO: make this more elegant. Discrepancy between satellite views and repeated satellite tokens
            # sat images shape can be (B, 1, 3, H, W), but meta_tokens in backbone are repeated for all S views
            if meta["sat"].shape[1] == 1:
                meta_tokens_list = [
                    tokens[:, :1, :] if torch.numel(tokens) > 0 else tokens
                    for tokens in meta_tokens_list
                ]

            terrain_height_bvhw1, terrain_conf_bvhw = self.terrain_head(
                meta_tokens_list,
                images=batch["meta"]["sat"].to(images.device),
                patch_start_idx=output_aggregator_dict["sat_patch_start_idx"],
            )
            terrain_height_bvhw1 = 0.01 * terrain_height_bvhw1.clamp(min=0.0)

            predictions["terrain_height_bvhw1"] = terrain_height_bvhw1

            # center the terrain height map at zero when testing
            if mode == "test":
                terrain_height_bvhw1 = (
                    terrain_height_bvhw1
                    - terrain_height_bvhw1[:, :, self.render_size // 2, self.render_size // 2]
                )

            predictions["terrain_conf"] = terrain_conf_bvhw

            terrain_3dgs_raw = self.terrain_3dgs_head(
                meta_tokens_list,
                images=batch["meta"]["sat"].to(images.device),
                patch_start_idx=output_aggregator_dict["sat_patch_start_idx"],
            )
            terrain_3dgs: Gaussians = self.terrain_gaussian_adapter(
                raw_gaussians=terrain_3dgs_raw,
                height_map=(
                    terrain_height_bvhw1  # TODO: ablate detaching this
                    if self.cfg.use_predicted_terrain_height_for_3dgs
                    else batch["meta"]["terrain_map_bhw1"].to(images.device)
                ),
                pixels_per_meter=batch["meta"]["terrain_pixels_per_meter"],
                height_off_ground=batch["meta"]["height_off_ground"],
            )
            predictions["terrain_gaussians"] = terrain_3dgs

        predictions["images"] = images

        return predictions

    def render_bev(
        self,
        batch,
        output,
        render_mode: Literal["ground", "terrain", "combined"] = "ground",
        scale: int = 1,
        render_h: int = 518,
        render_w: int = 518,
    ):
        """Render bird's eye view (BEV) image from the predicted Gaussians.
        Args:
            batch (dict): Input batch
            output (dict): Model's output from the forward pass
            render_mode (str): Rendering mode, one of "ground", "terrain", or "combined".
                - "ground": Render only the ground level gaussians.
                - "terrain": Render only the terrain gaussians.
                - "combined": Render both ground level and terrain gaussians.
        Returns:
            bev_color (torch.Tensor): Rendered BEV color image of shape [B, 1, 3, H, W]
            height_map (torch.Tensor): Rendered height map of shape [B, 1, H, W]
            bev_normal_from_depth (torch.Tensor): Normal map from depth of shape [B, 1, 3, H, W]
        """
        render_h = batch["context"]["image_b3hw"].shape[3]
        render_w = batch["context"]["image_b3hw"].shape[4]

        if self.gaussian_head is None:
            raise ValueError("Gaussian head is not defined in the model.")
        if render_mode == "terrain":
            assert "terrain_gaussians" in output
        elif render_mode == "ground":
            assert "gaussians" in output
        elif render_mode == "combined":
            assert "terrain_gaussians" in output and "gaussians" in output

        b, v, _, h, w = batch["context"]["image_b3hw"].shape

        # sky masks
        if (render_mode == "combined" or render_mode == "ground") and "sky_mask_bhw1" in batch[
            "context"
        ]:
            masks = batch["context"]["sky_mask_bhw1"]
            b, v, h, w, _ = masks.shape

            # TODO: what to do with masks if gaussian num_surfaces>1
            masks = (
                rearrange(masks, "b v h w 1 -> b (v h w) 1", b=b, v=v, h=h, w=w).squeeze(-1).bool()
            )

            # copy() is differentiable.
            # We are making a copy to avoid modifying the original gaussians in output,
            # but still allow gradients to flow through non-masked Gaussians.
            ground_gaussians = output["gaussians"].clone()

            # Set invalid gaussians to zero mean and zero opacity
            means_mask = masks.unsqueeze(-1).expand_as(ground_gaussians.means)
            ground_gaussians.means = torch.where(
                means_mask, ground_gaussians.means, torch.zeros_like(ground_gaussians.means)
            )
            ground_gaussians.opacities = torch.where(
                masks.unsqueeze(-1),
                ground_gaussians.opacities,
                torch.zeros_like(ground_gaussians.opacities),
            )

            if render_mode == "ground":
                gaussians: Gaussians = ground_gaussians
            elif render_mode == "combined":
                gaussians: Gaussians = ground_gaussians + output["terrain_gaussians"]
        else:
            if render_mode == "combined":
                gaussians: Gaussians = output["gaussians"] + output["terrain_gaussians"]
            elif render_mode == "terrain":
                gaussians: Gaussians = output["terrain_gaussians"]
            elif render_mode == "ground":
                gaussians: Gaussians = output["gaussians"]

        device = gaussians.means.device

        if batch["meta"]["pixels_per_meter"].ndim == 1:
            batch["meta"]["pixels_per_meter"] = batch["meta"]["pixels_per_meter"].unsqueeze(-1)

        gaussian_units_to_sat_units = batch["scale"] * batch["meta"]["pixels_per_meter"] * scale

        fx = gaussian_units_to_sat_units
        fy = gaussian_units_to_sat_units
        cx = torch.tensor([render_w // 2], device=device, dtype=torch.float32)
        cy = torch.tensor([render_h // 2], device=device, dtype=torch.float32)

        if batch["scale"].ndim == 1:
            batch["scale"] = batch["scale"].unsqueeze(-1)

        # Set bev altitude. Altitude is in vggt scale, so altitude is very large.
        altitude = batch["scale"].to(device).float()

        bev_c2ws = []
        bev_Ks = []

        # We assume single satellite for all views, first view is satellite view
        # We create a BEV camera looking down from altitude, centered at the first camera view
        # c2w = [
        #     [cos, -sin, 0, -gaussian_shift_x],
        #     [0, 0, 1, -0.5],
        #     [-sin, -cos, 0, gaussian_shift_y],
        #     [0, 0, 0, 1],
        # ]
        with torch.no_grad():
            gt_shift_x = scale * (batch["meta"]["context_uv"][:, 0, 0] - self.render_size // 2) + 1
            gt_shift_y = scale * (batch["meta"]["context_uv"][:, 0, 1] - self.render_size // 2) + 1

            gt_shift_x = gt_shift_x.unsqueeze(-1)
            gt_shift_y = gt_shift_y.unsqueeze(-1)

            gaussian_shift_x = (gt_shift_x / gaussian_units_to_sat_units).float().squeeze(-1)
            gaussian_shift_y = (gt_shift_y / gaussian_units_to_sat_units).float().squeeze(-1)

            gt_rot = batch["meta"]["context_r"][:, 0]
            angle_rad = -(90 * (math.pi / 180) - gt_rot)
            c = torch.cos(angle_rad).squeeze()
            s = torch.sin(angle_rad).squeeze()

            bev_c2ws = (
                torch.zeros((4, 4), device=device, dtype=torch.float32).unsqueeze(0).repeat(b, 1, 1)
            )

            bev_c2ws[:, 0, 0] = c
            bev_c2ws[:, 0, 1] = -s
            bev_c2ws[:, 0, 2] = 0
            bev_c2ws[:, 0, 3] = -gaussian_shift_x
            bev_c2ws[:, 1, 0] = 0
            bev_c2ws[:, 1, 1] = 0
            bev_c2ws[:, 1, 2] = 1
            bev_c2ws[:, 1, 3] = -altitude.squeeze()
            bev_c2ws[:, 2, 0] = -s
            bev_c2ws[:, 2, 1] = -c
            bev_c2ws[:, 2, 2] = 0
            bev_c2ws[:, 2, 3] = gaussian_shift_y
            bev_c2ws[:, 3, 3] = 1

            # BEV intrinsics for orthographic projection
            bev_Ks = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).repeat(b, 1, 1)

            bev_Ks[:, 0, 0] = fx.squeeze()
            bev_Ks[:, 1, 1] = fy.squeeze()
            bev_Ks[:, 0, 2] = cx.item()
            bev_Ks[:, 1, 2] = cy.item()

            # add dummy view dimension
            bev_c2ws = bev_c2ws.unsqueeze(1)  # b v 4 4
            bev_Ks = bev_Ks.unsqueeze(1)  # b v 3 3

        # gaussians.scales = gaussians.scales * (1 / scale)

        with torch.amp.autocast("cuda", enabled=False):
            bev_image = self.gaussian_renderer(
                gaussians=gaussians.to(torch.float32),
                extrinsics=bev_c2ws,
                intrinsics=bev_Ks,
                image_shape=(render_h, render_w),
                camera_model="ortho",
                disable_random_background=True,
            )

        bev_color = bev_image.color  # b v 3 h w
        bev_alpha = bev_image.alpha  # b v h w
        bev_depth = bev_image.depth  # b v h w
        bev_normal_from_depth = bev_image.normal_from_depth  # b 1 3 h w

        # Convert depth map to height map. We normalize around the center query point.
        # TODO: this might need normalization around gt_uv
        b = bev_depth.shape[0]
        height_map = altitude.view(b, 1, 1, 1) - bev_depth

        # query_point = height_map[:, 0, height_map.shape[2] // 2, height_map.shape[3] // 2]
        # height_map = height_map - query_point[:, None, None, None] + 1
        # height_map[height_map < 0] = 0
        if batch.get("meta", None) is not None and "height_off_ground" in batch["meta"]:
            height_map = (
                height_map - height_map.min() + batch["meta"]["height_off_ground"].view(b, 1, 1, 1)
            )
        else:
            height_map = height_map - height_map.min() + 1
        height_map = height_map.unsqueeze(-1)

        return bev_color, height_map, bev_normal_from_depth, bev_alpha

    def render_gaussians(
        self,
        batch,
        output,
        render_mode: Literal["ground", "terrain", "combined"] = "ground",
        terrain_rendered_output: Optional[GaussianRenderOutput] = None,
        ground_rendered_output: Optional[GaussianRenderOutput] = None,
        use_batch_pose: bool = False,
    ) -> GaussianRenderOutput:
        """
        Render the Gaussian splats from the output of the model.
        Args:
            batch (dict): Input batch
            output (dict): Model's output from the forward pass
            mode (str, optional): Mode of operation, either "val" or "test". Defaults to "val".
            render_mode (Literal["ground", "terrain", "combined"], optional): Type of gaussians to render.
                - "ground": Render only the ground level gaussians.
                - "terrain": Render only the terrain gaussians.
                - "combined": Render both ground and terrain gaussians combined.
        Returns:
            GaussianRenderOutput: Rendered output containing color, depth, alpha.
        """
        if self.gaussian_head is None:
            raise ValueError("Gaussian head is not defined in the model.")

        if (
            render_mode == "combined"
            and terrain_rendered_output is not None
            and ground_rendered_output is not None
        ):
            terrain_rendered_output.depth[terrain_rendered_output.depth == 0] = 1e3
            alpha_blended_color = (
                ground_rendered_output.color
                * ground_rendered_output.alpha.unsqueeze(2).repeat(1, 1, 3, 1, 1)
                + (1 - ground_rendered_output.alpha.unsqueeze(2).repeat(1, 1, 3, 1, 1))
                * terrain_rendered_output.color
            )
            alpha_blended_alpha = (
                ground_rendered_output.alpha
                + (1 - ground_rendered_output.alpha) * terrain_rendered_output.alpha
            )
            # TODO: I think this depth blending is not correct
            alpha_blended_depth = (
                ground_rendered_output.depth
                + (1 - ground_rendered_output.alpha) * terrain_rendered_output.depth
            )
            filtered_combined_output = GaussianRenderOutput(
                color=alpha_blended_color, depth=alpha_blended_depth, alpha=alpha_blended_alpha
            )
            return filtered_combined_output

        if render_mode == "combined":
            ground_gaussians = output["gaussians"]

            if (
                "valid_mask_bhw1" in batch["context"]
                and self.cfg.gaussian_config.use_valid_mask_for_detach
            ):
                masks = batch["context"]["valid_mask_bhw1"].bool()  # b v h w 1
                b, v, h, w, _ = masks.shape

                gaussian_means = ground_gaussians.means.view(b, v, h, w, 3)
                gaussian_covariances = ground_gaussians.covariances.view(b, v, h, w, 3, 3)
                gaussian_harmonics = ground_gaussians.harmonics.view(
                    b, v, h, w, 3, ground_gaussians.harmonics.shape[-1]
                )
                gaussian_opacities = ground_gaussians.opacities.view(b, v, h, w, -1)
                gaussian_scales = ground_gaussians.scales.view(b, v, h, w, 3)
                gaussian_rotations = ground_gaussians.rotations.view(b, v, h, w, 4)

                # detach masked out regions
                gaussian_means = torch.where(
                    masks.expand_as(gaussian_means),
                    gaussian_means,
                    gaussian_means.detach(),
                )
                gaussian_covariances = torch.where(
                    masks.unsqueeze(-1).expand_as(gaussian_covariances),
                    gaussian_covariances,
                    gaussian_covariances.detach(),
                )
                gaussian_harmonics = torch.where(
                    masks.unsqueeze(-1).expand_as(gaussian_harmonics),
                    gaussian_harmonics,
                    gaussian_harmonics.detach(),
                )
                gaussian_opacities = torch.where(
                    masks.expand_as(gaussian_opacities),
                    gaussian_opacities,
                    torch.zeros_like(gaussian_opacities),
                )
                gaussian_scales = torch.where(
                    masks.expand_as(gaussian_scales),
                    gaussian_scales,
                    gaussian_scales.detach(),
                )
                gaussian_rotations = torch.where(
                    masks.expand_as(gaussian_rotations),
                    gaussian_rotations,
                    gaussian_rotations.detach(),
                )

                ground_gaussians.means = gaussian_means.view_as(ground_gaussians.means)
                ground_gaussians.covariances = gaussian_covariances.view_as(
                    ground_gaussians.covariances
                )
                ground_gaussians.harmonics = gaussian_harmonics.view_as(ground_gaussians.harmonics)
                ground_gaussians.opacities = gaussian_opacities.view_as(ground_gaussians.opacities)
                ground_gaussians.scales = gaussian_scales.view_as(ground_gaussians.scales)
                ground_gaussians.rotations = gaussian_rotations.view_as(ground_gaussians.rotations)

            gaussians: Gaussians = output["terrain_gaussians"] + ground_gaussians
        elif render_mode == "terrain":
            gaussians: Gaussians = output["terrain_gaussians"]
        else:
            gaussians: Gaussians = output["gaussians"]

            if (
                "valid_mask_bhw1" in batch["context"]
                and self.cfg.gaussian_config.use_valid_mask_for_detach
            ):
                masks = batch["context"]["valid_mask_bhw1"].bool()  # b v h w 1
                b, v, h, w, _ = masks.shape

                gaussian_means = gaussians.means.view(b, v, h, w, 3)
                gaussian_covariances = gaussians.covariances.view(b, v, h, w, 3, 3)
                gaussian_harmonics = gaussians.harmonics.view(
                    b, v, h, w, 3, gaussians.harmonics.shape[-1]
                )
                gaussian_opacities = gaussians.opacities.view(b, v, h, w, -1)
                gaussian_scales = gaussians.scales.view(b, v, h, w, 3)
                gaussian_rotations = gaussians.rotations.view(b, v, h, w, 4)

                # detach masked out regions
                gaussian_means = torch.where(
                    masks.expand_as(gaussian_means),
                    gaussian_means,
                    gaussian_means.detach(),
                )
                gaussian_covariances = torch.where(
                    masks.unsqueeze(-1).expand_as(gaussian_covariances),
                    gaussian_covariances,
                    gaussian_covariances.detach(),
                )
                gaussian_harmonics = torch.where(
                    masks.unsqueeze(-1).expand_as(gaussian_harmonics),
                    gaussian_harmonics,
                    gaussian_harmonics.detach(),
                )
                gaussian_opacities = torch.where(
                    masks.expand_as(gaussian_opacities),
                    gaussian_opacities,
                    torch.zeros_like(gaussian_opacities),
                )
                gaussian_scales = torch.where(
                    masks.expand_as(gaussian_scales),
                    gaussian_scales,
                    gaussian_scales.detach(),
                )
                gaussian_rotations = torch.where(
                    masks.expand_as(gaussian_rotations),
                    gaussian_rotations,
                    gaussian_rotations.detach(),
                )

                gaussians.means = gaussian_means.view_as(gaussians.means)
                gaussians.covariances = gaussian_covariances.view_as(gaussians.covariances)
                gaussians.harmonics = gaussian_harmonics.view_as(gaussians.harmonics)
                gaussians.opacities = gaussian_opacities.view_as(gaussians.opacities)
                gaussians.scales = gaussian_scales.view_as(gaussians.scales)
                gaussians.rotations = gaussian_rotations.view_as(gaussians.rotations)

        num_target_frames = (
            batch["target"]["extrinsics_b44"].shape[1]
            if (
                "extrinsics_b44" in batch["target"]
                and batch["target"]["extrinsics_b44"].numel() > 0
            )
            else 0
        )

        b, _, _, _, _ = batch["context"]["image_b3hw"].shape

        # choose intrinsics for rendering
        if self.cfg.gaussian_config.use_gt_intri_for_rendering or use_batch_pose:
            # use GT intrinsics for rendering
            if num_target_frames > 0:
                render_intrinsics = torch.cat(
                    [batch["context"]["intrinsics_b33"], batch["target"]["intrinsics_b33"]], dim=1
                )
            else:
                render_intrinsics = batch["context"]["intrinsics_b33"]
        else:
            intrinsics = output["intrinsics_b33"]
            render_intrinsics = (
                torch.cat(
                    [
                        intrinsics,
                        intrinsics[:, 0:1, :, :].repeat(1, num_target_frames, 1, 1),
                    ],
                    dim=1,
                )
                if num_target_frames > 0
                else intrinsics
            )

        # choose extrinsics for rendering
        if self.cfg.gaussian_config.use_gt_extrinsi_for_rendering or use_batch_pose:
            if batch["target"]["extrinsics_b44"].shape[1] > 0:
                render_extrinsics = torch.cat(
                    [batch["context"]["extrinsics_b44"], batch["target"]["extrinsics_b44"]], dim=1
                )
            else:
                render_extrinsics = batch["context"]["extrinsics_b44"]
        else:
            extrinsics = output["extrinsics_b44"]  # w2cs
            if extrinsics.shape[-2] == 3:
                extrinsics = torch.cat(
                    [
                        extrinsics,
                        torch.tensor([0.0, 0.0, 0.0, 1.0], device=extrinsics.device)
                        .view(1, 1, 1, 4)
                        .repeat(extrinsics.shape[0], extrinsics.shape[1], 1, 1),
                    ],
                    dim=-2,
                )
            extrinsics = torch.linalg.inv(extrinsics)  # c2ws
            render_nvs_poses = (
                batch["target"]["extrinsics_b44"] if num_target_frames > 0 else torch.empty(0)
            )
            if render_nvs_poses.numel() > 0:
                render_extrinsics = torch.cat(
                    [
                        extrinsics,
                        render_nvs_poses,
                    ],
                    dim=1,
                )
            else:
                render_extrinsics = extrinsics

        with torch.amp.autocast("cuda", enabled=False):
            h, w = batch["context"]["image_b3hw"].shape[-2:]
            rendered_output = self.gaussian_renderer(
                gaussians=gaussians.to(torch.float32),
                extrinsics=render_extrinsics,
                intrinsics=render_intrinsics,
                image_shape=(h, w),
            )
        del (
            render_extrinsics,
            render_intrinsics,
            gaussians,
        )

        return rendered_output

    def get_model_outputs_for_batch(self, batch, mode: str = "train", use_batch_pose=False) -> dict:
        """Get model outputs for a given batch, including Gaussian rendering if applicable."""
        images = batch["context"]["image_b3hw"]

        with torch.amp.autocast("cuda", enabled=True):
            output = self.forward(images, meta=batch.get("meta", None), batch=batch, mode=mode)

        if self.gaussian_head is not None:
            # ground renders from ground gaussians
            rendered_output: GaussianRenderOutput = self.render_gaussians(
                batch, output, render_mode="ground", use_batch_pose=use_batch_pose
            )
            output["renders_ground"] = rendered_output

            # bev from ground gaussians
            if batch.get("meta", None) is not None:
                bev_render, bev_height, bev_normal_from_depth, bev_alpha_ground = self.render_bev(
                    batch=batch, output=output, render_mode="ground"
                )
                output["bev_colors_ground"] = bev_render
                output["bev_height_ground"] = bev_height
                output["bev_normals_ground"] = bev_normal_from_depth
                output["bev_alphas_ground"] = bev_alpha_ground

        if self.terrain_3dgs_head is not None and batch.get("meta", None) is not None:
            # ground renders from satellite gaussians
            terrain_rendered_output: GaussianRenderOutput = self.render_gaussians(
                batch=batch, output=output, render_mode="terrain", use_batch_pose=use_batch_pose
            )
            output["renders_terrain"] = terrain_rendered_output

            # bev from sat gaussians
            bev_render, bev_height, bev_normal_from_depth, _ = self.render_bev(
                batch=batch, output=output, render_mode="terrain"
            )
            output["bev_colors_terrain"] = bev_render
            output["bev_height_terrain"] = bev_height
            output["bev_normals_terrain"] = bev_normal_from_depth

            if self.gaussian_head is not None:
                # ground renders from satellite gaussians + ground gaussians
                combined_rendered_output: GaussianRenderOutput = self.render_gaussians(
                    batch=batch,
                    output=output,
                    render_mode="combined",
                    use_batch_pose=use_batch_pose,
                    terrain_rendered_output=terrain_rendered_output,
                    ground_rendered_output=rendered_output,
                )
                output["renders_combined"] = combined_rendered_output

                if batch.get("meta", None) is not None:
                    # bev from combined sat + ground gaussians
                    bev_render, bev_height, bev_normal_from_depth, _ = self.render_bev(
                        batch=batch, output=output, render_mode="combined"
                    )
                    output["bev_colors_combined"] = bev_render
                    output["bev_height_combined"] = bev_height
                    output["bev_normals_combined"] = bev_normal_from_depth
        return output

    @torch.no_grad()
    def debug_visualizations(self, output: dict, batch: dict):
        """Debug visualizations for training."""
        if self.global_step % self.train_cfg.save_debug_every_n_steps == 0:
            if "renders_ground" in output:
                stacked_images = visualize_debug_model_output(output, batch)
                save_image(
                    stacked_images,
                    f"{self.train_cfg.debug_scratch_folder}/train_debug_stacked.jpg",
                )
                del stacked_images

            if "uvr" in output:
                out_imgs = visualize_debug_uvr_output(output, batch)
                out_imgs.save(
                    f"{self.train_cfg.debug_scratch_folder}/train_debug_sat_camera_posed.jpg"
                )
                del out_imgs

            if "extrinsics_b44" in output and "intrinsics_b33" in output:
                cameras = visualize_debug_cameras(output, batch)
                self._log_image(
                    "cameras",
                    [cameras],
                    step=self.global_step,
                )
                if self.train_cfg.debug_mode:
                    cameras.save(f"{self.train_cfg.debug_scratch_folder}/train_cameras.jpg")

            if "bev_colors_combined" in output:
                bev_color_combined = output["bev_colors_combined"]
                bev_height = output["bev_height_combined"]
                bev_normal_from_depth = output["bev_normals_combined"]
                save_image(bev_color_combined[0], "./scratch/train_bev_color_combined.jpg")
                save_image(
                    vis_depth_map(bev_height[0].squeeze(-1)),
                    "./scratch/train_bev_height_combined.jpg",
                )
                save_image(
                    (bev_normal_from_depth[0] + 1) / 2,
                    "./scratch/train_bev_normal_combined.jpg",
                )

            if "terrain_height_bvhw1" in output:
                sat = batch["meta"]["sat"][0]
                terrain = output["terrain_height_bvhw1"][0]
                terrain_viz = vis_depth_map(terrain.squeeze(-1))
                if "terrain_map_bhw1" not in batch["meta"]:
                    gt_terrain_viz = torch.zeros_like(terrain_viz)
                else:
                    gt_terrain = batch["meta"]["terrain_map_bhw1"][0]
                    gt_terrain_viz = vis_depth_map(gt_terrain)

                conf = output["terrain_conf"][0]
                conf_viz = confidence_map(conf)

                if "bev_height_combined" in output:
                    bev_height = output["bev_height_combined"][0]  # v h w
                    bev_height_viz = vis_depth_map(bev_height.squeeze(-1))
                    bev_normal_from_depth = (output["bev_normals_combined"][0] + 1) / 2

                    bev_color_combined = output["bev_colors_combined"][0]  # v 3 h w
                    bev_color_ground = output["bev_colors_ground"][0]  # v 3 h w

                    terrain_stacked = torch.cat(
                        [
                            sat,
                            bev_color_combined,
                            bev_color_ground,
                            terrain_viz,
                            conf_viz,
                            bev_height_viz,
                            bev_normal_from_depth,
                            gt_terrain_viz,
                        ],
                        dim=3,
                    )
                    if "terrain_normal_b3hw" in batch["meta"]:
                        gt_terrain_normal = (batch["meta"]["terrain_normal_b3hw"][0] + 1) / 2
                        terrain_stacked = torch.cat((terrain_stacked, gt_terrain_normal), dim=3)
                else:
                    terrain_stacked = torch.cat([sat, terrain_viz, gt_terrain_viz], dim=3)
                save_image(
                    terrain_stacked,
                    f"{self.train_cfg.debug_scratch_folder}/train_debug_terrain_height.jpg",
                )

            if "renders_ground" in output:
                render = output["renders_ground"]
                depth = render.depth[0]  # b v 1 h w
                color = render.color[0]  # b v 3 h w
                normal_from_depth = (render.normal_from_depth[0] + 1) / 2  # b v 3 h w
                depth_viz = vis_depth_map(depth.squeeze(-1))
                if batch["target"]["image_b3hw"].shape[0] > 0:
                    gt_image = torch.cat(
                        [
                            batch["context"]["image_b3hw"][0],
                            batch["target"]["image_b3hw"][0],
                        ],
                        dim=0,
                    )
                else:
                    gt_image = batch["context"]["image_b3hw"][0]
                overlay = gt_image * 0.5 + color * 0.5

                stacked = torch.cat(
                    [
                        color,
                        gt_image,
                        overlay,
                        depth_viz,
                        normal_from_depth,
                    ],
                    dim=2,
                )
                if "normal_b3hw" in batch["context"]:
                    gt_normal = (batch["context"]["normal_b3hw"][0] + 1) / 2
                    if (
                        "normal_b3hw" in batch["target"]
                        and torch.numel(batch["target"]["normal_b3hw"]) > 0
                    ):
                        gt_normal = torch.cat(
                            [gt_normal, (batch["target"]["normal_b3hw"][0] + 1) / 2], dim=0
                        )
                    stacked = torch.cat((stacked, gt_normal), dim=2)
                save_image(
                    stacked,
                    f"{self.train_cfg.debug_scratch_folder}/train_debug_ground_rendered.jpg",
                )
                del stacked, overlay, depth_viz, normal_from_depth

            if "renders_terrain" in output:
                terrain_color = output["renders_terrain"].color[0]  # b v 3 h w
                terrain_depth = output["renders_terrain"].depth[0]  # b v 1 h w
                terrain_depth_viz = vis_depth_map(terrain_depth)

                if batch["target"]["image_b3hw"].shape[0] > 0:
                    gt_image = torch.cat(
                        [
                            batch["context"]["image_b3hw"][0],
                            batch["target"]["image_b3hw"][0],
                        ],
                        dim=0,
                    )
                else:
                    gt_image = batch["context"]["image_b3hw"][0]

                overlay = gt_image * 0.5 + terrain_color * 0.5
                terrain_normal_from_depth = (output["renders_terrain"].normal_from_depth[0] + 1) / 2
                terrain_stacked = torch.cat(
                    [
                        terrain_color,
                        gt_image,
                        overlay,
                        terrain_depth_viz,
                        terrain_normal_from_depth,
                    ],
                    dim=2,
                )
                if "normal_b3hw" in batch["context"]:
                    gt_normal = (batch["context"]["normal_b3hw"][0] + 1) / 2
                    if (
                        "normal_b3hw" in batch["target"]
                        and torch.numel(batch["target"]["normal_b3hw"]) > 0
                    ):
                        gt_normal = torch.cat(
                            [gt_normal, (batch["target"]["normal_b3hw"][0] + 1) / 2], dim=0
                        )
                    terrain_stacked = torch.cat((terrain_stacked, gt_normal), dim=2)

                save_image(
                    terrain_stacked,
                    f"{self.train_cfg.debug_scratch_folder}/train_debug_terrain_rendered.jpg",
                )
            if "renders_combined" in output:
                terrain_color = output["renders_combined"].color[0]  # b v 3 h w
                terrain_depth = output["renders_combined"].depth[0]  # b v 1 h w
                terrain_depth_viz = vis_depth_map(terrain_depth)

                if batch["target"]["image_b3hw"].shape[0] > 0:
                    gt_image = torch.cat(
                        [
                            batch["context"]["image_b3hw"][0],
                            batch["target"]["image_b3hw"][0],
                        ],
                        dim=0,
                    )
                else:
                    gt_image = batch["context"]["image_b3hw"][0]

                overlay = gt_image * 0.5 + terrain_color * 0.5
                terrain_stacked = torch.cat(
                    [
                        terrain_color,
                        gt_image,
                        overlay,
                        terrain_depth_viz,
                    ],
                    dim=2,
                )
                if "normal_b3hw" in batch["context"]:
                    gt_normal = (batch["context"]["normal_b3hw"][0] + 1) / 2
                    if (
                        "normal_b3hw" in batch["target"]
                        and torch.numel(batch["target"]["normal_b3hw"]) > 0
                    ):
                        gt_normal = torch.cat(
                            [gt_normal, (batch["target"]["normal_b3hw"][0] + 1) / 2], dim=0
                        )
                    terrain_stacked = torch.cat((terrain_stacked, gt_normal), dim=2)

                save_image(
                    terrain_stacked,
                    f"{self.train_cfg.debug_scratch_folder}/train_debug_combined_rendered.jpg",
                )

        # if self.global_step % 100 == 0:
        #     if Path("./scratch/delete").exists() is False:
        #         Path("./scratch/delete").mkdir(parents=True, exist_ok=True)
        #     ground_gaussians = output["gaussians"].detach().clone()
        #     # TODO I think there is a bug in filtering
        #     # ground_gaussians = ground_gaussians.filter_by_mask(batch["context"]["valid_mask_bhw1"])
        #     ground_gaussians.save_ply(f"./scratch/delete/ground_gaussians_{self.global_step}.ply")
        #     if "terrain_gaussians" in output:
        #         combined_gaussians = output["terrain_gaussians"].detach().clone() + ground_gaussians
        #         combined_gaussians.save_ply(
        #             f"./scratch/delete/combined_gaussians_{self.global_step}.ply"
        #         )
        #         output["terrain_gaussians"].detach().clone().save_ply(
        #             f"./scratch/delete/terrain_gaussians_{self.global_step}.ply"
        #         )

    def training_step(self, batch, batch_idx):
        """Model training step"""
        output = self.get_model_outputs_for_batch(batch)

        if (
            self.train_cfg.debug_mode
            and self.global_rank == 0
            and self.global_step % self.train_cfg.save_debug_every_n_steps == 0
        ):
            self.debug_visualizations(output, batch)

        total_loss = torch.tensor(0.0, device=self.device)

        with torch.amp.autocast("cuda", enabled=True):
            loss_dict_for_print = {}

            for loss in self.losses:
                loss_name = loss.cfg.name
                if (
                    "renders_ground" in output
                    and batch["target"]["image_b3hw"].shape != output["renders_ground"].color.shape
                ):
                    combined_context_target_batch = combine_context_and_target(batch)
                else:
                    combined_context_target_batch = batch
                loss_value = loss(output, combined_context_target_batch, self.global_step)
                if isinstance(loss_value, dict):
                    for k, v in loss_value.items():
                        if k != "total_loss":
                            self.log(
                                f"train/loss_{loss_name}/{k}",
                                v,
                                logger=self.pl_logger,
                                sync_dist=True,
                            )
                    loss_value = loss_value.get("total_loss", None)
                if loss_value is not None:
                    total_loss = total_loss + loss_value
                else:
                    continue
                loss_dict_for_print[loss_name] = (
                    loss_value.item() if loss_value is not None else 0.0
                )
            self.log(f"train/loss_{loss_name}", loss_value, logger=self.pl_logger, sync_dist=False)
        self.log("train/total_loss", total_loss, logger=self.pl_logger, sync_dist=False)
        self.log("info/global_step", self.global_step, logger=self.pl_logger, sync_dist=False)

        # Log learning rates
        num_optimizers = len(self.trainer.optimizers)
        for i in range(num_optimizers):
            self.log(
                f"info/lr_{i}",
                self.trainer.optimizers[i].param_groups[0]["lr"],
                logger=self.pl_logger,
                sync_dist=True,
            )

        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        if self.global_rank == 0 and self.global_step % self.train_cfg.print_log_every_n_steps == 0:
            print(
                f"train step {self.global_step}; "
                f"scene = {[x for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"target = {batch['target']['index'].tolist()}; "
                f"loss = {total_loss:.6f}; "
            )
            for loss_name, loss_value in loss_dict_for_print.items():
                print(f"  {loss_name}: {loss_value:.6f}")

        return {
            "loss": total_loss,
        }

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        with torch.no_grad():
            if self.global_rank == 0:
                print(
                    f" validation step {self.global_step}; "
                    f"scene = {batch['scene']}; "
                    f"context = {batch['context']['index'].tolist()}"
                    f"target = {batch['target']['index'].tolist()}"
                )

            images = batch["context"]["image_b3hw"]
            num_context_frames = images.shape[1]

            with torch.amp.autocast("cuda", enabled=True):
                output = self.forward(
                    images,
                    meta=batch.get("meta", None),
                    batch=batch,
                )
            if self.gaussian_head is not None:
                # ground renders from ground gaussians
                rendered_output: GaussianRenderOutput = self.render_gaussians(
                    batch, output, render_mode="ground"
                )
                output["renders_ground"] = rendered_output

                # bev from ground gaussians
                if batch.get("meta", None) is not None:
                    bev_render, bev_height, bev_normal_from_depth, bev_alpha_ground = (
                        self.render_bev(batch=batch, output=output, render_mode="ground")
                    )
                    output["bev_colors_ground"] = bev_render
                    output["bev_height_ground"] = bev_height
                    output["bev_normals_ground"] = bev_normal_from_depth
                    output["bev_alphas_ground"] = bev_alpha_ground

            if self.terrain_3dgs_head is not None and batch.get("meta", None) is not None:
                # ground renders from satellite gaussians
                terrain_rendered_output: GaussianRenderOutput = self.render_gaussians(
                    batch=batch, output=output, render_mode="terrain"
                )
                output["renders_terrain"] = terrain_rendered_output

                # bev from sat gaussians
                bev_render, bev_height, bev_normal_from_depth, _ = self.render_bev(
                    batch=batch, output=output, render_mode="terrain"
                )
                output["bev_colors_terrain"] = bev_render
                output["bev_height_terrain"] = bev_height
                output["bev_normals_terrain"] = bev_normal_from_depth

                if self.gaussian_head is not None:
                    # ground renders from satellite gaussians + ground gaussians
                    combined_rendered_output: GaussianRenderOutput = self.render_gaussians(
                        batch=batch, output=output, render_mode="combined"
                    )
                    output["renders_combined"] = combined_rendered_output

                    # bev from combined sat + ground gaussians
                    if batch.get("meta", None) is not None:
                        bev_render, bev_height, bev_normal_from_depth, _ = self.render_bev(
                            batch=batch, output=output, render_mode="combined"
                        )
                        output["bev_colors_combined"] = bev_render
                        output["bev_height_combined"] = bev_height
                        output["bev_normals_combined"] = bev_normal_from_depth

            # uvr metrics and visualize uvr pose
            if "uvr" in output:
                uv_error = compute_uv_error(
                    batch["meta"]["context_uv"], output["uvr"][:, :, :2]
                ).mean()
                r_error = compute_r_error(
                    batch["meta"]["context_r"], output["uvr"][:, :, 2:]
                ).mean()
                self.log("val/sat_camera/uv_error", uv_error.item(), sync_dist=True)
                self.log("val/sat_camera/r_error", r_error.item(), sync_dist=True)

                img = visualize_debug_uvr_output(output, batch)
                if self.train_cfg.debug_mode:
                    img.save(f"{self.train_cfg.debug_scratch_folder}/val_sat_camera_pose.jpg")
                self._log_image(
                    "sat_camera_pose",
                    [img],
                    step=self.global_step,
                )

            # ground render metrics
            if self.gaussian_head is not None:
                psnr = compute_psnr(
                    batch["context"]["image_b3hw"][0],
                    rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                lpips = compute_lpips(
                    batch["context"]["image_b3hw"][0],
                    rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                ssim = compute_ssim(
                    batch["context"]["image_b3hw"][0],
                    rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                self.log("val/context/psnr", psnr, sync_dist=True)
                self.log("val/context/lpips", lpips, sync_dist=True)
                self.log("val/context/ssim", ssim, sync_dist=True)

                if batch["target"]["image_b3hw"].shape[1] > 0:
                    ssim_nvs = compute_ssim(
                        batch["target"]["image_b3hw"][0],
                        rendered_output.color[0, num_context_frames:, ...],
                    ).mean()
                    psnr_nvs = compute_psnr(
                        batch["target"]["image_b3hw"][0],
                        rendered_output.color[0, num_context_frames:, ...],
                    ).mean()
                    lpips_nvs = compute_lpips(
                        batch["target"]["image_b3hw"][0],
                        rendered_output.color[0, num_context_frames:, ...],
                    ).mean()
                    self.log("val/target/psnr", psnr_nvs, sync_dist=True)
                    self.log("val/target/ssim", ssim_nvs, sync_dist=True)
                    self.log("val/target/lpips", lpips_nvs, sync_dist=True)

            # visualize renders
            if "renders_ground" in output:
                combined_images = visualize_combined(batch, output, save=False)[0]
                self._log_image(
                    "output_combined", [Image.fromarray(combined_images)], step=self.global_step
                )
                if self.train_cfg.debug_mode:
                    if not Path(self.train_cfg.debug_scratch_folder).exists():
                        Path(self.train_cfg.debug_scratch_folder).mkdir(parents=True, exist_ok=True)
                    Image.fromarray(combined_images).save(
                        f"{self.train_cfg.debug_scratch_folder}/val_output_combined.jpg"
                    )

            # depth metrics
            if "depth" in output and batch["target"].get("depth_bhw1", None) is not None:
                num_context_frames = batch["context"]["image_b3hw"].shape[1]
                pred_depth = output["depth"][0, :num_context_frames, ...]
                gt_depth = batch["context"]["depth_bhw1"][0]
                abs_diff, abs_rel, delta_25, delta_10 = compute_depth_metrics(
                    pred=pred_depth.squeeze(-1), gt=gt_depth.squeeze(-1)
                )
                self.log("val/depth/abs_diff", abs_diff, sync_dist=True)
                self.log("val/depth/abs_rel", abs_rel, sync_dist=True)
                self.log("val/depth/delta_25", delta_25, sync_dist=True)
                self.log("val/depth/delta_10", delta_10, sync_dist=True)

            # camera metrics and visualize cameras
            if "extrinsics_b44" in output and "intrinsics_b33" in output:
                gt_pose_encoding = extri_intri_to_pose_encoding(
                    batch["context"]["extrinsics_b44"],
                    batch["context"]["intrinsics_b33"],
                    (
                        batch["context"]["image_b3hw"].shape[3],
                        batch["context"]["image_b3hw"].shape[4],
                    ),
                    pose_encoding_type="absT_quaR_FoV",
                )
                loss_T = (output["pose_enc"][..., :3] - gt_pose_encoding[..., :3]).abs().mean()
                loss_R = (output["pose_enc"][..., 3:7] - gt_pose_encoding[..., 3:7]).abs().mean()
                loss_fl = (output["pose_enc"][..., 7:] - gt_pose_encoding[..., 7:]).abs().mean()
                self.log("val/camera/abs_T_error", loss_T, sync_dist=True)
                self.log("val/camera/abs_R_error", loss_R, sync_dist=True)
                self.log("val/camera/abs_FoV_error", loss_fl, sync_dist=True)

                cameras = visualize_debug_cameras(output, batch)
                self._log_image(
                    "cameras",
                    [cameras],
                    step=self.global_step,
                )
                if self.train_cfg.debug_mode:
                    cameras.save(f"{self.train_cfg.debug_scratch_folder}/val_cameras.jpg")

            # terrain metrics and visualize terrain
            if (
                "terrain_height_bvhw1" in output
                and batch["meta"].get("terrain_map_bhw1", None) is not None
            ):
                pred_terrain = output["terrain_height_bvhw1"][0]
                gt_terrain = batch["meta"]["terrain_map_bhw1"][0]
                abs_diff, abs_rel, delta_25, delta_10 = compute_depth_metrics(
                    pred=pred_terrain.squeeze(-1), gt=gt_terrain.squeeze(-1)
                )
                self.log("val/terrain/abs_diff", abs_diff, sync_dist=True)
                self.log("val/terrain/abs_rel", abs_rel, sync_dist=True)
                self.log("val/terrain/delta_25", delta_25, sync_dist=True)
                self.log("val/terrain/delta_10", delta_10, sync_dist=True)

                terrain_stacked = visualize_debug_terrain_output(output, batch)
                self._log_image(
                    "terrain_height",
                    [Image.fromarray(prep_image(terrain_stacked))],
                    step=self.global_step,
                )
                if self.train_cfg.debug_mode:
                    if not Path(self.train_cfg.debug_scratch_folder).exists():
                        Path(self.train_cfg.debug_scratch_folder).mkdir(parents=True, exist_ok=True)
                    Image.fromarray(prep_image(terrain_stacked)).save(
                        f"{self.train_cfg.debug_scratch_folder}/val_terrain_height.jpg"
                    )

            if self.terrain_3dgs_head is not None and batch.get("meta", None) is not None:
                terrain_rendered_output: GaussianRenderOutput = self.render_gaussians(
                    batch, output, render_mode="terrain"
                )
                output["renders_terrain"] = terrain_rendered_output
                terrain_combined_rendered_output = self.render_gaussians(
                    batch, output, render_mode="combined"
                )
                output["terrain_combined_renders"] = terrain_combined_rendered_output
                psnr_terrain = compute_psnr(
                    batch["context"]["image_b3hw"][0],
                    terrain_rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                lpips_terrain = compute_lpips(
                    batch["context"]["image_b3hw"][0],
                    terrain_rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                ssim_terrain = compute_ssim(
                    batch["context"]["image_b3hw"][0],
                    terrain_rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                self.log("val/context/psnr", psnr_terrain, sync_dist=True)
                self.log("val/context/lpips", lpips_terrain, sync_dist=True)
                self.log("val/context/ssim", ssim_terrain, sync_dist=True)

                psnr_combined = compute_psnr(
                    batch["context"]["image_b3hw"][0],
                    terrain_combined_rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                lpips_combined = compute_lpips(
                    batch["context"]["image_b3hw"][0],
                    terrain_combined_rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                ssim_combined = compute_ssim(
                    batch["context"]["image_b3hw"][0],
                    terrain_combined_rendered_output.color[0, :num_context_frames, ...],
                ).mean()
                self.log("val/context/psnr_terrain_combined", psnr_combined, sync_dist=True)
                self.log("val/context/lpips_terrain_combined", lpips_combined, sync_dist=True)
                self.log("val/context/ssim_terrain_combined", ssim_combined, sync_dist=True)

                if batch["target"]["image_b3hw"].shape[1] > 0:
                    ssim_nvs = compute_ssim(
                        batch["target"]["image_b3hw"][0],
                        terrain_rendered_output.color[0, num_context_frames:, ...],
                    ).mean()
                    psnr_nvs = compute_psnr(
                        batch["target"]["image_b3hw"][0],
                        terrain_rendered_output.color[0, num_context_frames:, ...],
                    ).mean()
                    lpips_nvs = compute_lpips(
                        batch["target"]["image_b3hw"][0],
                        terrain_rendered_output.color[0, num_context_frames:, ...],
                    ).mean()

                    self.log("val/target_terrain/psnr", psnr_nvs, sync_dist=True)
                    self.log("val/target_terrain/ssim", ssim_nvs, sync_dist=True)
                    self.log("val/target_terrain/lpips", lpips_nvs, sync_dist=True)
                    ssim_nvs_combined = compute_ssim(
                        batch["target"]["image_b3hw"][0],
                        terrain_combined_rendered_output.color[0, num_context_frames:, ...],
                    ).mean()
                    psnr_nvs_combined = compute_psnr(
                        batch["target"]["image_b3hw"][0],
                        terrain_combined_rendered_output.color[0, num_context_frames:, ...],
                    ).mean()
                    lpips_nvs_combined = compute_lpips(
                        batch["target"]["image_b3hw"][0],
                        terrain_combined_rendered_output.color[0, num_context_frames:, ...],
                    ).mean()
                    self.log("val/target_terrain_combined/psnr", psnr_nvs_combined, sync_dist=True)
                    self.log("val/target_terrain_combined/ssim", ssim_nvs_combined, sync_dist=True)
                    self.log(
                        "val/target_terrain_combined/lpips", lpips_nvs_combined, sync_dist=True
                    )

            # ground level gaussians
            if "renders_ground" in output:
                ground_color = output["renders_ground"].color[0]  # b v 3 h w
                ground_depth = output["renders_ground"].depth[0]  # b v 1 h w
                ground_normal = (
                    output["renders_ground"].normal_from_depth[0] + 1.0
                ) / 2.0  # b v 3 h w
                ground_depth_viz = vis_depth_map(ground_depth)
                if batch["target"]["image_b3hw"].shape[0] > 0:
                    gt_image = torch.cat(
                        [batch["context"]["image_b3hw"][0], batch["target"]["image_b3hw"][0]], dim=0
                    )
                else:
                    gt_image = batch["context"]["image_b3hw"][0]
                ground_stacked = torch.cat(
                    [ground_color, gt_image, ground_depth_viz, ground_normal], dim=2
                )
                if "normal_b3hw" in batch["context"]:
                    gt_normal = (batch["context"]["normal_b3hw"][0] + 1) / 2
                    if (
                        "normal_b3hw" in batch["target"]
                        and torch.numel(batch["target"]["normal_b3hw"]) > 0
                    ):
                        gt_normal = torch.cat(
                            [gt_normal, (batch["target"]["normal_b3hw"][0] + 1) / 2], dim=0
                        )
                    ground_stacked = torch.cat((ground_stacked, gt_normal), dim=2)

                self._log_image(
                    "ground_rendered",
                    [Image.fromarray(prep_image(ground_stacked))],
                    step=self.global_step,
                )
                if self.train_cfg.debug_mode:
                    if not Path(self.train_cfg.debug_scratch_folder).exists():
                        Path(self.train_cfg.debug_scratch_folder).mkdir(parents=True, exist_ok=True)
                    Image.fromarray(prep_image(ground_stacked)).save(
                        f"{self.train_cfg.debug_scratch_folder}/val_ground_rendered.jpg"
                    )

            # satellite gaussians
            if "renders_terrain" in output:
                terrain_color = output["renders_terrain"].color[0]  # b v 3 h w
                terrain_depth = output["renders_terrain"].depth[0]  # b v 1 h w
                terrain_normal = (
                    output["renders_terrain"].normal_from_depth[0] + 1.0
                ) / 2.0  # b v 3 h w
                terrain_depth_viz = vis_depth_map(terrain_depth)
                if batch["target"]["image_b3hw"].shape[0] > 0:
                    gt_image = torch.cat(
                        [batch["context"]["image_b3hw"][0], batch["target"]["image_b3hw"][0]], dim=0
                    )
                else:
                    gt_image = batch["context"]["image_b3hw"][0]
                terrain_stacked = torch.cat(
                    [terrain_color, gt_image, terrain_depth_viz, terrain_normal], dim=2
                )

                if "normal_b3hw" in batch["context"]:
                    gt_normal = (batch["context"]["normal_b3hw"][0] + 1) / 2
                    if (
                        "normal_b3hw" in batch["target"]
                        and torch.numel(batch["target"]["normal_b3hw"]) > 0
                    ):
                        gt_normal = torch.cat(
                            [gt_normal, (batch["target"]["normal_b3hw"][0] + 1) / 2], dim=0
                        )
                    terrain_stacked = torch.cat((terrain_stacked, gt_normal), dim=2)

                self._log_image(
                    "terrain_rendered",
                    [Image.fromarray(prep_image(terrain_stacked))],
                    step=self.global_step,
                )
                if self.train_cfg.debug_mode:
                    if not Path(self.train_cfg.debug_scratch_folder).exists():
                        Path(self.train_cfg.debug_scratch_folder).mkdir(parents=True, exist_ok=True)
                    Image.fromarray(prep_image(terrain_stacked)).save(
                        f"{self.train_cfg.debug_scratch_folder}/val_terrain_rendered.jpg"
                    )

            # combined ground and satellite gaussians
            if "terrain_combined_renders" in output:
                terrain_color = output["terrain_combined_renders"].color[0]  # b v 3 h w
                terrain_depth = output["terrain_combined_renders"].depth[0]  # b v 1 h w
                terrain_normal = (
                    output["terrain_combined_renders"].normal_from_depth[0] + 1.0
                ) / 2.0  # b v 3 h w
                terrain_depth_viz = vis_depth_map(terrain_depth)
                if batch["target"]["image_b3hw"].shape[0] > 0:
                    gt_image = torch.cat(
                        [batch["context"]["image_b3hw"][0], batch["target"]["image_b3hw"][0]], dim=0
                    )
                else:
                    gt_image = batch["context"]["image_b3hw"][0]
                terrain_stacked = torch.cat(
                    [terrain_color, gt_image, terrain_depth_viz, terrain_normal], dim=2
                )
                if "normal_b3hw" in batch["context"]:
                    gt_normal = (batch["context"]["normal_b3hw"][0] + 1) / 2
                    if (
                        "normal_b3hw" in batch["target"]
                        and torch.numel(batch["target"]["normal_b3hw"]) > 0
                    ):
                        gt_normal = torch.cat(
                            [gt_normal, (batch["target"]["normal_b3hw"][0] + 1) / 2], dim=0
                        )
                    terrain_stacked = torch.cat((terrain_stacked, gt_normal), dim=2)
                self._log_image(
                    "terrain_rendered_combined",
                    [Image.fromarray(prep_image(terrain_stacked))],
                    step=self.global_step,
                )
                if self.train_cfg.debug_mode:
                    if not Path(self.train_cfg.debug_scratch_folder).exists():
                        Path(self.train_cfg.debug_scratch_folder).mkdir(parents=True, exist_ok=True)
                    Image.fromarray(prep_image(terrain_stacked)).save(
                        f"{self.train_cfg.debug_scratch_folder}/val_terrain_rendered_combined.jpg"
                    )

    def test_step(
        self,
        batch: dict,
        batch_idx: int,
    ):
        torch.set_float32_matmul_precision("high")

        b, v, _, h, w = batch["context"]["image_b3hw"].shape
        assert b == 1
        images = batch["context"]["image_b3hw"]

        # output with only context images
        with torch.amp.autocast("cuda", enabled=True):
            output_context = self.get_model_outputs_for_batch(batch, mode="test")
        num_context_frames = images.shape[1]

        # outdict for single batch
        out_dict = defaultdict(dict)

        # Anysplat style NVS metrics computation
        # Compute camera poses for all context + target images
        if self.gaussian_head is not None and self.test_cfg.compute_nvs_metrics:
            all_images = torch.cat(
                [batch["context"]["image_b3hw"], batch["target"]["image_b3hw"]], dim=1
            ).to(torch.bfloat16)
            if batch.get("meta", None) is not None and batch["meta"].get("sat", None) is not None:
                batch["meta"]["sat"] = batch["meta"]["sat"].to(torch.bfloat16)

            with torch.amp.autocast("cuda", enabled=False, dtype=torch.bfloat16):
                output_aggregator_dict = self.aggregator(all_images, meta=batch.get("meta", None))
            aggregated_tokens_list = output_aggregator_dict["output_list"]
            with torch.amp.autocast("cuda", enabled=False):
                aggregated_tokens_list = [t.float() for t in aggregated_tokens_list]
                all_pose_enc_list = self.camera_head(aggregated_tokens_list)
                extrinsics, intrinsics = pose_encoding_to_extri_intri(
                    pose_encoding=all_pose_enc_list[-1],
                    image_size_hw=images.shape[-2:],
                    anysplat_arch=self.anysplat_arch,
                )
                pred_all_extrinsic = extrinsics  # w2cs
                pred_all_intrinsic = intrinsics

            extrinsic_padding = (
                torch.tensor(
                    [0, 0, 0, 1], device=pred_all_extrinsic.device, dtype=pred_all_extrinsic.dtype
                )
                .view(1, 1, 1, 4)
                .repeat(b, all_images.shape[1], 1, 1)
            )
            pred_all_extrinsic = torch.cat(
                [pred_all_extrinsic, extrinsic_padding], dim=2
            ).inverse()  # c2ws

            pred_all_context_extrinsic, pred_all_target_extrinsic = (
                pred_all_extrinsic[:, :num_context_frames],
                pred_all_extrinsic[:, num_context_frames:],
            )
            _pred_all_context_intrinsic, pred_all_target_intrinsic = (
                pred_all_intrinsic[:, :num_context_frames],
                pred_all_intrinsic[:, num_context_frames:],
            )

            pred_context_pose, pred_context_intrinsics = (
                output_context["extrinsics_b44"],  # w2cs
                output_context["intrinsics_b33"],
            )

            pred_context_pose = torch.cat(
                [pred_context_pose, extrinsic_padding[:, :num_context_frames]], dim=2
            ).inverse()  # c2w

            scale_factor = (
                pred_context_pose[:, :, :3, 3].mean()
                / pred_all_context_extrinsic[:, :, :3, 3].mean()
            )

            if num_context_frames == 1:
                scale_factor = torch.tensor(1.0, device=scale_factor.device)

            scale_factor = torch.abs(scale_factor)

            # Better way to compute scale factor?
            # mag_context = torch.linalg.norm(pred_context_pose[:, :, :3, 3], dim=-1).mean()
            # mag_pred = torch.linalg.norm(pred_all_context_extrinsic[:, :, :3, 3], dim=-1).mean()
            # scale_factor = mag_context / (mag_pred + 1e-8)

            pred_all_target_extrinsic[..., :3, 3] = (
                pred_all_target_extrinsic[..., :3, 3] * scale_factor
            )
            pred_all_context_extrinsic[..., :3, 3] = (
                pred_all_context_extrinsic[..., :3, 3] * scale_factor
            )

            batch_with_target_poses = deepcopy(batch)
            batch_with_target_poses["target"]["extrinsics_b44"] = pred_all_target_extrinsic
            batch_with_target_poses["target"]["intrinsics_b33"] = pred_all_target_intrinsic

            batch_with_target_poses["context"][
                "extrinsics_b44"
            ] = pred_context_pose  # TODO: should I use new computed extrinsics or old ones here?
            batch_with_target_poses["context"]["intrinsics_b33"] = pred_context_intrinsics

            all_output = self.get_model_outputs_for_batch(
                batch_with_target_poses, mode="test", use_batch_pose=True
            )

            all_renders = ["renders_ground"]
            if "renders_terrain" in all_output:
                all_renders.append("renders_terrain")
            if "renders_combined" in all_output:
                all_renders.append("renders_combined")

            for render_key in all_renders:
                render_output = all_output[render_key]
                render_mode = render_key.split("_")[-1]  # ground, terrain, combined

                if batch["context"].get("valid_mask_bhw1", None) is not None:
                    mask = batch["context"]["valid_mask_bhw1"][0]
                    gt_context = batch["context"]["image_b3hw"][0] * mask.permute(
                        0, 3, 1, 2
                    ).repeat(1, 3, 1, 1)

                    pred_context = render_output.color[0, :num_context_frames, ...] * mask.permute(
                        0, 3, 1, 2
                    ).repeat(1, 3, 1, 1)
                else:
                    gt_context = batch["context"]["image_b3hw"][0]
                    pred_context = render_output.color[0, :num_context_frames, ...]

                gt_target = pred_target = None
                sky_mask_context = sky_mask_target = None
                if batch["target"]["image_b3hw"].shape[1] > 0:
                    if batch["target"].get("valid_mask_bhw1", None) is not None:
                        mask = batch["target"]["valid_mask_bhw1"][0]
                        gt_target = batch["target"]["image_b3hw"][0] * mask.permute(
                            0, 3, 1, 2
                        ).repeat(1, 3, 1, 1)
                        pred_target = render_output.color[
                            0, num_context_frames:, ...
                        ] * mask.permute(0, 3, 1, 2).repeat(1, 3, 1, 1)
                    else:
                        gt_target = batch["target"]["image_b3hw"][0]
                        pred_target = render_output.color[0, num_context_frames:, ...]

                # Terrain gaussians cannot see sky regions, so mask them out for fair metric computation
                if render_mode == "terrain":
                    if "sky_mask_bhw1" in batch["context"]:
                        sky_mask_context = batch["context"]["sky_mask_bhw1"][0]
                        gt_context = gt_context * sky_mask_context.permute(0, 3, 1, 2).repeat(
                            1, 3, 1, 1
                        )
                        pred_context = pred_context * sky_mask_context.permute(0, 3, 1, 2).repeat(
                            1, 3, 1, 1
                        )

                    if (
                        "sky_mask_bhw1" in batch["target"]
                        and batch["target"]["image_b3hw"].shape[1] > 0
                    ):
                        sky_mask_target = batch["target"]["sky_mask_bhw1"][0]
                        gt_target = gt_target * sky_mask_target.permute(0, 3, 1, 2).repeat(
                            1, 3, 1, 1
                        )
                        pred_target = pred_target * sky_mask_target.permute(0, 3, 1, 2).repeat(
                            1, 3, 1, 1
                        )

                    # save sky masks for evaluation
                    for i in range(
                        sky_mask_context.shape[0] if sky_mask_context is not None else 0
                    ):
                        sky_mask_save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/sky_mask/context_{batch['context']['index'][0][i]}.jpg"
                        if not Path(sky_mask_save_name).parent.exists():
                            Path(sky_mask_save_name).parent.mkdir(parents=True, exist_ok=True)
                        sky_mask_img = to_pil_image(sky_mask_context[i, ..., 0].cpu())
                        sky_mask_img.save(sky_mask_save_name)

                    for i in range(sky_mask_target.shape[0] if sky_mask_target is not None else 0):
                        sky_mask_save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/sky_mask/target_{batch['target']['index'][0][i]}.jpg"
                        if not Path(sky_mask_save_name).parent.exists():
                            Path(sky_mask_save_name).parent.mkdir(parents=True, exist_ok=True)
                        sky_mask_img = to_pil_image(sky_mask_target[i, ..., 0].cpu())
                        sky_mask_img.save(sky_mask_save_name)

                psnr = compute_psnr(
                    gt_context,
                    pred_context,
                ).mean()
                has_target = gt_target is not None and gt_target.shape[0] > 0
                psnr_nvs = (
                    compute_psnr(gt_target, pred_target).mean()
                    if has_target
                    else torch.tensor(float("nan"), device=gt_context.device)
                )
                ssim = compute_ssim(
                    gt_context,
                    pred_context,
                ).mean()
                ssim_nvs = (
                    compute_ssim(gt_target, pred_target).mean()
                    if has_target
                    else torch.tensor(float("nan"), device=gt_context.device)
                )
                lpips = compute_lpips(
                    gt_context,
                    pred_context,
                ).mean()
                lpips_nvs = (
                    compute_lpips(gt_target, pred_target).mean()
                    if has_target
                    else torch.tensor(float("nan"), device=gt_context.device)
                )

                num_target_frames = render_output.color.shape[1] - num_context_frames

                def _combined(context_metric, nvs_metric):
                    # Without target views the nvs metric is NaN; fall back to the context metric.
                    if not has_target or num_target_frames == 0:
                        return context_metric
                    return (
                        context_metric * num_context_frames + nvs_metric * num_target_frames
                    ) / (num_context_frames + num_target_frames)

                all_metrics = {
                    "lpips": _combined(lpips, lpips_nvs),
                    "lpips_nvs": lpips_nvs,
                    "lpips_context": lpips,
                    "ssim": _combined(ssim, ssim_nvs),
                    "ssim_nvs": ssim_nvs,
                    "ssim_context": ssim,
                    "psnr": _combined(psnr, psnr_nvs),
                    "psnr_nvs": psnr_nvs,
                    "psnr_context": psnr,
                }
                # self.log_dict(all_metrics)
                self.print_preview_metrics(
                    all_metrics, scene=batch["scene"][0], render_mode=render_mode
                )

                out_dict[f"{render_mode}_nvs"] = all_metrics

                if self.test_cfg.save_outputs:
                    save_image(
                        render_output.color[0],
                        f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/color/all_pred.jpg",
                    )
                    combined_batch = combine_context_and_target(deepcopy(batch))
                    save_image(
                        combined_batch["target"]["image_b3hw"][0],
                        f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/color/all_gt.jpg",
                    )

                    num_context_frames = batch["context"]["index"].shape[1]
                    # save rendered images individually
                    for i in range(render_output.color.shape[1]):
                        rendered_img = render_output.color[0, i, ...]
                        rendered_img = to_pil_image(rendered_img.cpu())
                        gt_img = combined_batch["target"]["image_b3hw"][0, i, ...]
                        gt_img = to_pil_image(gt_img.cpu())

                        depth_img = vis_depth_map(
                            render_output.depth[0, i, ...].cpu(),
                        )
                        depth_img = to_pil_image(depth_img)

                        if i < num_context_frames:
                            fname = f"context_{batch['context']['index'][0][i]}"
                        else:
                            fname = f"nvs_{batch['target']['index'][0][i - num_context_frames]}"
                        rgb_save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/color/{fname}.jpg"
                        gt_save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/color/{fname}_gt.jpg"
                        depth_save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/depth/{fname}.jpg"

                        sky_mask_save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/sky_mask/{fname}.jpg"

                        if not Path(rgb_save_name).parent.exists():
                            Path(rgb_save_name).parent.mkdir(parents=True, exist_ok=True)
                        if not Path(depth_save_name).parent.exists():
                            Path(depth_save_name).parent.mkdir(parents=True, exist_ok=True)
                        if not Path(gt_save_name).parent.exists():
                            Path(gt_save_name).parent.mkdir(parents=True, exist_ok=True)
                        if not Path(sky_mask_save_name).parent.exists():
                            Path(sky_mask_save_name).parent.mkdir(parents=True, exist_ok=True)

                        rendered_img.save(rgb_save_name)
                        depth_img.save(depth_save_name)
                        gt_img.save(gt_save_name)
                        if render_output.normal_from_depth is not None:
                            normal_save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/{render_mode}/normal/{fname}.jpg"
                            if not Path(normal_save_name).parent.exists():
                                Path(normal_save_name).parent.mkdir(parents=True, exist_ok=True)
                            normal_from_depth_img = (
                                render_output.normal_from_depth[0, i, ...] + 1
                            ) / 2
                            normal_from_depth_img = to_pil_image(normal_from_depth_img.cpu())
                            normal_from_depth_img.save(normal_save_name)

        if self.depth_head is not None and self.test_cfg.compute_depth_metrics:
            b, v, h, w, _ = output_context["depth"].shape
            pred_depth = output_context["depth"][0]
            gt_depth = batch["context"]["depth_bhw1"][0]
            abs_diff, abs_rel, delta_25, delta_10 = compute_depth_metrics(
                pred=pred_depth.squeeze(-1), gt=gt_depth.squeeze(-1)
            )
            depth_metrics = {
                "abs_diff": abs_diff.item(),
                "abs_rel": abs_rel.item(),
                "delta_25": delta_25.item(),
                "delta_10": delta_10.item(),
            }
            out_dict["depth"] = depth_metrics

            if self.test_cfg.save_outputs:
                # visualize depth
                pred_depth_vis = vis_depth_map(pred_depth)
                gt_depth_vis = vis_depth_map(gt_depth)
                input_img = images[0]
                stacked_images = torch.cat([input_img, pred_depth_vis, gt_depth_vis], dim=0)
                save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/depth/all_pred.jpg"
                if not Path(save_name).parent.exists():
                    Path(save_name).parent.mkdir(parents=True, exist_ok=True)
                save_image(stacked_images, save_name)

        if self.sat_camera_head is not None and self.test_cfg.compute_3dof_metrics:
            assert "uvr" in output_context, "UVR output is missing from the model output"
            if v > 1:
                logger.warning(
                    f"Found {v} views in the test batch for satellite camera pose prediction. Using only the first view for evaluation metrics."
                )
                output_context["uvr"] = output_context["uvr"][
                    :, 0:1, ...
                ]  # use only the first view for evaluation
                batch["meta"]["context_uv"] = batch["meta"]["context_uv"][:, 0:1, ...]
                batch["meta"]["context_r"] = batch["meta"]["context_r"][:, 0:1, ...].unsqueeze(0)
            uv_error = compute_uv_error(
                batch["meta"]["context_uv"], output_context["uvr"][0, :, :2]
            ).mean()
            r_error = compute_r_error(
                batch["meta"]["context_r"], output_context["uvr"][0, :, 2:]
            ).mean()
            longitudinal_error_meters = (
                compute_uv_error(
                    batch["meta"]["context_uv"][:, :, 0:1], output_context["uvr"][0, :, 0:1]
                ).mean()
                / batch["meta"]["pixels_per_meter"]
            )
            lateral_error_meters = (
                compute_uv_error(
                    batch["meta"]["context_uv"][:, :, 1:2], output_context["uvr"][0, :, 1:2]
                ).mean()
                / batch["meta"]["pixels_per_meter"]
            )

            uv_error_meters = uv_error / batch["meta"]["pixels_per_meter"]

            gt_shifts_pixels_u = (
                batch["meta"]["sat"].shape[-2] // 2 - batch["meta"]["context_uv"][0, 0, 0] - 1
            )
            gt_shifts_pixels_v = (
                batch["meta"]["sat"].shape[-1] // 2 - batch["meta"]["context_uv"][0, 0, 1] - 1
            )
            gt_shifts_meters_u = gt_shifts_pixels_u / batch["meta"]["pixels_per_meter"]
            gt_shifts_meters_v = gt_shifts_pixels_v / batch["meta"]["pixels_per_meter"]

            all_metrics = {}
            all_metrics["uv_error"] = uv_error.item()
            all_metrics["uv_error_meters"] = uv_error_meters.item()
            all_metrics["r_error"] = r_error.item()
            all_metrics["gt_shifts_meters_u"] = gt_shifts_meters_u.item()
            all_metrics["gt_shifts_meters_v"] = gt_shifts_meters_v.item()
            all_metrics["longitudinal_error_meters"] = longitudinal_error_meters.item()
            all_metrics["lateral_error_meters"] = lateral_error_meters.item()

            out_dict["sat_camera"] = all_metrics

            self.print_preview_metrics(all_metrics, scene=batch["scene"][0], mode="sat_camera")

            if self.test_cfg.save_outputs:
                uv = output_context["uvr"][0, 0, :2]
                r = output_context["uvr"][0, 0, 2:]
                gt_uv = batch["meta"]["context_uv"][0, 0, ...]
                gt_r = batch["meta"]["context_r"][0, 0, ...]
                img = np.array(to_pil_image(batch["meta"]["sat"][0, 0].detach().cpu()))
                cv2_draw_camera_pose(
                    img,
                    pose=(*uv.cpu().numpy(), *r.cpu().numpy()),
                    color=(0, 255, 0),
                )
                cv2_draw_camera_pose(
                    img,
                    pose=(*gt_uv.cpu().numpy(), *gt_r.cpu().numpy()),
                    color=(255, 0, 0),
                )
                if "uv_logits" in output_context:
                    uv_logits = output_context["uv_logits"][0, 0, ...].detach()
                    uv_logits = visualize_uv_logits(uv_logits)
                    img = (img * 0.5 + uv_logits * 0.5).astype(np.uint8)

                fname = batch["context"]["fname"][0][0]
                save_name = (
                    f"{self.test_cfg.output_path}/{batch['scene'][0]}/sat_camera/{fname}.jpg"
                )
                if not Path(save_name).parent.exists():
                    Path(save_name).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(save_name)

        if self.camera_head is not None:
            assert (
                "pose_enc" in output_context
            ), "Pose encoding output is missing from the model output"
            gt_pose_encoding = extri_intri_to_pose_encoding(
                batch["context"]["extrinsics_b44"],
                batch["context"]["intrinsics_b33"],
                (batch["context"]["image_b3hw"].shape[3], batch["context"]["image_b3hw"].shape[4]),
                pose_encoding_type="absT_quaR_FoV",
            )

            cameras = visualize_debug_cameras(output_context, batch)
            camera_save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/cameras/vis.jpg"
            if not Path(camera_save_name).parent.exists():
                Path(camera_save_name).parent.mkdir(parents=True, exist_ok=True)
            cameras.save(camera_save_name)
            loss_T = (output_context["pose_enc"][..., :3] - gt_pose_encoding[..., :3]).abs().mean()
            loss_R = (
                (output_context["pose_enc"][..., 3:7] - gt_pose_encoding[..., 3:7]).abs().mean()
            )
            loss_fl = (output_context["pose_enc"][..., 7:] - gt_pose_encoding[..., 7:]).abs().mean()

            camera_metrics = {
                "abs_T_error": loss_T.item(),
                "abs_R_error": loss_R.item(),
                "abs_FoV_error": loss_fl.item(),
            }
            out_dict["camera"] = camera_metrics
            # self.print_preview_metrics(camera_metrics, scene=batch["scene"][0], mode="camera")

        if self.terrain_3dgs_head is not None and batch.get("meta", None) is not None:
            # ground renders from satellite gaussians
            if self.test_cfg.save_outputs:
                save_name = f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain/all_vis.jpg"
                terrain_stacked = visualize_debug_terrain_output(batch=batch, output=output_context)
                if not Path(save_name).parent.exists():
                    Path(save_name).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(prep_image(terrain_stacked)).save(save_name)
                save_image(
                    batch["meta"]["sat"][0],
                    f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain/sat.jpg",
                )
                save_image(
                    vis_depth_map(output_context["terrain_height_bvhw1"][0]),
                    f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain/pred_terrain.jpg",
                )
                save_image(
                    confidence_map(output_context["terrain_conf"][0]),
                    f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain/confidence_map.jpg",
                )
                if "terrain_map_bhw1" in batch["meta"]:
                    save_image(
                        vis_depth_map(batch["meta"]["terrain_map_bhw1"][0]),
                        f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain/gt_terrain.jpg",
                    )
                save_image(
                    output_context["bev_colors_combined"][0],
                    f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain/bev_combined_color.jpg",
                )
                save_image(
                    output_context["bev_colors_ground"][0],
                    f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain/bev_ground_color.jpg",
                )
                save_image(
                    vis_depth_map(output_context["bev_height_terrain"][0]),
                    f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain/bev_terrain_height_3dgs.jpg",
                )

                # Optional BEV depth projection debug: GT context depth vs predicted depth.
                has_bev_inputs = (
                    "sat" in batch["meta"]
                    and "context_extrinsics_pre_norm_b44" in batch["meta"]
                    and "context_uv" in batch["meta"]
                    and "context_r" in batch["meta"]
                    and "pixels_per_meter" in batch["meta"]
                    and "depth" in output_context
                )
                if has_bev_inputs:
                    sat_img_rgb = np.array(to_pil_image(batch["meta"]["sat"][0, 0].float()))
                    bev_outputs = render_bev_projected_depth_visualizations(
                        sat_img_rgb=sat_img_rgb,
                        context_intrinsics_b33=batch["context"]["intrinsics_b33"][0],
                        context_depth_bhw1=batch["context"]["depth_bhw1"][0],
                        context_extrinsics_pre_norm_b44=batch["meta"][
                            "context_extrinsics_pre_norm_b44"
                        ][0],
                        context_uv_b2=batch["meta"]["context_uv"][0],
                        context_r_b=batch["meta"]["context_r"][0],
                        pixels_per_meter=float(
                            batch["meta"]["pixels_per_meter"].reshape(-1)[0].item()
                        ),
                        meta_scale=batch["scale"],
                        output_depth_bhw1=output_context["depth"][0],
                        output_depth_is_scene_normalized=True,
                        output_depth_mask_with_context_sky=True,
                        context_sky_mask_bhw1=(
                            batch["context"]["sky_mask_bhw1"][0]
                            if "sky_mask_bhw1" in batch["context"]
                            else None
                        ),
                        viz_point_radius=1,
                        sample_step=4,
                    )

                    terrain_dir = f"{self.test_cfg.output_path}/{batch['scene'][0]}/terrain"
                    Image.fromarray(bev_outputs["bev_depth_sat_overlay"][..., ::-1]).save(
                        f"{terrain_dir}/bev_projected_depth_context_gt_and_pred_depth.jpg"
                    )
                    Image.fromarray(bev_outputs["bev_depth_sat_overlay_gt"][..., ::-1]).save(
                        f"{terrain_dir}/bev_projected_depth_context_gt_depth_only.jpg"
                    )
                    if "bev_projected_depth_pred" in bev_outputs:
                        Image.fromarray(bev_outputs["bev_projected_depth_pred"][..., ::-1]).save(
                            f"{terrain_dir}/bev_projected_depth_pred_depth_only.jpg"
                        )
                    if "bev_depth_sat_overlay_pred" in bev_outputs:
                        Image.fromarray(bev_outputs["bev_depth_sat_overlay_pred"][..., ::-1]).save(
                            f"{terrain_dir}/bev_projected_depth_pred_depth_only_sat_overlay.jpg"
                        )
                    Image.fromarray(bev_outputs["bev_depth_sat_overlay"][..., ::-1]).save(
                        f"{terrain_dir}/bev_depth_sat_overlay_context_gt_and_pred_depth.jpg"
                    )
                    Image.fromarray(
                        bev_outputs["bev_projected_depth_with_poses_and_cam_points"][..., ::-1]
                    ).save(
                        f"{terrain_dir}/bev_projected_depth_with_poses_and_cam_points_context_gt_and_pred_depth.jpg"
                    )
                    with open(f"{terrain_dir}/bev_projected_depth_stats.json", "w") as f:
                        json.dump(bev_outputs["stats"], f, indent=2)

        if self.test_cfg.save_ply:
            # save only once per scene
            ground_gaussians = output_context["gaussians"]
            if not Path(f"{self.test_cfg.output_path}/{batch['scene'][0]}/ply/").exists():
                Path(f"{self.test_cfg.output_path}/{batch['scene'][0]}/ply/").mkdir(
                    parents=True, exist_ok=True
                )
            ground_mask = batch["context"]["valid_mask_bhw1"].bool()
            if "sky_mask_bhw1" in batch["context"]:
                sky_mask = batch["context"]["sky_mask_bhw1"] > 0.5
                ground_mask = ground_mask & sky_mask

            ground_gaussians = ground_gaussians.filter_by_mask(ground_mask)
            ground_gaussians.save_ply(
                f"{self.test_cfg.output_path}/{batch['scene'][0]}/ply/ground_gaussians.ply"
            )

            terrain_gaussians = output_context.get("terrain_gaussians", None)
            if terrain_gaussians is not None:
                combined_gaussians = ground_gaussians + terrain_gaussians
                terrain_gaussians.save_ply(
                    f"{self.test_cfg.output_path}/{batch['scene'][0]}/ply/terrain_gaussians.ply"
                )
            else:
                combined_gaussians = ground_gaussians

            combined_gaussians.save_ply(
                f"{self.test_cfg.output_path}/{batch['scene'][0]}/ply/combined_gaussians.ply"
            )

        out_dict["scene"] = batch["scene"][0]

        self.test_step_outputs.append(out_dict)

    def on_test_epoch_end(self):
        """ """
        outputs = self.test_step_outputs

        sat_camera_metrics = defaultdict(list)
        depth_metrics = defaultdict(list)
        camera_metrics = defaultdict(list)

        self.ground_nvs_metrics = defaultdict(list)
        self.terrain_nvs_metrics = defaultdict(list)
        self.combined_nvs_metrics = defaultdict(list)

        sats = {}
        uvrs = {}

        output_path = Path(self.test_cfg.output_path)

        for out in outputs:
            scene = out["scene"]
            if "sat_camera" in out:
                sat_camera_metrics[scene].append(out["sat_camera"])
            if "depth" in out:
                depth_metrics[scene].append(out["depth"])
            if "ground_nvs" in out:
                self.ground_nvs_metrics[scene].append(out["ground_nvs"])
            if "terrain_nvs" in out:
                self.terrain_nvs_metrics[scene].append(out["terrain_nvs"])
            if "combined_nvs" in out:
                self.combined_nvs_metrics[scene].append(out["combined_nvs"])
            if "sat" in out:
                sats[scene] = out["sat"]
            if "uvr" in out:
                uvrs[scene] = out["uvr"]
            if "camera" in out:
                camera_metrics[scene].append(out["camera"])

        # NVS metrics
        if self.test_cfg.compute_nvs_metrics:
            modes = ["ground_nvs"]
            if "terrain_nvs" in outputs[0]:
                modes.append("terrain_nvs")
            if "combined_nvs" in outputs[0]:
                modes.append("combined_nvs")

            for render_key in modes:
                render_mode = render_key.split("_")[0]  # ground, terrain, combined

                psnr = []
                ssim = []
                lpips = []

                psnr_nvs = []
                ssim_nvs = []
                lpips_nvs = []

                psnr_context = []
                ssim_context = []
                lpips_context = []

                for scene, metrics in getattr(self, f"{render_mode}_nvs_metrics").items():
                    for sequence in metrics:
                        if "psnr" in sequence:
                            psnr.append(sequence["psnr"])
                        if "ssim" in sequence:
                            ssim.append(sequence["ssim"])
                        if "lpips" in sequence:
                            lpips.append(sequence["lpips"])
                        if "psnr_nvs" in sequence:
                            psnr_nvs.append(sequence["psnr_nvs"])
                        if "ssim_nvs" in sequence:
                            ssim_nvs.append(sequence["ssim_nvs"])
                        if "lpips_nvs" in sequence:
                            lpips_nvs.append(sequence["lpips_nvs"])
                        if "psnr_context" in sequence:
                            psnr_context.append(sequence["psnr_context"])
                        if "ssim_context" in sequence:
                            ssim_context.append(sequence["ssim_context"])
                        if "lpips_context" in sequence:
                            lpips_context.append(sequence["lpips_context"])

                def _finite_mean(values):
                    if len(values) == 0:
                        return float("nan"), 0, 0
                    tensor_values = torch.tensor(values)
                    finite_values = tensor_values[torch.isfinite(tensor_values)]
                    if finite_values.numel() == 0:
                        return float("nan"), 0, tensor_values.numel()
                    non_finite_count = tensor_values.numel() - finite_values.numel()
                    return finite_values.mean().item(), finite_values.numel(), non_finite_count

                avg_psnr, psnr_finite_count, psnr_non_finite_count = _finite_mean(psnr)
                avg_ssim, _, _ = _finite_mean(ssim)
                avg_lpips, _, _ = _finite_mean(lpips)
                avg_psnr_nvs, psnr_nvs_finite_count, psnr_nvs_non_finite_count = _finite_mean(
                    psnr_nvs
                )
                avg_ssim_nvs, _, _ = _finite_mean(ssim_nvs)
                avg_lpips_nvs, _, _ = _finite_mean(lpips_nvs)
                avg_psnr_context, psnr_context_finite_count, psnr_context_non_finite_count = (
                    _finite_mean(psnr_context)
                )
                avg_ssim_context, _, _ = _finite_mean(ssim_context)
                avg_lpips_context, _, _ = _finite_mean(lpips_context)
                save_dict = {
                    "avg_psnr": avg_psnr,
                    "avg_ssim": avg_ssim,
                    "avg_lpips": avg_lpips,
                    "avg_psnr_nvs": avg_psnr_nvs,
                    "avg_ssim_nvs": avg_ssim_nvs,
                    "avg_lpips_nvs": avg_lpips_nvs,
                    "avg_psnr_context": avg_psnr_context,
                    "avg_ssim_context": avg_ssim_context,
                    "avg_lpips_context": avg_lpips_context,
                }

                print("----------------------------------\n")
                print(f"Render mode: {render_mode}")
                print(f"Average PSNR: {avg_psnr}")
                print(f"Average SSIM: {avg_ssim}")
                print(f"Average LPIPS: {avg_lpips}")
                print(f"Average PSNR NVS: {avg_psnr_nvs}")
                print(f"Average SSIM NVS: {avg_ssim_nvs}")
                print(f"Average LPIPS NVS: {avg_lpips_nvs}")
                print(f"Average PSNR Context: {avg_psnr_context}")
                print(f"Average SSIM Context: {avg_ssim_context}")
                print(f"Average LPIPS Context: {avg_lpips_context}")
                print(
                    f"PSNR finite/non-finite counts (all, nvs, context): "
                    f"{psnr_finite_count}/{psnr_non_finite_count}, "
                    f"{psnr_nvs_finite_count}/{psnr_nvs_non_finite_count}, "
                    f"{psnr_context_finite_count}/{psnr_context_non_finite_count}"
                )
                print("----------------------------------\n")

                # Save the metrics to a file
                if self.test_cfg.save_outputs:
                    save_name = output_path / f"{render_mode}_nvs_metrics.json"
                    with open(save_name, "w") as f:
                        json.dump(save_dict, f, indent=4)
                    logger.info(f"Saved {render_mode} NVS metrics to {save_name}")

        if sats is not None:
            for scene, sattellite in sats.items():
                uvr = uvrs[scene][0][0]
                uv = uvr[:2]
                r = uvr[2:]
                sat = sattellite[0][0]

                sat = to_pil_image(sat.detach().cpu())
                sat.save(f"{self.test_cfg.output_path}/{scene}/sat.jpg")
                sat = np.array(sat)

                cv2_draw_camera_pose(
                    sat,
                    pose=(*uv.cpu().numpy(), r.cpu().numpy()),
                    color=(0, 255, 0),
                )
                Image.fromarray(sat).save(f"{self.test_cfg.output_path}/{scene}/sat_pose.jpg")

        # 3DoF metrics
        if self.test_cfg.compute_3dof_metrics:
            uv_error = []
            r_error = []
            uv_error_meters = []
            longitudinal_error_meters = []
            lateral_error_meters = []
            gt_shifts_meters_u = []
            gt_shifts_meters_v = []

            for scene, metrics in sat_camera_metrics.items():
                for sequence in metrics:
                    if "uv_error" in sequence:
                        uv_error.append(sequence["uv_error"])
                    if "uv_error_meters" in sequence:
                        uv_error_meters.append(sequence["uv_error_meters"])
                    if "r_error" in sequence:
                        r_error.append(sequence["r_error"])
                    if "gt_shifts_meters_u" in sequence:
                        gt_shifts_meters_u.append(sequence["gt_shifts_meters_u"])
                    if "gt_shifts_meters_v" in sequence:
                        gt_shifts_meters_v.append(sequence["gt_shifts_meters_v"])
                    if "longitudinal_error_meters" in sequence:
                        longitudinal_error_meters.append(sequence["longitudinal_error_meters"])
                    if "lateral_error_meters" in sequence:
                        lateral_error_meters.append(sequence["lateral_error_meters"])

            avg_uv_error = torch.tensor(uv_error).nanmean().item()
            median_uv_error = torch.tensor(uv_error).median().item()
            avg_r_error = torch.tensor(r_error).nanmean().item()
            median_avg_r_error = torch.tensor(r_error).median().item()
            avg_uv_error_meters = torch.tensor(uv_error_meters).nanmean().item()
            median_uv_error_meters = torch.tensor(uv_error_meters).median().item()
            avg_gt_shifts_meters_u = torch.tensor(gt_shifts_meters_u).nanmean().item()
            avg_gt_shifts_meters_v = torch.tensor(gt_shifts_meters_v).nanmean().item()
            avg_longitudinal_error_meters = torch.tensor(longitudinal_error_meters).nanmean().item()
            avg_lateral_error_meters = torch.tensor(lateral_error_meters).nanmean().item()

            save_dict = {
                "avg_uv_error": avg_uv_error,
                "avg_r_error": avg_r_error,
                "avg_uv_error_meters": avg_uv_error_meters,
                "avg_gt_shifts_meters_u": avg_gt_shifts_meters_u,
                "avg_gt_shifts_meters_v": avg_gt_shifts_meters_v,
                "avg_longitudinal_error_meters": avg_longitudinal_error_meters,
                "avg_lateral_error_meters": avg_lateral_error_meters,
                "median_uv_error": median_uv_error,
                "median_avg_r_error": median_avg_r_error,
                "median_uv_error_meters": median_uv_error_meters,
            }

            metrics = [1, 3, 5, 10, 20]  # meters
            angles = [1, 3, 5, 10, 15]  # degrees

            for metric in metrics:
                pred = (
                    torch.sum(torch.tensor(uv_error_meters) < metric) / len(uv_error_meters) * 100
                )
                save_dict[f"percentage_within_{metric}_meters"] = pred.item()

            for angle in angles:
                pred = torch.sum(torch.tensor(r_error) * 180 / math.pi < angle) / len(r_error) * 100
                save_dict[f"percentage_within_{angle}_degrees"] = pred.item()

            print("----------------------------------\n")
            print(f"Average UV error: {avg_uv_error}")
            print(f"Average R error: {avg_r_error}")
            print(f"Average UV error in meters: {avg_uv_error_meters}")
            print(f"Average GT shifts meters U: {avg_gt_shifts_meters_u}")
            print(f"Average GT shifts meters V: {avg_gt_shifts_meters_v}")
            print("----------------------------------\n")
            for metric in metrics:
                print(
                    f"Percentage of UV errors within {metric} meters: {save_dict[f'percentage_within_{metric}_meters']:.2f}%"
                )
            for angle in angles:
                print(
                    f"Percentage of R errors within {angle} degrees: {save_dict[f'percentage_within_{angle}_degrees']:.2f}%"
                )
            print("----------------------------------\n")

            # longitude and lateral errors
            for metric in metrics:
                pred = (
                    torch.sum(torch.tensor(longitudinal_error_meters) < metric)
                    / len(longitudinal_error_meters)
                    * 100
                )
                save_dict[f"longitudinal_percentage_within_{metric}_meters"] = pred.item()
                pred = (
                    torch.sum(torch.tensor(lateral_error_meters) < metric)
                    / len(lateral_error_meters)
                    * 100
                )
                save_dict[f"lateral_percentage_within_{metric}_meters"] = pred.item()

            print("----------------------------------\n")
            for metric in metrics:
                print(
                    f"Percentage of longitudinal errors within {metric} meters: {save_dict[f'longitudinal_percentage_within_{metric}_meters']:.2f}%"
                )
                print(
                    f"Percentage of lateral errors within {metric} meters: {save_dict[f'lateral_percentage_within_{metric}_meters']:.2f}%"
                )
            print("----------------------------------\n")

            # Save the metrics to a file
            output_file = output_path / "sat_camera_metrics.json"
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with output_file.open("w") as f:
                json.dump(save_dict, f, indent=4)

        if self.test_cfg.compute_depth_metrics:
            abs_diff = []
            abs_rel = []
            delta_25 = []
            delta_10 = []

            for scene, metrics in depth_metrics.items():
                for sequence in metrics:
                    if "abs_diff" in sequence:
                        abs_diff.append(sequence["abs_diff"])
                    if "abs_rel" in sequence:
                        abs_rel.append(sequence["abs_rel"])
                    if "delta_25" in sequence:
                        delta_25.append(sequence["delta_25"])
                    if "delta_10" in sequence:
                        delta_10.append(sequence["delta_10"])

            avg_abs_diff = torch.tensor(abs_diff).nanmean().item()
            avg_abs_rel = torch.tensor(abs_rel).nanmean().item()
            avg_delta_25 = torch.tensor(delta_25).nanmean().item()
            avg_delta_10 = torch.tensor(delta_10).nanmean().item()

            save_dict = {
                "avg_abs_diff": avg_abs_diff,
                "avg_abs_rel": avg_abs_rel,
                "avg_delta_25": avg_delta_25,
                "avg_delta_10": avg_delta_10,
            }

            print("----------------------------------\n")
            print(f"Average absolute difference: {avg_abs_diff}")
            print(f"Average absolute relative error: {avg_abs_rel}")
            print(f"Average delta 25: {avg_delta_25}")
            print(f"Average delta 10: {avg_delta_10}")
            print("----------------------------------\n")

            # Save the metrics to a file
            output_file = output_path / "depth_metrics.json"
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with output_file.open("w") as f:
                json.dump(save_dict, f, indent=4)

        if self.test_cfg.compute_camera_metrics:
            abs_T_error = []
            abs_R_error = []
            abs_FoV_error = []

            for scene, metrics in camera_metrics.items():
                for sequence in metrics:
                    if "abs_T_error" in sequence:
                        abs_T_error.append(sequence["abs_T_error"])
                    if "abs_R_error" in sequence:
                        abs_R_error.append(sequence["abs_R_error"])
                    if "abs_FoV_error" in sequence:
                        abs_FoV_error.append(sequence["abs_FoV_error"])

            avg_abs_T_error = torch.tensor(abs_T_error).nanmean().item()
            avg_abs_R_error = torch.tensor(abs_R_error).nanmean().item()
            avg_abs_FoV_error = torch.tensor(abs_FoV_error).nanmean().item()

            save_dict = {
                "avg_abs_T_error": avg_abs_T_error,
                "avg_abs_R_error": avg_abs_R_error,
                "avg_abs_FoV_error": avg_abs_FoV_error,
            }

            print("----------------------------------\n")
            print(f"Average absolute T error: {avg_abs_T_error}")
            print(f"Average absolute R error: {avg_abs_R_error}")
            print(f"Average absolute FoV error: {avg_abs_FoV_error}")
            print("----------------------------------\n")

            # Save the metrics to a file
            output_file = output_path / "camera_metrics.json"
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with output_file.open("w") as f:
                json.dump(save_dict, f, indent=4)

    def configure_optimizers(self):
        """
        Configure optimizers and learning rate schedules.
        """
        pretrained_components = []
        new_components = []

        new_names = []
        pretrained_names = []

        for name, component in self.model_components.items():
            if component is None:
                continue
            if name in self.model_components.keys() and name not in self.cfg.freeze:
                if name in [
                    "aggregator.sat_patch_embed",
                    "aggregator.meta_blocks",
                    "aggregator.sat_projector",
                    "sat_camera",
                    "terrain",
                    "terrain_3dgs",
                    "scale",
                ]:  # TODO: update this for new components
                    new_components.extend(component.parameters())
                    new_names.append(name)
                else:
                    if isinstance(component, (nn.Parameter, torch.Tensor)):
                        pretrained_components.append(component)
                    else:
                        pretrained_components.extend(component.parameters())
                    pretrained_names.append(name)

        logger.info(
            f"TRAINABLE COMPONENTS: New components: {new_names}; "
            f"Pretrained components: {pretrained_names}"
        )
        param_dicts = [
            {
                "params": new_components,
                "lr": self.optimizer_cfg.lr,
            },
            {
                "params": pretrained_components,
                "lr": (
                    self.optimizer_cfg.lr * self.optimizer_cfg.backbone_lr_multiplier
                    if self.optimizer_cfg.backbone_lr_multiplier > 0
                    else self.optimizer_cfg.lr
                ),
            },
        ]
        optimizer = torch.optim.AdamW(
            param_dicts, lr=self.optimizer_cfg.lr, weight_decay=0.05, betas=(0.9, 0.95)
        )
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 70000)

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step",  # Update every training step, not every epoch
                "frequency": 1,
            },
        }

    def set_freeze(self, freeze: Optional[List[str]] = None):
        """
        Freeze parts of the model and set them to eval mode.
        """
        if isinstance(freeze, str):
            assert freeze in self.model_components.keys(), f"unexpected freeze={freeze}"
            freeze = [freeze]
        elif isinstance(freeze, list):
            for f in freeze:
                assert f in self.model_components.keys(), f"unexpected freeze={f}"

        logger.info(f"Freezing {freeze} parameters")

        def freeze_all_params(module):
            try:
                for n, param in module.named_parameters():
                    param.requires_grad = False
            except AttributeError:
                # module is directly a parameter
                module.requires_grad = False

        for f in freeze:
            component = self.model_components.get(f, None)
            if component is not None:
                freeze_all_params(component)
                # Set frozen modules to eval mode (only if it's a module, not a parameter)
                if isinstance(component, torch.nn.Module):
                    component.eval()

    def print_preview_metrics(
        self,
        metrics: dict[str, float | Tensor],
        mode: Literal["nvs", "sat_camera", "depth"] = "nvs",
        scene: Optional[str] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        """Prints test metrics in a tabular format to console."""

        if render_mode is None:
            render_mode = ""

        running_metrics_attr = f"running_metrics_{render_mode}"
        running_steps_attr = f"running_metric_steps_{render_mode}"

        if getattr(self, running_metrics_attr, None) is None:
            setattr(self, running_metrics_attr, metrics)
            setattr(self, running_steps_attr, 1)
        else:
            s = getattr(self, running_steps_attr)
            current_running = getattr(self, running_metrics_attr)
            # update running average per metric key
            updated_running = {
                k: ((s * v) + metrics[k]) / (s + 1) for k, v in current_running.items()
            }
            setattr(self, running_metrics_attr, updated_running)
            setattr(self, running_steps_attr, s + 1)

        # metrics to display
        if mode == "nvs":
            metric_list = [
                "psnr",
                "lpips",
                "ssim",
                "psnr_nvs",
                "lpips_nvs",
                "ssim_nvs",
                "psnr_context",
                "lpips_context",
                "ssim_context",
            ]
        elif mode == "sat_camera":
            metric_list = [
                "uv_error",
                "uv_error_meters",
                "r_error",
                "longitudinal_error_meters",
                "lateral_error_meters",
            ]

        def print_metrics(runing_metric, current_metric):
            table = []

            # current scene
            row = [f"{current_metric[f'{metric}']:.3f}" for metric in metric_list]
            table.append((f"Current {scene}:", *row))

            # running average
            row = [f"{runing_metric[f'{metric}']:.3f}" for metric in metric_list]
            table.append(("Running Average:", *row))

            headers = [f"Render Mode {render_mode}"] + metric_list
            table = tabulate(table, headers)
            print(table)

        print_metrics(getattr(self, running_metrics_attr), metrics)

    # Useful debug to check gradient flow through model.
    # def on_after_backward(self):
    #   for name, param in self.named_parameters():
    #       if param.requires_grad:
    #           print(name, param.grad)
    #   quit()
