import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn

from osmsplat.heads.head_act import activate_3dof_pose
from osmsplat.layers import Mlp
from osmsplat.layers.block import Block


def argmax_pixel_angle_logits(
    pixel_logits: torch.Tensor, angle_logits: torch.Tensor
) -> torch.Tensor:
    """
    Get the pixel and angle with the highest logits.
    Args:
        pixel_logits: Tensor of shape (B, S, 518, 518)
        angle_logits: Tensor of shape (B, S, num_angle_bins)
    Returns:
        Tuple of tensors containing the pixel coordinates (B, S, 2) and angle (B, S, 1)
    """
    B, S, H, W = pixel_logits.shape
    flat_pixel = pixel_logits.reshape(B, S, -1)
    pixel_indices = flat_pixel.argmax(-1)  # (B, S)
    pixel_y, pixel_x = torch.div(pixel_indices, W, rounding_mode="floor"), pixel_indices % W

    angle_indices = angle_logits.argmax(-1, keepdim=True)  # (B, S, 1)
    angle = angle_indices * (
        2 * torch.tensor([math.pi], device=angle_indices.device) / angle_logits.shape[-1]
    )
    return torch.stack((pixel_x, pixel_y), dim=-1), angle  # (B, S, 2), (B, S, 1)


@dataclass
class SatCameraHeadConfig:
    """
    Configuration for the SatCameraHead.
    """

    dim_in: int = 1024
    trunk_depth: int = 1
    pose_encoding_type: Literal["3dof", "sincos", "bins"] = "sincos"
    num_heads: int = 16
    mlp_ratio: int = 4
    init_values: float = None
    uv_act: str = "softplus"  # regression: softplus
    angle_act: str = "linear"  # regression: softplus
    mode: str = "simple"


class SatCameraHead(nn.Module):
    """
    SatCameraHead predicts 3DoF camera parameters.
    It applies a series of transformer blocks (the "trunk") to dedicated sat camera tokens.
    """

    def __init__(
        self,
        cfg: SatCameraHeadConfig,
    ):
        self.pose_encoding_type = cfg.pose_encoding_type
        dim_in = cfg.dim_in
        trunk_depth = cfg.trunk_depth
        num_heads = cfg.num_heads
        mlp_ratio = cfg.mlp_ratio
        init_values = cfg.init_values
        uv_act = cfg.uv_act
        angle_act = cfg.angle_act
        self.mode = cfg.mode

        super().__init__()
        if self.pose_encoding_type == "3dof":
            self.target_dim = 3  # u, v, theta
        elif self.pose_encoding_type == "sincos":
            self.target_dim = 4  # u,v,sin,cos
        elif self.pose_encoding_type == "bins":
            self.num_pixel_bins = 518 * 518
            self.num_angle_bins = 100
            self.target_dim = self.num_pixel_bins + self.num_angle_bins  # pixel bins + angle bins
        else:
            raise ValueError(f"Unsupported camera encoding type: {self.pose_encoding_type}")

        self.uv_act = uv_act
        self.angle_act = angle_act
        self.trunk_depth = trunk_depth

        # Build the trunk using a sequence of transformer blocks.
        if self.mode == "vit":
            self.trunk = nn.Sequential(
                *[
                    Block(
                        dim=dim_in,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        init_values=init_values,
                    )
                    for _ in range(trunk_depth)
                ]
            )
        elif self.mode in ["simple", "super_simple"]:
            self.trunk = torch.nn.Identity()

        # Normalizations for camera token and trunk output.
        self.token_norm = nn.LayerNorm(dim_in)
        self.trunk_norm = nn.LayerNorm(dim_in)

        if self.mode in ["vit", "simple"]:
            self.pose_branch = Mlp(
                in_features=dim_in,
                hidden_features=dim_in,
                out_features=self.target_dim,
                drop=0,
            )
        elif self.mode == "super_simple":
            self.pose_branch = lambda x: x[:, :, : self.target_dim]
            self.token_norm = torch.nn.Identity()
            self.trunk_norm = torch.nn.Identity()

    def forward(self, sat_camera_token: torch.Tensor) -> list:
        """
        Forward pass to predict camera parameters.

        Args:
            aggregated_tokens_list (list): List of token tensors from the network;

        Returns:
            dict: Dictionary containing predicted camera parameters.
        """
        assert sat_camera_token.dim() == 3, "sat_camera_token should have shape (B, S, C)"
        B, S, C = sat_camera_token.shape

        pose_tokens = self.token_norm(sat_camera_token)

        pred_pose_enc = self.trunk(pose_tokens)
        pred_pose_enc = self.pose_branch(self.trunk_norm(pred_pose_enc))
        uvr = activate_3dof_pose(
            pred_pose_enc,
            uv_act=self.uv_act,
            angle_act=self.angle_act,
        )
        if self.pose_encoding_type == "sincos":
            # Convert sin/cos to angle
            sin, cos = uvr[:, :, 2], uvr[:, :, 3]  # TODO: maybe normalize?
            with torch.no_grad():
                angle = torch.atan2(sin, cos)
            uvr = torch.cat([uvr[:, :, :2], angle.unsqueeze(-1)], dim=-1)
            return {"uvr": uvr, "sin": sin, "cos": cos}

        elif self.pose_encoding_type == "bins":
            # Convert pixel bins and angle bins to u, v, theta
            pixel_logits = uvr[:, :, : self.num_pixel_bins]
            angle_logits = uvr[:, :, self.num_pixel_bins :]
            pixel_logits = pixel_logits.reshape(
                pixel_logits.shape[:-1] + (518, 518)
            )  # Reshape to (B, S, 518, 518)
            # pixel to uv
            # uv_logits = rearrange(pixel_logits, "b s h w -> b s w h")
            uv_logits = pixel_logits
            with torch.no_grad():
                uv, r = argmax_pixel_angle_logits(uv_logits, angle_logits)
                uvr = torch.cat((uv, r), dim=-1)
            return {"uvr": uvr, "uv_logits": uv_logits, "r_logits": angle_logits}

        else:
            return {"uvr": uvr}
