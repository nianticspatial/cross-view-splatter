from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor

from osmsplat.gaussian_splatting import GaussianCfg, Gaussians
from osmsplat.gaussian_splatting.gsplat_3dgs import render_3dgs_gsplat
from osmsplat.utils.normals import NormalGenerator


@dataclass
class GaussianRenderOutput:
    """
    Output of the Gaussian Splatting rendering process.
    """

    color: Float[Tensor, "batch view 3 height width"]
    depth: Float[Tensor, "batch view height width"] | None
    # normal: Float[Tensor, "batch view 3 height width"] | None = None
    normal_from_depth: Float[Tensor, "batch view 3 height width"] | None = None
    alpha: Float[Tensor, "batch view 1 height width"] | None = None
    features: Float[Tensor, "batch view c height width"] | None = None


class GaussianRenderer(nn.Module):
    # near and far clipping planes
    near: float = 0.001
    far: float = 1000.0

    def __init__(
        self,
        cfg=GaussianCfg(),
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.mode = cfg.mode
        self.make_scale_invariant = cfg.make_scale_invariant
        self.rasterize_mode = cfg.rasterize_mode

        if self.mode == "3dgs":
            self.normal_generator = NormalGenerator()

        self.eval()

    def forward(
        self,
        gaussians: Gaussians,
        extrinsics: Float[Tensor, "batch view 4 4"],  # these are c2ws
        intrinsics: Float[Tensor, "batch view 3 3"],
        image_shape: tuple[int, int],
        camera_model: Literal["pinhole", "ortho"] = "pinhole",
        features: Tensor | None = None,
        disable_random_background: bool = False,
    ) -> GaussianRenderOutput:
        b, v, _, _ = extrinsics.shape

        if self.mode == "3dgs":
            color, depth, alpha, features = render_3dgs_gsplat(
                rearrange(extrinsics, "b v i j -> (b v) i j"),
                rearrange(intrinsics, "b v i j -> (b v) i j"),
                self.near,
                self.far,
                image_shape,
                repeat(gaussians.means, "b g xyz -> (b v) g xyz", v=v),
                repeat(gaussians.covariances, "b g i j -> (b v) g i j", v=v),
                repeat(gaussians.harmonics, "b g c d_sh -> (b v) g c d_sh", v=v),
                repeat(gaussians.opacities, "b g one -> (b v) g one", v=v),
                scale_invariant=self.make_scale_invariant,
                camera_model=camera_model,
                features=(
                    repeat(features, "b g d -> (b v) g d", v=v) if features is not None else None
                ),
                rasterize_mode=self.rasterize_mode,
            )

            intrinsics_b33 = rearrange(intrinsics, "b v i j -> (b v) i j")
            intrinsics_b44 = (
                torch.eye(4, device=extrinsics.device, dtype=torch.float32)
                .unsqueeze(0)
                .repeat(intrinsics_b33.shape[0], 1, 1)
            )
            intrinsics_b44[:, :3, :3] = intrinsics_b33
            invK_b44 = torch.linalg.inv(intrinsics_b44)
            depth_b1hw = rearrange(depth.unsqueeze(-1), "b h w one -> b one h w ")

            h, w = image_shape
            normal_from_depth = self.normal_generator(depth_b1hw, invK_b44, h, w)
            normal_from_depth = rearrange(normal_from_depth, "(b v) c h w -> b v c h w", b=b, v=v)

        elif self.mode == "2dgs":
            raise NotImplementedError()

        # random background
        if self.training and self.cfg.use_random_background and not disable_random_background:
            random_color = torch.rand((color.shape[0], 3, 1, 1), device=color.device)
            color = color[:, :3, ...] + (1 - alpha.unsqueeze(1)) * random_color
        else:
            color = color[:, :3, ...] + (1 - alpha.unsqueeze(1)) * torch.ones(
                (1, 3, 1, 1),
                device=color.device,
            )

        color = rearrange(color, "(b v) c h w -> b v c h w", b=b, v=v)
        color = color.clamp(0, 1)  # TODO investigate this

        depth = rearrange(depth, "(b v) h w -> b v h w", b=b, v=v)
        alpha = rearrange(alpha, "(b v) h w -> b v h w", b=b, v=v)

        if features is not None:
            features = rearrange(features, "(b v) d h w -> b v d h w", b=b, v=v)

        return GaussianRenderOutput(
            color=color,
            depth=depth,
            alpha=alpha,
            features=features,
            normal_from_depth=normal_from_depth,
        )
