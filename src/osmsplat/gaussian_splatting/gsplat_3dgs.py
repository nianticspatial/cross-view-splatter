from math import isqrt
from typing import Literal, Tuple

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from osmsplat.utils.torch_geometry import closed_form_inverse_se3


def render_3dgs_gsplat(
    extrinsics: Float[Tensor, "B 4 4"],
    intrinsics: Float[Tensor, "B 3 3"],
    near: Float,
    far: Float,
    image_shape: Tuple[int, int],
    gaussian_means: Float[Tensor, "B N 3"],
    gaussian_covariances: Float[Tensor, "B N 3 3"],
    gaussian_sh_coefficients: Float[Tensor, "B N 3 d_sh"],
    gaussian_opacities: Float[Tensor, "B N 1"],
    scale_invariant: bool = False,
    use_sh: bool = True,
    camera_model: Literal["pinhole", "ortho"] = "pinhole",
    features: Float[Tensor, "B N C"] | None = None,
    rasterize_mode: Literal["classic", "antialiased"] = "classic",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Render Gaussian splats using gsplat. Returns colors, depths, and alphas.
    """
    from gsplat import rasterization  # GPU-only dependency, imported lazily

    B, N, _ = gaussian_means.shape
    H, W = image_shape

    if scale_invariant:
        if isinstance(near, float):
            near = torch.tensor(near, dtype=gaussian_means.dtype, device=gaussian_means.device)
            near = near.unsqueeze(0).repeat(B)
        if isinstance(far, float):
            far = torch.tensor(far, dtype=gaussian_means.dtype, device=gaussian_means.device)
            far = far.unsqueeze(0).repeat(B)
        scale = 1 / near  # [B]
        extrinsics = extrinsics.clone()
        extrinsics[..., :3, 3] = extrinsics[..., :3, 3] * scale[:, None]
        gaussian_covariances = gaussian_covariances * (scale[:, None, None, None] ** 2)
        gaussian_means = gaussian_means * scale[:, None, None]
        near = near * scale
        far = far * scale
        near = near[0].item()
        far = far[0].item()

    if use_sh:
        # (degree+1)^2.
        d_sh = gaussian_sh_coefficients.shape[-1]
        degree = isqrt(d_sh) - 1
        sh_coeffs = rearrange(gaussian_sh_coefficients, "b n xyz d_sh -> b n d_sh xyz").contiguous()
    else:
        degree = None
        sh_coeffs = None

    color_list = []
    depth_list = []
    alphas_list = []
    if features is not None:
        features_list = []

    device = gaussian_means.device

    for i in range(B):
        dummy_quats = torch.zeros((N, 4), dtype=gaussian_means.dtype, device=device)
        dummy_quats[:, 0] = 1.0
        dummy_scales = torch.ones((N, 3), dtype=gaussian_means.dtype, device=device)
        if use_sh:
            colors_in = sh_coeffs[i]
        else:
            colors_in = gaussian_sh_coefficients[i, :, :, 0]  # [N, 3]

        # gsplat expects viewmats as world-to-camera transforms.
        viewmats = closed_form_inverse_se3(extrinsics[i].unsqueeze(0))  # [4, 4]
        # viewmat = torch.inverse(extrinsics[i])  # [1, 4, 4]
        # viewmats = viewmat.unsqueeze(0)  # [1, 4, 4]
        Ks = intrinsics[i]
        Ks = Ks.unsqueeze(0)  # [1, 3, 3]

        backgrounds = None

        render_mode = "RGB+ED"
        rendered, alphas, meta = rasterization(
            means=gaussian_means[i],  # [N, 3]
            quats=dummy_quats,  # [N, 4] (dummy)
            scales=dummy_scales,  # [N, 3] (dummy)
            opacities=gaussian_opacities[i].squeeze(-1),  # [N]
            colors=colors_in,  # [N, d_sh, 3] if use_sh, else [N, 3]
            viewmats=viewmats,  # [1, 4, 4]
            Ks=Ks,  # [1, 3, 3]
            width=W,
            height=H,
            near_plane=near,
            far_plane=far,
            sh_degree=degree,
            backgrounds=backgrounds,  # [1, 3]
            covars=gaussian_covariances[i].type(torch.float32),  # [N, 3, 3]
            render_mode=render_mode,
            eps2d=0.3,
            camera_model=camera_model,
            rasterize_mode=rasterize_mode,
        )

        # double pass to render features
        if features is not None:
            features_in = features[i]
            rendered_features, alphas, meta = rasterization(
                means=gaussian_means[i],
                quats=dummy_quats,
                scales=dummy_scales,
                opacities=gaussian_opacities[i].squeeze(-1),
                colors=features_in,  # features as colors
                viewmats=viewmats,
                Ks=Ks,
                width=W,
                height=H,
                near_plane=0.001,
                far_plane=1000,
                sh_degree=None,  # important to set None when doing feature rendering
                backgrounds=backgrounds,
                covars=gaussian_covariances[i].type(torch.float32),
                render_mode="RGB",
                eps2d=0.3,
                camera_model=camera_model,
            )

        rendered = rendered[0]  # [H, W, 4]
        color_i = rendered[..., :3]  # [H, W, 3]
        depth_i = rendered[..., 3]  # [H, W]

        if features is not None:
            features_i = rendered_features[0]  # [H, W, D]
            features_list.append(features_i.permute(2, 0, 1))  # [D, H, W]

        color_i = color_i.permute(2, 0, 1)
        color_list.append(color_i)
        depth_list.append(depth_i)
        alphas_list.append(alphas[0].permute(2, 0, 1))

    colors_out = torch.stack(color_list, dim=0)  # [B, 3, H, W]
    depths_out = torch.stack(depth_list, dim=0)  # [B, H, W]
    alphas_out = torch.stack(alphas_list, dim=0).squeeze(1)  # [B, 1, H, W]

    if features is not None:
        features_out = torch.stack(features_list, dim=0)  # [B, D, H, W]
    else:
        features_out = None

    return colors_out, depths_out, alphas_out, features_out
