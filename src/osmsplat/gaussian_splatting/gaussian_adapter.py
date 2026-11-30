import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from jaxtyping import Float
from torch import Tensor, nn

from osmsplat.gaussian_splatting import GaussianCfg, Gaussians, build_covariance


class GaussianAdapter(nn.Module):
    """
    Gaussian Splatting adapter that converts raw predicted Gaussian parameters into a set of Gaussians objects.
    """

    def __init__(self, cfg: GaussianCfg = GaussianCfg()):
        super().__init__()
        self.cfg = cfg

        # Create a mask for the spherical harmonics coefficients. This ensures that at
        # initialization, the coefficients are biased towards having a large DC
        # component and small view-dependent components.
        self.register_buffer(
            "sh_mask",
            torch.ones((self.d_sh,), dtype=torch.float32),
            persistent=False,
        )

        for degree in range(1, self.cfg.sh_degree + 1):
            self.sh_mask[degree**2 : (degree + 1) ** 2] = 0.1 * 0.25**degree

    def forward(
        self,
        raw_gaussians: Float[Tensor, "*#batch _"],
        means: Float[Tensor, "*#batch 3"],
        eps: float = 1e-8,
    ) -> Gaussians:
        """
        Combines raw Gaussian parameters with means into a Gaussians object.
        Args:
            raw_gaussians: Raw Gaussian parameters of shape (B, V, H*W, C) where C stores gaussian attributes.
            means: Gaussian positions of shape (B, V, H*W, 3).
            eps: Small value to avoid division by zero.
        """

        b, v, hw, _ = means.shape

        raw_gaussians = rearrange(
            raw_gaussians, "... (srf c) -> ... srf c", srf=self.cfg.num_surfaces
        )

        if self.cfg.num_surfaces > 1:
            opacities, scales, rotations, sh, xyz_offsets = raw_gaussians.split(
                (1, 3, 4, 3 * self.d_sh, 3), dim=-1
            )
            # Gaussians.opacities are probabilities in [0, 1].
            opacities = torch.sigmoid(opacities).squeeze(-1)
            means = repeat(means, "b v hw xyz -> b v hw srf xyz", srf=self.cfg.num_surfaces)
            means = means + 0.01 * xyz_offsets
            means = rearrange(
                means, "b v hw srf xyz -> b v (hw srf) xyz", srf=self.cfg.num_surfaces
            )
        else:
            if self.cfg.predict_opacity:
                opacities, scales, rotations, sh = raw_gaussians.split(
                    (1, 3, 4, 3 * self.d_sh), dim=-1
                )
                opacities = torch.sigmoid(opacities).squeeze(-1)
            else:
                scales, rotations, sh = raw_gaussians.split((3, 4, 3 * self.d_sh), dim=-1)
                opacities = torch.ones(
                    b, v, hw, 1, device=raw_gaussians.device, dtype=raw_gaussians.dtype
                )

        scales = self.cfg.scale_multiplier * F.softplus(scales)
        scales = scales.clamp_max(self.cfg.gaussian_scale_max)
        scales = scales.clamp_min(self.cfg.gaussian_scale_min)

        # Normalize the quaternion features to yield a valid quaternion.
        # TODO: use f.nn.normalize()
        rotations = rotations / (rotations.norm(dim=-1, keepdim=True) + eps)

        sh = rearrange(sh, "... (rgb d_sh) -> ... rgb d_sh", rgb=3)
        sh = sh.broadcast_to((*opacities.shape, 3, self.d_sh)) * self.sh_mask
        covariances = build_covariance(scales, rotations)

        # reshape to [b, v * h * w, ...]
        means = rearrange(
            means,
            "b v (hw srf) xyz -> b (v hw srf) xyz",
            b=b,
            v=v,
            hw=hw,
            srf=self.cfg.num_surfaces,
        )
        covariances = rearrange(
            covariances, "b v hw srf three1 three2 -> b (v hw srf) three1 three2"
        )
        sh = rearrange(sh, "b v hw srf rgb d_sh -> b (v hw srf) rgb d_sh")

        opacities = rearrange(
            opacities,
            "b v (hw) (srf 1) -> b (v hw srf) 1",
            b=b,
            v=v,
            hw=hw,
            srf=self.cfg.num_surfaces,
        )
        scales = rearrange(scales, "b v hw srf three -> b (v hw srf) three")
        rotations = rearrange(rotations, "b v hw srf four -> b (v hw srf) four")

        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=sh,
            opacities=opacities,
            scales=scales,
            rotations=rotations.broadcast_to((*scales.shape[:-1], 4)),
        )

    @property
    def d_sh(self) -> int:
        # Spherical harmonics coefficients dimension is (degree + 1) ** 2.
        return (self.cfg.sh_degree + 1) ** 2

    @property
    def d_in(self) -> int:
        # input dimension is opacity + scales + rotation + 3 * d_sh = 1 + 3 + 4 + 3 * d_sh.
        # 1 + 3 + 4 + 3*d_sh
        if self.cfg.num_surfaces > 1:
            # dx, dy, dz offsets
            return self.cfg.num_surfaces * (8 + 3 * self.d_sh + 3)
        if self.cfg.predict_opacity:
            return self.cfg.num_surfaces * (8 + 3 * self.d_sh)
        else:
            return self.cfg.num_surfaces * (7 + 3 * self.d_sh)


class GaussianTerrainDepthAdapter(GaussianAdapter):
    """
    Adapter that creates 3D Gaussians from a terrain height map and raw Gaussian parameters.
    """

    def __init__(self, cfg: GaussianCfg = GaussianCfg()):
        super().__init__(cfg=cfg)

    def forward(
        self,
        raw_gaussians: Gaussians,
        height_map: Tensor,
        pixels_per_meter: Tensor,
        height_off_ground: Tensor,
        eps: float = 1e-8,
    ):
        """
        Combines raw terrain Gaussian parameters with a height_map into a Gaussians object.
        Args:
            raw_gaussians: Raw Gaussian parameters of shape (B, V, H*W, C).
            height_map: Height map tensor of shape (B, H, W, 1) with height values in meters.
            pixels_per_meter: The density of points in the height map.
            scene_xy_size: The real-world size of the scene in the XY plane (in meters).
            scale: Scale factor to apply to the means.
            height_off_ground: Height offset to apply to the camera in meters.
        """

        b, v, hw, _ = raw_gaussians.shape

        if v > 1:
            # Satellite tokens are repeated for each input view. Here, we assume that the terrain is the same for all views.
            raw_gaussians = raw_gaussians[:, :1]
            v = 1  # update v

        if height_map.ndim == 5:
            # height map is (B, V, H, W, 1)
            # we assume a single terrain map per batch v = 1
            assert height_map.shape[1] == 1
            height_map = height_map.squeeze(1)

        device = raw_gaussians.device

        from osmsplat.utils.three_d_geometry import height_map_to_points

        means, _ = height_map_to_points(height_map, None, pixels_per_meter)

        if height_off_ground.ndim == 1:
            height_off_ground = height_off_ground.unsqueeze(1)
        camera_t = torch.cat(
            [torch.zeros(b, 2, device=device, dtype=torch.float32), height_off_ground.view(b, 1)],
            dim=1,
        ).unsqueeze(
            1
        )  # b 1 3

        opencv_to_gaussians = torch.tensor(
            [[[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]],
            device=device,
            dtype=torch.float32,
        ).repeat(
            b, 1, 1
        )  # b 4 4

        opencv_to_gaussians[:, :3, 3] = camera_t.squeeze(1)
        gaussians_to_opencv = torch.linalg.inv(opencv_to_gaussians)
        means = torch.matmul(gaussians_to_opencv[:, :3, :3], means.transpose(1, 2)).transpose(
            1, 2
        ) + gaussians_to_opencv[:, :3, 3].unsqueeze(1)

        means = rearrange(means, "(b v) hw xyz -> b v hw xyz", b=b, v=v, hw=hw)

        gaussians = super().forward(raw_gaussians, means, eps)

        return gaussians

    @property
    def d_in(self) -> int:
        # input dimension is opacity + scales + rotation + 3 * d_sh = 1 + 3 + 4 + 3 * d_sh.
        return self.cfg.num_surfaces * (8 + 3 * self.d_sh)
