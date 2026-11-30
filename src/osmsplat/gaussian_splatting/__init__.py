from dataclasses import dataclass
from typing import Literal, Optional

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from osmsplat.gaussian_splatting.utils import build_covariance


@dataclass
class Gaussians:
    """
    Gaussian object containing the parameters of batched Gaussians.

    Attributes:
        means (Float[Tensor, "batch n 3"]): positions
        covariances (Float[Tensor, "batch n 3 3"]): covariance matrices
        harmonics (Float[Tensor, "batch n 3 d_sh"]): spherical harmonics coefficients
        opacities (Float[Tensor, "batch n 1"]): opacities
        scales (Optional[Float[Tensor, "batch n 3"]]): the 3 scales along the principal axes
        rotations (Optional[Float[Tensor, "batch n 4"]]): quaternion rotations

    NOTE: "batch" refers to seperate scenes, "n" refers to the number of Gaussians per scene.
    NOTE: covariance matrices are directly used for gsplat rendering
    NOTE: scales and rotations are required for exporting to .ply
    """

    means: Float[Tensor, "batch n 3"]
    covariances: Float[Tensor, "batch n 3 3"]
    harmonics: Float[Tensor, "batch n 3 d_sh"]
    opacities: Float[Tensor, "batch n 1"]
    scales: Optional[Float[Tensor, "batch n 3"]] = None
    rotations: Optional[Float[Tensor, "batch n 4"]] = None

    def to(self, dtype: torch.dtype) -> "Gaussians":
        return Gaussians(
            means=self.means.to(dtype),
            covariances=self.covariances.to(dtype),
            harmonics=self.harmonics.to(dtype),
            opacities=self.opacities.to(dtype),
            scales=self.scales.to(dtype) if self.scales is not None else None,
            rotations=self.rotations.to(dtype) if self.rotations is not None else None,
        )

    @property
    def dtype(self) -> torch.dtype:
        return self.means.dtype

    def numpy(self) -> "Gaussians":
        return Gaussians(
            means=self.means.detach().cpu().numpy(),
            covariances=self.covariances.detach().cpu().numpy(),
            harmonics=self.harmonics.detach().cpu().numpy(),
            opacities=self.opacities.detach().cpu().numpy(),
            scales=self.scales.detach().cpu().numpy() if self.scales is not None else None,
            rotations=self.rotations.detach().cpu().numpy() if self.rotations is not None else None,
        )

    def clone(self) -> "Gaussians":
        return Gaussians(
            means=self.means.clone(),
            covariances=self.covariances.clone(),
            harmonics=self.harmonics.clone(),
            opacities=self.opacities.clone(),
            scales=self.scales.clone() if self.scales is not None else None,
            rotations=self.rotations.clone() if self.rotations is not None else None,
        )

    def detach(self) -> "Gaussians":
        return Gaussians(
            means=self.means.detach(),
            covariances=self.covariances.detach(),
            harmonics=self.harmonics.detach(),
            opacities=self.opacities.detach(),
            scales=self.scales.detach() if self.scales is not None else None,
            rotations=self.rotations.detach() if self.rotations is not None else None,
        )

    def contiguous(self) -> "Gaussians":
        return Gaussians(
            means=self.means.contiguous(),
            covariances=self.covariances.contiguous(),
            harmonics=self.harmonics.contiguous(),
            opacities=self.opacities.contiguous(),
            scales=self.scales.contiguous() if self.scales is not None else None,
            rotations=self.rotations.contiguous() if self.rotations is not None else None,
        )

    def filter_by_mask(self, mask: Tensor) -> "Gaussians":
        """Mask the Gaussians based on a boolean mask of shape (batch, n) or (batch, v, h, w, 1).

        NOTE: This will NOT remove Gaussians where the mask is False. It will instead set their parameters to dummy ones, and opacities to zero.
        This preserves the number of Gaussians, which is important for batching and/or adding Gaussians together.
        """

        self = self.contiguous()

        if mask.ndim == 5:  # b v h w 1
            mask = rearrange(mask, "b v h w one -> b (v h w) one")

        means = torch.where(
            mask.bool().expand_as(self.means), self.means, torch.zeros_like(self.means)
        )

        covariances = self.covariances
        harmonics = torch.where(
            mask.bool().unsqueeze(-1).expand_as(self.harmonics),
            self.harmonics,
            torch.zeros_like(self.harmonics),
        )
        opacities = torch.where(
            mask.bool().expand_as(self.opacities), self.opacities, torch.zeros_like(self.opacities)
        )
        if self.scales is not None:
            scales = torch.where(
                mask.bool().expand_as(self.scales), self.scales, torch.zeros_like(self.scales)
            )
        else:
            scales = None

        if self.rotations is not None:
            rotations = torch.where(
                mask.bool().expand_as(self.rotations),
                self.rotations,
                torch.zeros_like(self.rotations),
            )
        else:
            rotations = None

        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=harmonics,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
        )

    def __add__(self, other: "Gaussians") -> "Gaussians":
        if not isinstance(other, Gaussians):
            return NotImplemented

        means = torch.cat([self.means, other.means], dim=1)
        covariances = torch.cat([self.covariances, other.covariances], dim=1)
        harmonics = torch.cat([self.harmonics, other.harmonics], dim=1)
        opacities = torch.cat([self.opacities, other.opacities], dim=1)

        if self.scales is not None and other.scales is not None:
            scales = torch.cat([self.scales, other.scales], dim=1)
        elif self.scales is None and other.scales is None:
            scales = None
        else:
            raise ValueError("Cannot add Gaussians: 'scales' must be present in both or neither.")

        if self.rotations is not None and other.rotations is not None:
            rotations = torch.cat([self.rotations, other.rotations], dim=1)
        elif self.rotations is None and other.rotations is None:
            rotations = None
        else:
            raise ValueError(
                "Cannot add Gaussians: 'rotations' must be present in both or neither."
            )

        return Gaussians(
            means=means,
            covariances=covariances,
            harmonics=harmonics,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
        )

    @torch.no_grad()
    def save_ply(self, path: str, down_scale_factor: Optional[int] = None) -> None:
        """Save Gaussians to a PLY file. Note, this saves only the first batch element.
        Args:
            path (str): Path to save the PLY file.
            down_scale_factor (Optional[int]): Factor to down-sample the Gaussians for saving. If None, saves all Gaussians.
        """

        self = self.to(torch.float32)

        means = self.means[0]
        scales = self.scales[0] if self.scales is not None else None
        quats = self.rotations[0] if self.rotations is not None else None

        assert (
            scales is not None or quats is not None
        ), "Currently .ply saving requires scales or rotations."

        opacities = self.opacities[0]
        sh = self.harmonics[0]

        # PLY export expects pre-sigmoid opacities (logits).
        # In training/inference we keep opacities as probabilities in [0, 1], so
        # convert back with a numerically safe inverse sigmoid.
        opacities = torch.logit(opacities, eps=1e-6)

        # pad with full 3 sh_degree
        if sh.shape[-1] < 16:
            sh = torch.cat(
                [
                    sh,
                    torch.zeros(
                        sh.shape[0], sh.shape[1], 16 - sh.shape[2], device=sh.device, dtype=sh.dtype
                    ),
                ],
                dim=-1,
            )

        if down_scale_factor is not None:
            raise NotImplementedError("down-sampling not implemented yet")

        x, y, z, w = quats.split((1, 1, 1, 1), dim=-1)
        quats = torch.cat((w, x, y, z), axis=-1)

        sh = sh.transpose(2, 1).contiguous()  # n, 3, dh -> n, dh, 3
        sh0 = sh[..., 0:1, :]
        shN = sh[..., 1:, :]

        # NOTE: scales are assumed to be in torch.exp(scales) space. But our scales are in linear space.
        scales = torch.log(scales)

        from gsplat.exporter import export_splats  # GPU-only dependency, imported lazily

        export_splats(
            means=means,
            scales=scales,
            quats=quats,
            opacities=opacities[..., 0],
            sh0=sh0,
            shN=shN,
            format="ply",
            save_to=path,
        )
        print("saved ply to ", path)
        return


@dataclass
class GaussianCfg:
    """
    Configuration file used for Gaussian Splatting.
    """

    mode: Literal["3dgs", "2dgs"] = "3dgs"
    gaussian_scale_min: float = 0.001
    gaussian_scale_max: float = 1  # 0.1  # 0.5
    sh_degree: int = 3
    num_surfaces: int = 1
    make_scale_invariant: bool = False
    use_gt_intri_for_rendering: bool = True
    use_gt_extrinsi_for_rendering: bool = False
    predict_xyz_offset: bool = False
    rasterize_mode: Literal["classic", "antialiased"] = "classic"
    use_random_background: bool = False
    use_valid_mask_for_detach: bool = False
    predict_opacity: bool = True
    scale_multiplier: float = 0.001
    opacity_activation: Literal["sigmoid", "softplus", "relu"] = "sigmoid"
    opacity_multiplier: float = 1.0


if __name__ == "__main__":
    from osmsplat.gaussian_splatting.utils import build_covariance

    num = 100
    scales = torch.ones(1, num, 3) * 1
    rotations = torch.zeros(1, num, 4)
    rotations[..., 0] = 1.0
    means = torch.randn(1, num, 3)
    quats = rotations
    opacities = torch.rand(1, num, 1)
    harmonics = torch.randn(1, num, 3, 16)

    covariances = build_covariance(scales, rotations)

    gaussians = Gaussians(
        means=torch.randn(1, num, 3),
        covariances=covariances,
        harmonics=torch.randn(1, num, 3, 16),
        opacities=torch.rand(1, num, 1),
        scales=scales,
        rotations=rotations,
    )

    gaussians.save_ply("test.ply", down_scale_factor=2)
