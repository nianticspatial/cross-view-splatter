from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn


def get_scales_from_keys(output_dict: dict, prefix: str) -> dict[str, float]:
    scales = []
    for key in output_dict:
        if key.startswith(prefix):
            # Get the part of the key that comes after the prefix
            suffix = key[len(prefix) :]

            # Case 1: Exact match (e.g., key is "bev_colors_terrain")
            if not suffix:
                scales.append(int(1.0))
                continue

            # We expect the format to be "_<number>"
            if suffix.startswith("_"):
                number_str = suffix[1:]  # Get the part after the underscore
                try:
                    # Convert the number string to a float
                    scale_value = int(number_str)
                    scales.append(scale_value)
                except ValueError:
                    pass
    return scales


@dataclass
class LossTerrainMseCfg:
    name: str = "terrain_mse"
    weight: float = 1.0
    l1_loss: bool = False
    clamp_large_error: float = 0.01
    clamp_after_step: int = 0
    mask_ground: bool = False
    mode: Literal[
        "terrain",
        "combined",
    ] = "terrain"


class LossTerrainMse(nn.Module):
    """Computes MSE loss between BEV rendered images and satellite images.

    Mode can be "terrain", "combined", or "combined_but_separate".
        - In "terrain" mode, it uses the BEV renders from the terrain gaussians.
        - In "combined" mode, it uses the combined alpha blended rendering from ground and terrain renders.
    """

    def __init__(self, cfg: LossTerrainMseCfg):
        super().__init__()
        self.cfg = cfg

    def single_scale_forward(self, scale, output, batch, global_step: int) -> Float[Tensor, ""]:
        if scale == 1:
            suffix = ""
        else:
            suffix = f"_{scale}"

        if self.cfg.mode == "terrain":
            assert (
                f"bev_colors_terrain{suffix}" in output
            ), f"Output must contain 'bev_colors_terrain{suffix}' key"
            pred_bev_color = output[f"bev_colors_terrain{suffix}"]
            if f"bev_alphas_ground{suffix}" in output and self.cfg.mask_ground:
                bev_alpha_ground = output[f"bev_alphas_ground{suffix}"]
                # regions not seen in ground views are black
                mask_out_bev_ground = (
                    bev_alpha_ground.detach() > 0.0
                )  # this selects pixels seen in ground views
                mask_out_bev_ground = (
                    ~mask_out_bev_ground
                )  # this inverts to select pixels not seen in ground views
            else:
                mask_out_bev_ground = None
        elif self.cfg.mode == "combined":
            assert (
                f"bev_colors_combined{suffix}" in output
            ), f"Output must contain 'bev_colors_combined{suffix}' key"
            pred_bev_color = output[f"bev_colors_combined{suffix}"]
            mask_out_bev_ground = None
        else:
            raise NotImplementedError(f"Invalid mode: {self.cfg.mode}")

        assert (
            "meta" in batch and "sat" in batch["meta"]
        ), "Batch must contain 'meta' key with 'sat' images"
        if mask_out_bev_ground is not None:
            mask = mask_out_bev_ground
        else:
            mask = torch.ones_like(pred_bev_color[:, :, 0, :, :], dtype=torch.bool)

        gt_sat = batch["meta"]["sat"]
        if scale != 1:
            b, v, c, h, w = gt_sat.shape
            gt_sat = torch.nn.functional.interpolate(
                rearrange(gt_sat, "b v c h w -> (b v) c h w", b=b, v=v),
                scale_factor=scale,
                mode="bilinear",
                align_corners=False,
            )
            gt_sat = rearrange(gt_sat, "(b v) c h w -> b v c h w", b=b, v=v)

        delta = pred_bev_color - gt_sat

        delta = delta[mask.unsqueeze(2).expand(-1, -1, 3, -1, -1)]

        # DEBUG
        # if global_step % 20 == 0:
        #     from osmsplat.misc.image_io import save_image

        #     cat = torch.cat([pred_bev_color, gt_sat], dim=3)
        #     save_image(cat[0], f"scratch/terrain_mse_bev_step_scale_{scale}.png")

        if self.cfg.clamp_large_error > 0 and global_step >= self.cfg.clamp_after_step:
            valid_mask = (delta**2) < self.cfg.clamp_large_error
            delta = delta[valid_mask]
            # If no pixels are valid, return a very small loss
            if delta.numel() == 0:
                return torch.tensor(1e-6, dtype=torch.float32, device=delta.device)

        if self.cfg.l1_loss:
            return self.cfg.weight * (delta.abs()).mean()
        return self.cfg.weight * (delta**2).mean()

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        """
        Computes color loss on terrain gaussians rendered into ground-level views.
        """
        if batch.get("meta", None) is None:
            return

        # check if we have multi-scale bev rendering
        scales = get_scales_from_keys(output, "bev_colors_terrain")

        total_loss = 0.0
        for scale in scales:
            loss = self.single_scale_forward(scale, output, batch, global_step)
            total_loss += loss

        return total_loss / len(scales)
