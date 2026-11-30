from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn

from osmsplat.utils.normals import NormalGenerator


@dataclass
class LossTerrainNormalCfg:
    name: str = "terrain_normal"
    weight: float = 0.1
    mode: Literal["terrain", "combined"] = "combined"


class LossTerrainNormal(nn.Module):
    def __init__(self, cfg: LossTerrainNormalCfg) -> None:
        super().__init__()
        self.cfg = cfg

        self.normal_generator = NormalGenerator(height=518, width=518)

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        """
        Computes normal loss in the satellite / birds-eye-view.
        Mode can be 'terrain' (only terrain gaussians) or 'combined' (satellite + terrain gaussians).
        """
        if self.cfg.mode == "combined":
            assert (
                "bev_normals_combined" in output
            ), "Output must contain 'bev_render_combined' key from sat and ground gaussians"
            normals = output["bev_normals_combined"]
        elif self.cfg.mode == "terrain":
            assert (
                "bev_normals_terrain" in output
            ), "Output must contain 'bev_render_terrain' key from terrain gaussians."
            normals = output["bev_normals_terrain"]

        assert "meta" in batch, "Batch must contain 'meta' key"
        assert (
            "terrain_normal_b3hw" in batch["meta"]
        ), "Batch meta must contain 'terrain_normal_b3hw' key"

        device = output["depth"].device

        normals_pred_b3hw = rearrange(normals, "b v c h w -> (b v) c h w")

        normals_gt_b3hw = rearrange(
            batch["meta"]["terrain_normal_b3hw"].to(device), "b v c h w -> (b v) c h w"
        )

        normals_mask_b1hw = torch.logical_and(
            normals_gt_b3hw.isfinite().all(dim=1, keepdim=True),
            normals_pred_b3hw.isfinite().all(dim=1, keepdim=True),
        )

        normals_pred_b3hw = normals_pred_b3hw.masked_fill(~normals_mask_b1hw, 1.0)
        normals_gt_b3hw = normals_gt_b3hw.masked_fill(~normals_mask_b1hw, 1.0)

        with torch.autocast("cuda", enabled=False):
            normals_dot_b1hw = 0.5 * (
                1.0
                - torch.einsum(
                    "bchw, bchw -> bhw",
                    normals_pred_b3hw,
                    normals_gt_b3hw,
                )
            ).unsqueeze(1)

        normals_loss = normals_dot_b1hw.masked_select(normals_mask_b1hw).mean()

        return normals_loss
