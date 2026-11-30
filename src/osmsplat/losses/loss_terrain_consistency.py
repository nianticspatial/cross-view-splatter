from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor, nn


@dataclass
class LossTerrainConsistencyCfg:
    name: str = "terrain_consistency"
    weight: float = 0.1
    mode: Literal[
        "terrain",
        "combined",
    ] = "terrain"


class LossTerrainConsistency(nn.Module):
    """
    Computes a terrain consistency loss between the predicted BEV height map and the ground truth terrain height map.

    Shift-Invariant Loss: L = |(pred - median(pred)) - (gt - median(gt))|.

    Mode:
        - In "terrain" mode, it uses the BEV renders from the terrain gaussians.
        - In "combined" mode, it uses the combined alpha blended rendering from ground and terrain renders.
    """

    def __init__(self, cfg: LossTerrainConsistencyCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        if self.cfg.mode == "terrain":
            assert "bev_height_terrain" in output, "Output must contain 'bev_height_terrain' key"
            pred_bev_height = output["bev_height_terrain"]
        elif self.cfg.mode == "combined":
            assert "bev_height_combined" in output, "Output must contain 'bev_height_combined' key"
            pred_bev_height = output["bev_height_combined"]
        else:
            raise NotImplementedError(f"Invalid mode: {self.cfg.mode}")

        # add pred height as option
        gt_terrain_height = batch["meta"]["terrain_map_bhw1"]

        b, v, h, w, _ = pred_bev_height.shape

        assert v == 1, "bev_height should have only one view"
        assert (
            pred_bev_height.shape == gt_terrain_height.shape
        ), f"bev_height and terrain_height must be same, got {pred_bev_height.shape} and {gt_terrain_height.shape}"

        #    The shape goes from (B, V, H, W, C) -> (B, V, H*W*C)
        pred_flat = pred_bev_height.view(b, v, -1)
        gt_flat = gt_terrain_height.view(b, v, -1)

        median_pred = torch.median(pred_flat, dim=-1, keepdim=True).values
        median_gt = torch.median(gt_flat, dim=-1, keepdim=True).values

        median_pred = median_pred.view(b, v, 1, 1, 1)
        median_gt = median_gt.view(b, v, 1, 1, 1)

        pred_shifted = pred_bev_height - median_pred
        gt_shifted = gt_terrain_height - median_gt

        delta = pred_shifted - gt_shifted

        return self.cfg.weight * (delta.abs()).mean()
