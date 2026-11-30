from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor, nn


@dataclass
class Loss3DGSDepthConsistencyCfg:
    name: str = "3dgs_depth_consistency"
    weight: float = 0.1
    clamp_large_error: float = 0.0
    clamp_after_step: int = 5000
    mode: Literal["ground", "terrain", "combined", "combined_but_separate"] = "combined"


class Loss3DGSDepthConsistency(nn.Module):
    """Computes a consistency loss between model depth predictions and 3DGS rendered depth.

    Mode can be "ground", "terrain", or "combined".
        - In "ground" mode, it uses the ground level gaussians depth.
        - In "terrain" mode, it uses the terrain gaussians depth.
        - In "combined" mode, it uses the combined alpha blended depth from ground and terrain gaussians.
    """

    def __init__(self, cfg: Loss3DGSDepthConsistencyCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        assert "depth" in output, "Output must contain 'depth' in renders"

        pred_model_depth = output["depth"]
        if pred_model_depth.shape[-1] == 1:
            pred_model_depth = pred_model_depth.squeeze(-1)

        if self.cfg.mode == "ground":
            assert "renders_ground" in output, "Output must contain 'renders_ground' key"
            pred_3dgs_depth = output["renders_ground"].depth
        elif self.cfg.mode == "terrain":
            assert "renders_terrain" in output, "Output must contain 'renders_terrain' key"
            pred_3dgs_depth = output["renders_terrain"].depth
        elif self.cfg.mode == "combined":
            assert "renders_combined" in output, "Output must contain 'renders_combined' key"
            pred_3dgs_depth = output["renders_combined"].depth
        else:
            raise NotImplementedError(f"Invalid mode: {self.cfg.mode}")

        num_context_views = output["depth"].shape[1]

        delta = pred_3dgs_depth[:, :num_context_views, ...] - pred_model_depth

        if "valid_mask_bhw1" in batch["target"]:
            delta *= batch["context"]["valid_mask_bhw1"].squeeze(-1).to(delta.device)

        if self.cfg.clamp_large_error > 0 and global_step > self.cfg.clamp_after_step:
            valid_mask = (delta) < self.cfg.clamp_large_error
            delta = delta[valid_mask]
            # If no pixels are valid, return a very small loss
            if delta.numel() == 0:
                return torch.tensor(1e-6, dtype=torch.float32, device=delta.device)

        return self.cfg.weight * (delta.abs()).mean()
