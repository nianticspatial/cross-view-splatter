from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor, nn


@dataclass
class LossSkyDepthCfg:
    name: str = "sky_depth"
    weight: float = 1.0
    sky_min_threshold: float = 4
    sky_max_threshold: float = 20


class LossSkyDepth(nn.Module):
    """Computes a loss to encourage sky pixels to have large depth values."""

    def __init__(self, cfg: LossSkyDepthCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        assert "depth" in output, "Output must contain 'depth' in renders"
        if "sky_mask_bhw1" not in batch.get("context", {}):
            return

        pred_model_depth = output["depth"]
        sky_mask = batch["context"][
            "sky_mask_bhw1"
        ]  # mask is 1 for non-sky pixels, 0 for sky pixels
        sky_pixels = pred_model_depth[~sky_mask.squeeze(-1).bool()]

        loss = torch.relu(self.cfg.sky_min_threshold - sky_pixels).mean()
        loss += torch.relu(sky_pixels - self.cfg.sky_max_threshold).mean()

        return self.cfg.weight * loss
