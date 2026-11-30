from dataclasses import dataclass

import torch
from jaxtyping import Float
from torch import Tensor, nn


@dataclass
class Loss3DGSScalesCfg:
    name: str = "3dgs_scales"
    weight: float = 1
    l1_loss: bool = True
    scale_min_threshold: float = 0.1


class Loss3DGSScales(nn.Module):
    def __init__(self, cfg: Loss3DGSScalesCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        """
        Loss that encourages Gaussian scales to be less than threshold.
        """
        if "terrain_gaussians" not in output:
            return torch.tensor(1e-6, dtype=torch.float32, device=output["depth"].device)
        scales = output["terrain_gaussians"].scales
        loss = torch.relu(scales - self.cfg.scale_min_threshold).mean()
        return self.cfg.weight * loss
