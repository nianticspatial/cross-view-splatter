from dataclasses import dataclass
from typing import Literal

import torch
from einops import rearrange
from jaxtyping import Float
from lpips import LPIPS
from torch import Tensor, nn


@dataclass
class Loss3DGSLpipsCfg:
    name: str = "3dgs_lpips"
    weight: float = 0.1
    apply_after_step: int = 0
    mode: Literal[
        "ground",
        "terrain",
        "combined",
        "combined_and_ground",
    ] = "ground"


class Loss3DGSLpips(nn.Module):
    lpips: LPIPS

    def __init__(self, cfg: Loss3DGSLpipsCfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.lpips = LPIPS(net="vgg")

        for param in self.lpips.parameters():
            param.requires_grad = False

        self.lpips.eval()

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        assert "renders_ground" in output, "Output must contain 'renders' key"

        device = output["renders_ground"].color.device

        self.lpips = self.lpips.to(device)
        image = batch["target"]["image_b3hw"].to(device)

        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=image.device)

        loss = self.lpips.forward(
            rearrange(output["renders_ground"].color, "b v c h w -> (b v) c h w"),
            rearrange(image, "b v c h w -> (b v) c h w"),
            normalize=True,
        )
        return self.cfg.weight * loss.mean()
