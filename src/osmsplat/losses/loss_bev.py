import logging
from dataclasses import dataclass

import torch
from einops import rearrange
from jaxtyping import Float
from lpips import LPIPS
from torch import Tensor, nn

logger = logging.getLogger("osmsplat.losses.loss_bev")


@dataclass
class LossBevCfg:
    name: str = "bev"
    weight: float = 0.1
    mode: str = "lpips"  # l1
    apply_after_step: int = 0


class LossBev(nn.Module):
    def __init__(self, cfg: LossBevCfg):
        super().__init__()
        self.cfg = cfg

        if self.cfg.mode == "lpips":
            self.lpips = LPIPS(net="vgg")

            for param in self.lpips.parameters():
                param.requires_grad = False

    def forward(
        self,
        output,
        batch,
        global_step: int = None,
    ) -> Float[Tensor, ""]:
        assert "meta" in batch, "Batch must contain 'meta' key"
        assert "sat" in batch["meta"], "Batch meta must contain 'sat' key"
        assert "bev_render" in output, "Output must contain 'bev_render' key"

        bev_render = output["bev_render"]
        sat = batch["meta"]["sat"]

        bev_render = rearrange(bev_render, "b v c h w -> (b v ) c h w")
        sat = rearrange(sat, "b v c h w -> (b v) c h w")

        # Before the specified step, don't apply the loss.
        if global_step < self.cfg.apply_after_step:
            return torch.tensor(0, dtype=torch.float32, device=bev_render.device)

        mask = bev_render > 0.1
        if self.cfg.mode == "lpips":
            total_loss = self.lpips.forward(
                bev_render * mask,
                sat * mask,
                normalize=True,
            ).mean()
        elif self.cfg.mode == "l1":
            total_loss = torch.abs(bev_render[mask] - sat[mask]).mean()

        loss_dict = {
            "total_loss": self.cfg.weight * total_loss,
        }
        return loss_dict
