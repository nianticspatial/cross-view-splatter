from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor, nn


@dataclass
class Loss3DGSAlphaCfg:
    name: str = "3dgs_alpha"
    weight: float = 0.01
    context_view_for_ground: bool = True
    mode: Literal["cross-entropy", "ones"] = "cross-entropy"


class Loss3DGSAlpha(nn.Module):
    def __init__(self, cfg: Loss3DGSAlphaCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        """
        Compute binary cross-entropy loss on alphas.
        """
        assert "renders_ground" in output, "Output must contain 'renders' key"

        alphas = output["renders_ground"].alpha
        num_context_views = batch["context"]["image_b3hw"].shape[1]
        if self.cfg.context_view_for_ground:
            alphas = alphas[:, :num_context_views, ...]

        opacities = alphas

        if "sky_mask_bhw1" in batch["context"]:
            sky_mask = batch["context"]["sky_mask_bhw1"]
            sky_opacities = opacities[~sky_mask.squeeze(-1).bool()]
            opacity_loss = (1 - sky_opacities).abs().mean() * 10

            non_sky = opacities[sky_mask.squeeze(-1).bool()]

            # TODO change to nn.BCELoss
            if self.cfg.mode == "cross-entropy":
                remain_opacity_loss = (
                    -non_sky * torch.log(non_sky + 1e-10)
                    - (1 - non_sky) * torch.log(1 - non_sky + 1e-10)
                ).mean()
                opacity_loss += remain_opacity_loss
            else:
                raise NotImplementedError()

        else:
            if self.cfg.mode == "cross-entropy":
                opacity_loss = (
                    -opacities * torch.log(opacities + 1e-10)
                    - (1 - opacities) * torch.log(1 - opacities + 1e-10)
                ).mean()
            else:
                gt_alpha = torch.ones_like(opacities)
                opacity_loss = (gt_alpha - opacities).mean()

        return self.cfg.weight * opacity_loss
