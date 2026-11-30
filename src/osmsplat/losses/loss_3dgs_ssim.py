from dataclasses import dataclass

from einops import rearrange
from jaxtyping import Float
from pytorch_msssim import SSIM
from torch import Tensor, nn


@dataclass
class Loss3DGSSSIMCfg:
    name: str = "3dgs_ssim"
    weight: float = 0.2


class Loss3DGSSSIM(nn.Module):
    def __init__(self, cfg: Loss3DGSSSIMCfg):
        super().__init__()
        self.cfg = cfg
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        assert "renders_ground" in output, "Output must contain 'renders' key"

        pred = output["renders_ground"].color
        gt = batch["target"]["image_b3hw"]

        # mask occluded pixels from the loss
        # pred[mask == 0] = 0.0
        # gt[mask == 0] = 0.0

        pred = rearrange(pred, "b v c h w -> (b v) c h w")
        gt = rearrange(gt, "b v c h w -> (b v) c h w")

        from osmsplat.misc.image_io import save_image

        print("pred min/max/mean:", pred.min().item(), pred.max().item(), pred.mean().item())
        print("gt min/max/mean:", gt.min().item(), gt.max().item(), gt.mean().item())
        save_image(pred[0], "pred.png")
        save_image(gt[0], "gt.png")

        loss = 1 - self.ssim(pred, gt)

        return self.cfg.weight * loss
