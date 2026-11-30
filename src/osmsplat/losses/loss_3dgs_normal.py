from dataclasses import dataclass

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn


@dataclass
class Loss3DGSNormalCfg:
    name: str = "3dgs_normal"
    weight: float = 0.1


class Loss3DGSNormal(nn.Module):
    def __init__(self, cfg: Loss3DGSNormalCfg) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        assert "renders_ground" in output, "Output must contain 'renders' key"
        if "normal_b3hw" not in batch.get("target", {}):
            return

        device = output["depth"].device

        normals_pred_b3hw = rearrange(
            output["renders_ground"].normal_from_depth, "b v c h w -> (b v) c h w"
        )
        normals_gt_b3hw = rearrange(
            batch["target"]["normal_b3hw"].to(device), "b v c h w -> (b v) c h w"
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
