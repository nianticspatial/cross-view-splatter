from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn import HuberLoss

huber_loss = HuberLoss(delta=0.1, reduction="mean")


@dataclass
class LossDepthCfg:
    name: str = "depth"
    weight: float = 0.1
    use_confidence: bool = True
    confidence_alpha: float = 0.2
    loss_type: Literal["l1", "l2", "huber"] = "l2"
    supervise_gaussian_depth: bool = False


class LossDepth(nn.Module):
    def __init__(self, cfg: LossDepthCfg) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        if "depth_bhw1" not in batch["context"]:
            return
        assert "depth_bhw1" in batch["context"], "Batch must contain 'depthmap' key"
        assert "depth" in output, "Output must contain 'depth' key"

        device = output["depth"].device

        depth_gt = batch["context"]["depth_bhw1"].to(device)

        if self.cfg.supervise_gaussian_depth:
            assert "renders_ground" in output, "Output must contain 'renders' key"
            num_context_views = depth_gt.shape[1]
            depth_pred = output["renders_ground"].depth[:, :num_context_views, ...].to(device)
            depth_pred = depth_pred.unsqueeze(-1)
        else:
            depth_pred = output["depth"].to(device)

        mask = depth_gt > 0.1

        if "valid_mask_bhw1" in batch["target"]:
            mask &= batch["context"]["valid_mask_bhw1"].bool().to(device)

        if mask.sum() == 0:
            # If no valid depth values, return zero loss
            return torch.tensor(1e-6, dtype=torch.float32, device=device, requires_grad=True)

        if self.cfg.use_confidence:
            # Confidence-based loss from Dust3R
            # ||pred - gt|| * conf - alpha * log(conf)
            assert "depth_conf" in output, "Output must contain 'depth_conf' key"
            depth_conf = output["depth_conf"]  # B, V, H, W
            mask = mask.squeeze(-1)  # Important, mask is B, V, H, W

            loss_reg = torch.norm(depth_gt[mask] - depth_pred[mask], dim=-1)
            loss_conf = loss_reg * depth_conf[mask] - self.cfg.confidence_alpha * torch.log(
                depth_conf[mask]
            )
            total_loss = self.cfg.weight * loss_conf.mean()
            return {
                "total_loss": total_loss,
                "loss_reg": loss_reg.mean(),
                "loss_conf": loss_conf.mean(),
            }

        if self.cfg.loss_type == "l1":
            diff = depth_gt[mask] - depth_pred[mask]
            return diff.abs().mean()
        elif self.cfg.loss_type == "l2":
            diff = depth_gt[mask] - depth_pred[mask]
            return (diff**2).mean()
        elif self.cfg.loss_type == "huber":
            return huber_loss(input=depth_pred[mask], target=depth_gt[mask])
        else:
            raise ValueError(f"Unknown loss type: {self.cfg.loss_type}")
