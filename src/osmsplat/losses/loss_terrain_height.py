from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn import HuberLoss

huber_loss = HuberLoss(delta=0.1, reduction="mean")


@dataclass
class LossTerrainHeightCfg:
    name: str = "terrain_height"
    weight: float = 0.1
    use_confidence: bool = False
    confidence_alpha: float = 0.2
    loss_type: Literal["l1", "l2", "huber"] = "l1"


class LossTerrainHeight(nn.Module):
    def __init__(self, cfg: LossTerrainHeightCfg) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        """
        Computes height map loss from terrain height dpt head and ground truth terrain height map.
        """
        if batch.get("meta", None) is None:
            return
        if "terrain_map_bhw1" not in batch["meta"]:
            return
        assert "terrain_map_bhw1" in batch["meta"], "Batch must contain 'terrainmap' key"
        assert "terrain_height_bvhw1" in output, "Output must contain 'terrain' key"

        device = output["terrain_height_bvhw1"].device

        # shapes are b, v, h, w, 1
        terrain_gt = batch["meta"]["terrain_map_bhw1"].to(device)
        terrain_pred = output["terrain_height_bvhw1"]

        b, v, h, w, _ = terrain_pred.shape

        # Debugging
        # mask = torch.ones_like(terrain_gt).bool()
        mask = terrain_gt > 0.0

        # print(
        #  "LOSS TERRAIN: ",
        #  terrain_gt[0, 0, h // 2, w // 2].item(),
        #  terrain_pred[0, 0, h // 2, w // 2].item(),
        # )
        # print("pred min/max/mean:", terrain_pred.min().item(), terrain_pred.max().item(), terrain_pred.mean().item())
        # print("gt min/max/mean:", terrain_gt.min().item(), terrain_gt.max().item(), terrain_gt.mean().item())
        # print("contains nans:", torch.isnan(terrain_pred).any().item(), torch.isnan(terrain_gt).any().item())
        # from osmsplat.misc.image_io import save_image, vis_depth_map

        # save_image(vis_depth_map(terrain_pred[0]), "scratch/delete_pred.png")
        # save_image(vis_depth_map(terrain_gt[0]), "scratch/delete_gt.png")

        if self.cfg.use_confidence:
            # Confidence-based loss from Dust3R
            # ||pred - gt|| * conf - alpha * log(conf)
            assert "terrain_conf" in output, "Output must contain 'terrain_conf' key"
            terrain_conf = output["terrain_conf"]  # B, V, H, W
            mask = mask.squeeze(-1)  # Important, mask is B, V, H, W

            loss_reg = torch.norm(terrain_gt[mask] - terrain_pred[mask], dim=-1)
            loss_conf = loss_reg * terrain_conf[mask] - self.cfg.confidence_alpha * torch.log(
                terrain_conf[mask]
            )
            total_loss = self.cfg.weight * loss_conf.mean()
            return {
                "total_loss": total_loss,
                "loss_reg": loss_reg.mean(),
                "loss_conf": loss_conf.mean(),
            }

        if self.cfg.loss_type == "l1":
            diff = terrain_gt[mask] - terrain_pred[mask]
            return diff.abs().mean()
        elif self.cfg.loss_type == "l2":
            diff = terrain_gt[mask] - terrain_pred[mask]
            return (diff**2).mean()
        elif self.cfg.loss_type == "huber":
            return huber_loss(input=terrain_pred[mask], target=terrain_gt[mask])
        else:
            raise ValueError(f"Unknown loss type: {self.cfg.loss_type}")
