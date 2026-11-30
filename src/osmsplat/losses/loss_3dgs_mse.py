from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor, nn


@dataclass
class Loss3DGSMseCfg:
    name: str = "3dgs_mse"
    weight: float = 1.0
    l1_loss: bool = False
    clamp_large_error: float = 0.01
    clamp_after_step: int = 5000
    context_view_for_ground: bool = True
    mode: Literal[
        "ground",
        "terrain",
        "combined",
        "combined_and_ground",
        "combined_and_ground_and_terrain",
    ] = "ground"


class Loss3DGSMse(nn.Module):
    """Computes MSE loss between rendered images and target ground level images.

    Mode can be "ground", "terrain", "combined", or "combined_but_separate".
        - In "ground" mode, it uses the ground rendering.
        - In "terrain" mode, it uses the terrain rendering.
        - In "combined" mode, it uses the combined alpha blended rendering.
        - In "combined_and_ground" mode, it computes the loss separately for ground and terrain renderings and averages them.
    """

    def __init__(self, cfg: Loss3DGSMseCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        # Some datasets may not have all renderings available (i.e. perspective only does not have terrain renders)
        # so we check for the required keys based on the mode.
        if self.cfg.mode == "ground":
            assert "renders_ground" in output, "Output must contain 'renders_ground' key"
            pred_color = output["renders_ground"].color
        elif self.cfg.mode == "terrain":
            assert "renders_terrain" in output, "Output must contain 'renders_terrain' key"
            pred_color = output["renders_terrain"].color
        elif self.cfg.mode == "combined":
            assert "renders_combined" in output, "Output must contain 'renders_combined' key"
            pred_color = output["renders_combined"].color
        elif self.cfg.mode == "combined_and_ground":
            assert "renders_ground" in output, "Output must contain 'renders_ground' keys"
            pred_color_ground = output["renders_ground"].color
            pred_color_combined = (
                output["renders_combined"].color
                if output.get("renders_combined") is not None
                else None
            )
        elif self.cfg.mode == "combined_and_ground_and_terrain":
            assert "renders_ground" in output, "Output must contain 'renders_ground' keys"
            pred_color_ground = output["renders_ground"].color
            pred_color_combined = (
                output["renders_combined"].color
                if output.get("renders_combined") is not None
                else None
            )
            pred_color_terrain = (
                output["renders_terrain"].color
                if output.get("renders_terrain") is not None
                else None
            )

        elif self.cfg.mode == "combined_but_separate":
            assert (
                "renders_ground" in output and "renders_terrain" in output
            ), "Output must contain both 'renders_ground' and 'renders_terrain' keys"
        else:
            raise NotImplementedError(f"Invalid mode: {self.cfg.mode}")

        if self.cfg.mode in ["ground", "combined"]:
            delta = pred_color - batch["target"]["image_b3hw"]

            if "valid_mask_bhw1" in batch["target"]:
                delta *= (
                    batch["target"]["valid_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )

        elif self.cfg.mode == "terrain":
            delta = pred_color - batch["target"]["image_b3hw"]
            if "valid_mask_bhw1" in batch["target"]:
                delta *= (
                    batch["target"]["valid_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )
            if "sky_mask_bhw1" in batch["target"]:
                delta *= (
                    batch["target"]["sky_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )

        elif self.cfg.mode == "combined_and_ground":
            delta_combined = (
                pred_color_combined - batch["target"]["image_b3hw"]
                if pred_color_combined is not None
                else torch.zeros_like(pred_color_ground)
            )
            if self.cfg.context_view_for_ground:
                num_context_views = batch["context"]["image_b3hw"].shape[1]
                delta_ground = (
                    pred_color_ground[:, :num_context_views]
                    - batch["target"]["image_b3hw"][:, :num_context_views]
                )
                delta_ground = torch.cat(
                    [delta_ground, torch.zeros_like(pred_color_ground[:, num_context_views:])],
                    dim=1,
                )
            else:
                delta_ground = pred_color_ground - batch["target"]["image_b3hw"]

            if "valid_mask_bhw1" in batch["target"]:
                delta_combined *= (
                    batch["target"]["valid_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )
                delta_ground *= (
                    batch["target"]["valid_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )

            delta = delta_combined.abs() + delta_ground.abs()

        elif self.cfg.mode == "combined_and_ground_and_terrain":
            delta_combined = (
                pred_color_combined - batch["target"]["image_b3hw"]
                if pred_color_combined is not None
                else torch.zeros_like(pred_color_ground)
            )
            if self.cfg.context_view_for_ground:
                num_context_views = batch["context"]["image_b3hw"].shape[1]
                delta_ground = (
                    pred_color_ground[:, :num_context_views]
                    - batch["target"]["image_b3hw"][:, :num_context_views]
                )
                delta_ground = torch.cat(
                    [delta_ground, torch.zeros_like(pred_color_ground[:, num_context_views:])],
                    dim=1,
                )
            else:
                delta_ground = pred_color_ground - batch["target"]["image_b3hw"]

            if "valid_mask_bhw1" in batch["target"]:
                delta_combined *= (
                    batch["target"]["valid_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )
                delta_ground *= (
                    batch["target"]["valid_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )

            delta_terrain = (
                pred_color_terrain - batch["target"]["image_b3hw"]
                if pred_color_terrain is not None
                else torch.zeros_like(pred_color_ground)
            )

            if "valid_mask_bhw1" in batch["target"]:
                delta_terrain *= (
                    batch["target"]["valid_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )
            if "sky_mask_bhw1" in batch["target"]:
                delta_terrain *= (
                    batch["target"]["sky_mask_bhw1"]
                    .permute(0, 1, 4, 2, 3)
                    .expand(-1, -1, 3, -1, -1)
                )

            delta = delta_combined.abs() + delta_ground.abs() + delta_terrain.abs() * 0.1

        if self.cfg.clamp_large_error > 0 and global_step >= self.cfg.clamp_after_step:
            valid_mask = (delta**2) < self.cfg.clamp_large_error
            delta = delta[valid_mask]
            # If no pixels are valid, return a very small loss
            if delta.numel() == 0:
                return torch.tensor(1e-6, dtype=torch.float32, device=delta.device)
        if self.cfg.l1_loss:
            return self.cfg.weight * (delta.abs()).mean()
        return self.cfg.weight * (delta**2).mean()
