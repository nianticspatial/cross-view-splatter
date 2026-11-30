import math
from dataclasses import dataclass
from typing import Literal

import torch

from osmsplat.datasets.view_sampler.view_sampler import ViewSampler


@dataclass
class ViewSamplerPoseCfg:
    name: Literal["pose"]
    num_context_views: int
    num_target_views: int
    initial_max_rotation: float
    max_rotation: float
    initial_max_translation: float
    max_translation: float
    warm_up_steps: int


class ViewSamplerPose(ViewSampler[ViewSamplerPoseCfg]):
    def schedule(self, initial: int, final: int) -> int:
        fraction = float(self.global_step) / float(self.cfg.warm_up_steps)
        return min(initial + int((final - initial) * fraction), final)

    def sample(
        self,
        scene: str,
        extrinsics: torch.Tensor,  # shape: (num_views, 4, 4)
        intrinsics: torch.Tensor,  # not used in this sampler, kept for API consistency
        device: torch.device = torch.device("cpu"),
    ):
        num_views = extrinsics.shape[0]

        # Choose a reference view:
        # In test mode, we fix the reference to 0 (or any fixed view).
        if self.stage == "test":
            ref_idx = 0
        else:
            ref_idx = torch.randint(0, num_views, size=()).item()

        ref_extr = extrinsics[ref_idx].to(device)
        # Compute the inverse of the reference extrinsic
        ref_inv = torch.inverse(ref_extr)

        # Compute the relative transforms for all views:
        # This yields a tensor of shape (num_views, 4, 4)
        rel_transforms = ref_inv.unsqueeze(0) @ extrinsics.to(device)
        # Extract rotation matrices and translation vectors:
        rotations = rel_transforms[:, :3, :3]  # (num_views, 3, 3)
        translations = rel_transforms[:, :3, 3]  # (num_views, 3)

        # Compute rotation angles.
        # The angle can be computed from the trace of the rotation matrix:
        # angle = arccos(clamp((trace(R)-1)/2, -1, 1))
        traces = rotations[:, 0, 0] + rotations[:, 1, 1] + rotations[:, 2, 2]
        cos_angles = torch.clamp((traces - 1) / 2, -1, 1)
        angles = torch.acos(cos_angles)
        # to deg
        angles = angles * 180 / math.pi

        # Compute translation magnitudes.
        translation_norms = torch.norm(translations, dim=1)

        if self.cfg.warm_up_steps > 0:
            max_rotation = self.schedule(
                self.cfg.initial_max_rotation,
                self.cfg.max_rotation,
            )
            max_translation = self.schedule(
                self.cfg.initial_max_translation,
                self.cfg.max_translation,
            )
        else:
            max_rotation = self.cfg.max_rotation
            max_translation = self.cfg.max_translation

        # Create a mask of views that satisfy both pose criteria.
        valid_mask = (angles <= max_rotation) & (translation_norms <= max_translation)
        valid_indices = torch.nonzero(valid_mask).squeeze()

        # Ensure the reference view is included (it has zero difference).
        if valid_indices.dim() == 0:
            valid_indices = valid_indices.unsqueeze(0)
        if ref_idx not in valid_indices:
            valid_indices = torch.cat([torch.tensor([ref_idx], device=device), valid_indices])

        # Sort valid indices by a combined metric (here sum of angle and translation norm).
        metrics = angles + translation_norms
        sorted_order = torch.argsort(metrics[valid_indices])
        sorted_valid_indices = valid_indices[sorted_order]

        # Check we have enough valid views.
        if sorted_valid_indices.numel() < (self.cfg.num_context_views + self.cfg.num_target_views):
            raise ValueError("Not enough views satisfy the pose criteria!")

        # For context views, simply pick the first num_context_views from the sorted valid indices.
        # (This guarantees that the views are close in both rotation and translation.)
        context_indices = sorted_valid_indices[: self.cfg.num_context_views]

        # For target views:
        if self.stage == "test":
            # In test mode, use all valid indices as target views.
            target_indices = sorted_valid_indices
        else:
            # During training, randomly sample the desired number of target views from those
            # that are not already used as context.
            remaining = torch.tensor(
                [i for i in sorted_valid_indices.tolist() if i not in context_indices.tolist()],
                device=device,
            )
            if remaining.numel() < self.cfg.num_target_views:
                raise ValueError("Not enough remaining views to sample target views!")
            perm = torch.randperm(remaining.numel(), device=device)
            target_indices = remaining[perm[: self.cfg.num_target_views]]

        # Dummy overlap value (adjust as needed)
        overlap = torch.tensor([0.5], dtype=torch.float32, device=device)

        return context_indices, target_indices, overlap

    @property
    def num_context_views(self) -> int:
        return self.cfg.num_context_views

    @property
    def num_target_views(self) -> int:
        return self.cfg.num_target_views


if __name__ == "__main__":
    cfg = ViewSamplerPoseCfg(
        name="pose",
        num_context_views=2,
        num_target_views=2,
        initial_max_rotation=math.pi / 8,
        max_rotation=math.pi / 4,
        initial_max_translation=0.5,
        max_translation=1,
        warm_up_steps=1000,
    )
    sampler = ViewSamplerPose(cfg, stage="train")
    extrinsics = torch.randn(5, 4, 4)
    context_indices, target_indices, overlap = sampler.sample("scene", extrinsics, None)
    print(context_indices, target_indices, overlap)
