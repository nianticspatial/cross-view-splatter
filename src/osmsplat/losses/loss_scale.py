from dataclasses import dataclass

from jaxtyping import Float
from torch import Tensor, nn


@dataclass
class LossScaleCfg:
    name: str = "scale"
    weight: float = 1


class LossScale(nn.Module):
    def __init__(self, cfg: LossScaleCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        """
        Loss that encourages predicted scene scale to be close to ground truth scale.
        """
        assert "scale" in output, "Output must contain 'scale' key"
        assert "scale" in batch, "Batch must contain 'scale' key"

        pred_scale = output["scale"]
        gt_scale = batch["scale"]

        delta = pred_scale - gt_scale
        return self.cfg.weight * delta.abs().mean()
