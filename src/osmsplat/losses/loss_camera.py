import logging
from dataclasses import dataclass
from typing import Literal

from einops import rearrange
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn import HuberLoss

from osmsplat.losses.utils import check_and_fix_inf_nan
from osmsplat.utils.pose_enc import (
    extri_intri_to_pose_encoding,
)
from osmsplat.utils.torch_geometry import closed_form_inverse_se3

logger = logging.getLogger("osmsplat.losses.loss_camera")

huber_loss = HuberLoss(delta=0.05, reduction="mean")


@dataclass
class LossCameraCfg:
    name: str = "camera"
    weight: float = 1.0
    loss_type: Literal["l1", "l2", "huber"] = "huber"
    gamma: float = 0.6
    weight_T: float = 1.0
    weight_R: float = 1.0
    weight_fl: float = 0.5


def camera_loss_single(cur_pred_pose_enc, gt_pose_encoding, loss_type="l1"):
    if loss_type == "l1":
        loss_T = (cur_pred_pose_enc[..., :3] - gt_pose_encoding[..., :3]).abs()
        loss_R = (cur_pred_pose_enc[..., 3:7] - gt_pose_encoding[..., 3:7]).abs()
        loss_fl = (cur_pred_pose_enc[..., 7:] - gt_pose_encoding[..., 7:]).abs()
    elif loss_type == "l2":
        loss_T = (cur_pred_pose_enc[..., :3] - gt_pose_encoding[..., :3]).norm(dim=-1, keepdim=True)
        loss_R = (cur_pred_pose_enc[..., 3:7] - gt_pose_encoding[..., 3:7]).norm(dim=-1)
        loss_fl = (cur_pred_pose_enc[..., 7:] - gt_pose_encoding[..., 7:]).norm(dim=-1)
    elif loss_type == "huber":
        loss_T = huber_loss(cur_pred_pose_enc[..., :3], gt_pose_encoding[..., :3])
        loss_R = huber_loss(cur_pred_pose_enc[..., 3:7], gt_pose_encoding[..., 3:7])
        loss_fl = huber_loss(cur_pred_pose_enc[..., 7:], gt_pose_encoding[..., 7:])
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    loss_T = check_and_fix_inf_nan(loss_T, "loss_T", logger=logger)
    loss_R = check_and_fix_inf_nan(loss_R, "loss_R", logger=logger)
    loss_fl = check_and_fix_inf_nan(loss_fl, "loss_fl", logger=logger)

    loss_T = loss_T.clamp(max=1)  # TODO: remove this or make config?
    loss_T = loss_T.mean()
    loss_R = loss_R.mean()
    loss_fl = loss_fl.mean()

    return loss_T, loss_R, loss_fl


class LossCamera(nn.Module):
    def __init__(self, cfg: LossCameraCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int,
    ) -> Float[Tensor, ""]:
        # TODO: valid mask
        # TODO: i_weight logic

        assert "pose_enc" in output, "Output must contain 'pose_enc' key"
        b, v = output["pose_enc"].shape[:2]

        pred_pose_enc = output["pose_enc"]
        gt_extrinsic = closed_form_inverse_se3(
            rearrange(batch["context"]["extrinsics_b44"], "b v three four -> (b v) three four")
        )
        gt_extrinsic = rearrange(gt_extrinsic, "(b v) three four -> b v three four", b=b, v=v)
        assert pred_pose_enc.shape[:2] == gt_extrinsic.shape[:2]

        gt_intrinsic = batch["context"]["intrinsics_b33"]
        image_size_hw = batch["context"]["image_b3hw"].shape[-2:]

        b, v, _, _ = gt_extrinsic.shape

        gt_pose_encoding = extri_intri_to_pose_encoding(
            gt_extrinsic,
            gt_intrinsic,
            image_size_hw,
            pose_encoding_type="absT_quaR_FoV",
        )

        loss_T = loss_R = loss_fl = 0

        loss_T_i, loss_R_i, loss_fl_i = camera_loss_single(
            pred_pose_enc,
            gt_pose_encoding,
            loss_type=self.cfg.loss_type,
        )
        loss_T += loss_T_i
        loss_R += loss_R_i
        loss_fl += loss_fl_i

        total_loss = (
            loss_T * self.cfg.weight_T + loss_R * self.cfg.weight_R + loss_fl * self.cfg.weight_fl
        )

        loss_dict = {
            "total_loss": self.cfg.weight * total_loss,
            "loss_T": loss_T,
            "loss_R": loss_R,
            "loss_fl": loss_fl,
        }
        return loss_dict
