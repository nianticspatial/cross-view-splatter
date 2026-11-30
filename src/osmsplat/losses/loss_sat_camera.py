import logging
import math
from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn.functional import softmax

logger = logging.getLogger("osmsplat.losses.loss_camera")


@dataclass
class LossSatCameraCfg:
    name: str = "sat_camera"
    weight: float = 1.0
    loss_type: Literal["regression", "sincos", "bins"] = "bins"
    weight_uv: float = 1.0
    weight_r: float = 1.0


class LossSatCamera(nn.Module):
    def __init__(self, cfg: LossSatCameraCfg):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        output,
        batch,
        global_step: int = None,
    ) -> Float[Tensor, ""]:
        if "uvr" not in output:
            return
        assert "uvr" in output, "Output must contain 'uv' key"
        assert "meta" in batch, "Batch must contain 'meta' key"
        assert "context_uv" in batch["meta"], "Batch meta must contain 'uv' key"
        assert "context_r" in batch["meta"], "Batch meta must contain 'r' key"

        # UV bounds for predicting camera pose
        H, W = batch["meta"]["sat"].shape[-2:]

        gt_uv = batch["meta"]["context_uv"]
        gt_r = batch["meta"]["context_r"]

        if self.cfg.loss_type == "sincos":
            # angle loss
            sin = output["sin"]
            cos = output["cos"]
            gt_sin = torch.sin(gt_r)
            gt_cos = torch.cos(gt_r)
            loss_r = torch.abs(sin - gt_sin).mean() + torch.abs(cos - gt_cos).mean()

            # uv loss
            u = output["uvr"][:, :, 0:1]
            v = output["uvr"][:, :, 1:2]

            gt_u_norm = (gt_uv[:, :, 0:1] / (W - 1)) % 1
            gt_v_norm = (gt_uv[:, :, 1:2] / (H - 1)) % 1

            u_norm = u / (W - 1) % 1
            v_norm = v / (H - 1) % 1

            loss_uv = (u_norm - gt_u_norm).abs().mean() + (v_norm - gt_v_norm).abs().mean()

        elif self.cfg.loss_type == "bins":
            b, v, h, w = output["uv_logits"].shape
            uv_logits = output["uv_logits"]
            angle_logits = output["r_logits"]
            log_softmax_uv = softmax(uv_logits.flatten(-2), dim=-1)  # (B, S, 518 * 518)
            log_softmax_angle = softmax(angle_logits, dim=-1)  # (B, S, num_angle_bins)

            if True:
                log_softmax_uv = log_softmax_uv.reshape(b, v, h, w)
                radius = 100
                gt_u = torch.clamp(gt_uv[:, :, 0], 0, W - 1)
                gt_v = torch.clamp(gt_uv[:, :, 1], 0, H - 1)
                min_u = torch.clamp(gt_u - radius, min=0)
                max_u = torch.clamp(gt_u + radius, max=W - 1)
                min_v = torch.clamp(gt_v - radius, min=0)
                max_v = torch.clamp(gt_v + radius, max=H - 1)

                region_peaks = []
                pred_peaks = []
                for b_idx in range(b):
                    for v_idx in range(v):
                        u0 = int(min_u[b_idx, v_idx].item())
                        u1 = int(max_u[b_idx, v_idx].item()) + 1
                        v0 = int(min_v[b_idx, v_idx].item())
                        v1 = int(max_v[b_idx, v_idx].item()) + 1

                        # Region peak (inside GPS radius)
                        region = log_softmax_uv[b_idx, v_idx, v0:v1, u0:u1]
                        region_peak = torch.max(region)
                        region_peaks.append(region_peak)

                        # Global peak for this (B, V)
                        pred_peak = torch.max(log_softmax_uv[b_idx, v_idx])
                        pred_peaks.append(pred_peak)

                region_peaks = torch.stack(region_peaks).view(b, v)
                pred_peaks = torch.stack(pred_peaks).view(b, v)

                loss_uv = torch.abs(region_peaks - pred_peaks).mean()
                loss_r = 0

            if False:
                gt_uv = gt_uv.long()  # B, S, 2
                # convert gt_r from radians to angle bins
                gt_r_scaled = gt_r / (2 * math.pi) * angle_logits.shape[-1]  # B, S, 1
                gt_r = torch.clamp(gt_r_scaled, 0, angle_logits.shape[-1] - 1 - 1e-6).long()
                if gt_r.ndim == 2:
                    gt_r = gt_r.unsqueeze(-1)

                u_clamped = torch.clamp(gt_uv[..., 0], 0, W - 1)
                v_clamped = torch.clamp(gt_uv[..., 1], 0, H - 1)
                # uv_index = gt_uv[..., 1] * W + gt_uv[..., 0]  # (B, S) # TODO: check if this is correct
                uv_index = v_clamped * W + u_clamped  # TODO: check if this is correct

                # Gather log-probs
                uv_logprob = torch.gather(
                    log_softmax_uv, dim=-1, index=uv_index.unsqueeze(-1)
                ).squeeze(
                    -1
                )  # (B, S)
                angle_logprob = torch.gather(log_softmax_angle, dim=-1, index=gt_r).squeeze(
                    -1
                )  # (B, S)

                # Compute NLL loss
                loss_uv = -uv_logprob.mean()
                loss_r = -angle_logprob.mean()

        total_loss = self.cfg.weight_uv * loss_uv + self.cfg.weight_r * loss_r

        loss_dict = {
            "total_loss": self.cfg.weight * total_loss,
            "loss_uv": loss_uv,
            "loss_r": loss_r,
        }
        return loss_dict
