import torch
from einops import rearrange


def compute_scale_and_shift(prediction, target, mask):
    # system matrix: A = [[a_00, a_01], [a_10, a_11]]
    a_00 = torch.sum(mask * prediction * prediction, (1, 2))
    a_01 = torch.sum(mask * prediction, (1, 2))
    a_11 = torch.sum(mask, (1, 2))

    # right hand side: b = [b_0, b_1]
    b_0 = torch.sum(mask * prediction * target, (1, 2))
    b_1 = torch.sum(mask * target, (1, 2))

    # solution: x = A^-1 . b = [[a_11, -a_01], [-a_10, a_00]] / (a_00 * a_11 - a_01 * a_10) . b
    x_0 = torch.zeros_like(b_0)
    x_1 = torch.zeros_like(b_1)

    det = a_00 * a_11 - a_01 * a_01
    valid = det.nonzero()

    x_0[valid] = (a_11[valid] * b_0[valid] - a_01[valid] * b_1[valid]) / det[valid]
    x_1[valid] = (-a_01[valid] * b_0[valid] + a_00[valid] * b_1[valid]) / det[valid]

    return x_0, x_1


def compute_depth_metrics(pred, gt, align: bool = True, alignment_method: str = "median"):
    """Computes error metrics between predicted and ground truth depths, batched."""

    pred = pred.clone()
    gt = gt.clone()

    # Flatten batch/view dimensions
    gt_flat = rearrange(gt.clone(), "b h w -> (b) (h w)")
    pred_flat = rearrange(pred.clone(), "b h w -> (b) (h w)")

    # Valid min depth mask
    valid_mask = gt_flat > 0.1
    gt_flat[~valid_mask] = torch.nan
    pred_flat[~valid_mask] = torch.nan

    if align:
        if alignment_method == "median":
            depth_scale = torch.nanmedian(gt_flat) / torch.nanmedian(pred_flat)
            pred_flat[valid_mask] = pred_flat[valid_mask] * depth_scale
        elif alignment_method == "scale_and_shift":
            scale, shift = compute_scale_and_shift(pred.float(), gt.float(), gt.float() > 0.5)
            pred = pred * scale.view(pred.shape[0], 1, 1) + shift.view(pred.shape[0], 1, 1)
            pred_flat = rearrange(pred, "b h w -> (b) (h w)")
        else:
            raise NotImplementedError

    # Absolute relative error: mean over valid pixels, then mean over batch
    abs_rel = torch.nanmean(torch.abs(gt_flat - pred_flat) / gt_flat, dim=1).mean()

    # Absolute difference: mean over valid pixels, then mean over batch
    abs_diff = torch.nanmean(torch.abs(gt_flat - pred_flat), dim=1).mean()

    thresh = torch.max(gt_flat / pred_flat, pred_flat / gt_flat)

    delta_25_masked = (thresh < 1.25).float()
    delta_25_masked[~valid_mask] = torch.nan
    delta_25 = torch.nanmean(delta_25_masked, dim=1).mean()

    delta_10_masked = (thresh < 1.10).float()
    delta_10_masked[~valid_mask] = torch.nan
    delta_10 = torch.nanmean(delta_10_masked, dim=1).mean()

    return abs_diff, abs_rel, delta_25, delta_10
