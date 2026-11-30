import torch
from jaxtyping import Float, Shaped
from torch import Tensor

from osmsplat.visualization.drawing.cameras import draw_cameras


def pad(images: list[Shaped[Tensor, "..."]]) -> list[Shaped[Tensor, "..."]]:
    shapes = torch.stack([torch.tensor(x.shape) for x in images])
    padded_shape = shapes.max(dim=0)[0]
    results = [torch.ones(padded_shape.tolist(), dtype=x.dtype, device=x.device) for x in images]
    for image, result in zip(images, results):
        slices = [slice(0, x) for x in image.shape]
        result[slices] = image[slices]
    return results


def render_cameras(
    pred_extrinsics, pred_intriniscs, gt_extrinsics, gt_intriniscs, resolution: int, h: int, w: int
) -> Float[Tensor, "3 3 height width"]:
    # Define colors for context and target views.
    num_predicted_views = pred_extrinsics.shape[0]
    num_gt_views = gt_extrinsics.shape[0]

    color = torch.ones(
        (num_predicted_views + num_gt_views, 3),
        dtype=torch.float32,
        device=pred_extrinsics.device,
    )
    color[num_predicted_views:, 1:] = 0

    near = 0.0
    far = 1

    near = torch.tensor([near], device=color.device).repeat(
        num_predicted_views + num_gt_views,
    )
    far = torch.tensor([far], device=color.device).repeat(
        num_predicted_views + num_gt_views,
    )

    intrinsics = torch.cat([pred_intriniscs, gt_intriniscs], dim=0)
    intrinsics[..., 0, :] /= w
    intrinsics[..., 1, :] /= h
    return draw_cameras(
        resolution,
        torch.cat([pred_extrinsics, gt_extrinsics], dim=0),
        intrinsics,
        color,
        near,
        far,
    )
