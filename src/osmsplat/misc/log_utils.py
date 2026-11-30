from pathlib import Path
from typing import List, Union

import torch
from einops import rearrange
from jaxtyping import Float
from torch import Tensor

from osmsplat.misc.image_io import confidence_map, prep_image, save_image, vis_depth_map
from osmsplat.visualization.annotation import add_label
from osmsplat.visualization.layout import add_border, vcat

FloatImage = Union[
    Float[Tensor, "height width"],
    Float[Tensor, "channel height width"],
    Float[Tensor, "batch channel height width"],
]


def visualize_combined(
    batch,
    output,
    path: Union[Path, str] = None,
    metrics=None,
    save: bool = True,
    show_l1_error: bool = True,
) -> List[FloatImage]:
    batch_size = len(batch["context"]["image_b3hw"])
    batch_size = 1
    if metrics is not None:
        assert len(metrics) == batch_size, f"{len(metrics)=} must be equal to {batch_size=}"

    # for each example in the batch
    return_images = []
    for i in range(batch_size):
        # Stack context and target images into a single row
        gt_imgs = torch.cat(
            [batch["context"]["image_b3hw"][i], batch["target"]["image_b3hw"][i]], dim=0
        )
        images = [
            add_label(
                rearrange(
                    gt_imgs,
                    "v c h w -> c h (v w)",
                ),
                f"GT Images, num context images {len(batch['context']['index'][i])} | num target images {len(batch['target']['index'][i])}",
            )
        ]

        images.append(
            add_label(
                rearrange(output["renders_ground"].color[i], "v c h w -> c h (v w)"),
                f"Predicted Gaussian Color ({metrics[i].nvs if metrics else ''})",
            )
        )

        num_context_frames = len(batch["context"]["image_b3hw"][i])

        if show_l1_error:
            if num_context_frames < output["renders_ground"].color[i].shape[0]:
                frames = torch.cat(
                    [
                        batch["context"]["image_b3hw"][i],
                        batch["target"]["image_b3hw"][i],
                    ],
                    dim=0,
                )
            else:
                frames = batch["context"]["image_b3hw"][i]
            l1_error = torch.abs(frames - output["renders_ground"].color[i]).mean(dim=1)
            images.append(
                add_label(
                    rearrange(confidence_map(l1_error), "v c h w -> c h (v w)"),
                    f"Color L1 Error {l1_error.mean().item():.4f}",
                )
            )

        images.append(
            add_label(
                rearrange(
                    vis_depth_map(output["depth"][i][..., 0]),
                    "v c h w -> c h (v w)",
                ),
                f"Predicted Depth Maps ({metrics[i].depth if metrics else ''})",
            )
        )

        images.append(
            add_label(
                rearrange(
                    confidence_map(output["depth_conf"][i]),
                    "v c h w -> c h (v w)",
                ),
                "Predicted Depth Map Confidence",
            )
        )

        images.append(
            add_label(
                rearrange(
                    vis_depth_map(output["renders_ground"].depth[i]),
                    "v c h w -> c h (v w)",
                ),
                f"Predicted Gaussian Depth ({metrics[i].depth if metrics else ''})",
            )
        )

        if output["renders_ground"].normal_from_depth is not None:
            images.append(
                add_border(
                    add_label(
                        rearrange(
                            (output["renders_ground"].normal_from_depth[i] + 1.0) / 2.0,
                            "v c h w -> c h (v w)",
                        ),
                        "Normal from GS Depth",
                    )
                )
            )
        if batch["context"].get("normal_b3hw", None) is not None:
            if num_context_frames < output["renders_ground"].color[i].shape[0]:
                frames = torch.cat(
                    [
                        batch["context"]["normal_b3hw"][i],
                        batch["target"]["normal_b3hw"][i],
                    ],
                    dim=0,
                )
            else:
                frames = batch["context"]["normal_b3hw"][i]
            frames = (frames + 1.0) / 2.0
            images.append(
                add_border(
                    add_label(
                        rearrange(frames, "v c h w -> c h (v w)"),
                        "GT Normals",
                    )
                )
            )

        if batch["context"].get("depth_bhw1", None) is not None:
            depths = torch.cat(
                [
                    batch["context"]["depth_bhw1"][i],
                    batch["target"]["depth_bhw1"][i],
                ],
                dim=0,
            )
            images.append(
                add_label(
                    rearrange(
                        vis_depth_map(depths.squeeze(1)),
                        "v c h w -> c h (v w)",
                    ),
                    "GT Depth",
                )
            )
            # visualize L1 error for depth
            l1_error = torch.abs(batch["context"]["depth_bhw1"][0] - output["depth"][0])
            l1_error[batch["context"]["depth_bhw1"][0] <= 0.1] = 0.0  # ignore invalid depths
            images.append(
                add_label(
                    rearrange(
                        confidence_map(l1_error.squeeze(-1)),
                        "v c h w -> c h (v w)",
                    ),
                    f"Depth L1 Error {l1_error.mean().item():.4f}",
                )
            )

        # alphas
        images.append(
            add_label(
                rearrange(
                    confidence_map(output["renders_ground"].alpha[i].squeeze(1)),
                    "v c h w -> c h (v w)",
                ),
                "Predicted Alpha",
            )
        )

        combined_image = add_border(vcat(*images))

        # Write the combined image to a single output file
        if save:
            save_image(combined_image, Path(path) / f"{batch['scene'][i]}.png")
        else:
            return_images.append(prep_image(combined_image))

    return return_images
