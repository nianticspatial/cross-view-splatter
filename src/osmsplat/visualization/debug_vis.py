import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_pil_image

from osmsplat.misc.image_io import confidence_map, prep_image, vis_depth_map
from osmsplat.utils.torch_geometry import (
    closed_form_inverse_se3,
)
from osmsplat.visualization.validation_in_3d import render_cameras
from osmsplat.visualization.vis_tools import (
    cv2_draw_camera_pose,
    visualize_uv_logits,
)


def visualize_debug_model_output(
    output,
    batch,
):
    rendered_output = output["renders_ground"]
    model_depth = vis_depth_map(output["depth"][0, ...].squeeze(-1))
    model_depth = torch.cat(
        [
            model_depth,
            torch.zeros(
                batch["target"]["image_b3hw"][0].shape,
                device=model_depth.device,
            ),
        ],
        dim=0,
    )

    color = rendered_output.color[0, ...]
    gs_depth = vis_depth_map(rendered_output.depth[0, ...])
    gs_normal_from_depth = (rendered_output.normal_from_depth[0, ...] + 1) / 2

    gt_color_frames = torch.cat(
        [batch["context"]["image_b3hw"][0], batch["target"]["image_b3hw"][0]],
        dim=0,
    )

    if batch["target"].get("depth_bhw1", None) is not None:
        frames = torch.cat(
            [
                batch["context"]["depth_bhw1"][0],
                batch["target"]["depth_bhw1"][0],
            ],
            dim=0,
        ).squeeze(1)
        gt_depth_map = vis_depth_map(frames)
        # l2 error
        l1_error = torch.abs(batch["context"]["depth_bhw1"][0] - output["depth"][0])
        l1_error[batch["context"]["depth_bhw1"][0] <= 0.1] = 0.0  # ignore invalid depths
        l1_error = l1_error.squeeze(-1)
        l1_error = confidence_map(l1_error)
        if len(batch["target"]["depth_bhw1"][0]) > 0:
            l1_error = torch.cat(
                [
                    l1_error,
                    torch.zeros(
                        batch["target"]["image_b3hw"][0].shape,
                        device=l1_error.device,
                    ),
                ],
                dim=0,
            )
        del frames
    else:
        gt_depth_map = torch.empty(0).to(device=color.device)
        l1_error = torch.empty(0).to(device=color.device)

    alpha = confidence_map(rendered_output.alpha[0, ...])
    stacked_images = torch.cat(
        [
            color,
            gt_color_frames,
            model_depth,
            gs_depth,
            gt_depth_map,
            gs_normal_from_depth,
            alpha,
            l1_error,
        ],
        dim=2,
    )
    if "depth_conf" in output:
        depth_conf = output["depth_conf"][0, ...]
        depth_conf = confidence_map(depth_conf)
        depth_conf = torch.cat(
            [
                depth_conf,
                torch.zeros(
                    batch["target"]["image_b3hw"][0].shape,
                    device=depth_conf.device,
                ),
            ],
            dim=0,
        )
        stacked_images = torch.cat(
            [stacked_images, depth_conf],
            dim=2,
        )
        del depth_conf
    if "sky_mask_bhw1" in batch["context"]:
        mask = batch["context"]["sky_mask_bhw1"][0]
        if len(batch["target"]["sky_mask_bhw1"][0]) > 0:
            mask = torch.cat(
                [
                    mask,
                    torch.zeros(
                        batch["target"]["sky_mask_bhw1"][0].shape,
                        device=mask.device,
                    ),
                ],
                dim=0,
            )
        mask = mask.repeat(1, 1, 1, 3)
        mask = mask.permute(0, 3, 1, 2)
        stacked_images = torch.cat(
            [stacked_images, mask],
            dim=2,
        )
        del mask

    return stacked_images


def visualize_debug_uvr_output(output, batch):
    B, V = output["uvr"].shape[:2]
    out_imgs = []
    for view in range(V):
        uv = output["uvr"][0, view, :2].detach()
        r = output["uvr"][0, view, 2:].detach()

        gt_uv = batch["meta"]["context_uv"][0, view, ...]
        gt_r = batch["meta"]["context_r"][0, view, ...]

        # TODO check view here
        if batch["meta"]["sat"].shape[1] > 1:
            sat_image = batch["meta"]["sat"][0, view].detach().cpu()
        else:
            sat_image = batch["meta"]["sat"][0, 0].detach().cpu()
        img = np.array(to_pil_image(sat_image))
        del sat_image
        cv2_draw_camera_pose(
            img,
            pose=(*uv.cpu().numpy(), r.cpu().numpy()),
            color=(0, 255, 0),
        )
        cv2_draw_camera_pose(
            img,
            pose=(*gt_uv.cpu().numpy(), gt_r.cpu().numpy()),
            color=(255, 0, 0),
        )
        if "uv_logits" in output:
            uv_logits = output["uv_logits"][0, view, ...].detach()
            uv_logits = visualize_uv_logits(uv_logits)
            img = (img * 0.7 + uv_logits * 0.3).astype(np.uint8)
        out_imgs.append(Image.fromarray(img))
    out_imgs = Image.fromarray(np.concatenate(out_imgs, axis=1))
    return out_imgs


def visualize_debug_cameras(output, batch):
    pred_extrinsics = closed_form_inverse_se3(output["extrinsics_b44"][0])
    pred_intrinsics = output["intrinsics_b33"][0]
    gt_extrinsics = batch["context"]["extrinsics_b44"][0]
    gt_intrinsics = batch["context"]["intrinsics_b33"][0]
    h, w = batch["context"]["image_b3hw"].shape[-2:]
    cameras = render_cameras(
        pred_extrinsics=pred_extrinsics,
        pred_intriniscs=pred_intrinsics,
        gt_extrinsics=gt_extrinsics,
        gt_intriniscs=gt_intrinsics,
        resolution=518 // 4,
        h=h,
        w=w,
    )
    cameras = Image.fromarray(prep_image(cameras))
    return cameras


def visualize_debug_terrain_output(output, batch):
    sat = batch["meta"]["sat"][0]
    terrain = output["terrain_height_bvhw1"][0]
    terrain_viz = vis_depth_map(terrain.squeeze(-1))

    conf = output["terrain_conf"][0]
    conf_viz = confidence_map(conf)

    if "bev_height_terrain" in output:
        bev_height = output["bev_height_terrain"][0]  # v h w
        bev_height_viz = vis_depth_map(bev_height.squeeze(-1))
        bev_normal_from_depth = (output["bev_normals_terrain"][0] + 1) / 2

        bev_color = output["bev_colors_combined"][0]  # v 3 h w
        bev_color_ground = output["bev_colors_ground"][0]  # v 3 h w

        if "terrain_map_bhw1" in batch["meta"]:
            gt_terrain = batch["meta"]["terrain_map_bhw1"][0]
            gt_terrain_viz = vis_depth_map(gt_terrain)
            l1_error = confidence_map(torch.abs(gt_terrain - terrain).squeeze(-1))
            terrain_stacked = torch.cat(
                [
                    sat,
                    bev_color,
                    bev_color_ground,
                    terrain_viz,
                    conf_viz,
                    bev_height_viz,
                    bev_normal_from_depth,
                    gt_terrain_viz,
                    l1_error,
                ],
                dim=3,
            )
        else:
            terrain_stacked = torch.cat(
                [
                    sat,
                    bev_color,
                    bev_color_ground,
                    terrain_viz,
                    conf_viz,
                    bev_height_viz,
                    bev_normal_from_depth,
                ],
                dim=3,
            )
        if "terrain_normal_b3hw" in batch["meta"]:
            gt_terrain_normal = (batch["meta"]["terrain_normal_b3hw"][0] + 1) / 2
            terrain_stacked = torch.cat((terrain_stacked, gt_terrain_normal), dim=3)
    else:
        terrain_stacked = torch.cat([sat, terrain_viz, gt_terrain_viz, l1_error, conf_viz], dim=3)
    return terrain_stacked
