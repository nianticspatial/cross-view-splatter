import math

import cv2
import numpy as np
import torch


def cv2_draw_camera_pose(img, pose, color=(0, 0, 255), length=30, thickness=2):
    """
    Draws a camera pose as an arrow on the image using OpenCV,
    correcting for image coordinate system (u, v) where u is right, v is down.
    Assumes pose 'theta' is measured counter-clockwise from the positive u (x) axis.

    Args:
        img (np.ndarray): The image to draw on (H, W, 3), dtype=uint8.
        pose (tuple): (u, v, theta) position and orientation in image coordinates.
                      u: x-coordinate (horizontal, right is positive)
                      v: y-coordinate (vertical, down is positive)
                      theta: angle in radians, measured counter-clockwise from the positive u-axis.
        color (tuple): BGR color tuple for the arrow.
        length (int): Length of the arrow.
        thickness (int): Thickness of the arrow.
    """
    u, v, theta = pose

    # Compute end point of the arrow
    # u (x) component: uses cos(theta)
    # v (y) component: uses sin(theta), but needs to be negated because image y increases downwards
    end_u = int(round(u + length * math.cos(theta)))
    end_v = int(round(v - length * math.sin(theta)))  # Negate for image y-axis

    # Convert origin to integer image coordinates
    start_pt = (int(round(u)), int(round(v)))
    end_pt = (end_u, end_v)

    # Draw the arrow on the image
    cv2.arrowedLine(img, start_pt, end_pt, color=color, thickness=thickness, tipLength=0.3)


def render_bev_projected_depth_visualizations(
    sat_img_rgb: np.ndarray,
    context_intrinsics_b33: torch.Tensor,
    context_depth_bhw1: torch.Tensor,
    context_extrinsics_pre_norm_b44: torch.Tensor,
    context_uv_b2: torch.Tensor,
    context_r_b: torch.Tensor,
    pixels_per_meter: float,
    meta_scale: torch.Tensor | float,
    heading_delta: float | None = None,
    output_depth_bhw1: torch.Tensor | None = None,
    output_depth_is_scene_normalized: bool = True,
    output_depth_mask_with_context_sky: bool = True,
    context_sky_mask_bhw1: torch.Tensor | None = None,
    viz_point_radius: int = 0,
    sample_step: int = 4,
) -> dict:
    """Render BEV projected-depth visualizations over satellite imagery.

    This function recovers pre-scene-normalized depths internally using `meta_scale`.
        Expected frames:
    - `context_extrinsics_pre_norm_b44`: camera poses in the pre-scene normalized
      geo frame used for satellite alignment.
    - `context_depth_bhw1`: scene-normalized GT depths (as produced by dataset pipeline).
        - `output_depth_bhw1`: optional predicted depths from the model.
        - `output_depth_is_scene_normalized`: if True, predicted depths are scaled by
            `meta_scale` to recover pre-scene metric units before projection.
        - `output_depth_mask_with_context_sky`: if True, apply the same context sky mask
            to predicted depths for a like-for-like GT vs pred projection comparison.
    - `context_r_b`: context headings in the aligned satellite frame.

    Supports any number of context views B >= 1 (including a single context view).
    The first context pose is used as the satellite reference pose.

    If `heading_delta` is not provided, it is inferred as:
        `context_r_b[0] - atan2(first_look_north, first_look_east)`.

    The Sim(3) scale baked into the rotation columns of `context_extrinsics_pre_norm_b44`
    (e.g. from a geoalign transform where R*scale is stored) is auto-detected as the
    L2 norm of the first rotation column and divided out automatically.
    """
    if isinstance(meta_scale, torch.Tensor):
        scale_value = float(meta_scale.reshape(-1)[0].item())
    else:
        scale_value = float(meta_scale)

    sat_img_rgb = np.asarray(sat_img_rgb)
    h, w = sat_img_rgb.shape[:2]

    u_coords, v_coords = np.meshgrid(np.arange(w), np.arange(h))
    u_coords = u_coords.reshape(-1)
    v_coords = v_coords.reshape(-1)

    intrinsics = context_intrinsics_b33.detach().cpu().numpy()
    pre_norm_extr = context_extrinsics_pre_norm_b44.detach().cpu().numpy()
    gt_depths_scene = context_depth_bhw1.detach().cpu().numpy()
    gt_depths = gt_depths_scene * scale_value
    pred_depths = None
    pred_depths_scene = None
    if output_depth_bhw1 is not None:
        pred_depths_scene = output_depth_bhw1.detach().cpu().numpy()
        if output_depth_is_scene_normalized:
            pred_depths = pred_depths_scene * scale_value
        else:
            pred_depths = pred_depths_scene
    context_uv_np = context_uv_b2.detach().cpu().numpy()
    context_r_np = context_r_b.detach().cpu().numpy()

    if pre_norm_extr.shape[0] == 0:
        raise ValueError(
            "render_bev_projected_depth_visualizations expects at least one context view"
        )

    if heading_delta is None:
        first_look_east = float(pre_norm_extr[0, 0, 2])
        first_look_north = float(pre_norm_extr[0, 1, 2])
        first_theta = np.arctan2(first_look_north, first_look_east)
        heading_delta = float(context_r_np[0] - first_theta)
    else:
        heading_delta = float(heading_delta)

    sky_masks = None
    if context_sky_mask_bhw1 is not None:
        sky_masks = context_sky_mask_bhw1.detach().cpu().numpy()

    pred_masks = None
    if output_depth_mask_with_context_sky:
        pred_masks = sky_masks

    image_center = np.array([w / 2.0, h / 2.0], dtype=np.float32)

    cam0_world = pre_norm_extr[0, :3, 3]
    cam0_east = cam0_world[0]
    cam0_north = cam0_world[1]

    step = max(int(sample_step), 1)
    sample_idx = np.arange(0, u_coords.shape[0], step)

    def project_depths(
        depths_bhw1: np.ndarray,
        masks_bhw1: np.ndarray | None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[np.ndarray, np.ndarray]],
        list[int],
        list[int],
    ]:
        acc = np.zeros((h, w), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        points_by_camera: list[tuple[np.ndarray, np.ndarray]] = []
        sampled_by_camera: list[int] = []
        inside_by_camera: list[int] = []

        for i in range(depths_bhw1.shape[0]):
            depth_i = depths_bhw1[i, ..., 0].reshape(-1)
            K = intrinsics[i]
            c2w = pre_norm_extr[i]

            us = u_coords[sample_idx]
            vs = v_coords[sample_idx]
            ds = depth_i[sample_idx]

            valid_local = ds > 1e-4
            if masks_bhw1 is not None:
                sky_i = masks_bhw1[i, ..., 0].reshape(-1) > 0.5
                valid_local = valid_local & sky_i[sample_idx]

            us, vs, ds = us[valid_local], vs[valid_local], ds[valid_local]
            sampled_by_camera.append(int(ds.size))
            if ds.size == 0:
                inside_by_camera.append(0)
                points_by_camera.append((np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)))
                continue

            fx = K[0, 0]
            fy = K[1, 1]
            cx = K[0, 2]
            cy = K[1, 2]

            x_cam = (us - cx) * ds / fx
            y_cam = (vs - cy) * ds / fy
            z_cam = ds
            pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)

            # Auto-detect any Sim(3) scale baked into the rotation columns (e.g. geoalign).
            rot_scale = float(np.linalg.norm(c2w[:3, 0]))
            rot = c2w[:3, :3] / max(rot_scale, 1e-8)
            pts_world = (rot @ pts_cam.T).T + c2w[:3, 3]
            east = pts_world[:, 0] - cam0_east
            north = pts_world[:, 1] - cam0_north
            height = pts_world[:, 2]

            uv = np.stack([east * pixels_per_meter, -north * pixels_per_meter], axis=-1)
            c = np.cos(heading_delta)
            s = np.sin(heading_delta)
            uv_rot = np.stack([uv[:, 0] * c + uv[:, 1] * s, -uv[:, 0] * s + uv[:, 1] * c], axis=-1)
            uv_img = uv_rot + image_center[None]

            uu = np.round(uv_img[:, 0]).astype(np.int32)
            vv = np.round(uv_img[:, 1]).astype(np.int32)
            inside = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            uu, vv, hh = uu[inside], vv[inside], height[inside]
            inside_by_camera.append(int(hh.size))
            points_by_camera.append((uu.copy(), vv.copy()))
            if hh.size == 0:
                continue

            np.add.at(acc, (vv, uu), hh)
            np.add.at(cnt, (vv, uu), 1)

        bev_depth = np.zeros_like(acc)
        valid = cnt > 0
        bev_depth[valid] = acc[valid] / cnt[valid]
        return acc, cnt, bev_depth, points_by_camera, sampled_by_camera, inside_by_camera

    def colorize_bev_depth(bev_depth: np.ndarray, valid: np.ndarray, colormap: int) -> np.ndarray:
        vis_color = np.zeros((h, w, 3), dtype=np.uint8)
        if np.any(valid):
            min_v = np.percentile(bev_depth[valid], 2)
            max_v = np.percentile(bev_depth[valid], 98)
            denom = max(max_v - min_v, 1e-6)
            vis = np.clip((bev_depth - min_v) / denom, 0, 1)
            vis = (vis * 255).astype(np.uint8)
            vis_color = cv2.applyColorMap(vis, colormap)
            vis_color[~valid] = 0

        point_radius = max(int(viz_point_radius), 0)
        if point_radius > 0 and np.any(valid):
            k = 2 * point_radius + 1
            kernel = np.ones((k, k), dtype=np.uint8)
            valid_u8 = valid.astype(np.uint8)
            valid_dilated = cv2.dilate(valid_u8, kernel, iterations=1).astype(bool)
            vis_color = cv2.dilate(vis_color, kernel, iterations=1)
            vis_color[~valid_dilated] = 0
        return vis_color

    def safe_positive_median(arr: np.ndarray) -> float:
        positive = arr[arr > 1e-4]
        if positive.size == 0:
            return float("nan")
        return float(np.median(positive))

    _, cnt_gt, bev_depth_gt, points_by_camera_gt, sampled_by_camera_gt, inside_by_camera_gt = (
        project_depths(gt_depths, sky_masks)
    )
    valid_gt = cnt_gt > 0
    vis_color_gt = colorize_bev_depth(bev_depth_gt, valid_gt, cv2.COLORMAP_TURBO)

    points_by_camera_pred: list[tuple[np.ndarray, np.ndarray]] = []
    sampled_by_camera_pred: list[int] = []
    inside_by_camera_pred: list[int] = []
    vis_color_pred = np.zeros((h, w, 3), dtype=np.uint8)
    valid_pred = np.zeros((h, w), dtype=bool)
    if pred_depths is not None:
        (
            _,
            cnt_pred,
            bev_depth_pred,
            points_by_camera_pred,
            sampled_by_camera_pred,
            inside_by_camera_pred,
        ) = project_depths(pred_depths, pred_masks)
        valid_pred = cnt_pred > 0
        vis_color_pred = colorize_bev_depth(bev_depth_pred, valid_pred, cv2.COLORMAP_VIRIDIS)

    vis_color = vis_color_gt.copy()
    if pred_depths is not None:
        vis_color = np.zeros((h, w, 3), dtype=np.uint8)
        gt_only = valid_gt & (~valid_pred)
        pred_only = valid_pred & (~valid_gt)
        both = valid_gt & valid_pred
        vis_color[gt_only] = vis_color_gt[gt_only]
        vis_color[pred_only] = vis_color_pred[pred_only]
        if np.any(both):
            vis_color[both] = np.clip(
                0.5 * vis_color_gt[both].astype(np.float32)
                + 0.5 * vis_color_pred[both].astype(np.float32),
                0,
                255,
            ).astype(np.uint8)

    sat_bgr = cv2.cvtColor(sat_img_rgb, cv2.COLOR_RGB2BGR)

    def blend_with_satellite(layer_bgr: np.ndarray) -> np.ndarray:
        return np.clip(
            0.5 * sat_bgr.astype(np.float32) + 0.5 * layer_bgr.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)

    sat_overlay_gt = blend_with_satellite(vis_color_gt)
    sat_overlay = blend_with_satellite(vis_color)
    sat_overlay_pred = blend_with_satellite(vis_color_pred)

    debug_overlay = sat_overlay.copy()
    camera_colors = [
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
    ]
    point_radius = max(int(viz_point_radius), 0)
    if pred_depths is None:
        for cam_idx, (uu, vv) in enumerate(points_by_camera_gt):
            if uu.size == 0:
                continue
            color = camera_colors[cam_idx % len(camera_colors)]
            cam_mask = np.zeros((h, w), dtype=np.uint8)
            cam_mask[vv, uu] = 255
            if point_radius > 0:
                k = 2 * point_radius + 1
                kernel = np.ones((k, k), dtype=np.uint8)
                cam_mask = cv2.dilate(cam_mask, kernel, iterations=1)
            debug_overlay[cam_mask > 0] = color
    else:
        gt_point_color = (255, 255, 0)  # cyan in BGR
        pred_point_color = (255, 0, 255)  # magenta in BGR

        for uu, vv in points_by_camera_gt:
            if uu.size == 0:
                continue
            cam_mask = np.zeros((h, w), dtype=np.uint8)
            cam_mask[vv, uu] = 255
            if point_radius > 0:
                k = 2 * point_radius + 1
                kernel = np.ones((k, k), dtype=np.uint8)
                cam_mask = cv2.dilate(cam_mask, kernel, iterations=1)
            debug_overlay[cam_mask > 0] = gt_point_color

        for uu, vv in points_by_camera_pred:
            if uu.size == 0:
                continue
            cam_mask = np.zeros((h, w), dtype=np.uint8)
            cam_mask[vv, uu] = 255
            if point_radius > 0:
                k = 2 * point_radius + 1
                kernel = np.ones((k, k), dtype=np.uint8)
                cam_mask = cv2.dilate(cam_mask, kernel, iterations=1)
            debug_overlay[cam_mask > 0] = pred_point_color

    for cam_idx in range(context_uv_np.shape[0]):
        color = camera_colors[cam_idx % len(camera_colors)]
        cv2_draw_camera_pose(
            debug_overlay,
            (
                float(context_uv_np[cam_idx, 0]),
                float(context_uv_np[cam_idx, 1]),
                float(context_r_np[cam_idx]),
            ),
            color=color,
        )

    stats = {
        "sampled_by_camera": sampled_by_camera_gt,
        "inside_by_camera": inside_by_camera_gt,
        "bev_visible_count": int(valid_gt.sum()),
        "bev_total_count": int(valid_gt.size),
        "pred_sampled_by_camera": sampled_by_camera_pred,
        "pred_inside_by_camera": inside_by_camera_pred,
        "pred_bev_visible_count": int(valid_pred.sum()),
        "pred_bev_total_count": int(valid_pred.size),
        "heading_delta_used": float(heading_delta),
        "meta_scale_used": float(scale_value),
        "gt_depth_scene_median": safe_positive_median(gt_depths_scene),
        "gt_depth_pre_scene_median": safe_positive_median(gt_depths),
        "pred_depth_is_scene_normalized": bool(output_depth_is_scene_normalized),
    }

    if pred_depths_scene is not None and pred_depths is not None:
        pred_depth_scene_masked = pred_depths_scene
        pred_depth_pre_scene_masked = pred_depths
        if pred_masks is not None:
            pred_depth_scene_masked = pred_depths_scene[pred_masks > 0.5]
            pred_depth_pre_scene_masked = pred_depths[pred_masks > 0.5]

        stats["pred_depth_scene_median"] = safe_positive_median(pred_depths_scene)
        stats["pred_depth_pre_scene_median"] = safe_positive_median(pred_depths)
        stats["pred_depth_scene_median_masked"] = safe_positive_median(pred_depth_scene_masked)
        stats["pred_depth_pre_scene_median_masked"] = safe_positive_median(
            pred_depth_pre_scene_masked
        )
        stats["pred_depth_mask_with_context_sky"] = bool(output_depth_mask_with_context_sky)

    output_dict = {
        "bev_projected_depth": vis_color,
        "bev_projected_depth_gt": vis_color_gt,
        "bev_depth_sat_overlay_gt": sat_overlay_gt,
        "bev_depth_sat_overlay": sat_overlay,
        "bev_depth_sat_overlay_pred": sat_overlay_pred,
        "bev_projected_depth_with_poses_and_cam_points": debug_overlay,
        "stats": stats,
    }
    if pred_depths is not None:
        output_dict["bev_projected_depth_pred"] = vis_color_pred

    return output_dict


def visualize_uv_logits(uv_logits):
    """
    Visualizes UV logits.

    Args:
        uv_logits: Tensor of shape (H, W)
    Returns:
        UV logits visualized as a heatmap image of shape (H, W, 3)
    """
    assert uv_logits.ndim == 2, "uv_logits must be a 2D tensor"
    H, W = uv_logits.shape
    uv_logits = torch.sigmoid(uv_logits.flatten()).reshape(H, W)
    # uv_logits = uv_logits / uv_logits.max()
    uv_logits = (uv_logits - uv_logits.min()) / (uv_logits.max() - uv_logits.min())
    uv_logits = uv_logits.clip(0, 1)
    # apply heatmap
    uv_logits = (uv_logits * 255).cpu().numpy().astype("uint8")
    uv_logits = cv2.applyColorMap(uv_logits, cv2.COLORMAP_JET)
    return uv_logits
