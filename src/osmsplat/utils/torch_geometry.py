import torch

from osmsplat.utils.distortion import (
    apply_distortion,
    iterative_undistortion,
    single_undistortion,
)


def unproject_depth_map_to_point_map(
    depth_map: torch.Tensor, extrinsics_cam: torch.Tensor, intrinsics_cam: torch.Tensor
) -> torch.Tensor:
    world_points_list = []
    for frame_idx in range(depth_map.shape[0]):
        cur_world_points, _, _ = depth_to_world_coords_points(
            depth_map[frame_idx].squeeze(-1),
            extrinsics_cam[frame_idx],
            intrinsics_cam[frame_idx],
        )
        world_points_list.append(cur_world_points)
    world_points_array = torch.stack(world_points_list, dim=0)
    return world_points_array


def depth_to_world_coords_points(
    depth_map: torch.Tensor,
    extrinsic: torch.Tensor,
    intrinsic: torch.Tensor,
    eps=1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if depth_map is None:
        return None, None, None

    point_mask = depth_map > eps
    cam_coords_points = depth_to_cam_coords_points(depth_map, intrinsic)
    cam_to_world_extrinsic = closed_form_inverse_se3(extrinsic[None])[0]

    R_cam_to_world = cam_to_world_extrinsic[:3, :3]
    t_cam_to_world = cam_to_world_extrinsic[:3, 3]

    world_coords_points = (
        torch.einsum("ij,hwj->hwi", R_cam_to_world, cam_coords_points) + t_cam_to_world
    )
    return world_coords_points, cam_coords_points, point_mask


def depth_to_cam_coords_points(depth_map: torch.Tensor, intrinsic: torch.Tensor) -> torch.Tensor:
    H, W = depth_map.shape
    fu, fv = intrinsic[0, 0], intrinsic[1, 1]
    cu, cv = intrinsic[0, 2], intrinsic[1, 2]

    u = torch.arange(W, device=depth_map.device)
    v = torch.arange(H, device=depth_map.device)
    u, v = torch.meshgrid(u, v, indexing="xy")

    x_cam = (u - cu) * depth_map / fu
    y_cam = (v - cv) * depth_map / fv
    z_cam = depth_map

    cam_coords = torch.stack((x_cam, y_cam, z_cam), dim=-1).to(dtype=torch.float32)
    return cam_coords


def closed_form_inverse_se3(se3, R=None, T=None):
    """
    Invert SE3 matrices. Accepts (N, 4, 4) or (N, 3, 4) shaped SE3 matrices.
    """
    if se3.shape[-2:] not in [(4, 4), (3, 4)]:
        raise ValueError(f"Expected shape (N,4,4) or (N,3,4), got {se3.shape}")

    if R is None:
        R = se3[:, :3, :3]  # (B, 3, 3)
    if T is None:
        T = se3[:, :3, 3]  # (B, 3) or (3,)

    # Ensure shapes
    if R.dim() == 2:
        R = R.unsqueeze(0)
    if T.dim() == 1:
        T = T.unsqueeze(0).unsqueeze(-1)
    elif T.dim() == 2:
        T = T.unsqueeze(-1)  # (B, 3, 1)

    R_transposed = R.transpose(1, 2)  # (B, 3, 3)
    top_right = -torch.bmm(R_transposed, T).squeeze(-1)  # (B, 3)

    B = R.shape[0]
    inverted_matrix = torch.eye(4, dtype=R.dtype, device=R.device).unsqueeze(0).repeat(B, 1, 1)
    inverted_matrix[:, :3, :3] = R_transposed
    inverted_matrix[:, :3, 3] = top_right

    return inverted_matrix


def project_world_points_to_camera_points_batch(world_points, cam_extrinsics):
    ones = torch.ones_like(world_points[..., :1])
    world_points_h = torch.cat([world_points, ones], dim=-1)
    extrinsics_exp = cam_extrinsics.unsqueeze(2).unsqueeze(3)
    world_points_h_exp = world_points_h.unsqueeze(-1)
    camera_points = torch.matmul(extrinsics_exp, world_points_h_exp).squeeze(-1)
    return camera_points


def project_world_points_to_cam(
    world_points,
    cam_extrinsics,
    cam_intrinsics=None,
    distortion_params=None,
    default=0,
    only_points_cam=False,
):
    device = world_points.device
    with torch.autocast(device_type=device.type, enabled=False):
        B = cam_extrinsics.shape[0]
        world_points_homogeneous = torch.cat(
            [world_points, torch.ones_like(world_points[..., 0:1])], dim=1
        )
        world_points_homogeneous = world_points_homogeneous.unsqueeze(0).expand(B, -1, -1)
        cam_points = torch.bmm(cam_extrinsics, world_points_homogeneous.transpose(-1, -2))

        if only_points_cam:
            return None, cam_points

        image_points = img_from_cam(cam_intrinsics, cam_points, distortion_params, default=default)
        return image_points, cam_points


def img_from_cam(cam_intrinsics, cam_points, distortion_params=None, default=0.0):
    cam_points = cam_points / cam_points[:, 2:3, :]
    ndc_xy = cam_points[:, :2, :]

    if distortion_params is not None:
        x_distorted, y_distorted = apply_distortion(distortion_params, ndc_xy[:, 0], ndc_xy[:, 1])
        distorted_xy = torch.stack([x_distorted, y_distorted], dim=1)
    else:
        distorted_xy = ndc_xy

    cam_coords_homo = torch.cat((distorted_xy, torch.ones_like(distorted_xy[:, :1, :])), dim=1)
    pixel_coords = torch.bmm(cam_intrinsics, cam_coords_homo)
    pixel_coords = pixel_coords[:, :2, :]
    pixel_coords = torch.nan_to_num(pixel_coords, nan=default)

    return pixel_coords.transpose(1, 2)


def cam_from_img(pred_tracks, intrinsics, extra_params=None):
    principal_point = intrinsics[:, [0, 1], [2, 2]].unsqueeze(-2)
    focal_length = intrinsics[:, [0, 1], [0, 1]].unsqueeze(-2)
    tracks_normalized = (pred_tracks - principal_point) / focal_length

    if extra_params is not None:
        try:
            tracks_normalized = iterative_undistortion(extra_params, tracks_normalized)
        except:
            tracks_normalized = single_undistortion(extra_params, tracks_normalized)

    return tracks_normalized
