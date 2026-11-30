import math
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates
from torch import Tensor

from osmsplat.gaussian_splatting import Gaussians
from osmsplat.gaussian_splatting.gaussian_render import (
    GaussianCfg,
    GaussianRenderer,
    GaussianRenderOutput,
)
from osmsplat.gaussian_splatting.utils import build_covariance


class PanoramaWarper:
    """
    A helper class to handle equirectangular to perspective warping.
    """

    def __init__(self, width: int, height: int, fov_x_degrees: float):
        self.width = width
        self.height = height
        self.fov_x_rad = np.radians(fov_x_degrees)

        # Cache the perspective grid coordinates, centered at (0,0).
        x_pers, y_pers = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        x_remap = (x_pers - width / 2.0).astype(np.float32)
        y_remap = (y_pers - height / 2.0).astype(np.float32)

        f = self.width / (2 * np.tan(self.fov_x_rad / 2))

        # Create 3D direction vectors for each pixel in the perspective image.
        cam_x = x_remap
        cam_y = -y_remap
        cam_z = np.full_like(cam_x, fill_value=f)

        # Combine into a (H, W, 3) matrix of vectors
        self.cam_vectors = np.stack([cam_x, cam_y, cam_z], axis=-1)

    def warp(self, pano_img: np.ndarray, yaw: float, pitch: float) -> Image.Image:
        """
        Warps a panorama to a perspective view given a yaw and pitch.
        """
        h_pano, w_pano, channels = pano_img.shape

        # Create the 3D rotation matrix from yaw and pitch
        yaw_rad = np.radians(yaw)
        pitch_rad = np.radians(pitch)
        cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
        cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)

        R_yaw = np.array([[cy, 0, -sy], [0, 1, 0], [sy, 0, cy]])
        R_pitch = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
        R = R_yaw @ R_pitch

        # Rotate the camera vectors into the world coordinate system
        world_vectors = self.cam_vectors @ R.T

        # Convert the 3D world vectors to spherical coordinates
        x_world, y_world, z_world = (
            world_vectors[..., 0],
            world_vectors[..., 1],
            world_vectors[..., 2],
        )

        lon = np.arctan2(x_world, z_world)
        lat = np.arctan2(y_world, np.sqrt(x_world**2 + z_world**2))

        # Convert spherical coordinates to panorama pixel coordinates
        u = (lon / (2 * np.pi) + 0.5) * w_pano
        v = (0.5 - lat / np.pi) * h_pano

        # Perform the warping using interpolation
        coords = np.stack([v, u], axis=-1)
        pers_img = np.zeros(
            (self.height, self.width, channels),
            dtype=np.uint8 if channels == 3 else np.float32,
        )
        for c in range(channels):
            pers_img[..., c] = map_coordinates(
                pano_img[..., c], coords.reshape(-1, 2).T, order=1, mode="wrap"
            ).reshape(self.height, self.width)

        if channels == 3:
            return Image.fromarray(pers_img)
        else:
            return pers_img


# delete this function, its not used anymore.
def get_pano_rays_world_space(height: int, width: int, device: torch.device):
    """
    Generates panoramic ray directions in a world coordinate system
    """
    lon, lat = torch.meshgrid(
        torch.linspace(-np.pi, np.pi, width, device=device),  # Azimuth (around Z-axis)
        torch.linspace(-np.pi / 2, np.pi / 2, height, device=device),  # Elevation (from XY plane)
        indexing="xy",
    )

    # Convert spherical to Cartesian for a Z-up system
    x = torch.cos(lat) * torch.cos(lon)
    y = torch.cos(lat) * torch.sin(lon)
    z = torch.sin(lat)

    dirs = torch.stack([x, y, z], dim=-1)
    return dirs


def height_map_to_points(
    height_map: Tensor,
    sat_images: Optional[Tensor] = None,
    pixels_per_meter: float = 1,
) -> Tuple[Tensor, Tensor]:
    """
    Converts a batch of height maps and optional satellite images to sets of 3D points
    and colors in a METRIC coordinate system. The system is centered around 0,0.
    Args:
        height_map: (B, H, W, 1) tensor with height values in meters. Can be any resolution.
        sat_images: (B, 3, H, W) tensor with RGB values in [0, 1]. Can be any resolution.
        pixels_per_meter: (B, 1) The density of points in the height map.

    Returns:
        points: (B, N, 3) tensor of 3D points in metric world coordinates, centered at the origin.
        colors: (B, N, 3) tensor of RGB colors in [0, 1].
    """

    if height_map.ndim == 3:
        assert height_map.shape[2] == 1, "Height maps must be HxWx1"
        height_map = height_map.unsqueeze(0)
    assert height_map.ndim == 4 and height_map.shape[3] == 1, "Height maps must be BxHxWx1"

    if sat_images is not None and sat_images.ndim == 3:
        assert sat_images.shape[0] == 3, "Satellite images must be 3xHxW"
        sat_images = sat_images.unsqueeze(0)
    if sat_images is not None:
        assert sat_images.ndim == 4 and sat_images.shape[1] == 3, "Satellite images must be Bx3xHxW"
        assert sat_images.shape[0] == height_map.shape[0], "Batch sizes must match"

    batch_size = height_map.shape[0]
    if isinstance(pixels_per_meter, float) or isinstance(pixels_per_meter, int):
        pixels_per_meter = torch.tensor([pixels_per_meter], device=height_map.device)
    if pixels_per_meter.ndim == 2 and pixels_per_meter.shape[1] == 1:
        pixels_per_meter = pixels_per_meter.squeeze(1)

    points_list = []
    colors_list = []

    for i in range(batch_size):
        num_pixels = height_map.shape[1]
        scene_xy_size = num_pixels / pixels_per_meter[i]
        half_size = scene_xy_size / 2.0
        hm = height_map[i : i + 1]

        y_range = torch.linspace(half_size, -half_size, num_pixels, device=height_map.device)
        x_range = torch.linspace(-half_size, half_size, num_pixels, device=height_map.device)
        yy, xx = torch.meshgrid(y_range, x_range, indexing="ij")

        points = torch.stack([xx.flatten(), yy.flatten(), hm.flatten()], dim=1)
        points_list.append(points)

        if sat_images is None:
            colors = torch.full((num_pixels * num_pixels, 3), 0.5, device=height_map.device)
        else:
            colors = sat_images.squeeze(0).permute(1, 2, 0).reshape(-1, 3)
        colors_list.append(colors)

    return torch.stack(points_list), torch.stack(colors_list)


def height_map_to_gaussians(
    height_map: Tensor,
    sat_image: Optional[Tensor],
    pixels_per_meter: float = 1,
) -> Gaussians:
    """
    Converts a height map and optional satellite image to a set of 3D Gaussians
    Args:
        height_map: HxWx1 tensor with height values in meters.
        sat_image: 3xHxW tensor with RGB values in [0, 1].
        pixels_per_meter
    Returns:
        Gaussians object
    """
    points, colors = height_map_to_points(height_map, sat_image, pixels_per_meter)
    num_points = points.shape[1]

    # gaussian parameters
    means = points  # (1, N, 3)
    scales = torch.ones((1, num_points, 3)) * 0.01  # VGGT space scales
    rotations = (
        torch.tensor([1.0, 0.0, 0.0, 0.0]).unsqueeze(0).repeat(num_points, 1).unsqueeze(0)
    )  # (1, N, 4)
    colors = colors  # (1, N, 3)
    opacities = torch.ones((1, num_points, 1)) * 1  # (1, N,1)
    covariances = build_covariance(scales, rotations)

    def RGB2SH(rgb):
        """
        Converts from RGB values [0,1] to the 0th spherical harmonic coefficient
        """
        C0 = 0.28209479177387814
        return (rgb - 0.5) / C0

    colors = RGB2SH(colors)

    gaussians: Gaussians = Gaussians(
        means=means,
        covariances=covariances,
        scales=scales,
        rotations=rotations,
        harmonics=colors.unsqueeze(-1),  # unsqueeze for 1 sh_dim
        opacities=opacities,
    )

    return gaussians


def render_height_map_gaussians_to_pose(
    gaussians: Gaussians, c2ws: Tensor, intrinsics, img_size=518, height_off_ground: float = 4.0
) -> GaussianRenderOutput:
    """
    Helper function to render a height map to a given camera pose.
    This accounts for the tranformation between the height map frame and the 'normal' OpenCV camera extrinsics frame.
    Args:
        gaussians: Gaussians representing the height map.
        c2ws: (N, 4, 4) tensor of camera-to-world matrices in OpenCV convention.
        intrinsics: (N, 3, 3) tensor of camera intrinsics matrices.
        img_size: Size of the output image (assumed square).
        height_off_ground: Height of the camera above the ground plane.
    Returns:
        output: GaussianRenderOutput
    """
    renderer = GaussianRenderer(cfg=GaussianCfg(sh_degree=0))
    device = "cuda"
    gaussians = gaussians.to("cuda").to(torch.float32)

    c2ws = c2ws.to(device)
    intrinsics = intrinsics.to(device)

    camera_t = (
        torch.tensor([0, 0, height_off_ground], device=device, dtype=torch.float32)
        .unsqueeze(0)
        .unsqueeze(0)
    )

    opencv_to_gaussians = torch.tensor(
        [[[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]]],
        device=device,
        dtype=torch.float32,
    )
    opencv_to_gaussians[:, :3, 3] = camera_t

    # transform terrain map gaussians to opencv frame
    gaussians_to_opencv = torch.linalg.inv(opencv_to_gaussians)
    gaussians.means = torch.matmul(
        gaussians_to_opencv[:, :3, :3], gaussians.means.transpose(1, 2)
    ).transpose(1, 2) + gaussians_to_opencv[:, :3, 3].unsqueeze(1)

    # alternatively, transform camera to terrain map gaussians frame.
    # c2ws = torch.matmul(opencv_to_gaussians, c2ws)

    image_shape = (img_size, img_size)
    output = renderer(
        gaussians,
        c2ws.unsqueeze(0),
        intrinsics.unsqueeze(0),
        image_shape,
    )
    return output


def render_panorama_from_points(
    points: torch.Tensor,
    pano_shape: Tuple[int, int],
    height_off_ground: float = 4.0,
    colors: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Equirectangular Projection that renders a depth map and an optional color panorama from a 3D point cloud.
    Args:
        points: (N, 3) tensor of 3D points in a Cartesian coordinate system.
        pano_shape: (H, W) tuple for the output panorama resolution.
        height_off_ground: The height of the camera/viewer along the world up direction. 4 seems to be good for VIGOR.
        colors: (N, 3) tensor of RGB colors corresponding to the points.
    Returns:
        depth_map: (H, W) tensor where each pixel value is the depth of the closest point.
        color_map: (H, W, 3) tensor representing the colored panoramic image.
    """
    device = points.device
    H, W = pano_shape

    # Create a camera position vector and make points relative to it.
    # This is equivalent to moving the camera up by height_off_ground.
    camera_pos = torch.tensor([0, 0, height_off_ground], device=device)
    points_relative = points - camera_pos

    # 2. Calculate depth from the camera and sort points back-to-front to handle occlusion.
    depth = torch.linalg.norm(points_relative, dim=-1)
    sorted_indices = torch.argsort(depth, descending=True)

    points_relative = points_relative[sorted_indices]
    if colors is not None:
        colors = colors[sorted_indices]

    # Convert Cartesian coordinates (x, y, z) to Spherical coordinates.
    # We assume a standard camera view: X-forward, Y-left, Z-up.
    # the points from height map are in a slightly different coordinate system. Let's align the height map's output to this: x->y, y->-x, z->z
    p_x, p_y, p_z = points_relative[:, 0], points_relative[:, 1], points_relative[:, 2]
    points_cam = torch.stack([p_y, p_x, p_z], dim=1)

    x, y, z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]

    # Azimuth (longitude) and Latitude
    theta = torch.atan2(y, x)  # Range: [-pi, pi]
    phi = torch.atan2(z, torch.sqrt(x**2 + y**2))  # Range: [-pi/2, pi/2]

    # Map Spherical coordinates to Equirectangular (panorama) pixel coordinates.
    # Map theta from [-pi, pi] to u from [0, W-1]
    u = (theta + math.pi) / (2 * math.pi) * (W - 1)
    # Map phi from [-pi/2, pi/2] to v from [0, H-1]
    v = (math.pi / 2 - phi) / math.pi * (H - 1)

    # Initialize output buffers
    depth_map = torch.zeros(pano_shape, device=device)
    color_map = torch.zeros((H, W, 3), device=device) if colors is not None else None

    u_idx = u.long()
    v_idx = v.long()

    depth_map[v_idx, u_idx] = depth[sorted_indices]
    if color_map is not None:
        color_map[v_idx, u_idx] = colors

    return depth_map, color_map
