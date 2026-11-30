from typing import List, Tuple

import numpy as np
import torch
import viser
import viser.transforms as tf
from einops import rearrange
from jaxtyping import Float
from nerfview import CameraState, Viewer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

YELLOW = "\033[93m"
RESET = "\033[0m"


class ViserViewer(Viewer):
    """A viewer for point and Gaussian rendering."""

    def __init__(self, port: int = 8082):
        self.server = viser.ViserServer(port=port, verbose=False)

        super().__init__(self.server, self.viewer_render_fn)

        self.server.scene.world_axes.visible = True
        self.server.scene.world_axes.axes_radius = 0.001
        self.server.scene.world_axes.origin_radius = 0.001
        self.server.scene.world_axes.axes_length = 0.05

        self.server.on_client_connect(self._on_client_connect)
        self.camera_handles = []
        self.point_clouds: List[viser.PointCloudHandle] = []

    @torch.no_grad()
    def viewer_render_fn(self, camera_state: CameraState, img_wh: Tuple[int, int]):
        """Render Gaussian image as Viser background."""

    def _on_client_connect(self, client: viser.ClientHandle) -> None:
        # if cameras are added, set the camera to the first one
        if len(self.camera_handles) > 0:
            client.camera.position = self.camera_handles[0].position
            client.camera.wxyz = self.camera_handles[0].wxyz
        else:
            client.camera.position = (0.0, -0.2, 0.1)
            client.camera.look_at = (0.0, 1.0, 0.0)

        # add slider to adjust point size of point clouds
        point_size_slider = client.gui.add_slider(
            label="Point Size",
            min=0.001,
            max=0.01,
            step=0.001,
            initial_value=0.001,
        )

        @point_size_slider.on_update
        def _(_) -> None:
            with client.atomic():
                for point_cloud in self.point_clouds:
                    point_cloud.point_size = point_size_slider.value

    def run(self, block=True):
        """Run the viewer."""
        if block:
            # Prompt the user for input
            response = input(
                f"{YELLOW}Press Enter for the next batch, or type 'q' and Enter to exit: {RESET}"
            )
            if response.strip().lower() == "q":
                print("Exiting...")
                # Raise an exception to signal the main loop to terminate
                raise StopIteration

    def pointcloud_to_world(
        self,
        depthmap: Float[np.ndarray, "h w"],
        intrinsics: Float[np.ndarray, "3 3"],
        extrinsics: Float[np.ndarray, "4 4"],
    ) -> Float[np.ndarray, "h w 3"]:
        """Convert depthmap to world coordinates."""
        # transform depthmap to world coords by applying the inverse of the extrinsics
        H, W = depthmap.shape

        # Create a grid of pixel coordinates (u, v)
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        uv_hom = np.stack([u, v, np.ones_like(u)], axis=-1).reshape(-1, 3)  # (N, 3)

        # Flatten depth map
        depth = depthmap.reshape(-1)  # (N,)

        # Convert pixel coordinates to camera coordinates
        intrinsics_inv = np.linalg.inv(intrinsics)
        cam_coords = (intrinsics_inv @ uv_hom.T).T * depth[:, None]  # (N, 3)

        # Convert to homogeneous coordinates for transformation
        cam_coords_h = np.concatenate(
            [cam_coords, np.ones((cam_coords.shape[0], 1))], axis=1
        )  # (N, 4)

        # Transform to world coordinates
        world_coords_h = (extrinsics @ cam_coords_h.T).T  # (N, 4)
        world_coords = world_coords_h[:, :3] / world_coords_h[:, 3][:, None]

        return world_coords

    def add_point_cloud(
        self,
        name: str,
        points: Float[np.ndarray, "h w 3"],
        image: Float[np.ndarray, "3 h w"] | None = None,
    ):
        # reshape points to (N, 3)
        points = points.reshape(-1, 3)
        colors = None
        if image is not None:
            colors = rearrange(image, "c h w -> (h w) c")
            colors = (colors * 255).astype(np.uint8)

        self.point_clouds.append(
            self.server.scene.add_point_cloud(
                name,
                points,
                colors,
                point_size=0.001,
                point_shape="circle",
            )
        )

    def add_camera_to_scene(
        self,
        name: str,
        extrinsics: Float[np.ndarray, "4 4"],
        intrinsics: Float[np.ndarray, "3 3"] | None = None,
        color: Tuple[float, float, float] = (255.0, 0.0, 0.0),
        image: Float[np.ndarray, "3 h w"] | None = None,
    ):
        R = tf.SO3.from_matrix(extrinsics[:3, :3])

        if intrinsics is not None:
            cx = intrinsics[0, 2]
            cy = intrinsics[1, 2]
            fx = intrinsics[0, 0]
        else:
            cx = 0.5
            cy = 0.5
            fx = 1.0

        camera_handle = self.server.scene.add_camera_frustum(
            name="cameras/{}".format(name),
            fov=float(2 * np.arctan(cx / fx)),
            scale=0.05,
            aspect=float(cx / cy),
            wxyz=R.wxyz,
            position=extrinsics[:3, 3],
            color=color,
            image=rearrange(image, "c h w -> h w c") if image is not None else None,
        )

        @camera_handle.on_click
        def _(
            event: viser.SceneNodePointerEvent[viser.CameraFrustumHandle],
        ) -> None:
            with event.client.atomic():
                event.client.camera.position = event.target.position
                event.client.camera.wxyz = event.target.wxyz
                event.client.camera.near = 0.01
                event.client.camera.far = 100.0

        self.camera_handles.append(camera_handle)

    def add_splat(
        self,
        name: str,
        centers: Float[np.ndarray, "N 3"],
        covariances: Float[np.ndarray, "N 3 3"],
        colors: Float[np.ndarray, "N 3"] | None = None,
        opacities: Float[np.ndarray, "N 1"] | None = None,
    ):
        self.server.scene.add_gaussian_splats(
            name=name,
            centers=centers,
            covariances=covariances,
            rgbs=colors,
            opacities=opacities,
        )


if __name__ == "__main__":
    pass
