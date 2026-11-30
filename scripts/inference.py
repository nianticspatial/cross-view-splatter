import logging
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.amp
from einops import rearrange
from lightning.pytorch.utilities.model_summary import ModelSummary
from omegaconf import DictConfig

from osmsplat.datasets.data_module import DataModule
from osmsplat.gaussian_splatting import Gaussians
from osmsplat.gaussian_splatting.gaussian_render import (
    GaussianRenderOutput,
)
from osmsplat.misc.benchmarker import Benchmarker
from osmsplat.misc.image_io import save_image
from osmsplat.misc.log_utils import visualize_combined
from osmsplat.models import get_model

logger = logging.getLogger("osmsplat.inference")
logger.setLevel(logging.DEBUG)


def move_to_device(data, device):
    if hasattr(data, "to"):
        return data.to(device=device, non_blocking=True)
    elif isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    elif isinstance(data, list):
        return [move_to_device(v, device) for v in data]
    elif isinstance(data, tuple):
        return tuple(move_to_device(v, device) for v in data)
    else:
        return data


class Inference:
    def __init__(
        self,
        model,
        output_dir,
        dataloader,
        save_outputs: bool = False,
        visualize: bool = False,
        num_batches: int = 10,
        port: int = 8082,
        sky_mask: bool = False,
    ):
        self.model = model.cuda()
        self.output_dir = output_dir
        self.dataloader = dataloader
        self.num_batches = num_batches
        self.save_outputs = save_outputs
        self.img_output_dir = output_dir
        self.visualize = visualize
        self.sky_mask = sky_mask
        self.benchmarker = Benchmarker()

        if self.visualize:
            from osmsplat.visualization.viser_viewer import ViserViewer  # optional dependency

            self.viser_viewer = ViserViewer(port=port)

    def run(self):
        for idx, batch in enumerate(self.dataloader):
            batch = move_to_device(batch, "cuda")
            output = self.predict(batch, idx=idx)

            if self.save_outputs:
                self.save_output(batch, output, idx=idx)

            if self.visualize:
                self.visualize_cameras(batch, output)
                if "gaussians" in output:
                    self.visualize_gaussians(output["gaussians"])
                    self.visualize_bev(batch, output)
                self.viser_viewer.run()

            if idx + 1 == self.num_batches:
                break

            del output
            del batch

        self.benchmarker.summarize()

    @torch.no_grad()
    def predict(self, batch, idx):
        visualization_dump = None

        b, n, _, h, w = batch["context"]["image_b3hw"].shape
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

        print(f"Scenes: {batch['scene']}")
        print("\tContext indices ", batch["context"]["index"])
        print("\tTarget indices ", batch["target"]["index"])

        images = batch["context"]["image_b3hw"]

        with (
            torch.amp.autocast("cuda", enabled=True),
            self.benchmarker.time("encoder"),
            self.benchmarker.memory("encoder"),
        ):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
                predictions = self.model(
                    images,
                    batch=batch,
                    meta=batch.get("meta", None),
                    visualization_dump=visualization_dump,
                    mode="test",
                )

                output = predictions

        if self.model.gaussian_head is not None:
            with (
                self.benchmarker.time("gaussian_render"),
                self.benchmarker.memory("gaussian_render"),
            ):
                ground_render: GaussianRenderOutput = self.model.render_gaussians(
                    batch, output, render_mode="ground"
                )
                output["renders_ground"] = ground_render
                if self.model.terrain_3dgs_head is not None and batch.get("meta") is not None:
                    terrain_render = self.model.render_gaussians(
                        batch, output, render_mode="terrain"
                    )
                    output["renders_terrain"] = terrain_render
                    output["renders_combined"] = self.model.render_gaussians(
                        batch,
                        output,
                        render_mode="combined",
                        terrain_rendered_output=terrain_render,
                        ground_rendered_output=ground_render,
                    )

            if self.sky_mask:
                if "sky_mask_bhw1" in batch["context"]:
                    print("Found sky masks in batch, using them to filter ...")
                    sky_masks = batch["context"]["sky_mask_bhw1"]
                    sky_masks = rearrange(sky_masks, "b v h w 1 -> b (v h w) 1").squeeze(-1).bool()

                    if "valid_mask_bhw1" in batch["context"]:
                        invalid_mask = batch["context"]["valid_mask_bhw1"]
                        invalid_mask = (
                            rearrange(invalid_mask, "b v h w 1 -> b (v h w) 1").squeeze(-1).bool()
                        )
                        sky_masks = sky_masks & invalid_mask

                    output["gaussians"].means = output["gaussians"].means[sky_masks].unsqueeze(0)
                    output["gaussians"].covariances = (
                        output["gaussians"].covariances[sky_masks].unsqueeze(0)
                    )
                    output["gaussians"].opacities = (
                        output["gaussians"].opacities[sky_masks].unsqueeze(0)
                    )
                    output["gaussians"].harmonics = (
                        output["gaussians"].harmonics[sky_masks].unsqueeze(0)
                    )
                    output["gaussians"].scales = output["gaussians"].scales[sky_masks].unsqueeze(0)
                    output["gaussians"].rotations = (
                        output["gaussians"].rotations[sky_masks].unsqueeze(0)
                    )

            if "terrain_gaussians" in output:
                Path(self.output_dir).mkdir(parents=True, exist_ok=True)

                output["gaussians"].save_ply(
                    f"{self.output_dir}/{batch['scene'][0].replace('/', '_')}_gaussians.ply"
                )
                output["terrain_gaussians"].save_ply(
                    f"{self.output_dir}/{batch['scene'][0].replace('/', '_')}_terrain_gaussians.ply"
                )
                output["gaussians"] = output["terrain_gaussians"] + output["gaussians"]
                output["gaussians"].save_ply(
                    f"{self.output_dir}/{batch['scene'][0].replace('/', '_')}_gaussians_combined.ply"
                )

        return output

    @torch.no_grad()
    def save_output(
        self,
        batch,
        output,
        idx: int,
    ):
        output_dir = self.img_output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        visualize_combined(
            batch,
            output,
            output_dir,
        )

    @torch.no_grad()
    def visualize_cameras(
        self,
        batch,
        output,
    ):
        b, n, _, h, w = batch["context"]["image_b3hw"].shape

        with torch.no_grad():
            extrinsics = output["extrinsics_b44"]
            if extrinsics.shape[-2] == 3:
                extrinsics = torch.cat(
                    [
                        extrinsics,
                        torch.tensor([0.0, 0.0, 0.0, 1.0], device=extrinsics.device)
                        .view(1, 1, 1, 4)
                        .repeat(extrinsics.shape[0], extrinsics.shape[1], 1, 1),
                    ],
                    dim=-2,
                )

            extrinsics = torch.linalg.inv(extrinsics)
            intrinsics = output["intrinsics_b33"]
            for i in range(extrinsics[0].shape[0]):
                self.viser_viewer.add_camera_to_scene(
                    name=f"{i}/{'predicted'}",
                    extrinsics=extrinsics[0][i].cpu().numpy(),
                    intrinsics=intrinsics[0][i].cpu().numpy(),
                    color=(0, 255, 255),
                    image=output["renders_ground"].color[0][i].cpu().numpy(),
                )

            for i in range(batch["context"]["image_b3hw"][0].shape[0]):
                extrinsics = batch["context"]["extrinsics_b44"][0][i].cpu().numpy()
                intrinsics = batch["context"]["intrinsics_b33"][0][i].cpu().numpy()

                self.viser_viewer.add_camera_to_scene(
                    name=f"{i}/{'context'}",
                    extrinsics=extrinsics,
                    intrinsics=intrinsics,
                    color=(0, 255, 0),
                    image=batch["context"]["image_b3hw"][0][i].cpu().numpy(),
                )

    @torch.no_grad()
    def visualize_gaussians(
        self,
        gaussians: Gaussians,
    ):
        for i in range(gaussians.means.shape[0]):
            self.viser_viewer.add_splat(
                name="gaussians",
                centers=gaussians.means[i].cpu().numpy(),
                covariances=gaussians.covariances[i].cpu().numpy(),
                opacities=gaussians.opacities[i].cpu().numpy(),
                colors=(gaussians.harmonics[i][..., :3, 0] + 1).cpu().numpy() / 2,
            )

    def visualize_bev(self, batch, output):
        if "meta" not in batch:
            return
        if "sat" not in batch["meta"]:
            return
        if "gaussians" not in output:
            return

        depth_map = output["depth"][0][0].cpu().numpy()  # first frame depth output
        intrinsics = (
            batch["context"]["intrinsics_b33"][0][0].cpu().numpy()
        )  # first frame intrinsics
        gaussians = output["gaussians"]

        h, w = depth_map.shape[0:2]
        z_min = 0
        altitude = 2
        bev_cam2world = torch.tensor(
            [
                [1, 0, 0, 0],
                [0, 0, 1, -altitude],
                [0, -1, 0, z_min],
                [0, 0, 0, 1],
            ],
            dtype=torch.float32,
        )

        scale = batch["scale"][0]
        if scale == -1:
            from osmsplat.utils.align import align_a_to_b
            from osmsplat.utils.geometry import (
                closed_form_inverse_se3,
            )

            scale, r, t = align_a_to_b(
                closed_form_inverse_se3(output["extrinsics_b44"][0]),
                batch["context"]["extrinsics_b44"][0],
                return_aligned=False,
            )
            print("Estimated scale:", scale)
            print("Estimated rotation:", r)
            print("Estimated translation:", t)

        gaussian_units_to_sat_units = scale * batch["meta"]["pixels_per_meter"]

        fx = gaussian_units_to_sat_units
        fy = gaussian_units_to_sat_units
        cx = 518 // 2
        cy = 518 // 2
        bev_intrinsics = (
            torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        bev_image = self.model.gaussian_renderer(
            gaussians=gaussians,
            extrinsics=bev_cam2world.unsqueeze(0).unsqueeze(0).cuda(),
            intrinsics=bev_intrinsics.cuda(),
            image_shape=(518, 518),
            camera_model="ortho",
        )

        if self.save_outputs:
            save_image(
                bev_image.color[0],
                f"{self.output_dir}/bev_{batch['scene'][0].replace('/', '_')}.png",
            )
            save_image(
                batch["meta"]["sat"][0, 0].cpu(),
                f"{self.output_dir}/sat_{batch['scene'][0].replace('/', '_')}.png",
            )

        self.viser_viewer.add_camera_to_scene(
            name=f"{'bev_render'}",
            extrinsics=bev_cam2world.cpu().numpy(),
            intrinsics=intrinsics,
            color=(255, 0, 0),
            image=bev_image.color[0][0].cpu().numpy(),
        )


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="inference",
)
def main(cfg_dict: DictConfig):
    cfg = cfg_dict

    print(cfg)

    def set_torch_seeds(seed=0):
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    set_torch_seeds(cfg.seed)

    model = get_model(
        cfg.model, train_cfg=cfg.train, test_cfg=cfg.test, ckpt_path=cfg.checkpointing.load
    )
    logger.debug(f"Model summary:\n{ModelSummary(model, max_depth=2)}")

    # Dataset setup
    data_module = DataModule(
        cfg.datasets,
        cfg.data_loader,
    )

    dataloader = data_module.train_dataloader()

    # Run inference
    inference = Inference(
        model,
        dataloader=dataloader,
        output_dir=Path(cfg.output_dir),
        save_outputs=cfg.save_outputs,
        visualize=cfg.visualize,
        num_batches=cfg.num_batches,
        port=cfg.port,
        sky_mask=cfg.sky_mask,
    )
    inference.run()


if __name__ == "__main__":
    main()
