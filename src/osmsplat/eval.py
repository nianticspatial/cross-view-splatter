import logging
import os
from pathlib import Path

import hydra
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.utilities.model_summary import ModelSummary
from omegaconf import OmegaConf

from osmsplat.datasets.data_module import DataModule
from osmsplat.losses import get_losses
from osmsplat.misc.step_tracker import StepTracker
from osmsplat.models import get_model

torch.set_float32_matmul_precision("high")

logger = logging.getLogger("osmsplat.eval")
logger.setLevel(logging.INFO)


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


@torch.no_grad()
@hydra.main(version_base=None, config_path="../../configs", config_name="main")
def eval_func(cfg_dict: dict) -> None:
    cfg = OmegaConf.create(cfg_dict)
    # print(OmegaConf.to_yaml(cfg))

    if cfg.train.debug_mode:
        os.makedirs(cfg.train.debug_scratch_folder, exist_ok=True)

    logger.info(f"Device count {torch.cuda.device_count()}")

    # logs are written to os.path.join(save_dir, name, date)

    step_tracker = StepTracker()

    losses = get_losses(cfg.losses)

    model = get_model(
        model_cfg=cfg.model,
        optimizer_cfg=cfg.optimizer,
        train_cfg=cfg.train,
        test_cfg=cfg.test,
        step_tracker=step_tracker,
        losses=losses,
        ckpt_path=cfg.checkpointing.load,
    ).to("cuda")

    logger.info(f"Model summary:\n{ModelSummary(model, max_depth=2)}")

    data_module = DataModule(
        cfg.datasets,
        cfg.data_loader,
        step_tracker,
    )
    logger.info("Starting testing...")

    output_path = Path(cfg.test.output_path)  # TODO: check any weirdness with output paths
    os.makedirs(output_path, exist_ok=True)

    trainer = Trainer(
        max_epochs=-1,
        num_nodes=cfg.trainer.num_nodes,
        accelerator="auto",
        devices="auto",
        benchmark=False,
        precision="bf16-mixed" if cfg.precision == "mixed" else "32",
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        enable_progress_bar=True,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        gradient_clip_algorithm="value",
        max_steps=cfg.trainer.max_steps,
        inference_mode=True,
        enable_model_summary=False,
        accumulate_grad_batches=cfg.trainer.get("accumulate_grad_batches", 1),
        strategy=("ddp_find_unused_parameters_true" if torch.cuda.device_count() > 1 else "auto"),
    )

    model.aggregator = model.aggregator.to(torch.bfloat16)
    trainer.test(model, datamodule=data_module)


if __name__ == "__main__":
    eval_func()
