import logging
import math
import os
from pathlib import Path

import hydra
import torch
import wandb
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
from lightning.pytorch.profilers import SimpleProfiler
from lightning.pytorch.utilities.model_summary import ModelSummary
from omegaconf import OmegaConf

from osmsplat.datasets.data_module import DataModule
from osmsplat.losses import get_losses
from osmsplat.misc.step_tracker import StepTracker
from osmsplat.models import get_model

torch.set_float32_matmul_precision("high")

logger = logging.getLogger("osmsplat.main")


def train_func(cfg_dict: dict) -> None:
    cfg = OmegaConf.create(cfg_dict)
    # print(OmegaConf.to_yaml(cfg))

    # output dir
    if "output_dir" in cfg:
        output_dir = Path(cfg.output_dir)
    else:
        output_dir = Path(hydra.core.hydra_config.HydraConfig.get()["runtime"]["output_dir"])

    os.makedirs(output_dir, exist_ok=True)
    if cfg.train.debug_mode:
        os.makedirs(cfg.train.debug_scratch_folder, exist_ok=True)

    logger.info(f"Saving outputs to {output_dir}.")
    logger.info(f"Device count {torch.cuda.device_count()}")

    # Initialize logger based on config
    logger_type = cfg.get("logger", "wandb")  # Default to wandb for backward compatibility

    if logger_type == "tensorboard":
        tensorboard_dir = output_dir / "tensorboard"
        os.makedirs(tensorboard_dir, exist_ok=True)
        pl_logger = TensorBoardLogger(
            save_dir=str(tensorboard_dir),
            name=cfg.tensorboard.get("name", cfg.get("name", "default")),
            version=0,
        )
        logger.info(f"TensorBoard logs will be saved to: {tensorboard_dir}")
        print("\n" + "=" * 80)
        print(f"To visualize logs, run:\n  tensorboard --logdir={tensorboard_dir}")
        print("=" * 80 + "\n")
    else:  # wandb (default)
        pl_logger = WandbLogger(log_model="all")

    callbacks = []
    if logger_type == "tensorboard":
        if cfg.tensorboard.get("mode", "online") != "disabled":
            callbacks.append(LearningRateMonitor("step", True))
    else:  # wandb
        if cfg.wandb.mode != "disabled":
            if "WANDB_API_KEY" in os.environ:
                print("Using WANDB_API_KEY from environment variables.")
                wandb.login(key=os.environ["WANDB_API_KEY"])
            pl_logger = WandbLogger(
                project=cfg.wandb.project,
                mode=cfg.wandb.mode,
                name=f"{cfg.wandb.name} ({output_dir.parent.name}/{output_dir.name})",
                tags=cfg.wandb.get("tags", None),
                log_model=False,
                save_dir=output_dir / cfg.wandb.name,
                config=OmegaConf.to_container(cfg),
            )
            callbacks.append(LearningRateMonitor("step", True))

            # On rank != 0, wandb.run is None.
            if wandb.run is not None:
                wandb.run.log_code("src")

    # Get the experiment name based on logger type
    experiment_name = cfg.wandb.name if logger_type == "wandb" else cfg.tensorboard.name

    callbacks.append(
        ModelCheckpoint(
            output_dir / experiment_name / "checkpoints",
            every_n_train_steps=cfg.checkpointing.every_n_train_steps,
            save_top_k=cfg.checkpointing.save_top_k,
            save_weights_only=cfg.checkpointing.save_weights_only,
            monitor="info/global_step",
            mode="max",
        )
    )
    callbacks[-1].CHECKPOINT_EQUALS_CHAR = "_"

    profiler = SimpleProfiler(
        filename="profiler_output",
        dirpath=output_dir,
    )
    logger.info(f"Profiler will save output to {profiler.dirpath}")

    trainer = Trainer(
        max_epochs=-1,
        num_nodes=cfg.trainer.num_nodes,
        accelerator="auto",
        devices="auto",
        logger=pl_logger,
        benchmark=False,
        precision="bf16-mixed" if cfg.precision == "mixed" else "32",
        callbacks=callbacks,
        val_check_interval=cfg.trainer.val_check_interval,
        check_val_every_n_epoch=None,
        enable_progress_bar=True,
        gradient_clip_val=cfg.trainer.gradient_clip_val,
        gradient_clip_algorithm="value",
        max_steps=cfg.trainer.max_steps,
        inference_mode=False if cfg.mode == "test" else True,
        profiler=profiler,
        enable_model_summary=False,
        accumulate_grad_batches=cfg.trainer.get("accumulate_grad_batches", 1),
        strategy=("ddp_find_unused_parameters_true" if torch.cuda.device_count() > 1 else "auto"),
        num_sanity_val_steps=0,
    )

    step_tracker = StepTracker()

    losses = get_losses(cfg.losses)

    # Checkpoint loading logic
    if cfg.checkpointing.load:
        ckpt_path = cfg.checkpointing.load
    else:
        # find if there are any checkpoints in the output_dir
        # output_dir / cfg.wandb.name / "checkpoints",
        # checkpoints_dir = os.path.join(output_dir, cfg.wandb.name, "checkpoints")
        # ckpt_path = None
        # if os.path.isdir(checkpoints_dir):
        #    list_of_checkpoints = glob.glob(os.path.join(checkpoints_dir, "*.ckpt"))
        #    if list_of_checkpoints:
        #        list_of_checkpoints.sort(key=os.path.getmtime, reverse=True)
        #        ckpt_path = list_of_checkpoints[0]
        ckpt_path = None

    model = get_model(
        model_cfg=cfg.model,
        optimizer_cfg=cfg.optimizer,
        train_cfg=cfg.train,
        test_cfg=cfg.test,
        step_tracker=step_tracker,
        losses=losses,
        pl_logger=pl_logger,
        profiler=profiler,
        ckpt_path=ckpt_path,
    )
    # model = torch.compile(model)

    logger.info(f"Model summary:\n{ModelSummary(model, max_depth=2)}")

    if len(cfg.datasets.keys()) == 1:
        train_weights = None
    else:
        if cfg.train.get("train_weights", None) is not None:
            train_weights = cfg.train.train_weights
            assert math.isclose(sum(train_weights), 1.0), "Weighted samples must sum to 1."
        else:
            train_weights = [1.0 / len(cfg.datasets.keys())] * len(cfg.datasets.keys())

    data_module = DataModule(
        cfg.datasets,
        cfg.data_loader,
        step_tracker,
        train_weights=train_weights,
    )

    if cfg.mode == "train":
        logger.info("Starting training...")
        trainer.fit(
            model=model,
            datamodule=data_module,
            # ckpt_path=ckpt_path,
        )
    elif cfg.mode == "test":
        logger.info("Starting testing...")
        trainer.test(
            model=model,
            datamodule=data_module,
            ckpt_path=cfg.checkpointing.load,
        )
