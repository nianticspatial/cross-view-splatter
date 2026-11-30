import logging
import os
from pathlib import Path
from typing import Optional

import torch
from hydra.utils import instantiate
from lightning.pytorch import LightningModule

from osmsplat.models.vggt import VGGT, VGGTConfig, VGGTSatConfig

logger = logging.getLogger("osmsplat.models")

MODEL_CONFIGS = {
    "vggt": (VGGT, VGGTConfig),
    "vggt_sat": (VGGT, VGGTSatConfig),
}


def convert_anysplat_state_dict(pretrained_state_dict, sh_degree=1, dtype=torch.float):
    """
    Convert anysplat state_dict to our state dict.
    """
    init_num_keys = len(list(pretrained_state_dict.keys()))

    # remove 'encoder.' from keys
    new_pretrained_state_dict = {}
    for k, v in pretrained_state_dict.items():
        if k.startswith("encoder."):
            new_pretrained_state_dict[".".join(k.split(".")[1:])] = v.to(dtype)
        else:
            new_pretrained_state_dict[k] = v.to(dtype)
    pretrained_state_dict = new_pretrained_state_dict
    assert len(list(pretrained_state_dict.keys())) == init_num_keys

    # rename 'gaussian_param_head' into 'gaussian_head._head'
    new_pretrained_state_dict = {}
    for k, v in pretrained_state_dict.items():
        if k.startswith("gaussian_param_head."):
            new_pretrained_state_dict["gaussian_head._head." + ".".join(k.split(".")[1:])] = v
        else:
            new_pretrained_state_dict[k] = v
    pretrained_state_dict = new_pretrained_state_dict
    assert len(list(pretrained_state_dict.keys())) == init_num_keys

    # rename 'gaussian_head._head.input_merger' into 'gaussian_head._head.rgb_inject'
    new_pretrained_state_dict = {}
    for k, v in pretrained_state_dict.items():
        if k.startswith("gaussian_head._head.input_merger."):
            new_pretrained_state_dict[
                "gaussian_head._head.rgb_inject." + ".".join(k.split(".")[3:])
            ] = v
        else:
            new_pretrained_state_dict[k] = v
    pretrained_state_dict = new_pretrained_state_dict
    assert len(list(pretrained_state_dict.keys())) == init_num_keys

    # truncate
    # gaussian_head._head.scratch.output_conv2.2.weight
    # and
    # gaussian_head._head.scratch.output_conv2.2.bias
    # to match sh_degree
    # density/opacity, scale, rotation, sh: 3 * ((sh_degree+1)**2), conf

    sh_dim = (sh_degree + 1) ** 2
    og_sh_dim = (4 + 1) ** 2
    chunk_sizes = (1 + 3 + 4, 3 * og_sh_dim, 1)

    chunk1, chunk2, chunk3 = pretrained_state_dict[
        "gaussian_head._head.scratch.output_conv2.2.weight"
    ].split(chunk_sizes, dim=0)

    chunk2 = chunk2.reshape(3, og_sh_dim, chunk2.shape[1], chunk2.shape[2], chunk2.shape[3])
    chunk2 = chunk2[:, :sh_dim]
    chunk2 = chunk2.reshape(3 * sh_dim, chunk2.shape[2], chunk2.shape[3], chunk2.shape[4])

    pretrained_state_dict["gaussian_head._head.scratch.output_conv2.2.weight"] = torch.cat(
        [chunk1, chunk2, chunk3],
        dim=0,
    )

    chunk1, chunk2, chunk3 = pretrained_state_dict[
        "gaussian_head._head.scratch.output_conv2.2.bias"
    ].split(chunk_sizes, dim=0)
    chunk2 = chunk2.reshape(3, og_sh_dim)
    chunk2 = chunk2[:, :sh_dim]
    chunk2 = chunk2.reshape(3 * sh_dim)

    pretrained_state_dict["gaussian_head._head.scratch.output_conv2.2.bias"] = torch.cat(
        [chunk1, chunk2, chunk3],
        dim=0,
    )

    return pretrained_state_dict


HF_PREFIX = "hf://"


def resolve_weights_path(path: Optional[str]) -> Optional[str]:
    """Resolve a weights path, downloading it when it is a remote URI.

    Supported forms:
      * local path (returned unchanged)
      * ``hf://<org>/<repo>/<filename>`` -- downloaded with ``huggingface_hub``

    Remote files are stored in ``$OSMSPLAT_WEIGHTS_ROOT`` (default ``./pretrained_weights``)
    and reused on later calls.

    Args:
        path: Local path or remote URI.

    Returns:
        A local file path, or None if ``path`` is None.
    """
    if path is None:
        return None
    path = str(path)
    local_dir = Path(os.environ.get("OSMSPLAT_WEIGHTS_ROOT", "./pretrained_weights"))

    if path.startswith(HF_PREFIX):
        from huggingface_hub import hf_hub_download

        parts = path[len(HF_PREFIX) :].split("/")
        if len(parts) < 3:
            raise ValueError(f"Expected hf://<org>/<repo>/<filename>, got {path}")
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        local_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Fetching {filename} from Hugging Face repo {repo_id} into {local_dir}")
        return hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir))

    return path


def load_model_weights(model, weights_path, pretrained_weights_path=None):
    """
    Load model weights from specified paths.

    If `pretrained_weights_path` are provided, they are loaded first. Remaining weights not in pretrained weights are then loaded from the `weights_path`.

    Args:
        model: The model to load weights into.
        weights_path (str): Path to the weights file to load.
        pretrained_weights_path (str): Path to the pretrained weights file.

    Returns:
        model
    """
    # 1) first load pretrained weights (model.pt) if provided
    pretrained_state_dict = None
    missing_keys, unexpected_keys = [], []
    weights_path = resolve_weights_path(weights_path)
    pretrained_weights_path = resolve_weights_path(pretrained_weights_path)
    if pretrained_weights_path is not None:
        logger.info(f"Loading pretrained weights from {pretrained_weights_path}")
        pretrained_state_dict = torch.load(
            pretrained_weights_path, map_location="cpu", weights_only=True
        )

        if "state_dict" in pretrained_state_dict:
            logger.info("Found 'state_dict' in checkpoint")
            pretrained_state_dict = pretrained_state_dict["state_dict"]

        missing_keys, unexpected_keys = model.load_state_dict(pretrained_state_dict, strict=False)

    # 2) then load the weights from the checkpoint if provided
    if weights_path is not None:
        logger.info(f"Loading weights from {weights_path}")
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        if pretrained_weights_path is not None:
            # If pretrained weights were loaded, we need to filter the state_dict
            # to only include keys that are not in the pretrained weights.

            state_dict = {k: v for k, v in state_dict.items() if k not in pretrained_state_dict}
            logger.info(f"Loading {len(state_dict)} tensors not present in the pretrained weights")
            pretrained_state_dict.update(state_dict)
            missing_keys, unexpected_keys = model.load_state_dict(
                pretrained_state_dict, strict=False
            )
        else:
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    if missing_keys:
        logger.warning(f"{len(missing_keys)} missing keys when loading model: {missing_keys}")
    if unexpected_keys:
        logger.warning(
            f"{len(unexpected_keys)} unexpected keys when loading model: {unexpected_keys}"
        )

    return model


def get_model(
    model_cfg,
    optimizer_cfg=None,
    train_cfg=None,
    test_cfg=None,
    step_tracker=None,
    losses=None,
    pl_logger=None,
    profiler=None,
    ckpt_path: Optional[str] = None,
) -> LightningModule:
    """
    Instantiate a model based on the provided configuration.
    Args:
        cfg: Configuration object containing model parameters.
    """

    model_class, model_config = MODEL_CONFIGS.get(model_cfg.name, (None, None))
    if model_class is None:
        raise ValueError(f"Model {model_cfg.name} is not implemented.")

    # This throws TypeError if config has missing or incompatible fields
    model_config = instantiate(model_cfg)
    logger.info(f"Instantiating model {model_cfg.name} with config: {model_config}")

    ckpt_path = resolve_weights_path(ckpt_path)
    if ckpt_path is not None:
        logger.info(f"Loading model weights from checkpoint: {ckpt_path}")
        model = model_class.load_from_checkpoint(
            ckpt_path,
            model_cfg=model_config,
            optimizer_cfg=optimizer_cfg,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            step_tracker=step_tracker,
            losses=losses,
            pl_logger=pl_logger,
            profiler=profiler,
            strict=False,
        )
    else:
        model = model_class(
            model_cfg=model_config,
            optimizer_cfg=optimizer_cfg,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            step_tracker=step_tracker,
            losses=losses,
            pl_logger=pl_logger,
            profiler=profiler,
        )

        if model_config.weights is not None or model_config.pretrained_weights is not None:
            model = load_model_weights(model, model_config.weights, model_config.pretrained_weights)

    return model
