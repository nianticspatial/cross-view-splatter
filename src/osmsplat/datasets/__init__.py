import logging
from typing import Literal

from osmsplat.datasets.dataset_dl3dv import DatasetDL3DV
from osmsplat.datasets.dataset_dl3dv_benchmark import DatasetDL3DVBenchmark
from osmsplat.datasets.dataset_mapfree import DatasetMapFree
from osmsplat.datasets.dataset_tandt import DatasetTandT
from osmsplat.datasets.dataset_vigor import DatasetVIGOR
from osmsplat.datasets.dataset_vkitti import DatasetVKITTI
from osmsplat.datasets.view_sampler import get_view_sampler

logger = logging.getLogger("osmsplat.datasets")

try:  # optional dependencies: metropolis_sdk, pyquaternion, GDAL (pip install -e ".[metropolis]")
    from osmsplat.datasets.dataset_metropolis import DatasetMetropolis
except ImportError as exc:  # pragma: no cover - depends on the environment
    _METROPOLIS_IMPORT_ERROR = str(exc)

    class DatasetMetropolis:  # type: ignore[no-redef]
        """Placeholder raising a helpful error when the Metropolis dependencies are missing."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "The Metropolis loader needs metropolis_sdk, pyquaternion and GDAL: "
                'pip install -e ".[metropolis]" and conda install gdal. '
                f"Original error: {_METROPOLIS_IMPORT_ERROR}"
            )


DATASETS = {
    "mapfree": DatasetMapFree,
    "tandt": DatasetTandT,
    "vkitti": DatasetVKITTI,
    "vigor": DatasetVIGOR,
    "metropolis": DatasetMetropolis,
    "dl3dv": DatasetDL3DV,
    "dl3dv_benchmark": DatasetDL3DVBenchmark,
}


def get_datasets(
    datasets,
    stage: Literal["train", "test", "val"] = "train",
    step_tracker=None,
):
    logger.info(f"Requested datasets: {', '.join(datasets.keys())}")

    return_datasets = []
    for name, cfg in datasets.items():
        dataset_class = DATASETS.get(name, None)
        if dataset_class is None:
            raise ValueError(f"Dataset {name} is not implemented.")

        view_sampler = get_view_sampler(
            cfg.view_sampler,
            stage,
            cfg.overfit_to_scene is not None,
            cfg.cameras_are_circular,
            step_tracker,
        )

        dataset = dataset_class(cfg=cfg, stage=stage, view_sampler=view_sampler)
        return_datasets.append(dataset)
    return return_datasets
