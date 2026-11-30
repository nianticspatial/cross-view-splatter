import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from dacite import Config, from_dict
from jaxtyping import Float, Int64
from torch import Tensor

from osmsplat.datasets._types import Stage
from osmsplat.datasets.view_sampler.view_sampler import ViewSampler
from osmsplat.evaluation.types import IndexEntry
from osmsplat.misc.step_tracker import StepTracker


@dataclass
class ViewSamplerEvaluationCfg:
    name: Literal["evaluation"]
    index_path: Path
    num_context_views: int


def resolve_index_path(index_path: str | Path) -> Path:
    """Resolve an evaluation index path.

    Relative paths are tried against the current working directory first and then against the
    repository root, so ``assets/tandt_ideal_sweep_22_15.json`` works from any directory.
    """
    index_path = Path(index_path)
    if index_path.exists():
        return index_path
    repo_root = Path(__file__).resolve().parents[4]
    candidate = repo_root / index_path
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Evaluation index {index_path} not found (also tried {candidate}).")


class ViewSamplerEvaluation(ViewSampler[ViewSamplerEvaluationCfg]):
    index: dict[str, IndexEntry | None]

    def __init__(
        self,
        cfg: ViewSamplerEvaluationCfg,
        stage: Stage,
        is_overfitting: bool,
        cameras_are_circular: bool,
        step_tracker: StepTracker | None,
    ) -> None:
        super().__init__(cfg, stage, is_overfitting, cameras_are_circular, step_tracker)

        self.cfg = cfg

        dacite_config = Config(cast=[tuple])
        index_path = resolve_index_path(cfg.index_path)
        with index_path.open("r") as f:
            self.index = {
                k: None if v is None else from_dict(IndexEntry, v, dacite_config)
                for k, v in json.load(f).items()
            }

    def sample(
        self,
        scene: str,
        extrinsics: Float[Tensor, "view 4 4"],
        intrinsics: Float[Tensor, "view 3 3"],
        device: torch.device = torch.device("cpu"),
    ) -> tuple[
        Int64[Tensor, " context_view"],  # indices for context views
        Int64[Tensor, " target_view"],  # indices for target views
        str | None,  # camera name if applicable
    ]:
        entry = self.index.get(scene)
        if entry is None:
            raise ValueError(f"No indices available for scene {scene}.")
        context_indices = torch.tensor(entry.context, dtype=torch.int64, device=device)
        target_indices = torch.tensor(entry.target, dtype=torch.int64, device=device)

        camera = entry.camera if entry.camera is not None else None

        return context_indices, target_indices, camera

    @property
    def num_context_views(self) -> int:
        return self.cfg.num_context_views

    @property
    def num_target_views(self) -> int:
        return 0
