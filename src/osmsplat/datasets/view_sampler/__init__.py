from typing import Any

from osmsplat.datasets._types import Stage
from osmsplat.datasets.view_sampler.view_sampler import ViewSampler
from osmsplat.datasets.view_sampler.view_sampler_all import (
    ViewSamplerAll,
    ViewSamplerAllCfg,
)
from osmsplat.datasets.view_sampler.view_sampler_bounded import (
    ViewSamplerBounded,
    ViewSamplerBoundedCfg,
)
from osmsplat.datasets.view_sampler.view_sampler_evaluation import (
    ViewSamplerEvaluation,
    ViewSamplerEvaluationCfg,
)
from osmsplat.datasets.view_sampler.view_sampler_pose import (
    ViewSamplerPose,
    ViewSamplerPoseCfg,
)
from osmsplat.misc.step_tracker import StepTracker

VIEW_SAMPLERS: dict[str, ViewSampler[Any]] = {
    "all": ViewSamplerAll,
    "bounded": ViewSamplerBounded,
    "evaluation": ViewSamplerEvaluation,
    "pose": ViewSamplerPose,
}

ViewSamplerCfg = (
    ViewSamplerBoundedCfg | ViewSamplerEvaluationCfg | ViewSamplerAllCfg | ViewSamplerPoseCfg
)


def get_view_sampler(
    cfg: ViewSamplerCfg,
    stage: Stage,
    overfit: bool,
    cameras_are_circular: bool,
    step_tracker: StepTracker | None,
) -> ViewSampler[Any]:
    return VIEW_SAMPLERS[cfg.name](
        cfg,
        stage,
        overfit,
        cameras_are_circular,
        step_tracker,
    )
