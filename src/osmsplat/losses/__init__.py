import logging

from hydra.utils import instantiate

from osmsplat.losses.loss_3dgs_alpha import Loss3DGSAlpha, Loss3DGSAlphaCfg
from osmsplat.losses.loss_3dgs_depth_consistency import (
    Loss3DGSDepthConsistency,
    Loss3DGSDepthConsistencyCfg,
)
from osmsplat.losses.loss_3dgs_lpips import Loss3DGSLpips, Loss3DGSLpipsCfg
from osmsplat.losses.loss_3dgs_mse import Loss3DGSMse, Loss3DGSMseCfg
from osmsplat.losses.loss_3dgs_normal import Loss3DGSNormal, Loss3DGSNormalCfg
from osmsplat.losses.loss_3dgs_scales import Loss3DGSScales, Loss3DGSScalesCfg
from osmsplat.losses.loss_3dgs_ssim import Loss3DGSSSIM, Loss3DGSSSIMCfg
from osmsplat.losses.loss_bev import LossBev, LossBevCfg
from osmsplat.losses.loss_camera import LossCamera, LossCameraCfg
from osmsplat.losses.loss_depth import LossDepth, LossDepthCfg
from osmsplat.losses.loss_sat_camera import LossSatCamera, LossSatCameraCfg
from osmsplat.losses.loss_scale import LossScale, LossScaleCfg
from osmsplat.losses.loss_sky_depth import LossSkyDepth, LossSkyDepthCfg
from osmsplat.losses.loss_terrain_consistency import (
    LossTerrainConsistency,
    LossTerrainConsistencyCfg,
)
from osmsplat.losses.loss_terrain_height import LossTerrainHeight, LossTerrainHeightCfg
from osmsplat.losses.loss_terrain_mse import LossTerrainMse, LossTerrainMseCfg
from osmsplat.losses.loss_terrain_normal import LossTerrainNormal, LossTerrainNormalCfg

LOSSES_CONFIG = {
    "3dgs_lpips": (Loss3DGSLpips, Loss3DGSLpipsCfg),
    "3dgs_mse": (Loss3DGSMse, Loss3DGSMseCfg),
    "3dgs_ssim": (Loss3DGSSSIM, Loss3DGSSSIMCfg),
    "3dgs_depth_consistency": (
        Loss3DGSDepthConsistency,
        Loss3DGSDepthConsistencyCfg,
    ),
    "3dgs_alpha": (Loss3DGSAlpha, Loss3DGSAlphaCfg),
    "3dgs_normal": (Loss3DGSNormal, Loss3DGSNormalCfg),
    "3dgs_scales": (Loss3DGSScales, Loss3DGSScalesCfg),
    "camera": (LossCamera, LossCameraCfg),
    "depth": (LossDepth, LossDepthCfg),
    "sat_camera": (LossSatCamera, LossSatCameraCfg),
    "bev": (LossBev, LossBevCfg),
    "terrain_height": (LossTerrainHeight, LossTerrainHeightCfg),
    "terrain_mse": (LossTerrainMse, LossTerrainMseCfg),
    "terrain_normal": (LossTerrainNormal, LossTerrainNormalCfg),
    "terrain_consistency": (LossTerrainConsistency, LossTerrainConsistencyCfg),
    "sky_depth": (LossSkyDepth, LossSkyDepthCfg),
    "scale": (LossScale, LossScaleCfg),
}

logger = logging.getLogger("osmsplat.losses")


def get_losses(cfg):
    return_losses = []
    for name, config in cfg.items():
        loss_class, loss_config = LOSSES_CONFIG.get(name, None)
        if loss_class is None:
            raise ValueError(f"Loss {name} is not implemented.")

        # This throws TypeError if config has missing or incompatible fields
        loss_config = instantiate(config)

        logger.info(f"Instantiating loss {name} with config: {loss_config}")

        loss = loss_class(cfg=loss_config)
        return_losses.append(loss)

    if len(return_losses) == 1:
        return return_losses[0]
    return return_losses
