import hydra
from omegaconf import DictConfig, OmegaConf

from osmsplat.train import train_func


@hydra.main(version_base=None, config_path="../../configs", config_name="main")
def main(cfg: DictConfig) -> None:
    """
    Main function to run the training from the CLI.

    Args:
        cfg (DictConfig): main config
    """
    train_func(OmegaConf.to_container(cfg, resolve=True))


if __name__ == "__main__":
    main()
