# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import logging

# Establish shared CPU startup policy before plugin imports initialize Torch.
from motrix_rl.cpu_scheduling import initialize_cpu_scheduling

initialize_cpu_scheduling(role="trainer")

import hydra  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from motrix_env_core.renderer import RenderConfig  # noqa: E402
from motrix_rl import runner  # noqa: E402
from motrix_rl.cli import run_cli, to_typed_config  # noqa: E402
from motrix_rl.config import TrainConfig  # noqa: E402
from motrix_rl.plugins import load_plugins  # noqa: E402

# Plugin schemas must be available before Hydra composes the selected task.
load_plugins()

logger = logging.getLogger(__name__)


def run(cfg: TrainConfig) -> None:
    render = RenderConfig() if cfg.render else None

    train_result = runner.train(
        runner.TrainRequest(
            config=cfg,
            render=render,
        )
    )

    if cfg.play:
        try:
            train_result.play(
                render=RenderConfig(),
            )
        except FileNotFoundError as e:
            logger.error(f"Unable to play after training: {e}")
            return


@hydra.main(version_base=None, config_path="pkg://motrix_rl.configs", config_name="train")
def _hydra_main(cfg: DictConfig) -> None:
    run(to_typed_config(cfg, TrainConfig))


def main() -> None:
    run_cli(_hydra_main)
