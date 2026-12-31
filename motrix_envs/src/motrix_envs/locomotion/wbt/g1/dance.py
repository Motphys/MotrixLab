# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""G1 dance tracking task."""

from motrix_env_core import registry
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_envs.locomotion.wbt.cfg import WbtEnvCfg

from .common import MOTION_DIR, make_g1_wbt_cfg


@registry.envcfg("g1-wbt-dance")
def make_g129dof_wbt_dance_cfg() -> WbtEnvCfg:
    """Track the G1 dance motion corpus with the manager-based environment.

    The corpus directory holds one schema v1 npz per clip: a single clip
    trains one motion, and additional clips (e.g. pulled from LAFAN1) train
    the whole corpus.

    zh_CN: 让 Unitree G1 在 dance 语料目录上做全身跟踪；目录内一个 clip
    即单动作训练，放入多个 clip 即多动作训练。
    """

    return make_g1_wbt_cfg(motion_files=(str(MOTION_DIR / "dance"),))


registry.env("g1-wbt-dance")(ManagerBasedRLEnv)
