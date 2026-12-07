# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Public API for manager-based environments and terms."""

from motrix_env_core.manager.actions import (
    ActionCfg,
    ActionState,
    ActionTerm,
    ManagerActionsCfg,
)
from motrix_env_core.manager.commands import CommandCfg, CommandTerm, ManagerCommandsCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg, ManagerEnv
from motrix_env_core.manager.events import EventCfg, EventTerm, FuncEventCfg, ManagerEventsCfg
from motrix_env_core.manager.metrics import metric
from motrix_env_core.manager.observations import (
    FuncObservationCfg,
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ObservationTermCfg,
    ObsTerm,
)
from motrix_env_core.manager.rewards import FuncRewardCfg, ManagerRewardsCfg, RewardTerm, RewardTermCfg
from motrix_env_core.manager.terminations import (
    FuncTerminationCfg,
    ManagerTerminationsCfg,
    TerminationManager,
    TerminationTerm,
    TerminationTermCfg,
)
from motrix_env_core.manager.terms import BaseTerm
from motrix_env_core.sim import SimQueriesCfg

__all__ = [
    "ActionCfg",
    "ActionTerm",
    "ActionState",
    "CommandCfg",
    "CommandTerm",
    "ManagerActionsCfg",
    "ManagerBasedEnvCfg",
    "ManagerCommandsCfg",
    "BuildContext",
    "ManagerContext",
    "ManagerEnv",
    "ManagerObservationGroupCfg",
    "ManagerObservationsCfg",
    "ManagerRewardsCfg",
    "ManagerTerminationsCfg",
    "SimQueriesCfg",
    "ObsTerm",
    "ObservationTermCfg",
    "BaseTerm",
    "RewardTerm",
    "RewardTermCfg",
    "FuncObservationCfg",
    "FuncRewardCfg",
    "FuncTerminationCfg",
    "EventCfg",
    "EventTerm",
    "FuncEventCfg",
    "ManagerEventsCfg",
    "TerminationManager",
    "TerminationTermCfg",
    "TerminationTerm",
    "metric",
]
