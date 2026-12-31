# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Controllers that map selected observation groups to batched actions."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch

from motrix_env_core.observations import EnvObs


class EnvController(Protocol):
    """Consume only the selected observation groups and produce one batch of raw actions."""

    def reset(self, obs: EnvObs, env_ids: torch.Tensor | None = None) -> None: ...

    def act(self, obs: EnvObs) -> torch.Tensor: ...


@dataclass(frozen=True)
class PolicyController:
    """Use a stateless batched inference function with one named observation group."""

    infer: Callable[[torch.Tensor], torch.Tensor]
    group: str = "policy"

    def reset(self, obs: EnvObs, env_ids: torch.Tensor | None = None) -> None:
        """Stateless policies have no per-row memory."""

    def act(self, obs: EnvObs) -> torch.Tensor:
        return self.infer(obs[self.group])
