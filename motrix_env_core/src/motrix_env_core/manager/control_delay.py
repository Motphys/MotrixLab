# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Control-clock actuator history, independent of actuator kinds and simulator I/O."""

from collections.abc import Mapping
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ActuatorDelayGroup:
    name: str
    indices: torch.Tensor
    minimum: int
    maximum: int


@dataclass(frozen=True)
class ControlBinding:
    """Borrowed actuator columns and full-batch requested-value write buffer."""

    indices: torch.Tensor
    values: torch.Tensor


class ActuatorDelayRuntime:
    """Own requests, applied controls and reset-fixed lag history on the default device.

    Construction requires disjoint, nonempty delayed groups with valid actuator
    indices. Reset inputs and bindings are full-batch tensors in actuator
    coordinates; row indices select original environment rows, not compact rows.
    The caller owns the meaning and construction of initial control values.
    """

    def __init__(
        self,
        num_envs: int,
        num_actuators: int,
        groups: tuple[ActuatorDelayGroup, ...],
    ) -> None:
        self._rows = torch.arange(num_envs)
        self._groups = groups
        self._delayed_columns = torch.cat([group.indices for group in groups])
        immediate = torch.ones(num_actuators, dtype=torch.bool)
        immediate[self._delayed_columns] = False
        self._immediate_columns = torch.arange(num_actuators)[immediate]
        self.requested = torch.zeros((num_envs, num_actuators), dtype=torch.float32)
        self.applied = torch.zeros_like(self.requested)
        self._history = torch.zeros(
            (max(group.maximum for group in groups) + 1, num_envs, num_actuators), dtype=torch.float32
        )
        self._lags = [torch.zeros(num_envs, dtype=torch.int64) for _ in groups]
        # Keep the changing slot in tensor data, not Python guards: a compiled
        # advance must reuse one graph across every history wrap.
        self._cursor = torch.zeros(1, dtype=torch.int64)

    def write(self, ids: torch.Tensor | None, controls: Mapping[str, ControlBinding]) -> None:
        self.write_bindings(self._rows if ids is None else ids, tuple(controls.values()))

    def write_bindings(self, rows: torch.Tensor, controls: tuple[ControlBinding, ...]) -> None:
        """Route ordered bindings, updating undelayed controls immediately."""
        for binding in controls:
            self.requested[rows[:, None], binding.indices] = binding.values[rows]
        self.applied[rows[:, None], self._immediate_columns] = self.requested[rows[:, None], self._immediate_columns]

    def reset(
        self,
        ids: torch.Tensor | None,
        initial_controls: torch.Tensor,
        controls: Mapping[str, ControlBinding],
    ) -> None:
        self.reset_bindings(self._rows if ids is None else ids, initial_controls, tuple(controls.values()))

    def reset_bindings(
        self,
        rows: torch.Tensor,
        initial_controls: torch.Tensor,
        controls: tuple[ControlBinding, ...],
    ) -> None:
        """Apply explicit overrides, backfill all history and sample only selected rows.

        Initial controls cover the full batch and all actuator columns. Ordered
        explicit bindings take precedence, with later bindings winning overlaps.
        Partial resets leave other rows and the shared control clock untouched.
        """
        self.requested[rows] = initial_controls[rows]
        self.write_bindings(rows, controls)
        self._history[:, rows] = self.requested[rows]
        for group, lags in zip(self._groups, self._lags):
            lags[rows] = torch.randint(group.minimum, group.maximum + 1, (len(rows),))
        self.applied[rows] = self.requested[rows]

    def advance(self) -> None:
        """Record full-batch requests and compute controls for one control tick."""
        self._history.index_copy_(0, self._cursor, self.requested.unsqueeze(0))
        for group, lags in zip(self._groups, self._lags):
            slots = (self._cursor - lags) % len(self._history)
            self.applied[:, group.indices] = self._history[slots[:, None], self._rows[:, None], group.indices]
        self._cursor.add_(1).remainder_(len(self._history))
