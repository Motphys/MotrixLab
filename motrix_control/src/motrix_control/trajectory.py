# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""Timed joint references in chain order, expressed in radians or metres."""

import math
from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass(frozen=True)
class JointReference:
    """Position and velocity vectors for one arm at one instant."""

    position: torch.Tensor
    velocity: torch.Tensor


class JointTrajectory(Protocol):
    @property
    def duration(self) -> float:
        """Duration in seconds."""
        ...

    def sample(self, time: float) -> JointReference:
        """Sample at a time in [0, duration], in seconds."""
        ...


@dataclass(frozen=True)
class CubicSegment:
    """Interpolate two keyframes with zero velocity at each endpoint."""

    start: torch.Tensor
    end: torch.Tensor
    duration: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Segment duration must be finite and positive")
        if self.start.ndim != 1 or self.end.shape != self.start.shape:
            raise ValueError("Joint keyframes must be vectors of equal length")

    def sample(self, time: float) -> JointReference:
        u = time / self.duration
        delta = self.end - self.start
        return JointReference(
            self.start + delta * (u * u * (3 - 2 * u)),
            delta * (6 * u * (1 - u) / self.duration),
        )


class JointPositionTracker:
    """Play one trajectory at the control rate, holding its final position."""

    def __init__(self, ctrl_dt: float) -> None:
        if not math.isfinite(ctrl_dt) or ctrl_dt <= 0:
            raise ValueError("Control period must be finite and positive")
        self._dt = ctrl_dt
        self.reset()

    def reset(self) -> None:
        self._trajectory: JointTrajectory | None = None
        self._step = 0

    def start(self, trajectory: JointTrajectory) -> None:
        self._trajectory = trajectory
        self._step = 0

    @property
    def finished(self) -> bool:
        """Whether the endpoint has been issued, independent of physical tracking error."""
        return self._trajectory is not None and (self._step - 1) * self._dt >= self._trajectory.duration

    def step(self) -> torch.Tensor:
        if self._trajectory is None:
            raise RuntimeError("Start a trajectory before stepping")
        time = min(self._step * self._dt, self._trajectory.duration)
        reference = self._trajectory.sample(time)
        self._step += 1
        return reference.position
