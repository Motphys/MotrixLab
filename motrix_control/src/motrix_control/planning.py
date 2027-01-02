# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""Synchronous, single-arm planning against a planner's current world."""

from dataclasses import dataclass
from typing import Protocol

from motrix_control.trajectory import JointTrajectory


@dataclass(frozen=True)
class JointGoal:
    """Joint positions in the configured chain order (rad or m)."""

    positions: tuple[float, ...]


@dataclass(frozen=True)
class PoseGoal:
    """World pose of the tool centre in metres and XYZW quaternion order."""

    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]


@dataclass(frozen=True)
class Payload:
    """Held entity and its pose relative to the mount link (metres, XYZW)."""

    entity: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]


@dataclass(frozen=True)
class PlanRequest:
    goal: JointGoal | PoseGoal
    payload: Payload | None = None


@dataclass(frozen=True)
class PlanResult:
    trajectory: JointTrajectory | None = None
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if (self.trajectory is None) == (self.failure_reason is None):
            raise ValueError("A plan must contain exactly one trajectory or failure reason")

    @property
    def success(self) -> bool:
        return self.trajectory is not None


class MotionPlanner(Protocol):
    def plan(self, request: PlanRequest) -> PlanResult:
        """Solve from the current world, accounting for the payload for this call only."""
        ...
