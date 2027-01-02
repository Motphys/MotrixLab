# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""Synchronous planning on the current state of one MotrixSim CPU world."""

from dataclasses import dataclass

import motrixsim as mtx
import numpy as np
import torch
from motrixsim import planner as sdk

from motrix_control.planning import JointGoal, PlanRequest, PlanResult
from motrix_control.trajectory import JointReference
from motrix_env_motrixsim.runtime import MotrixSimBackend


@dataclass(frozen=True)
class MotrixSimTrajectory:
    """Keep the native interpolation and time parameterization intact."""

    trajectory: sdk.JointTrajectory

    @property
    def duration(self) -> float:
        return self.trajectory.duration_sec

    def sample(self, time: float) -> JointReference:
        return JointReference(
            torch.tensor(self.trajectory.position_at(time), dtype=torch.float32),
            torch.tensor(self.trajectory.velocity_at(time), dtype=torch.float32),
        )


class MotrixSimMotionPlanner:
    """Bind one robot's chain to a live CPU backend for its lifetime."""

    def __init__(
        self,
        backend: MotrixSimBackend,
        *,
        robot: str,
        end_link: str,
        gripper_links: tuple[str, ...] = (),
        tool_offset: tuple[float, float, float, float, float, float, float] = (0, 0, 0, 0, 0, 0, 1),
        max_velocity: float = 1.0,
        seed: int = 42,
    ) -> None:
        self._backend = backend
        links = backend.entity_map.entities[robot].links
        self._mount = links[end_link]
        self._gripper = tuple(links[name] for name in gripper_links)

        def build(model: mtx.SceneModel, data: mtx.SceneData) -> sdk.MotionPlanner:
            chain = mtx.ik.IkChain(model, self._mount, end_effector_offset=tool_offset)
            return sdk.MotionPlanner(chain, max_velocity=max_velocity, seed=seed, trajectory_mode="quintic_stop")

        self._planner = backend.query_single_world(build)

    def plan(self, request: PlanRequest) -> PlanResult:
        goal = request.goal
        native_goal: sdk.PlanGoal
        if isinstance(goal, JointGoal):
            native_goal = sdk.JointGoal(goal.positions)
        else:
            native_goal = sdk.CartesianGoal(
                sdk.PointPositionGoal(np.asarray(goal.position, dtype=np.float32), tolerance=0.002),
                sdk.QuaternionOrientationGoal(goal.orientation, tolerance=0.01),
            )
        native_request = sdk.MotionPlanRequest(native_goal)

        def solve(model: mtx.SceneModel, data: mtx.SceneData) -> sdk.MotionPlanResult:
            payload = request.payload
            if payload is None:
                return self._planner.plan(data, native_request)
            self._planner.attach_body(
                model,
                self._backend.entity_map.root_links[payload.entity],
                self._mount,
                self._gripper,
                np.asarray((*payload.position, *payload.orientation), dtype=np.float32),
            )
            try:
                return self._planner.plan(data, native_request)
            finally:
                self._planner.detach_body(model)

        result = self._backend.query_single_world(solve)
        if not result.success:
            return PlanResult(failure_reason=result.failure_reason or result.status)
        if result.trajectory is None:
            raise RuntimeError("MotrixSim reported success without a trajectory")
        return PlanResult(MotrixSimTrajectory(result.trajectory))
