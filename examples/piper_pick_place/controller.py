# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""Single Piper transfer. Only the motion between the two low poses needs a detour."""

from dataclasses import dataclass

import torch

from examples.piper_pick_place.env_cfg import HOME, OPEN, TOOL_Z
from motrix_control.planning import JointGoal, MotionPlanner, Payload, PlanRequest
from motrix_control.trajectory import CubicSegment, JointPositionTracker
from motrix_env_core.math.quaternion import inverse, mul, rotate_inverse
from motrix_env_core.observations import EnvObs


@dataclass(frozen=True)
class Move:
    name: str
    goal: torch.Tensor
    gripper: torch.Tensor
    duration: float | None


class PickPlaceController:
    groups = ("joints", "hand", "hand_quat", "ball", "ball_quat")

    def __init__(self, ctrl_dt: float, planner: MotionPlanner | None = None) -> None:
        self.planner = planner
        self.tracker = JointPositionTracker(ctrl_dt)
        high = torch.tensor(HOME)
        # Vertical approach and pinch, with the ball centered 121 mm beyond link6.
        low = torch.tensor([HOME[0], 1.999483, -1.450705, 0, 1.109273, 0])
        grasp = torch.tensor([HOME[0], 2.058218, -1.377057, 0, 0.976890, 0])
        turn = torch.tensor([-2 * HOME[0], 0, 0, 0, 0, 0])
        # Approximate gravity torque divided by position gains near the grasp pose.
        self.bias = torch.tensor([0, -0.0036, -0.0017, 0, 0, 0])
        self.tool = torch.tensor([0.0, 0.0, TOOL_Z])
        # Piper uses opposite signs for the two finger slides.
        opened = torch.tensor([OPEN, -OPEN])
        closed = torch.tensor([0.024, -0.024])
        self.moves = [
            Move("approach", low, opened, 0.8),
            Move("descend", grasp, opened, 0.5),
            Move("settle", grasp, opened, 0.2),
            Move("grasp", grasp, closed, 0.3),
            Move("lift", low, closed, 0.5),
        ]
        if planner is None:
            self.moves.extend(
                [
                    Move("raise", high, closed, 0.8),
                    Move("cross", high + turn, closed, 1.4),
                    Move("lower", low + turn, closed, 0.8),
                ]
            )
        else:
            self.moves.append(Move("transfer", low + turn, closed, None))
        self.moves.extend(
            [
                Move("place", grasp + turn, closed, 0.5),
                Move("release", grasp + turn, opened, 0.3),
                Move("retreat", high + turn, opened, 1.0),
            ]
        )

    def reset(self, obs: EnvObs, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is not None and not env_ids.numel():
            return
        self.tracker.reset()
        self.index = 0
        self._start(obs, obs["joints"][0].clone())

    @property
    def finished(self) -> bool:
        return self.index == len(self.moves) - 1 and self.tracker.finished

    def _start(self, obs: EnvObs, start: torch.Tensor) -> None:
        move = self.moves[self.index]
        if move.duration is not None:
            self.tracker.start(CubicSegment(start, move.goal, move.duration))
            return

        # Express the measured ball transform in the hand frame, not the tool frame.
        hand_quat = obs["hand_quat"][0]
        offset = rotate_inverse(hand_quat, obs["ball"][0] - obs["hand"][0])
        orientation = mul(inverse(hand_quat), obs["ball_quat"][0])
        payload = Payload("ball", tuple(offset.tolist()), tuple(orientation.tolist()))
        request = PlanRequest(JointGoal(tuple(move.goal.tolist())), payload)
        assert self.planner is not None
        result = self.planner.plan(request)
        if result.trajectory is None:
            raise RuntimeError(f"Transfer planning failed ({result.failure_reason})")
        self.tracker.start(result.trajectory)

    def act(self, obs: EnvObs) -> torch.Tensor:
        move = self.moves[self.index]
        if self.tracker.finished and not self.finished:
            if (obs["joints"][0] - move.goal).abs().max() > 0.015:
                raise RuntimeError(f"Arm missed the {move.name} target")
            if move.name == "lift" and obs["ball"][0, 2] < 0.05:
                raise RuntimeError("Ball did not lift with the gripper")
            self.index += 1
            self._start(obs, move.goal)
            move = self.moves[self.index]

        if move.name in ("raise", "cross", "lower", "transfer", "place"):
            offset = rotate_inverse(obs["hand_quat"][0], obs["ball"][0] - obs["hand"][0])
            if torch.linalg.vector_norm(offset - self.tool) > 0.015:
                raise RuntimeError("Lost the ball during transfer")

        position = self.tracker.step() + self.bias
        return torch.cat((position, move.gripper)).unsqueeze(0)
