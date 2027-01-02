# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

"""Boundary checks using a real CPU scene and a stand-in for an interrupted search."""

from unittest.mock import Mock, patch

import pytest
import torch
from motrix_robots.piper import ARM_JOINTS, PiperArm
from motrixsim import planner as sdk

from motrix_control.planning import JointGoal, Payload, PlanRequest, PoseGoal
from motrix_control_motrixsim.planning import MotrixSimMotionPlanner
from motrix_env_core.config.scene import SceneCfg, SceneObjsCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration


def test_planner_rejects_ambiguous_world() -> None:
    backend = MotrixSimBackend(SceneCfg(objs=SceneObjsCfg(robot=PiperArm())), SimCfg(), 2)
    with pytest.raises(ValueError, match="num_envs=1"):
        MotrixSimMotionPlanner(backend, robot="robot", end_link="link6")


def test_failed_payload_request_does_not_leak_into_next_plan() -> None:
    from examples.piper_pick_place.env_cfg import make_cfg

    cfg = make_cfg()
    cfg.scene.objs.robot.prefix = "arm_"
    cfg.scene.objs.ball.prefix = "object_"
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    with patch.object(sdk, "MotionPlanner") as factory:
        planner = MotrixSimMotionPlanner(backend, robot="robot", end_link="link6", gripper_links=("link7",))
    native = factory.return_value
    native.plan.side_effect = [
        RuntimeError("interrupted"),
        Mock(success=False, failure_reason=None, status="ik_failed"),
    ]
    payload = Payload("ball", (0.0, 0.0, 0.1), (0.0, 0.0, 0.0, 1.0))
    with pytest.raises(RuntimeError, match="interrupted"):
        planner.plan(PlanRequest(JointGoal((0.0,) * len(ARM_JOINTS)), payload))
    _, body, mount, ignored, offset = native.attach_body.call_args.args
    assert (body, mount, ignored) == ("object_ball", "arm_link6", ("arm_link7",))
    assert offset == pytest.approx((*payload.position, *payload.orientation))
    native.detach_body.assert_called_once()
    result = planner.plan(PlanRequest(PoseGoal((0.3, 0.1, 0.2), (1.0, 0.0, 0.0, 0.0))))
    assert result.failure_reason == "ik_failed"
    native.attach_body.assert_called_once()


def test_native_plans_start_at_current_joints_without_moving_the_robot() -> None:
    from examples.piper_pick_place.env_cfg import FINGERS, HOME, OPEN, make_cfg

    cfg = make_cfg()
    backend = MotrixSimBackend(cfg.scene, cfg.sim, 1)
    planner = MotrixSimMotionPlanner(backend, robot="robot", end_link="link6")
    joints = JointSelector(names=ARM_JOINTS)
    reset = backend.compile_writes(
        {"arm": joints.write.position, "fingers": JointSelector(names=FINGERS).write.position}, reset=True
    )
    read = backend.compile_reads({"arm": joints.position})
    for displacement in (0.1, -0.1):
        start = torch.tensor(HOME)
        start[0] += displacement
        reset.buffer("arm").copy_(start)
        reset.buffer("fingers").copy_(torch.tensor([OPEN, -OPEN]))
        reset.execute()
        result = planner.plan(PlanRequest(JointGoal(HOME)))
        trajectory = result.trajectory
        assert trajectory is not None, result.failure_reason
        torch.testing.assert_close(trajectory.sample(0).position, start)
        torch.testing.assert_close(trajectory.sample(trajectory.duration).position, torch.tensor(HOME))
        read.execute()
        torch.testing.assert_close(read["arm"][0], start)
