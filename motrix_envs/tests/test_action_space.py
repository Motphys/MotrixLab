# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.mdp.action_space import joint_position_action_space_from_ctrl_ranges
from motrix_env_core.sim.model import ActuatorJointPositionQuery


def test_joint_position_action_space_uses_symmetric_position_ranges():
    space = joint_position_action_space_from_ctrl_ranges(
        torch.tensor([[-1.0, 3.0], [-0.5, 0.75]]),
        default_angles=torch.tensor([-0.25, 0.5], dtype=torch.float32),
        action_scales=torch.tensor([0.25, 0.5], dtype=torch.float32),
    )

    np.testing.assert_allclose(space.low, [-13.0, -2.0])
    np.testing.assert_allclose(space.high, [13.0, 2.0])


def test_joint_position_action_space_subset_indices_keep_their_own_bounds():
    # A subset in explicit order keeps its own bounds without re-indexing twice.
    space = joint_position_action_space_from_ctrl_ranges(
        torch.tensor([[-1.0, 1.0], [-2.0, 2.0], [-4.0, 4.0]]),
        default_angles=torch.zeros(2, dtype=torch.float32),
        action_scales=1.0,
        actuator_indices=torch.tensor([2, 0], dtype=torch.int64),
    )

    np.testing.assert_allclose(space.low, [-4.0, -1.0])
    np.testing.assert_allclose(space.high, [4.0, 1.0])


@pytest.mark.parametrize(
    "env_name",
    [
        "anymalc-walk-flat",
        "anymalc-walk-rough",
        "go1-walk-flat",
        "go1-walk-rough",
        "go2-walk-flat",
        "go2-walk-rough",
    ],
)
@pytest.mark.integration
def test_quadruped_action_space_maps_to_actuator_control_limits(env_name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.compiler.reset()
    compile_torch = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: compile_torch(fn, backend="eager", fullgraph=True))
    # Play disables actuator delay, isolating the action-to-target mapping.
    env = registry.make(env_name, num_envs=2, mode="play")
    action = env.cfg.actions["joints"]
    default_query = ActuatorJointPositionQuery(selection=action.actuators, key_pose=action.key_pose)
    model = env.sim.compile_model((action.actuators.default_range, default_query))
    control_ranges = action.actuators.default_range.resolve(model, context="action bounds")
    default = default_query.resolve(model, context="action default")
    reads = env.sim.compile_reads({"ctrl": action.actuators.ctrl})
    env.initialize()
    env.step(torch.zeros((2, *env.action_space.shape), dtype=torch.float32))
    reads.execute()
    torch.testing.assert_close(reads["ctrl"], default.expand(2, -1), rtol=1e-7, atol=0)

    action_low = torch.as_tensor(env.action_space.low)
    action_high = torch.as_tensor(env.action_space.high)
    target_low = default + action.action_scale * action_low
    target_high = default + action.action_scale * action_high
    torch.testing.assert_close(target_low, control_ranges[:, 0], rtol=1e-7, atol=0)
    torch.testing.assert_close(target_high, control_ranges[:, 1], rtol=1e-7, atol=0)
