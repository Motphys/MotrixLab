# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch

from motrix_env_core.rl.mdp.rewards import (
    ang_vel_xy_reward,
    dof_limit_reward,
    lin_vel_z_reward,
    undesired_contacts_reward,
)


def test_velocity_penalties_select_axes_without_mutating_inputs() -> None:
    velocity = torch.tensor([[3.0, -4.0, 2.0], [-1.0, 2.0, -3.0]])
    original = velocity.clone()
    torch.testing.assert_close(lin_vel_z_reward(None, velocity), torch.tensor([4.0, 9.0]))
    torch.testing.assert_close(ang_vel_xy_reward(None, velocity), torch.tensor([25.0, 5.0]))
    torch.testing.assert_close(velocity, original)


def test_dof_limit_reward_sums_soft_limit_excursions_and_caps_each_row() -> None:
    limits = torch.tensor([[-1.0, 3.0], [-4.0, 2.0]])
    positions = torch.tensor([[1.0, -1.0], [2.5, -3.0], [10.0, -10.0]])

    result = dof_limit_reward(None, soft_limit=0.5, cap=2.0, position_limits=limits, robot_dof_pos=positions)

    torch.testing.assert_close(result, torch.tensor([0.0, 1.0, 2.0]))


def test_undesired_contacts_reward_counts_force_norm_not_torque() -> None:
    forces = torch.tensor(
        [
            [[3.0, 4.0, 0.0, 100.0, 100.0, 100.0], [0.0, 0.0, 6.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 100.0, 100.0, 100.0], [6.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[6.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 6.0, 0.0, 0.0, 0.0, 0.0]],
        ]
    )

    result = undesired_contacts_reward(None, threshold=5.0, undesired_contact_forces=forces)

    torch.testing.assert_close(result, torch.tensor([1.0, 1.0, 2.0]))
