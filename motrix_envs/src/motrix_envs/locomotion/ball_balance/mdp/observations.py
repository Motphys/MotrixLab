# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Observation terms for the manager-based ball-balance task."""

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import (
    ManagerContext,
    ObservationTermCfg,
    ObsTerm,
)
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.math.quaternion import rotate_inverse as rotate_inverse_batch


def ball_relative_position_obs(ctx: ManagerContext) -> torch.Tensor:
    relative = ctx.sim["ball_pos"] - ctx.sim["robot_base_pos"]
    return rotate_inverse_batch(ctx.sim["robot_base_quat"], relative)


@configclass(kw_only=True)
class BallRelativePositionObsCfg(ObservationTermCfg):
    """Ball position relative to the robot base, in the base frame."""

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(ball_relative_position_obs)


def ball_relative_velocity_obs(ctx: ManagerContext) -> torch.Tensor:
    return rotate_inverse_batch(ctx.sim["robot_base_quat"], ctx.sim["ball_lin_vel"])


@configclass(kw_only=True)
class BallRelativeVelocityObsCfg(ObservationTermCfg):
    """Ball linear velocity in the robot base frame."""

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(ball_relative_velocity_obs)


def ball_position_obs(ctx: ManagerContext) -> torch.Tensor:
    return ctx.sim["ball_pos"]


@configclass(kw_only=True)
class BallPositionObsCfg(ObservationTermCfg):
    """Ball position in the world frame (value observations only)."""

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(ball_position_obs)


def ball_velocity_obs(ctx: ManagerContext) -> torch.Tensor:
    return ctx.sim["ball_lin_vel"]


@configclass(kw_only=True)
class BallVelocityObsCfg(ObservationTermCfg):
    """Ball linear velocity in the world frame (value observations only)."""

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(ball_velocity_obs)
