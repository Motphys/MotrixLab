# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Resolve configured robot key poses into backend body joint order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from motrix_env_core.config.scene.base import RobotCfg

__all__ = ["resolved_key_pose"]


def resolved_key_pose(
    name: str,
    robot_cfg: RobotCfg,
    pose_name: str,
    joint_names: tuple[str, ...],
) -> np.ndarray:
    """Permute one declared key pose into the body joint order.

    Every declared joint must exist on the body and every body joint must be
    covered by the declaration; violations raise at compile time.

    Args:
        name: ``SceneObjsCfg`` field name of the body, for error messages.
        robot_cfg: The robot config declaring the key poses.
        pose_name: The key pose to permute.
        joint_names: The body's named joints in joint-DOF order.

    Returns:
        ``(len(joint_names),)`` float32 joint angles in body order.

    Raises:
        ValueError: If the pose is undeclared, a declared joint does not exist
            on the body, or a body joint is not covered by the declaration.
    """
    joint_index = {joint: index for index, joint in enumerate(joint_names)}
    resolved = [robot_cfg.resolve_name(joint) for joint in robot_cfg.key_pose.joint_names]
    unknown = sorted(set(resolved).difference(joint_index))
    if unknown:
        raise ValueError(f"RobotCfg for body {name!r} declares key-pose joints unknown to the body: {unknown}.")
    missing = sorted(set(joint_names).difference(resolved))
    if missing:
        raise ValueError(f"RobotCfg for body {name!r} key poses must cover every joint; missing: {missing}.")
    try:
        values = robot_cfg.key_pose.poses[pose_name]
    except KeyError as error:
        raise ValueError(
            f"RobotCfg for body {name!r} has no key pose {pose_name!r}; "
            f"available poses: {sorted(robot_cfg.key_pose.poses)}."
        ) from error
    pose = np.zeros((len(joint_names),), dtype=np.float32)
    for joint, value in zip(resolved, values, strict=True):
        pose[joint_index[joint]] = value
    return pose
