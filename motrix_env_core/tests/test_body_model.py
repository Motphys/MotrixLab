# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Configured key poses resolve to complete, ordered joint coordinates."""

import numpy as np
import pytest

from motrix_env_core.config.scene import KeyPoseCfg, MjcfFileCfg, RobotCfg
from motrix_env_core.sim.body import resolved_key_pose


def _robot_cfg(**kwargs) -> RobotCfg:
    defaults = dict(
        model=MjcfFileCfg(file="unused.xml"),
        base_link_name="base",
        key_pose=KeyPoseCfg(
            joint_names=["j2", "j1"],
            poses={"default": [0.4, -0.1], "stand": [0.0, 0.0]},
        ),
    )
    defaults.update(kwargs)
    return RobotCfg(**defaults)


def test_resolved_key_pose_permutes_into_body_joint_order() -> None:
    pose = resolved_key_pose("robot", _robot_cfg(), "default", ("j1", "j2"))
    np.testing.assert_allclose(pose, [-0.1, 0.4])
    assert pose.dtype == np.float32


def test_resolved_key_pose_selects_named_reference_independently() -> None:
    cfg = _robot_cfg(init_key_pose="stand")
    np.testing.assert_allclose(resolved_key_pose("robot", cfg, cfg.init_key_pose, ("j1", "j2")), [0.0, 0.0])
    np.testing.assert_allclose(resolved_key_pose("robot", cfg, "default", ("j1", "j2")), [-0.1, 0.4])


def test_resolved_key_pose_routes_local_names() -> None:
    cfg = _robot_cfg(prefix="r_")
    np.testing.assert_allclose(resolved_key_pose("robot", cfg, "default", ("r_j1", "r_j2")), [-0.1, 0.4])


@pytest.mark.parametrize(
    "cfg,pose,message",
    [
        (
            _robot_cfg(key_pose=KeyPoseCfg(joint_names=["j1", "ghost"], poses={"default": [0.0, 0.0]})),
            "default",
            "unknown to the body.*ghost",
        ),
        (_robot_cfg(), "crouch", "has no key pose 'crouch'"),
        (
            _robot_cfg(key_pose=KeyPoseCfg(joint_names=["j1"], poses={"default": [0.0]})),
            "default",
            "must cover every joint.*j2",
        ),
    ],
)
def test_resolved_key_pose_reports_invalid_declaration(cfg: RobotCfg, pose: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolved_key_pose("robot", cfg, pose, ("j1", "j2"))


def test_robot_cfg_validate_rejects_missing_init_key_pose(tmp_path):
    model_file = tmp_path / "robot.xml"
    model_file.touch()

    with pytest.raises(ValueError, match="init_key_pose 'crouch'"):
        _robot_cfg(model=MjcfFileCfg(file=model_file), init_key_pose="crouch").validate("robot")
