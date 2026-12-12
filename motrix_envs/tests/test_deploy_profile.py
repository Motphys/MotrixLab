# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Deployment profile compilation for built-in environments."""

from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pytest
import torch
from motrix_robots.unitree import UnitreeGo2Robot

from motrix_deploy.profile import build_deployment_profile, registered_profile_compilers
from motrix_deploy_tasks.tasks.go2_walk import Go2WalkTaskSpec
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm, FuncActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_envs.deploy.g1_walk import _single_joint_position_action_term, _validate_gait_phase_observation
from motrix_envs.deploy.g1_wbt import build_g1_wbt_profile
from motrix_envs.deploy.robot import (
    build_robot_model,
    build_robot_spec,
    resolve_joint_actuators_in_canonical_order,
    validate_position_joint_control_bounds,
)
from motrix_envs.locomotion.humanoid.g1 import make_g129dof_walk_flat_cfg
from motrix_envs.locomotion.humanoid.walk_manager_mdp.observations import gait_phase_obs


@dataclass
class _ActuatorStub:
    target_name: str
    target_type: str = "joint"


@pytest.mark.parametrize(
    ("env_name", "command_scale"),
    [("go2-walk-flat", [1.0, 1.0, 1.0]), ("go2-walk-rough", [0.5, 0.5, 0.5])],
)
def test_go2_walk_environments_compile_shared_deployment_profiles(
    env_name: str,
    command_scale: list[float],
) -> None:
    profile = build_deployment_profile(env_name)
    env_cfg = registry.make_env_config(env_name)

    assert {"go2-walk-flat", "go2-walk-rough"} <= set(registered_profile_compilers())
    assert isinstance(profile.task, Go2WalkTaskSpec)
    assert profile.task.name == "go2_walk/v1"
    env = registry.make(env_name, num_envs=1, mode="train")
    assert profile.observation_size == env.observation_spec.policy.space.shape[0]
    assert profile.action_size == env.action_space.shape[0]
    assert profile.control.period_s == pytest.approx(env_cfg.ctrl_dt)
    assert profile.task.command_lower == pytest.approx(env_cfg.commands.velocity.lower)
    assert profile.task.command_upper == pytest.approx(env_cfg.commands.velocity.upper)
    # Command scale is an artifact/runtime input contract and intentionally differs by deployment environment.
    assert profile.task.command_scale == command_scale


def _other_action_process(actions: torch.Tensor, sim: Mapping[str, torch.Tensor]) -> None:
    sim["ctrl"].copy_(actions)


@configclass(kw_only=True)
class _OtherActionCfg(ActionCfg):
    def __call__(self, ctx: BuildContext) -> ActionTerm:
        return FuncActionTerm(
            process=_other_action_process,
            action_space=gym.spaces.Box(-1.0, 1.0, shape=(2,)),
        )


@pytest.mark.parametrize("env_name", ["k1-wbt-freekick", "dex-evt-wbt-dance"])
def test_g1_wbt_deploy_rejects_other_wbt_robot_configs(env_name: str) -> None:
    # WBT tasks share a config type, but G1 hardware joints/gains are not a
    # valid deployment contract for the other robots.
    with pytest.raises(TypeError, match="Unitree G1 29-DoF"):
        build_g1_wbt_profile(env_name)


def test_g1_deploy_requires_joint_position_action_semantics() -> None:
    cfg = JointPositionActionCfg()
    ctx = BuildContext(cfg=ManagerBasedEnvCfg(), actions={}, commands={}, num_envs=1, seed=0)
    term = cfg(ctx)
    assert _single_joint_position_action_term({"joint_position": term}, {"joint_position": cfg}) is term

    # A generic functional term may have the same simulator keys without
    # performing the reference/scale/clamp operation exported by this compiler.
    other_cfg = _OtherActionCfg()
    other_term = other_cfg(ctx)
    other_term.sim = {key: torch.zeros(2) for key in cfg.simbinding}
    with pytest.raises(TypeError, match="Expected JointPositionActionCfg"):
        _single_joint_position_action_term({"joint_position": other_term}, {"joint_position": other_cfg})


@pytest.mark.parametrize("names", [(), ("other",), ("joint_position", "other")])
def test_g1_deploy_requires_one_joint_position_action(names: tuple[str, ...]) -> None:
    cfg = JointPositionActionCfg()
    ctx = BuildContext(cfg=ManagerBasedEnvCfg(), actions={}, commands={}, num_envs=1, seed=0)
    terms: dict[str, ActionTerm] = {name: cfg(ctx) for name in names}
    with pytest.raises(ValueError, match="requires exactly one"):
        _single_joint_position_action_term(terms, {name: cfg for name in names})


def test_g1_deploy_phase_validation_accepts_task_defaults_and_explicit_params() -> None:
    policy = make_g129dof_walk_flat_cfg().observation_cfgs()["policy"]
    _validate_gait_phase_observation(policy["sin_phase"], offset=0, label="sine-phase")
    _validate_gait_phase_observation(policy["cos_phase"], offset=2, label="cosine-phase")
    for offset in (0, 2):
        cfg = FuncObservationCfg(func=gait_phase_obs, params={"offset": offset, "size": 2})
        _validate_gait_phase_observation(cfg, offset=offset, label="phase")


@pytest.mark.parametrize("params", [{"offset": 2}, {"size": 1}])
def test_g1_deploy_phase_validation_rejects_incompatible_slices(params: dict[str, int]) -> None:
    cfg = FuncObservationCfg(func=gait_phase_obs, params=params)
    with pytest.raises(ValueError, match="offset=0, size=2"):
        _validate_gait_phase_observation(cfg, offset=0, label="sine-phase")


def test_g1_deploy_phase_validation_rejects_other_observation_functions() -> None:
    def other_phase(ctx: ManagerContext) -> torch.Tensor:
        return ctx.env_id[:, None].float()

    with pytest.raises(ValueError, match="must use gait_phase_obs"):
        _validate_gait_phase_observation(FuncObservationCfg(func=other_phase), offset=0, label="sine-phase")


def test_robot_spec_is_built_without_an_environment_config() -> None:
    robot_cfg = UnitreeGo2Robot()
    model = build_robot_model(robot_cfg)
    spec = build_robot_spec(robot_cfg, key_pose_name="default", model=model)

    assert spec.base_link_name == "base"
    assert spec.joint_names[:3] == ("FL_hip_joint", "FL_thigh_joint", "FL_calf_joint")
    assert spec.joint_count == 12
    actuators = resolve_joint_actuators_in_canonical_order(model.actuators, spec.joint_names)
    np.testing.assert_array_equal(spec.torque_limit, [actuator.force_range[1] for actuator in actuators])


@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_deploy_position_bounds_must_match_native_joint_limits(bound: str) -> None:
    robot_cfg = registry.make_env_config("g1-walk-flat").scene.objs.robot
    model = build_robot_model(robot_cfg)
    spec = build_robot_spec(robot_cfg, key_pose_name="default", model=model)
    validate_position_joint_control_bounds(model, spec.joint_names, spec.position_lower, spec.position_upper)

    # Exported position bounds come from actuator controls. Validation must
    # independently compare them to joint limits, not reread the same controls.
    lower = np.asarray(spec.position_lower).copy()
    upper = np.asarray(spec.position_upper).copy()
    changed = lower if bound == "lower" else upper
    changed[0] += 0.1
    with pytest.raises(ValueError, match=f"{bound} joint limits"):
        validate_position_joint_control_bounds(model, spec.joint_names, lower, upper)


def test_joint_actuator_resolution_is_canonical_and_strict() -> None:
    joint_b_actuator = _ActuatorStub("joint_b")
    joint_a_actuator = _ActuatorStub("joint_a")
    site_actuator = _ActuatorStub("site", target_type="site")

    assert resolve_joint_actuators_in_canonical_order(
        [joint_b_actuator, site_actuator, joint_a_actuator],
        ["joint_a", "joint_b"],
    ) == [joint_a_actuator, joint_b_actuator]

    with pytest.raises(ValueError, match="Multiple actuators"):
        resolve_joint_actuators_in_canonical_order(
            [_ActuatorStub("joint_a"), _ActuatorStub("joint_a")],
            ["joint_a"],
        )
    with pytest.raises(ValueError, match="No actuator targets canonical joints"):
        resolve_joint_actuators_in_canonical_order([_ActuatorStub("joint_a")], ["joint_a", "joint_b"])
    with pytest.raises(ValueError, match="Canonical joint names must be unique"):
        resolve_joint_actuators_in_canonical_order([_ActuatorStub("joint_a")], ["joint_a", "joint_a"])
