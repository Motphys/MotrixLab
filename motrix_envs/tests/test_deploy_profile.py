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
from motrix_env_core.manager.actions import ActionCfg, ActionTerm, build_action
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.observations import command_obs
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_envs.deploy.g1_walk import _single_joint_position_action_term, _validate_gait_phase_observation
from motrix_envs.deploy.g1_wbt import build_g1_wbt_profile
from motrix_envs.deploy.go2_walk import build_go2_walk_profile
from motrix_envs.deploy.robot import (
    build_robot_model,
    build_robot_spec,
    resolve_joint_actuators_in_canonical_order,
    validate_position_joint_control_bounds,
)
from motrix_envs.locomotion.humanoid.g1 import make_g129dof_walk_flat_cfg
from motrix_envs.locomotion.humanoid.mdp.observations import gait_phase_obs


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
    # The v1 policy interface is fixed independently of simulator construction.
    assert profile.observation_size == 49
    assert profile.action_size == profile.robot.joint_count == 12
    assert profile.control.period_s == pytest.approx(env_cfg.ctrl_dt)
    velocity_cfg = env_cfg.command_cfgs()["velocity"].velocity
    assert profile.task.command_lower == pytest.approx(velocity_cfg.lower)
    assert profile.task.command_upper == pytest.approx(velocity_cfg.upper)
    # Command scale is an artifact/runtime input contract and intentionally differs by deployment environment.
    assert profile.task.command_scale == command_scale


@pytest.mark.parametrize(
    "encoding",
    [
        "reordered",
        "group_history",
        "term_history",
        "clip",
        "scale",
        "gravity_sign",
        "action_function",
        "position_params",
        "velocity_params",
    ],
)
def test_go2_deploy_rejects_unrepresentable_policy_encoding(encoding: str, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = registry.make_env_config("go2-walk-flat")
    group = cfg.observation_group_cfgs()["policy"]
    if encoding == "reordered":
        group.terms = dict(reversed(group.terms.items()))
    elif encoding == "group_history":
        group.history_length = 2
    elif encoding == "term_history":
        group.terms["gyro"].history_length = 2
    elif encoding == "clip":
        group.terms["gyro"].clip = (-1.0, 1.0)
    elif encoding == "scale":
        group.terms["actions"].scale = 2.0
    elif encoding == "gravity_sign":
        group.terms["gravity"].params["sign"] = 1.0
    elif encoding == "action_function":
        group.terms["actions"].func = command_obs
    elif encoding == "position_params":
        params = group.terms["joint_position"].params
        params["defaults"] = params["joint_pos"]
    else:
        group.terms["joint_velocity"].params["sign"] = -1.0
    monkeypatch.setattr(registry, "make_env_config", lambda name: cfg)
    reason = {
        "reordered": "ordered policy terms",
        "group_history": "observation history",
        "term_history": "history or clipping",
        "clip": "history or clipping",
        "scale": "extra policy term 'actions' scaling",
        "gravity_sign": "policy term 'gravity' encoding",
        "action_function": "policy term 'actions' encoding",
        "position_params": "policy term 'joint_position' encoding",
        "velocity_params": "policy term 'joint_velocity' encoding",
    }[encoding]
    with pytest.raises(ValueError, match=reason):
        build_go2_walk_profile("go2-walk-flat")


@pytest.mark.parametrize("minimum", [0.25, 0.8])
def test_go2_deployment_exports_training_tilt_threshold(monkeypatch: pytest.MonkeyPatch, minimum: float) -> None:
    cfg = registry.make_env_config("go2-walk-rough")
    cfg.terminations["fallen"].params["minimum"] = minimum
    monkeypatch.setattr(registry, "make_env_config", lambda name: cfg)
    profile = build_go2_walk_profile("go2-walk-rough")
    assert profile.task.termination_min_up_z == pytest.approx(minimum)


@pytest.mark.parametrize("encoding", ["missing", "function", "sensor", "parameter"])
def test_go2_deployment_rejects_unsupported_fallen_termination(monkeypatch: pytest.MonkeyPatch, encoding: str) -> None:
    cfg = registry.make_env_config("go2-walk-flat")
    if encoding == "missing":
        del cfg.terminations["fallen"]
    elif encoding == "function":
        cfg.terminations["fallen"].func = command_obs
    elif encoding == "sensor":
        cfg.terminations["fallen"].params["upvector"] = cfg.observations["policy"].terms["gyro"].params["signal"]
    else:
        del cfg.terminations["fallen"].params["minimum"]
    monkeypatch.setattr(registry, "make_env_config", lambda name: cfg)
    with pytest.raises(ValueError, match="standard fallen termination"):
        build_go2_walk_profile("go2-walk-flat")


@dataclass(frozen=True)
class _OtherAction(ActionTerm):
    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        self.sim["ctrl"].copy_(actions)


@configclass(kw_only=True)
class _OtherActionCfg(ActionCfg):
    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, shape=(2,))

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _OtherAction()


@pytest.mark.parametrize("env_name", ["k1-wbt-freekick", "dex-evt-wbt-dance"])
def test_g1_wbt_deploy_rejects_other_wbt_robot_configs(env_name: str) -> None:
    # WBT tasks share a config type, but G1 hardware joints/gains are not a
    # valid deployment contract for the other robots.
    with pytest.raises(TypeError, match="Unitree G1 29-DoF"):
        build_g1_wbt_profile(env_name)


def test_g1_deploy_requires_joint_position_action_semantics() -> None:
    cfg = JointPositionActionCfg(use_default_offset=False)
    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=1, seed=0)
    model = {"ctrl_range": torch.tensor([[-1.0, 1.0], [-1.0, 1.0]])}
    space = cfg.action_space(model=model)
    term = build_action(cfg, ctx, model=model, name="joint_position", space=space)
    assert _single_joint_position_action_term({"joint_position": term}, {"joint_position": cfg}) is term

    # A custom term may have the same simulator keys without
    # performing the reference/scale/clamp operation exported by this compiler.
    other_cfg = _OtherActionCfg()
    other_space = other_cfg.action_space(model={})
    other_term = build_action(other_cfg, ctx, model={}, name="joint_position", space=other_space)
    other_term.sim["ctrl"] = torch.zeros(1, 2)
    with pytest.raises(TypeError, match="Expected JointPositionActionCfg"):
        _single_joint_position_action_term({"joint_position": other_term}, {"joint_position": other_cfg})


@pytest.mark.parametrize("names", [(), ("other",), ("joint_position", "other")])
def test_g1_deploy_requires_one_joint_position_action(names: tuple[str, ...]) -> None:
    cfg = JointPositionActionCfg(use_default_offset=False)
    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=1, seed=0)
    model = {"ctrl_range": torch.tensor([[-1.0, 1.0]])}
    space = cfg.action_space(model=model)
    terms = {name: build_action(cfg, ctx, model=model, name=name, space=space) for name in names}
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


@pytest.mark.parametrize("lag", [1, 3])
def test_go2_deployment_rejects_actuator_delay(monkeypatch: pytest.MonkeyPatch, lag: int) -> None:
    cfg = registry.make_env_config("go2-walk-flat")
    actuator = next(iter(cfg.scene.objs.robot.actuators.values()))
    actuator.delay_min_lag = lag
    actuator.delay_max_lag = lag
    monkeypatch.setattr(registry, "make_env_config", lambda name: cfg)
    with pytest.raises(ValueError, match="does not support actuator delay"):
        build_go2_walk_profile("go2-walk-flat")
