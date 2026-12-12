# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from motrix_env_core.config.scene import KeyPoseCfg, ModelFileCfg, RobotCfg
from motrix_env_core.manager.actions import ActionTerm
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.resolver import ManagerTermResolver
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.observations import (
    actions_obs,
    body_joint_vel_obs,
)
from motrix_env_core.mdp.rewards import dof_limit_reward
from motrix_env_core.sim import BodyJointVelocityQuery
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_envs.locomotion.wbt.cfg import make_wbt_events_cfg, make_wbt_observations_cfg
from motrix_envs.locomotion.wbt.mdp.observations import (
    make_dof_pos_rel_obs_cfg,
)
from motrix_envs.locomotion.wbt.mdp.reset import (
    reset_body_lin_vel,
    reset_body_pos,
    reset_body_rot_vel,
)


class _Action(ActionTerm):
    def _process(self, actions: torch.Tensor) -> torch.Tensor:
        return actions

    def _reset(self, ids: torch.Tensor) -> None:
        pass


def _action() -> ActionTerm:
    term = _Action()
    term.action_space = gym.spaces.Box(-1.0, 1.0, (3,))
    term._bind({}, 1, 17)
    return term


class _FakeObjs:
    """Attribute- and item-accessible objs stand-in (like SceneObjsCfg)."""

    def __init__(self, robot):
        self.robot = robot

    def __getitem__(self, name):
        return getattr(self, name)


class _FakeSimData:
    """Minimal read-program stand-in: query/view plus key-based reads."""

    def __init__(self, queries: dict, views: dict) -> None:
        self._queries = queries
        self._views = views

    def query(self, key: str):
        return self._queries[key]

    def view(self, key: str):
        return self._views[key]

    def __getitem__(self, key: str):
        return self.view(key)


def _env() -> SimpleNamespace:
    robot = RobotCfg(
        model=ModelFileCfg(file="unused.xml"),
        base_link_name="resolved_robot",
        key_pose=KeyPoseCfg(joint_names=["a", "b", "c"], poses={"default": [0.5, 1.0, 1.5]}),
    )
    joint_names = tuple(robot.resolve_name(name) for name in robot.key_pose.joint_names)
    return BuildContext(
        cfg=SimpleNamespace(scene=SimpleNamespace(objs=_FakeObjs(robot))),
        num_envs=1,
        seed=17,
        actions={"joint_position": _action()},
        commands={},
        model=SimModel(
            query_values={},
            entity_map=SceneEntityMap(
                entities={
                    "robot": EntityNames(
                        joints=dict(zip(robot.key_pose.joint_names, joint_names, strict=True)),
                        links={"resolved_robot": "resolved_robot"},
                    )
                }
            ),
        ),
    )


def test_actions_observation_reads_current_actions() -> None:
    env = BuildContext(
        cfg=SimpleNamespace(),
        num_envs=1,
        seed=17,
        actions={"joint_position": _action()},
        commands={},
    )
    cfg = FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"})
    term = cfg.__call__(env)
    current = np.asarray([[1.0, 2.0, 3.0]], dtype=np.float32)
    # The batched context exposes the whole-batch queue; current() is the
    # queue row the action pointer selects.
    queue = torch.zeros((1, 2, 3), dtype=torch.float32)
    queue[:, 1] = torch.from_numpy(current)
    batch_state = SimpleNamespace(
        current=lambda: queue[:, 1],
        action_queue=queue,
        action_ptr=torch.asarray([1], dtype=torch.int64),
    )
    ctx = SimpleNamespace(actions={"joint_position": batch_state})
    out = term.dispatch(ctx, **term.kwargs)
    assert out.shape == (1, 3)
    np.testing.assert_array_equal(out.numpy(), current)


def test_robot_observation_cfg_uses_sim_query_layout_and_robot_key_pose() -> None:
    env = _env()
    relative_position_cfg = make_dof_pos_rel_obs_cfg(env.cfg.scene.objs.robot)
    velocity_cfg = FuncObservationCfg(
        func=body_joint_vel_obs, params={"dof_vel": BodyJointVelocityQuery(selection=BodySelector("robot"))}
    )
    observations = make_wbt_observations_cfg(env.cfg.scene.objs.robot, ("resolved_robot",))
    linear_cfg = observations["value"].terms["base_lin_vel"]
    angular_cfg = observations["value"].terms["base_ang_vel"]

    relative_position = relative_position_cfg.__call__(env)
    velocity = velocity_cfg.__call__(env)
    linear = linear_cfg.__call__(env)
    angular = angular_cfg.__call__(env)

    joint_pos = torch.tensor([[0.75, 1.5, 2.25]])
    reference = relative_position.kwargs["defaults"].resolve(env.model, context="test")
    relative = relative_position.dispatch(None, defaults=reference, joint_pos=joint_pos)
    torch.testing.assert_close(relative, torch.tensor([[0.25, 0.5, 0.75]]))
    torch.testing.assert_close(velocity.dispatch(None, joint_pos), joint_pos)
    quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    for term in (linear, angular):
        torch.testing.assert_close(term.dispatch(None, quat, joint_pos), joint_pos)
    np.testing.assert_array_equal(reference, np.asarray([0.5, 1.0, 1.5], dtype=np.float32))


def test_robot_relative_position_uses_named_key_pose_not_initial_pose() -> None:
    env = _env()
    robot = env.cfg.scene.objs.robot
    robot.key_pose.joint_names = ["c", "a", "b"]
    robot.key_pose.poses["reference"] = [3.0, 1.0, 2.0]
    term = make_dof_pos_rel_obs_cfg(robot, reference_key_pose="reference")(env)

    reference = term.kwargs["defaults"].resolve(env.model, context="test")
    assert term.kwargs["joint_pos"].selection.names == ("c", "a", "b")
    torch.testing.assert_close(reference, torch.tensor([3.0, 1.0, 2.0]))
    torch.testing.assert_close(
        term.dispatch(None, defaults=reference, joint_pos=torch.tensor([[3.5, 1.5, 2.5]])),
        torch.full((1, 3), 0.5),
    )


def test_dof_limit_reward_aligns_model_limits_with_reordered_joint_positions() -> None:
    env = _env()
    env.cfg.scene.objs.robot.key_pose.joint_names = ["c", "a", "b"]
    joints = JointSelector(names=("c", "a", "b"))
    cfg = FuncRewardCfg(
        func=dof_limit_reward,
        params={
            "soft_limit": 0.5,
            "cap": 2.0,
            "position_limits": joints.position_limits,
            "robot_dof_pos": joints.position,
        },
        weight=-1.0,
    )
    term = cfg(env)
    cap = term.kwargs["cap"]
    limits_input = term.kwargs["position_limits"]
    position_query = term.kwargs["robot_dof_pos"]
    assert position_query.selection.names == ("c", "a", "b")
    inputs = {
        limits_input: torch.tensor([[-3.0, 5.0], [-1.0, 1.0], [-2.0, 4.0]]),
    }
    model = SimModel(entity_map=env.model.entity_map, query_values=inputs)
    inputs = {declaration: declaration.resolve(model, context="reward limits") for declaration in inputs}
    call = ManagerTermResolver({position_query: "position"}, sim_model_params=inputs).resolve_reward("limits", 0, term)

    # Limits have different widths/centres, so mixing model and query order
    # changes the penalty. Rows exercise no violation, a soft violation, and cap.
    positions = torch.tensor([[1.0, 0.0, 1.0], [3.5, 0.75, 3.0], [10.0, 10.0, 10.0]])
    result = call.invoke(None, sim_states={"position": positions})
    torch.testing.assert_close(result, torch.tensor([0.0, 1.25, cap]))


@pytest.mark.parametrize("noise", [0.0, 0.3])
def test_dof_reset_clamps_in_motion_joint_order_without_action_limits(noise: float) -> None:
    env = _env()
    env.cfg.scene.objs.robot.key_pose.joint_names = ["c", "a", "b"]
    cfg = make_wbt_events_cfg(env.cfg.scene.objs.robot)["body_dof_pos"]
    cfg.params["noise"] = noise
    term = cfg(env)
    limits_input = term.kwargs["position_limits"]
    positions = torch.empty(2, 3)
    velocities = torch.empty_like(positions)
    clip = SimpleNamespace(
        joint_pos=torch.tensor([[6.0, -2.0, 3.0], [-4.0, 2.0, -3.0]]),
        joint_vel=torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
    )
    ctx = SimpleNamespace(
        commands={"motion": SimpleNamespace(steps=torch.tensor([[1], [0], [0]]), clip=clip)},
        rand=RandomSource(),
    )
    model = SimModel(
        entity_map=env.model.entity_map,
        query_values={
            limits_input: torch.tensor([[-3.0, 5.0], [-1.0, 1.0], [-2.0, 4.0]]),
        },
    )
    limits = limits_input.resolve(model, context="reset limits")
    with torch.random.fork_rng():
        torch.manual_seed(41)
        expected = (clip.joint_pos[[1, 0]] + (2 * torch.rand(2, 3) - 1) * noise).clamp(
            min=torch.tensor([-3.0, -1.0, -2.0]), max=torch.tensor([5.0, 1.0, 4.0])
        )
        expected_state = torch.get_rng_state().clone()
        torch.manual_seed(41)
        term.dispatch(
            ctx,
            torch.tensor([0, 2]),
            writes={"position": positions, "velocity": velocities},
            noise=term.kwargs["noise"],
            position_limits=limits,
        )
        assert torch.equal(torch.get_rng_state(), expected_state)
    torch.testing.assert_close(positions, expected)
    torch.testing.assert_close(velocities, clip.joint_vel[[1, 0]])


@pytest.mark.parametrize(
    ("dispatch", "write_key", "clip_key"),
    [
        (reset_body_pos, "position", "root_body_pos_w"),
        (reset_body_lin_vel, "linear_velocity", "root_body_lin_vel_w"),
        (reset_body_rot_vel, "angular_velocity", "root_body_ang_vel_w"),
    ],
)
@pytest.mark.parametrize("scale", [0.0, 0.5])
def test_wbt_reset_gathers_motion_rows_and_draws_only_compact_noise(dispatch, write_key, clip_key, scale) -> None:
    clip_values = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    ctx = SimpleNamespace(
        commands={
            "motion": SimpleNamespace(
                steps=torch.tensor([[0], [3], [1], [2], [0]]),
                clip=SimpleNamespace(**{clip_key: clip_values}),
            )
        },
        rand=RandomSource(),
    )
    ids = torch.tensor([3, 1])
    output = torch.empty(2, 3)
    amplitude = torch.tensor([0.1, 0.2, 0.3]) * scale
    with torch.random.fork_rng():
        torch.manual_seed(41)
        expected = clip_values[[2, 3]] + (2 * torch.rand(2, 3) - 1) * amplitude
        expected_state = torch.get_rng_state().clone()
        torch.manual_seed(41)
        dispatch(ctx, ids, writes={write_key: output}, noise=amplitude)
        torch.testing.assert_close(output, expected)
        assert torch.equal(torch.get_rng_state(), expected_state)


def test_robot_dof_pos_rel_obs_cfg_requires_key_pose() -> None:
    with pytest.raises(ValueError, match="key pose 'unknown_pose'.*available poses: \\['default'\\]"):
        make_dof_pos_rel_obs_cfg(_env().cfg.scene.objs.robot, reference_key_pose="unknown_pose")


def test_robot_dof_pos_rel_obs_cfg_requires_robot_cfg() -> None:
    with pytest.raises(TypeError, match="RobotCfg"):
        make_dof_pos_rel_obs_cfg(None)


def test_robot_base_velocities_are_expressed_in_the_base_local_frame() -> None:
    half_sqrt_two = np.float32(np.sqrt(0.5))
    base_quat = torch.from_numpy(np.asarray([[0.0, 0.0, half_sqrt_two, half_sqrt_two]], dtype=np.float32))
    linear_velocity = torch.from_numpy(np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32))
    angular_velocity = torch.from_numpy(np.asarray([[0.0, 2.0, 0.0]], dtype=np.float32))
    env = _env()
    observations = make_wbt_observations_cfg(env.cfg.scene.objs.robot, ("resolved_robot",))
    linear = observations["value"].terms["base_lin_vel"](env)
    angular = observations["value"].terms["base_ang_vel"](env)

    # Query args name simulator reads; the resolver binds them to whole-batch arrays,
    # so a direct dispatch call substitutes them explicitly.
    linear_out = linear.dispatch(None, base_quat, linear_velocity, *linear.args[2:])
    angular_out = angular.dispatch(None, base_quat, angular_velocity, *angular.args[2:])

    np.testing.assert_allclose(linear_out.numpy()[0], [0.0, -1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(angular_out.numpy()[0], [2.0, 0.0, 0.0], atol=1e-6)


def test_robot_observation_dispatch_emits_raw_values_without_consuming_rng() -> None:
    dof_vel = torch.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    term = FuncObservationCfg(
        func=body_joint_vel_obs,
        params={"dof_vel": BodyJointVelocityQuery(selection=BodySelector("robot"))},
        scale=0.5,
        noise=UniformNoiseCfg(amplitude=0.25),
        clip=(-1.0, 1.0),
    )(_env())
    default_state = torch.get_rng_state().clone()

    # Shared observation postprocessing, not the numerical sensor dispatch,
    # owns noise, clipping, and scaling.
    out = term.dispatch(None, dof_vel)

    torch.testing.assert_close(out, dof_vel)
    assert torch.equal(default_state, torch.get_rng_state())
