# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compiler SPI: native initial facts are lazy and preserve coordinate semantics."""

from pathlib import Path
from unittest.mock import patch

import motrixsim as mtx
import numpy as np
import pytest
import torch

from motrix_env_core.config.scene.base import BodyCfg, KeyPoseCfg, RobotCfg, SceneCfg, SceneObjsCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.model import (
    ActuatorJointPositionQuery,
    InitialBasePositionQuery,
    InitialBaseQuaternionQuery,
    InitialBodyJointPositionQuery,
    InitialDofPositionQuery,
    InitialJointPositionQuery,
    InitialLinkQuaternionQuery,
    JointPositionLimitsQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler, build_scene_model
from motrix_env_motrixsim_common.model import MotrixSimModelCompiler, build_scene_entity_map


@pytest.fixture
def articulated_scene(tmp_path: Path) -> tuple[SceneCfg, mtx.SceneModel]:
    source = tmp_path / "articulated.xml"
    source.write_text("""<mujoco><compiler angle="radian"/><worldbody>
      <body name="base" pos="1 2 3"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
        <body name="slider"><joint name="slide" type="slide" ref="0.25" range="-1 2"/>
          <geom type="sphere" size="0.1" mass="1"/>
          <body name="tip"><joint name="ball" type="ball"/>
            <geom type="sphere" size="0.1" mass="1"/>
          </body>
        </body>
      </body></worldbody></mujoco>""")
    scene = SceneCfg(objs=SceneObjsCfg(robot=BodyCfg(model=MjcfFileCfg(file=source), base_link_name="base")))
    return scene, build_scene_model(scene, SimCfg())


def test_empty_compile_does_not_create_native_state_or_initial_coordinates(articulated_scene) -> None:
    scene, native = articulated_scene
    compiler = MotrixSimModelCompiler(native, build_scene_entity_map(native, scene, {"robot": {}}))
    # Both are public native resource boundaries: even an empty declaration list
    # must not allocate batch state or compute coordinates/FK on the caller's behalf.
    with (
        patch.object(mtx, "SceneData", side_effect=AssertionError("unexpected state allocation")),
        patch.object(mtx.SceneModel, "compute_init_dof_pos", side_effect=AssertionError("unexpected init")),
        patch.object(mtx, "forward_kinematic", side_effect=AssertionError("unexpected FK")),
    ):
        result = compiler.compile(scene, [])
    assert result.query_values == {}
    assert result.entity_map is compiler.entity_map


def test_initial_base_and_link_queries_share_one_native_fk_snapshot(articulated_scene) -> None:
    scene, native = articulated_scene
    compiler = MotrixSimModelCompiler(native, build_scene_entity_map(native, scene, {"robot": {}}))
    position = InitialBasePositionQuery(BodySelector("robot"))
    rotation = InitialBaseQuaternionQuery(BodySelector("robot"))
    links = InitialLinkQuaternionQuery(LinkSelector("robot", names=("tip", "base")))
    reset = mtx.SceneData.reset
    fk_requests: list[bool] = []

    def record_reset(
        self: mtx.SceneData,
        model: mtx.SceneModel,
        dof_pos: np.ndarray,
        dof_vel: np.ndarray,
        forward_kinematic: bool = False,
        reset_overrides: bool = True,
    ) -> None:
        fk_requests.append(forward_kinematic)
        reset(self, model, dof_pos, dof_vel, forward_kinematic, reset_overrides)

    with patch.object(mtx.SceneData, "reset", record_reset):
        result = compiler.compile(scene, [position, rotation, links])
    assert fk_requests == [True]
    np.testing.assert_allclose(position.resolve(result, context="base"), [1, 2, 3])
    np.testing.assert_allclose(links.resolve(result, context="links")[1], rotation.resolve(result, context="base"))
    torch.testing.assert_close(torch.linalg.vector_norm(links.resolve(result, context="links"), dim=-1), torch.ones(2))


def test_native_body_coordinates_retain_ball_quaternion_and_scalar_queries_ignore_it(articulated_scene) -> None:
    scene, native = articulated_scene
    compiler = MotrixSimModelCompiler(native, build_scene_entity_map(native, scene, {"robot": {}}))
    full = InitialDofPositionQuery()
    body = InitialBodyJointPositionQuery(BodySelector("robot"))
    scalar = InitialJointPositionQuery(JointSelector("robot", names=("slide",)))
    limits = JointPositionLimitsQuery(scalar.selection)
    result = compiler.compile(scene, [full, body, scalar, limits])
    expected = native.compute_init_dof_pos()
    indices = native.get_body("base").get_dof_pos_indices(include_floatingbase=False)
    np.testing.assert_array_equal(full.resolve(result, context="dof"), expected)
    coordinates = body.resolve(result, context="body")
    np.testing.assert_array_equal(coordinates, expected[indices])
    assert coordinates.shape == (5,)  # slider + full ball quaternion, no floating base
    torch.testing.assert_close(torch.linalg.vector_norm(coordinates[1:]), torch.tensor(1.0))
    torch.testing.assert_close(scalar.resolve(result, context="scalar"), torch.tensor([0.25]))
    limit_values = limits.resolve(result, context="limits")
    assert limit_values.shape == (1, 2)
    lo, hi = limit_values.unbind(-1)
    torch.testing.assert_close(lo, torch.tensor([-1.0]))
    torch.testing.assert_close(hi, torch.tensor([2.0]))


def test_configured_initial_pose_is_distinct_from_named_default(tmp_path: Path) -> None:
    source = tmp_path / "robot.xml"
    source.write_text("""<mujoco><worldbody><body name="base">
      <joint name="hinge"/><geom type="sphere" size="0.1" mass="1"/>
      </body></worldbody><actuator><position name="servo" joint="hinge" kp="1"/></actuator></mujoco>""")
    robot = RobotCfg(
        model=MjcfFileCfg(file=source),
        base_link_name="base",
        key_pose=KeyPoseCfg(joint_names=["hinge"], poses={"default": [0.2], "ready": [0.7]}),
        init_key_pose="ready",
    )
    scene = SceneCfg(objs=SceneObjsCfg(robot=robot))
    scene_compiler = MotrixSimSceneCompiler()
    native = scene_compiler.compile(scene, SimCfg())
    compiler = MotrixSimModelCompiler(
        native, build_scene_entity_map(native, scene, scene_compiler.entity_actuator_names)
    )
    initial = InitialJointPositionQuery(JointSelector("robot"))
    body = InitialBodyJointPositionQuery(BodySelector("robot"))
    default = ActuatorJointPositionQuery(ActuatorSelector("robot"))
    ready = ActuatorJointPositionQuery(ActuatorSelector("robot"), key_pose="ready")
    result = compiler.compile(scene, [initial, body, default, ready])
    torch.testing.assert_close(initial.resolve(result, context="initial"), torch.tensor([0.7]))
    torch.testing.assert_close(body.resolve(result, context="body"), torch.tensor([0.7]))
    torch.testing.assert_close(default.resolve(result, context="default"), torch.tensor([0.2]))
    torch.testing.assert_close(ready.resolve(result, context="ready"), torch.tensor([0.7]))
