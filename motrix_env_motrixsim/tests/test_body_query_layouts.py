# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Native body queries preserve scalar/collection rank and articulated widths."""

from pathlib import Path

import motrixsim as mtx
import numpy as np
import pytest
import torch

from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import (
    BodyJointNamesQuery,
    BodyJointPositionLimitsQuery,
    InitialBasePositionQuery,
    InitialBaseQuaternionQuery,
    InitialBodyJointPositionQuery,
    KinematicTreeQuery,
)
from motrix_env_core.sim.read import BodyJointPositionQuery, BodyJointVelocityQuery
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_motrixsim.compiler import build_scene_model
from motrix_env_motrixsim.sim_data import compile_read_program
from motrix_env_motrixsim_common.model import MotrixSimModelCompiler


@pytest.fixture
def bodies(tmp_path: Path) -> tuple[SceneCfg, mtx.SceneModel]:
    source = tmp_path / "bodies.xml"
    source.write_text("""<mujoco><compiler angle="radian"/><worldbody>
      <body name="first" pos="1 2 3"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
        <body name="first_tip"><joint name="first_joint" type="ball"/>
          <geom type="sphere" size="0.1" mass="1"/></body></body>
      <body name="second" pos="4 5 6"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
        <body name="second_tip"><joint name="second_joint" type="ball"/>
          <geom type="sphere" size="0.1" mass="1"/></body></body>
      <body name="third"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
        <body name="third_tip"><joint name="third_joint" type="hinge" range="-1 2"/>
          <geom type="sphere" size="0.1" mass="1"/></body></body>
      <body name="fourth"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
        <body name="fourth_tip"><joint name="fourth_joint" type="hinge" range="-2 3"/>
          <geom type="sphere" size="0.1" mass="1"/></body></body>
      </worldbody></mujoco>""")
    scene = SceneCfg(file=source)
    return scene, build_scene_model(scene, SimCfg())


@pytest.mark.parametrize(
    ("query_type", "width"),
    [(InitialBasePositionQuery, 3), (InitialBaseQuaternionQuery, 4), (InitialBodyJointPositionQuery, 4)],
)
def test_model_body_scalar_singleton_and_ordered_collection(bodies, query_type, width: int) -> None:
    scene, native = bodies
    compiler = MotrixSimModelCompiler(
        native, SceneEntityMap(entities={"robot": EntityNames()}, root_links={"robot": "first"})
    )
    selectors = [
        BodySelector(),
        BodySelector(None, "first"),
        BodySelector(None, ("first",)),
        BodySelector(None, ("second", "first")),
    ]
    queries = [query_type(selection) for selection in selectors]
    result = compiler.compile(scene, queries)
    values = [query.resolve(result, context="test") for query in queries]
    assert [value.shape for value in values] == [(width,), (width,), (1, width), (2, width)]
    for value in values[1:3]:
        torch.testing.assert_close(value.reshape(width), values[0])
    torch.testing.assert_close(values[3][1], values[0])
    if query_type is InitialBasePositionQuery:
        torch.testing.assert_close(values[3][0], torch.tensor([4.0, 5.0, 6.0]))


def test_model_body_limits_stack_and_reject_ragged_coordinates(bodies) -> None:
    scene, native = bodies
    compiler = MotrixSimModelCompiler(
        native, SceneEntityMap(entities={"robot": EntityNames()}, root_links={"robot": "first"})
    )
    single = BodyJointPositionLimitsQuery(BodySelector(None, "third"))
    collection = BodyJointPositionLimitsQuery(BodySelector(None, ("fourth", "third")))
    result = compiler.compile(scene, [single, collection])
    assert result.query_values[collection].shape == (2, 1, 2)
    torch.testing.assert_close(result.query_values[collection][1], result.query_values[single])
    for query_type in (BodyJointPositionLimitsQuery, InitialBodyJointPositionQuery):
        with pytest.raises(ValueError, match="equal DOF counts.*first.*4.*third.*1"):
            compiler.compile(scene, [query_type(BodySelector(None, ("first", "third")))])


@pytest.mark.parametrize("query_type", [BodyJointNamesQuery, KinematicTreeQuery])
def test_structural_body_queries_reject_even_singleton_collection(bodies, query_type) -> None:
    scene, native = bodies
    compiler = MotrixSimModelCompiler(
        native, SceneEntityMap(entities={"robot": EntityNames()}, root_links={"robot": "first"})
    )
    with pytest.raises(ValueError, match="single string"):
        compiler.compile(scene, [query_type(BodySelector(None, ("first",)))])


@pytest.mark.parametrize(
    ("query_type", "position", "width"), [(BodyJointPositionQuery, True, 4), (BodyJointVelocityQuery, False, 3)]
)
def test_native_body_reads_stack_alias_and_partial_refresh(bodies, query_type, position: bool, width: int) -> None:
    scene, native = bodies
    data = mtx.SceneData(native, batch=[3])
    dof_pos = np.tile(native.compute_init_dof_pos(), (3, 1))
    dof_vel = np.arange(3 * native.num_dof_vel, dtype=np.float32).reshape(3, -1)
    data.reset(native, dof_pos=dof_pos, dof_vel=dof_vel, forward_kinematic=True)
    selection = BodySelector(None, ("second", "first"))
    declarations = {
        "batch": query_type(selection=selection),
        "alias": query_type(selection=selection),
        "scalar": query_type(selection=BodySelector()),
        "explicit": query_type(selection=BodySelector(None, "first")),
        "singleton": query_type(selection=BodySelector(None, ("first",))),
    }
    program = compile_read_program(
        native,
        data,
        declarations,
        entity_map=SceneEntityMap(entities={"robot": EntityNames()}, root_links={"robot": "first"}),
    )
    program.execute()
    assert set(program.keys) == set(declarations)
    for key, declaration in declarations.items():
        assert program.query(key) is declaration
    assert program["batch"].shape == (3, 2, width)
    assert program["singleton"].shape == (3, 1, width)
    assert program["scalar"].shape == (3, width)
    assert program["batch"] is program["alias"]
    assert program["scalar"] is program["explicit"]
    stable = program["batch"]
    for column, name in enumerate(("second", "first")):
        body = native.get_body(name)
        indices = (
            body.get_dof_pos_indices(include_floatingbase=False)
            if position
            else body.get_dof_vel_indices(include_floatingbase=False)
        )
        expected = dof_pos[:, indices] if position else dof_vel[:, indices]
        torch.testing.assert_close(program["batch"][:, column], torch.from_numpy(expected))
    torch.testing.assert_close(program["singleton"][:, 0], program["scalar"])
    before = program["batch"].clone()
    if position:
        # Unit quaternions remain valid, while all bodies acquire a distinct pose.
        for name in ("first", "second"):
            indices = native.get_body(name).get_dof_pos_indices(include_floatingbase=False)
            dof_pos[:, indices] = [1, 0, 0, 0]
    else:
        dof_vel += 10
    data.reset(native, dof_pos=dof_pos, dof_vel=dof_vel, forward_kinematic=True)
    program.execute(torch.tensor([2], dtype=torch.int64))
    assert program["batch"] is stable
    torch.testing.assert_close(program["batch"][:2], before[:2])
    assert not torch.equal(program["batch"][2], before[2])
    for query in (query_type(selection=BodySelector(None, ("first", "third"))),):
        with pytest.raises(ValueError, match="equal DOF counts"):
            compile_read_program(
                native,
                data,
                {"ragged": query},
                entity_map=SceneEntityMap(entities={"robot": EntityNames()}, root_links={"robot": "first"}),
            )
