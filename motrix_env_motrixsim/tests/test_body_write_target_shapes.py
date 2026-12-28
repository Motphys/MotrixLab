# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Native body writes omit the target axis only for scalar selections."""

import motrixsim as mtx
import numpy as np
import pytest
import torch

from motrix_env_core.sim import write
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_motrixsim.write_compiler import MotrixSimWriteCompiler

pytestmark = pytest.mark.integration


@pytest.fixture
def compiler() -> MotrixSimWriteCompiler:
    model = mtx.load_mjcf_str("""<mujoco><worldbody>
      <body name="first" pos="0 0 2"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
      </body>
      <body name="second" pos="2 0 2"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
      </body>
      <body name="marker" mocap="true" pos="0 0 3">
        <geom type="sphere" size="0.1"/>
      </body>
      <body name="other_marker" mocap="true" pos="2 0 3">
        <geom type="sphere" size="0.1"/>
      </body>
    </worldbody></mujoco>""")
    data = mtx.SceneData(model, batch=[3])
    routing = SceneEntityMap(
        entities={"robot": EntityNames(), "target": EntityNames()},
        root_links={"robot": "first", "target": "marker"},
    )
    return MotrixSimWriteCompiler(model, data, routing)


@pytest.mark.parametrize(
    "write_type,getter,width,kinematic,additive",
    [
        (write.BodyPositionWrite, "get_position", 3, False, False),
        (write.BodyRotationWrite, "get_rotation", 4, False, False),
        (write.BodyLinearVelocityWrite, "get_linear_velocity", 3, False, False),
        (write.BodyAngularVelocityWrite, "get_angular_velocity", 3, False, False),
        (write.AddBodyLinearVelocityWrite, "get_linear_velocity", 3, False, True),
        (write.KinematicBodyPositionWrite, "get_position", 3, True, False),
        (write.KinematicBodyRotationWrite, "get_rotation", 4, True, False),
    ],
)
@pytest.mark.parametrize("selection_kind", ["entity", "string", "singleton", "collection"])
def test_body_write_shapes_order_and_partial_native_execution(
    compiler: MotrixSimWriteCompiler,
    write_type: type[write.BodyWrite],
    getter: str,
    width: int,
    kinematic: bool,
    additive: bool,
    selection_kind: str,
) -> None:
    first, second = ("marker", "other_marker") if kinematic else ("first", "second")
    if selection_kind == "entity":
        selection = BodySelector("target" if kinematic else "robot")
        names = (first,)
    elif selection_kind == "string":
        selection = BodySelector(entity=None, names=first)
        names = (first,)
    else:
        names = (first,) if selection_kind == "singleton" else (second, first)
        selection = BodySelector(entity=None, names=names)
    scalar = selection_kind in ("entity", "string")
    program = compiler.compile({"value": write_type(selection=selection)})
    buffer = program.buffer("value")
    assert buffer.shape == ((3, width) if scalar else (3, len(names), width))
    values = torch.arange(1, buffer.numel() + 1, dtype=torch.float32).reshape(buffer.shape) / 10
    if width == 4:
        values /= values.norm(dim=-1, keepdim=True)
    buffer.copy_(values)

    def read_targets() -> np.ndarray:
        values = []
        for name in names:
            link = compiler._model.get_link(name)
            if getter == "get_position":
                value = link.get_position(compiler._data)
            elif getter == "get_rotation":
                value = link.get_rotation(compiler._data)
            else:
                # Velocity setters update DOFs without refreshing derived link velocities.
                base = compiler._model.get_body(name).floatingbase
                indices = base.dof_vel_indices[:3] if getter == "get_linear_velocity" else base.dof_vel_indices[3:]
                value = compiler._data.dof_vel[:, indices]
            values.append(value.copy())
        return np.stack(values, axis=1)

    before = read_targets()
    expected = before.copy()
    payload = values[:, None].numpy() if scalar else values.numpy()
    for _ in range(2):
        program.execute(torch.tensor([2, 0]))
        if additive:
            expected[[0, 2]] += payload[[0, 2]]
        else:
            expected[[0, 2]] = payload[[0, 2]]
        np.testing.assert_allclose(read_targets(), expected, atol=1e-6)
        torch.testing.assert_close(buffer, values)


def test_scalar_and_tuple_body_writes_still_conflict(compiler: MotrixSimWriteCompiler) -> None:
    with pytest.raises(ValueError, match="conflict on DOF velocity index"):
        compiler.compile(
            {
                "set": write.BodyLinearVelocityWrite(BodySelector("robot")),
                "add": write.AddBodyLinearVelocityWrite(BodySelector(entity=None, names=("first",))),
            }
        )
