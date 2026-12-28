# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Scalar names remove only the target axis; singleton tuples retain it."""

from pathlib import Path

import pytest
import torch

from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim import read, write
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration


@pytest.fixture
def backend(tmp_path: Path) -> MotrixSimBackend:
    path = tmp_path / "scalar_io.xml"
    path.write_text("""<mujoco><worldbody>
      <body name="first" pos="1 2 3"><joint name="hinge"/>
        <geom name="g1" type="sphere" size="0.1" mass="2"/>
        <site name="imu"/>
        <body name="second" pos="0 0 0.3"><joint name="hinge2"/>
          <geom name="g2" type="sphere" size="0.2" mass="3"/>
        </body>
      </body></worldbody><sensor>
        <gyro name="gyro" site="imu"/>
        <jointpos name="angle" joint="hinge"/>
      </sensor></mujoco>""")
    return MotrixSimBackend(SceneCfg(file=path), SimCfg(gravity=(0, 0, 0)), 3)


@pytest.mark.parametrize(
    "query_type,selector,target,width",
    [
        (read.LinkPositionQuery, LinkSelector, "first", 3),
        (read.LinkQuaternionQuery, LinkSelector, "first", 4),
        (read.LinkLinearVelocityQuery, LinkSelector, "first", 3),
        (read.LinkAngularVelocityQuery, LinkSelector, "first", 3),
        (read.LinkNetContactForceQuery, LinkSelector, "first", 6),
        (read.GeomPositionQuery, GeomSelector, "g1", 3),
        (read.GeomQuaternionQuery, GeomSelector, "g1", 4),
        (read.GeomLinearVelocityQuery, GeomSelector, "g1", 3),
    ],
)
def test_live_scalar_and_singleton_ranks(backend, query_type, selector, target, width) -> None:
    program = backend.compile_reads(
        {
            "scalar": query_type(selection=selector(entity=None, names=target)),
            "batch": query_type(selection=selector(entity=None, names=(target,))),
        }
    )
    program.execute()
    assert program["scalar"].shape == (3, width)
    assert program["batch"].shape == (3, 1, width)
    torch.testing.assert_close(program["scalar"], program["batch"][:, 0])


@pytest.mark.parametrize(
    "query_type,write_type,selector,target,value",
    [
        (read.LinkMassQuery, write.LinkMassWrite, LinkSelector, "first", 4.0),
        (read.LinkCenterOfMassQuery, write.LinkComWrite, LinkSelector, "first", [0.01, 0.02, 0.03]),
        (read.GeomFrictionQuery, write.GeomFrictionWrite, GeomSelector, "g1", [0.4, 0.02, 0.003]),
        (read.GeomContactResponseQuery, write.GeomContactResponseWrite, GeomSelector, "g1", [0.04, 0.8]),
        (read.GeomContactImpedanceQuery, write.GeomContactImpedanceWrite, GeomSelector, "g1", [0.7, 0.9, 0.01, 0.4, 3]),
    ],
)
@pytest.mark.parametrize("scalar", [True, False])
def test_parameter_write_readback_and_partial_rows(
    backend, query_type, write_type, selector, target, value, scalar
) -> None:
    selection = selector(entity=None, names=target if scalar else (target,))
    opposite = selector(entity=None, names=(target,) if scalar else target)
    reads = backend.compile_reads({"value": query_type(selection=selection), "other": query_type(selection=opposite)})
    reads.execute()
    before = reads["value"].clone()
    program = backend.compile_writes({"value": write_type(selection=selection)})
    expected_shape = (3, *torch.tensor(value).shape) if scalar else (3, 1, *torch.tensor(value).shape)
    assert program.buffer("value").shape == reads["value"].shape == expected_shape
    expected = torch.tensor(value).expand(expected_shape)
    program.buffer("value").copy_(expected)
    program.execute(torch.tensor([2, 0]))
    reads.execute()
    torch.testing.assert_close(reads["value"][[2, 0]], expected[[2, 0]])
    torch.testing.assert_close(reads["value"][1], before[1])
    scalar_values = reads["value"] if scalar else reads["other"]
    tuple_values = reads["other"] if scalar else reads["value"]
    torch.testing.assert_close(scalar_values, tuple_values[:, 0])


@pytest.mark.parametrize("scalar", [True, False])
def test_principal_buffers_and_partial_inertia_readback(backend: MotrixSimBackend, scalar: bool) -> None:
    selection = LinkSelector(entity=None, names="first" if scalar else ("first",))
    reads = backend.compile_reads({"inertia": read.LinkInertiaQuery(selection=selection)})
    reads.execute()
    expected = reads["inertia"].clone()
    program = backend.compile_writes(
        {
            "moments": write.LinkPrincipalMomentsWrite(selection=selection),
            "axes": write.LinkPrincipalAxesWrite(selection=selection),
        }
    )
    shape = (3,) if scalar else (3, 1)
    assert program.buffer("moments").shape == (*shape, 3)
    assert program.buffer("axes").shape == (*shape, 4)
    assert expected.shape == (*shape, 6)
    program.buffer("moments").copy_(torch.tensor([0.2, 0.3, 0.4]))
    program.buffer("axes").copy_(torch.tensor([0.0, 0.0, 1.0, 1.0]))
    program.execute(torch.tensor([2, 0]))
    expected[[2, 0]] = torch.tensor([0.3, 0.2, 0.4, 0, 0, 0])
    reads.execute()
    torch.testing.assert_close(reads["inertia"], expected)

    # Each valid field still takes effect when the other field is rejected.
    program.buffer("moments")[0] = torch.tensor([0.1, 0.2, 0.5])
    program.buffer("axes")[0] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    program.buffer("moments")[2] *= 2
    program.buffer("axes")[2].zero_()
    program.execute(torch.tensor([2, 0]))
    expected[0] = torch.tensor([0.2, 0.3, 0.4, 0, 0, 0])
    expected[2] *= 2
    reads.execute()
    torch.testing.assert_close(reads["inertia"], expected)


@pytest.mark.parametrize("scalar", [True, False])
def test_geom_size_buffer_and_native_readback(backend: MotrixSimBackend, scalar: bool) -> None:
    selection = GeomSelector(entity=None, names="g1" if scalar else ("g1",))
    program = backend.compile_writes({"size": write.GeomSizeWrite(selection=selection)})
    assert program.buffer("size").shape == ((3, 3) if scalar else (3, 1, 3))
    program.buffer("size").copy_(torch.tensor([0.25, 0, 0]))
    program.execute(torch.tensor([2, 0]))
    actual = torch.from_numpy(backend._model.get_geom("g1").get_size_override(backend._data))
    torch.testing.assert_close(actual[:, 0], torch.tensor([0.25, 0.1, 0.25]))


def test_sensor_values_preserve_intrinsic_channel_axis(backend: MotrixSimBackend) -> None:
    program = backend.compile_reads(
        {
            "scalar": read.SensorValuesQuery(selection=SensorSelector(names="gyro")),
            "singleton": read.SensorValuesQuery(selection=SensorSelector(names=("gyro",))),
            "channels": read.SensorValuesQuery(selection=SensorSelector(names=("gyro", "angle"))),
            "one_channel": read.SensorValuesQuery(selection=SensorSelector(names="angle")),
        }
    )
    program.execute()
    assert program["scalar"].shape == program["singleton"].shape == (3, 3)
    assert program["channels"].shape == (3, 4)
    assert program["one_channel"].shape == (3, 1)
    torch.testing.assert_close(program["scalar"], program["singleton"])
    torch.testing.assert_close(program["channels"][:, :3], program["scalar"])
    torch.testing.assert_close(program["channels"][:, 3:], program["one_channel"])
