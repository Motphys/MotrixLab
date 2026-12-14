# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Local geometry overrides preserve nominal poses and selected-row semantics."""

from pathlib import Path

import numpy as np
import pytest
import torch

from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.model import GeomSpecsQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.write import GeomPoseWrite
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration


@pytest.fixture
def backend(tmp_path: Path) -> MotrixSimBackend:
    scene_file = tmp_path / "scene.xml"
    scene_file.write_text("""<mujoco><worldbody>
      <body name="object" pos="1 2 3" quat="0.70710678 0 0 0.70710678"><freejoint/>
        <geom name="box" type="box" size="0.1 0.2 0.3" pos="0.2 0.3 0.4" mass="1"/>
        <geom name="finger" type="capsule" size="0.02 0.1" pos="1 0 0"/>
      </body>
      <geom name="world" type="sphere" size="0.1" pos="5 0 0"/>
    </worldbody></mujoco>""")
    backend = MotrixSimBackend(SceneCfg(file=scene_file), SimCfg(gravity=(0, 0, 0)), 3)
    backend.compile_writes({}, reset=True).execute()
    return backend


@pytest.mark.parametrize("names", ["box", ("box",), ("finger", "box")])
def test_pose_layout_local_frame_selected_rows_and_nominal_invariants(
    backend: MotrixSimBackend, names: str | tuple[str, ...]
) -> None:
    selection = GeomSelector(entity=None, names=names)
    targets = (names,) if isinstance(names, str) else names
    query = GeomSpecsQuery(selection=selection)
    nominal = query.resolve(backend.compile_model([query]), context="nominal poses")
    link = backend._model.get_link("object")
    mass = link.get_mass_override(backend._data).copy()
    inertia = link.get_inertia_override(backend._data).copy()
    com = link.get_center_of_mass_override(backend._data).copy()
    before = {name: backend._model.get_geom(name).get_pose(backend._data).copy() for name in targets}
    sizes = {name: backend._model.get_geom(name).get_size_override(backend._data).copy() for name in targets}
    program = backend.compile_writes({"pose": selection.write.pose})
    expected_shape = (3, 7) if isinstance(names, str) else (3, len(targets), 7)
    assert program.buffer("pose").shape == expected_shape
    # Deliberately non-unit x rotation: native normalization and parent z rotation
    # distinguish xyzw from wxyz and local poses from world poses.
    program.buffer("pose")[...] = torch.tensor([0.6, 0.7, 0.8, 2**0.5, 0, 0, 2**0.5])
    if not isinstance(names, str):
        program.buffer("pose")[:, :, 2] += torch.arange(len(targets))
    program.execute(torch.tensor([2, 0]))
    reads = backend.compile_reads({"position": selection.position, "quaternion": selection.quaternion})
    reads.execute()
    expected = torch.tensor([0.3, 2.6, 3.8, 0.5, 0.5, 0.5, 0.5])
    for column, name in enumerate(targets):
        target_pose = expected.clone()
        target_pose[2] += column
        actual = torch.cat((reads["position"], reads["quaternion"]), dim=-1)
        if not isinstance(names, str):
            actual = actual[:, column]
        torch.testing.assert_close(actual[[0, 2]], target_pose.expand(2, -1))
        np.testing.assert_allclose(actual[1], before[name][1], atol=1e-6)
        np.testing.assert_array_equal(backend._model.get_geom(name).get_size_override(backend._data), sizes[name])
    np.testing.assert_array_equal(link.get_mass_override(backend._data), mass)
    np.testing.assert_array_equal(link.get_inertia_override(backend._data), inertia)
    np.testing.assert_array_equal(link.get_center_of_mass_override(backend._data), com)
    assert query.resolve(backend.compile_model([query]), context="unchanged nominal poses") == nominal

    # Physics stepping preserves overrides. A reset-only plan clears only its rows.
    backend.step(1)
    backend.compile_writes({}, reset=True).execute(torch.tensor([0]))
    reads.execute()
    for column, name in enumerate(targets):
        actual = torch.cat((reads["position"], reads["quaternion"]), dim=-1)
        if not isinstance(names, str):
            actual = actual[:, column]
        np.testing.assert_allclose(actual[0], before[name][0], atol=1e-6)
        target_pose = expected.clone()
        target_pose[2] += column
        torch.testing.assert_close(actual[2], target_pose)


def test_pose_reset_then_write_world_geom_and_invalid_rows(backend: MotrixSimBackend) -> None:
    selection = GeomSelector(entity=None, names="world")
    program = backend.compile_writes({"pose": GeomPoseWrite(selection=selection)}, reset=True)
    pose = torch.tensor([4.0, 5.0, 6.0, 0.0, 0.0, 0.6, 0.8])
    program.buffer("pose").copy_(pose.expand(3, -1))
    program.execute(torch.tensor([2, 0]))
    geom = backend._model.get_geom("world")
    np.testing.assert_allclose(geom.get_pose(backend._data)[[0, 2]], pose.expand(2, -1))
    np.testing.assert_allclose(geom.get_pose(backend._data)[1], [5, 0, 0, 0, 0, 0, 1])
    invalid = backend.compile_writes({"pose": selection.write.pose})
    invalid.buffer("pose").copy_(pose.expand(3, -1))
    invalid.buffer("pose")[0, 0] = torch.nan
    invalid.buffer("pose")[2, 3:] = 0
    invalid.execute(torch.tensor([2, 0]))
    np.testing.assert_allclose(geom.get_pose(backend._data)[[0, 2]], pose.expand(2, -1))


@pytest.mark.parametrize("names", [(), ("box", "box"), ("missing",)])
def test_pose_rejects_invalid_targets(backend: MotrixSimBackend, names: tuple[str, ...]) -> None:
    with pytest.raises((ValueError, KeyError)):
        backend.compile_writes({"pose": GeomPoseWrite(selection=GeomSelector(entity=None, names=names))})
