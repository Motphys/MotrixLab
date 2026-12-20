# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Per-environment primitive dimensions and their physical effects."""

from pathlib import Path

import numpy as np
import pytest
import torch

from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.model import GeomSpecsQuery
from motrix_env_core.sim.read import GeomPairCollidingQuery
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.write import GeomSizeWrite
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration


@pytest.fixture
def backend(tmp_path: Path) -> MotrixSimBackend:
    scene_file = tmp_path / "scene.xml"
    scene_file.write_text("""<mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="0 0 0.1"/>
        <body name="object" pos="0 0 2"><freejoint/>
          <geom name="box" type="box" size="0.1 0.2 0.3" mass="1"/>
          <geom name="finger" type="capsule" size="0.02 0.1" pos="1 0 0"/>
        </body>
      </worldbody>
    </mujoco>""")
    return MotrixSimBackend(SceneCfg(file=scene_file), SimCfg(gravity=(0, 0, 0)), 3)


def test_size_scales_nominal_geometry_only_in_selected_environments(backend: MotrixSimBackend) -> None:
    names = ("finger", "box")
    query = GeomSpecsQuery(selection=GeomSelector(entity=None, names=names))
    metadata = query.resolve(backend.compile_model([query]), context="nominal dimensions")
    assert metadata["finger"].geom_type == "capsule"
    assert metadata["box"].geom_type == "box"
    nominal = torch.tensor([metadata[name].size for name in names])
    link = backend._model.get_link("object")
    mass = link.get_mass_override(backend._data).copy()
    inertia = link.get_inertia_override(backend._data).copy()
    program = backend.compile_writes({"size": GeomSizeWrite(selection=GeomSelector(entity=None, names=names))})
    assert program.buffer("size").shape == (3, 2, 3)
    scales = torch.tensor([[0.97, 0.85], [1.0, 1.0], [1.03, 1.15]])
    program.buffer("size").copy_(nominal * scales.unsqueeze(-1))
    program.execute(torch.tensor([2, 0]))

    for col, name in enumerate(names):
        geom = backend._model.get_geom(name)
        effective = geom.get_size_override(backend._data)
        np.testing.assert_allclose(
            effective,
            nominal[col, : effective.shape[-1]].numpy() * scales[:, col, None].numpy(),
        )
    box = backend._model.get_geom("box")
    bounds = box.get_local_aabb(backend._data)
    np.testing.assert_allclose(bounds[:, 1], nominal[1].numpy() * scales[:, 1, None].numpy())
    np.testing.assert_array_equal(link.get_mass_override(backend._data), mass)
    np.testing.assert_array_equal(link.get_inertia_override(backend._data), inertia)
    # Model queries continue to describe defaults, not the last randomized row.
    after = backend.compile_model([query])
    assert query.resolve(after, context="unchanged nominal dimensions") == metadata

    # Reset only selected rows; unselected randomized dimensions survive.
    reset = backend.compile_writes(
        {"size": GeomSizeWrite(selection=GeomSelector(entity=None, names=names))}, reset=True
    )
    reset.buffer("size").copy_(nominal.expand(3, -1, -1))
    reset.execute(torch.tensor([0]))
    expected = nominal[1].expand(3, -1).clone()
    expected[2] *= 1.15
    np.testing.assert_allclose(box.get_size_override(backend._data), expected)


def test_effective_size_snapshot_tracks_selected_writes_and_resets(backend: MotrixSimBackend) -> None:
    box = GeomSelector(entity=None, names="box")
    pair = GeomSelector(entity=None, names=("finger", "box"), preserve_order=True)
    reads = backend.compile_reads(
        {"box": box.size, "pair": pair.size, "one": GeomSelector(entity=None, names=("box",)).size}
    )
    nominal = pair.default_size.resolve(backend.compile_model([pair.default_size]), context="size")
    reads.execute()
    expected = nominal.expand(3, -1, -1).clone()
    torch.testing.assert_close(reads["pair"], expected)
    writes = backend.compile_writes({"size": pair.write.size})
    writes.buffer("size").copy_(nominal * 1.5)
    writes.execute(torch.tensor([2, 0]))
    torch.testing.assert_close(reads["pair"], expected)
    reads.execute(torch.tensor([2]))
    expected[2] *= 1.5
    torch.testing.assert_close(reads["pair"], expected)
    backend.compile_writes({}, reset=True, reset_overrides=False).execute(torch.tensor([0]))
    backend.compile_writes({}, reset=True).execute(torch.tensor([2]))
    reads.execute()
    expected[0] *= 1.5
    expected[2] = nominal
    torch.testing.assert_close(reads["pair"], expected)
    torch.testing.assert_close(reads["box"], expected[:, 1])
    torch.testing.assert_close(reads["one"], expected[:, 1:])


def test_size_changes_collision_detection(tmp_path: Path) -> None:
    scene_file = tmp_path / "collision.xml"
    scene_file.write_text("""<mujoco><worldbody>
      <geom name="obstacle" type="sphere" size="0.1" pos="0.25 0 0"/>
      <body name="object"><freejoint/>
        <geom name="box" type="box" size="0.1 0.1 0.1" mass="1"/>
      </body>
    </worldbody></mujoco>""")
    backend = MotrixSimBackend(SceneCfg(file=scene_file), SimCfg(gravity=(0, 0, 0)), 2)
    program = backend.compile_writes({"size": GeomSizeWrite(selection=GeomSelector(entity=None, names=("box",)))})
    program.buffer("size").copy_(torch.tensor([[[0.1, 0.1, 0.1]], [[0.2, 0.1, 0.1]]]))
    program.execute()
    backend.step(1)
    reads = backend.compile_reads(
        {"collision": GeomPairCollidingQuery(selection=GeomPairSelector((("box", "obstacle"),)))}
    )
    reads.execute()
    torch.testing.assert_close(reads["collision"], torch.tensor([[0.0], [1.0]]))


@pytest.mark.parametrize("names", [(), ("box", "box"), ("missing",), ("floor",)])
def test_size_reads_and_writes_reject_invalid_targets(backend: MotrixSimBackend, names: tuple[str, ...]) -> None:
    with pytest.raises((ValueError, KeyError)):
        backend.compile_writes({"size": GeomSizeWrite(selection=GeomSelector(entity=None, names=names))})
    with pytest.raises((ValueError, KeyError)):
        backend.compile_reads({"size": GeomSelector(entity=None, names=names).size})
