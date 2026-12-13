# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Physical contacts follow combined geometry size and local pose overrides."""

from pathlib import Path

import pytest
import torch

from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.read import GeomPairCollidingQuery
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.write import GeomSizeWrite
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration


def test_combined_pose_size_updates_collision_and_rejects_overlap(tmp_path: Path) -> None:
    path = tmp_path / "contacts.xml"
    path.write_text("""<mujoco><worldbody>
      <geom name="probe" type="sphere" size="0.1" pos="1 0 0"/>
      <body name="object"><freejoint/><geom name="moving" type="sphere" size="0.1" mass="1"/></body>
    </worldbody></mujoco>""")
    backend = MotrixSimBackend(SceneCfg(file=path), SimCfg(gravity=(0, 0, 0)), 2)
    backend.compile_writes({}, reset=True).execute()
    selection = GeomSelector(entity=None, names="moving")
    reads = backend.compile_reads(
        {"contact": GeomPairCollidingQuery(selection=GeomPairSelector(pairs=(("moving", "probe"),)))}
    )
    backend.step(1)
    reads.execute()
    assert not reads["contact"].any()
    program = backend.compile_writes({"pose": selection.write.pose, "size": GeomSizeWrite(selection=selection)})
    program.buffer("pose").copy_(torch.tensor([0.7, 0, 0, 0, 0, 0, 1.0]))
    program.buffer("size").copy_(torch.tensor([0.25, 0, 0]))
    program.execute(torch.tensor([1]))
    backend.step(1)
    reads.execute()
    assert not reads["contact"][0].any()
    assert reads["contact"][1].any()
    with pytest.raises(ValueError):
        backend.compile_writes({"first": selection.write.pose, "second": selection.write.pose})
