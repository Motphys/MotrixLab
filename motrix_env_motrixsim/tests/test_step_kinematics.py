# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Successful backend steps expose endpoint link kinematics alongside DoF state."""

from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from motrix_env_core.config import SimCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("substeps", [1, 4])
@pytest.mark.parametrize("result_layout", ["none", "contiguous", "strided"])
def test_step_link_kinematics_match_current_dof(
    tmp_path: Path,
    substeps: int,
    result_layout: Literal["none", "contiguous", "strided"],
) -> None:
    scene_file = tmp_path / "pendulum.xml"
    scene_file.write_text("""<mujoco><worldbody>
      <body name="arm">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <inertial pos="1 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
        <body name="tip" pos="1 0 0"/>
      </body>
    </worldbody></mujoco>""")
    backend = MotrixSimBackend(SceneCfg(file=scene_file), SimCfg(dt=0.01), 2)
    model, data = backend._model, backend._data
    data.reset(
        model,
        dof_pos=np.array([[0.2], [-0.3]], dtype=np.float32),
        dof_vel=np.array([[0.7], [-0.5]], dtype=np.float32),
        forward_kinematic=True,
    )
    initial_dof = data.dof_pos.copy()
    initial_poses = model.get_link_poses(data).copy()
    storage = torch.full((4,), -1, dtype=torch.int32)
    status = None if result_layout == "none" else storage[:2] if result_layout == "contiguous" else storage[::2]

    backend.step(substeps, status)

    if status is not None:
        assert status.tolist() == [0, 0]
    if result_layout == "strided":
        assert storage[1::2].tolist() == [-1, -1]
    assert not np.allclose(data.dof_pos, initial_dof)
    poses = model.get_link_poses(data).copy()
    velocities = model.get_link_velocities(data).copy()
    assert not np.allclose(poses, initial_poses)
    # Refresh from the integrated DoF state as an independent endpoint oracle.
    # This is test-only: production stepping must not run a second full FK pass.
    model.forward_kinematic(data)
    np.testing.assert_allclose(poses, model.get_link_poses(data), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(velocities, model.get_link_velocities(data), rtol=1e-5, atol=1e-6)
