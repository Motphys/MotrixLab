# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Physical input contracts shared by the CPU and Warp backends."""

from pathlib import Path

import pytest
import torch

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim import model, read, write
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.registry import get_sim_backend_type
from motrix_env_core.sim.selection.link import LinkSelector

pytestmark = pytest.mark.integration

_DT = 0.01


@pytest.fixture(params=["motrixsim", "motrixsim-warp"])
def backend(tmp_path: Path, request: pytest.FixtureRequest) -> SimBackend:
    warp = request.param == "motrixsim-warp"
    if warp and not torch.cuda.is_available():
        pytest.skip("requires NVIDIA CUDA")
    pytest.importorskip("motrix_env_motrixsim_warp.register" if warp else "motrix_env_motrixsim.register")
    path = tmp_path / "load.xml"
    path.write_text("""<mujoco><worldbody><body name="load"><freejoint/>
        <inertial pos="1 0 0" mass="1" diaginertia=".1 .1 .1"/>
        <geom type="sphere" size=".1"/></body></worldbody></mujoco>""")
    with torch.device("cuda:0" if warp else "cpu"):
        return get_sim_backend_type(request.param)(SceneCfg(file=path), SimCfg(dt=_DT, gravity=(0, 0, -5)), 3)


def test_gravity_reads_follow_selected_overrides_and_reset(backend: SimBackend) -> None:
    nominal = model.GravityQuery()
    reads = backend.compile_reads({"g": read.GravityQuery(), "v": read.DofVelocityQuery()})
    reads.execute()
    defaults = reads["g"].clone()
    ids = torch.tensor([2, 0], device=backend.device)
    writer = backend.compile_writes({"g": write.GravityWrite()}, reset=True)
    writer.buffer("g").copy_(defaults.new_tensor([[0, 0, -1], [0, 0, -2], [0, 0, -3]]))
    writer.execute(ids)
    backend.step(1)
    reads.execute(ids[:1])
    torch.testing.assert_close(reads["g"][:2], defaults[:2])
    reads.execute()
    torch.testing.assert_close(reads["g"][ids], writer.buffer("g")[ids])
    torch.testing.assert_close(reads["g"][1], defaults[1])
    torch.testing.assert_close(reads["v"][:, :3], reads["g"] * _DT)
    torch.testing.assert_close(backend.compile_model([nominal]).query_values[nominal], defaults[0])

    invalid = backend.compile_writes({"g": write.GravityWrite()})
    invalid.buffer("g")[:, 0] = float("inf")
    invalid.execute()
    backend.compile_writes({}, reset=True, reset_overrides=False).execute(ids)
    reads.execute()
    torch.testing.assert_close(reads["g"][ids], writer.buffer("g")[ids])
    backend.compile_writes({}, reset=True).execute(ids)
    reads.execute()
    torch.testing.assert_close(reads["g"], defaults)


def test_wrench_persists_about_effective_com_until_selected_reset(backend: SimBackend) -> None:
    load = LinkSelector(entity=None, names="load")
    reset = backend.compile_writes({}, reset=True, reset_overrides=False)
    writes = backend.compile_writes({"load": load.write.external_wrench})
    reads = backend.compile_reads({"v": read.DofVelocityQuery()})
    ids = torch.tensor([2, 0], device=backend.device)
    wrench = writes.buffer("load")
    wrench.zero_()
    wrench[:, 1] = 2
    writes.execute(ids)
    # Apply a nonfinite replacement before stepping. The whole row must be ignored.
    wrench[:, 1] = 0
    wrench[:, 0] = float("nan")
    writes.execute(ids)
    backend.step(2)
    reads.execute()
    velocity = reads["v"]
    torch.testing.assert_close(velocity[:, 1], velocity.new_tensor([4 * _DT, 0, 4 * _DT]))
    # A force through the offset COM must not induce angular velocity.
    torch.testing.assert_close(velocity[:, 3:], torch.zeros_like(velocity[:, 3:]))
    reset.execute(ids[:1])
    backend.step(1)
    reads.execute()
    torch.testing.assert_close(velocity[:, 1], velocity.new_tensor([6 * _DT, 0, 0]))
    wrench.zero_()
    wrench[:, 5] = 1
    writes.execute(ids)
    backend.step(1)
    reads.execute()
    torch.testing.assert_close(velocity[:, 5], velocity.new_tensor([10 * _DT, 0, 10 * _DT]))
    wrench.zero_()
    writes.execute()
    backend.step(1)
    reads.execute()
    torch.testing.assert_close(velocity[:, 5], velocity.new_tensor([10 * _DT, 0, 10 * _DT]))
