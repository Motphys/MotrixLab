# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_env_core.config import SimCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.sim import read, write
from motrix_env_core.sim.registry import create_sim_backend

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA"),
]


def test_warp_override_readbacks_match_cpu_for_selected_worlds(tmp_path):
    pytest.importorskip("motrix_env_motrixsim")
    pytest.importorskip("motrix_env_motrixsim_warp")
    path = tmp_path / "joint.xml"
    path.write_text("""
        <mujoco><worldbody><body name="arm">
          <joint name="ball" type="ball" armature=".1" damping=".2" frictionloss=".3"/>
          <geom type="box" size=".1 .2 .3" mass="1"/>
          <body name="hinged"><joint name="hinge" type="hinge"/>
          <geom type="sphere" size=".1" mass="1"/></body></body>
        </worldbody><actuator><position name="motor" joint="hinge" kp="3" kv="1"/></actuator></mujoco>
    """)
    joints = ("ball", "hinge")
    actuators = ("motor",)
    writes = {
        "armature": write.JointArmatureWrite(joints),
        "damping": write.JointDampingWrite(joints),
        "friction": write.JointFrictionLossWrite(joints),
        "kp": write.ActuatorKpWrite(actuators),
        "kd": write.ActuatorDampingWrite(actuators),
    }
    reads = {
        "armature": read.JointArmatureQuery(joints=joints),
        "damping": read.JointDampingQuery(joints=joints),
        "friction": read.JointFrictionLossQuery(joints=joints),
        "kp": read.ActuatorKpQuery(actuators=actuators),
        "kd": read.ActuatorDampingQuery(actuators=actuators),
    }
    outputs = []
    for backend_name, device in (("motrixsim", "cpu"), ("motrixsim-warp", "cuda:0")):
        with torch.device(device):
            backend = create_sim_backend(backend_name)(SceneCfg(file=path), SimCfg(), 3)
        writer = backend.compile_writes(writes)
        reader = backend.compile_reads(reads)
        reader.execute()
        initial = {name: reader[name].clone() for name in reads}
        for i, key in enumerate(writes, 1):
            writer.buffer(key)[0].fill_(-1)
            writer.buffer(key)[1].fill_(float("nan"))
            writer.buffer(key)[2].fill_(i)
        ids = torch.tensor([2])
        writer.execute()
        reader.execute(ids)
        samples = {name: reader[name].cpu().clone() for name in reads}
        for i, key in enumerate(writes, 1):
            torch.testing.assert_close(reader[key][2], torch.full_like(reader[key][2], i))
            torch.testing.assert_close(reader[key][:2], initial[key][:2])
        outputs.append(samples)
        backend.compile_writes({}, reset=True).execute(ids)
        reader.execute(ids)
        for key in writes:
            torch.testing.assert_close(reader[key], initial[key])
    for name in reads:
        torch.testing.assert_close(outputs[0][name], outputs[1][name])


def test_warp_geometry_override_updates_only_valid_selected_rows(tmp_path):
    pytest.importorskip("motrix_env_motrixsim_warp")
    path = tmp_path / "box.xml"
    path.write_text("""
        <mujoco><worldbody><geom name="ball" type="sphere" size=".1" pos=".25 0 0"/>
        <body><freejoint/><geom name="box" type="box" size=".1 .1 .1" mass="1"/></body>
        </worldbody></mujoco>
    """)
    device = "cuda:0"
    with torch.device(device):
        backend = create_sim_backend("motrixsim-warp")(SceneCfg(file=path), SimCfg(gravity=(0, 0, 0)), 3)
    writer = backend.compile_writes({"size": write.GeomSizeWrite(("box",))})
    writer.buffer("size").copy_(torch.tensor([[[0.2, 0.1, 0.1]], [[0.2, 0.1, 0.1]], [[float("nan"), 0.1, 0.1]]]))
    writer.execute(torch.tensor([2, 0]))
    backend.step(1)
    reader = backend.compile_reads({"velocity": read.DofVelocityQuery()})
    reader.execute()
    assert reader["velocity"][0, 0].item() < 0
    torch.testing.assert_close(reader["velocity"][1:], torch.zeros_like(reader["velocity"][1:]))


def test_warp_gain_overrides_require_position_actuators(tmp_path):
    pytest.importorskip("motrix_env_motrixsim_warp")
    path = tmp_path / "motor.xml"
    path.write_text("""<mujoco><worldbody><body name="arm">
        <joint name="hinge"/><geom type="sphere" size=".1" mass="1"/>
        </body></worldbody><actuator><motor name="motor" joint="hinge"/>
        <general name="general" joint="hinge"/></actuator></mujoco>""")
    sim = SimCfg()
    with torch.device("cuda:0"):
        backend = create_sim_backend("motrixsim-warp")(SceneCfg(file=path), sim, 2)
    for actuator in ("motor", "general"):
        for declaration in (read.ActuatorKpQuery, read.ActuatorDampingQuery):
            with pytest.raises(ValueError, match=actuator):
                backend.compile_reads({"override": declaration(actuators=(actuator,))})
        for declaration in (write.ActuatorKpWrite, write.ActuatorDampingWrite):
            with pytest.raises(ValueError, match=actuator):
                backend.compile_writes({"override": declaration((actuator,))})


def test_warp_geom_size_distinguishes_invalid_geometry_from_backend_limit(tmp_path):
    pytest.importorskip("motrix_env_motrixsim_warp")
    path = tmp_path / "geoms.xml"
    path.write_text("""<mujoco><worldbody>
        <geom name="floor" type="plane" size="2 2 .1"/>
        <body name="load"><freejoint/><geom name="ellipsoid" type="ellipsoid" size=".1 .2 .3"/></body>
        </worldbody></mujoco>""")
    sim = SimCfg()
    with torch.device("cuda:0"):
        backend = create_sim_backend("motrixsim-warp")(SceneCfg(file=path), sim, 1)
    with pytest.raises(ValueError, match="resizable primitives"):
        backend.compile_writes({"size": write.GeomSizeWrite(("floor",))})
    with pytest.raises(NotImplementedError, match="ellipsoid"):
        backend.compile_writes({"size": write.GeomSizeWrite(("ellipsoid",))})
