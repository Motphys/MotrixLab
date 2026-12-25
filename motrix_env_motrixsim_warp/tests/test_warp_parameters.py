# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_env_core.config import SimCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.sim import read, write
from motrix_env_core.sim.registry import get_sim_backend_type
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA"),
]


def test_warp_override_readbacks_match_cpu_for_selected_worlds(tmp_path):
    pytest.importorskip("motrix_env_motrixsim")
    pytest.importorskip("motrix_env_motrixsim_warp.register")
    path = tmp_path / "joint.xml"
    path.write_text("""
        <mujoco><worldbody><body name="arm">
          <joint name="ball" type="ball" armature=".1" damping=".2" frictionloss=".3"/>
          <geom type="box" size=".1 .2 .3" mass="1"/>
          <body name="hinged"><joint name="hinge" type="hinge"/>
          <geom type="sphere" size=".1" mass="1"/></body></body>
        <body name="platform" pos="0 0 2"><freejoint name="base"/>
          <geom type="box" size=".1 .1 .1" mass="1"/></body>
        </worldbody><actuator>
          <!-- Mixed actuator types can put gain slots in a different order from controls. -->
          <position name="servo" joint="hinge" kp="3" kv="1"/>
          <motor name="drive" joint="hinge"/>
          <position name="translate" joint="base" gear="1 0 0 0 0 0" kp="5" kv="2"/>
          <position name="rotate" joint="base" gear="0 0 0 1 0 0" kp="7" kv="3"/>
        </actuator></mujoco>
    """)
    joints = ("ball", "hinge")
    actuators = ("rotate", "servo", "translate")
    writes = {
        "armature": write.JointArmatureWrite(JointSelector(entity=None, names=joints)),
        "damping": write.JointDampingWrite(JointSelector(entity=None, names=joints)),
        "friction": write.JointFrictionLossWrite(JointSelector(entity=None, names=joints)),
        "kp": write.ActuatorKpWrite(ActuatorSelector(entity=None, names=actuators)),
        "kd": write.ActuatorDampingWrite(ActuatorSelector(entity=None, names=actuators)),
    }
    reads = {
        "armature": read.JointArmatureQuery(selection=JointSelector(entity=None, names=joints)),
        "damping": read.JointDampingQuery(selection=JointSelector(entity=None, names=joints)),
        "friction": read.JointFrictionLossQuery(selection=JointSelector(entity=None, names=joints)),
        "kp": read.ActuatorKpQuery(selection=ActuatorSelector(entity=None, names=actuators)),
        "kd": read.ActuatorDampingQuery(selection=ActuatorSelector(entity=None, names=actuators)),
    }
    outputs = []
    for backend_name, device in (("motrixsim", "cpu"), ("motrixsim-warp", "cuda:0")):
        with torch.device(device):
            backend = get_sim_backend_type(backend_name)(SceneCfg(file=path), SimCfg(), 3)
        writer = backend.compile_writes(writes)
        reader = backend.compile_reads(reads)
        reader.execute()
        initial = {name: reader[name].clone() for name in reads}
        for i, key in enumerate(writes, 1):
            writer.buffer(key)[0].fill_(-1)
            writer.buffer(key)[1].fill_(float("nan"))
            row = writer.buffer(key)[2]
            row.copy_(torch.arange(i, i + row.numel(), device=row.device))
        ids = torch.tensor([2])
        writer.execute()
        reader.execute(ids)
        samples = {name: reader[name].cpu().clone() for name in reads}
        for key in writes:
            torch.testing.assert_close(reader[key][2], writer.buffer(key)[2])
            torch.testing.assert_close(reader[key][:2], initial[key][:2])
        outputs.append(samples)
        backend.compile_writes({}, reset=True, reset_overrides=False).execute(ids)
        reader.execute(ids)
        for key in writes:
            torch.testing.assert_close(reader[key].cpu(), samples[key])
        backend.compile_writes({}, reset=True).execute(ids)
        reader.execute(ids)
        for key in writes:
            torch.testing.assert_close(reader[key], initial[key])
    for name in reads:
        torch.testing.assert_close(outputs[0][name], outputs[1][name])


def test_warp_geometry_override_updates_only_valid_selected_rows(tmp_path):
    pytest.importorskip("motrix_env_motrixsim_warp.register")
    path = tmp_path / "box.xml"
    path.write_text("""
        <mujoco><worldbody><geom name="ball" type="sphere" size=".1" pos=".25 0 0"/>
        <body><freejoint/><geom name="box" type="box" size=".1 .1 .1" mass="1"/></body>
        </worldbody></mujoco>
    """)
    device = "cuda:0"
    with torch.device(device):
        backend = get_sim_backend_type("motrixsim-warp")(SceneCfg(file=path), SimCfg(gravity=(0, 0, 0)), 3)
    writer = backend.compile_writes({"size": write.GeomSizeWrite(GeomSelector(entity=None, names=("box",)))})
    writer.buffer("size").copy_(torch.tensor([[[0.2, 0.1, 0.1]], [[0.2, 0.1, 0.1]], [[float("nan"), 0.1, 0.1]]]))
    writer.execute(torch.tensor([2, 0]))
    backend.step(1)
    reader = backend.compile_reads(
        {
            "velocity": read.DofVelocityQuery(),
            "box": GeomSelector(entity=None, names="box").size,
            "pair": GeomSelector(entity=None, names=("box", "ball"), preserve_order=True).size,
        }
    )
    reader.execute()
    expected = torch.full((3, 2, 3), 0.1)
    expected[0, 0, 0] = 0.2
    expected[:, 1, 1:] = 0
    torch.testing.assert_close(reader["pair"].cpu(), expected)
    torch.testing.assert_close(reader["box"].cpu(), expected[:, 0])
    assert reader["velocity"][0, 0].item() < 0
    torch.testing.assert_close(reader["velocity"][1:], torch.zeros_like(reader["velocity"][1:]))


def test_warp_gain_overrides_require_position_actuators(tmp_path):
    pytest.importorskip("motrix_env_motrixsim_warp.register")
    path = tmp_path / "motor.xml"
    path.write_text("""<mujoco><worldbody><body name="arm">
        <joint name="hinge"/><geom type="sphere" size=".1" mass="1"/>
        </body></worldbody><actuator><motor name="motor" joint="hinge"/>
        <general name="general" joint="hinge"/></actuator></mujoco>""")
    sim = SimCfg()
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(SceneCfg(file=path), sim, 2)
    for actuator in ("motor", "general"):
        for declaration in (read.ActuatorKpQuery, read.ActuatorDampingQuery):
            with pytest.raises(ValueError, match=actuator):
                backend.compile_reads(
                    {"override": declaration(selection=ActuatorSelector(entity=None, names=(actuator,)))}
                )
        for declaration in (write.ActuatorKpWrite, write.ActuatorDampingWrite):
            with pytest.raises(ValueError, match=actuator):
                backend.compile_writes({"override": declaration(ActuatorSelector(entity=None, names=(actuator,)))})


def test_warp_geom_size_distinguishes_invalid_geometry_from_backend_limit(tmp_path):
    pytest.importorskip("motrix_env_motrixsim_warp.register")
    path = tmp_path / "geoms.xml"
    path.write_text("""<mujoco><worldbody>
        <geom name="floor" type="plane" size="2 2 .1"/>
        <body name="load"><freejoint/><geom name="ellipsoid" type="ellipsoid" size=".1 .2 .3"/></body>
        </worldbody></mujoco>""")
    sim = SimCfg()
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(SceneCfg(file=path), sim, 1)
    with pytest.raises(ValueError, match="resizable primitives"):
        backend.compile_writes({"size": write.GeomSizeWrite(GeomSelector(entity=None, names=("floor",)))})
    with pytest.raises(NotImplementedError, match="ellipsoid"):
        backend.compile_writes({"size": write.GeomSizeWrite(GeomSelector(entity=None, names=("ellipsoid",)))})
    with pytest.raises(ValueError, match="resizable primitives"):
        backend.compile_reads({"size": GeomSelector(entity=None, names="floor").size})
    with pytest.raises(NotImplementedError, match="ellipsoid"):
        backend.compile_reads({"size": GeomSelector(entity=None, names="ellipsoid").size})


def test_contact_response_reads_effective_spring_like_cpu(tmp_path) -> None:
    pytest.importorskip("motrix_env_motrixsim.register")
    pytest.importorskip("motrix_env_motrixsim_warp.register")
    path = tmp_path / "spring.xml"
    path.write_text("""<mujoco><worldbody><body><freejoint/>
        <geom name="ball" type="sphere" size=".1"/></body></worldbody></mujoco>""")
    ball = GeomSelector(entity=None, names="ball")
    # A subnormal float32 stiffness makes the effective damping ratio differ from the input.
    requested = torch.tensor([[1e22, 2.0], [0.03, 0.7]])
    results = []
    for name, device in (("motrixsim", "cpu"), ("motrixsim-warp", "cuda:0")):
        with torch.device(device):
            backend = get_sim_backend_type(name)(SceneCfg(file=path), SimCfg(), 2)
        writes = backend.compile_writes({"response": ball.write.contact_response})
        reads = backend.compile_reads({"response": ball.contact_response})
        writes.buffer("response").copy_(requested)
        writes.execute()
        reads.execute()
        results.append(reads["response"].cpu().clone())
    cpu, warp = results
    assert not torch.isclose(cpu[0, 1], requested[0, 1])
    torch.testing.assert_close(warp, cpu)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("capture_api", ["torch", "warp"])
def test_contact_parameters_replay_and_reset_selected_worlds(tmp_path, partial: bool, capture_api: str) -> None:
    pytest.importorskip("motrix_env_motrixsim_warp.register")
    path = tmp_path / "contacts.xml"
    path.write_text("""<mujoco><worldbody><body name="load"><freejoint/>
        <geom name="a" type="sphere" size=".1"/>
        <geom name="b" type="box" size=".1 .1 .1" pos="0 0 1"/>
        </body></worldbody></mujoco>""")
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(SceneCfg(file=path), SimCfg(), 3)
    pair = GeomSelector(entity=None, names=("b", "a"))
    single = GeomSelector(entity=None, names="a")
    writes = backend.compile_writes(
        {
            "friction": pair.write.friction,
            "response": pair.write.contact_response,
            "impedance": single.write.contact_impedance,
        }
    )
    reads = backend.compile_reads(
        {
            "friction": pair.friction,
            "response": pair.contact_response,
            "impedance": single.contact_impedance,
            "a": single.friction,
        }
    )
    reads.execute()
    defaults = {k: reads[k].clone() for k in reads.keys}
    device = backend.device
    ids = torch.tensor([2, 0], device=device)
    rows = ids if partial else slice(None)
    writes.buffer("friction").copy_(torch.tensor([[0.7, 0.03, 0.005], [0.8, 0.05, 0.006]], device=device))
    writes.buffer("response").copy_(torch.tensor([[0.04, 1.2], [0.03, 0.8]], device=device))
    writes.buffer("impedance").copy_(torch.tensor([0.8, 0.9, 0.02, 0.4, 3], device=device))

    def update() -> None:
        writes.execute(ids if partial else None)
        reads.execute(ids if partial else None)

    if capture_api == "warp":
        import warp as wp

        with backend.physics_stream(), wp.ScopedCapture() as capture:
            update()

        def replay() -> None:
            with backend.physics_stream():
                wp.capture_launch(capture.graph)

    else:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            update()
        replay = graph.replay

    for _ in range(2):
        writes.buffer("friction")[2, 1, 0].add_(0.1)
        writes.buffer("response")[2, 1, 1].add_(0.1)
        replay()
        for key in ("friction", "response", "impedance"):
            expected = defaults[key].clone()
            expected[rows] = writes.buffer(key)[rows]
            torch.testing.assert_close(reads[key], expected)
        torch.testing.assert_close(reads["a"], reads["friction"][:, 1])

    # Invalid vectors must leave the previously applied values intact.
    applied = {k: reads[k].clone() for k in reads.keys}
    writes.buffer("friction")[:, :, 1] = -1
    writes.buffer("response")[:, :, 0] = float("nan")
    # Finite positive inputs can still overflow or underflow the float32 spring coefficients.
    writes.buffer("response")[0, 0, 0] = 1e-22
    writes.buffer("response")[2, 1, 0] = 1e25
    writes.buffer("response")[2, 0] = torch.tensor([1e-39, 1e30], device=device)
    writes.buffer("impedance")[:, 3] = 1
    writes.execute()
    backend.compile_writes({}, reset=True, reset_overrides=False).execute(ids)
    reads.execute()
    for key in reads.keys:
        torch.testing.assert_close(reads[key], applied[key])

    backend.compile_writes({}, reset=True).execute(ids[:1])
    reads.execute()
    for key in reads.keys:
        torch.testing.assert_close(reads[key][2], defaults[key][2])
        torch.testing.assert_close(reads[key][:2], applied[key][:2])
