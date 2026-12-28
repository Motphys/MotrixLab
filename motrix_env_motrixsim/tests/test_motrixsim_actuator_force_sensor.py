# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene.base import SceneCfg, SceneSensorsCfg
from motrix_env_core.config.scene.sensor import ActuatorForceSensorCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.read import SensorValuesQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.write import CtrlTargetsWrite
from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration


def motor_scene(tmp_path: Path, actuator: str = "motor_b") -> SceneCfg:
    path = tmp_path / "motor.xml"
    path.write_text(
        '<mujoco><option gravity="0 0 0"/><worldbody>'
        '<body name="a"><joint name="ja" type="hinge"/><geom type="sphere" size=".1" mass="1"/></body>'
        '<body name="b" pos="1 0 0"><joint name="jb" type="hinge"/>'
        '<geom type="sphere" size=".1" mass="1"/></body></worldbody>'
        '<actuator><motor name="motor_a" joint="ja" forcelimited="true" forcerange="-1 1"/>'
        '<motor name="motor_b" joint="jb" forcelimited="true" forcerange="-1 1"/></actuator></mujoco>'
    )

    @configclass
    class Sensors(SceneSensorsCfg):
        force_b: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator=actuator)
        force_a: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="motor_a")

    return SceneCfg(file=path, sensors=Sensors())


def test_actual_force_is_limited_and_named_query_order_survives_partial_reads(tmp_path: Path) -> None:
    backend = MotrixSimBackend(motor_scene(tmp_path), SimCfg(dt=0.001), 3)
    reads = backend.compile_reads({"force": SensorValuesQuery(selection=SensorSelector(("force_b", "force_a")))})
    writes = backend.compile_writes(
        {"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None, names=("motor_a", "motor_b")))}
    )
    writes.buffer("ctrl").copy_(torch.tensor([[2.0, -2.0], [-2.0, 2.0], [0.25, -0.5]]))
    writes.execute()
    backend.step(1)
    reads.execute()
    torch.testing.assert_close(reads["force"], torch.tensor([[-1.0, 1.0], [1.0, -1.0], [-0.5, 0.25]]))
    reverse = backend.compile_reads({"force": SensorValuesQuery(selection=SensorSelector(("force_a", "force_b")))})
    reverse.execute()
    torch.testing.assert_close(reverse["force"], reads["force"].flip(-1))
    snapshot = reads["force"].clone()
    reads.execute(torch.tensor([2, 0], dtype=torch.int64))
    torch.testing.assert_close(reads["force"], snapshot)


def position_scene(tmp_path: Path) -> SceneCfg:
    path = tmp_path / "position.xml"
    path.write_text(
        '<mujoco><option gravity="0 0 0"/><worldbody>'
        '<body name="body"><joint name="joint" type="slide"/>'
        '<geom type="sphere" size=".1" mass="1"/></body></worldbody>'
        '<actuator><position name="servo" joint="joint" kp="10" kv="2" '
        'forcelimited="true" forcerange="-1 1"/></actuator></mujoco>'
    )

    @configclass
    class Sensors(SceneSensorsCfg):
        force: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="servo")

    return SceneCfg(file=path, sensors=Sensors())


def test_position_actuator_sensor_reports_pd_force_and_limits(tmp_path: Path) -> None:
    backend = MotrixSimBackend(position_scene(tmp_path), SimCfg(dt=0.001), 4)
    joint = JointSelector(entity=None, names=("joint",))
    writes = backend.compile_writes(
        {
            "q": joint.write.position,
            "v": joint.write.velocity,
            "ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None, names=("servo",))),
        }
    )
    writes.buffer("q").fill_(0.2)
    writes.buffer("v").copy_(torch.tensor([[0.0], [0.25], [0.0], [0.0]]))
    writes.buffer("ctrl").copy_(torch.tensor([[0.25], [0.25], [1.0], [-1.0]]))
    writes.execute()
    reads = backend.compile_reads(
        {"force": SensorValuesQuery(selection=SensorSelector(("force",))), "v": joint.velocity}
    )
    backend.step(1)
    reads.execute()
    # Unsaturated P and D contributions, then both signs of force saturation.
    # Implicit damping slightly changes the applied force during integration.
    torch.testing.assert_close(reads["force"], torch.tensor([[0.5], [0.0], [1.0], [-1.0]]), atol=0.002, rtol=0)
    # The isolated unit-mass slider's impulse independently identifies actual force.
    initial_velocity = torch.tensor([[0.0], [0.25], [0.0], [0.0]])
    torch.testing.assert_close(reads["force"], (reads["v"] - initial_velocity) / 0.001)


def test_position_force_sensor_matches_batched_and_single_substeps(tmp_path: Path) -> None:
    scene = position_scene(tmp_path)
    batched = MotrixSimBackend(scene, SimCfg(dt=0.01), 3)
    single = MotrixSimBackend(scene, SimCfg(dt=0.01), 3)
    joint = JointSelector(entity=None, names=("joint",))
    queries = {
        "force": SensorValuesQuery(selection=SensorSelector(("force",))),
        "q": joint.position,
        "v": joint.velocity,
    }
    batched_reads = batched.compile_reads(queries)
    single_reads = single.compile_reads(queries)
    for backend in (batched, single):
        writes = backend.compile_writes(
            {
                "q": joint.write.position,
                "v": joint.write.velocity,
                "ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None, names=("servo",))),
            }
        )
        writes.buffer("q").copy_(torch.tensor([[0.2], [-0.1], [0.3]]))
        writes.buffer("v").copy_(torch.tensor([[0.1], [-0.2], [0.0]]))
        writes.buffer("ctrl").copy_(torch.tensor([[0.25], [-1.0], [1.0]]))
        writes.execute()
    batched.step(8)
    for _ in range(8):
        single.step(1)
    batched_reads.execute()
    single_reads.execute()
    # Compare actual native sensor samples, not a Python PD estimate of the last substep.
    for key in ("force", "q", "v"):
        torch.testing.assert_close(batched_reads[key], single_reads[key])


def test_unknown_actuator_is_rejected_during_compile(tmp_path: Path) -> None:
    with pytest.raises((ValueError, RuntimeError), match="missing"):
        MotrixSimSceneCompiler().compile(motor_scene(tmp_path, "missing"), SimCfg())
