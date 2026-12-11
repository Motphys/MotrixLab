# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Typed SimWrite dispatch at the backend-neutral simulator boundary."""

import pytest
import torch

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.effective_parameters import EffectiveParameterCache
from motrix_env_core.sim.model import SimModelCompiler
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    AddBodyLinearVelocityWrite,
    BodyAngularVelocityWrite,
    BodyJointPositionWrite,
    BodyJointVelocityWrite,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    CtrlTargetsWrite,
    GeomFrictionWrite,
    GeomSizeWrite,
    JointAngularVelocityWrite,
    JointPositionWrite,
    JointQuaternionWrite,
    JointVelocityWrite,
    KinematicBodyPositionWrite,
    KinematicBodyRotationWrite,
    LinkComWrite,
    LinkMassWrite,
    SimWrite,
    SimWriteCompiler,
    WriteProgram,
)


class _RecordingProgram(WriteProgram):
    def __init__(self) -> None:
        self.values = torch.zeros(4, 1)
        self.executions: list[torch.Tensor | None] = []
        self.fail = False

    def buffer(self, name: str) -> torch.Tensor:
        return self.values

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        self.executions.append(env_ids)
        if self.fail:
            raise RuntimeError("write partially applied")


class _DispatchCompiler(SimWriteCompiler):
    """Record the typed hook every write dispatches to."""

    def __init__(self) -> None:
        self.dispatched: list[str] = []
        self.program = _RecordingProgram()

    def _begin_compile(self) -> None:
        self.dispatched = []

    def _build_program(self, *, reset: bool, forward_kinematics: bool) -> WriteProgram:
        del reset, forward_kinematics
        return self.program

    def compile_body_joint_position(self, name, write) -> None:
        del name, write
        self.dispatched.append("body_dof_position")

    def compile_body_joint_velocity(self, name, write) -> None:
        del name, write
        self.dispatched.append("body_dof_velocity")

    def compile_joint_position(self, name, write) -> None:
        del name, write
        self.dispatched.append("joint_position")

    def compile_joint_velocity(self, name, write) -> None:
        del name, write
        self.dispatched.append("joint_velocity")

    def compile_joint_quaternion(self, name, write) -> None:
        del name, write
        self.dispatched.append("joint_quaternion")

    def compile_joint_angular_velocity(self, name, write) -> None:
        del name, write
        self.dispatched.append("joint_angular_velocity")

    def compile_ctrl_targets(self, name, write) -> None:
        del name, write
        self.dispatched.append("ctrl")

    def compile_body_position(self, name, write) -> None:
        del name, write
        self.dispatched.append("body_position")

    def compile_body_rotation(self, name, write) -> None:
        del name, write
        self.dispatched.append("body_rotation")

    def compile_body_linear_velocity(self, name, write) -> None:
        del name, write
        self.dispatched.append("body_linear_velocity")

    def compile_add_body_linear_velocity(self, name: str, write: AddBodyLinearVelocityWrite) -> None:
        self.dispatched.append("add_body_linear_velocity")

    def compile_body_angular_velocity(self, name, write) -> None:
        del name, write
        self.dispatched.append("body_angular_velocity")

    def compile_kinematic_body_position(self, name, write) -> None:
        del name, write
        self.dispatched.append("kinematic_body_position")

    def compile_kinematic_body_rotation(self, name, write) -> None:
        del name, write
        self.dispatched.append("kinematic_body_rotation")

    def compile_actuator_kp(self, name, write) -> None:
        del name, write
        self.dispatched.append("kp")

    def compile_actuator_damping(self, name, write) -> None:
        del name, write
        self.dispatched.append("damping")

    def compile_link_mass(self, name, write) -> None:
        del name, write
        self.dispatched.append("mass")

    def compile_link_com(self, name, write) -> None:
        del name, write
        self.dispatched.append("com")

    def compile_geom_friction(self, name, write) -> None:
        del name, write
        self.dispatched.append("friction")

    def compile_geom_size(self, name: str, write: GeomSizeWrite) -> None:
        self.dispatched.append("geom_size")


def test_sim_write_compiler_dispatches_each_write_to_its_typed_compiler() -> None:
    compiler = _DispatchCompiler()

    BodyJointPositionWrite("body").compile_with(compiler, "write")
    BodyJointVelocityWrite("body").compile_with(compiler, "write")
    JointPositionWrite(("joint",)).compile_with(compiler, "write")
    JointVelocityWrite(("joint",)).compile_with(compiler, "write")
    JointQuaternionWrite(("joint",)).compile_with(compiler, "write")
    JointAngularVelocityWrite(("joint",)).compile_with(compiler, "write")
    CtrlTargetsWrite().compile_with(compiler, "write")
    BodyPositionWrite(("body",)).compile_with(compiler, "write")
    BodyRotationWrite(("body",)).compile_with(compiler, "write")
    BodyLinearVelocityWrite(("body",)).compile_with(compiler, "write")
    AddBodyLinearVelocityWrite(("body",)).compile_with(compiler, "write")
    BodyAngularVelocityWrite(("body",)).compile_with(compiler, "write")
    KinematicBodyPositionWrite(("body",)).compile_with(compiler, "write")
    KinematicBodyRotationWrite(("body",)).compile_with(compiler, "write")
    ActuatorKpWrite(("actuator",)).compile_with(compiler, "write")
    ActuatorDampingWrite(("actuator",)).compile_with(compiler, "write")
    LinkMassWrite(("body",)).compile_with(compiler, "write")
    LinkComWrite(("body",)).compile_with(compiler, "write")
    GeomFrictionWrite(("geom",)).compile_with(compiler, "write")
    GeomSizeWrite(("geom",)).compile_with(compiler, "write")

    assert compiler.dispatched == [
        "body_dof_position",
        "body_dof_velocity",
        "joint_position",
        "joint_velocity",
        "joint_quaternion",
        "joint_angular_velocity",
        "ctrl",
        "body_position",
        "body_rotation",
        "body_linear_velocity",
        "add_body_linear_velocity",
        "body_angular_velocity",
        "kinematic_body_position",
        "kinematic_body_rotation",
        "kp",
        "damping",
        "mass",
        "com",
        "friction",
        "geom_size",
    ]


def test_compile_dispatches_every_write_in_order_and_builds_one_program() -> None:
    compiler = _DispatchCompiler()

    program = compiler.compile(
        {"a": JointQuaternionWrite(("joint",)), "b": CtrlTargetsWrite(), "c": KinematicBodyRotationWrite(("body",))},
        reset=True,
        forward_kinematics=False,
    )

    assert isinstance(program, WriteProgram)
    assert compiler.dispatched == ["joint_quaternion", "ctrl", "kinematic_body_rotation"]


class _Backend(SimBackend):
    def __init__(self) -> None:
        super().__init__(SceneCfg(), SimCfg(), 4, effective_parameters=EffectiveParameterCache(4))
        self.compiler = _DispatchCompiler()

    @property
    def num_dof_pos(self) -> int:
        return 0

    @property
    def num_dof_vel(self) -> int:
        return 0

    @property
    def num_actuators(self) -> int:
        return 0

    @property
    def model_compiler(self) -> SimModelCompiler:
        raise NotImplementedError

    @property
    def write_compiler(self) -> SimWriteCompiler:
        return self.compiler

    def _compile_reads(self, queries: dict[str, SimDataQuery]) -> ReadProgram:
        raise NotImplementedError

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        raise NotImplementedError


@pytest.mark.parametrize(
    "write,reset,invalidates",
    [
        (ActuatorKpWrite(("actuator",)), False, True),
        (ActuatorDampingWrite(("actuator",)), False, True),
        (LinkMassWrite(("body",)), False, True),
        (LinkComWrite(("body",)), False, True),
        (GeomFrictionWrite(("geom",)), False, True),
        (GeomSizeWrite(("geom",)), False, True),
        (BodyPositionWrite(("body",)), True, True),
        (BodyPositionWrite(("body",)), False, False),
    ],
)
def test_compiled_writes_invalidate_only_changed_parameter_rows(
    write: SimWrite, reset: bool, invalidates: bool
) -> None:
    backend = _Backend()
    compiler = backend.compiler
    cache = backend._effective_parameters
    program = backend.compile_writes({"write": write}, reset=reset)
    torch.testing.assert_close(cache.generations, torch.zeros(4, dtype=torch.int64))
    assert program.buffer("write") is compiler.program.values

    ids = torch.tensor([3, 1], dtype=torch.int32)
    program.execute(ids)
    assert compiler.program.executions[-1] is ids
    expected = torch.tensor([0, 1, 0, 1]) if invalidates else torch.zeros(4, dtype=torch.int64)
    torch.testing.assert_close(cache.generations, expected)

    program.execute()
    assert compiler.program.executions[-1] is None
    torch.testing.assert_close(cache.generations, expected + int(invalidates))


@pytest.mark.parametrize("reset", [False, True])
def test_failed_parameter_write_or_reset_still_invalidates_selected_rows(reset: bool) -> None:
    backend = _Backend()
    compiler = backend.compiler
    cache = backend._effective_parameters
    write = BodyPositionWrite(("body",)) if reset else ActuatorKpWrite(("actuator",))
    program = backend.compile_writes({"write": write}, reset=reset)
    compiler.program.fail = True
    ids = torch.tensor([2])

    with pytest.raises(RuntimeError, match="write partially applied"):
        program.execute(ids)
    assert compiler.program.executions[-1] is ids
    torch.testing.assert_close(cache.generations, torch.tensor([0, 0, 1, 0]))
