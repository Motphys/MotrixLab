# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Typed SimWrite dispatch at the backend-neutral simulator boundary."""

from unittest.mock import Mock

import pytest
import torch

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.effective_parameters import EffectiveParameterCache
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import SimModel, SimModelCompiler
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    AddBodyLinearVelocityWrite,
    BodyAngularVelocityWrite,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    CtrlTargetsWrite,
    GeomContactImpedanceWrite,
    GeomContactResponseWrite,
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
    LinkPrincipalAxesWrite,
    LinkPrincipalMomentsWrite,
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

    @property
    def entity_map(self) -> SceneEntityMap:
        return SceneEntityMap(actuator_names=("actuator",))

    def _begin_compile(self) -> None:
        self.dispatched = []

    def _build_program(self, *, reset: bool, reset_overrides: bool, forward_kinematics: bool) -> WriteProgram:
        del reset, reset_overrides, forward_kinematics
        return self.program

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

    def compile_add_body_linear_velocity(self, name: str, bodies: tuple[str, ...]) -> None:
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

    def compile_geom_size(self, name: str, geoms: tuple[str, ...]) -> None:
        self.dispatched.append("geom_size")


def test_sim_write_compiler_dispatches_each_write_to_its_typed_compiler() -> None:
    compiler = _DispatchCompiler()

    JointPositionWrite(selection=JointSelector(entity=None, names=("joint",))).compile_with(compiler, "write")
    JointVelocityWrite(selection=JointSelector(entity=None, names=("joint",))).compile_with(compiler, "write")
    JointQuaternionWrite(selection=JointSelector(entity=None, names=("joint",))).compile_with(compiler, "write")
    JointAngularVelocityWrite(selection=JointSelector(entity=None, names=("joint",))).compile_with(compiler, "write")
    CtrlTargetsWrite(selection=ActuatorSelector(entity=None)).compile_with(compiler, "write")
    BodyPositionWrite(selection=BodySelector(entity=None, names=("body",))).compile_with(compiler, "write")
    BodyRotationWrite(selection=BodySelector(entity=None, names=("body",))).compile_with(compiler, "write")
    BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("body",))).compile_with(compiler, "write")
    AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("body",))).compile_with(compiler, "write")
    BodyAngularVelocityWrite(selection=BodySelector(entity=None, names=("body",))).compile_with(compiler, "write")
    KinematicBodyPositionWrite(selection=BodySelector(entity=None, names=("body",))).compile_with(compiler, "write")
    KinematicBodyRotationWrite(selection=BodySelector(entity=None, names=("body",))).compile_with(compiler, "write")
    ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=("actuator",))).compile_with(compiler, "write")
    ActuatorDampingWrite(selection=ActuatorSelector(entity=None, names=("actuator",))).compile_with(compiler, "write")
    LinkMassWrite(selection=LinkSelector(entity=None, names=("body",))).compile_with(compiler, "write")
    LinkComWrite(selection=LinkSelector(entity=None, names=("body",))).compile_with(compiler, "write")
    GeomFrictionWrite(selection=GeomSelector(entity=None, names=("geom",))).compile_with(compiler, "write")
    GeomSizeWrite(selection=GeomSelector(entity=None, names=("geom",))).compile_with(compiler, "write")

    assert compiler.dispatched == [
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


@pytest.mark.parametrize("entity", [None, "robot"])
@pytest.mark.parametrize(
    "write_type,selector_type,hook",
    [
        (LinkMassWrite, LinkSelector, "compile_link_mass"),
        (LinkComWrite, LinkSelector, "compile_link_com"),
        (LinkPrincipalMomentsWrite, LinkSelector, "compile_link_principal_moments"),
        (LinkPrincipalAxesWrite, LinkSelector, "compile_link_principal_axes"),
        (GeomFrictionWrite, GeomSelector, "compile_geom_friction"),
        (GeomSizeWrite, GeomSelector, "compile_geom_size"),
        (GeomContactResponseWrite, GeomSelector, "compile_geom_contact_response"),
        (GeomContactImpedanceWrite, GeomSelector, "compile_geom_contact_impedance"),
    ],
)
def test_link_and_geom_write_hooks_retain_whole_scalar_names(
    write_type: type[SimWrite],
    selector_type: type[LinkSelector] | type[GeomSelector],
    hook: str,
    entity: str | None,
) -> None:
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = SceneEntityMap(
        entities={"robot": EntityNames(links={"target": "engine_target"}, geoms={"target": "engine_target"})}
    )
    declaration = write_type(selection=selector_type(entity=entity, names="target"))
    declaration.compile_with(compiler, "parameter")
    targets = "target" if entity is None else "engine_target"
    getattr(compiler, hook).assert_called_once_with("parameter", targets)


def test_compile_dispatches_every_write_in_order_and_builds_one_program() -> None:
    compiler = _DispatchCompiler()

    program = compiler.compile(
        {
            "a": JointQuaternionWrite(selection=JointSelector(entity=None, names=("joint",))),
            "b": CtrlTargetsWrite(selection=ActuatorSelector(entity=None)),
            "c": KinematicBodyRotationWrite(selection=BodySelector(entity=None, names=("body",))),
        },
        reset=True,
        forward_kinematics=False,
    )

    assert isinstance(program, WriteProgram)
    assert compiler.dispatched == ["joint_quaternion", "ctrl", "kinematic_body_rotation"]


class _Backend(SimBackend):
    def __init__(self) -> None:
        super().__init__(SceneCfg(), SimCfg(), 4, effective_parameters=EffectiveParameterCache(4))
        self.compiler = _DispatchCompiler()
        self._model_compiler = Mock(spec=SimModelCompiler)
        self._model_compiler.compile.return_value = SimModel(entity_map=SceneEntityMap(), query_values={})

    @property
    def entity_map(self) -> SceneEntityMap:
        return SceneEntityMap(actuator_names=("actuator",))

    @property
    def num_dof_pos(self) -> int:
        return 0

    @property
    def num_dof_vel(self) -> int:
        return 0

    @property
    def num_actuators(self) -> int:
        return 0

    def _compile_model(self, queries) -> SimModel:
        return self._model_compiler.compile(self._scene, queries)

    def _compile_writes(self, writes, *, reset: bool, reset_overrides: bool, forward_kinematics: bool) -> WriteProgram:
        return self.compiler.compile(
            writes, reset=reset, reset_overrides=reset_overrides, forward_kinematics=forward_kinematics
        )

    def _compile_reads(self, queries: dict[str, SimDataQuery]) -> ReadProgram:
        raise NotImplementedError

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        raise NotImplementedError


@pytest.mark.parametrize(
    "write,reset,invalidates",
    [
        (ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=("actuator",))), False, True),
        (ActuatorDampingWrite(selection=ActuatorSelector(entity=None, names=("actuator",))), False, True),
        (LinkMassWrite(selection=LinkSelector(entity=None, names=("body",))), False, True),
        (LinkComWrite(selection=LinkSelector(entity=None, names=("body",))), False, True),
        (GeomFrictionWrite(selection=GeomSelector(entity=None, names=("geom",))), False, True),
        (GeomSizeWrite(selection=GeomSelector(entity=None, names=("geom",))), False, True),
        (BodyPositionWrite(selection=BodySelector(entity=None, names=("body",))), True, True),
        (BodyPositionWrite(selection=BodySelector(entity=None, names=("body",))), False, False),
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


def test_reset_preserving_overrides_invalidates_only_explicit_parameter_writes() -> None:
    backend = _Backend()
    ids = torch.tensor([3, 1])
    position = BodyPositionWrite(selection=BodySelector(entity=None, names=("body",)))
    kp = ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=("actuator",)))
    generations = backend._effective_parameters.generations

    backend.compile_writes({"position": position}, reset=True, reset_overrides=False).execute(ids)
    torch.testing.assert_close(generations, torch.zeros(4, dtype=torch.int64))

    backend.compile_writes({"kp": kp}, reset=True, reset_overrides=False).execute(ids)
    torch.testing.assert_close(generations, torch.tensor([0, 1, 0, 1]))


@pytest.mark.parametrize("reset", [False, True])
def test_failed_parameter_write_or_reset_still_invalidates_selected_rows(reset: bool) -> None:
    backend = _Backend()
    compiler = backend.compiler
    cache = backend._effective_parameters
    write = (
        BodyPositionWrite(selection=BodySelector(entity=None, names=("body",)))
        if reset
        else ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=("actuator",)))
    )
    program = backend.compile_writes({"write": write}, reset=reset)
    compiler.program.fail = True
    ids = torch.tensor([2])

    with pytest.raises(RuntimeError, match="write partially applied"):
        program.execute(ids)
    assert compiler.program.executions[-1] is ids
    torch.testing.assert_close(cache.generations, torch.tensor([0, 0, 1, 0]))
