# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Declarative sim writes: the mirror of :mod:`motrix_env_core.sim.read`.

Reads compile into one bulk read program; writes compile into one write
program per execution point. An environment declares the writes it needs
(``SimWrite`` ops), compiles them once through the backend's write
compiler, then fills the program-owned value buffers and executes at the
right moment — per control step, at reset, or between physics substeps.

Reset-before-write and forward-kinematics behavior are fixed by
:meth:`SimWriteCompiler.compile`; execution only selects rows. Target names
are validated at compile time and fail loudly.

Naming convention for write targets: ``Link*`` ops address single links;
``Body*`` ops address one ``BodyCfg`` body tree by its root's name and
cover the whole link subtree in tree order.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from dataclasses import dataclass

import torch


class SimWrite(abc.ABC):
    """Base of every declarative sim write op."""

    @abc.abstractmethod
    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        """Record this declaration on the compiler through its typed hook."""


@dataclass(frozen=True)
class BodyJointPositionWrite(SimWrite):
    """One body's articulated-joint position write."""

    body: str

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_joint_position(name, self)


@dataclass(frozen=True)
class BodyJointVelocityWrite(SimWrite):
    """One body's articulated-joint velocity write."""

    body: str

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_joint_velocity(name, self)


@dataclass(frozen=True)
class JointPositionWrite(SimWrite):
    """Position write for declared one-DOF joints."""

    joints: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_position(name, self)


@dataclass(frozen=True)
class JointVelocityWrite(SimWrite):
    """Velocity write for declared one-DOF joints."""

    joints: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_velocity(name, self)


@dataclass(frozen=True)
class JointQuaternionWrite(SimWrite):
    """Local orientation quaternions (xyzw) of declared ball joints: ``(N, J, 4)``.

    The backend normalizes each quaternion on write.
    """

    joints: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_quaternion(name, self)


@dataclass(frozen=True)
class JointAngularVelocityWrite(SimWrite):
    """Local angular velocities of declared ball joints: ``(N, J, 3)``."""

    joints: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_angular_velocity(name, self)


@dataclass(frozen=True)
class CtrlTargetsWrite(SimWrite):
    """Actuator ctrl targets in declared name order.

    ``actuators=None`` selects every actuator in canonical order. An explicit
    tuple produces a local ``(num_envs, len(actuators))`` float32 buffer whose
    columns are routed to those named actuators at compile time.
    """

    actuators: tuple[str, ...] | None = None

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_ctrl_targets(name, self)


@dataclass(frozen=True)
class BodyPositionWrite(SimWrite):
    """Floating-base world positions in declared body order: ``(N, B, 3)``."""

    bodies: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_position(name, self)


@dataclass(frozen=True)
class BodyRotationWrite(SimWrite):
    """Floating-base world quaternions in declared body order: ``(N, B, 4)``."""

    bodies: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_rotation(name, self)


@dataclass(frozen=True)
class BodyLinearVelocityWrite(SimWrite):
    """Floating-base world linear velocities in body order: ``(N, B, 3)``."""

    bodies: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_linear_velocity(name, self)


@dataclass(frozen=True)
class AddBodyLinearVelocityWrite(SimWrite):
    """Add world-frame linear velocity deltas, shape ``(N, B, 3)``, in m/s.

    Targets must be floating bodies. Each execution adds the selected buffer
    rows to current velocity; buffers are not consumed or cleared. Position,
    angular velocity and articulated-joint velocity remain unchanged. With
    reset enabled, deltas apply after reset. Set/add writes targeting the same
    velocity DOFs within one program conflict, just like two set writes.
    """

    bodies: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_add_body_linear_velocity(name, self)


@dataclass(frozen=True)
class BodyAngularVelocityWrite(SimWrite):
    """Floating-base world angular velocities in body order, shape ``(N, B, 3)``.

    Conversion to local DOFs uses the base orientation after all preceding writes in the program.
    """

    bodies: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_angular_velocity(name, self)


@dataclass(frozen=True)
class KinematicBodyPositionWrite(SimWrite):
    """Kinematic body world positions in declared order: ``(N, B, 3)`` float32."""

    bodies: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_kinematic_body_position(name, self)


@dataclass(frozen=True)
class KinematicBodyRotationWrite(SimWrite):
    """Kinematic body world quaternions in declared order: ``(N, B, 4)`` float32."""

    bodies: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_kinematic_body_rotation(name, self)


class ParameterOverrideWrite(SimWrite):
    """Mutate overridable physical parameters, invalidating effective readbacks."""


@dataclass(frozen=True)
class ActuatorKpWrite(ParameterOverrideWrite):
    """Actuator kp overrides in declared order: ``(N, A)``."""

    actuators: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_actuator_kp(name, self)


@dataclass(frozen=True)
class ActuatorDampingWrite(ParameterOverrideWrite):
    """Actuator damping overrides in declared order: ``(N, A)``."""

    actuators: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_actuator_damping(name, self)


@dataclass(frozen=True)
class LinkMassWrite(ParameterOverrideWrite):
    """Link mass overrides in declared order: ``(N, L)``."""

    links: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_link_mass(name, self)


@dataclass(frozen=True)
class LinkComWrite(ParameterOverrideWrite):
    """Link center-of-mass overrides in declared order: ``(N, L, 3)``."""

    links: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_link_com(name, self)


@dataclass(frozen=True)
class GeomFrictionWrite(ParameterOverrideWrite):
    """Geom friction overrides in declared order: ``(N, G, 3)``."""

    geoms: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_friction(name, self)


@dataclass(frozen=True)
class GeomSizeWrite(ParameterOverrideWrite):
    """Absolute primitive sizes in declared order: ``(N, G, 3)``.

    Components follow :class:`motrix_env_core.sim.model.GeomSpec`: radius for
    spheres, radius and half-height for capsules/cylinders, half-extents for
    boxes, and radii for ellipsoids. Unused components are zero. Required
    components must be finite and positive; invalid rows retain their previous
    override. Meshes, height fields, and planes are not supported targets.

    Updates collision geometry without changing link mass, COM, or inertia.
    To randomize scale, multiply nominal model sizes by sampled factors before
    filling the buffer; do not compound scales on previously randomized sizes.
    """

    geoms: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_size(name, self)


@dataclass(frozen=True)
class JointArmatureWrite(ParameterOverrideWrite):
    """JointArmature overrides in declared order: ``(N, J)``.

    One scalar per joint, including multi-DOF joints, not per velocity DOF.
    """

    joints: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_armature(name, self)


@dataclass(frozen=True)
class JointDampingWrite(ParameterOverrideWrite):
    """JointDamping overrides in declared order: ``(N, J)``.

    One scalar per joint, including multi-DOF joints, not per velocity DOF.
    """

    joints: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_damping(name, self)


@dataclass(frozen=True)
class JointFrictionLossWrite(ParameterOverrideWrite):
    """JointFrictionLoss overrides in declared order: ``(N, J)``.

    One scalar per joint, including multi-DOF joints, not per velocity DOF.
    """

    joints: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_friction_loss(name, self)


@dataclass(frozen=True)
class ActuatorForceRangeWrite(ParameterOverrideWrite):
    """Actuator force bounds ``[lower, upper]`` in declared order: ``(N, A, 2)``.

    Both bounds must be finite and ordered. Invalid pairs retain previous values.
    Unbounded actuators may acquire bounds; model-unbounded readbacks use infinities.
    """

    actuators: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_actuator_force_range(name, self)


@dataclass(frozen=True)
class LinkInertiaWrite(ParameterOverrideWrite):
    """LinkInertia overrides in declared order: ``(N, L, 6)``.

    Absolute ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]`` in the link-local frame
    about the current COM; mass and COM are unchanged.
    """

    links: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_link_inertia(name, self)


@dataclass(frozen=True)
class GeomContactResponseWrite(ParameterOverrideWrite):
    """GeomContactResponse overrides in declared order: ``(N, G, 2)``.

    Components are ``[timeconst, dampratio]``; both must be finite and positive.
    Shared physics material slots share values; explicit contact pairs are unaffected.
    """

    geoms: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_contact_response(name, self)


@dataclass(frozen=True)
class GeomContactImpedanceWrite(ParameterOverrideWrite):
    """GeomContactImpedance overrides in declared order: ``(N, G, 5)``.

    Components are ``[d0, dmax, width, middle, power]``. Shared physics material
    slots share values; explicit contact pairs are unaffected.
    Invalid rows retain previous effective values.
    """

    geoms: tuple[str, ...]

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_contact_impedance(name, self)


class SimWriteCompiler(abc.ABC):
    """Compile named neutral write declarations into an executable program.

    ``compile`` is the only consumer entry point. The ``compile_*`` methods
    are the backend side of the internal dispatch protocol —
    :meth:`SimWrite.compile_with` routes each declaration to its typed hook,
    which records the backend op for the program being compiled. They form a
    backend SPI, not a consumer API.
    """

    def compile(
        self,
        writes: Mapping[str, SimWrite],
        *,
        reset: bool = False,
        forward_kinematics: bool = True,
    ) -> WriteProgram:
        """Compile a named write set with fixed execution semantics.

        Dispatches every declaration to its ``compile_*`` hook in order, then
        assembles the program from the recorded ops. ``reset=True`` restores
        selected rows to backend defaults before applying the writes.
        ``forward_kinematics`` controls whether execution refreshes derived
        kinematic state when the compiled program can make it stale.
        """
        self._begin_compile()
        for name, write in writes.items():
            write.compile_with(self, name)
        return self._build_program(reset=reset, forward_kinematics=forward_kinematics)

    def _begin_compile(self) -> None:
        """Reset per-compile accumulation before dispatch; default no-op."""

    @abc.abstractmethod
    def _build_program(self, *, reset: bool, forward_kinematics: bool) -> WriteProgram:
        """Assemble the program from the ops recorded during dispatch."""

    @abc.abstractmethod
    def compile_body_joint_position(self, name: str, write: BodyJointPositionWrite) -> None:
        """Record one body's articulated DOF position write."""

    @abc.abstractmethod
    def compile_body_joint_velocity(self, name: str, write: BodyJointVelocityWrite) -> None:
        """Record one body's articulated DOF velocity write."""

    @abc.abstractmethod
    def compile_joint_position(self, name: str, write: JointPositionWrite) -> None:
        """Record named one-DOF joint position writes."""

    @abc.abstractmethod
    def compile_joint_velocity(self, name: str, write: JointVelocityWrite) -> None:
        """Record named one-DOF joint velocity writes."""

    @abc.abstractmethod
    def compile_joint_quaternion(self, name: str, write: JointQuaternionWrite) -> None:
        """Record ball-joint local orientation writes."""

    @abc.abstractmethod
    def compile_joint_angular_velocity(self, name: str, write: JointAngularVelocityWrite) -> None:
        """Record ball-joint local angular velocity writes."""

    @abc.abstractmethod
    def compile_ctrl_targets(self, name: str, write: CtrlTargetsWrite) -> None:
        """Record actuator control targets."""

    @abc.abstractmethod
    def compile_body_position(self, name: str, write: BodyPositionWrite) -> None:
        """Record floating-body world position writes."""

    @abc.abstractmethod
    def compile_body_rotation(self, name: str, write: BodyRotationWrite) -> None:
        """Record floating-body world rotation writes."""

    @abc.abstractmethod
    def compile_body_linear_velocity(self, name: str, write: BodyLinearVelocityWrite) -> None:
        """Record floating-body world linear velocity writes."""

    def compile_add_body_linear_velocity(self, name: str, write: AddBodyLinearVelocityWrite) -> None:
        """Record velocity increments, or reject backends without native support."""
        raise NotImplementedError(f"{type(self).__name__} does not support AddBodyLinearVelocityWrite.")

    @abc.abstractmethod
    def compile_body_angular_velocity(self, name: str, write: BodyAngularVelocityWrite) -> None:
        """Record floating-body world angular velocity writes."""

    @abc.abstractmethod
    def compile_kinematic_body_position(self, name: str, write: KinematicBodyPositionWrite) -> None:
        """Record kinematic-body world position writes."""

    @abc.abstractmethod
    def compile_kinematic_body_rotation(self, name: str, write: KinematicBodyRotationWrite) -> None:
        """Record kinematic-body world rotation writes."""

    @abc.abstractmethod
    def compile_actuator_kp(self, name: str, write: ActuatorKpWrite) -> None:
        """Record actuator kp overrides."""

    @abc.abstractmethod
    def compile_actuator_damping(self, name: str, write: ActuatorDampingWrite) -> None:
        """Record actuator damping overrides."""

    @abc.abstractmethod
    def compile_link_mass(self, name: str, write: LinkMassWrite) -> None:
        """Record body mass overrides."""

    @abc.abstractmethod
    def compile_link_com(self, name: str, write: LinkComWrite) -> None:
        """Record body center-of-mass overrides."""

    @abc.abstractmethod
    def compile_geom_friction(self, name: str, write: GeomFrictionWrite) -> None:
        """Record geom friction overrides."""

    @abc.abstractmethod
    def compile_geom_size(self, name: str, write: GeomSizeWrite) -> None:
        """Record primitive geom size overrides."""

    def compile_joint_armature(self, name: str, write: JointArmatureWrite) -> None:
        """Record joint_armature overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointArmatureWrite")

    def compile_joint_damping(self, name: str, write: JointDampingWrite) -> None:
        """Record joint_damping overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointDampingWrite")

    def compile_joint_friction_loss(self, name: str, write: JointFrictionLossWrite) -> None:
        """Record joint_friction_loss overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointFrictionLossWrite")

    def compile_actuator_force_range(self, name: str, write: ActuatorForceRangeWrite) -> None:
        """Record actuator_force_range overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support ActuatorForceRangeWrite")

    def compile_link_inertia(self, name: str, write: LinkInertiaWrite) -> None:
        """Record link_inertia overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support LinkInertiaWrite")

    def compile_geom_contact_response(self, name: str, write: GeomContactResponseWrite) -> None:
        """Record geom_contact_response overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support GeomContactResponseWrite")

    def compile_geom_contact_impedance(self, name: str, write: GeomContactImpedanceWrite) -> None:
        """Record geom_contact_impedance overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support GeomContactImpedanceWrite")


class WriteProgram(abc.ABC):
    """Compiled set of writes executed together at one point in the loop.

    Owns one value buffer per declared write; environments fill buffers
    (row-scoped ops read only the ``execute(env_ids)`` rows) and call
    :meth:`execute` to push everything to the backend in one crossing.
    """

    @abc.abstractmethod
    def buffer(self, name: str) -> torch.Tensor:
        """Return the program-owned buffer of one declaration."""

    @abc.abstractmethod
    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        """Write every op's buffer to the backend.

        ``None`` selects every row. Explicit indices must be unique and in bounds.
        The caller validates device-resident indices. Reset-before-write and
        derived-state refresh behavior are fixed when the program is compiled.
        """
