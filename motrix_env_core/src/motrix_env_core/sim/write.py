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

Naming convention for write targets: ``Link*`` ops address links;
``Body*`` ops address body roots. String targets select one root without
an additional body axis; tuple targets retain the ordered body axis.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector


class SimWrite(abc.ABC):
    """Base of every declarative sim write op."""

    @abc.abstractmethod
    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        """Record this declaration on the compiler through its typed hook."""


@dataclass(frozen=True)
class JointWrite(SimWrite):
    """Joint targets selected before backend compilation."""

    selection: JointSelector


@dataclass(frozen=True)
class JointPositionWrite(JointWrite):
    """Position write for declared one-DOF joints."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_position(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class JointVelocityWrite(JointWrite):
    """Velocity write for declared one-DOF joints."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_velocity(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class JointQuaternionWrite(SimWrite):
    """Local orientation quaternions (xyzw) of declared ball joints: ``(N, J, 4)``.

    The backend normalizes each quaternion on write.
    """

    selection: JointSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_quaternion(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class JointAngularVelocityWrite(SimWrite):
    """Local angular velocities of declared ball joints: ``(N, J, 3)``."""

    selection: JointSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_angular_velocity(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class CtrlTargetsWrite(SimWrite):
    """Actuator ctrl targets in selected order, shape ``(N, A)``."""

    selection: ActuatorSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_ctrl_targets(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class BodyWrite(SimWrite):
    """Body-tree roots selected before backend compilation.

    String targets omit the body axis; tuple targets retain it.
    """

    selection: BodySelector


@dataclass(frozen=True)
class BodyPositionWrite(BodyWrite):
    """Floating-base world positions: ``(N, 3)`` (str) or ``(N, B, 3)`` (tuple)."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_position(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class BodyRotationWrite(BodyWrite):
    """Floating-base world quaternions: ``(N, 4)`` (str) or ``(N, B, 4)`` (tuple)."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_rotation(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class BodyLinearVelocityWrite(BodyWrite):
    """World linear velocities: ``(N, 3)`` (str) or ``(N, B, 3)`` (tuple)."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_linear_velocity(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class AddBodyLinearVelocityWrite(BodyWrite):
    """Add world-frame velocity deltas: ``(N, 3)`` (str) or ``(N, B, 3)`` (tuple), in m/s.

    Targets must be floating bodies. Each execution adds the selected buffer
    rows to current velocity; buffers are not consumed or cleared. Position,
    angular velocity and articulated-joint velocity remain unchanged. With
    reset enabled, deltas apply after reset. Set/add writes targeting the same
    velocity DOFs within one program conflict, just like two set writes.
    """

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_add_body_linear_velocity(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class BodyAngularVelocityWrite(BodyWrite):
    """World angular velocities: ``(N, 3)`` (str) or ``(N, B, 3)`` (tuple)."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_body_angular_velocity(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class KinematicBodyPositionWrite(BodyWrite):
    """Kinematic world positions: ``(N, 3)`` (str) or ``(N, B, 3)`` (tuple), float32."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_kinematic_body_position(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class KinematicBodyRotationWrite(BodyWrite):
    """Kinematic world quaternions: ``(N, 4)`` (str) or ``(N, B, 4)`` (tuple), float32."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_kinematic_body_rotation(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class LinkExternalWrenchWrite(SimWrite):
    """Overwrite persistent world-frame [Fx, Fy, Fz, Tx, Ty, Tz] about each dynamic link's effective COM.

    Values in N and N·m have shape ``(N, 6)`` (str) or ``(N, L, 6)`` (tuple).
    They apply every physics substep until overwritten, zeroed or reset.
    Reset clears them even when preserving parameter overrides. For a force at
    a point, include ``(point - COM) × force`` in the world-frame torque.
    """

    selection: LinkSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_link_external_wrench(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


class ParameterOverrideWrite(SimWrite):
    """Mutate physical parameters, invalidating effective readbacks.

    Link and geom string targets omit the target axis; tuple targets retain it.
    """


@dataclass(frozen=True)
class GravityWrite(ParameterOverrideWrite):
    """Absolute gravity in world axes, shape (N, 3) in m/s². Nonfinite rows are ignored."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_gravity(name)


@dataclass(frozen=True)
class ActuatorGainWrite(ParameterOverrideWrite):
    """Actuator gains with an explicit target selection."""

    selection: ActuatorSelector


@dataclass(frozen=True)
class ActuatorKpWrite(ActuatorGainWrite):
    """Actuator kp overrides: ``(N, A)`` in selected order."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_actuator_kp(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class ActuatorDampingWrite(ActuatorGainWrite):
    """Actuator damping overrides: ``(N, A)`` in selected order."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_actuator_damping(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class LinkParameterWrite(ParameterOverrideWrite):
    """Link parameter targets selected before backend compilation."""

    selection: LinkSelector


@dataclass(frozen=True)
class LinkMassWrite(LinkParameterWrite):
    """Link mass overrides in declared order: ``(N,)`` (str) or ``(N, L)`` (tuple)."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_link_mass(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class LinkComWrite(ParameterOverrideWrite):
    """Link center-of-mass overrides in declared order: ``(N, 3)`` (str) or ``(N, L, 3)`` (tuple)."""

    selection: LinkSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_link_com(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class GeomFrictionWrite(ParameterOverrideWrite):
    """Geom friction overrides in declared order: ``(N, 3)`` (str) or ``(N, G, 3)`` (tuple)."""

    selection: GeomSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_friction(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class GeomSizeWrite(ParameterOverrideWrite):
    """Absolute primitive sizes in declared order: ``(N, 3)`` (str) or ``(N, G, 3)`` (tuple).

    Components follow :class:`motrix_env_core.sim.model.GeomSpec`: radius for
    spheres, radius and half-height for capsules/cylinders, half-extents for
    boxes, and radii for ellipsoids. Unused components are zero. Required
    components must be finite and positive; invalid rows retain their previous
    override. Meshes, height fields, and planes are not supported targets.

    Updates collision geometry without changing link mass, COM, or inertia.
    To randomize scale, multiply nominal model sizes by sampled factors before
    filling the buffer; do not compound scales on previously randomized sizes.
    """

    selection: GeomSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_size(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class GeomPoseWrite(ParameterOverrideWrite):
    """Absolute geom-local poses: ``(N, 7)`` (str) or ``(N, G, 7)`` (tuple).

    Components are ``[x, y, z, qx, qy, qz, qw]`` relative to the parent link,
    or world for a world geom. Quaternions are normalized on write; non-finite
    translations and non-finite or zero-norm quaternions retain the previous
    effective pose. Overrides persist until overwritten or reset, without
    changing nominal model poses or link mass, COM, and inertia.
    """

    selection: GeomSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_pose(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class JointParameterWrite(JointWrite, ParameterOverrideWrite):
    """Per-joint parameter targets, including multi-DOF joints."""


@dataclass(frozen=True)
class JointArmatureWrite(JointParameterWrite):
    """JointArmature overrides in declared order: ``(N, J)``.

    One scalar per joint, including multi-DOF joints, not per velocity DOF.
    """

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_armature(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class JointDampingWrite(JointParameterWrite):
    """JointDamping overrides in declared order: ``(N, J)``.

    One scalar per joint, including multi-DOF joints, not per velocity DOF.
    """

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_damping(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class JointFrictionLossWrite(JointParameterWrite):
    """JointFrictionLoss overrides in declared order: ``(N, J)``.

    One scalar per joint, including multi-DOF joints, not per velocity DOF.
    """

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_joint_friction_loss(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class ActuatorForceRangeWrite(ParameterOverrideWrite):
    """Actuator force bounds ``[lower, upper]`` in declared order: ``(N, A, 2)``.

    Both bounds must be finite and ordered. Invalid pairs retain previous values.
    Unbounded actuators may acquire bounds; model-unbounded readbacks use infinities.
    """

    selection: ActuatorSelector

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_actuator_force_range(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class LinkPrincipalMomentsWrite(LinkParameterWrite):
    """Absolute principal moments about the COM: ``(N, 3)`` or ``(N, L, 3)``."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_link_principal_moments(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class LinkPrincipalAxesWrite(LinkParameterWrite):
    """Principal-to-link xyzw quaternions: ``(N, 4)`` or ``(N, L, 4)``."""

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_link_principal_axes(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class GeomParameterWrite(ParameterOverrideWrite):
    """Geom parameter targets selected before backend compilation."""

    selection: GeomSelector


@dataclass(frozen=True)
class GeomContactResponseWrite(GeomParameterWrite):
    """GeomContactResponse overrides in declared order: ``(N, 2)`` (str) or ``(N, G, 2)`` (tuple).

    Components are ``[timeconst, dampratio]``; both must be finite and positive.
    Shared physics material slots share values; explicit contact pairs are unaffected.
    """

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_contact_response(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


@dataclass(frozen=True)
class GeomContactImpedanceWrite(GeomParameterWrite):
    """GeomContactImpedance overrides in declared order: ``(N, 5)`` (str) or ``(N, G, 5)`` (tuple).

    Components are ``[d0, dmax, width, middle, power]``. Shared physics material
    slots share values; explicit contact pairs are unaffected.
    Invalid rows retain previous effective values.
    """

    def compile_with(self, compiler: SimWriteCompiler, name: str) -> None:
        compiler.compile_geom_contact_impedance(
            name, self.selection.resolve(compiler.entity_map, context=f"simulator write {name!r}")
        )


class SimWriteCompiler(abc.ABC):
    """Compile named neutral write declarations into an executable program.

    ``compile`` is the only consumer entry point. The ``compile_*`` methods
    are the backend side of the internal dispatch protocol —
    :meth:`SimWrite.compile_with` routes each declaration to its typed hook,
    which records the backend op for the program being compiled. They form a
    backend SPI, not a consumer API.
    """

    @property
    @abc.abstractmethod
    def entity_map(self) -> SceneEntityMap:
        """Scene-owned target routing used while dispatching declarations."""

    def compile(
        self,
        writes: Mapping[str, SimWrite],
        *,
        reset: bool = False,
        reset_overrides: bool = True,
        forward_kinematics: bool = True,
    ) -> WriteProgram:
        """Compile a named write set with fixed execution semantics.

        Dispatches every declaration to its ``compile_*`` hook in order, then
        assembles the program from the recorded ops.

        With ``reset=True``, each execution restores the selected rows' DOF
        state and actuator controls to backend defaults before applying the writes.
        Reset also clears physical parameter overrides according to backend
        semantics unless ``reset_overrides=False``. Kinematic (mocap) bodies retain
        their current position and rotation unless explicitly written. To
        restore the initial pose, write both position and rotation.

        ``forward_kinematics`` controls whether execution refreshes derived
        kinematic state when the compiled program can make it stale.
        """
        self._begin_compile()
        for name, write in writes.items():
            write.compile_with(self, name)
        return self._build_program(reset=reset, reset_overrides=reset_overrides, forward_kinematics=forward_kinematics)

    def _begin_compile(self) -> None:
        """Reset per-compile accumulation before dispatch; default no-op."""

    @abc.abstractmethod
    def _build_program(self, *, reset: bool, reset_overrides: bool, forward_kinematics: bool) -> WriteProgram:
        """Assemble the program from the ops recorded during dispatch."""

    @abc.abstractmethod
    def compile_joint_position(self, name: str, joints: tuple[str, ...]) -> None:
        """Record named one-DOF joint position writes."""

    @abc.abstractmethod
    def compile_joint_velocity(self, name: str, joints: tuple[str, ...]) -> None:
        """Record named one-DOF joint velocity writes."""

    @abc.abstractmethod
    def compile_joint_quaternion(self, name: str, joints: tuple[str, ...]) -> None:
        """Record ball-joint local orientation writes."""

    @abc.abstractmethod
    def compile_joint_angular_velocity(self, name: str, joints: tuple[str, ...]) -> None:
        """Record ball-joint local angular velocity writes."""

    @abc.abstractmethod
    def compile_ctrl_targets(self, name: str, actuators: tuple[str, ...] | None) -> None:
        """Record actuator control targets."""

    @abc.abstractmethod
    def compile_body_position(self, name: str, bodies: str | tuple[str, ...]) -> None:
        """Record floating-body world position writes."""

    @abc.abstractmethod
    def compile_body_rotation(self, name: str, bodies: str | tuple[str, ...]) -> None:
        """Record floating-body world rotation writes."""

    @abc.abstractmethod
    def compile_body_linear_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        """Record floating-body world linear velocity writes."""

    def compile_add_body_linear_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        """Record velocity increments, or reject backends without native support."""
        raise NotImplementedError(f"{type(self).__name__} does not support AddBodyLinearVelocityWrite.")

    @abc.abstractmethod
    def compile_body_angular_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        """Record floating-body world angular velocity writes."""

    @abc.abstractmethod
    def compile_kinematic_body_position(self, name: str, bodies: str | tuple[str, ...]) -> None:
        """Record kinematic-body world position writes."""

    @abc.abstractmethod
    def compile_kinematic_body_rotation(self, name: str, bodies: str | tuple[str, ...]) -> None:
        """Record kinematic-body world rotation writes."""

    def compile_gravity(self, name: str) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support GravityWrite")

    @abc.abstractmethod
    def compile_actuator_kp(self, name: str, actuators: tuple[str, ...]) -> None:
        """Record actuator kp overrides."""

    @abc.abstractmethod
    def compile_actuator_damping(self, name: str, actuators: tuple[str, ...]) -> None:
        """Record actuator damping overrides."""

    def compile_link_external_wrench(self, name: str, links: str | tuple[str, ...]) -> None:
        """Record persistent external wrenches, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support LinkExternalWrenchWrite")

    @abc.abstractmethod
    def compile_link_mass(self, name: str, links: str | tuple[str, ...]) -> None:
        """Record body mass overrides."""

    @abc.abstractmethod
    def compile_link_com(self, name: str, links: str | tuple[str, ...]) -> None:
        """Record body center-of-mass overrides."""

    @abc.abstractmethod
    def compile_geom_friction(self, name: str, geoms: str | tuple[str, ...]) -> None:
        """Record geom friction overrides."""

    @abc.abstractmethod
    def compile_geom_size(self, name: str, geoms: str | tuple[str, ...]) -> None:
        """Record primitive geom size overrides."""

    def compile_geom_pose(self, name: str, geoms: str | tuple[str, ...]) -> None:
        """Record geom-local pose overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support GeomPoseWrite")

    def compile_joint_armature(self, name: str, joints: tuple[str, ...]) -> None:
        """Record joint_armature overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointArmatureWrite")

    def compile_joint_damping(self, name: str, joints: tuple[str, ...]) -> None:
        """Record joint_damping overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointDampingWrite")

    def compile_joint_friction_loss(self, name: str, joints: tuple[str, ...]) -> None:
        """Record joint_friction_loss overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointFrictionLossWrite")

    def compile_actuator_force_range(self, name: str, actuators: tuple[str, ...]) -> None:
        """Record actuator_force_range overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support ActuatorForceRangeWrite")

    def compile_link_principal_moments(self, name: str, links: str | tuple[str, ...]) -> None:
        """Record link_principal_moments overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support LinkPrincipalMomentsWrite")

    def compile_link_principal_axes(self, name: str, links: str | tuple[str, ...]) -> None:
        """Record link_principal_axes overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support LinkPrincipalAxesWrite")

    def compile_geom_contact_response(self, name: str, geoms: str | tuple[str, ...]) -> None:
        """Record geom_contact_response overrides, or reject unsupported backends."""
        raise NotImplementedError(f"{type(self).__name__} does not support GeomContactResponseWrite")

    def compile_geom_contact_impedance(self, name: str, geoms: str | tuple[str, ...]) -> None:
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

        ``env_ids`` selects rows; ``None`` means every row. Reset-before-write
        and derived-state refresh behavior are fixed when the program is compiled.
        """
