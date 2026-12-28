# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomCartesianSelector, GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector, LinkSelectorBase
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector


# Physical parameter queries here read current effective per-world values.
# Import them from this module: same-named queries in ``sim.model`` (and the
# existing ``sim`` facade) describe nominal model metadata, not runtime state.
# Joint selections resolve to concrete names before backend compilation;
# query dataclasses remain immutable, serializable declarations.
@dataclass(frozen=True)
class ReadRef:
    """Anonymous compile-local read identity; never contains simulator handles or logical keys."""

    index: int


@dataclass(frozen=True, kw_only=True)
class SimDataQuery(abc.ABC):
    """Backend-neutral descriptor for one fixed simulator quantity."""

    @abc.abstractmethod
    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        """Dispatch this query to its typed backend compilation method."""


@dataclass(frozen=True, kw_only=True)
class BodyJointQuery(SimDataQuery):
    """Select articulated DOFs, retaining multi-DOF coordinates.

    Strings return ``(N, D)``; tuples retain a body axis ``(N, B, D)``.
    Tuple targets must have equal DOF counts for the queried quantity."""

    selection: BodySelector

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        targets = self.selection.resolve(compiler.entity_map, context=f"Simulator query {self!r}")
        return self.compile_targets(compiler, targets)

    @abc.abstractmethod
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        """Compile resolved engine targets into an anonymous read reference."""


@dataclass(frozen=True, kw_only=True)
class SensorQuery(SimDataQuery):
    """Shared selection resolution for sensor reads."""

    selection: SensorSelector

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        targets = self.selection.resolve(compiler.entity_map, context=f"Simulator query {self!r}")
        return self.compile_targets(compiler, targets)

    @abc.abstractmethod
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        """Compile resolved engine targets into an anonymous read reference."""


@dataclass(frozen=True, kw_only=True)
class SiteQuery(SimDataQuery):
    """Shared selection resolution for site reads."""

    selection: SiteSelector

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        targets = self.selection.resolve(compiler.entity_map, context=f"Simulator query {self!r}")
        return self.compile_targets(compiler, targets)

    @abc.abstractmethod
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        """Compile resolved engine targets into an anonymous read reference."""


@dataclass(frozen=True, kw_only=True)
class GeomQuery(SimDataQuery):
    """Shared selection resolution for geom reads."""

    selection: GeomSelector

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        targets = self.selection.resolve(compiler.entity_map, context=f"Simulator query {self!r}")
        return self.compile_targets(compiler, targets)

    @abc.abstractmethod
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        """Compile resolved engine targets into an anonymous read reference."""


@dataclass(frozen=True, kw_only=True)
class GeomPairQuery(SimDataQuery):
    """Shared selection resolution for geompair reads."""

    selection: GeomPairSelector | GeomCartesianSelector

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        targets = self.selection.resolve(compiler.entity_map, context=f"Simulator query {self!r}")
        return self.compile_targets(compiler, targets)

    @abc.abstractmethod
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[tuple[str, str], ...]) -> ReadRef:
        """Compile resolved engine targets into an anonymous read reference."""


@dataclass(frozen=True, kw_only=True)
class ActuatorQuery(SimDataQuery):
    """Shared selection resolution for actuator reads."""

    selection: ActuatorSelector

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        targets = self.selection.resolve(compiler.entity_map, context=f"Simulator query {self!r}")
        return self.compile_targets(compiler, targets)

    @abc.abstractmethod
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        """Compile resolved engine targets into an anonymous read reference."""


@dataclass(frozen=True, kw_only=True)
class BodyJointPositionQuery(BodyJointQuery):
    """Articulated DOF positions, excluding floating bases; tuple targets stack bodies."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_body_joint_position(targets)


@dataclass(frozen=True, kw_only=True)
class BodyJointVelocityQuery(BodyJointQuery):
    """Articulated DOF velocities, excluding floating bases; tuple targets stack bodies."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_body_joint_velocity(targets)


@dataclass(frozen=True, kw_only=True)
class JointQuery(SimDataQuery):
    """Shared ordered joint selection; each signal defines its supported DOFs.

    Position and velocity reads require single-DOF joints. Effective parameter
    reads retain one scalar per joint, including multi-DOF joints.
    """

    selection: JointSelector

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        targets = self.selection.resolve(compiler.entity_map, context=f"Simulator query {self!r}")
        return self.compile_targets(compiler, targets)

    @abc.abstractmethod
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        """Compile resolved engine targets into an anonymous read reference."""


@dataclass(frozen=True, kw_only=True)
class JointPositionQuery(JointQuery):
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_joints_position(targets)


@dataclass(frozen=True, kw_only=True)
class JointVelocityQuery(JointQuery):
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_joints_velocity(targets)


@dataclass(frozen=True, kw_only=True)
class LinkQuery(SimDataQuery):
    """Link signal target: a string is scalar, a tuple retains the link axis.

    Root selectors and string names resolve to a scalar; tuple names retain
    the target axis, including singleton selections. Cardinality never changes rank.
    """

    selection: LinkSelectorBase

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        targets = self.selection.resolve(compiler.entity_map, context=f"Simulator query {self!r}")
        return self.compile_targets(compiler, targets)

    @abc.abstractmethod
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        """Compile resolved engine targets into an anonymous read reference."""


@dataclass(frozen=True, kw_only=True)
class LinkPositionQuery(LinkQuery):
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_links_position(targets)


@dataclass(frozen=True, kw_only=True)
class LinkQuaternionQuery(LinkQuery):
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_links_quaternion(targets)


@dataclass(frozen=True, kw_only=True)
class LinkLinearVelocityQuery(LinkQuery):
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_links_linear_velocity(targets)


@dataclass(frozen=True, kw_only=True)
class LinkAngularVelocityQuery(LinkQuery):
    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_links_angular_velocity(targets)


@dataclass(frozen=True, kw_only=True)
class LinkNetContactForceQuery(LinkQuery):
    """Net contact forces with the selected scalar or collection link layout."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_links_net_contact_force(targets)


@dataclass(frozen=True, kw_only=True)
class SensorValuesQuery(SensorQuery):
    """Concatenated sensor channels, shape ``(N, channels)`` for str or tuple targets."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_sensor_values(targets)


@dataclass(frozen=True, kw_only=True)
class RaycastCameraImageQuery(SensorQuery):
    """One camera output: scalar ``(N,H,W)`` or world vector ``(N,H,W,3)``.

    Distances are in metres, misses are -1. Points and normals are world-space
    and zero on misses. Pixels are row-major in the optical frame (+X right,
    +Y down, +Z forward). Read-only views are updated by program execution;
    querying never advances physics or forces sensor sampling. This reads the
    backend cache: without native refresh/status support it may still contain
    pre-reset measurements, and -1 cannot distinguish unready from all misses.
    """

    field: str = "depth"

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        if not isinstance(targets, str):
            raise ValueError("Camera selection requires names as a single string.")
        return compiler.compile_raycast_camera_image(targets, self.field)


@dataclass(frozen=True, kw_only=True)
class SitePositionQuery(SiteQuery):
    """World positions in selected site order, shape ``(rows, sites, 3)``."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_site_position(targets)


@dataclass(frozen=True, kw_only=True)
class SiteQuaternionQuery(SiteQuery):
    """World xyzw quaternions in selected site order, shape ``(rows, sites, 4)``."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_site_quaternion(targets)


@dataclass(frozen=True, kw_only=True)
class GeomPositionQuery(GeomQuery):
    """World positions in selected geom order, shape ``(N, 3)`` for a string or ``(N, G, 3)`` for a tuple."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_geom_position(targets)


@dataclass(frozen=True, kw_only=True)
class GeomQuaternionQuery(GeomQuery):
    """World xyzw quaternions in selected geom order, shape ``(N, 4)`` for a string or ``(N, G, 4)`` for a tuple."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_geom_quaternion(targets)


@dataclass(frozen=True, kw_only=True)
class GeomLinearVelocityQuery(GeomQuery):
    """World linear velocities, including rotational contribution.

    Shape is ``(N, 3)`` for a string or ``(N, G, 3)`` for a tuple.
    """

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_geom_linear_velocity(targets)


@dataclass(frozen=True, kw_only=True)
class GeomPairCollidingQuery(GeomPairQuery):
    """Per-pair collision indicator for named geom pairs, shape ``(rows, num_pairs)``.

    Each pair is an ordered 2-tuple of geom names; the output carries 1.0 where
    the two geoms collide in that row and 0.0 otherwise.
    """

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[tuple[str, str], ...]) -> ReadRef:
        return compiler.compile_geom_pair_colliding(targets)


@dataclass(frozen=True, kw_only=True)
class DofPositionQuery(SimDataQuery):
    """Whole canonical DOF position space (includes floating bases)."""

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        return compiler.compile_dof_position()


@dataclass(frozen=True, kw_only=True)
class DofVelocityQuery(SimDataQuery):
    """Whole canonical DOF velocity space (includes floating bases)."""

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        return compiler.compile_dof_velocity()


@dataclass(frozen=True, kw_only=True)
class ActuatorCtrlQuery(ActuatorQuery):
    """Actuator controls selected explicitly through an actuator selector."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_actuator_ctrl(targets)


class OverrideParameterQuery(SimDataQuery):
    """Read an overridable parameter's effective value, including its default.

    Values remain valid until parameter overrides change or worlds are reset.
    Native mutations outside compiled writes require explicit invalidation.
    """


@dataclass(frozen=True, kw_only=True)
class GravityQuery(OverrideParameterQuery):
    """Effective world gravity in m/s², shape (N, 3)."""

    def compile_with(self, compiler: SimDataQueryCompiler) -> ReadRef:
        return compiler.compile_gravity()


@dataclass(frozen=True, kw_only=True)
class ActuatorKpQuery(ActuatorQuery, OverrideParameterQuery):
    """Effective per-world actuator proportional gains, shape ``(N, A)``.

    Targets retain declaration order; reads include current simulator overrides.
    Import from ``sim.read``; same-named ``sim.model`` queries return nominal metadata.
    """

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_actuator_kp(targets)


@dataclass(frozen=True, kw_only=True)
class ActuatorDampingQuery(ActuatorQuery, OverrideParameterQuery):
    """Effective per-world actuator damping, shape ``(N, A)``.

    Targets retain declaration order; reads include current simulator overrides.
    Import from ``sim.read``; same-named ``sim.model`` queries return nominal metadata.
    """

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_actuator_damping(targets)


@dataclass(frozen=True, kw_only=True)
class GeomSizeQuery(GeomQuery, OverrideParameterQuery):
    """Effective primitive sizes in GeomSizeWrite order, shape ``(N, 3)`` or ``(N, G, 3)``."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_geom_size(targets)


@dataclass(frozen=True, kw_only=True)
class GeomFrictionQuery(GeomQuery, OverrideParameterQuery):
    """Effective sliding, torsional and rolling friction, shape ``(N, 3)`` or ``(N, G, 3)``.

    Targets retain declaration order; reads include current simulator overrides.
    Import from ``sim.read``; same-named ``sim.model`` queries return nominal metadata.
    """

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_geom_friction(targets)


@dataclass(frozen=True, kw_only=True)
class LinkMassQuery(LinkQuery, OverrideParameterQuery):
    """Effective per-world link masses, shape ``(N,)`` or ``(N, L)``.

    Targets retain declaration order; reads include current simulator overrides.
    Import from ``sim.read``; same-named ``sim.model`` queries return nominal metadata.
    """

    selection: LinkSelector

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_link_mass(targets)


@dataclass(frozen=True, kw_only=True)
class LinkCenterOfMassQuery(LinkQuery, OverrideParameterQuery):
    """Effective link-local centers of mass, shape ``(N, 3)`` or ``(N, L, 3)``.

    Targets retain declaration order; reads include current simulator overrides.
    Import from ``sim.read``; same-named ``sim.model`` queries return nominal metadata.
    """

    selection: LinkSelector

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_link_center_of_mass(targets)


@dataclass(frozen=True, kw_only=True)
class JointArmatureQuery(JointQuery, OverrideParameterQuery):
    """Effective per-world joint_armature values: ``(N, J)``. One scalar per joint, including multi-DOF joints."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_joint_armature(targets)


@dataclass(frozen=True, kw_only=True)
class JointDampingQuery(JointQuery, OverrideParameterQuery):
    """Effective per-world joint_damping values: ``(N, J)``. One scalar per joint, including multi-DOF joints."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_joint_damping(targets)


@dataclass(frozen=True, kw_only=True)
class JointFrictionLossQuery(JointQuery, OverrideParameterQuery):
    """Effective per-world joint_friction_loss values: ``(N, J)``. One scalar per joint, including multi-DOF joints."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_joint_friction_loss(targets)


@dataclass(frozen=True, kw_only=True)
class ActuatorForceRangeQuery(ActuatorQuery, OverrideParameterQuery):
    """Effective per-world actuator_force_range values: ``(N, A, 2)``."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: tuple[str, ...]) -> ReadRef:
        return compiler.compile_actuator_force_range(targets)


@dataclass(frozen=True, kw_only=True)
class LinkInertiaQuery(LinkQuery, OverrideParameterQuery):
    """Effective per-world link inertia: ``(N, 6)`` or ``(N, L, 6)``.

    Absolute ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]``, link-local about the current COM.
    """

    selection: LinkSelector

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_link_inertia(targets)


@dataclass(frozen=True, kw_only=True)
class LinkPrincipalMomentsQuery(LinkQuery, OverrideParameterQuery):
    """Effective principal moments in stored order about the effective COM, shape (N, 3) or (N, L, 3)."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_link_principal_moments(targets)


@dataclass(frozen=True, kw_only=True)
class LinkPrincipalAxesQuery(LinkQuery, OverrideParameterQuery):
    """Effective principal-to-link xyzw quaternions in stored sign, shape (N, 4) or (N, L, 4)."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_link_principal_axes(targets)


@dataclass(frozen=True, kw_only=True)
class GeomContactResponseQuery(GeomQuery, OverrideParameterQuery):
    """Effective per-world geom_contact_response values: ``(N, 2)`` or ``(N, G, 2)``."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_geom_contact_response(targets)


@dataclass(frozen=True, kw_only=True)
class GeomContactImpedanceQuery(GeomQuery, OverrideParameterQuery):
    """Effective per-world geom_contact_impedance values: ``(N, 5)`` or ``(N, G, 5)``."""

    def compile_targets(self, compiler: SimDataQueryCompiler, targets: str | tuple[str, ...]) -> ReadRef:
        return compiler.compile_geom_contact_impedance(targets)


class SimDataQueryCompiler(abc.ABC):
    """Compile neutral simulator-data queries into one backend read program."""

    @property
    @abc.abstractmethod
    def entity_map(self) -> SceneEntityMap:
        """Backend-owned scene routing used during typed query dispatch."""

    def compile(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        """Compile every named query through its typed backend hook.

        Args:
            queries: Simulator-data queries keyed by their logical read names.

        Returns:
            The executable backend read program.
        """
        self._begin_compile()
        compiled: list[tuple[SimDataQuery, ReadRef]] = []
        bindings: dict[str, ReadRef] = {}
        for name, query in queries.items():
            ref = next((ref for existing, ref in compiled if existing == query), None)
            if ref is None:
                try:
                    ref = query.compile_with(self)
                except (TypeError, ValueError, KeyError, NotImplementedError) as error:
                    message = error.args[0] if isinstance(error, KeyError) else str(error)
                    raise type(error)(f"Simulator query {name!r}: {message}") from error
                compiled.append((query, ref))
            bindings[name] = ref
        return self._build_program(queries, bindings)

    def _begin_compile(self) -> None:
        """Reset per-compile accumulation before dispatch; default no-op."""

    @abc.abstractmethod
    def _build_program(self, queries: Mapping[str, SimDataQuery], bindings: Mapping[str, ReadRef]) -> ReadProgram:
        """Assemble the read program from values recorded during dispatch.

        Returns:
            The executable backend read program.
        """

    @abc.abstractmethod
    def compile_body_joint_position(self, body: str | tuple[str, ...]) -> ReadRef:
        """Compile articulated position DOFs for one body, excluding its floating base.

        Args:
            body: One body name or ordered, equal-width body names to stack.
        """

    @abc.abstractmethod
    def compile_body_joint_velocity(self, body: str | tuple[str, ...]) -> ReadRef:
        """Compile articulated velocity DOFs for one body, excluding its floating base.

        Args:
            body: One body name or ordered, equal-width body names to stack.
        """

    @abc.abstractmethod
    def compile_joints_position(self, joints: tuple[str, ...]) -> ReadRef:
        """Compile positions for an ordered set of one-DOF joints.

        Args:
            joints: Ordered joint names to read.
        """

    @abc.abstractmethod
    def compile_joints_velocity(self, joints: tuple[str, ...]) -> ReadRef:
        """Compile velocities for an ordered set of one-DOF joints.

        Args:
            joints: Ordered joint names to read.
        """

    @abc.abstractmethod
    def compile_links_position(self, links: str | tuple[str, ...]) -> ReadRef:
        """Compile world positions for one link or an ordered link batch.

        Args:
            links: One link name or an ordered tuple of link names.
        """

    @abc.abstractmethod
    def compile_links_quaternion(self, links: str | tuple[str, ...]) -> ReadRef:
        """Compile world quaternions for one link or an ordered link batch.

        Args:
            links: One link name or an ordered tuple of link names.
        """

    @abc.abstractmethod
    def compile_links_linear_velocity(self, links: str | tuple[str, ...]) -> ReadRef:
        """Compile world linear velocities for one link or an ordered link batch.

        Args:
            links: One link name or an ordered tuple of link names.
        """

    @abc.abstractmethod
    def compile_links_angular_velocity(self, links: str | tuple[str, ...]) -> ReadRef:
        """Compile world angular velocities for one link or an ordered link batch.

        Args:
            links: One link name or an ordered tuple of link names.
        """

    @abc.abstractmethod
    def compile_links_net_contact_force(self, links: str | tuple[str, ...]) -> ReadRef:
        """Compile net contact-force vectors for one link or an ordered link batch.

        Args:
            links: One link name or an ordered tuple of link names.
        """

    @abc.abstractmethod
    def compile_sensor_values(self, sensors: str | tuple[str, ...]) -> ReadRef:
        """Compile concatenated values for an ordered set of sensors.

        Args:
            sensors: One sensor name or ordered names; channels are concatenated.
        """

    def compile_actuator_kp(self, actuators: tuple[str, ...]) -> ReadRef:
        """Compile effective physical parameters in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support ActuatorKpQuery")

    def compile_actuator_damping(self, actuators: tuple[str, ...]) -> ReadRef:
        """Compile effective physical parameters in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support ActuatorDampingQuery")

    def compile_gravity(self) -> ReadRef:
        raise NotImplementedError(f"{type(self).__name__} does not support GravityQuery")

    def compile_geom_size(self, geoms: str | tuple[str, ...]) -> ReadRef:
        """Compile effective primitive dimensions in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support GeomSizeQuery")

    def compile_geom_friction(self, geoms: str | tuple[str, ...]) -> ReadRef:
        """Compile effective physical parameters in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support GeomFrictionQuery")

    def compile_link_mass(self, links: str | tuple[str, ...]) -> ReadRef:
        """Compile effective physical parameters in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support LinkMassQuery")

    def compile_link_center_of_mass(self, links: str | tuple[str, ...]) -> ReadRef:
        """Compile effective physical parameters in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support LinkCenterOfMassQuery")

    def compile_raycast_camera_image(self, sensor: str, field: str) -> ReadRef:
        """Compile a camera image field; unsupported backends fail explicitly."""
        raise NotImplementedError(f"{type(self).__name__} does not support raycast camera images")

    @abc.abstractmethod
    def compile_site_position(self, sites: tuple[str, ...]) -> ReadRef:
        """Compile world position values in selected site order, retaining the target axis.

        Args:
            sites: Ordered engine site names to read.
        """

    @abc.abstractmethod
    def compile_site_quaternion(self, sites: tuple[str, ...]) -> ReadRef:
        """Compile world quaternion values in selected site order, retaining the target axis.

        Args:
            sites: Ordered engine site names to read.
        """

    @abc.abstractmethod
    def compile_geom_position(self, geoms: str | tuple[str, ...]) -> ReadRef:
        """Compile world position values in selected geom order; only tuple targets retain the target axis.

        Args:
            geoms: One engine geom name or an ordered tuple of names.
        """

    @abc.abstractmethod
    def compile_geom_quaternion(self, geoms: str | tuple[str, ...]) -> ReadRef:
        """Compile world quaternion values in selected geom order; only tuple targets retain the target axis.

        Args:
            geoms: One engine geom name or an ordered tuple of names.
        """

    @abc.abstractmethod
    def compile_geom_linear_velocity(self, geoms: str | tuple[str, ...]) -> ReadRef:
        """Compile world linear velocity values in selected geom order; only tuple targets retain the target axis.

        Args:
            geoms: One engine geom name or an ordered tuple of names.
        """

    @abc.abstractmethod
    def compile_geom_pair_colliding(self, pairs: tuple[tuple[str, str], ...]) -> ReadRef:
        """Compile collision indicators for ordered geometry pairs.

        Args:
            pairs: Ordered pairs of geometry names to test for collision.
        """

    @abc.abstractmethod
    def compile_dof_position(self) -> ReadRef:
        """Compile the complete canonical DOF-position vector."""

    @abc.abstractmethod
    def compile_dof_velocity(self) -> ReadRef:
        """Compile the complete canonical DOF-velocity vector."""

    @abc.abstractmethod
    def compile_actuator_ctrl(self, actuators: tuple[str, ...] | None = None) -> ReadRef:
        """Compile selected controls, or the complete canonical actuator vector.

        Args:
            actuators: Exact engine names in output order; None selects all.
        """

    def compile_joint_armature(self, joints: tuple[str, ...]) -> ReadRef:
        """Compile joint_armature values in declared order."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointArmatureQuery")

    def compile_joint_damping(self, joints: tuple[str, ...]) -> ReadRef:
        """Compile joint_damping values in declared order."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointDampingQuery")

    def compile_joint_friction_loss(self, joints: tuple[str, ...]) -> ReadRef:
        """Compile joint_friction_loss values in declared order."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointFrictionLossQuery")

    def compile_actuator_force_range(self, actuators: tuple[str, ...]) -> ReadRef:
        """Compile actuator_force_range values in declared order."""
        raise NotImplementedError(f"{type(self).__name__} does not support ActuatorForceRangeQuery")

    def compile_link_inertia(self, links: str | tuple[str, ...]) -> ReadRef:
        """Compile link_inertia values in declared order."""
        raise NotImplementedError(f"{type(self).__name__} does not support LinkInertiaQuery")

    def compile_link_principal_moments(self, links: str | tuple[str, ...]) -> ReadRef:
        raise NotImplementedError(f"{type(self).__name__} does not support LinkPrincipalMomentsQuery")

    def compile_link_principal_axes(self, links: str | tuple[str, ...]) -> ReadRef:
        raise NotImplementedError(f"{type(self).__name__} does not support LinkPrincipalAxesQuery")

    def compile_geom_contact_response(self, geoms: str | tuple[str, ...]) -> ReadRef:
        """Compile geom_contact_response values in declared order."""
        raise NotImplementedError(f"{type(self).__name__} does not support GeomContactResponseQuery")

    def compile_geom_contact_impedance(self, geoms: str | tuple[str, ...]) -> ReadRef:
        """Compile geom_contact_impedance values in declared order."""
        raise NotImplementedError(f"{type(self).__name__} does not support GeomContactImpedanceQuery")


class ReadProgram(abc.ABC):
    """One backend's compiled executable physical read program.

    Built once by :meth:`SimBackend.compile_reads` from the complete
    declared query set and executed many times. The program owns its physical
    memory planning: equal declared queries are collapsed onto shared storage
    while every declared key stays servable, the authoritative arena is
    private, ``execute`` is the only writer, and consumers read only through
    the stable read-only logical views the program serves.

    Effective parameter snapshots contain actual backend readbacks, not requested
    write values. Compiled parameter writes and resets invalidate selected rows;
    each reader refreshes its own snapshot on its next execution. Dynamic state
    remains live on every execution. Native mutations outside compiled writes
    require ``SimBackend.invalidate_effective_parameters`` before the next read.
    """

    @property
    @abc.abstractmethod
    def arena_bytes(self) -> int:
        """Size of the program's authoritative destination storage in bytes."""

    @property
    @abc.abstractmethod
    def keys(self) -> tuple[str, ...]:
        """Every served declared query key, including aliases of shared storage."""

    @abc.abstractmethod
    def query(self, key: str) -> SimDataQuery:
        """Return the original immutable declaration served under ``key``."""

    @abc.abstractmethod
    def view(self, key: str) -> torch.Tensor:
        """Return the stable read-only logical view for one declared query key.

        The float32 tensor has a leading batch dimension and the query's
        declared trailing shape. It aliases the program's published snapshot
        and stays valid for the program's lifetime. Only :meth:`execute`
        refreshes this snapshot.
        """

    def __getitem__(self, key: str) -> torch.Tensor:
        """Read :meth:`view` by key — the canonical env-facing read spelling."""
        if not isinstance(key, str):
            raise TypeError(f"Simulator query keys must be strings, got {type(key).__name__}.")
        return self.view(key)

    @abc.abstractmethod
    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        """Refresh the authoritative arena — the full batch, or selected rows.

        ``env_ids`` is either ``None`` (full batch) or a one-dimensional
        integer tensor of unique, in-bounds row indices. The caller validates
        device-resident indices so backends need not transfer them to the host.
        Unselected rows keep their last published values.
        """
