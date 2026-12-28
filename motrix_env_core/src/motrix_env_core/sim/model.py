# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""The typed model surface, declared model-metadata queries, and dispatch.

The model stores only declared numerical facts and scene routing; query
classes declare environment-owned metadata lookups and the compiler dispatches
them through direct typed hooks. Runtime behavior lives in ``sim.backend``.

Naming convention for query targets: ``Link*`` types address rigid links;
``Body*`` types address body trees by their root names. Numerical queries
preserve scalar or collection target layout; structural queries explicitly
require scalar targets. Backend mappings remain backend-private.
"""

from __future__ import annotations

import abc
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeAlias, TypeVar

import torch

from motrix_env_core.math.kinematics import KinematicTree
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.terrain import HeightFieldGrid

if TYPE_CHECKING:
    from motrix_env_core.config.scene.base import SceneCfg


class ActuatorType(str, Enum):
    """Supported actuator control semantics."""

    POSITION = "position"
    VELOCITY = "velocity"
    MOTOR = "motor"
    GENERAL = "general"
    ADHESION = "adhesion"


GeomType: TypeAlias = Literal[
    "sphere",
    "capsule",
    "cylinder",
    "box",
    "ellipsoid",
    "plane",
    "infinite_plane",
    "mesh",
    "height_field",
]


@dataclass(frozen=True)
class GeomSpec:
    """Nominal geometry metadata, unaffected by per-environment overrides.

    Primitive sizes use three components: sphere ``(radius, 0, 0)``, capsule
    and cylinder ``(radius, half_height, 0)``, box half-extents, and ellipsoid
    radii. Plane uses two half-extents; mesh/height-field sizes are not
    runtime-resizable primitive dimensions.
    """

    size: tuple[float, ...] | None
    local_pose: tuple[float, ...] | None
    geom_type: GeomType


@dataclass(frozen=True)
class SimModel:
    """Declared numerical facts and borrowed backend-owned scene routing."""

    entity_map: SceneEntityMap
    query_values: Mapping[ModelQuery, Any]


DeclarationValue = TypeVar("DeclarationValue")
QueryValue = TypeVar("QueryValue")


@dataclass(frozen=True)
class SimModelDeclaration(ABC, Generic[DeclarationValue]):
    """Immutable model-only declaration resolved once during term construction."""

    @abstractmethod
    def resolve(self, model: SimModel, *, context: str) -> DeclarationValue:
        """Select model metadata without adding an environment dimension."""


class ModelQuery(SimModelDeclaration[QueryValue], abc.ABC):
    """Immutable, hashable declaration of a static model-metadata result.

    Concrete queries use frozen dataclasses: equality includes their type and
    ordered selectors, allowing separately constructed equal inputs to share data.
    ``resolve`` borrows the value that ``compile_with`` produced before compilation.
    """

    def resolve(self, model: SimModel, *, context: str) -> QueryValue:
        """Borrow the precompiled value of an equal typed declaration."""
        try:
            return model.query_values[self]
        except KeyError as error:
            raise KeyError(f"{context}: model query {self!r} was not declared before compilation.") from error

    @abc.abstractmethod
    def compile_with(self, compiler: SimModelCompiler) -> QueryValue:
        """Return this declaration's value through its typed compiler hook."""


@dataclass(frozen=True)
class GeomSpecsQuery(ModelQuery[dict[str, GeomSpec]]):
    """Selected ``GeomSpec`` values keyed by geom name."""

    selection: GeomSelector

    def compile_with(self, compiler: SimModelCompiler) -> dict[str, GeomSpec]:
        names = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_geom_specs(names)


def _geom_parameter(
    compiler: SimModelCompiler, selection: GeomSelector, field: Literal["size", "local_pose"]
) -> torch.Tensor:
    names = selection.resolve(compiler.entity_map, context=f"Geom {field} query {selection!r}")
    specs = compiler.compile_geom_specs(names)
    rows = []
    for name in (names,) if isinstance(names, str) else names:
        spec = specs[name]
        if field == "size":
            if spec.geom_type not in ("sphere", "capsule", "cylinder", "box", "ellipsoid"):
                raise ValueError(f"Geom {name!r} ({spec.geom_type}) has no resizable primitive size.")
            value = spec.size
        else:
            value = spec.local_pose
        if value is None:
            raise ValueError(f"Geom {name!r} has no nominal {field}.")
        rows.append(value)
    return torch.tensor(rows[0] if isinstance(names, str) else rows, dtype=torch.float32)


@dataclass(frozen=True)
class GeomSizeQuery(ModelQuery[torch.Tensor]):
    """Nominal primitive sizes in GeomSizeWrite order, shape ``(3,)`` or ``(G, 3)``."""

    selection: GeomSelector

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        return _geom_parameter(compiler, self.selection, "size")


@dataclass(frozen=True)
class GeomLocalPoseQuery(ModelQuery[torch.Tensor]):
    """Nominal parent-local xyz + xyzw poses, shape ``(7,)`` or ``(G, 7)``."""

    selection: GeomSelector

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        return _geom_parameter(compiler, self.selection, "local_pose")


@dataclass(frozen=True)
class BodyJointNamesQuery(ModelQuery[tuple[str, ...]]):
    """Ordered ``tuple[str, ...]`` of one body tree's named joints.

    The selector names the engine body-tree root. Floating bases are
    excluded; multi-DOF joints are rejected. This order matches the columns
    of ``BodyJointPositionQuery`` and ``BodyJointVelocityQuery``.
    """

    selection: BodySelector

    def compile_with(self, compiler: SimModelCompiler) -> tuple[str, ...]:
        body = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        if not isinstance(body, str):
            raise ValueError(f"Model query {self!r}: body selection requires names as a single string.")
        return compiler.compile_body_joint_names(body)


@dataclass(frozen=True)
class BodyJointPositionLimitsQuery(ModelQuery[torch.Tensor]):
    """Float32 [lower, upper] bounds, shape ``(D, 2)`` or ``(B, D, 2)`` in body joint-DOF order.

    Tuple targets require equal position-DOF counts across bodies.
    """

    selection: BodySelector

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        body = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_body_joint_position_limits(body)


@dataclass(frozen=True)
class KinematicTreeQuery(ModelQuery[KinematicTree]):
    """Differentiable :class:`~motrix_env_core.math.kinematics.KinematicTree` of one body tree.

    The selector names the body tree root; the tree's root row takes the
    floating-base state and ``tree.joint_names`` gives the q-vector order
    (the backend's own joint order, like every other body-scoped query —
    resolve joints by name). The resolved value is backend-neutral torch
    data, so consumers such as MBRL task models never touch a simulator.
    """

    selection: BodySelector

    def compile_with(self, compiler: SimModelCompiler) -> KinematicTree:
        body = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        if not isinstance(body, str):
            raise ValueError(f"Model query {self!r}: body selection requires names as a single string.")
        return compiler.compile_kinematic_tree(body)


@dataclass(frozen=True)
class DofPositionLimitsQuery(ModelQuery[torch.Tensor]):
    """Float32 [lower, upper] bounds, shape (D, 2), in global DOF-position order."""

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        return compiler.compile_dof_position_limits()


@dataclass(frozen=True)
class ActuatorKpQuery(ModelQuery[torch.Tensor]):
    """Nominal position gains, shape (A,), in selected actuator order."""

    selection: ActuatorSelector = ActuatorSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        actuators = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_actuator_kp(actuators)


@dataclass(frozen=True)
class ActuatorDampingQuery(ModelQuery[torch.Tensor]):
    """Nominal damping gains, shape (A,), in selected actuator order."""

    selection: ActuatorSelector = ActuatorSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        actuators = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_actuator_damping(actuators)


@dataclass(frozen=True)
class ActuatorControlRangeQuery(ModelQuery[torch.Tensor]):
    """Nominal control bounds (A, 2); absent bounds become [-inf, inf]."""

    selection: ActuatorSelector = ActuatorSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        actuators = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_actuator_control_range(actuators)


@dataclass(frozen=True)
class ActuatorForceRangeQuery(ModelQuery[torch.Tensor]):
    """Nominal force bounds (A, 2); absent bounds become [-inf, inf]."""

    selection: ActuatorSelector = ActuatorSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        actuators = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_actuator_force_range(actuators)


@dataclass(frozen=True)
class ActuatorTypeQuery(ModelQuery[tuple[ActuatorType, ...]]):
    """Structural actuator control types in selected actuator order."""

    selection: ActuatorSelector = ActuatorSelector()

    def compile_with(self, compiler: SimModelCompiler) -> tuple[ActuatorType, ...]:
        actuators = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_actuator_types(actuators)


@dataclass(frozen=True)
class TerrainHeightQuery(ModelQuery[HeightFieldGrid]):
    """Shared terrain-height grid of a horizontal plane or aligned height field.

    The backend selects the representation from the geom type. Only a string
    target is supported; tuple selections are rejected. The compiled grid
    uses float64 tensors and is not environment-batched. Terrain must
    be static with no parent transform: the MotrixSim implementation treats
    ``geom.local_pose`` as world coordinates, requiring identity local rotation
    for height fields and a horizontal normal for planes.
    """

    selection: GeomSelector

    def compile_with(self, compiler: SimModelCompiler) -> HeightFieldGrid:
        geom = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        if not isinstance(geom, str):
            raise ValueError(f"Model query {self!r}: terrain selection requires names as a single string.")
        return compiler.compile_terrain_height(geom)


@dataclass(frozen=True)
class LinkMassQuery(ModelQuery[torch.Tensor]):
    """Float32 nominal masses, shape ``()`` for a name or ``(L,)`` for a tuple."""

    selection: LinkSelector

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        targets = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_link_mass(targets)


@dataclass(frozen=True)
class LinkCenterOfMassQuery(ModelQuery[torch.Tensor]):
    """Float32 nominal COM offsets, shape ``(3,)`` or ``(L, 3)``."""

    selection: LinkSelector

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        targets = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_link_center_of_mass(targets)


@dataclass(frozen=True)
class GeomFrictionQuery(ModelQuery[torch.Tensor]):
    """Float32 nominal friction parameters, shape ``(3,)`` or ``(G, 3)``."""

    selection: GeomSelector

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        geom = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_geom_friction(geom)


@dataclass(frozen=True)
class JointArmatureQuery(ModelQuery[torch.Tensor]):
    """Nominal joint_armature values: ``(J,)``. One scalar per joint, including multi-DOF joints."""

    selection: JointSelector = JointSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        joints = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_joint_armature(joints)


@dataclass(frozen=True)
class JointDampingQuery(ModelQuery[torch.Tensor]):
    """Nominal joint_damping values: ``(J,)``. One scalar per joint, including multi-DOF joints."""

    selection: JointSelector = JointSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        joints = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_joint_damping(joints)


@dataclass(frozen=True)
class JointFrictionLossQuery(ModelQuery[torch.Tensor]):
    """Nominal joint_friction_loss values: ``(J,)``. One scalar per joint, including multi-DOF joints."""

    selection: JointSelector = JointSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        joints = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_joint_friction_loss(joints)


@dataclass(frozen=True)
class LinkInertiaQuery(ModelQuery[torch.Tensor]):
    """Nominal link inertia: ``(6,)`` for a name or ``(L, 6)`` for a tuple.

    Absolute ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]``, link-local about the nominal COM.
    """

    selection: LinkSelector = LinkSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        links = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_link_inertia(links)


@dataclass(frozen=True)
class GeomContactResponseQuery(ModelQuery[torch.Tensor]):
    """Nominal geom_contact_response values: ``(2,)`` or ``(G, 2)``."""

    selection: GeomSelector = GeomSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        geoms = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_geom_contact_response(geoms)


@dataclass(frozen=True)
class GeomContactImpedanceQuery(ModelQuery[torch.Tensor]):
    """Nominal geom_contact_impedance values: ``(5,)`` or ``(G, 5)``."""

    selection: GeomSelector = GeomSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        geoms = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_geom_contact_impedance(geoms)


@dataclass(frozen=True)
class GravityQuery(ModelQuery[torch.Tensor]):
    """Compiled world gravity in m/s², shape (3,)."""

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        return compiler.compile_gravity()


@dataclass(frozen=True)
class InitialDofPositionQuery(ModelQuery[torch.Tensor]):
    """Initial canonical DOF-position snapshot."""

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        return compiler.compile_initial_dof_position()


@dataclass(frozen=True)
class InitialBasePositionQuery(ModelQuery[torch.Tensor]):
    """Initial base world position, shape ``(3,)`` or ``(B, 3)``."""

    selection: BodySelector = BodySelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        body = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_initial_base_position(body)


@dataclass(frozen=True)
class InitialBaseQuaternionQuery(ModelQuery[torch.Tensor]):
    """Initial base world xyzw quaternion, shape ``(4,)`` or ``(B, 4)``."""

    selection: BodySelector = BodySelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        body = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_initial_base_quaternion(body)


@dataclass(frozen=True)
class InitialBodyJointPositionQuery(ModelQuery[torch.Tensor]):
    """Initial joint coordinates excluding the base, shape ``(D,)`` or ``(B, D)``.

    Tuple targets require equal position-DOF counts across bodies.
    """

    selection: BodySelector = BodySelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        body = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_initial_body_joint_position(body)


@dataclass(frozen=True)
class InitialJointPositionQuery(ModelQuery[torch.Tensor]):
    """Selected single-DOF init-key-pose positions, shape (J,)."""

    selection: JointSelector = JointSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        joints = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_initial_joint_position(joints)


@dataclass(frozen=True)
class JointPositionLimitsQuery(ModelQuery[torch.Tensor]):
    """Selected single-DOF position bounds, shape (J, 2), as [lower, upper]."""

    selection: JointSelector = JointSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        joints = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_joint_position_limits(joints)


@dataclass(frozen=True)
class ActuatorJointPositionQuery(ModelQuery[torch.Tensor]):
    """Selected actuator joint positions from the named key pose."""

    selection: ActuatorSelector = ActuatorSelector()
    key_pose: str = "default"

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        actuators = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_actuator_joint_position(actuators, self.key_pose)


@dataclass(frozen=True)
class InitialLinkQuaternionQuery(ModelQuery[torch.Tensor]):
    """Initial world FK xyzw quaternions, shape ``(4,)`` or ``(L, 4)``."""

    selection: LinkSelector = LinkSelector()

    def compile_with(self, compiler: SimModelCompiler) -> torch.Tensor:
        links = self.selection.resolve(compiler.entity_map, context=f"Model query {self!r}")
        return compiler.compile_initial_link_quaternion(links)


class SimModelCompiler(abc.ABC):
    """Compile only explicitly declared model facts, keyed by public declaration."""

    @property
    @abc.abstractmethod
    def entity_map(self) -> SceneEntityMap:
        """Borrow the backend's scene routing, independent of numerical facts."""

    def compile(self, scene: SceneCfg, queries: Iterable[ModelQuery]) -> SimModel:
        """Preserve public declarations and compile each distinct declaration once."""
        self._begin_compile(scene)
        values = {query: query.compile_with(self) for query in dict.fromkeys(queries)}
        return SimModel(entity_map=self.entity_map, query_values=values)

    def _begin_compile(self, scene: SceneCfg) -> None:
        """Prepare optional backend-private scene data and per-compile caches."""

    def compile_geom_specs(self, geom_names: str | tuple[str, ...]) -> dict[str, GeomSpec]:
        """Return geom specs in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_geom_specs")

    def compile_terrain_height(self, geom: str) -> HeightFieldGrid:
        """Return terrain height in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_terrain_height")

    def compile_body_joint_names(self, body: str) -> tuple[str, ...]:
        """Return body joint names in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_body_joint_names")

    def compile_body_joint_position_limits(self, body: str | tuple[str, ...]) -> torch.Tensor:
        """Return bounds ``(D, 2)`` or ``(B, D, 2)``; tuple targets require equal DOF counts."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_body_joint_position_limits")

    def compile_kinematic_tree(self, body: str) -> KinematicTree:
        """Return a CPU kinematic tree; consumers own execution-device placement."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_kinematic_tree")

    def compile_gravity(self) -> torch.Tensor:
        raise NotImplementedError(f"{type(self).__name__} does not support nominal gravity")

    def compile_dof_position_limits(self) -> torch.Tensor:
        """Return float32 [lower, upper] bounds, shape (D, 2), in global DOF-position order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_dof_position_limits")

    def compile_actuator_kp(self, actuator_names: tuple[str, ...]) -> torch.Tensor:
        """Return actuator kp in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_actuator_kp")

    def compile_actuator_damping(self, actuator_names: tuple[str, ...]) -> torch.Tensor:
        """Return actuator damping in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_actuator_damping")

    def compile_link_mass(self, links: str | tuple[str, ...]) -> torch.Tensor:
        """Return link mass in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_link_mass")

    def compile_link_center_of_mass(self, links: str | tuple[str, ...]) -> torch.Tensor:
        """Return link center of mass in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_link_center_of_mass")

    def compile_geom_friction(self, geoms: str | tuple[str, ...]) -> torch.Tensor:
        """Return geom friction in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_geom_friction")

    def compile_joint_armature(self, joints: tuple[str, ...]) -> torch.Tensor:
        """Return joint armature in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_joint_armature")

    def compile_joint_damping(self, joints: tuple[str, ...]) -> torch.Tensor:
        """Return joint damping in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_joint_damping")

    def compile_joint_friction_loss(self, joints: tuple[str, ...]) -> torch.Tensor:
        """Return joint friction loss in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_joint_friction_loss")

    def compile_actuator_control_range(self, actuators: tuple[str, ...]) -> torch.Tensor:
        """Return actuator control range in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_actuator_control_range")

    def compile_actuator_types(self, actuators: tuple[str, ...]) -> tuple[ActuatorType, ...]:
        """Return actuator types in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_actuator_types")

    def compile_actuator_force_range(self, actuators: tuple[str, ...]) -> torch.Tensor:
        """Return actuator force range in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_actuator_force_range")

    def compile_link_inertia(self, links: str | tuple[str, ...]) -> torch.Tensor:
        """Return link inertia in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_link_inertia")

    def compile_geom_contact_response(self, geoms: str | tuple[str, ...]) -> torch.Tensor:
        """Return geom contact response in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_geom_contact_response")

    def compile_geom_contact_impedance(self, geoms: str | tuple[str, ...]) -> torch.Tensor:
        """Return geom contact impedance in declared target order."""
        raise NotImplementedError(f"{type(self).__name__} does not support compile_geom_contact_impedance")

    def compile_initial_dof_position(self) -> torch.Tensor:
        """Initial canonical DOF-position snapshot."""
        raise NotImplementedError(f"{type(self).__name__} does not support InitialDofPositionQuery")

    def compile_initial_base_position(self, body: str | tuple[str, ...]) -> torch.Tensor:
        """Initial base world position, shape ``(3,)`` or ``(B, 3)``."""
        raise NotImplementedError(f"{type(self).__name__} does not support InitialBasePositionQuery")

    def compile_initial_base_quaternion(self, body: str | tuple[str, ...]) -> torch.Tensor:
        """Initial base world xyzw quaternion, shape ``(4,)`` or ``(B, 4)``."""
        raise NotImplementedError(f"{type(self).__name__} does not support InitialBaseQuaternionQuery")

    def compile_initial_body_joint_position(self, body: str | tuple[str, ...]) -> torch.Tensor:
        """Initial joint coordinates excluding the base, shape ``(D,)`` or ``(B, D)``.

        Tuple targets require equal position-DOF counts across bodies.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support InitialBodyJointPositionQuery")

    def compile_initial_joint_position(self, joints: tuple[str, ...]) -> torch.Tensor:
        """Selected single-DOF init-key-pose positions, shape (J,)."""
        raise NotImplementedError(f"{type(self).__name__} does not support InitialJointPositionQuery")

    def compile_joint_position_limits(self, joints: tuple[str, ...]) -> torch.Tensor:
        """Selected single-DOF position bounds, shape (J, 2), as [lower, upper]."""
        raise NotImplementedError(f"{type(self).__name__} does not support JointPositionLimitsQuery")

    def compile_actuator_joint_position(self, actuators: tuple[str, ...], key_pose: str) -> torch.Tensor:
        """Selected actuator joint positions from the named key pose."""
        raise NotImplementedError(f"{type(self).__name__} does not support ActuatorJointPositionQuery")

    def compile_initial_link_quaternion(self, links: str | tuple[str, ...]) -> torch.Tensor:
        """Initial world FK xyzw quaternions, shape ``(4,)`` or ``(L, 4)``."""
        raise NotImplementedError(f"{type(self).__name__} does not support InitialLinkQuaternionQuery")
