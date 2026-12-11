# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Host-side validation of MotrixSim write declarations."""

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

import motrixsim as mtx
import numpy as np

from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorForceRangeWrite,
    ActuatorKpWrite,
    AddBodyLinearVelocityWrite,
    BodyAngularVelocityWrite,
    BodyJointPositionWrite,
    BodyJointVelocityWrite,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    CtrlTargetsWrite,
    GeomContactImpedanceWrite,
    GeomContactResponseWrite,
    GeomFrictionWrite,
    GeomSizeWrite,
    JointAngularVelocityWrite,
    JointArmatureWrite,
    JointDampingWrite,
    JointFrictionLossWrite,
    JointPositionWrite,
    JointQuaternionWrite,
    JointVelocityWrite,
    KinematicBodyPositionWrite,
    KinematicBodyRotationWrite,
    LinkComWrite,
    LinkInertiaWrite,
    LinkMassWrite,
    SimWriteCompiler,
    WriteProgram,
)
from motrix_env_motrixsim_common.model import named_actuator, named_body, named_geom, named_joint, named_link

_Target = TypeVar("_Target")


def single_dof_joints(model: mtx.SceneModel, name: str, joint_names: tuple[str, ...]) -> list[mtx.Joint]:
    if not joint_names:
        raise ValueError(f"Simulator write {name!r} must declare at least one joint.")
    if len(set(joint_names)) != len(joint_names):
        raise ValueError(f"Simulator write {name!r} contains duplicate joint names.")
    joints = []
    for joint_name in joint_names:
        joint = model.get_joint(joint_name)
        if joint is None:
            raise KeyError(f"Unknown joint {joint_name!r} in write {name!r}.")
        if joint.num_dof_pos != 1 or joint.num_dof_vel != 1:
            raise ValueError(f"Simulator write joint {joint_name!r} must have one position and velocity DOF.")
        joints.append(joint)
    return joints


def resolve_targets(
    model: mtx.SceneModel,
    name: str,
    names: tuple[str, ...],
    target_type: str,
    resolver: Callable[[mtx.SceneModel, str], _Target],
) -> list[_Target]:
    if not names:
        raise ValueError(f"Simulator write {name!r} must declare at least one {target_type}.")
    if len(set(names)) != len(names):
        raise ValueError(f"Simulator write {name!r} contains duplicate {target_type} names.")
    return [resolver(model, target_name) for target_name in names]


def require_single_dof_body(name: str, body_name: str, joints: list[mtx.Joint], channel: str) -> None:
    if joints and all(joint.num_dof_pos == 1 and joint.num_dof_vel == 1 for joint in joints):
        return
    multi = [joint.name for joint in joints if joint.num_dof_pos != 1 or joint.num_dof_vel != 1]
    orientation = "JointQuaternionWrite" if channel == "position" else "JointAngularVelocityWrite"
    raise ValueError(
        f"Simulator write {name!r} body {body_name!r} has multi-DoF joints {multi}; declare per-quantity "
        f"writes instead (JointPositionWrite/{orientation} for position, "
        "JointVelocityWrite/JointAngularVelocityWrite for velocity)."
    )


WriteChannel = Literal[
    "joint_position",
    "joint_velocity",
    "joint_quaternion",
    "joint_angular_velocity",
    "control",
    "body_position",
    "body_rotation",
    "body_linear_velocity",
    "body_angular_velocity",
    "add_body_linear_velocity",
    "kinematic_position",
    "kinematic_rotation",
    "actuator_kp",
    "actuator_damping",
    "link_mass",
    "link_com",
    "geom_friction",
    "geom_size",
    "joint_armature",
    "joint_damping",
    "joint_friction_loss",
    "actuator_force_range",
    "link_inertia",
    "geom_contact_response",
    "geom_contact_impedance",
]


@dataclass(frozen=True)
class ResolvedWrite:
    """Ordered model targets and device-independent write transforms."""

    channel: WriteChannel
    targets: tuple[str, ...]
    pos_indices: np.ndarray | None = None
    vel_indices: np.ndarray | None = None
    angular_reference_pos_indices: np.ndarray | None = None
    refresh_kinematics: bool = False
    ctrl_indices: np.ndarray | None = None
    # Staged rotations (xyzw) are unit-normalized before they reach the target.
    quaternion: bool = False
    # Staged velocity deltas are added to the current target values.
    additive: bool = False


class HostWriteCompiler(SimWriteCompiler):
    """Resolve ordered write declarations and ownership against the host scene model."""

    def __init__(self, model: mtx.SceneModel) -> None:
        self._model = model
        self._pending: dict[str, ResolvedWrite] = {}

    def _begin_compile(self) -> None:
        self._pending = {}

    def _build_program(self, *, reset: bool, forward_kinematics: bool) -> WriteProgram:
        ctrl_owners: dict[int, str] = {}
        claimed_pos: dict[int, str] = {}
        claimed_vel: dict[int, str] = {}
        claimed_targets: dict[tuple[WriteChannel, str], str] = {}
        refresh_kinematics = False
        for name, compiled in self._pending.items():
            if compiled.ctrl_indices is not None:
                self._claim_ctrl_targets(name, compiled.ctrl_indices, ctrl_owners)
            elif compiled.pos_indices is not None:
                self._claim(name, compiled.pos_indices, claimed_pos, "position")
            elif compiled.vel_indices is not None:
                self._claim(name, compiled.vel_indices, claimed_vel, "velocity")
            else:
                for target in compiled.targets:
                    self._claim_target(name, (compiled.channel, target), claimed_targets)
            refresh_kinematics |= compiled.refresh_kinematics
        refresh = forward_kinematics and (reset or refresh_kinematics)
        return self._bind_program(self._pending, reset=reset, refresh=refresh)

    @abstractmethod
    def _bind_program(self, fields: dict[str, ResolvedWrite], *, reset: bool, refresh: bool) -> WriteProgram:
        """Bind the validated host writes to backend storage."""

    def compile_body_joint_position(self, name: str, write: BodyJointPositionWrite) -> None:
        body = named_body(self._model, write.body)
        joints = list(body.joints)
        indices = np.asarray(body.get_dof_pos_indices(False), dtype=np.int64)
        require_single_dof_body(name, write.body, joints, "position")
        self._pending[name] = ResolvedWrite(
            channel="joint_position",
            targets=tuple(joint.name for joint in joints),
            pos_indices=indices,
            refresh_kinematics=True,
        )

    def compile_body_joint_velocity(self, name: str, write: BodyJointVelocityWrite) -> None:
        body = named_body(self._model, write.body)
        joints = list(body.joints)
        indices = np.asarray(body.get_dof_vel_indices(False), dtype=np.int64)
        require_single_dof_body(name, write.body, joints, "velocity")
        self._pending[name] = ResolvedWrite(
            channel="joint_velocity",
            targets=tuple(joint.name for joint in joints),
            vel_indices=indices,
        )

    def compile_joint_position(self, name: str, write: JointPositionWrite) -> None:
        joints = single_dof_joints(self._model, name, write.joints)
        indices = np.asarray([joint.dof_pos_index for joint in joints], dtype=np.int64)
        self._pending[name] = ResolvedWrite(
            channel="joint_position",
            targets=tuple(joint.name for joint in joints),
            pos_indices=indices,
            refresh_kinematics=True,
        )

    def compile_joint_velocity(self, name: str, write: JointVelocityWrite) -> None:
        joints = single_dof_joints(self._model, name, write.joints)
        indices = np.asarray([joint.dof_vel_index for joint in joints], dtype=np.int64)
        self._pending[name] = ResolvedWrite(
            channel="joint_velocity",
            targets=tuple(joint.name for joint in joints),
            vel_indices=indices,
        )

    def compile_joint_quaternion(self, name: str, write: JointQuaternionWrite) -> None:
        joints = self._ball_joints(name, write.joints)
        indices = np.asarray([range(j.dof_pos_index, j.dof_pos_index + 4) for j in joints], dtype=np.int64)
        self._pending[name] = ResolvedWrite(
            pos_indices=indices,
            channel="joint_quaternion",
            targets=write.joints,
            refresh_kinematics=True,
            quaternion=True,
        )

    def compile_joint_angular_velocity(self, name: str, write: JointAngularVelocityWrite) -> None:
        joints = self._ball_joints(name, write.joints)
        indices = np.asarray([range(j.dof_vel_index, j.dof_vel_index + 3) for j in joints], dtype=np.int64)
        self._pending[name] = ResolvedWrite(vel_indices=indices, channel="joint_angular_velocity", targets=write.joints)

    def compile_ctrl_targets(self, name: str, write: CtrlTargetsWrite) -> None:
        if write.actuators is None:
            indices = np.arange(self._model.num_actuators, dtype=np.int64)
            selection = ()  # Native all-actuator selection also covers unnamed actuators.
        else:
            if not write.actuators:
                raise ValueError(f"CtrlTargetsWrite {name!r} actuator names must not be empty.")
            if len(set(write.actuators)) != len(write.actuators):
                raise ValueError(f"CtrlTargetsWrite {name!r} actuator names must be unique.")
            indices = np.asarray(
                [named_actuator(self._model, actuator).index for actuator in write.actuators], dtype=np.int64
            )
            selection = write.actuators
        self._pending[name] = ResolvedWrite(channel="control", targets=selection, ctrl_indices=indices)

    def compile_body_position(self, name: str, write: BodyPositionWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_pos_indices[:3] for base in bases], dtype=np.int64)
        self._pending[name] = ResolvedWrite(
            pos_indices=indices,
            refresh_kinematics=True,
            channel="body_position",
            targets=write.bodies,
        )

    def compile_body_rotation(self, name: str, write: BodyRotationWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_pos_indices[3:] for base in bases], dtype=np.int64)
        self._pending[name] = ResolvedWrite(
            pos_indices=indices,
            refresh_kinematics=True,
            quaternion=True,
            channel="body_rotation",
            targets=write.bodies,
        )

    def compile_body_linear_velocity(self, name: str, write: BodyLinearVelocityWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_vel_indices[:3] for base in bases], dtype=np.int64)
        self._pending[name] = ResolvedWrite(
            vel_indices=indices,
            channel="body_linear_velocity",
            targets=write.bodies,
        )

    def compile_body_angular_velocity(self, name: str, write: BodyAngularVelocityWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_vel_indices[3:] for base in bases], dtype=np.int64)
        self._pending[name] = ResolvedWrite(
            vel_indices=indices,
            angular_reference_pos_indices=np.asarray([base.dof_pos_indices[3:] for base in bases], dtype=np.int64),
            channel="body_angular_velocity",
            targets=write.bodies,
        )

    def compile_add_body_linear_velocity(self, name: str, write: AddBodyLinearVelocityWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_vel_indices[:3] for base in bases], dtype=np.int64)
        self._pending[name] = ResolvedWrite(
            vel_indices=indices,
            additive=True,
            channel="add_body_linear_velocity",
            targets=write.bodies,
        )

    def compile_kinematic_body_position(self, name: str, write: KinematicBodyPositionWrite) -> None:
        self._mocaps(name, write.bodies)
        self._pending[name] = ResolvedWrite(
            channel="kinematic_position",
            targets=write.bodies,
            refresh_kinematics=True,
        )

    def compile_kinematic_body_rotation(self, name: str, write: KinematicBodyRotationWrite) -> None:
        self._mocaps(name, write.bodies)
        self._pending[name] = ResolvedWrite(
            channel="kinematic_rotation",
            targets=write.bodies,
            refresh_kinematics=True,
            quaternion=True,
        )

    def compile_actuator_kp(self, name: str, write: ActuatorKpWrite) -> None:
        resolve_targets(self._model, name, write.actuators, "actuator", named_actuator)
        self._pending[name] = ResolvedWrite(channel="actuator_kp", targets=write.actuators)

    def compile_actuator_damping(self, name: str, write: ActuatorDampingWrite) -> None:
        resolve_targets(self._model, name, write.actuators, "actuator", named_actuator)
        self._pending[name] = ResolvedWrite(channel="actuator_damping", targets=write.actuators)

    def compile_link_mass(self, name: str, write: LinkMassWrite) -> None:
        resolve_targets(self._model, name, write.links, "link", named_link)
        self._pending[name] = ResolvedWrite(channel="link_mass", targets=write.links)

    def compile_link_com(self, name: str, write: LinkComWrite) -> None:
        resolve_targets(self._model, name, write.links, "link", named_link)
        self._pending[name] = ResolvedWrite(channel="link_com", targets=write.links)

    def compile_geom_friction(self, name: str, write: GeomFrictionWrite) -> None:
        resolve_targets(self._model, name, write.geoms, "geom", named_geom)
        self._pending[name] = ResolvedWrite(channel="geom_friction", targets=write.geoms)

    def compile_actuator_force_range(self, name: str, write: ActuatorForceRangeWrite) -> None:
        resolve_targets(self._model, name, write.actuators, "actuator", named_actuator)
        self._pending[name] = ResolvedWrite(channel="actuator_force_range", targets=write.actuators)

    def compile_link_inertia(self, name: str, write: LinkInertiaWrite) -> None:
        resolve_targets(self._model, name, write.links, "link", named_link)
        self._pending[name] = ResolvedWrite(channel="link_inertia", targets=write.links)

    def compile_geom_contact_response(self, name: str, write: GeomContactResponseWrite) -> None:
        resolve_targets(self._model, name, write.geoms, "geom", named_geom)
        self._pending[name] = ResolvedWrite(channel="geom_contact_response", targets=write.geoms)

    def compile_geom_contact_impedance(self, name: str, write: GeomContactImpedanceWrite) -> None:
        resolve_targets(self._model, name, write.geoms, "geom", named_geom)
        self._pending[name] = ResolvedWrite(channel="geom_contact_impedance", targets=write.geoms)

    def compile_geom_size(self, name: str, write: GeomSizeWrite) -> None:
        for geom in resolve_targets(self._model, name, write.geoms, "geom", named_geom):
            if geom.shape not in (
                mtx.Shape.Sphere,
                mtx.Shape.Capsule,
                mtx.Shape.Cylinder,
                mtx.Shape.Cuboid,
                mtx.Shape.Ellipsoid,
            ):
                raise ValueError(f"GeomSizeWrite {name!r} requires resizable primitives, got geom {geom.name!r}.")
        self._pending[name] = ResolvedWrite(channel="geom_size", targets=write.geoms)

    def compile_joint_armature(self, name: str, write: JointArmatureWrite) -> None:
        resolve_targets(self._model, name, write.joints, "joint", named_joint)
        self._pending[name] = ResolvedWrite(channel="joint_armature", targets=write.joints)

    def compile_joint_damping(self, name: str, write: JointDampingWrite) -> None:
        resolve_targets(self._model, name, write.joints, "joint", named_joint)
        self._pending[name] = ResolvedWrite(channel="joint_damping", targets=write.joints)

    def compile_joint_friction_loss(self, name: str, write: JointFrictionLossWrite) -> None:
        resolve_targets(self._model, name, write.joints, "joint", named_joint)
        self._pending[name] = ResolvedWrite(channel="joint_friction_loss", targets=write.joints)

    def _ball_joints(self, name: str, joint_names: tuple[str, ...]) -> list[mtx.Joint]:
        if not joint_names:
            raise ValueError(f"Simulator write {name!r} must declare at least one joint.")
        if len(set(joint_names)) != len(joint_names):
            raise ValueError(f"Simulator write {name!r} contains duplicate joint names.")
        joints = []
        for joint_name in joint_names:
            joint = self._model.get_joint(joint_name)
            if joint is None:
                raise KeyError(f"Unknown joint {joint_name!r} in write {name!r}.")
            if joint.num_dof_pos != 4 or joint.num_dof_vel != 3:
                raise ValueError(f"Simulator write joint {joint_name!r} in {name!r} must be a ball joint.")
            joints.append(joint)
        return joints

    def _floating_bases(self, name: str, body_names: tuple[str, ...], write_type: str) -> list[mtx.FloatingBase]:
        bodies = resolve_targets(self._model, name, body_names, "body", named_body)
        bases = []
        for body_name, body in zip(body_names, bodies):
            if body.floatingbase is None:
                raise ValueError(f"{write_type} {name!r} body {body_name!r} has no floating base.")
            bases.append(body.floatingbase)
        return bases

    def _mocaps(self, name: str, body_names: tuple[str, ...]) -> None:
        for body in resolve_targets(self._model, name, body_names, "body", named_body):
            if body.mocap is None:
                raise ValueError(f"Kinematic body write target {body.name!r} in {name!r} is not a mocap body.")

    @staticmethod
    def _claim(name: str, indices: np.ndarray, claimed: dict[int, str], channel: str) -> None:
        for index in indices.flat:
            previous = claimed.get(int(index))
            if previous is not None:
                raise ValueError(
                    f"Simulator writes {previous!r} and {name!r} conflict on DOF {channel} index {int(index)}."
                )
            claimed[int(index)] = name

    @staticmethod
    def _claim_target(
        name: str, channel: tuple[WriteChannel, str], owners: dict[tuple[WriteChannel, str], str]
    ) -> None:
        previous = owners.setdefault(channel, name)
        if previous != name:
            raise ValueError(f"Simulator writes {previous!r} and {name!r} conflict on {channel[0]} {channel[1]!r}.")

    def _claim_ctrl_targets(self, name: str, indices: np.ndarray, owners: dict[int, str]) -> None:
        for index in indices.flat:
            existing = owners.get(int(index))
            if existing is not None:
                target = self._model.actuators[int(index)].name
                raise ValueError(f"CtrlTargetsWrite {existing!r} and {name!r} both target actuator {target!r}.")
            owners[int(index)] = name
