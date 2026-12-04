# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""MotrixSim compiler and executable programs for declarative sim writes."""

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeVar

import motrixsim as mtx
import numpy as np
import torch
from motrixsim import write as mtx_write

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
    SimWriteCompiler,
    WriteProgram,
)
from motrix_env_motrixsim.backend import host_env_ids, validate_env_rows
from motrix_env_motrixsim.model_compiler import named_actuator, named_body, named_geom, named_link

_Target = TypeVar("_Target")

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


class MotrixWriteCompiler(SimWriteCompiler):
    """Resolve ordered write declarations and ownership against the host scene model."""

    def __init__(self, model: mtx.SceneModel) -> None:
        self._model = model
        self._pending: list[tuple[str, ResolvedWrite]] = []

    def _begin_compile(self) -> None:
        self._pending = []

    def _build_program(self, *, reset: bool, forward_kinematics: bool) -> WriteProgram:
        ctrl_owners: dict[int, str] = {}
        claimed_pos: dict[int, str] = {}
        claimed_vel: dict[int, str] = {}
        claimed_targets: dict[tuple[WriteChannel, str], str] = {}
        refresh_kinematics = False
        for name, compiled in self._pending:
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
        return self.allocate(reset=reset, refresh=forward_kinematics and (reset or refresh_kinematics))

    @abstractmethod
    def allocate(self, *, reset: bool, refresh: bool) -> WriteProgram:
        """Bind the resolved fields to this device's simulator storage."""

    def compile_body_joint_position(self, name: str, write: BodyJointPositionWrite) -> None:
        body = named_body(self._model, write.body)
        joints = list(body.joints)
        indices = np.asarray(body.get_dof_pos_indices(False), dtype=np.int64)
        self._require_single_dof_body(name, write.body, joints, "position")
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    channel="joint_position",
                    targets=tuple(joint.name for joint in joints),
                    pos_indices=indices,
                    refresh_kinematics=True,
                ),
            )
        )

    def compile_body_joint_velocity(self, name: str, write: BodyJointVelocityWrite) -> None:
        body = named_body(self._model, write.body)
        joints = list(body.joints)
        indices = np.asarray(body.get_dof_vel_indices(False), dtype=np.int64)
        self._require_single_dof_body(name, write.body, joints, "velocity")
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    channel="joint_velocity",
                    targets=tuple(joint.name for joint in joints),
                    vel_indices=indices,
                ),
            )
        )

    def compile_joint_position(self, name: str, write: JointPositionWrite) -> None:
        joints = self._joints(name, write.joints)
        indices = np.asarray([joint.dof_pos_index for joint in joints], dtype=np.int64)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    channel="joint_position",
                    targets=tuple(joint.name for joint in joints),
                    pos_indices=indices,
                    refresh_kinematics=True,
                ),
            )
        )

    def compile_joint_velocity(self, name: str, write: JointVelocityWrite) -> None:
        joints = self._joints(name, write.joints)
        indices = np.asarray([joint.dof_vel_index for joint in joints], dtype=np.int64)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    channel="joint_velocity",
                    targets=tuple(joint.name for joint in joints),
                    vel_indices=indices,
                ),
            )
        )

    def compile_joint_quaternion(self, name: str, write: JointQuaternionWrite) -> None:
        joints = self._ball_joints(name, write.joints)
        indices = np.asarray([range(j.dof_pos_index, j.dof_pos_index + 4) for j in joints], dtype=np.int64)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    pos_indices=indices,
                    channel="joint_quaternion",
                    targets=write.joints,
                    refresh_kinematics=True,
                    quaternion=True,
                ),
            )
        )

    def compile_joint_angular_velocity(self, name: str, write: JointAngularVelocityWrite) -> None:
        joints = self._ball_joints(name, write.joints)
        indices = np.asarray([range(j.dof_vel_index, j.dof_vel_index + 3) for j in joints], dtype=np.int64)
        self._pending.append(
            (name, ResolvedWrite(vel_indices=indices, channel="joint_angular_velocity", targets=write.joints))
        )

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
        self._pending.append((name, ResolvedWrite(channel="control", targets=selection, ctrl_indices=indices)))

    def compile_body_position(self, name: str, write: BodyPositionWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_pos_indices[:3] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    pos_indices=indices,
                    refresh_kinematics=True,
                    channel="body_position",
                    targets=write.bodies,
                ),
            )
        )

    def compile_body_rotation(self, name: str, write: BodyRotationWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_pos_indices[3:] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    pos_indices=indices,
                    refresh_kinematics=True,
                    quaternion=True,
                    channel="body_rotation",
                    targets=write.bodies,
                ),
            )
        )

    def compile_body_linear_velocity(self, name: str, write: BodyLinearVelocityWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_vel_indices[:3] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    vel_indices=indices,
                    channel="body_linear_velocity",
                    targets=write.bodies,
                ),
            )
        )

    def compile_body_angular_velocity(self, name: str, write: BodyAngularVelocityWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_vel_indices[3:] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    vel_indices=indices,
                    angular_reference_pos_indices=np.asarray(
                        [base.dof_pos_indices[3:] for base in bases], dtype=np.int64
                    ),
                    channel="body_angular_velocity",
                    targets=write.bodies,
                ),
            )
        )

    def compile_add_body_linear_velocity(self, name: str, write: AddBodyLinearVelocityWrite) -> None:
        bases = self._floating_bases(name, write.bodies, type(write).__name__)
        indices = np.asarray([base.dof_vel_indices[:3] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    vel_indices=indices,
                    additive=True,
                    channel="add_body_linear_velocity",
                    targets=write.bodies,
                ),
            )
        )

    def compile_kinematic_body_position(self, name: str, write: KinematicBodyPositionWrite) -> None:
        self._mocaps(name, write.bodies)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    channel="kinematic_position",
                    targets=write.bodies,
                    refresh_kinematics=True,
                ),
            )
        )

    def compile_kinematic_body_rotation(self, name: str, write: KinematicBodyRotationWrite) -> None:
        self._mocaps(name, write.bodies)
        self._pending.append(
            (
                name,
                ResolvedWrite(
                    channel="kinematic_rotation",
                    targets=write.bodies,
                    refresh_kinematics=True,
                    quaternion=True,
                ),
            )
        )

    def compile_actuator_kp(self, name: str, write: ActuatorKpWrite) -> None:
        self._targets(name, write.actuators, "actuator", named_actuator)
        self._pending.append((name, ResolvedWrite(channel="actuator_kp", targets=write.actuators)))

    def compile_actuator_damping(self, name: str, write: ActuatorDampingWrite) -> None:
        self._targets(name, write.actuators, "actuator", named_actuator)
        self._pending.append((name, ResolvedWrite(channel="actuator_damping", targets=write.actuators)))

    def compile_link_mass(self, name: str, write: LinkMassWrite) -> None:
        self._targets(name, write.links, "link", named_link)
        self._pending.append((name, ResolvedWrite(channel="link_mass", targets=write.links)))

    def compile_link_com(self, name: str, write: LinkComWrite) -> None:
        self._targets(name, write.links, "link", named_link)
        self._pending.append((name, ResolvedWrite(channel="link_com", targets=write.links)))

    def compile_geom_friction(self, name: str, write: GeomFrictionWrite) -> None:
        self._targets(name, write.geoms, "geom", named_geom)
        self._pending.append((name, ResolvedWrite(channel="geom_friction", targets=write.geoms)))

    def compile_geom_size(self, name: str, write: GeomSizeWrite) -> None:
        geoms = self._targets(name, write.geoms, "geom", named_geom)
        for geom in geoms:
            if geom.shape not in (
                mtx.Shape.Sphere,
                mtx.Shape.Capsule,
                mtx.Shape.Cylinder,
                mtx.Shape.Cuboid,
                mtx.Shape.Ellipsoid,
            ):
                raise ValueError(f"GeomSizeWrite {name!r} requires resizable primitives, got geom {geom.name!r}.")
        self._pending.append((name, ResolvedWrite(channel="geom_size", targets=write.geoms)))

    def _joints(self, name: str, joint_names: tuple[str, ...]) -> list[mtx.Joint]:
        if not joint_names:
            raise ValueError(f"Simulator write {name!r} must declare at least one joint.")
        if len(set(joint_names)) != len(joint_names):
            raise ValueError(f"Simulator write {name!r} contains duplicate joint names.")
        joints = []
        for joint_name in joint_names:
            joint = self._model.get_joint(joint_name)
            if joint is None:
                raise KeyError(f"Unknown joint {joint_name!r} in write {name!r}.")
            if joint.num_dof_pos != 1 or joint.num_dof_vel != 1:
                raise ValueError(f"Simulator write joint {joint_name!r} must have one position and velocity DOF.")
            joints.append(joint)
        return joints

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

    def _require_single_dof_body(self, name: str, body_name: str, joints: list[mtx.Joint], channel: str) -> None:
        if joints and all(joint.num_dof_pos == 1 and joint.num_dof_vel == 1 for joint in joints):
            return
        multi = [joint.name for joint in joints if joint.num_dof_pos != 1 or joint.num_dof_vel != 1]
        orientation = "JointQuaternionWrite" if channel == "position" else "JointAngularVelocityWrite"
        raise ValueError(
            f"Simulator write {name!r} body {body_name!r} has multi-DoF joints {multi}; declare per-quantity "
            f"writes instead (JointPositionWrite/{orientation} for position, "
            "JointVelocityWrite/JointAngularVelocityWrite for velocity)."
        )

    def _floating_bases(self, name: str, body_names: tuple[str, ...], write_type: str) -> list[mtx.FloatingBase]:
        bodies = self._targets(name, body_names, "body", named_body)
        bases = []
        for body_name, body in zip(body_names, bodies):
            if body.floatingbase is None:
                raise ValueError(f"{write_type} {name!r} body {body_name!r} has no floating base.")
            bases.append(body.floatingbase)
        return bases

    def _mocaps(self, name: str, body_names: tuple[str, ...]) -> None:
        for body in self._targets(name, body_names, "body", named_body):
            if body.mocap is None:
                raise ValueError(f"Kinematic body write target {body.name!r} in {name!r} is not a mocap body.")

    def _targets(
        self, name: str, names: tuple[str, ...], target_type: str, resolver: Callable[[mtx.SceneModel, str], _Target]
    ) -> list[_Target]:
        if not names:
            raise ValueError(f"Simulator write {name!r} must declare at least one {target_type}.")
        if len(set(names)) != len(names):
            raise ValueError(f"Simulator write {name!r} contains duplicate {target_type} names.")
        return [resolver(self._model, target_name) for target_name in names]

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


_NATIVE_WRITE_SOURCES = {
    "joint_position": mtx_write.BodyJointPosition,
    "joint_velocity": mtx_write.BodyJointVelocity,
    "joint_quaternion": mtx_write.JointQuaternion,
    "joint_angular_velocity": mtx_write.JointAngularVelocity,
    "control": mtx_write.ActuatorCtrls,
    "body_position": mtx_write.BodyPosition,
    "body_rotation": mtx_write.BodyRotation,
    "body_linear_velocity": mtx_write.BodyLinearVelocity,
    "body_angular_velocity": mtx_write.BodyAngularVelocity,
    "add_body_linear_velocity": mtx_write.AddBodyLinearVelocity,
    "kinematic_position": mtx_write.BodyPosition,
    "kinematic_rotation": mtx_write.BodyRotation,
    "actuator_kp": mtx_write.ActuatorKpOverride,
    "actuator_damping": mtx_write.ActuatorDampingOverride,
    "link_mass": mtx_write.LinkMassOverride,
    "link_com": mtx_write.LinkCenterOfMassOverride,
    "geom_friction": mtx_write.GeomFrictionOverride,
    "geom_size": mtx_write.GeomSizeOverride,
}


class MotrixSimWriteCompiler(MotrixWriteCompiler):
    def __init__(self, model: mtx.SceneModel, data: mtx.SceneData) -> None:
        super().__init__(model)
        self._data = data

    def allocate(self, *, reset: bool, refresh: bool) -> WriteProgram:
        native_fields = {
            name: _NATIVE_WRITE_SOURCES[field.channel](list(field.targets) if field.targets else None)
            for name, field in self._pending
        }
        buffers: dict[str, torch.Tensor] = {}
        native_program = None
        if native_fields or reset:
            # Reset (restore defaults, then apply the writes) and the FK pass
            # are baked into the native plan at compile time.
            native_program = self._model.compile_write(native_fields, reset=reset, forward_kinematic=refresh).allocate(
                self._data
            )
            for name in native_fields:
                buffers[name] = torch.from_numpy(native_program[name])
        return _MotrixSimWriteProgram(self._data, buffers, native_program)


class _MotrixSimWriteProgram(WriteProgram):
    """Compiled MotrixSim writes with program-owned value buffers."""

    def __init__(
        self,
        data: mtx.SceneData,
        buffers: dict[str, torch.Tensor],
        native_program: mtx_write.WriteProgram | None = None,
    ) -> None:
        self._data = data
        # The tensors alias the native program's numpy buffer storage; writes
        # through them reach the native side directly.
        self._tensors = dict(buffers)
        self._native_program = native_program

    def buffer(self, name: str) -> torch.Tensor:
        return self._tensors[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        ids = None
        if env_ids is not None:
            ids = host_env_ids(env_ids)
            validate_env_rows(ids, self._data.shape[0])
            if not ids.size:
                return
        if self._native_program is not None:
            self._native_program.execute(self._data, env_ids=None if ids is None else np.sort(ids))


__all__ = ["MotrixSimWriteCompiler"]
