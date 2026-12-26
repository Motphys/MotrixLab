# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""MotrixSim compiler and executable program for declarative sim writes."""

from dataclasses import dataclass

import motrixsim as mtx
import numpy as np
import torch
from motrixsim import write as mtx_write

from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.write import SimWriteCompiler, WriteProgram
from motrix_env_motrixsim_common.model import geom_size_dimensions


@dataclass(frozen=True)
class _CompiledWrite:
    pos_indices: np.ndarray | None = None
    vel_indices: np.ndarray | None = None
    refresh_kinematics: bool = False
    native: mtx_write.WriteSource | None = None
    ctrl_indices: np.ndarray | None = None
    scalar_target: bool = False


class MotrixSimWriteCompiler(SimWriteCompiler):
    """Compile neutral write declarations against one MotrixSim model and data batch.

    The native plan handles reset and FK. Gravity has only a batched setter.
    """

    def __init__(
        self,
        model: mtx.SceneModel,
        data: mtx.SceneData,
        entity_map: SceneEntityMap,
    ) -> None:
        self._model = model
        self._entity_map = entity_map
        self._data = data
        self._pending: list[tuple[str, _CompiledWrite]] = []

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._entity_map

    def _begin_compile(self) -> None:
        self._gravity_name: str | None = None
        self._pending = []

    def _build_program(self, *, reset: bool, reset_overrides: bool, forward_kinematics: bool) -> WriteProgram:
        native_fields: dict[str, mtx_write.WriteSource] = {}
        ctrl_owners: dict[int, str] = {}
        claimed_pos: dict[int, str] = {}
        claimed_vel: dict[int, str] = {}
        refresh_kinematics = False
        for name, compiled in self._pending:
            if compiled.ctrl_indices is not None:
                self._claim_ctrl_targets(name, compiled.ctrl_indices, ctrl_owners)
            if compiled.pos_indices is not None:
                self._claim(name, compiled.pos_indices, claimed_pos, "position")
            if compiled.vel_indices is not None:
                self._claim(name, compiled.vel_indices, claimed_vel, "velocity")
            native_fields[name] = compiled.native
            refresh_kinematics |= compiled.refresh_kinematics
        scalar_targets = {name for name, compiled in self._pending if compiled.scalar_target}
        buffers: dict[str, torch.Tensor] = {}
        native_program = None
        if native_fields or reset:
            # Reset (restore defaults, then apply the writes) and the FK pass
            # are baked into the native plan at compile time.
            refresh = forward_kinematics and (reset or refresh_kinematics)
            native_program = self._model.compile_write(
                native_fields, reset=reset, reset_overrides=reset_overrides, forward_kinematic=refresh
            ).allocate(self._data)
            for name in native_fields:
                values = torch.from_numpy(native_program[name])
                # Native setters still address a singleton target list. Expose
                # its zero-copy scalar view without changing the native layout.
                buffers[name] = values[:, 0] if name in scalar_targets else values
        gravity = None
        if self._gravity_name is not None:
            values = torch.zeros((self._data.shape[0], 3), dtype=torch.float32, device="cpu")
            buffers[self._gravity_name] = values
            gravity = _GravityWrite(self._model, values)
        return _MotrixSimWriteProgram(self._data, buffers, native_program, gravity)

    def compile_gravity(self, name: str) -> None:
        if self._gravity_name is not None:
            raise ValueError(f"Gravity writes {self._gravity_name!r} and {name!r} conflict.")
        self._gravity_name = name

    def compile_joint_position(self, name: str, joints: tuple[str, ...]) -> None:
        selected_joints = self._joints(name, joints)
        indices = np.asarray([joint.dof_pos_index for joint in selected_joints], dtype=np.int64)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.BodyJointPosition([joint.name for joint in selected_joints]),
                    pos_indices=indices,
                    refresh_kinematics=True,
                ),
            )
        )

    def compile_joint_velocity(self, name: str, joints: tuple[str, ...]) -> None:
        selected_joints = self._joints(name, joints)
        indices = np.asarray([joint.dof_vel_index for joint in selected_joints], dtype=np.int64)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.BodyJointVelocity([joint.name for joint in selected_joints]),
                    vel_indices=indices,
                ),
            )
        )

    def compile_joint_quaternion(self, name: str, joints: tuple[str, ...]) -> None:
        self._ball_joints(name, joints)
        self._pending.append(
            (name, _CompiledWrite(native=mtx_write.JointQuaternion(list(joints)), refresh_kinematics=True))
        )

    def compile_joint_angular_velocity(self, name: str, joints: tuple[str, ...]) -> None:
        self._ball_joints(name, joints)
        self._pending.append((name, _CompiledWrite(native=mtx_write.JointAngularVelocity(list(joints)))))

    def compile_ctrl_targets(self, name: str, actuators: tuple[str, ...] | None) -> None:
        if actuators is None:
            indices = np.arange(self._model.num_actuators, dtype=np.int64)
            selection = None
        else:
            if len(set(actuators)) != len(actuators):
                raise ValueError(f"CtrlTargetsWrite {name!r} actuator names must be unique.")
            indices = np.asarray(
                [_named_actuator(self._model, actuator).index for actuator in actuators], dtype=np.int64
            )
            selection = list(actuators)
        self._pending.append((name, _CompiledWrite(native=mtx_write.ActuatorCtrls(selection), ctrl_indices=indices)))

    def compile_body_position(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "BodyPositionWrite")
        indices = np.asarray([base.dof_pos_indices[:3] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    pos_indices=indices.ravel(),
                    refresh_kinematics=True,
                    native=mtx_write.BodyPosition([bodies] if isinstance(bodies, str) else list(bodies)),
                    scalar_target=isinstance(bodies, str),
                ),
            )
        )

    def compile_body_rotation(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "BodyRotationWrite")
        indices = np.asarray([base.dof_pos_indices[3:] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    pos_indices=indices.ravel(),
                    refresh_kinematics=True,
                    native=mtx_write.BodyRotation([bodies] if isinstance(bodies, str) else list(bodies)),
                    scalar_target=isinstance(bodies, str),
                ),
            )
        )

    def compile_body_linear_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "BodyLinearVelocityWrite")
        indices = np.asarray([base.dof_vel_indices[:3] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    vel_indices=indices.ravel(),
                    native=mtx_write.BodyLinearVelocity([bodies] if isinstance(bodies, str) else list(bodies)),
                    scalar_target=isinstance(bodies, str),
                ),
            )
        )

    def compile_body_angular_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "BodyAngularVelocityWrite")
        indices = np.asarray([base.dof_vel_indices[3:] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    vel_indices=indices.ravel(),
                    native=mtx_write.BodyAngularVelocity([bodies] if isinstance(bodies, str) else list(bodies)),
                    scalar_target=isinstance(bodies, str),
                ),
            )
        )

    def compile_add_body_linear_velocity(self, name: str, bodies: str | tuple[str, ...]) -> None:
        bases = self._floating_bases(name, bodies, "AddBodyLinearVelocityWrite")
        indices = np.asarray([base.dof_vel_indices[:3] for base in bases], dtype=np.int64)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    vel_indices=indices.ravel(),
                    native=mtx_write.AddBodyLinearVelocity([bodies] if isinstance(bodies, str) else list(bodies)),
                    scalar_target=isinstance(bodies, str),
                ),
            )
        )

    def compile_kinematic_body_position(self, name: str, bodies: str | tuple[str, ...]) -> None:
        self._mocaps(name, bodies)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.BodyPosition([bodies] if isinstance(bodies, str) else list(bodies)),
                    scalar_target=isinstance(bodies, str),
                    refresh_kinematics=True,
                ),
            )
        )

    def compile_kinematic_body_rotation(self, name: str, bodies: str | tuple[str, ...]) -> None:
        self._mocaps(name, bodies)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.BodyRotation([bodies] if isinstance(bodies, str) else list(bodies)),
                    scalar_target=isinstance(bodies, str),
                    refresh_kinematics=True,
                ),
            )
        )

    def compile_actuator_kp(self, name: str, actuators: tuple[str, ...]) -> None:
        self._targets(name, actuators, "actuator", _named_actuator)
        self._pending.append(
            (
                name,
                _CompiledWrite(native=mtx_write.ActuatorKpOverride(list(actuators))),
            )
        )

    def compile_actuator_damping(self, name: str, actuators: tuple[str, ...]) -> None:
        self._targets(name, actuators, "actuator", _named_actuator)
        self._pending.append(
            (
                name,
                _CompiledWrite(native=mtx_write.ActuatorDampingOverride(list(actuators))),
            )
        )

    def compile_link_external_wrench(self, name: str, links: str | tuple[str, ...]) -> None:
        self._targets(name, links, "link", _named_link)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.LinkExternalWrench([links] if isinstance(links, str) else list(links)),
                    scalar_target=isinstance(links, str),
                ),
            )
        )

    def compile_link_mass(self, name: str, links: str | tuple[str, ...]) -> None:
        self._targets(name, links, "link", _named_link)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.LinkMassOverride([links] if isinstance(links, str) else list(links)),
                    scalar_target=isinstance(links, str),
                ),
            )
        )

    def compile_link_com(self, name: str, links: str | tuple[str, ...]) -> None:
        self._targets(name, links, "link", _named_link)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.LinkCenterOfMassOverride([links] if isinstance(links, str) else list(links)),
                    scalar_target=isinstance(links, str),
                ),
            )
        )

    def compile_geom_friction(self, name: str, geoms: str | tuple[str, ...]) -> None:
        self._targets(name, geoms, "geom", _named_geom)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.GeomFrictionOverride([geoms] if isinstance(geoms, str) else list(geoms)),
                    scalar_target=isinstance(geoms, str),
                ),
            )
        )

    def compile_geom_size(self, name: str, geoms: str | tuple[str, ...]) -> None:
        selected_geoms = self._targets(name, geoms, "geom", _named_geom)
        for geom in selected_geoms:
            geom_size_dimensions(geom)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.GeomSizeOverride([geoms] if isinstance(geoms, str) else list(geoms)),
                    scalar_target=isinstance(geoms, str),
                ),
            )
        )

    def compile_geom_pose(self, name: str, geoms: str | tuple[str, ...]) -> None:
        self._targets(name, geoms, "geom", _named_geom)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.GeomPoseOverride([geoms] if isinstance(geoms, str) else list(geoms)),
                    scalar_target=isinstance(geoms, str),
                    refresh_kinematics=True,
                ),
            )
        )

    def compile_joint_armature(self, name: str, joints: tuple[str, ...]) -> None:
        self._targets(name, joints, "joint", _named_joint)
        self._pending.append((name, _CompiledWrite(native=mtx_write.JointArmatureOverride(list(joints)))))

    def compile_joint_damping(self, name: str, joints: tuple[str, ...]) -> None:
        self._targets(name, joints, "joint", _named_joint)
        self._pending.append((name, _CompiledWrite(native=mtx_write.JointDampingOverride(list(joints)))))

    def compile_joint_friction_loss(self, name: str, joints: tuple[str, ...]) -> None:
        self._targets(name, joints, "joint", _named_joint)
        self._pending.append((name, _CompiledWrite(native=mtx_write.JointFrictionLossOverride(list(joints)))))

    def compile_actuator_force_range(self, name: str, actuators: tuple[str, ...]) -> None:
        self._targets(name, actuators, "actuator", _named_actuator)
        self._pending.append((name, _CompiledWrite(native=mtx_write.ActuatorForceRangeOverride(list(actuators)))))

    def compile_link_principal_moments(self, name: str, links: str | tuple[str, ...]) -> None:
        self._targets(name, links, "link", _named_link)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.LinkPrincipalMomentsOverride([links] if isinstance(links, str) else list(links)),
                    scalar_target=isinstance(links, str),
                ),
            )
        )

    def compile_link_principal_axes(self, name: str, links: str | tuple[str, ...]) -> None:
        self._targets(name, links, "link", _named_link)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.LinkPrincipalAxesOverride([links] if isinstance(links, str) else list(links)),
                    scalar_target=isinstance(links, str),
                ),
            )
        )

    def compile_geom_contact_response(self, name: str, geoms: str | tuple[str, ...]) -> None:
        self._targets(name, geoms, "geom", _named_geom)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.GeomContactResponseOverride([geoms] if isinstance(geoms, str) else list(geoms)),
                    scalar_target=isinstance(geoms, str),
                ),
            )
        )

    def compile_geom_contact_impedance(self, name: str, geoms: str | tuple[str, ...]) -> None:
        self._targets(name, geoms, "geom", _named_geom)
        self._pending.append(
            (
                name,
                _CompiledWrite(
                    native=mtx_write.GeomContactImpedanceOverride([geoms] if isinstance(geoms, str) else list(geoms)),
                    scalar_target=isinstance(geoms, str),
                ),
            )
        )

    def _joints(self, name: str, joint_names: tuple[str, ...]):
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

    def _ball_joints(self, name: str, joint_names: tuple[str, ...]) -> None:
        if not joint_names:
            raise ValueError(f"Simulator write {name!r} must declare at least one joint.")
        if len(set(joint_names)) != len(joint_names):
            raise ValueError(f"Simulator write {name!r} contains duplicate joint names.")
        for joint_name in joint_names:
            joint = self._model.get_joint(joint_name)
            if joint is None:
                raise KeyError(f"Unknown joint {joint_name!r} in write {name!r}.")
            if joint.num_dof_pos != 4 or joint.num_dof_vel != 3:
                raise ValueError(f"Simulator write joint {joint_name!r} in {name!r} must be a ball joint.")

    def _floating_bases(self, name: str, body_names: str | tuple[str, ...], write_type: str):
        bodies = self._targets(name, body_names, "body", _named_body)
        bases = []
        for body in bodies:
            if body.floatingbase is None:
                raise ValueError(f"{write_type} {name!r} body {body.name!r} has no floating base.")
            bases.append(body.floatingbase)
        return bases

    def _mocaps(self, name: str, body_names: str | tuple[str, ...]) -> None:
        for body in self._targets(name, body_names, "body", _named_body):
            if body.mocap is None:
                raise ValueError(f"Kinematic body write target {body.name!r} in {name!r} is not a mocap body.")

    def _targets(self, name: str, names: str | tuple[str, ...], target_type: str, resolver):
        names = (names,) if isinstance(names, str) else names
        if not names:
            raise ValueError(f"Simulator write {name!r} must declare at least one {target_type}.")
        if len(set(names)) != len(names):
            raise ValueError(f"Simulator write {name!r} contains duplicate {target_type} names.")
        return [resolver(self._model, target_name) for target_name in names]

    @staticmethod
    def _claim(name: str, indices: np.ndarray, claimed: dict[int, str], channel: str) -> None:
        for index in indices:
            previous = claimed.get(int(index))
            if previous is not None:
                raise ValueError(
                    f"Simulator writes {previous!r} and {name!r} conflict on DOF {channel} index {int(index)}."
                )
            claimed[int(index)] = name

    def _claim_ctrl_targets(self, name: str, indices: np.ndarray, owners: dict[int, str]) -> None:
        for index in indices:
            existing = owners.get(int(index))
            if existing is not None:
                target = self._model.actuators[int(index)].name
                raise ValueError(f"CtrlTargetsWrite {existing!r} and {name!r} both target actuator {target!r}.")
            owners[int(index)] = name


@dataclass(frozen=True)
class _GravityWrite:
    model: mtx.SceneModel
    values: torch.Tensor

    def execute(self, data: mtx.SceneData, ids: np.ndarray | None) -> None:
        # SceneData.get uses ascending unique rows.
        values = self.values.numpy()
        if ids is not None:
            data = data.get(mtx.DisjointIndices(ids))
            values = values[ids]
        self.model.set_gravity_override(data, values)


class _MotrixSimWriteProgram(WriteProgram):
    """Compiled MotrixSim writes with program-owned value buffers."""

    def __init__(
        self,
        data: mtx.SceneData,
        buffers: dict[str, torch.Tensor],
        native_program: mtx_write.WriteProgram | None = None,
        gravity: _GravityWrite | None = None,
    ) -> None:
        self._data = data
        self._gravity = gravity
        self._tensors = dict(buffers)
        self._native_program = native_program

    def buffer(self, name: str) -> torch.Tensor:
        return self._tensors[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is not None:
            if not isinstance(env_ids, torch.Tensor) or env_ids.dtype not in (torch.int32, torch.int64):
                raise TypeError("Simulator write env_ids must be an integer tensor.")
            ids = env_ids.detach().cpu().contiguous().to(torch.int64).numpy()
            if ids.ndim != 1:
                raise TypeError("Simulator write env_ids must be one-dimensional.")
            if np.any(ids < 0) or np.any(ids >= self._data.shape[0]):
                raise IndexError("Simulator write env_ids are out of range.")
            unique_ids = np.unique(ids)
            if unique_ids.size != ids.size:
                raise ValueError("Simulator write env_ids must not contain duplicates.")
            if ids.size == 0:
                return
        else:
            unique_ids = None
        if self._native_program is not None:
            self._native_program.execute(self._data, env_ids=unique_ids)
        if self._gravity is not None:
            self._gravity.execute(self._data, unique_ids)


def _named_joint(model: mtx.SceneModel, joint_name: str) -> mtx.Joint:
    joint = model.get_joint(joint_name)
    if joint is None:
        raise KeyError(f"Unknown joint {joint_name!r}.")
    return joint


def _named_body(model: mtx.SceneModel, body_name: str):
    body = model.get_body(body_name)
    if body is None:
        raise KeyError(f"Unknown body {body_name!r}.")
    return body


def _named_actuator(model: mtx.SceneModel, actuator_name: str):
    for actuator in model.actuators:
        if actuator.name == actuator_name:
            return actuator
    raise KeyError(f"Unknown actuator {actuator_name!r}.")


def _named_link(model: mtx.SceneModel, link_name: str):
    link = model.get_link(link_name)
    if link is None:
        raise KeyError(f"Unknown link {link_name!r}.")
    return link


def _named_geom(model: mtx.SceneModel, geom_name: str):
    geom = model.get_geom(geom_name)
    if geom is None:
        raise KeyError(f"Unknown geom {geom_name!r}.")
    return geom


__all__ = ["MotrixSimWriteCompiler"]
