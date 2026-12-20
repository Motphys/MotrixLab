# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""MotrixSim backend: scene compilation, translation surface and live behavior."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeAlias

import motrixsim as mtx
import numpy as np
import torch

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.scene.base import BodyCfg, RobotCfg
from motrix_env_core.config.scene.geometry import GeomCfg
from motrix_env_core.math.kinematics import KinematicTree
from motrix_env_core.sim.body import resolved_key_pose
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import (
    ActuatorType,
    GeomSpec,
    GeomType,
    SimModelCompiler,
)
from motrix_env_core.sim.terrain import HeightFieldGrid
from motrix_env_motrixsim_common.kinematics import kinematic_tree

FloatArray: TypeAlias = np.ndarray


class MotrixSimModelCompiler(SimModelCompiler):
    """Assemble the neutral model surface against one MotrixSim scene model."""

    def __init__(self, model: mtx.SceneModel, entity_map: SceneEntityMap) -> None:
        super().__init__()
        self._model = model
        self._entity_map = entity_map
        self._defaults: mtx.SceneData | None = None
        self._native_dof: FloatArray | None = None
        self._initial_poses: FloatArray | None = None
        self._body_configs: dict[str, tuple[str, BodyCfg]] = {}
        self._joint_bodies: dict[str, str] = {}
        self._key_poses: dict[tuple[str, str], FloatArray] = {}

    @property
    def entity_map(self) -> SceneEntityMap:
        return self._entity_map

    def _begin_compile(self, scene: SceneCfg) -> None:
        self._defaults = None
        self._native_dof = None
        self._initial_poses = None
        self._key_poses = {}
        self._body_configs = {
            cfg.resolved_base_link_name: (name, cfg) for name, cfg in scene.iter_objs() if isinstance(cfg, BodyCfg)
        }
        self._joint_bodies = {
            joint: root
            for root, (name, _) in self._body_configs.items()
            for joint in self._entity_map.entities[name].joints.values()
        }

    def _native_initial_dof(self) -> FloatArray:
        if self._native_dof is None:
            self._native_dof = np.asarray(self._model.compute_init_dof_pos(), dtype=np.float32)
        return self._native_dof

    def _configured_pose(self, body: str, key_pose: str) -> FloatArray:
        cache_key = (body, key_pose)
        if cache_key not in self._key_poses:
            entry = self._body_configs.get(body)
            if entry is None or not isinstance(entry[1], RobotCfg):
                raise ValueError(f"Body {body!r} has no RobotCfg key poses.")
            name, cfg = entry
            joints = tuple(named_body(self._model, body).joints)
            for joint in joints:
                _single_dof_joint(joint)
            self._key_poses[cache_key] = resolved_key_pose(name, cfg, key_pose, tuple(joint.name for joint in joints))
        return self._key_poses[cache_key]

    def _initial_body_joint_position(self, body: str) -> FloatArray:
        entry = self._body_configs.get(body)
        if entry is not None:
            cfg = entry[1]
            if isinstance(cfg, RobotCfg) and cfg.key_pose.poses:
                return self._configured_pose(body, cfg.init_key_pose)
        indices = named_body(self._model, body).get_dof_pos_indices(include_floatingbase=False)
        return self._native_initial_dof()[indices]

    def _initial_link_poses(self) -> FloatArray:
        if self._initial_poses is None:
            dof_pos = self._native_initial_dof().copy()
            for body, (_, cfg) in self._body_configs.items():
                if isinstance(cfg, RobotCfg) and cfg.key_pose.poses:
                    indices = named_body(self._model, body).get_dof_pos_indices(include_floatingbase=False)
                    dof_pos[indices] = self._configured_pose(body, cfg.init_key_pose)
            # Private batch-1 state, separate from nominal parameter getters and
            # runtime overrides. All configured initial poses share one FK pass.
            data = mtx.SceneData(self._model, batch=[1])
            data.reset(
                self._model,
                dof_pos=dof_pos,
                dof_vel=np.zeros(self._model.num_dof_vel, dtype=np.float32),
                forward_kinematic=True,
            )
            # Own the snapshot independently of the temporary native data.
            self._initial_poses = np.asarray(self._model.get_link_poses(data), dtype=np.float32)[0].copy()
        return self._initial_poses

    def compile_initial_dof_position(self) -> torch.Tensor:
        """Native canonical default coordinates, without RobotCfg pose overlays.

        Configured initial joint/base/link queries instead use init_key_pose.
        """
        return torch.as_tensor(self._native_initial_dof().copy())

    def compile_initial_base_position(self, body: str | tuple[str, ...]) -> torch.Tensor:
        indices = [named_body(self._model, name).base_link.index for name in _parameter_names(body)]
        values = torch.as_tensor(self._initial_link_poses()[indices, :3].copy())
        return values[0] if isinstance(body, str) else values

    def compile_initial_base_quaternion(self, body: str | tuple[str, ...]) -> torch.Tensor:
        indices = [named_body(self._model, name).base_link.index for name in _parameter_names(body)]
        values = torch.as_tensor(self._initial_link_poses()[indices, 3:7].copy())
        return values[0] if isinstance(body, str) else values

    def compile_initial_body_joint_position(self, body: str | tuple[str, ...]) -> torch.Tensor:
        """Joint coordinates excluding floating base; native defaults retain ball quaternions."""
        names = _parameter_names(body)
        values = _stack_body_coordinates(
            names, [self._initial_body_joint_position(name) for name in names], "initial joint position"
        )
        return torch.as_tensor(values[0] if isinstance(body, str) else values)

    def compile_initial_joint_position(self, joints: tuple[str, ...]) -> torch.Tensor:
        values = []
        for name in joints:
            joint = _single_dof_joint(named_joint(self._model, name))
            body = self._joint_bodies.get(name)
            entry = self._body_configs.get(body) if body is not None else None
            if entry is not None and isinstance(entry[1], RobotCfg) and entry[1].key_pose.poses:
                body_joints = tuple(named_body(self._model, body).joints)
                index = next(index for index, item in enumerate(body_joints) if item.name == name)
                values.append(self._configured_pose(body, entry[1].init_key_pose)[index])
            else:
                values.append(self._native_initial_dof()[joint.dof_pos_index])
        return torch.as_tensor(np.asarray(values, dtype=np.float32))

    def compile_joint_position_limits(self, joints: tuple[str, ...]) -> torch.Tensor:
        limits = np.asarray(
            [_single_dof_joint(named_joint(self._model, name)).range for name in joints], dtype=np.float32
        ).reshape(-1, 2)
        return torch.as_tensor(limits)

    def compile_actuator_joint_position(self, actuators: tuple[str, ...], key_pose: str) -> torch.Tensor:
        values = []
        for name in actuators:
            actuator = named_actuator(self._model, name)
            if actuator.target_type != "joint":
                raise ValueError(f"Actuator {name!r} must target a single-DOF joint for a named key pose.")
            joint = _single_dof_joint(named_joint(self._model, actuator.target_name))
            body = self._joint_bodies.get(joint.name)
            if body is None:
                raise ValueError(f"Actuator {name!r} joint {joint.name!r} has no configured RobotCfg key poses.")
            pose = self._configured_pose(body, key_pose)
            body_joints = tuple(named_body(self._model, body).joints)
            index = next(index for index, item in enumerate(body_joints) if item.name == joint.name)
            values.append(pose[index])
        return torch.as_tensor(np.asarray(values, dtype=np.float32))

    def compile_initial_link_quaternion(self, links: str | tuple[str, ...]) -> torch.Tensor:
        indices = (
            named_link(self._model, links).index
            if isinstance(links, str)
            else [named_link(self._model, name).index for name in links]
        )
        return torch.as_tensor(self._initial_link_poses()[indices, 3:7].copy())

    def compile_geom_specs(self, geom_names: str | tuple[str, ...]) -> dict[str, GeomSpec]:
        return _geom_specs(self._model, _parameter_names(geom_names))

    def compile_terrain_height(self, geom_name: str) -> HeightFieldGrid:
        geom = named_geom(self._model, geom_name)
        # Static root terrain only: local_pose is interpreted as world pose,
        # matching the existing height-field extraction (no parent composition).
        pose = np.asarray(geom.local_pose, dtype=np.float32).reshape(-1)
        quat_ijkw = pose[3:7]
        if isinstance(geom, (mtx.GeomPlane, mtx.GeomInfinitePlane)):
            # Rotation about z is harmless. A horizontal normal may point up
            # or down, but any tilt would make a constant-height grid invalid.
            qx, qy, qz, qw = quat_ijkw
            normal_xy = (2.0 * (qx * qz + qw * qy), 2.0 * (qy * qz - qw * qx))
            if not np.allclose(normal_xy, 0.0, atol=1e-5):
                raise ValueError(
                    f"TerrainHeightQuery requires plane geom {geom_name!r} to be horizontal, "
                    f"got quaternion {tuple(quat_ijkw)}."
                )
            return HeightFieldGrid(
                heights=torch.zeros((1, 1), dtype=torch.float64),
                origin=torch.zeros(2, dtype=torch.float64),
                spacing=torch.ones(2, dtype=torch.float64),
                z0=torch.zeros(1, dtype=torch.float64),
                constant=float(pose[2]),
                enabled=False,
            )
        if not isinstance(geom, mtx.GeomHField):
            raise ValueError(
                f"TerrainHeightQuery requires geom {geom_name!r} to be a horizontal plane "
                f"or carry a height field, got {type(geom).__name__}."
            )
        if abs(float(quat_ijkw[3])) < 1.0 - 1e-5:
            raise ValueError(
                f"TerrainHeightQuery requires geom {geom_name!r} to be world-aligned "
                f"(identity rotation), got quaternion {tuple(quat_ijkw)}."
            )
        return heightfield_grid(geom, position=tuple(pose[:3]))

    def compile_body_joint_names(self, body: str) -> tuple[str, ...]:
        joints = tuple(named_body(self._model, body).joints)
        for joint in joints:
            if joint.num_dof_pos != 1 or joint.num_dof_vel != 1:
                raise ValueError(
                    f"BodyJointNamesQuery requires single-DOF joints, but joint {joint.name!r} "
                    f"of body {body!r} has {joint.num_dof_pos} position and {joint.num_dof_vel} velocity DOFs."
                )
        return tuple(joint.name for joint in joints)

    def compile_body_joint_position_limits(self, body: str | tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(body)
        widths = tuple(named_body(self._model, name).num_joint_dof_pos for name in names)
        if len(set(widths)) != 1:
            raise ValueError(
                "Body joint position limits requires equal DOF counts to stack tuple targets; "
                f"got {dict(zip(names, widths, strict=True))}."
            )
        values = np.stack([_body_joint_position_limits(self._model, name) for name in names])
        return torch.as_tensor(values[0] if isinstance(body, str) else values)

    def compile_kinematic_tree(self, body: str) -> KinematicTree:
        return kinematic_tree(self._model, named_body(self._model, body).base_link.name)

    def compile_dof_position_limits(self) -> torch.Tensor:
        return torch.as_tensor(_dof_position_limits(self._model))

    def compile_actuator_kp(self, actuators: tuple[str, ...]) -> torch.Tensor:
        return torch.as_tensor(_nominal_actuator_kp(self._model, actuators))

    def compile_actuator_damping(self, actuators: tuple[str, ...]) -> torch.Tensor:
        return torch.as_tensor(_nominal_actuator_damping(self._model, actuators))

    def compile_actuator_control_range(self, actuators: tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(actuators)
        return torch.as_tensor(
            [
                actuator.ctrl_range if actuator.ctrl_range is not None else (-float("inf"), float("inf"))
                for actuator in (named_actuator(self._model, name) for name in names)
            ],
            dtype=torch.float32,
        )

    def compile_actuator_types(self, actuators: tuple[str, ...]) -> tuple[ActuatorType, ...]:
        names = _parameter_names(actuators)
        return tuple(ActuatorType(named_actuator(self._model, name).typ) for name in names)

    def compile_link_mass(self, links: str | tuple[str, ...]) -> torch.Tensor:
        values = torch.tensor(
            [named_link(self._model, name).mass for name in _parameter_names(links)], dtype=torch.float32
        )
        return values[0] if isinstance(links, str) else values

    def compile_link_center_of_mass(self, links: str | tuple[str, ...]) -> torch.Tensor:
        com = (
            np.asarray(
                [named_link(self._model, name).center_of_mass for name in _parameter_names(links)], dtype=np.float32
            )
            .reshape(-1, 3)
            .copy()
        )
        values = torch.as_tensor(com)
        return values[0] if isinstance(links, str) else values

    def compile_geom_friction(self, geoms: str | tuple[str, ...]) -> torch.Tensor:
        values = torch.as_tensor(
            np.asarray([named_geom(self._model, name).friction for name in _parameter_names(geoms)], dtype=np.float32)
        )
        return values[0] if isinstance(geoms, str) else values

    def compile_joint_armature(self, joints: tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(joints)
        return torch.as_tensor(
            np.asarray([named_joint(self._model, name).armature for name in names], dtype=np.float32)
        )

    def compile_joint_damping(self, joints: tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(joints)
        return torch.as_tensor(np.asarray([named_joint(self._model, name).damping for name in names], dtype=np.float32))

    def compile_joint_friction_loss(self, joints: tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(joints)
        return torch.as_tensor(
            np.asarray([named_joint(self._model, name).frictionloss for name in names], dtype=np.float32)
        )

    def compile_actuator_force_range(self, actuators: tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(actuators)
        return torch.as_tensor(
            [
                actuator.force_range if actuator.force_range is not None else (-float("inf"), float("inf"))
                for actuator in (named_actuator(self._model, name) for name in names)
            ],
            dtype=torch.float32,
        )

    def compile_link_inertia(self, links: str | tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(links)
        defaults = self._parameter_defaults()
        values = torch.as_tensor(
            np.asarray(
                [named_link(self._model, name).get_inertia_override(defaults)[0] for name in names], dtype=np.float32
            )
        )
        return values[0] if isinstance(links, str) else values

    def compile_geom_contact_response(self, geoms: str | tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(geoms)
        defaults = self._parameter_defaults()
        values = torch.as_tensor(
            np.asarray(
                [named_geom(self._model, name).get_contact_response_override(defaults)[0] for name in names],
                dtype=np.float32,
            )
        )
        return values[0] if isinstance(geoms, str) else values

    def compile_geom_contact_impedance(self, geoms: str | tuple[str, ...]) -> torch.Tensor:
        names = _parameter_names(geoms)
        defaults = self._parameter_defaults()
        values = torch.as_tensor(
            np.asarray(
                [named_geom(self._model, name).get_contact_impedance_override(defaults)[0] for name in names],
                dtype=np.float32,
            )
        )
        return values[0] if isinstance(geoms, str) else values

    def _parameter_defaults(self) -> mtx.SceneData:
        """Read nominal tensors through public getters on pristine model data."""
        # Temporary bridge until MotrixSim exposes high-level model-only getters
        # for link COM inertia and geom contact response/impedance. A private,
        # unmodified batch avoids reading randomized runtime overrides; parsing
        # low-level link/collider storage here would couple us to engine layout.
        # Replace this allocation with those getters when they become available.
        if self._defaults is None:
            self._defaults = mtx.SceneData(self._model, batch=[1])
        return self._defaults


def _stack_body_coordinates(names: tuple[str, ...], values: list[FloatArray], quantity: str) -> FloatArray:
    widths = tuple(value.shape[0] for value in values)
    if len(set(widths)) != 1:
        raise ValueError(
            f"Body {quantity} requires equal DOF counts to stack tuple targets; "
            f"got {dict(zip(names, widths, strict=True))}."
        )
    return np.stack(values)


def _parameter_names(names: str | tuple[str, ...]) -> tuple[str, ...]:
    names = (names,) if isinstance(names, str) else names
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Model query must declare non-empty target names.")
    if len(set(names)) != len(names):
        raise ValueError("Model query contains duplicate target names.")
    return names


def named_joint(model: mtx.SceneModel, name: str) -> mtx.Joint:
    joint = model.get_joint(name)
    if joint is None:
        raise KeyError(f"Unknown joint {name!r}.")
    return joint


def _single_dof_joint(joint: mtx.Joint) -> mtx.Joint:
    if joint.num_dof_pos != 1 or joint.num_dof_vel != 1:
        raise ValueError(
            f"Model query requires a single-DOF joint, but {joint.name!r} has "
            f"{joint.num_dof_pos} position and {joint.num_dof_vel} velocity DOFs."
        )
    return joint


def _nominal_actuator_kp(model: mtx.SceneModel, actuator_names: tuple[str, ...]) -> FloatArray:
    values = []
    for name in actuator_names:
        actuator = named_actuator(model, name)
        if not isinstance(actuator, mtx.PositionActuator):
            raise ValueError(
                "ActuatorKpQuery requires every actuator to carry kp, "
                f"but {actuator.name!r} ({type(actuator).__name__}) does not."
            )
        if actuator.kp is None:
            raise ValueError(f"ActuatorKpQuery requires actuator {actuator.name!r} to define kp.")
        values.append(float(actuator.kp))
    return np.asarray(values, dtype=np.float32)


def _nominal_actuator_damping(model: mtx.SceneModel, actuator_names: tuple[str, ...]) -> FloatArray:
    values = []
    for name in actuator_names:
        actuator = named_actuator(model, name)
        if not isinstance(actuator, mtx.PositionActuator):
            raise ValueError(
                "ActuatorDampingQuery requires every actuator to carry kd, "
                f"but {actuator.name!r} ({type(actuator).__name__}) does not."
            )
        if actuator.kd is None:
            raise ValueError(f"ActuatorDampingQuery requires actuator {actuator.name!r} to define kd.")
        values.append(float(actuator.kd))
    return np.asarray(values, dtype=np.float32)


def named_link(model: mtx.SceneModel, link_name: str) -> mtx.Link:
    link = model.get_link(link_name)
    if link is None:
        raise KeyError(f"Unknown link {link_name!r}.")
    return link


def named_geom(model: mtx.SceneModel, geom_name: str) -> mtx.Geom:
    geom = model.get_geom(geom_name)
    if geom is None:
        raise KeyError(f"Unknown geom {geom_name!r}.")
    return geom


def geom_size_dimensions(geom: mtx.Geom, *, allow_ellipsoid: bool = True) -> int:
    """Validate a size override target and return its number of active components."""
    if geom.shape == mtx.Shape.Sphere:
        return 1
    if geom.shape in (mtx.Shape.Capsule, mtx.Shape.Cylinder):
        return 2
    if geom.shape == mtx.Shape.Ellipsoid and not allow_ellipsoid:
        raise NotImplementedError(f"Warp geom size override does not support ellipsoid {geom.name!r}.")
    if geom.shape in (mtx.Shape.Cuboid, mtx.Shape.Ellipsoid):
        return 3
    raise ValueError(f"Geom size requires resizable primitives, got geom {geom.name!r}.")


def _local_name_map(names: tuple[str, ...], cfg: BodyCfg, *, entity: str) -> dict[str, str]:
    """Remove this attachment's exact decoration from its owned engine names."""
    prefix, suffix = cfg.prefix or "", cfg.suffix or ""
    result = {}
    for engine_name in names:
        if (
            not engine_name.startswith(prefix)
            or not engine_name.endswith(suffix)
            or len(engine_name) < len(prefix) + len(suffix)
        ):
            raise ValueError(f"Entity {entity!r} engine name {engine_name!r} does not match its prefix/suffix.")
        end = len(engine_name) - len(suffix) if suffix else len(engine_name)
        local_name = engine_name[len(prefix) : end]
        if local_name in result:
            raise ValueError(f"Entity {entity!r} has duplicate local name {local_name!r}.")
        result[local_name] = engine_name
    return result


def build_scene_entity_map(
    model: mtx.SceneModel,
    scene: SceneCfg,
    entity_actuator_names: Mapping[str, Mapping[str, str]],
) -> SceneEntityMap:
    """Index owned names using attachment provenance, not transmission targets."""
    entities = {}
    root_links = {}
    actuators = tuple(model.actuators)
    actuator_names = tuple(actuator.name for actuator in actuators)
    if any(name is None for name in actuator_names):
        raise ValueError("Every actuator must have a name.")
    actuator_joint_targets = {
        actuator.name: actuator.target_name for actuator in actuators if actuator.target_type == "joint"
    }
    for name, cfg in scene.iter_objs():
        if isinstance(cfg, BodyCfg):
            body = named_body(model, cfg.resolved_base_link_name)
            joint_names = tuple(joint.name for joint in body.joints)
            link_names = tuple(link.name for link in body.links)
            link_indices = frozenset(link.index for link in body.links)
            sites = tuple(
                site.name
                for site in model.sites
                if site.name is not None and site.parent_link is not None and site.parent_link.index in link_indices
            )
            geoms = tuple(geom.name for link in body.links for geom in link.geoms if geom.name is not None)
            local_actuators = entity_actuator_names[name]
            # Preserve native actuator-axis order while retaining the local names
            # captured at attachment, including non-joint transmissions.
            actuator_local_names = {engine: local for local, engine in local_actuators.items()}
            body_actuators = {
                actuator_local_names[engine]: engine for engine in actuator_names if engine in actuator_local_names
            }
            entities[name] = EntityNames(
                joints=_local_name_map(joint_names, cfg, entity=name),
                links=_local_name_map(link_names, cfg, entity=name),
                geoms=_local_name_map(geoms, cfg, entity=name),
                sites=_local_name_map(sites, cfg, entity=name),
                actuators=body_actuators,
            )
            root_links[name] = body.base_link.name
        elif isinstance(cfg, GeomCfg):
            geom = named_geom(model, name)
            entities[name] = EntityNames(geoms={name: geom.name})
    return SceneEntityMap(
        entities=entities,
        root_links=root_links,
        actuator_names=actuator_names,
        sensor_names=tuple(model.sensors.names),
        actuator_joint_targets=actuator_joint_targets,
    )


def _dof_position_limits(model: mtx.SceneModel) -> FloatArray:
    limits = np.empty((model.num_dof_pos, 2), dtype=np.float32)
    limits[:, 0] = -np.inf
    limits[:, 1] = np.inf
    for joint in model.joints:
        position_slice = slice(joint.dof_pos_index, joint.dof_pos_index + joint.num_dof_pos)
        joint_limits = np.asarray(joint.range, dtype=np.float32).reshape(-1, 2)
        if joint_limits.shape[0] != joint.num_dof_pos:
            raise RuntimeError(
                f"Joint {joint.name!r} limits contain {joint_limits.shape[0]} position DOFs, "
                f"expected {joint.num_dof_pos}."
            )
        limits[position_slice] = joint_limits
    return limits


def _body_joint_position_limits(model: mtx.SceneModel, body_name: str) -> FloatArray:
    body = named_body(model, body_name)
    ranges = [np.asarray(joint.range, dtype=np.float32).reshape(-1, 2) for joint in body.joints]
    limits = np.concatenate(ranges, axis=0) if ranges else np.empty((0, 2), dtype=np.float32)
    if limits.shape[0] != body.num_joint_dof_pos:
        raise RuntimeError(
            f"Body {body_name!r} joint limits contain {limits.shape[0]} position DOFs, "
            f"expected {body.num_joint_dof_pos}."
        )
    return limits


_GEOM_TYPES: tuple[tuple[mtx.Shape, GeomType], ...] = (
    (mtx.Shape.Sphere, "sphere"),
    (mtx.Shape.Capsule, "capsule"),
    (mtx.Shape.Cylinder, "cylinder"),
    (mtx.Shape.Cuboid, "box"),
    (mtx.Shape.Ellipsoid, "ellipsoid"),
    (mtx.Shape.Plane, "plane"),
    (mtx.Shape.InfinitePlane, "infinite_plane"),
    (mtx.Shape.Mesh, "mesh"),
    (mtx.Shape.HField, "height_field"),
)


def _geom_specs(model: mtx.SceneModel, names: tuple[str, ...]) -> dict[str, GeomSpec]:
    specs = {}
    for name in names:
        geom = named_geom(model, name)
        specs[name] = GeomSpec(
            geom_type=next(kind for shape, kind in _GEOM_TYPES if geom.shape == shape),
            size=tuple(float(value) for value in np.asarray(geom.size, dtype=np.float32).reshape(-1)),
            local_pose=tuple(float(value) for value in np.asarray(geom.local_pose, dtype=np.float32).reshape(-1)),
        )
    return specs


def named_body(model: mtx.SceneModel, body_name: str) -> mtx.Body:
    body = model.get_body(body_name)
    if body is None:
        raise KeyError(f"Unknown body {body_name!r}.")
    return body


def named_actuator(model: mtx.SceneModel, actuator_name: str) -> mtx.Actuator:
    actuator = model.get_actuator(actuator_name)
    if actuator is None:
        raise KeyError(f"Unknown actuator {actuator_name!r}.")
    return actuator


def heightfield_grid(
    geom: mtx.GeomHField, *, position: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> HeightFieldGrid:
    """Build a bilinear grid in the geom frame or at a fixed world translation."""
    hfield = geom.hfield
    if hfield is None:
        raise ValueError(f"Terrain geom {geom.name!r} has no height field.")
    heights = np.ascontiguousarray(hfield.height_matrix, dtype=np.float32)
    nrow, ncol = heights.shape
    if nrow < 2 or ncol < 2:
        raise ValueError(
            f"TerrainHeightQuery requires geom {geom.name!r} to have at least 2 rows and 2 columns, "
            f"got height-field shape {heights.shape}."
        )
    x, y, z = position
    bound = np.asarray(hfield.bound, dtype=np.float32)
    extent_x, extent_y = float(bound[3]), float(bound[4])
    spacing = np.asarray(
        [2.0 * extent_x / (ncol - 1), 2.0 * extent_y / (nrow - 1)],
        dtype=np.float32,
    )
    origin = np.asarray([float(x) - extent_x, float(y) - extent_y], dtype=np.float32)
    # Export one shared, immutable grid: the float64 conversion happens
    # once here instead of in every consuming term.
    return HeightFieldGrid(
        heights=torch.as_tensor(heights, dtype=torch.float64).contiguous(),
        origin=torch.as_tensor(origin, dtype=torch.float64).contiguous(),
        spacing=torch.as_tensor(spacing, dtype=torch.float64).contiguous(),
        z0=torch.as_tensor([z], dtype=torch.float64),
        constant=0.0,
        enabled=True,
    )
