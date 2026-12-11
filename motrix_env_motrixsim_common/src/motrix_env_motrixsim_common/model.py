# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Host-side metadata derived from the compiled MotrixSim model."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, TypeAlias

import motrixsim as mtx
import numpy as np
import torch

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.scene.base import BodyCfg, RobotCfg
from motrix_env_core.mdp.terrain import HeightFieldGrid
from motrix_env_core.sim.body import assemble_body_model, resolved_key_pose
from motrix_env_core.sim.model import (
    ActuatorSpec,
    ActuatorType,
    BodyModel,
    GeomSpec,
    GeomType,
    ModelQuery,
    SimModel,
    SimModelCompiler,
)
from motrix_env_motrixsim_common.kinematics import kinematic_tree

FloatArray: TypeAlias = np.ndarray
IntArray: TypeAlias = np.ndarray


class MotrixSimModelCompiler(SimModelCompiler):
    """Compile pristine host model facts onto the backend device."""

    def __init__(self, model: mtx.SceneModel, device: str | torch.device = "cpu") -> None:
        self._model = model
        self._target_device = torch.device(device)
        self._others: dict[str, Any] = {}
        self._defaults: mtx.SceneData | None = None

    def compile(self, scene: SceneCfg, queries: Mapping[str, ModelQuery]) -> SimModel:
        with self._target_device:
            return super().compile(scene, queries)

    def _begin_compile(self) -> None:
        self._others = {}

    def compile_geom_specs(self, key: str, geom_names: tuple[str, ...]) -> None:
        self._others[key] = _geom_specs(self._model, geom_names)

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

    def _build_model(self, scene: SceneCfg) -> SimModel:
        actuators = _actuator_specs(self._model.actuators)
        init_dof_pos = np.asarray(self._model.compute_init_dof_pos(), dtype=np.float32)
        bodies = _build_body_models(self._model, scene, actuators, init_dof_pos)
        return SimModel(
            actuators=actuators,
            init_dof_pos=torch.as_tensor(init_dof_pos),
            bodies=bodies,
            others=self._others,
        )

    def compile_height_field_data(self, key: str, geom_name: str) -> None:
        self._others[key] = heightfield_grid(named_geom(self._model, geom_name), geom_name)

    def compile_body_joint_position_limits(self, key: str, body: str) -> None:
        lower, upper = _body_joint_position_limits(self._model, body)
        self._others[key] = (
            torch.as_tensor(lower),
            torch.as_tensor(upper),
        )

    def compile_kinematic_tree(self, key: str, body: str, device: str | None) -> None:
        scene_body = self._model.get_body(body)
        if scene_body is None:
            raise KeyError(f"Unknown body {body!r}.")
        self._others[key] = kinematic_tree(
            self._model, scene_body.base_link.name, device=str(self._target_device) if device is None else device
        )

    def compile_dof_position_limits(self, key: str) -> None:
        lower, upper = _dof_position_limits(self._model)
        self._others[key] = (
            torch.as_tensor(lower),
            torch.as_tensor(upper),
        )

    def compile_actuator_kp(self, key: str, actuator_names: tuple[str, ...] | None) -> None:
        self._others[key] = torch.as_tensor(_nominal_actuator_kp(self._model, actuator_names))

    def compile_actuator_kd(self, key: str, actuator_names: tuple[str, ...] | None) -> None:
        self._others[key] = torch.as_tensor(_nominal_actuator_kd(self._model, actuator_names))

    def compile_link_mass(self, key: str, body: str) -> None:
        self._others[key] = float(named_link(self._model, body).mass)

    def compile_body_masses(self, key: str, body: str, links: tuple[str, ...] | None) -> None:
        # ``body`` names the body tree root (unlike compile_link_mass, which
        # addresses a single link); ``links=None`` covers the whole subtree in
        # tree order, otherwise exactly the named links in the given order.
        scene_body = self._model.get_body(body)
        if scene_body is None:
            raise KeyError(f"Unknown body {body!r}.")
        body_links = {link.name: link for link in scene_body.links}
        if links is None:
            masses = [link.mass for link in scene_body.links]
        else:
            try:
                masses = [body_links[name].mass for name in links]
            except KeyError as exc:
                raise KeyError(f"Link {exc.args[0]!r} is not part of body {body!r}.") from None
        self._others[key] = torch.as_tensor(masses, dtype=torch.float32)

    def compile_link_center_of_mass(self, key: str, body: str) -> None:
        com = np.asarray(named_link(self._model, body).center_of_mass, dtype=np.float32).reshape(3)
        self._others[key] = torch.as_tensor(com)

    def compile_geom_friction(self, key: str, geom: str) -> None:
        self._others[key] = torch.as_tensor(named_geom(self._model, geom).friction, dtype=torch.float32)

    def compile_joint_armature(self, key: str, joints: tuple[str, ...]) -> None:
        names = _parameter_names(key, joints)
        self._others[key] = torch.as_tensor(
            np.asarray([named_joint(self._model, name).armature for name in names], dtype=np.float32),
        )

    def compile_joint_damping(self, key: str, joints: tuple[str, ...]) -> None:
        names = _parameter_names(key, joints)
        self._others[key] = torch.as_tensor(
            np.asarray([named_joint(self._model, name).damping for name in names], dtype=np.float32),
        )

    def compile_joint_friction_loss(self, key: str, joints: tuple[str, ...]) -> None:
        names = _parameter_names(key, joints)
        self._others[key] = torch.as_tensor(
            np.asarray([named_joint(self._model, name).frictionloss for name in names], dtype=np.float32),
        )

    def compile_actuator_force_range(self, key: str, actuators: tuple[str, ...]) -> None:
        names = _parameter_names(key, actuators)
        self._others[key] = torch.as_tensor(
            np.asarray(
                [named_actuator(self._model, name).force_range or (-float("inf"), float("inf")) for name in names],
                dtype=np.float32,
            ),
        )

    def compile_link_inertia(self, key: str, links: tuple[str, ...]) -> None:
        names = _parameter_names(key, links)
        defaults = self._parameter_defaults()
        self._others[key] = torch.as_tensor(
            np.asarray(
                [named_link(self._model, name).get_inertia_override(defaults)[0] for name in names], dtype=np.float32
            ),
        )

    def compile_geom_contact_response(self, key: str, geoms: tuple[str, ...]) -> None:
        names = _parameter_names(key, geoms)
        defaults = self._parameter_defaults()
        self._others[key] = torch.as_tensor(
            np.asarray(
                [named_geom(self._model, name).get_contact_response_override(defaults)[0] for name in names],
                dtype=np.float32,
            ),
        )

    def compile_geom_contact_impedance(self, key: str, geoms: tuple[str, ...]) -> None:
        names = _parameter_names(key, geoms)
        defaults = self._parameter_defaults()
        self._others[key] = torch.as_tensor(
            np.asarray(
                [named_geom(self._model, name).get_contact_impedance_override(defaults)[0] for name in names],
                dtype=np.float32,
            ),
        )


def heightfield_grid(geom: mtx.Geom, geom_name: str, *, geom_local: bool = False) -> HeightFieldGrid:
    if not isinstance(geom, mtx.GeomHField) or geom.hfield is None:
        raise ValueError(
            f"HeightFieldDataQuery requires geom {geom_name!r} to carry a height field, got {type(geom).__name__}."
        )
    hfield = geom.hfield
    x = y = z = 0.0
    if not geom_local:
        pose = geom.local_pose
        x, y, z = pose[:3]
        quat_ijkw = pose[3:7]
        if abs(float(quat_ijkw[3])) < 1.0 - 1e-5:
            raise ValueError(
                f"HeightFieldDataQuery requires geom {geom_name!r} to be world-aligned "
                f"(identity rotation), got quaternion {tuple(quat_ijkw)}."
            )
    heights = np.ascontiguousarray(np.asarray(hfield.height_matrix, dtype=np.float32))
    nrow, ncol = heights.shape
    bound = np.asarray(hfield.bound, dtype=np.float32)
    extent_x, extent_y = float(bound[3]), float(bound[4])
    spacing = np.asarray(
        [2.0 * extent_x / max(ncol - 1, 1), 2.0 * extent_y / max(nrow - 1, 1)],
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


def _parameter_names(key: str, names: tuple[str, ...]) -> tuple[str, ...]:
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"Model query {key!r} must declare non-empty target names.")
    if len(set(names)) != len(names):
        raise ValueError(f"Model query {key!r} contains duplicate target names.")
    return names


def _nominal_actuator_kp(model: mtx.SceneModel, actuator_names: tuple[str, ...] | None) -> FloatArray:
    values = []
    actuators = model.actuators if actuator_names is None else (named_actuator(model, name) for name in actuator_names)
    for actuator in actuators:
        if not isinstance(actuator, mtx.PositionActuator):
            raise ValueError(
                "ActuatorKpQuery requires every actuator to carry kp, "
                f"but {actuator.name!r} ({type(actuator).__name__}) does not."
            )
        values.append(float(actuator.kp))
    return np.asarray(values, dtype=np.float32)


def _nominal_actuator_kd(model: mtx.SceneModel, actuator_names: tuple[str, ...] | None) -> FloatArray:
    values = []
    actuators = model.actuators if actuator_names is None else (named_actuator(model, name) for name in actuator_names)
    for actuator in actuators:
        if not isinstance(actuator, mtx.PositionActuator):
            raise ValueError(
                "ActuatorKdQuery requires every actuator to carry kd, "
                f"but {actuator.name!r} ({type(actuator).__name__}) does not."
            )
        if actuator.kd is None:
            raise ValueError(f"ActuatorKdQuery requires actuator {actuator.name!r} to define kd.")
        values.append(float(actuator.kd))
    return np.asarray(values, dtype=np.float32)


def _as_pair(values: Iterable[float] | None) -> tuple[float, float] | None:
    if values is None:
        return None
    lo, hi = (float(value) for value in values)
    return (lo, hi)


def _actuator_specs(actuators: Iterable[mtx.Actuator]) -> tuple[ActuatorSpec, ...]:
    specs = []
    for actuator in actuators:
        if actuator.name is None:
            raise ValueError("Every actuator must have a name.")
        specs.append(
            ActuatorSpec(
                name=actuator.name,
                actuator_type=ActuatorType(actuator.typ),
                target_name=actuator.target_name,
                ctrl_range=_as_pair(actuator.ctrl_range),
                force_range=_as_pair(actuator.force_range),
            )
        )
    return tuple(specs)


@dataclass(frozen=True)
class _BodyFacts:
    """Engine-side facts extracted for one body, before the shared FK pass."""

    name: str
    cfg: BodyCfg
    body: mtx.Body
    joint_names: tuple[str, ...]
    joint_pos_limits: tuple[FloatArray, FloatArray] | None
    link_names: tuple[str, ...]
    link_indices: list[int]
    joint_dof: IntArray
    init_joint_pos: FloatArray | None


def _body_facts(model: mtx.SceneModel, name: str, cfg: BodyCfg) -> _BodyFacts:
    body = named_body(model, cfg.resolved_base_link_name)
    joints = tuple(body.joints)
    for joint in joints:
        if joint.num_dof_pos != 1:
            raise ValueError(
                f"BodyModel requires single-dof joints, but joint {joint.name!r} of body {name!r} "
                f"has {joint.num_dof_pos} position DOFs."
            )
    joint_names = tuple(joint.name for joint in joints)
    robot_cfg = cfg if isinstance(cfg, RobotCfg) else None
    init_joint_pos = (
        resolved_key_pose(name, robot_cfg, robot_cfg.init_key_pose, joint_names)
        if robot_cfg is not None and robot_cfg.key_pose.poses
        else None
    )
    return _BodyFacts(
        name=name,
        cfg=cfg,
        body=body,
        joint_names=joint_names,
        joint_pos_limits=_body_joint_position_limits(model, cfg.resolved_base_link_name) if joints else None,
        link_names=tuple(link.name for link in body.links),
        link_indices=[link.index for link in body.links],
        joint_dof=np.asarray(body.get_dof_pos_indices(include_floatingbase=False), dtype=np.int64),
        init_joint_pos=init_joint_pos,
    )


def _build_body_models(
    model: mtx.SceneModel,
    scene: SceneCfg,
    scene_actuators: tuple[ActuatorSpec, ...],
    default_dof: FloatArray,
) -> dict[str, BodyModel]:
    """Assemble one ``BodyModel`` per ``BodyCfg`` declared in the scene."""
    facts = [_body_facts(model, name, cfg) for name, cfg in scene.iter_objs() if isinstance(cfg, BodyCfg)]
    if not facts:
        return {}

    # One FK evaluation on batch-1 data: each body's key-pose override
    # touches only its own joints, so all overrides compose into a single
    # init configuration.
    init_dof = default_dof.copy()
    for fact in facts:
        if fact.init_joint_pos is not None:
            init_dof[fact.joint_dof] = fact.init_joint_pos
    data = mtx.SceneData(model, batch=[1])
    data.reset(
        model,
        dof_pos=init_dof,
        dof_vel=np.zeros((model.num_dof_vel,), dtype=np.float32),
        forward_kinematic=True,
    )
    link_poses = np.asarray(model.get_link_poses(data), dtype=np.float32)[0]

    bodies = {}
    for fact in facts:
        robot_cfg = fact.cfg if isinstance(fact.cfg, RobotCfg) else None
        poses = link_poses[fact.link_indices]
        base_pose = np.asarray(fact.body.get_pose(data), dtype=np.float32).reshape(7)
        bodies[fact.name] = assemble_body_model(
            name=fact.name,
            base_link_name=fact.cfg.resolved_base_link_name,
            link_names=fact.link_names,
            joint_names=fact.joint_names,
            joint_pos_limits=fact.joint_pos_limits,
            scene_actuators=scene_actuators,
            init_base_position=base_pose[:3],
            init_base_quat=base_pose[3:],
            init_link_positions=poses[:, :3],
            init_link_quats=poses[:, 3:7],
            robot_cfg=robot_cfg,
        )
    return bodies


def _dof_position_limits(model: mtx.SceneModel) -> tuple[FloatArray, FloatArray]:
    lower = np.full((model.num_dof_pos,), -np.inf, dtype=np.float32)
    upper = np.full((model.num_dof_pos,), np.inf, dtype=np.float32)
    for joint in model.joints:
        position_slice = slice(joint.dof_pos_index, joint.dof_pos_index + joint.num_dof_pos)
        limits = np.asarray(joint.range, dtype=np.float32).reshape(-1, 2)
        if limits.shape[0] != joint.num_dof_pos:
            raise RuntimeError(
                f"Joint {joint.name!r} limits contain {limits.shape[0]} position DOFs, expected {joint.num_dof_pos}."
            )
        lower[position_slice] = limits[:, 0]
        upper[position_slice] = limits[:, 1]
    return lower, upper


def _body_joint_position_limits(model: mtx.SceneModel, body_name: str) -> tuple[FloatArray, FloatArray]:
    body = named_body(model, body_name)
    ranges = [np.asarray(joint.range, dtype=np.float32).reshape(-1, 2) for joint in body.joints]
    limits = np.concatenate(ranges, axis=0) if ranges else np.empty((0, 2), dtype=np.float32)
    if limits.shape[0] != body.num_joint_dof_pos:
        raise RuntimeError(
            f"Body {body_name!r} joint limits contain {limits.shape[0]} position DOFs, "
            f"expected {body.num_joint_dof_pos}."
        )
    return limits[:, 0].copy(), limits[:, 1].copy()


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


def named_joint(model: mtx.SceneModel, name: str) -> mtx.Joint:
    joint = model.get_joint(name)
    if joint is None:
        raise KeyError(f"Unknown joint {name!r}.")
    return joint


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
