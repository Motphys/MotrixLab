# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""MotrixSim backend: scene compilation, translation surface and live behavior."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, TypeAlias

import motrixsim as mtx
import numpy as np
import torch

from motrix_env_core.config import SimCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.scene.base import BodyCfg, RobotCfg
from motrix_env_core.mdp.terrain import HeightFieldGrid
from motrix_env_core.sim.backend import RenderConfig, SimBackend, SimRenderer
from motrix_env_core.sim.body import assemble_body_model, resolved_key_pose
from motrix_env_core.sim.model import (
    ActuatorSpec,
    ActuatorType,
    BodyModel,
    GeomSpec,
    GeomType,
    SimModel,
    SimModelCompiler,
)
from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_motrixsim.compiler import MotrixSimSceneCompiler
from motrix_env_motrixsim.kinematics import kinematic_tree
from motrix_env_motrixsim.renderer import MotrixSimRenderer
from motrix_env_motrixsim.sim_data import compile_read_program
from motrix_env_motrixsim.write_compiler import MotrixSimWriteCompiler

FloatArray: TypeAlias = np.ndarray
IntArray: TypeAlias = np.ndarray


class MotrixSimModelCompiler(SimModelCompiler):
    """Assemble the neutral model surface against one MotrixSim scene model."""

    def __init__(self, model: mtx.SceneModel) -> None:
        self._model = model
        self._others: dict[str, Any] = {}
        self._defaults: mtx.SceneData | None = None

    def _begin_compile(self) -> None:
        self._others = {}

    def _build_model(self, scene: SceneCfg) -> SimModel:
        actuators = _actuator_specs(self._model.actuators)
        init_dof_pos = np.asarray(self._model.compute_init_dof_pos(), dtype=np.float32)
        bodies = _build_body_models(self._model, scene, actuators, init_dof_pos)
        return SimModel(
            actuators=actuators,
            init_dof_pos=torch.from_numpy(init_dof_pos),
            others=self._others,
            bodies=bodies,
        )

    def compile_geom_specs(self, key: str, geom_names: tuple[str, ...]) -> None:
        self._others[key] = _geom_specs(self._model, geom_names)

    def compile_height_field_data(self, key: str, geom_name: str) -> None:
        geom = _named_geom(self._model, geom_name)
        if not isinstance(geom, mtx.GeomHField) or geom.hfield is None:
            raise ValueError(
                f"HeightFieldDataQuery requires geom {geom_name!r} to carry a height field, got {type(geom).__name__}."
            )
        hfield = geom.hfield
        pose = np.asarray(geom.local_pose, dtype=np.float32).reshape(-1)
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
        origin = np.asarray([float(pose[0]) - extent_x, float(pose[1]) - extent_y], dtype=np.float32)
        # Export one shared, immutable grid: the float64 conversion happens
        # once here instead of in every consuming term.
        self._others[key] = HeightFieldGrid(
            heights=torch.from_numpy(heights).to(torch.float64).contiguous(),
            origin=torch.from_numpy(origin).to(torch.float64).contiguous(),
            spacing=torch.from_numpy(spacing).to(torch.float64).contiguous(),
            z0=torch.as_tensor([pose[2]], dtype=torch.float64),
            constant=0.0,
            enabled=True,
        )

    def compile_body_joint_position_limits(self, key: str, body: str) -> None:
        lower, upper = _body_joint_position_limits(self._model, body)
        self._others[key] = (torch.from_numpy(lower), torch.from_numpy(upper))

    def compile_kinematic_tree(self, key: str, body: str, device: str) -> None:
        scene_body = self._model.get_body(body)
        if scene_body is None:
            raise KeyError(f"Unknown body {body!r}.")
        self._others[key] = kinematic_tree(self._model, scene_body.base_link.name, device=device)

    def compile_dof_position_limits(self, key: str) -> None:
        lower, upper = _dof_position_limits(self._model)
        self._others[key] = (torch.from_numpy(lower), torch.from_numpy(upper))

    def compile_actuator_kp(self, key: str, actuator_names: tuple[str, ...] | None) -> None:
        self._others[key] = torch.from_numpy(_nominal_actuator_kp(self._model, actuator_names))

    def compile_actuator_kd(self, key: str, actuator_names: tuple[str, ...] | None) -> None:
        self._others[key] = torch.from_numpy(_nominal_actuator_kd(self._model, actuator_names))

    def compile_link_mass(self, key: str, body: str) -> None:
        self._others[key] = float(_named_link(self._model, body).mass)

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
        com = np.asarray(_named_link(self._model, body).center_of_mass, dtype=np.float32).reshape(3)
        self._others[key] = torch.from_numpy(com)

    def compile_geom_friction(self, key: str, geom: str) -> None:
        self._others[key] = torch.as_tensor(_named_geom(self._model, geom).friction, dtype=torch.float32)

    def compile_joint_armature(self, key: str, joints: tuple[str, ...]) -> None:
        names = _parameter_names(key, joints)
        self._others[key] = torch.as_tensor(
            np.asarray([_named_joint(self._model, name).armature for name in names], dtype=np.float32)
        )

    def compile_joint_damping(self, key: str, joints: tuple[str, ...]) -> None:
        names = _parameter_names(key, joints)
        self._others[key] = torch.as_tensor(
            np.asarray([_named_joint(self._model, name).damping for name in names], dtype=np.float32)
        )

    def compile_joint_friction_loss(self, key: str, joints: tuple[str, ...]) -> None:
        names = _parameter_names(key, joints)
        self._others[key] = torch.as_tensor(
            np.asarray([_named_joint(self._model, name).frictionloss for name in names], dtype=np.float32)
        )

    def compile_actuator_force_range(self, key: str, actuators: tuple[str, ...]) -> None:
        names = _parameter_names(key, actuators)
        self._others[key] = torch.as_tensor(
            np.asarray(
                [_named_actuator(self._model, name).force_range or (-float("inf"), float("inf")) for name in names],
                dtype=np.float32,
            )
        )

    def compile_link_inertia(self, key: str, links: tuple[str, ...]) -> None:
        names = _parameter_names(key, links)
        defaults = self._parameter_defaults()
        self._others[key] = torch.as_tensor(
            np.asarray(
                [_named_link(self._model, name).get_inertia_override(defaults)[0] for name in names], dtype=np.float32
            )
        )

    def compile_geom_contact_response(self, key: str, geoms: tuple[str, ...]) -> None:
        names = _parameter_names(key, geoms)
        defaults = self._parameter_defaults()
        self._others[key] = torch.as_tensor(
            np.asarray(
                [_named_geom(self._model, name).get_contact_response_override(defaults)[0] for name in names],
                dtype=np.float32,
            )
        )

    def compile_geom_contact_impedance(self, key: str, geoms: tuple[str, ...]) -> None:
        names = _parameter_names(key, geoms)
        defaults = self._parameter_defaults()
        self._others[key] = torch.as_tensor(
            np.asarray(
                [_named_geom(self._model, name).get_contact_impedance_override(defaults)[0] for name in names],
                dtype=np.float32,
            )
        )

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


def _parameter_names(key: str, names: tuple[str, ...]) -> tuple[str, ...]:
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"Model query {key!r} must declare non-empty target names.")
    if len(set(names)) != len(names):
        raise ValueError(f"Model query {key!r} contains duplicate target names.")
    return names


def _named_joint(model: mtx.SceneModel, name: str) -> mtx.Joint:
    joint = model.get_joint(name)
    if joint is None:
        raise KeyError(f"Unknown joint {name!r}.")
    return joint


def _nominal_actuator_kp(model: mtx.SceneModel, actuator_names: tuple[str, ...] | None) -> FloatArray:
    values = []
    actuators = model.actuators if actuator_names is None else (_named_actuator(model, name) for name in actuator_names)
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
    actuators = model.actuators if actuator_names is None else (_named_actuator(model, name) for name in actuator_names)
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


def _named_link(model: mtx.SceneModel, link_name: str) -> mtx.Link:
    link = model.get_link(link_name)
    if link is None:
        raise KeyError(f"Unknown link {link_name!r}.")
    return link


def _named_geom(model: mtx.SceneModel, geom_name: str) -> mtx.Geom:
    geom = model.get_geom(geom_name)
    if geom is None:
        raise KeyError(f"Unknown geom {geom_name!r}.")
    return geom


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
    body = _named_body(model, cfg.resolved_base_link_name)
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
    body = _named_body(model, body_name)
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
        geom = _named_geom(model, name)
        specs[name] = GeomSpec(
            geom_type=next(kind for shape, kind in _GEOM_TYPES if geom.shape == shape),
            size=tuple(float(value) for value in np.asarray(geom.size, dtype=np.float32).reshape(-1)),
            local_pose=tuple(float(value) for value in np.asarray(geom.local_pose, dtype=np.float32).reshape(-1)),
        )
    return specs


class MotrixSimBackend(SimBackend):
    """MotrixSim backend: scene compilation at construction plus live behavior."""

    name = "motrixsim"

    def __init__(self, scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        self._model: mtx.SceneModel = MotrixSimSceneCompiler().compile(scene, sim, render=render)
        self._data: mtx.SceneData = mtx.SceneData(self._model, batch=[num_envs])
        self._step_status = np.zeros(num_envs, dtype=np.int32)
        self._model_compiler = MotrixSimModelCompiler(self._model)
        self._write_compiler = MotrixSimWriteCompiler(self._model, self._data)

    @property
    def model_compiler(self) -> SimModelCompiler:
        return self._model_compiler

    def _compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        return compile_read_program(self._model, self._data, queries)

    @property
    def num_dof_pos(self) -> int:
        return self._model.num_dof_pos

    @property
    def num_dof_vel(self) -> int:
        return self._model.num_dof_vel

    @property
    def num_actuators(self) -> int:
        return self._model.num_actuators

    def create_renderer(
        self,
        config: RenderConfig,
        *,
        num_envs: int,
        render_spacing: float,
    ) -> SimRenderer:
        return MotrixSimRenderer(
            self._model,
            lambda: self._data,
            config,
            num_envs=num_envs,
            render_spacing=render_spacing,
            system_camera=self._scene.system_camera,
        )

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        """Advance the simulator and optionally write per-row status codes."""
        if result is None:
            self._model.step_n(self._data, substeps)
            return
        if result.device.type == "cpu" and result.is_contiguous():
            # The NumPy view lets the engine write directly into caller-owned storage.
            self._model.step_n(self._data, substeps, result=result.numpy())
            return
        self._model.step_n(self._data, substeps, result=self._step_status)
        result.copy_(torch.from_numpy(self._step_status))

    def sample_terrain_height(self, geom_name: str, env_ids: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        """Sample terrain height; torch public contract bridged to numpy at the engine edge."""
        geom = self._model.get_geom(geom_name)
        if geom is None:
            raise KeyError(f"Unknown terrain geom {geom_name!r}.")
        if hasattr(geom, "sample_height"):
            mask = np.zeros((self._data.shape[0],), dtype=bool)
            mask[env_ids.detach().cpu().numpy()] = True
            points = np.ascontiguousarray(xy.detach().cpu().numpy(), dtype=np.float32)
            return torch.as_tensor(geom.sample_height(self._data[mask], points), dtype=torch.float32)
        height = float(geom.local_pose[2])
        return torch.full(xy.shape[:-1], height, dtype=torch.float32)

    @property
    def write_compiler(self) -> MotrixSimWriteCompiler:
        return self._write_compiler


def _named_body(model: mtx.SceneModel, body_name: str) -> mtx.Body:
    body = model.get_body(body_name)
    if body is None:
        raise KeyError(f"Unknown body {body_name!r}.")
    return body


def _named_actuator(model: mtx.SceneModel, actuator_name: str) -> mtx.Actuator:
    for actuator in model.actuators:
        if actuator.name == actuator_name:
            return actuator
    raise KeyError(f"Unknown actuator {actuator_name!r}.")


__all__ = ["MotrixSimBackend"]
