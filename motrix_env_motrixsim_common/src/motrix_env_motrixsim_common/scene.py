# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import motrixsim as mtx
import numpy as np

from motrix_env_core.config.scene._utils import resolve_path
from motrix_env_core.config.scene.asset import (
    HFieldAssetCfg,
    MaterialCfg,
    ProceduralHFieldAssetCfg,
    SkyboxCfg,
    TextureCfg,
)
from motrix_env_core.config.scene.base import (
    BodyCfg,
    ModelFileCfg,
    SceneAssetCfg,
    SceneCfg,
    SceneObjCfg,
    SceneSensorCfg,
    SceneVisualCfg,
)
from motrix_env_core.config.scene.compiler import SceneCompiler
from motrix_env_core.config.scene.geometry import FlatTerrainCfg, GeomCfg, HFieldTerrainCfg
from motrix_env_core.config.scene.light import LightCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.config.scene.sensor import (
    ActuatorForceSensorCfg,
    ContactMatchKind,
    ContactReportField,
    ContactSensorCfg,
    ContactSensorReduce,
    FrameObjectKind,
    FrameRefKind,
    FrameSensorCfg,
    FrameSensorType,
    OrthographicCameraCfg,
    PinholeCameraCfg,
    RaycastCameraSensorCfg,
)
from motrix_env_core.config.scene.site import SiteCfg
from motrix_env_core.config.scene.urdf import UrdfFileCfg
from motrix_env_core.config.scene.validation import validate_scene_cfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.backend import RenderConfig
from motrix_env_motrixsim_common.actuators import apply_actuator_cfgs
from motrix_env_motrixsim_common.urdf import _iter_links, apply_link_sites, apply_urdf_cfgs

_CONTACT_REDUCE = {
    ContactSensorReduce.none: mtx.msd.ContactSensorReduce.None_,
    ContactSensorReduce.mindist: mtx.msd.ContactSensorReduce.MinDist,
    ContactSensorReduce.maxforce: mtx.msd.ContactSensorReduce.MaxForce,
    ContactSensorReduce.netforce: mtx.msd.ContactSensorReduce.NetForce,
}

_CONTACT_MATCH = {
    ContactMatchKind.geom: mtx.msd.ContactMatch.geom_pair,
    ContactMatchKind.link: mtx.msd.ContactMatch.link_pair,
    ContactMatchKind.subtree: mtx.msd.ContactMatch.subtree_pair,
}

_OBJECT_TYPE_FACTORY = {
    FrameObjectKind.site: mtx.msd.ObjectType.site,
    FrameObjectKind.geom: mtx.msd.ObjectType.geom,
    FrameObjectKind.link: mtx.msd.ObjectType.link,
    FrameObjectKind.link_inertia: mtx.msd.ObjectType.link_inertia,
}

_FRAME_SENSOR_TYPE = {
    FrameSensorType.framepos: mtx.msd.FrameSensorType.FramePos,
    FrameSensorType.framequat: mtx.msd.FrameSensorType.FrameQuat,
    FrameSensorType.framelinvel: mtx.msd.FrameSensorType.FrameLinVel,
    FrameSensorType.frameangvel: mtx.msd.FrameSensorType.FrameAngVel,
    FrameSensorType.framelinacc: mtx.msd.FrameSensorType.FrameLinAcc,
    FrameSensorType.xaxis: mtx.msd.FrameSensorType.XAxis,
    FrameSensorType.yaxis: mtx.msd.FrameSensorType.YAxis,
    FrameSensorType.zaxis: mtx.msd.FrameSensorType.ZAxis,
}


class MotrixSimSceneCompiler(SceneCompiler[mtx.SceneModel]):
    """Compile declarative scene configuration into a MotrixSim model."""

    def __init__(self) -> None:
        self.entity_actuator_names: dict[str, dict[str, str]] = {}

    def build_world(self, scene: SceneCfg) -> mtx.msd.World:
        self.entity_actuator_names = {}
        validate_scene_cfg(scene)
        world = mtx.msd.World() if scene.file is None else mtx.msd.from_file(str(resolve_path(scene.file)))
        for name, asset in scene.iter_assets():
            self._add_asset(world, name, asset)
        self._apply_visual(world, scene.visual)
        camera = scene.system_camera
        world.system_camera.elevation = camera.elevation
        world.system_camera.azimuth = camera.azimuth
        sites = [(name, obj) for name, obj in scene.iter_objs() if isinstance(obj, SiteCfg)]
        claimed: dict[str, str] = {}
        for name, obj in scene.iter_objs():
            if isinstance(obj, SiteCfg):
                continue
            if isinstance(obj, BodyCfg):
                self._attach_body(world, obj, name, sites, claimed)
            else:
                self._append_obj(world, name, obj)
        apply_link_sites(world, [(name, site) for name, site in sites if name not in claimed])
        for name, sensor in scene.iter_sensors():
            self._append_sensor(world, name, sensor)
        return world

    def configure_world(self, world: mtx.msd.World, sim: SimCfg) -> None:
        world.simulate_option.timestep = sim.dt
        if sim.solver_iterations is not None:
            world.simulate_option.constraint_solver_iterations = sim.solver_iterations
        if sim.solver_tolerance is not None:
            world.simulate_option.constraint_solver_tolerance = sim.solver_tolerance
        if sim.gravity is not None:
            world.simulate_option.gravity = list(sim.gravity)

    def compile(self, scene: SceneCfg, sim: SimCfg, *, render: RenderConfig | None = None) -> mtx.SceneModel:
        sim.validate()
        world = self.build_world(scene)
        self.configure_world(world, sim)
        if render is not None:
            world.system_camera.render_target = (
                mtx.msd.RenderTarget.Image if render.headless else mtx.msd.RenderTarget.Window
            )
            if render.record is not None:
                world.system_camera.resolution = [render.record.width, render.record.height]
        return world.build()

    def _load_model_world(self, model: ModelFileCfg) -> mtx.msd.World:
        if isinstance(model, MjcfFileCfg):
            world = mtx.msd.from_file(str(resolve_path(model.file)))
            self._apply_model_sites(world, model.sites)
            return world
        if isinstance(model, UrdfFileCfg):
            path = resolve_path(model.file)
            world = mtx.msd.from_str(path.read_text(), format="urdf", file_path=str(path))
            apply_urdf_cfgs(world, model)
            return world
        raise TypeError(f"MotrixSim does not support model file config {type(model).__name__}")

    @staticmethod
    def _apply_model_sites(world: mtx.msd.World, sites: list[SiteCfg]) -> None:
        for site in sites:
            if site.name is None:
                raise ValueError("Model file site entries require SiteCfg.name")
        apply_link_sites(world, [(site.name, site) for site in sites])

    def _add_asset(self, world: mtx.msd.World, name: str, cfg: SceneAssetCfg) -> None:
        if isinstance(cfg, TextureCfg):
            texture = mtx.msd.Texture()
            texture.name = name
            texture.source = mtx.msd.TextureSource.file(str(resolve_path(cfg.file)))
            texture.type_ = mtx.msd.TextureType.D2
            texture.color_space = mtx.msd.ColorSpace.Srgb if cfg.color_space == "srgb" else mtx.msd.ColorSpace.Linear
            texture.gen_mipmaps = cfg.gen_mipmaps
            world.assets.textures[name] = texture
            return
        if isinstance(cfg, SkyboxCfg):
            source = mtx.msd.BuildinAttr()
            source.rgb1 = list(cfg.color_top)
            source.rgb2 = list(cfg.color_bottom)
            source.width = float(cfg.width)
            source.height = float(cfg.height)
            source.markrgb = [1.0, 1.0, 1.0]

            texture = mtx.msd.Texture()
            texture.name = name
            texture.source = mtx.msd.TextureSource.gradient(source)
            texture.type_ = mtx.msd.TextureType.Skybox
            texture.color_space = mtx.msd.ColorSpace.Srgb if cfg.color_space == "srgb" else mtx.msd.ColorSpace.Linear
            texture.gen_mipmaps = cfg.gen_mipmaps
            world.assets.textures[name] = texture
            world.assets.skybox = name
            return
        if isinstance(cfg, MaterialCfg):
            material = mtx.msd.Material()
            material.name = name
            material.color = list(cfg.color)
            material.texture_name = cfg.texture
            material.tex_repeat = list(cfg.texture_repeat)
            material.tex_uniform = cfg.texture_uniform
            material.metallic = cfg.metallic
            material.roughness = cfg.roughness
            world.assets.materials[name] = material
            return
        if isinstance(cfg, HFieldAssetCfg):
            hfield = mtx.msd.HFieldSource()
            hfield.source_type = mtx.msd.HFieldSourceType.path(resolve_path(cfg.file))
            hfield.size = [extent / 2.0 for extent in cfg.size]
            hfield.height_scale = cfg.height_scale
            world.assets.hfields[name] = hfield
            return
        if isinstance(cfg, ProceduralHFieldAssetCfg):
            expected_shape = tuple(cfg.shape)
            heights = np.asarray(cfg.generator.generate(cfg.size, expected_shape), dtype=np.float32)
            if heights.shape != expected_shape:
                raise ValueError(
                    f"Terrain generator returned shape {heights.shape!r}, expected {expected_shape!r} "
                    f"for asset {name!r}"
                )
            if not np.all(np.isfinite(heights)):
                raise ValueError(f"Terrain generator returned non-finite heights for asset {name!r}")
            heights = np.ascontiguousarray(heights)

            hfield = mtx.msd.HFieldSource()
            hfield.source_type = mtx.msd.HFieldSourceType.buffer(heights.reshape(-1), name)
            hfield.nrow, hfield.ncol = heights.shape
            hfield.size = [extent / 2.0 for extent in cfg.size]
            hfield.height_scale = cfg.generator.height_scale
            world.assets.hfields[name] = hfield
            return
        raise TypeError(f"MotrixSim does not support scene asset config {type(cfg).__name__}")

    def _apply_visual(self, world: mtx.msd.World, cfg: SceneVisualCfg) -> None:
        if cfg.ambient_light_color is not None:
            world.visual.ambient_light.color = list(cfg.ambient_light_color)
        if cfg.ambient_light_brightness is not None:
            world.visual.ambient_light.brightness = cfg.ambient_light_brightness
        if cfg.head_light_color is not None:
            world.visual.head_light.color = list(cfg.head_light_color)
        if cfg.head_light_luminous_power is not None:
            world.visual.head_light.luminous_power = cfg.head_light_luminous_power
        if cfg.haze is not None:
            world.visual.haze = list(cfg.haze)
        if cfg.tone_mapping is not None:
            world.visual.tonemapping.method = (
                mtx.msd.ToneMappingMethod.None_ if cfg.tone_mapping == "none" else mtx.msd.ToneMappingMethod.Aces
            )

    def _configure_geom(self, geom: mtx.msd.Geometry, cfg: GeomCfg) -> None:
        geom.priority = cfg.priority
        geom.physics_material.friction = list(cfg.friction)
        geom.physics_material.condim = cfg.condim
        geom.collision_mask.collide_group = cfg.contype
        geom.collision_mask.collide_with = cfg.conaffinity
        if cfg.material is not None:
            geom.visual.material = cfg.material

    def _attach_body(
        self,
        world: mtx.msd.World,
        cfg: BodyCfg,
        body_name: str,
        sites: list[tuple[str, SiteCfg]],
        claimed: dict[str, str],
    ) -> None:
        model_world = self._load_model_world(cfg.model)
        apply_actuator_cfgs(model_world, cfg.actuators)
        # Ownership follows the final attached collection, independently of its
        # transmission targets. Capture local names before scene decoration.
        self.entity_actuator_names[body_name] = {
            actuator.name: cfg.resolve_name(actuator.name) for actuator in model_world.actuators
        }
        # Sites whose parent link belongs to this model mount before attach so
        # both the site name and its parent follow this body's decoration.
        model_links = {link.name for body in model_world.hierarchy.bodies for link in _iter_links(body.link)}
        owned = []
        for name, site in sites:
            if site.parent_link_name not in model_links:
                continue
            if name in claimed:
                raise ValueError(
                    f"Scene site {name!r} parent link {site.parent_link_name!r} exists in multiple "
                    f"attached bodies ({claimed[name]!r} and {body_name!r}). Use the decorated parent "
                    "link name or declare the site in the body's model file config."
                )
            claimed[name] = body_name
            owned.append((name, site))
        apply_link_sites(model_world, owned)
        world.attach(
            model_world,
            other_link_name=cfg.base_link_name,
            other_translation=cfg.translation,
            other_rotation=cfg.rotation,
            other_prefix=cfg.prefix,
            other_suffix=cfg.suffix,
        )

    def _append_obj(self, world: mtx.msd.World, name: str, cfg: SceneObjCfg) -> None:
        if isinstance(cfg, FlatTerrainCfg):
            geom = mtx.msd.Geometry()
            geom.name = name
            geom.shape = mtx.msd.ShapeType.InfinitePlane
            geom.position = [0.0, 0.0, cfg.height]
            self._configure_geom(geom, cfg)
            world.hierarchy.geoms.append(geom)
            return
        if isinstance(cfg, HFieldTerrainCfg):
            geom = mtx.msd.Geometry()
            geom.name = name
            geom.shape = mtx.msd.ShapeType.HField
            geom.hfield = cfg.hfield
            self._configure_geom(geom, cfg)
            world.hierarchy.geoms.append(geom)
            return
        if isinstance(cfg, LightCfg):
            desc = mtx.msd.DirectionalLightDesc()
            desc.illuminance = cfg.illuminance

            light = mtx.msd.Light()
            light.name = name
            light.type_ = mtx.msd.LightType.directional(desc)
            light.position = list(cfg.position)
            light.direction = list(cfg.direction)
            light.color = list(cfg.color)
            light.cast_shadows = cfg.cast_shadows
            world.hierarchy.lights.append(light)
            return
        raise TypeError(f"MotrixSim does not support scene object config {type(cfg).__name__}")

    def _object_type(self, kind: FrameObjectKind, name: str) -> mtx.msd.ObjectType:
        return _OBJECT_TYPE_FACTORY[kind](name)

    def _frame_ref(self, cfg: FrameSensorCfg) -> mtx.msd.FrameSensorRef:
        if cfg.ref_kind is FrameRefKind.local:
            return mtx.msd.FrameSensorRef.local()
        if cfg.ref_kind is FrameRefKind.world:
            return mtx.msd.FrameSensorRef.world()
        assert cfg.ref_object_type is not None and cfg.ref_object_name is not None
        return mtx.msd.FrameSensorRef.object(self._object_type(cfg.ref_object_type, cfg.ref_object_name))

    def _contact_match(self, world: mtx.msd.World, name: str, cfg: ContactSensorCfg) -> mtx.msd.ContactMatch:
        links = [link for body in world.hierarchy.bodies for link in _iter_links(body.link)]
        if cfg.kind is ContactMatchKind.geom:
            known = {geom.name for geom in world.hierarchy.geoms}
            known.update(geom.name for link in links for geom in link.geoms)
        else:
            known = {link.name for link in links}
        known.discard(None)
        # Native building panics on an unknown name; reject at the scene boundary
        # with an ordinary configuration error naming the sensor instead.
        for target in (cfg.name1, cfg.name2):
            if target not in known:
                raise ValueError(f"Contact sensor {name!r} references unknown {cfg.kind.value} {target!r}")
        return _CONTACT_MATCH[cfg.kind](cfg.name1, cfg.name2)

    def _append_sensor(self, world: mtx.msd.World, name: str, cfg: SceneSensorCfg) -> None:
        if isinstance(cfg, ActuatorForceSensorCfg):
            # Native building panics on an unknown actuator; reject at the
            # scene boundary with an ordinary configuration error instead.
            if cfg.actuator not in {actuator.name for actuator in world.actuators}:
                raise ValueError(f"Actuator force sensor {name!r} references unknown actuator {cfg.actuator!r}")
            sensor = mtx.msd.ActuatorSensor()
            sensor.name = name
            sensor.actuator = cfg.actuator
            world.sensors.actuator.append(sensor)
            return
        if isinstance(cfg, ContactSensorCfg):
            sensor = mtx.msd.ContactSensor()
            sensor.name = name
            sensor.match_ = self._contact_match(world, name, cfg)
            sensor.max_num = cfg.num
            sensor.reduce = _CONTACT_REDUCE[cfg.reduce]

            report = mtx.msd.ContactSensorReport()
            for field in ContactReportField:
                setattr(report, field.value, field in cfg.data)
            sensor.report = report
            world.sensors.contact.append(sensor)
            return
        if isinstance(cfg, FrameSensorCfg):
            sensor = mtx.msd.FrameSensor()
            sensor.name = name
            sensor.object_type = self._object_type(cfg.object_type, cfg.object_name)
            sensor.sensor_type = _FRAME_SENSOR_TYPE[cfg.sensor_type]
            sensor.ref_frame = self._frame_ref(cfg)
            world.sensors.frame.append(sensor)
            return
        if isinstance(cfg, RaycastCameraSensorCfg):
            sensor = mtx.msd.RaycastCameraSensor()
            sensor.name = name
            sensor.site = cfg.site
            sensor.width = cfg.width
            sensor.height = cfg.height
            if isinstance(cfg.projection, PinholeCameraCfg):
                p = cfg.projection
                sensor.projection = mtx.msd.CameraProjection.pinhole([p.fx, p.fy, p.cx, p.cy])
            elif isinstance(cfg.projection, OrthographicCameraCfg):
                p = cfg.projection
                sensor.projection = mtx.msd.CameraProjection.orthographic([p.pixel_size_x, p.pixel_size_y])
            sensor.near = cfg.near
            sensor.far = cfg.far
            sensor.update_period = cfg.update_period
            sensor.exclude = {
                "none": mtx.msd.LidarExclude.None_,
                "parent_body": mtx.msd.LidarExclude.ParentBody,
                "parent_subtree": mtx.msd.LidarExclude.ParentSubtree,
            }[cfg.exclude]
            sensor.include_geom_groups = (
                None if cfg.include_geom_groups is None else np.asarray(cfg.include_geom_groups, dtype=np.uint32)
            )
            outputs = mtx.msd.RaycastCameraOutputFields()
            native_fields = {
                "depth": "depth",
                "distance": "distance",
                "point": "point",
                "normal": "normal",
            }
            for field, native_field in native_fields.items():
                setattr(outputs, native_field, field in cfg.outputs)
            sensor.returns = outputs
            world.sensors.raycast_camera.append(sensor)
            return
        raise TypeError(f"MotrixSim does not support scene sensor config {type(cfg).__name__}")


def build_scene_world(scene: SceneCfg) -> mtx.msd.World:
    """Build a MotrixSim MSD world without compiling it into a model."""
    return MotrixSimSceneCompiler().build_world(scene)


def build_scene_model(scene: SceneCfg, sim: SimCfg | None = None) -> mtx.SceneModel:
    """Compile a scene with the MotrixSim backend."""
    return MotrixSimSceneCompiler().compile(scene, SimCfg() if sim is None else sim)
