# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import motrixsim as mtx
import pytest
from motrix_robots.anymal import ANYMAL_C_ASSET_DIR, AnymalC
from motrix_robots.booster import BOOSTER_K1_ASSET_DIR, BoosterK1
from motrix_robots.dex_evt import DEX_EVT_ASSET_DIR, DexEvt
from motrix_robots.humanoid import HumanoidRobotCfg
from motrix_robots.microduck import MICRODUCK_ASSET_DIR, Microduck
from motrix_robots.quadruped import QuadrupedLegCfg, QuadrupedRobotCfg
from motrix_robots.unitree import (
    UNITREE_G1_ASSET_DIR,
    UNITREE_GO1_ASSET_DIR,
    UNITREE_GO2_ASSET_DIR,
    UnitreeG129Dof,
    UnitreeGo1Robot,
    UnitreeGo2Robot,
)

from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    ContactReportField,
    ContactSensorCfg,
    ContactSensorReduce,
    KeyPoseCfg,
    MjcfFileCfg,
    RobotCfg,
    SceneCfg,
    SceneObjsCfg,
    SiteCfg,
    UrdfFileCfg,
)
from motrix_env_core.config.scene.actuator import RefActuatorCfg
from motrix_env_core.sim.model import TerrainHeightQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_motrixsim.compiler import build_scene_model
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.walk.cfg import QuadrupedSceneCfg, QuadrupedWalkCfg


@configclass
class K1SceneObjsCfg(SceneObjsCfg):
    robot: BoosterK1 = BoosterK1()


@configclass
class G1SceneObjsCfg(SceneObjsCfg):
    robot: UnitreeG129Dof = UnitreeG129Dof()


@configclass
class Go1SceneObjsCfg(SceneObjsCfg):
    robot: UnitreeGo1Robot = UnitreeGo1Robot()


@configclass
class Go2SceneObjsCfg(SceneObjsCfg):
    robot: UnitreeGo2Robot = UnitreeGo2Robot()


@configclass
class DexEvtSceneObjsCfg(SceneObjsCfg):
    robot: DexEvt = DexEvt()


@configclass
class AnymalCSceneObjsCfg(SceneObjsCfg):
    robot: AnymalC = AnymalC()


@configclass
class MicroduckSceneObjsCfg(SceneObjsCfg):
    robot: Microduck = Microduck()


def test_builtin_robot_configs_are_registered():
    expected_types = {
        "anymal_c": AnymalC,
        "dex-evt": DexEvt,
        "g1-29dof": UnitreeG129Dof,
        "go1": UnitreeGo1Robot,
        "go2": UnitreeGo2Robot,
        "k1": BoosterK1,
        "microduck": Microduck,
    }

    assert set(expected_types).issubset(registry.list_registered_robots())
    for name, expected_type in expected_types.items():
        assert isinstance(registry.make_robot_config(name), expected_type)


def test_builtin_robot_configs_use_robot_only_files():
    anymal_c = AnymalC()
    k1 = BoosterK1()
    g1 = UnitreeG129Dof()
    go1 = UnitreeGo1Robot()
    go2 = UnitreeGo2Robot()
    dex_evt = DexEvt()
    microduck = Microduck()

    assert all(isinstance(robot, RobotCfg) for robot in (anymal_c, k1, g1, go1, go2, dex_evt, microduck))
    assert isinstance(anymal_c, QuadrupedRobotCfg)
    assert isinstance(anymal_c.model, MjcfFileCfg)
    assert all(isinstance(robot, HumanoidRobotCfg) for robot in (k1, g1, dex_evt, microduck))
    assert isinstance(k1.model, MjcfFileCfg)
    assert isinstance(g1.model, MjcfFileCfg)
    assert isinstance(go1, QuadrupedRobotCfg)
    assert isinstance(go1.model, MjcfFileCfg)
    assert isinstance(go2, QuadrupedRobotCfg)
    assert isinstance(go2.model, MjcfFileCfg)
    assert isinstance(dex_evt.model, UrdfFileCfg)
    assert Path(anymal_c.model.file).parent == ANYMAL_C_ASSET_DIR
    assert Path(k1.model.file).parent == BOOSTER_K1_ASSET_DIR
    assert Path(g1.model.file).parent == UNITREE_G1_ASSET_DIR
    assert Path(go1.model.file).parent == UNITREE_GO1_ASSET_DIR
    assert Path(go2.model.file).parent == UNITREE_GO2_ASSET_DIR
    assert Path(dex_evt.model.file).parent == DEX_EVT_ASSET_DIR
    assert Path(microduck.model.file).parent == MICRODUCK_ASSET_DIR
    assert Path(microduck.model.file).name == "microduck.xml"
    assert Path(k1.model.file).name == "k1_22dof.xml"
    assert Path(g1.model.file).name == "g1_29dof.xml"
    assert Path(go1.model.file).name == "go1_position_actuator.xml"
    assert Path(go2.model.file).name == "go2_mjx.xml"
    assert Path(dex_evt.model.file).name == "dex_evt.urdf"
    assert Path(anymal_c.model.file).name == "anymal_c.xml"


@pytest.mark.parametrize(
    ("robot", "foot_link_names"),
    [
        (UnitreeG129Dof(), ("left_ankle_roll_link", "right_ankle_roll_link")),
        (DexEvt(), ("ankle_roll_l_link", "ankle_roll_r_link")),
        (BoosterK1(), ("left_ankle_roll_link", "right_ankle_roll_link")),
        (Microduck(), ("ankle_left", "ankle_right")),
    ],
)
def test_builtin_humanoids_expose_foot_link_semantics(robot, foot_link_names):
    robot.validate("robot")

    assert robot.resolved_foot_link_names == foot_link_names

    robot.prefix = "robot_"
    assert robot.resolved_foot_link_names == tuple(f"robot_{name}" for name in foot_link_names)


def test_humanoid_robot_rejects_duplicate_foot_link_names():
    robot = UnitreeG129Dof(right_foot_link_name="left_ankle_roll_link")

    with pytest.raises(ValueError, match="foot link names must be unique"):
        robot.validate("robot")


@pytest.mark.parametrize(
    ("robot", "base_link_name"),
    [
        (UnitreeGo1Robot(), "trunk"),
        (UnitreeGo2Robot(), "base"),
    ],
)
def test_builtin_unitree_quadrupeds_expose_source_independent_semantics(robot, base_link_name):

    assert robot.base_link_name == base_link_name
    assert robot.foot_contact_geom_names == ("FL_foot", "FR_foot", "RL_foot", "RR_foot")
    assert tuple(robot.key_pose.joint_names) == (
        "FL_hip_joint",
        "FL_thigh_joint",
        "FL_calf_joint",
        "FR_hip_joint",
        "FR_thigh_joint",
        "FR_calf_joint",
        "RL_hip_joint",
        "RL_thigh_joint",
        "RL_calf_joint",
        "RR_hip_joint",
        "RR_thigh_joint",
        "RR_calf_joint",
    )
    assert len(robot.key_pose.poses["default"]) == len(robot.key_pose.joint_names)


def test_key_pose_cfg_validates_joint_order_and_named_pose_values():
    key_pose = KeyPoseCfg(
        joint_names=["hip", "knee"],
        poses={
            "standing": [0.0, 0.5],
            "crouching": [0.25, 1.0],
        },
    )

    key_pose.validate()

    with pytest.raises(ValueError, match="must contain 2 joint positions"):
        KeyPoseCfg(joint_names=["hip", "knee"], poses={"invalid": [0.0]}).validate()
    with pytest.raises(ValueError, match="joint_names must be unique"):
        KeyPoseCfg(joint_names=["hip", "hip"], poses={"invalid": [0.0, 0.0]}).validate()
    with pytest.raises(ValueError, match="joint positions must be finite"):
        KeyPoseCfg(joint_names=["hip"], poses={"invalid": [float("inf")]}).validate()


def test_quadruped_leg_model_references_are_optional():
    leg = QuadrupedLegCfg()
    leg.validate()

    assert leg.contact_geom_name is None

    robot = UnitreeGo2Robot(prefix="robot_")
    robot.legs.front_left = leg
    robot.validate("robot")

    assert robot.foot_contact_geom_names == (None, "robot_FR_foot", "robot_RL_foot", "robot_RR_foot")


def test_walk_presets_declare_contacts_for_their_robot() -> None:
    for name in ("go1-walk-flat", "go2-walk-flat", "anymalc-walk-flat"):
        cfg = registry.make_env_config(name)
        command = cfg.commands["velocity"]
        sensors = cfg.scene.sensors
        declared_geoms = tuple(sensors[query.selection.names[0]].name2 for query in command.feet.contacts)
        assert declared_geoms == cfg.scene.objs.robot.foot_contact_geom_names


def test_walk_presets_share_control_recipe_across_robots_and_terrain() -> None:
    reference = registry.make_env_config("go2-walk-flat")
    for robot in ("go1", "go2", "anymalc"):
        flat = registry.make_env_config(f"{robot}-walk-flat")
        rough = registry.make_env_config(f"{robot}-walk-rough")
        assert flat.scene.objs.robot.actuators == rough.scene.objs.robot.actuators
        assert flat.scene.objs.robot.key_pose == rough.scene.objs.robot.key_pose
        for cfg in (flat, rough):
            assert cfg.sim == reference.sim
            assert cfg.ctrl_dt == reference.ctrl_dt
            assert cfg.actions["joints"].action_scale == reference.actions["joints"].action_scale
            assert cfg.commands["velocity"].velocity == reference.commands["velocity"].velocity
            assert set(cfg.rewards) == set(reference.rewards)
            for name, term in cfg.rewards.items():
                assert term.func is reference.rewards[name].func
                assert term.weight == reference.rewards[name].weight
            assert set(cfg.events) == set(reference.events)
            for name, group in cfg.observations.items():
                expected = reference.observations[name]
                assert tuple(group.terms) == tuple(expected.terms)
                assert group.enable_corruption == expected.enable_corruption
                for term_name, term in group.terms.items():
                    assert term.func is expected.terms[term_name].func
                    assert term.scale == expected.terms[term_name].scale
                    assert term.noise == expected.terms[term_name].noise
            assert cfg.terminations["fallen"].params["minimum"] == reference.terminations["fallen"].params["minimum"]
        assert (
            rough.events["reset_state"].params["spawn_xy_range"] > flat.events["reset_state"].params["spawn_xy_range"]
        )


def test_walk_base_preserves_explicit_scene_and_term_parameters() -> None:
    robot = UnitreeGo2Robot()
    robot.actuators = {"servos": RefActuatorCfg(delay_min_lag=2, delay_max_lag=4)}
    scene = QuadrupedSceneCfg(objs=StandardSceneObjsCfg(robot=robot))
    scene.sensors.front_left_contact = ContactSensorCfg(
        name1="test_ground",
        name2="custom_foot",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )
    cfg = QuadrupedWalkCfg(scene=scene)
    ground = TerrainHeightQuery(selection=GeomSelector(entity=None, names="test_ground"))
    cfg.events["reset_state"].params["heightfield"] = ground
    cfg.events["reset_state"].params["spawn_xy_range"] = 0.2
    cfg.terminations["fallen"].params["minimum"] = 0.25
    cfg.validate()

    play = cfg.for_play()
    assert play.scene.sensors.front_left_contact == scene.sensors.front_left_contact
    assert play.events["reset_state"].params["heightfield"].selection.names == "test_ground"
    assert play.events["reset_state"].params["spawn_xy_range"] == 0.2
    assert play.terminations["fallen"].params["minimum"] == 0.25
    assert all(group.delay_max_lag == 0 for group in play.scene.objs.robot.actuators.values())
    assert cfg.scene.objs.robot.actuators["servos"].delay_min_lag == 2
    assert cfg.scene.objs.robot.actuators["servos"].delay_max_lag == 4


@pytest.mark.parametrize(
    ("threshold", "reduce", "data", "valid"),
    [
        (0.0, ContactSensorReduce.mindist, [ContactReportField.found], True),
        (1.0, ContactSensorReduce.netforce, [ContactReportField.found, ContactReportField.force], True),
        (0.0, ContactSensorReduce.netforce, [ContactReportField.force, ContactReportField.found], False),
        (1.0, ContactSensorReduce.mindist, [ContactReportField.found, ContactReportField.force], False),
        (1.0, ContactSensorReduce.netforce, [ContactReportField.found], False),
    ],
)
def test_walk_validates_explicit_contact_threshold_layout(
    threshold: float, reduce: ContactSensorReduce, data: list[ContactReportField], valid: bool
) -> None:
    cfg = registry.make_env_config("go2-walk-rough")
    declared = ContactSensorCfg(name1="custom_ground", name2="custom_foot", reduce=reduce, data=data)
    cfg.scene.sensors.front_left_contact = declared
    command = cfg.commands["velocity"]
    cfg.commands["velocity"] = replace(command, feet=replace(command.feet, contact_force_threshold=threshold))
    if threshold > 0:
        declarations = {
            name: replace(
                cfg.scene.sensors[name],
                reduce=ContactSensorReduce.netforce,
                data=[ContactReportField.found, ContactReportField.force],
            )
            for name in ("front_right_contact", "rear_left_contact", "rear_right_contact")
        }
        cfg.scene.sensors = replace(cfg.scene.sensors, **declarations)
    if not valid:
        with pytest.raises(ValueError, match="(found|force|netforce)"):
            cfg.validate()
        return
    cfg.validate()
    assert cfg.scene.sensors.front_left_contact == declared
    assert cfg.commands["velocity"].feet.contact_force_threshold == threshold


def test_walk_base_groups_are_independent_and_play_removes_noise() -> None:
    cfg = QuadrupedWalkCfg(scene=QuadrupedSceneCfg(objs=StandardSceneObjsCfg(robot=UnitreeGo2Robot())))
    other = QuadrupedWalkCfg(scene=QuadrupedSceneCfg(objs=StandardSceneObjsCfg(robot=UnitreeGo2Robot())))
    cfg.rewards["tracking_lin_vel"].params["sigma"] = 0.91
    assert other.rewards["tracking_lin_vel"].params["sigma"] != 0.91
    original_noise = cfg.observations["policy"].terms["gyro"].noise
    assert original_noise is not None

    play = cfg.for_play()

    for name, group in cfg.observations.items():
        for term_name, term in group.terms.items():
            assert play.observations[name].terms[term_name].noise is None
    assert cfg.observations["policy"].terms["gyro"].noise == original_noise


def test_flat_preset_instances_are_independent_and_support_repeated_play() -> None:
    cfg = registry.make_env_config("go2-walk-flat")
    other = registry.make_env_config("go2-walk-flat")
    base = QuadrupedWalkCfg(scene=QuadrupedSceneCfg(objs=StandardSceneObjsCfg(robot=UnitreeGo2Robot())))
    cfg.rewards["tracking_lin_vel"].params["sigma"] = 0.91
    assert other.rewards["tracking_lin_vel"].params["sigma"] != 0.91
    assert base.rewards["tracking_lin_vel"].params["sigma"] != 0.91
    cfg.scene.objs.robot.actuators = {"servos": RefActuatorCfg(delay_min_lag=1, delay_max_lag=2)}
    cfg.validate()

    play = cfg.for_play()
    repeated = play.for_play()

    play.validate()
    repeated.validate()
    assert set(play.events) == set(cfg.events) - {"randomize_kp", "randomize_damping", "randomize_mass", "push"}
    assert set(repeated.events) == set(play.events)
    assert repeated.commands["velocity"].velocity.resampling_seconds_range is None
    assert cfg.scene.objs.robot.actuators["servos"].delay_max_lag == 2


def test_walk_play_preserves_custom_events_and_accepts_removed_push() -> None:
    cfg = registry.make_env_config("go2-walk-rough")
    retained = "randomize_user_hook"
    cfg.events[retained] = replace(cfg.events["bootstrap_foot_history"])
    del cfg.events["push"]

    play = cfg.for_play()

    assert set(play.events) == set(cfg.events) - {"randomize_kp", "randomize_damping", "randomize_mass"}
    assert retained in play.events
    assert play.events["reset_state"].params["joint_pos_noise"] == 0.0
    assert play.commands["velocity"].velocity.resampling_seconds_range is None
    assert "randomize_kp" in cfg.events
    repeated = play.for_play()
    assert set(repeated.events) == set(play.events)
    assert repeated.commands["velocity"].velocity.resampling_seconds_range is None


def test_builtin_k1_robot_builds_model():
    robot = BoosterK1()
    model = build_scene_model(SceneCfg(objs=K1SceneObjsCfg(robot=robot)))

    assert model.body_names == ["trunk"]
    assert model.get_body("trunk").floatingbase is not None
    assert "left_hip_pitch_joint" in model.joint_names
    assert "right_ankle_roll_joint" in model.joint_names
    assert model.num_actuators == 22
    assert model.get_site("left_foot").parent_link.name == "left_ankle_roll_link"
    assert model.get_site("left_foot").local_pos == pytest.approx([0.026, 0.0, -0.038])
    assert model.get_site("right_foot").parent_link.name == "right_ankle_roll_link"
    assert model.get_site("right_foot").local_pos == pytest.approx([0.026, 0.0, -0.038])
    assert all(actuator.ctrl_range is not None for actuator in model.actuators)
    assert all(actuator.force_range is not None for actuator in model.actuators)
    assert [actuator.target_name for actuator in model.actuators] == robot.key_pose.joint_names
    assert len(robot.key_pose.poses["default"]) == len(model.actuators)


def test_builtin_k1_asset_contains_only_referenced_meshes():
    root = ET.parse(BoosterK1().model.file).getroot()
    referenced_meshes = {mesh.get("file") for mesh in root.findall("./asset/mesh")}
    packaged_meshes = {path.name for path in (BOOSTER_K1_ASSET_DIR / "meshes").iterdir() if path.is_file()}

    assert referenced_meshes == packaged_meshes


def test_builtin_k1_mjcf_names_every_collision_geom():
    root = ET.parse(BoosterK1().model.file).getroot()
    collision_names = [
        geom.get("name")
        for geom in root.findall("./worldbody//geom")
        if geom.get("contype", "1") != "0" or geom.get("conaffinity", "1") != "0"
    ]

    assert collision_names
    assert all(collision_names)
    assert len(collision_names) == len(set(collision_names))


def test_builtin_g1_robot_builds_model():
    model = build_scene_model(SceneCfg(objs=G1SceneObjsCfg()))

    assert "pelvis" in model.body_names
    assert "left_hip_pitch_joint" in model.joint_names
    assert "left_foot_contact_point" not in model.link_names
    assert model.get_site("left_foot_contact_point").parent_link.name == "left_ankle_roll_link"
    assert model.get_site("left_foot_contact_point").local_pos == pytest.approx([0.0, 0.0, -0.037])
    assert all(actuator.ctrl_range is not None for actuator in model.actuators)
    assert all(actuator.force_range is not None for actuator in model.actuators)


def test_builtin_go2_robot_builds_model():
    model = build_scene_model(SceneCfg(objs=Go2SceneObjsCfg()))

    assert model.body_names == ["base"]
    assert model.get_body("base").floatingbase is not None
    assert "FL_hip_joint" in model.joint_names
    assert "RR_calf_joint" in model.joint_names
    assert model.num_actuators == 12
    assert model.get_site("FL").parent_link.name == "FL_calf"
    assert model.get_site("RR").parent_link.name == "RR_calf"
    assert all(actuator.ctrl_range is not None for actuator in model.actuators)
    assert all(actuator.force_range is not None for actuator in model.actuators)


def test_builtin_anymal_c_robot_builds_without_navigation_markers():
    model = build_scene_model(SceneCfg(objs=AnymalCSceneObjsCfg()))

    assert model.body_names == ["base"]
    assert model.get_body("base").floatingbase is not None
    assert model.num_actuators == 12
    assert model.get_body("target_marker") is None
    assert model.get_body("robot_heading_arrow") is None
    assert model.get_body("desired_heading_arrow") is None


def test_builtin_go1_robot_builds_model():
    model = build_scene_model(SceneCfg(objs=Go1SceneObjsCfg()))

    assert model.body_names == ["trunk"]
    assert model.get_body("trunk").floatingbase is not None
    assert "FL_hip_joint" in model.joint_names
    assert "RR_calf_joint" in model.joint_names
    assert model.num_actuators == 12
    assert model.get_site("FL").parent_link.name == "FL_calf"
    assert model.get_site("RR").parent_link.name == "RR_calf"
    data = mtx.SceneData(model)
    assert model.get_sensor_values(["FL_pos", "FR_pos", "RL_pos", "RR_pos"], data).shape == (12,)
    assert all(isinstance(actuator, mtx.PositionActuator) for actuator in model.actuators)
    assert all(actuator.ctrl_range is not None for actuator in model.actuators)


def test_builtin_go2_asset_contains_all_referenced_meshes():
    root = ET.parse(UNITREE_GO2_ASSET_DIR / "go2_mjx.xml").getroot()
    referenced_meshes = {mesh.get("file") for mesh in root.findall("./asset/mesh")}
    packaged_meshes = {f"assets/{path.name}" for path in (UNITREE_GO2_ASSET_DIR / "assets").iterdir() if path.is_file()}

    assert referenced_meshes == packaged_meshes


def test_builtin_microduck_robot_builds_model():
    model = build_scene_model(SceneCfg(objs=MicroduckSceneObjsCfg()))

    assert model.body_names == ["trunk_base"]
    assert model.get_body("trunk_base").floatingbase is not None
    assert model.num_actuators == 14
    assert "left_hip_yaw" in model.joint_names
    assert "right_ankle" in model.joint_names
    assert model.get_site("left_foot").parent_link.name == "ankle_left"
    assert model.get_site("right_foot").parent_link.name == "ankle_right"
    assert all(actuator.ctrl_range is not None for actuator in model.actuators)
    assert all(actuator.force_range is not None for actuator in model.actuators)
    assert [actuator.target_name for actuator in model.actuators] == Microduck().key_pose.joint_names
    assert len(Microduck().key_pose.poses["default"]) == model.num_actuators


def test_builtin_microduck_asset_contains_only_referenced_meshes():
    root = ET.parse(MICRODUCK_ASSET_DIR / "microduck.xml").getroot()
    referenced_meshes = {mesh.get("file") for mesh in root.findall("./asset/mesh")}
    packaged_meshes = {path.name for path in (MICRODUCK_ASSET_DIR / "assets").iterdir() if path.is_file()}

    assert referenced_meshes == packaged_meshes


def test_builtin_dex_evt_robot_builds_model():
    model = build_scene_model(SceneCfg(objs=DexEvtSceneObjsCfg()))

    assert "pelvis" in model.body_names
    assert "hip_pitch_l_joint" in model.joint_names
    assert model.get_geom("pelvis_collision") is not None
    assert model.get_geom("waist_pitch_link_collision") is not None
    assert model.get_site("left_foot_contact_point").parent_link.name == "ankle_roll_l_link"
    assert model.get_site("left_foot_contact_point").local_pos == pytest.approx([0.045, 0.0, -0.058])
    assert all(actuator.ctrl_range is not None for actuator in model.actuators)
    assert all(actuator.force_range is not None for actuator in model.actuators)


def test_builtin_dex_evt_urdf_names_every_collision():
    root = ET.parse(DEX_EVT_ASSET_DIR / "dex_evt.urdf").getroot()
    collision_names = [
        collision.get("name") for link in root.findall("link") for collision in link.findall("collision")
    ]

    assert collision_names
    assert all(collision_names)
    assert len(collision_names) == len(set(collision_names))


def test_urdf_robot_rejects_site_with_unknown_parent_link():
    invalid_robot = DexEvt()
    invalid_robot.model.sites = [SiteCfg(name="probe", parent_link_name="missing_link")]

    @configclass
    class InvalidDexEvtSceneObjsCfg(SceneObjsCfg):
        robot: DexEvt = invalid_robot

    with pytest.raises(ValueError, match="Configured site parent links do not exist"):
        build_scene_model(SceneCfg(objs=InvalidDexEvtSceneObjsCfg()))
