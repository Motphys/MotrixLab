# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Go2 flat- and rough-terrain walk configuration and environment registration."""

from dataclasses import replace

from motrix_robots.unitree import UnitreeGo2Robot

from motrix_env_core import registry
from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    ContactReportField,
    ContactSensorReduce,
    FlatTerrainCfg,
    HFieldTerrainCfg,
    KeyPoseCfg,
)
from motrix_env_core.config.scene.actuator import PositionActuatorCfg
from motrix_envs.config.scene import StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.walk.cfg import (
    Commands,
    ControlConfig,
    NoiseConfig,
    QuadrupedObservationCfg,
    QuadrupedSceneCfg,
    QuadrupedWalkEnvCfg,
    QuadrupedWalkRandomizationCfg,
    QuadrupedWalkTerrainSceneAssetsCfg,
    RewardConfig,
    RewardScales,
    VelocityCommandCfg,
)
from motrix_envs.locomotion.quadruped.walk.walk import QuadrupedWalkTask

_JOINT_NAMES = tuple(f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR") for joint in ("hip", "thigh", "calf"))
_FLAT_DEFAULT_ANGLES = (0.1, 0.8, -1.8) * 4
_FLAT_TERMINATION_GEOMS = tuple(f"base_collision_{index}" for index in range(3)) + tuple(
    f"{leg}_{part}" for leg in ("fl", "fr", "rl", "rr") for part in ("thigh_0", "calf_0", "calf_1")
)


def _flat_robot() -> UnitreeGo2Robot:
    """Go2 with the flat-walk recipe's low-gain position servos and stance."""

    return replace(
        UnitreeGo2Robot(),
        key_pose=KeyPoseCfg(joint_names=list(_JOINT_NAMES), poses={"default": list(_FLAT_DEFAULT_ANGLES)}),
        actuators={
            name.removesuffix("_joint"): PositionActuatorCfg(
                joint_name=name,
                kp=20.0,
                kv=0.5,
                ctrl_range=(angle - 25.0, angle + 25.0),
                force_range=(-23.7, 23.7),
            )
            for name, angle in zip(_JOINT_NAMES, _FLAT_DEFAULT_ANGLES)
        },
    )


@registry.envcfg("go2-walk-flat")
@configclass
class Go2WalkDirectEnvCfg(QuadrupedWalkEnvCfg):
    """Track walking commands with Unitree Go2 on flat ground.

    zh_CN: 控制 Unitree Go2 在平地上跟踪行走指令。
    """

    sim: SimCfg = SimCfg(dt=0.005, solver_iterations=1)
    control_config: ControlConfig = ControlConfig(action_scale=0.25, simulate_action_latency=False)
    initial_base_position: tuple[float, float, float] = (0.0, 0.0, 0.33)
    render_spacing: float = 0.0
    spawn_xy_range: float = 0.0
    gait_frequency: float = 2.0
    gait_schedule_enabled: bool = False
    # Body/leg collision geoms terminate the episode in addition to the base
    # tilt threshold that deployment also enforces.
    termination_min_up_z: float = 0.5
    termination_use_up_z: bool = False
    termination_geom_names: tuple[str, ...] = _FLAT_TERMINATION_GEOMS
    observation: QuadrupedObservationCfg = QuadrupedObservationCfg(
        gyro=0.25,
        joint_velocity=0.05,
        command=(2.0, 2.0, 0.25),
        linvel=2.0,
        value_linvel_first=True,
    )
    noise_config: NoiseConfig = NoiseConfig(
        level=1.0,
        scale_joint_angle=0.01,
        scale_joint_vel=1.5,
        scale_gyro=0.2,
        scale_gravity=0.05,
        scale_linvel=0.1,
        apply_to_value=False,
    )
    randomization: QuadrupedWalkRandomizationCfg = QuadrupedWalkRandomizationCfg(
        enabled=True,
        joint_pos_scale_range=(0.5, 1.5),
        base_lin_vel_noise=(1.0, 1.0, 1.0),
        base_ang_vel_noise=(0.5, 0.5, 0.5),
        kp_scale_range=(0.9, 1.1),
        damping_scale_range=(0.9, 1.1),
        base_mass_offset_range=(-1.5, 1.5),
        push_interval_steps=750,
        push_velocity_xy=1.0,
    )
    commands: Commands = Commands(
        velocity=VelocityCommandCfg(
            lower=(-1.0, -1.0, -1.0),
            upper=(1.0, 1.0, 1.0),
            standing_probability=0.1,
            standing_episode=True,
            standing_threshold=0.1,
            resampling_seconds_range=(10.0, 10.0),
        )
    )
    reward_config: RewardConfig = RewardConfig(
        scales=RewardScales(
            tracking_lin_vel=1.0,
            tracking_ang_vel=0.5,
            lin_vel_z=-2.0,
            ang_vel_xy=-0.05,
            base_height=0.0,
            action_rate=-0.01,
            similar_to_default=-0.1,
            feet_spacing=0.0,
            contact=0.96,
            swing_feet_z=-50.0,
            swing_contact=0.0,
            touchdown_velocity=0.0,
            flat_orientation=0.0,
            dof_acc=-2.5e-7,
            hip_position=0.0,
            base_com_position=0.0,
            hip_pos=-1.0,
            torques=-1.0e-5,
            dof_vel=-1.0e-3,
            feet_slip=-0.1,
        ),
        tracking_lin_vel_sigma=0.25,
        tracking_ang_vel_sigma=0.25,
        standing_similar_to_default_gain=11.0,
        swing_fraction=0.4,
        target_foot_height=0.1,
        swing_feet_z_penalty=True,
        only_positive_rewards=True,
        dof_acc_reduction="sum",
    )
    scene: QuadrupedSceneCfg = QuadrupedSceneCfg(
        contact_reduce=ContactSensorReduce.netforce,
        contact_data=[ContactReportField.found, ContactReportField.force],
        contact_force_threshold=0.1,
        objs=StandardSceneObjsCfg(
            floor=FlatTerrainCfg(material="mat_ground", friction=(0.6, 0.005, 0.0001)),
            robot=_flat_robot(),
        ),
    )

    def for_play(self) -> "Go2WalkDirectEnvCfg":
        cfg = super().for_play()
        return replace(cfg, noise_config=replace(cfg.noise_config, level=0.0))


@registry.envcfg("go2-walk-rough")
@configclass
class Go2WalkRoughDirectEnvCfg(QuadrupedWalkEnvCfg):
    """Track walking commands with Unitree Go2 on a procedural rough height field.

    zh_CN: 控制 Unitree Go2 在程序化粗糙高度场上跟踪行走指令。
    """

    render_spacing: float = 0.0
    spawn_xy_range: float = 4.0
    gait_schedule_enabled: bool = False
    randomization: QuadrupedWalkRandomizationCfg = QuadrupedWalkRandomizationCfg(
        enabled=True,
        joint_pos_noise=0.03,
        joint_vel_noise=0.1,
        base_lin_vel_noise=(0.1, 0.1, 0.0),
        base_ang_vel_noise=(0.1, 0.1, 0.1),
        action_delay_steps=(0, 1),
        kp_scale_range=(0.9, 1.1),
        damping_scale_range=(0.9, 1.1),
        sliding_friction_range=(0.4, 0.9),
        base_mass_scale_range=(0.9, 1.1),
        base_com_offset_noise=(0.01, 0.01, 0.005),
    )
    commands: Commands = Commands(
        velocity=VelocityCommandCfg(
            lower=(-0.5, -0.4, -1.0),
            upper=(1.0, 0.4, 1.0),
            standing_probability=0.1,
        )
    )
    scene: QuadrupedSceneCfg = QuadrupedSceneCfg(
        assets=QuadrupedWalkTerrainSceneAssetsCfg(),
        objs=StandardSceneObjsCfg(
            floor=HFieldTerrainCfg(
                hfield="terrain",
                material="mat_ground",
                friction=(0.6, 0.005, 0.0001),
            ),
            robot=UnitreeGo2Robot(),
        ),
    )
    reward_config: RewardConfig = RewardConfig(
        target_foot_height=0.1,
    )

    def for_play(self) -> "Go2WalkRoughDirectEnvCfg":
        cfg = super().for_play()
        return replace(cfg, noise_config=replace(cfg.noise_config, level=0.0))


registry.env("go2-walk-flat")(QuadrupedWalkTask)
registry.env("go2-walk-rough")(QuadrupedWalkTask)
