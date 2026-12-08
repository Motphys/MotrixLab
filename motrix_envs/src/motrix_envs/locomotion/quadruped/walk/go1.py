# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Go1 flat- and rough-terrain walk configuration and environment registration."""

from dataclasses import replace

from motrix_robots.unitree import UnitreeGo1Robot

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


def _flat_robot() -> UnitreeGo1Robot:
    """Go1 with the flat-walk recipe's low-gain position servos and stance."""

    return replace(
        UnitreeGo1Robot(),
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


@registry.envcfg("go1-walk-flat")
@configclass
class Go1WalkDirectEnvCfg(QuadrupedWalkEnvCfg):
    """Track walking commands with Unitree Go1 on flat ground.

    zh_CN: 控制 Unitree Go1 在平地上跟踪行走指令。
    """

    sim: SimCfg = SimCfg(dt=0.005, solver_iterations=1)
    control_config: ControlConfig = ControlConfig(action_scale=0.25, simulate_action_latency=False)
    initial_base_position: tuple[float, float, float] = (0.0, 0.0, 0.33)
    render_spacing: float = 0.0
    spawn_xy_range: float = 0.0
    gait_frequency: float = 2.0
    gait_schedule_enabled: bool = False
    # The Go1 asset only carries a trunk collision geom; limb geoms are
    # commented out in the MJCF. The base tilt threshold stays active so
    # deployment keeps the same fall termination.
    termination_min_up_z: float = 0.5
    termination_use_up_z: bool = False
    termination_geom_names: tuple[str, ...] = ("trunk",)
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

    def for_play(self) -> "Go1WalkDirectEnvCfg":
        cfg = super().for_play()
        return replace(cfg, noise_config=replace(cfg.noise_config, level=0.0))


@registry.envcfg("go1-walk-rough")
@configclass
class Go1WalkRoughDirectEnvCfg(QuadrupedWalkEnvCfg):
    """Track walking commands with Unitree Go1 on a procedural rough height field.

    zh_CN: 控制 Unitree Go1 在程序化粗糙高度场上跟踪行走指令。
    """

    render_spacing: float = 0.0
    spawn_xy_range: float = 4.0
    control_config: ControlConfig = ControlConfig(action_scale=0.1)
    reward_config: RewardConfig = RewardConfig(
        scales=RewardScales(
            similar_to_default=-0.03,
            swing_contact=-1.0,
        ),
        # Tighten yaw-rate tracking (default 0.25) so the gait does not yaw/curve
        # while still satisfying the body-frame velocity-tracking reward.
        tracking_ang_vel_sigma=0.05,
        base_height_target=0.275,
    )

    scene: QuadrupedSceneCfg = QuadrupedSceneCfg(
        assets=QuadrupedWalkTerrainSceneAssetsCfg(),
        objs=StandardSceneObjsCfg(
            floor=HFieldTerrainCfg(
                hfield="terrain",
                material="mat_ground",
                friction=(0.6, 0.005, 0.0001),
            ),
            robot=UnitreeGo1Robot(),
        ),
    )


registry.env("go1-walk-flat")(QuadrupedWalkTask)
registry.env("go1-walk-rough")(QuadrupedWalkTask)
