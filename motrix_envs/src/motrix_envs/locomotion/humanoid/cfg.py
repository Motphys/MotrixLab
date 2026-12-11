# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared configuration for the manager-based humanoid velocity-tracking task.

Robot presets (``g1`` / ``k1`` / ``microduck`` / ``dex_evt``) provide the
scene and model element names; all task parameters live on the manager term
cfgs declared here. The fused kernel owns observations, rewards,
terminations, the gait-phase command clock, the penalty-scale curriculum,
rough-terrain spawn sampling, and terrain-height lookups. Compile-time model
queries (height-field grid, key-pose foot frames via FK) provide the static
data those terms consume. No environment subclass is needed.
"""

import re

from motrix_robots.humanoid import HumanoidRobotCfg

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    NoiseTerrainGeneratorCfg,
    ProceduralHFieldAssetCfg,
    SystemCameraCfg,
)
from motrix_env_core.manager import (
    ManagerActionsCfg,
    ManagerBasedEnvCfg,
    ManagerCommandsCfg,
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ManagerRewardsCfg,
    ManagerTerminationsCfg,
)
from motrix_env_core.manager.events import FuncEventCfg, ManagerEventsCfg
from motrix_env_core.manager.observations import FuncObservationCfg, ObservationTermCfg, UniformNoiseCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.manager.terminations import FuncTerminationCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.observations import (
    actions_obs,
    body_angular_velocity_obs,
    body_joint_pos_rel_obs,
    body_joint_vel_obs,
    body_linear_velocity_obs,
    body_projected_gravity_obs,
    command_obs,
)
from motrix_env_core.mdp.rewards import (
    alive_reward,
    tracking_ang_vel_z_reward,
    tracking_lin_vel_xy_reward,
)
from motrix_env_core.mdp.terminations import colliding_termination
from motrix_env_core.sim import (
    BodyJointPositionQuery,
    BodyJointVelocityQuery,
    GeomPairCollidingQuery,
    SitePositionQuery,
)
from motrix_env_core.sim.model import (
    ActuatorDampingQuery,
    ActuatorKpQuery,
    GeomFrictionQuery,
    InitialBodyJointPositionQuery,
    InitialLinkQuaternionQuery,
    LinkCenterOfMassQuery,
    LinkMassQuery,
    TerrainHeightQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    GeomFrictionWrite,
    LinkComWrite,
    LinkMassWrite,
)
from motrix_envs.config.scene import StandardSceneAssetsCfg, StandardSceneCfg
from motrix_envs.locomotion.humanoid.walk_manager_mdp.command import WalkCommandCfg
from motrix_envs.locomotion.humanoid.walk_manager_mdp.observations import gait_phase_obs
from motrix_envs.locomotion.humanoid.walk_manager_mdp.randomization import WalkRandomizationCfg
from motrix_envs.locomotion.humanoid.walk_manager_mdp.reset import (
    randomize_walk_base_com,
    randomize_walk_base_mass,
    randomize_walk_friction,
    randomize_walk_scale,
    reset_walk_state,
)
from motrix_envs.locomotion.humanoid.walk_manager_mdp.rewards import (
    PenaltyCloseFeetXyRewardCfg,
    feet_phase_reward,
    make_pose_reward_cfg,
    penalty_action_rate_reward,
    penalty_ang_vel_xy_reward,
    penalty_feet_ori_reward,
    penalty_orientation_reward,
)


@configclass
class TerrainSceneAssetsCfg(StandardSceneAssetsCfg):
    terrain: ProceduralHFieldAssetCfg = ProceduralHFieldAssetCfg(
        generator=NoiseTerrainGeneratorCfg(
            seed=0,
            height_scale=0.05,
            flip_y=True,
        ),
        size=(32.0, 32.0),
        shape=(320, 320),
    )


@configclass
class HumanoidWalkSceneCfg(StandardSceneCfg):
    """Standard humanoid-walk scene with consistent playback framing."""

    system_camera: SystemCameraCfg = SystemCameraCfg(distance=6.0, elevation=-20.0, azimuth=180.0)


@configclass
class WalkActionsCfg(ManagerActionsCfg):
    """Position action term shared with the WBT task family."""

    joint_position: JointPositionActionCfg = JointPositionActionCfg(action_scale=0.5)


@configclass
class WalkCommandsCfg(ManagerCommandsCfg):
    """Velocity-command term: sampling, gait clock, and penalty curriculum."""

    walk: WalkCommandCfg = WalkCommandCfg()


@configclass
class WalkRewardsCfg(ManagerRewardsCfg):
    """Reward terms of the humanoid velocity-tracking task."""

    tracking_lin_vel: FuncRewardCfg = FuncRewardCfg(
        func=tracking_lin_vel_xy_reward,
        params={
            "sigma": 0.25,
            "base_quat": RootLinkSelector("robot").quaternion,
            "base_lin_vel": RootLinkSelector("robot").linear_velocity,
            "command_name": "walk",
        },
        weight=4.0,
    )
    tracking_ang_vel: FuncRewardCfg = FuncRewardCfg(
        func=tracking_ang_vel_z_reward,
        params={
            "sigma": 0.25,
            "base_quat": RootLinkSelector("robot").quaternion,
            "base_ang_vel": RootLinkSelector("robot").angular_velocity,
            "command_name": "walk",
        },
        weight=3.0,
    )
    penalty_ang_vel_xy: FuncRewardCfg = FuncRewardCfg(
        func=penalty_ang_vel_xy_reward,
        params={
            "base_quat": RootLinkSelector("robot").quaternion,
            "base_ang_vel": RootLinkSelector("robot").angular_velocity,
        },
        weight=-1.0,
    )
    penalty_orientation: FuncRewardCfg = FuncRewardCfg(
        func=penalty_orientation_reward,
        params={"base_quat": RootLinkSelector("robot").quaternion},
        weight=-10.0,
    )
    penalty_action_rate: FuncRewardCfg = FuncRewardCfg(func=penalty_action_rate_reward, weight=-0.5)
    feet_phase: FuncRewardCfg = FuncRewardCfg(
        func=feet_phase_reward,
        params={
            "swing_height": 0.09,
            "feet_phase_sigma": 0.008,
            "heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")),
            "sole_l": SitePositionQuery(selection=SiteSelector(entity=None, names=("",))),
            "sole_r": SitePositionQuery(selection=SiteSelector(entity=None, names=("",))),
        },
        weight=5.0,
    )
    pose: FuncRewardCfg = make_pose_reward_cfg(pose_weights={}, weight=-0.5)
    penalty_close_feet_xy: PenaltyCloseFeetXyRewardCfg = PenaltyCloseFeetXyRewardCfg(weight=-10.0)
    penalty_feet_ori: FuncRewardCfg = FuncRewardCfg(
        func=penalty_feet_ori_reward,
        params={
            "initial_foot_quaternion": InitialLinkQuaternionQuery(selection=LinkSelector("robot")),
            "foot_quat": LinkSelector("robot").quaternion,
        },
        weight=-5.0,
    )
    alive: FuncRewardCfg = FuncRewardCfg(func=alive_reward, weight=10.0)


@configclass
class WalkTerminationsCfg(ManagerTerminationsCfg):
    colliding: FuncTerminationCfg = FuncTerminationCfg(func=colliding_termination)


def make_walk_terminations_cfg(termination_geoms: tuple[str, ...], ground_geom: str = "floor") -> WalkTerminationsCfg:
    """Declare exact robot/ground collision pairs shared by walk task metadata."""
    return WalkTerminationsCfg(
        colliding=FuncTerminationCfg(
            func=colliding_termination,
            params={
                "colliding": GeomPairCollidingQuery(
                    selection=GeomPairSelector(pairs=tuple((name, ground_geom) for name in termination_geoms))
                )
            },
        )
    )


@configclass
class WalkObservationsCfg(ManagerObservationsCfg):
    """Actor/critic observation layout of the humanoid velocity-tracking task."""

    @configclass
    class PolicyCfg(ManagerObservationGroupCfg):
        enable_corruption: bool = True

        terms: dict[str, ObservationTermCfg | None] = {
            "base_ang_vel": FuncObservationCfg(
                func=body_angular_velocity_obs,
                params={
                    "base_quat": RootLinkSelector("robot").quaternion,
                    "angular_velocity": RootLinkSelector("robot").angular_velocity,
                },
                scale=0.25,
            ),
            "projected_gravity": FuncObservationCfg(
                func=body_projected_gravity_obs, params={"base_quat": RootLinkSelector("robot").quaternion}
            ),
            "command": FuncObservationCfg(func=command_obs, params={"command_name": "walk"}),
            "joint_pos": FuncObservationCfg(
                func=body_joint_pos_rel_obs,
                params={
                    "joint_pos": BodyJointPositionQuery(selection=BodySelector("robot")),
                    "defaults": InitialBodyJointPositionQuery(selection=BodySelector("robot")),
                },
                scale=1.0,
                noise=UniformNoiseCfg(amplitude=0.01),
            ),
            "joint_vel": FuncObservationCfg(
                func=body_joint_vel_obs,
                params={"dof_vel": BodyJointVelocityQuery(selection=BodySelector("robot"))},
                scale=0.05,
                noise=UniformNoiseCfg(amplitude=2.0),
            ),
            "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
            "sin_phase": FuncObservationCfg(func=gait_phase_obs),
            "cos_phase": FuncObservationCfg(func=gait_phase_obs, params={"offset": 2}),
        }

    @configclass
    class ValueCfg(ManagerObservationGroupCfg):
        terms: dict[str, ObservationTermCfg | None] = {
            "base_lin_vel": FuncObservationCfg(
                func=body_linear_velocity_obs,
                params={
                    "base_quat": RootLinkSelector("robot").quaternion,
                    "linear_velocity": RootLinkSelector("robot").linear_velocity,
                },
                scale=2.0,
            ),
            "base_ang_vel": FuncObservationCfg(
                func=body_angular_velocity_obs,
                params={
                    "base_quat": RootLinkSelector("robot").quaternion,
                    "angular_velocity": RootLinkSelector("robot").angular_velocity,
                },
                scale=0.25,
            ),
            "projected_gravity": FuncObservationCfg(
                func=body_projected_gravity_obs, params={"base_quat": RootLinkSelector("robot").quaternion}
            ),
            "command": FuncObservationCfg(func=command_obs, params={"command_name": "walk"}),
            "joint_pos": FuncObservationCfg(
                func=body_joint_pos_rel_obs,
                params={
                    "joint_pos": BodyJointPositionQuery(selection=BodySelector("robot")),
                    "defaults": InitialBodyJointPositionQuery(selection=BodySelector("robot")),
                },
                scale=1.0,
            ),
            "joint_vel": FuncObservationCfg(
                func=body_joint_vel_obs,
                params={"dof_vel": BodyJointVelocityQuery(selection=BodySelector("robot"))},
                scale=0.05,
            ),
            "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
            "sin_phase": FuncObservationCfg(func=gait_phase_obs),
            "cos_phase": FuncObservationCfg(func=gait_phase_obs, params={"offset": 2}),
        }

    policy: PolicyCfg = PolicyCfg()
    value: ValueCfg = ValueCfg()


@configclass
class WalkEventsCfg(ManagerEventsCfg):
    humanoid_state: FuncEventCfg | None = None
    randomize_kp: FuncEventCfg | None = None
    randomize_damping: FuncEventCfg | None = None
    randomize_friction: FuncEventCfg | None = None
    randomize_link_mass: FuncEventCfg | None = None
    randomize_base_mass: FuncEventCfg | None = None
    randomize_base_com: FuncEventCfg | None = None
    push: FuncEventCfg | None = None


def make_walk_events_cfg(
    robot: HumanoidRobotCfg,
    *,
    ground_geom: str = "floor",
    spawn_xy_range: float = 0.0,
    randomization: WalkRandomizationCfg = WalkRandomizationCfg(),
) -> WalkEventsCfg:
    """Assemble state and independently enabled dynamics events from scene cfg facts."""
    base = BodySelector("robot")
    joints = JointSelector("robot")
    events = WalkEventsCfg(
        humanoid_state=FuncEventCfg(
            func=reset_walk_state,
            mode="reset",
            params={
                "initial_position": base.default_position,
                "initial_quaternion": base.default_quaternion,
                "default_joint_position": joints.default_position,
                "heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names=ground_geom)),
                "spawn_xy_range": spawn_xy_range,
                "writes": {
                    "position": base.write.position,
                    "rotation": base.write.quaternion,
                    "linear_velocity": base.write.linear_velocity,
                    "angular_velocity": base.write.angular_velocity,
                    "joints_position": joints.write.position,
                    "joints_velocity": joints.write.velocity,
                },
            },
        )
    )
    if not randomization.enabled:
        return events
    if randomization.kp_scale_range[1] > randomization.kp_scale_range[0]:
        events.randomize_kp = FuncEventCfg(
            func=randomize_walk_scale,
            mode="reset",
            params={
                "nominal": ActuatorKpQuery(selection=ActuatorSelector(entity=None)),
                "scale_range": randomization.kp_scale_range,
                "output": ActuatorKpWrite(selection=ActuatorSelector(entity=None)),
            },
        )
    if randomization.damping_scale_range[1] > randomization.damping_scale_range[0]:
        events.randomize_damping = FuncEventCfg(
            func=randomize_walk_scale,
            mode="reset",
            params={
                "nominal": ActuatorDampingQuery(selection=ActuatorSelector(entity=None)),
                "scale_range": randomization.damping_scale_range,
                "output": ActuatorDampingWrite(selection=ActuatorSelector(entity=None)),
            },
        )
    if (
        randomization.sliding_friction_range is not None
        and randomization.sliding_friction_range[1] > randomization.sliding_friction_range[0]
    ):
        events.randomize_friction = FuncEventCfg(
            func=randomize_walk_friction,
            mode="reset",
            params={
                "nominal": GeomFrictionQuery(selection=GeomSelector(entity=None, names=ground_geom)),
                "scale_range": randomization.sliding_friction_range,
                "output": GeomFrictionWrite(selection=GeomSelector(entity=None, names=(ground_geom,))),
            },
        )
    if randomization.link_mass_scale_range[1] > randomization.link_mass_scale_range[0]:
        nonbase = LinkSelector("robot", patterns=(f"(?!{re.escape(robot.base_link_name)}$).*",))
        events.randomize_link_mass = FuncEventCfg(
            func=randomize_walk_scale,
            mode="reset",
            params={
                "nominal": LinkMassQuery(selection=nonbase),
                "scale_range": randomization.link_mass_scale_range,
                "output": LinkMassWrite(selection=nonbase),
            },
        )
    if randomization.base_mass_offset_range[1] > randomization.base_mass_offset_range[0]:
        names = (robot.resolved_base_link_name,)
        events.randomize_base_mass = FuncEventCfg(
            func=randomize_walk_base_mass,
            mode="reset",
            params={
                "nominal": LinkMassQuery(selection=LinkSelector(entity=None, names=names)),
                "offset_range": randomization.base_mass_offset_range,
                "output": LinkMassWrite(selection=LinkSelector(entity=None, names=names)),
            },
        )
    if any(width > 0.0 for width in randomization.base_com_offset_noise):
        events.randomize_base_com = FuncEventCfg(
            func=randomize_walk_base_com,
            mode="reset",
            params={
                "nominal": LinkCenterOfMassQuery(
                    selection=LinkSelector(entity=None, names=robot.resolved_base_link_name)
                ),
                "noise": randomization.base_com_offset_noise,
                "output": LinkComWrite(selection=LinkSelector(entity=None, names=(robot.resolved_base_link_name,))),
            },
        )
    return events


@configclass
class HumanoidVelocityTrackingManagerEnvCfg(ManagerBasedEnvCfg):
    """Robot-agnostic manager-based humanoid velocity-tracking configuration.

    Term cfgs own their parameters directly: reward weights and sigmas on the
    reward terms, gait and curriculum knobs on ``commands.walk``, contact
    exact collision pairs on ``terminations.colliding.params``. The pairs
    are the single source of truth for termination and ground metadata.
    ``__post_init__`` propagates the ground geometry, terrain kind, and control
    dt to the consuming terms' explicit inputs.
    """

    scene: HumanoidWalkSceneCfg = HumanoidWalkSceneCfg()
    max_episode_seconds: float = 20.0
    sim: SimCfg = SimCfg(dt=0.005)
    ctrl_dt: float = 0.02

    events: WalkEventsCfg = WalkEventsCfg()
    actions: WalkActionsCfg = WalkActionsCfg()
    commands: WalkCommandsCfg = WalkCommandsCfg()
    observations: WalkObservationsCfg = WalkObservationsCfg()
    rewards: WalkRewardsCfg = WalkRewardsCfg()
    terminations: WalkTerminationsCfg = WalkTerminationsCfg()

    def __post_init__(self) -> None:
        robot = self.scene.objs.robot
        if not isinstance(robot, HumanoidRobotCfg):
            raise TypeError(f"humanoid walk scene robot must be HumanoidRobotCfg, got {type(robot).__name__}")
        if "default" not in robot.key_pose.poses:
            raise ValueError("humanoid walk robot must define key pose 'default'")

        collision_query = self.terminations.colliding.params.get("colliding")
        if (
            not isinstance(collision_query, GeomPairCollidingQuery)
            or not isinstance(collision_query.selection, GeomPairSelector)
            or not collision_query.selection.pairs
        ):
            raise ValueError("humanoid walk terminations.colliding requires a non-empty exact GeomPairCollidingQuery")
        collision_pairs = collision_query.selection.pairs
        ground_geom = collision_pairs[0][1]
        if not ground_geom or any(not name or ground != ground_geom for name, ground in collision_pairs):
            raise ValueError("humanoid walk collision pairs require non-empty names and one common ground geom second")

        if self.events.humanoid_state is None:
            self.events.humanoid_state = make_walk_events_cfg(robot, ground_geom=ground_geom).humanoid_state
        else:
            self.events.humanoid_state.params["heightfield"] = TerrainHeightQuery(
                selection=GeomSelector(entity=None, names=ground_geom)
            )
        if self.events.randomize_friction is not None:
            self.events.randomize_friction.params["nominal"] = GeomFrictionQuery(
                selection=GeomSelector(entity=None, names=ground_geom)
            )
            self.events.randomize_friction.params["output"] = GeomFrictionWrite(
                selection=GeomSelector(entity=None, names=(ground_geom,))
            )
        feet = LinkSelector("robot", names=(robot.left_foot_link_name, robot.right_foot_link_name))
        self.rewards.penalty_feet_ori.params["initial_foot_quaternion"] = InitialLinkQuaternionQuery(selection=feet)
        self.rewards.penalty_feet_ori.params["foot_quat"] = feet.quaternion
        # Scene-level facts shared by several terms.
        feet_phase_params = self.rewards.feet_phase.params
        if not feet_phase_params["sole_l"].selection.names[0] or not feet_phase_params["sole_r"].selection.names[0]:
            raise ValueError("humanoid walk feet_phase requires non-empty sole site names")
        feet_phase_params["heightfield"] = TerrainHeightQuery(selection=GeomSelector(entity=None, names=ground_geom))
        self.commands.walk.ctrl_dt = self.ctrl_dt
