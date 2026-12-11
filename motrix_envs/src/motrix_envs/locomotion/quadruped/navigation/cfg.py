# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the generic manager-based quadruped navigation task.

Robot presets (see ``navigation/__init__.py``) provide the scene; all task
parameters live on the manager term cfgs declared here. The navigation
command term owns the target sampling, derived navigation state, and the
desired-velocity goal vector; reward, observation, termination, and reset
terms consume that state through ``ctx.commands`` or self-declared queries.
No environment subclass is needed — presets register ``ManagerEnv`` directly.
"""

import math
from dataclasses import field, replace
from pathlib import Path

from motrix_robots.quadruped import QuadrupedRobotCfg

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SystemCameraCfg
from motrix_env_core.config.scene.base import BodyCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.manager import (
    ManagerActionsCfg,
    ManagerBasedEnvCfg,
    ManagerCommandsCfg,
    ManagerObservationGroupCfg,
)
from motrix_env_core.manager.events import FuncEventCfg, ManagerEventsCfg
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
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
from motrix_env_core.mdp.rewards import action_rate_reward, tracking_ang_vel_z_reward, tracking_lin_vel_xy_reward
from motrix_env_core.mdp.terminations import colliding_termination
from motrix_env_core.sim import (
    ActuatorCtrlQuery,
    GeomPairCollidingQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomCartesianSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import RootLinkSelector
from motrix_env_core.sim.write import KinematicBodyPositionWrite, KinematicBodyRotationWrite
from motrix_envs.config.scene.standard import StandardSceneCfg, StandardSceneObjsCfg
from motrix_envs.locomotion.quadruped.navigation.mdp.commands import NavigationCommandCfg
from motrix_envs.locomotion.quadruped.navigation.mdp.events import reset_navigation_state
from motrix_envs.locomotion.quadruped.navigation.mdp.observations import navigation_state_obs
from motrix_envs.locomotion.quadruped.navigation.mdp.rewards import (
    navigation_approach_reward,
    navigation_arrival_reward,
    navigation_distance_reward,
    navigation_stop_reward,
    penalty_ang_vel_xy_reward,
    penalty_ctrl_reward,
    penalty_lin_vel_z_reward,
    penalty_orientation_reward,
    penalty_termination_reward,
)
from motrix_envs.locomotion.quadruped.navigation.mdp.terminations import tilted_termination
from motrix_envs.locomotion.quadruped.navigation.mdp.visualization import navigation_heading_arrows


@configclass
class NavigationSceneObjsCfg(StandardSceneObjsCfg):
    target_marker: BodyCfg = BodyCfg(
        model=MjcfFileCfg(file=Path(__file__).parent / "xmls" / "target_marker.xml"),
        base_link_name="target_marker",
    )
    robot_heading_arrow: BodyCfg = BodyCfg(
        model=MjcfFileCfg(file=Path(__file__).parent / "xmls" / "robot_heading_arrow.xml"),
        base_link_name="robot_heading_arrow",
    )
    desired_heading_arrow: BodyCfg = BodyCfg(
        model=MjcfFileCfg(file=Path(__file__).parent / "xmls" / "desired_heading_arrow.xml"),
        base_link_name="desired_heading_arrow",
    )


@configclass
class NavigationSceneCfg(StandardSceneCfg):
    """Standard flat-ground scene with visualization-only navigation mocap arrows."""

    objs: NavigationSceneObjsCfg = NavigationSceneObjsCfg()
    system_camera: SystemCameraCfg = SystemCameraCfg(distance=22.0, elevation=-45.0, azimuth=45.0)


@configclass
class NavigationActionsCfg(ManagerActionsCfg):
    """Position-control action term over all actuated joints."""

    joint_position: JointPositionActionCfg = JointPositionActionCfg(action_scale=0.06)


@configclass
class NavigationCommandsCfg(ManagerCommandsCfg):
    """Pose-navigation command term.

    The offset-range curriculum starts at 30% of ``command_range`` and ramps
    to full range over 500 s of simulation time (~520 iterations at the
    default rollout budget), so the 300-iteration window trains mostly on
    nearby targets the policy can reach within one episode while the range
    keeps widening toward the full task distribution.
    """

    navigation: NavigationCommandCfg = NavigationCommandCfg()


def make_navigation_rewards_cfg() -> dict[str, FuncRewardCfg]:
    """Assemble navigation rewards using one shared base selector.

    The approach term supplies early progress signal before velocity tracking
    succeeds; the distance and termination penalties discourage hovering and
    escaping persistent penalties by falling.
    """
    base = RootLinkSelector(entity="robot")
    return {
        "tracking_lin_vel": FuncRewardCfg(
            func=tracking_lin_vel_xy_reward,
            params={
                "command_name": "navigation",
                "sigma": 0.5,
                "base_quat": base.quaternion,
                "base_lin_vel": base.linear_velocity,
            },
            weight=1.5,
        ),
        "tracking_ang_vel": FuncRewardCfg(
            func=tracking_ang_vel_z_reward,
            params={
                "command_name": "navigation",
                "sigma": 0.25,
                "base_quat": base.quaternion,
                "base_ang_vel": base.angular_velocity,
            },
            weight=0.3,
        ),
        "approach": FuncRewardCfg(func=navigation_approach_reward, params={"command_name": "navigation"}, weight=16.0),
        # Small potential-style distance term (hover gradient) plus a failure
        # termination penalty: without the penalty, falling early escapes any
        # persistent negative reward and 'terminate early' becomes optimal.
        "distance": FuncRewardCfg(func=navigation_distance_reward, params={"command_name": "navigation"}, weight=-0.2),
        "termination": FuncRewardCfg(func=penalty_termination_reward, weight=-20.0),
        "arrival": FuncRewardCfg(func=navigation_arrival_reward, params={"command_name": "navigation"}, weight=10.0),
        "stop": FuncRewardCfg(
            func=navigation_stop_reward,
            params={
                "command_name": "navigation",
                "base_lin_vel": base.linear_velocity,
                "base_ang_vel": base.angular_velocity,
            },
            weight=2.5,
        ),
        "penalty_lin_vel_z": FuncRewardCfg(
            func=penalty_lin_vel_z_reward,
            params={"base_lin_vel": base.linear_velocity},
            weight=-2.0,
        ),
        "penalty_ang_vel_xy": FuncRewardCfg(
            func=penalty_ang_vel_xy_reward,
            params={"base_ang_vel": base.angular_velocity},
            weight=-0.05,
        ),
        "penalty_orientation": FuncRewardCfg(
            func=penalty_orientation_reward,
            params={"base_quat": base.quaternion},
            weight=-0.2,
        ),
        "penalty_ctrl": FuncRewardCfg(
            func=penalty_ctrl_reward,
            params={"ctrl_targets": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None))},
            weight=-0.00001,
        ),
        "penalty_action_rate": FuncRewardCfg(
            func=action_rate_reward, params={"action_name": "joint_position"}, weight=-0.001
        ),
    }


def make_navigation_terminations_cfg(
    robot_geoms: GeomSelector,
) -> dict[str, FuncTerminationCfg]:
    """Terminate on selected robot-ground collisions or excessive root tilt."""
    root = RootLinkSelector(entity=robot_geoms.entity)
    return {
        "colliding": FuncTerminationCfg(
            func=colliding_termination,
            params={
                "colliding": GeomPairCollidingQuery(
                    selection=GeomCartesianSelector(first=robot_geoms, second=GeomSelector(entity="floor"))
                )
            },
        ),
        "tilted": FuncTerminationCfg(
            func=tilted_termination,
            params={"base_quat": root.quaternion, "tilt_limit_rad": math.radians(75.0)},
        ),
    }


def make_navigation_policy_cfg() -> ManagerObservationGroupCfg:
    """Assemble policy observations using shared base and joint selectors."""
    base = RootLinkSelector(entity="robot")
    joints = JointSelector(entity="robot")
    return ManagerObservationGroupCfg(
        enable_corruption=True,
        terms={
            "base_lin_vel": FuncObservationCfg(
                func=body_linear_velocity_obs,
                params={
                    "base_quat": base.quaternion,
                    "linear_velocity": base.linear_velocity,
                },
                scale=2.0,
            ),
            "base_ang_vel": FuncObservationCfg(
                func=body_angular_velocity_obs,
                params={
                    "base_quat": base.quaternion,
                    "angular_velocity": base.angular_velocity,
                },
                scale=0.25,
            ),
            "projected_gravity": FuncObservationCfg(
                func=body_projected_gravity_obs,
                params={"base_quat": base.quaternion},
            ),
            "command": FuncObservationCfg(func=command_obs, params={"command_name": "navigation"}),
            "navigation_state": FuncObservationCfg(
                func=navigation_state_obs,
                params={"command_name": "navigation"},
            ),
            "joint_pos": FuncObservationCfg(
                func=body_joint_pos_rel_obs,
                params={
                    "joint_pos": joints.position,
                    "defaults": joints.default_position,
                },
                scale=1.0,
                noise=UniformNoiseCfg(amplitude=0.01),
            ),
            "joint_vel": FuncObservationCfg(
                func=body_joint_vel_obs,
                params={"dof_vel": joints.velocity},
                scale=0.05,
                noise=UniformNoiseCfg(amplitude=2.0),
            ),
            "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joint_position"}),
        },
    )


@configclass
class NavigationEventsCfg(ManagerEventsCfg):
    """Reset and optional visualization events for quadruped navigation."""

    robot_state: FuncEventCfg = FuncEventCfg(
        func=reset_navigation_state,
        mode="reset",
        params={
            "defaults": {
                "default_joint_angles": JointSelector(entity="robot").default_position,
                "initial_position": BodySelector(entity="robot").default_position,
                "initial_quaternion": BodySelector(entity="robot").default_quaternion,
            },
            "writes": {
                "position": BodySelector(entity="robot").write.position,
                "rotation": BodySelector(entity="robot").write.quaternion,
                "linear_velocity": BodySelector(entity="robot").write.linear_velocity,
                "angular_velocity": BodySelector(entity="robot").write.angular_velocity,
                "joints_position": JointSelector(entity="robot").write.position,
                "joints_velocity": JointSelector(entity="robot").write.velocity,
                "target_pos": BodySelector(entity="target_marker").write.kinematic_position,
                "target_rot": BodySelector(entity="target_marker").write.kinematic_quaternion,
            },
        },
    )
    heading_arrows: FuncEventCfg | None = None


@configclass
class QuadrupedNavigationEnvCfg(ManagerBasedEnvCfg):
    """Robot-agnostic manager-based quadruped navigation configuration.

    Term cfgs own their parameters directly: target sampling ranges on
    ``commands.navigation``, reward weights on the reward terms, collision
    geoms in the collision query on ``terminations["colliding"]``. Presets
    select robot collision geoms explicitly. ``__post_init__`` validates the
    robot type; consuming terms declare their own model inputs.
    """

    scene: NavigationSceneCfg = NavigationSceneCfg()
    max_episode_seconds: float = 7.0
    sim: SimCfg = SimCfg(dt=0.01, solver_iterations=5)
    ctrl_dt: float = 0.02

    events: NavigationEventsCfg = NavigationEventsCfg()
    actions: NavigationActionsCfg = NavigationActionsCfg()
    commands: NavigationCommandsCfg = NavigationCommandsCfg()
    observations: dict[str, ManagerObservationGroupCfg] = field(
        default_factory=lambda: {"policy": make_navigation_policy_cfg()}
    )
    rewards: dict[str, FuncRewardCfg] = field(default_factory=make_navigation_rewards_cfg)
    terminations: dict[str, FuncTerminationCfg] = field(
        default_factory=lambda: make_navigation_terminations_cfg(GeomSelector(entity="robot", names=("base",)))
    )

    def __post_init__(self) -> None:
        robot = self.scene.objs.robot
        if not isinstance(robot, QuadrupedRobotCfg):
            raise TypeError(f"quadruped navigation scene robot must be QuadrupedRobotCfg, got {type(robot).__name__}")

    def for_play(self) -> "QuadrupedNavigationEnvCfg":
        """Enable the visualization-only heading arrows for play/evaluation.

        Training omits heading-arrow events: their mocap writes would run every
        control step without affecting the learned behavior.
        """
        root = RootLinkSelector(entity="robot")
        heading_arrows = FuncEventCfg(
            func=navigation_heading_arrows,
            mode="step",
            params={
                "arrow_height": 0.76,
                "root_pos": root.position,
                "root_quat": root.quaternion,
                "base_lin_vel": root.linear_velocity,
                "writes": {
                    "robot_pos": KinematicBodyPositionWrite(
                        selection=BodySelector(entity=None, names=("robot_heading_arrow",))
                    ),
                    "robot_rot": KinematicBodyRotationWrite(
                        selection=BodySelector(entity=None, names=("robot_heading_arrow",))
                    ),
                    "desired_pos": KinematicBodyPositionWrite(
                        selection=BodySelector(entity=None, names=("desired_heading_arrow",))
                    ),
                    "desired_rot": KinematicBodyRotationWrite(
                        selection=BodySelector(entity=None, names=("desired_heading_arrow",))
                    ),
                },
            },
        )
        return replace(self, events=replace(self.events, heading_arrows=heading_arrows))


__all__ = [
    "NavigationActionsCfg",
    "NavigationCommandsCfg",
    "NavigationEventsCfg",
    "NavigationSceneCfg",
    "QuadrupedNavigationEnvCfg",
]
