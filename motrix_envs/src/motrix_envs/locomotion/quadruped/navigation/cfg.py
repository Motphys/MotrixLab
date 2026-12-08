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

from dataclasses import replace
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
    ManagerObservationsCfg,
    ManagerRewardsCfg,
    ManagerTerminationsCfg,
    SimQueriesCfg,
)
from motrix_env_core.manager.events import ManagerEventsCfg
from motrix_env_core.manager.observations import UniformNoiseCfg
from motrix_env_core.manager.rewards import FuncRewardCfg
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.mdp.observations import (
    ActionsObsCfg,
    BodyAngularVelocityObsCfg,
    BodyJointPosRelObsCfg,
    BodyJointVelObsCfg,
    BodyLinearVelocityObsCfg,
    BodyProjectedGravityObsCfg,
    CommandObsCfg,
)
from motrix_env_core.mdp.rewards import TrackingAngVelZRewardCfg, TrackingLinVelXyRewardCfg, action_rate_reward
from motrix_env_core.mdp.terminations import CollidingTerminationCfg
from motrix_env_core.sim import (
    ActuatorCtrlQuery,
    ActuatorKpQuery,
    BodyJointPositionLimitsQuery,
    LinkLinearVelocityQuery,
    LinkPositionQuery,
    LinkQuaternionQuery,
)
from motrix_envs.config.scene.standard import StandardSceneCfg, StandardSceneObjsCfg

from .command import NavigationCommandCfg
from .observations import NavigationStateObsCfg
from .reset import NavigationStateResetCfg
from .rewards import (
    NavigationStopRewardCfg,
    PenaltyAngVelXyRewardCfg,
    PenaltyLinVelZRewardCfg,
    PenaltyOrientationRewardCfg,
    navigation_approach_reward,
    navigation_arrival_reward,
    navigation_distance_reward,
    penalty_ctrl_reward,
    penalty_termination_reward,
)
from .terminations import TiltedTerminationCfg
from .visualization import NavigationHeadingArrowsCfg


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


@configclass
class NavigationRewardsCfg(ManagerRewardsCfg):
    """Reward terms of the quadruped navigation task.

    ``approach`` carries the dense early-training gradient toward the target:
    its full-scale rate matches the converged ``tracking_lin_vel`` rate, so
    the policy keeps receiving progress signal before velocity tracking
    can succeed. ``tracking_lin_vel`` widens sigma to 0.5 so the exponential
    reward still gradients while locomotion is inaccurate.
    """

    tracking_lin_vel: TrackingLinVelXyRewardCfg = TrackingLinVelXyRewardCfg(
        command_name="navigation", weight=1.5, sigma=0.5
    )
    tracking_ang_vel: TrackingAngVelZRewardCfg = TrackingAngVelZRewardCfg(command_name="navigation", weight=0.3)
    approach: FuncRewardCfg = FuncRewardCfg(
        func=navigation_approach_reward, params={"command_name": "navigation"}, weight=16.0
    )
    # Small potential-style distance term (hover gradient) plus a failure
    # termination penalty: without the penalty, falling early escapes any
    # persistent negative reward and 'terminate early' becomes optimal.
    distance: FuncRewardCfg = FuncRewardCfg(
        func=navigation_distance_reward, params={"command_name": "navigation"}, weight=-0.2
    )
    termination: FuncRewardCfg = FuncRewardCfg(func=penalty_termination_reward, weight=-20.0)
    arrival: FuncRewardCfg = FuncRewardCfg(
        func=navigation_arrival_reward, params={"command_name": "navigation"}, weight=10.0
    )
    stop: NavigationStopRewardCfg = NavigationStopRewardCfg(weight=2.5)
    penalty_lin_vel_z: PenaltyLinVelZRewardCfg = PenaltyLinVelZRewardCfg(weight=-2.0)
    penalty_ang_vel_xy: PenaltyAngVelXyRewardCfg = PenaltyAngVelXyRewardCfg(weight=-0.05)
    penalty_orientation: PenaltyOrientationRewardCfg = PenaltyOrientationRewardCfg(weight=-0.2)
    penalty_ctrl: FuncRewardCfg = FuncRewardCfg(
        func=penalty_ctrl_reward, params={"ctrl_targets": ActuatorCtrlQuery()}, weight=-0.00001
    )
    penalty_action_rate: FuncRewardCfg = FuncRewardCfg(
        func=action_rate_reward, params={"action_name": "joint_position"}, weight=-0.001
    )


@configclass
class NavigationTerminationsCfg(ManagerTerminationsCfg):
    """Termination terms of the quadruped navigation task."""

    colliding: CollidingTerminationCfg = CollidingTerminationCfg()
    tilted: TiltedTerminationCfg = TiltedTerminationCfg()


@configclass
class NavigationObservationsCfg(ManagerObservationsCfg):
    """Policy observation layout of the quadruped navigation task."""

    @configclass
    class PolicyCfg(ManagerObservationGroupCfg):
        enable_corruption: bool = True

        base_lin_vel: BodyLinearVelocityObsCfg = BodyLinearVelocityObsCfg(scale=2.0)
        base_ang_vel: BodyAngularVelocityObsCfg = BodyAngularVelocityObsCfg(scale=0.25)
        projected_gravity: BodyProjectedGravityObsCfg = BodyProjectedGravityObsCfg()
        command: CommandObsCfg = CommandObsCfg(command_name="navigation")
        navigation_state: NavigationStateObsCfg = NavigationStateObsCfg(command_name="navigation")
        joint_pos: BodyJointPosRelObsCfg = BodyJointPosRelObsCfg(scale=1.0, noise=UniformNoiseCfg(amplitude=0.01))
        joint_vel: BodyJointVelObsCfg = BodyJointVelObsCfg(scale=0.05, noise=UniformNoiseCfg(amplitude=2.0))
        actions: ActionsObsCfg = ActionsObsCfg()

    policy: PolicyCfg = PolicyCfg()


@configclass
class NavigationEventsCfg(ManagerEventsCfg):
    """Reset and optional visualization events for quadruped navigation."""

    robot_state: NavigationStateResetCfg = NavigationStateResetCfg()
    heading_arrows: NavigationHeadingArrowsCfg | None = None


@configclass
class QuadrupedNavigationEnvCfg(ManagerBasedEnvCfg):
    """Robot-agnostic manager-based quadruped navigation configuration.

    Term cfgs own their parameters directly: target sampling ranges on
    ``commands.navigation``, reward weights on the reward terms, collision
    geoms on ``terminations.colliding``. ``__post_init__`` validates the
    robot, propagates the scene-level base link and floor geom into the
    terms, and declares the root-pose snapshot the command hook consumes.
    """

    scene: NavigationSceneCfg = NavigationSceneCfg()
    max_episode_seconds: float = 7.0
    sim: SimCfg = SimCfg(dt=0.01, solver_iterations=5)
    ctrl_dt: float = 0.02
    ground_geom: str = "floor"

    queries: SimQueriesCfg = SimQueriesCfg()
    events: NavigationEventsCfg = NavigationEventsCfg()
    actions: NavigationActionsCfg = NavigationActionsCfg()
    commands: NavigationCommandsCfg = NavigationCommandsCfg()
    observations: NavigationObservationsCfg = NavigationObservationsCfg()
    rewards: NavigationRewardsCfg = NavigationRewardsCfg()
    terminations: NavigationTerminationsCfg = NavigationTerminationsCfg()

    def __post_init__(self) -> None:
        robot = self.scene.objs.robot
        if not isinstance(robot, QuadrupedRobotCfg):
            raise TypeError(f"quadruped navigation scene robot must be QuadrupedRobotCfg, got {type(robot).__name__}")
        base_link = robot.resolved_base_link_name
        if not self.ground_geom:
            raise ValueError("QuadrupedNavigationEnvCfg requires a non-empty ground_geom")

        # The navigation command derives its state from the root-pose snapshot;
        # the play-only heading-arrow event also reads the live base velocity.
        # Every other term self-declares its queries.
        self.queries.data = {
            "root_pos": LinkPositionQuery(link=base_link),
            "root_quat": LinkQuaternionQuery(link=base_link),
        }
        if self.events.heading_arrows is not None:
            self.queries.data["base_linvel"] = LinkLinearVelocityQuery(link=base_link)
        self.queries.model = {
            "actuator_kp": ActuatorKpQuery(),
            "robot_joint_position_limits": BodyJointPositionLimitsQuery(body=base_link),
        }

        colliding = self.terminations.colliding
        if not colliding.termination_geoms:
            colliding.termination_geoms = (base_link,)
        colliding.ground_geom = self.ground_geom

    def for_play(self) -> "QuadrupedNavigationEnvCfg":
        """Enable the visualization-only heading arrows for play/evaluation.

        Training omits heading-arrow events: their mocap writes would run every
        control step without affecting the learned behavior.
        """
        return replace(self, events=replace(self.events, heading_arrows=NavigationHeadingArrowsCfg()))


__all__ = [
    "NavigationActionsCfg",
    "NavigationCommandsCfg",
    "NavigationObservationsCfg",
    "NavigationEventsCfg",
    "NavigationRewardsCfg",
    "NavigationSceneCfg",
    "NavigationTerminationsCfg",
    "QuadrupedNavigationEnvCfg",
]
