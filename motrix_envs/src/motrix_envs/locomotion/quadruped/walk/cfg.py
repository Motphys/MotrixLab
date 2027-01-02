# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Complete Manager declarations for the shared quadruped walking task."""

import math
from copy import deepcopy

import torch

from motrix_env_core.base import SimCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import (
    ActuatorForceSensorCfg,
    ContactReportField,
    ContactSensorCfg,
    ContactSensorReduce,
    NoiseTerrainGeneratorCfg,
    ProceduralHFieldAssetCfg,
    SceneSensorsCfg,
)
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.observations import FuncObservationCfg, ManagerObservationGroupCfg, UniformNoiseCfg
from motrix_env_core.mdp.observations import actions_obs, body_joint_pos_rel_obs, body_joint_vel_obs, command_obs
from motrix_env_core.mdp.randomization import randomize_parameter
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg, time_out
from motrix_env_core.rl.mdp.rewards import action_rate_reward, ang_vel_xy_reward, lin_vel_z_reward
from motrix_env_core.sim.model import TerrainHeightQuery
from motrix_env_core.sim.read import BodyJointPositionQuery, BodyJointVelocityQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_envs.config.scene import StandardSceneAssetsCfg, StandardSceneCfg
from motrix_envs.locomotion.quadruped.walk.mdp import rewards as mdp_rewards
from motrix_envs.locomotion.quadruped.walk.mdp.action import QuadrupedPositionActionCfg
from motrix_envs.locomotion.quadruped.walk.mdp.command import (
    FootTrackingCfg,
    QuadrupedWalkCommandCfg,
    VelocityCommandCfg,
    bootstrap_foot_history,
)
from motrix_envs.locomotion.quadruped.walk.mdp.events import push_world_velocity, reset_walk_state
from motrix_envs.locomotion.quadruped.walk.mdp.observations import phase_obs, sensor_obs, velocity_obs

# Immutable build declarations only; the framework owns resolution and runtime buffers.
_BODY = BodySelector()
_JOINTS = JointSelector()
_ACTUATORS = ActuatorSelector()
_GYRO = SensorSelector(names=("gyro",)).values
_UPVECTOR = SensorSelector(names=("upvector",)).values
_LOCAL_LINVEL = SensorSelector(names=("local_linvel",)).values


def fallen(ctx: ManagerContext, upvector: torch.Tensor, minimum: float) -> torch.Tensor:
    return upvector[:, 2] <= minimum


@configclass
class QuadrupedTaskSensorsCfg(SceneSensorsCfg):
    front_left_contact: ContactSensorCfg = ContactSensorCfg(
        geom1="floor",
        geom2="FL_foot",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )
    front_right_contact: ContactSensorCfg = ContactSensorCfg(
        geom1="floor",
        geom2="FR_foot",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )
    rear_left_contact: ContactSensorCfg = ContactSensorCfg(
        geom1="floor",
        geom2="RL_foot",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )
    rear_right_contact: ContactSensorCfg = ContactSensorCfg(
        geom1="floor",
        geom2="RR_foot",
        reduce=ContactSensorReduce.netforce,
        data=[ContactReportField.found, ContactReportField.force],
    )
    force_0: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="FL_hip")
    force_1: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="FL_thigh")
    force_2: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="FL_calf")
    force_3: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="FR_hip")
    force_4: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="FR_thigh")
    force_5: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="FR_calf")
    force_6: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RL_hip")
    force_7: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RL_thigh")
    force_8: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RL_calf")
    force_9: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RR_hip")
    force_10: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RR_thigh")
    force_11: ActuatorForceSensorCfg = ActuatorForceSensorCfg(actuator="RR_calf")


@configclass
class QuadrupedSceneCfg(StandardSceneCfg):
    sensors: QuadrupedTaskSensorsCfg = QuadrupedTaskSensorsCfg()


@configclass
class QuadrupedWalkTerrainSceneAssetsCfg(StandardSceneAssetsCfg):
    terrain: ProceduralHFieldAssetCfg = ProceduralHFieldAssetCfg(
        generator=NoiseTerrainGeneratorCfg(seed=0, height_scale=0.1, flip_y=True),
        size=(64.0, 64.0),
        shape=(320, 320),
    )


def _policy_terms() -> dict[str, FuncObservationCfg]:
    """Ordered policy encoding; values are the real Manager declarations."""
    return {
        "gyro": FuncObservationCfg(
            func=sensor_obs,
            params={"signal": _GYRO, "sign": 1.0},
            noise=UniformNoiseCfg(amplitude=0.2),
            scale=0.25,
        ),
        "gravity": FuncObservationCfg(
            func=sensor_obs,
            params={"signal": _UPVECTOR, "sign": -1.0},
            noise=UniformNoiseCfg(amplitude=0.05),
        ),
        "joint_position": FuncObservationCfg(
            func=body_joint_pos_rel_obs,
            params={
                "joint_pos": BodyJointPositionQuery(selection=_BODY),
                "defaults": _JOINTS.default_position,
            },
            noise=UniformNoiseCfg(amplitude=0.01),
        ),
        "joint_velocity": FuncObservationCfg(
            func=body_joint_vel_obs,
            params={"dof_vel": BodyJointVelocityQuery(selection=_BODY)},
            noise=UniformNoiseCfg(amplitude=1.5),
            scale=0.05,
        ),
        "actions": FuncObservationCfg(func=actions_obs, params={"action_name": "joints"}),
        "command": FuncObservationCfg(
            func=velocity_obs, params={"command_name": "velocity", "scales": (2.0, 2.0, 0.25)}
        ),
        "phase": FuncObservationCfg(func=phase_obs, params={"command_name": "velocity"}),
    }


def _observations() -> dict[str, ManagerObservationGroupCfg]:
    value = _policy_terms()
    value["linear_velocity"] = FuncObservationCfg(
        func=sensor_obs,
        params={"signal": _LOCAL_LINVEL, "sign": 1.0},
        noise=UniformNoiseCfg(amplitude=0.1),
        scale=2.0,
    )
    value = {
        "linear_velocity": value["linear_velocity"],
        **{name: term for name, term in value.items() if name != "linear_velocity"},
    }
    return {
        "policy": ManagerObservationGroupCfg(terms=_policy_terms(), enable_corruption=True),
        "value": ManagerObservationGroupCfg(terms=value, enable_corruption=False),
    }


def _walk_events(*, randomize: bool) -> dict[str, FuncEventCfg]:
    return {
        "bootstrap_foot_history": FuncEventCfg(mode="step", func=bootstrap_foot_history),
        "reset_state": FuncEventCfg(
            mode="sim_reset",
            func=reset_walk_state,
            params={
                "initial_position": torch.tensor((0.0, 0.0, 0.33)),
                "initial_quaternion": _BODY.default_quaternion,
                "default_joint_position": _JOINTS.default_position,
                "joint_limits": _ACTUATORS.default_range,
                "heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor")),
                "footprint": torch.tensor([[x, y] for x in (-0.25, 0.0, 0.25) for y in (-0.15, 0.0, 0.15)]),
                "spawn_xy_range": 0.0,
                "joint_pos_scale_range": (0.5, 1.5) if randomize else (1.0, 1.0),
                "joint_pos_noise": 0.0,
                "joint_vel_noise": 0.0,
                "base_lin_vel_noise": torch.ones(3) if randomize else torch.zeros(3),
                "base_ang_vel_noise": torch.full((3,), 0.5) if randomize else torch.zeros(3),
                "writes": {
                    "position": _BODY.write.position,
                    "rotation": _BODY.write.quaternion,
                    "linear_velocity": _BODY.write.linear_velocity,
                    "angular_velocity": _BODY.write.angular_velocity,
                    "joints_position": _JOINTS.write.position,
                    "joints_velocity": _JOINTS.write.velocity,
                },
            },
        ),
    }


@configclass
class _QuadrupedWalkBaseCfg:
    """Scene, timing and control declarations shared by walking and training."""

    scene: QuadrupedSceneCfg = QuadrupedSceneCfg()
    actions: dict[str, QuadrupedPositionActionCfg] = {
        "joints": QuadrupedPositionActionCfg(actuators=_ACTUATORS, action_scale=0.25)
    }
    commands: dict[str, QuadrupedWalkCommandCfg] = {
        "velocity": QuadrupedWalkCommandCfg(
            feet=FootTrackingCfg(
                contacts=tuple(
                    SensorSelector(names=(name,)).values
                    for name in ("front_left_contact", "front_right_contact", "rear_left_contact", "rear_right_contact")
                ),
                feet_positions=tuple(
                    SensorSelector(patterns=(f"{leg}_pos",)).values for leg in ("FL", "FR", "RL", "RR")
                ),
                world_positions=GeomSelector(
                    names=("FL_foot", "FR_foot", "RL_foot", "RR_foot"), preserve_order=True
                ).position,
                joint_velocity=JointSelector(patterns=(".*",)).velocity,
                contact_force_threshold=0.1,
            ),
            velocity=VelocityCommandCfg(
                lower=(-1.0, -1.0, -1.0),
                upper=(1.0, 1.0, 1.0),
                standing_probability=0.1,
                standing_episode=True,
                standing_threshold=0.1,
                resampling_seconds_range=(10.0, 10.0),
            ),
        )
    }
    sim: SimCfg = SimCfg(dt=0.005, solver_iterations=3)
    ctrl_dt: float = 0.02
    render_spacing: float = 0.0

    def validate(self) -> None:
        """Check the four-foot contact layout consumed by the walking command."""
        super().validate()
        tracking = self.commands["velocity"].feet
        if len(tracking.contacts) != 4 or len(tracking.feet_positions) != 4:
            raise ValueError("Quadruped walking requires four contact and foot-position queries")
        threshold = tracking.contact_force_threshold
        if not math.isfinite(threshold) or threshold < 0.0:
            raise ValueError("Contact force threshold must be finite and non-negative")
        scene_sensors = dict(self.scene.iter_sensors())
        for query in tracking.contacts:
            names = query.selection.names
            selected = (names,) if isinstance(names, str) else names
            (name,) = selected
            sensor = scene_sensors[name]
            if not sensor.data or sensor.data[0] != ContactReportField.found:
                raise ValueError("Contact sensor must report found as its first channel")
            if threshold > 0.0 and (
                sensor.reduce != ContactSensorReduce.netforce
                or sensor.data[:2] != [ContactReportField.found, ContactReportField.force]
            ):
                raise ValueError("Contact sensor needs netforce with found, force channel order")


@configclass
class QuadrupedWalkControlCfg(_QuadrupedWalkBaseCfg, ManagerBasedEnvCfg):
    """Track external commands with the trained policy encoding and unscaled evaluation signals."""

    events: dict[str, FuncEventCfg] = _walk_events(randomize=False)
    observations: dict[str, ManagerObservationGroupCfg] = {
        "policy": ManagerObservationGroupCfg(terms=_policy_terms(), enable_corruption=False),
        "target": ManagerObservationGroupCfg(
            terms={"velocity": FuncObservationCfg(func=command_obs, params={"command_name": "velocity"})}
        ),
        "truth": ManagerObservationGroupCfg(
            terms={
                "velocity": FuncObservationCfg(func=sensor_obs, params={"signal": _LOCAL_LINVEL}),
                "gyro": FuncObservationCfg(func=sensor_obs, params={"signal": _GYRO}),
                "up": FuncObservationCfg(func=sensor_obs, params={"signal": _UPVECTOR}),
            }
        ),
    }


@configclass
class QuadrupedWalkCfg(_QuadrupedWalkBaseCfg, ManagerBasedRLEnvCfg):
    """Shared task with complete groups; presets override only actual differences."""

    observations: dict[str, ManagerObservationGroupCfg] = _observations()
    rewards: dict[str, FuncRewardCfg] = {
        "tracking_lin_vel": FuncRewardCfg(
            func=mdp_rewards.tracking_lin_vel_reward,
            weight=1.0,
            params=dict(
                local_linvel=_LOCAL_LINVEL,
                sigma=0.25,
                forward_sigma=0.25,
                lateral_sigma=0.25,
            ),
        ),
        "tracking_ang_vel": FuncRewardCfg(
            func=mdp_rewards.tracking_ang_vel_reward,
            weight=0.5,
            params=dict(gyro=_GYRO, sigma=0.25),
        ),
        "lin_vel_z": FuncRewardCfg(
            func=lin_vel_z_reward,
            weight=-2.0,
            params=dict(linear_velocity=_LOCAL_LINVEL),
        ),
        "ang_vel_xy": FuncRewardCfg(func=ang_vel_xy_reward, weight=-0.05, params=dict(angular_velocity=_GYRO)),
        "action_rate": FuncRewardCfg(func=action_rate_reward, weight=-0.01, params=dict(action_name="joints")),
        "similar_to_default": FuncRewardCfg(
            func=mdp_rewards.similar_to_default_reward,
            weight=-0.1,
            params=dict(
                joint_pos=_JOINTS.position,
                default_angles=_JOINTS.default_position,
                standing_threshold=0.1,
                standing_gain=11.0,
            ),
        ),
        "contact": FuncRewardCfg(func=mdp_rewards.contact_reward, weight=0.96),
        "swing_feet_z": FuncRewardCfg(
            func=mdp_rewards.swing_feet_z_reward,
            weight=-50.0,
            params=dict(
                standing_threshold=0.1,
                base_height_target=0.3,
                foot_height_reference_offset=0.0,
                target_foot_height=0.1,
                height_sigma=0.05,
                penalty=True,
                sinusoidal=False,
                rise_fraction=0.2,
                plateau_fraction=0.2,
            ),
        ),
        "dof_acc": FuncRewardCfg(
            func=mdp_rewards.dof_acc_reward,
            weight=-2.5e-7,
            params=dict(joint_vel=_JOINTS.velocity, reduction="sum"),
        ),
        "hip_pos": FuncRewardCfg(
            func=mdp_rewards.hip_pos_reward,
            weight=-1.0,
            params=dict(
                joint_pos=_JOINTS.position,
                default_angles=_JOINTS.default_position,
                hip_indices=torch.tensor([0, 3, 6, 9]),
            ),
        ),
        "torques": FuncRewardCfg(
            func=mdp_rewards.torques_reward,
            weight=-1.0e-5,
            params=dict(actuator_force=SensorSelector(names=tuple(f"force_{i}" for i in range(12))).values),
        ),
        "dof_vel": FuncRewardCfg(
            func=mdp_rewards.dof_vel_reward, weight=-1.0e-3, params=dict(joint_vel=_JOINTS.velocity)
        ),
        "feet_slip": FuncRewardCfg(func=mdp_rewards.feet_slip_reward, weight=-0.1),
    }
    events: dict[str, FuncEventCfg] = {
        **_walk_events(randomize=True),
        "randomize_kp": FuncEventCfg(
            mode="sim_reset",
            func=randomize_parameter,
            params={
                "nominal": _ACTUATORS.default_kp,
                "ranges": (0.9, 1.1),
                "output": _ACTUATORS.write.kp,
            },
        ),
        "randomize_damping": FuncEventCfg(
            mode="sim_reset",
            func=randomize_parameter,
            params={
                "nominal": _ACTUATORS.default_damping,
                "ranges": (0.9, 1.1),
                "output": _ACTUATORS.write.damping,
            },
        ),
        "push": FuncEventCfg(
            mode="interval",
            interval_range_s=(15.0, 15.0),
            func=push_world_velocity,
            params={"velocity_xy": 1.0, "output": _BODY.write.linear_velocity},
        ),
    }
    terminations: dict[str, FuncTerminationCfg] = {
        "time_out": FuncTerminationCfg(func=time_out, time_out=True),
        "fallen": FuncTerminationCfg(func=fallen, params={"upvector": _UPVECTOR, "minimum": 0.5}),
    }
    max_episode_seconds: float = 20.0

    def for_play(self) -> "QuadrupedWalkCfg":
        """Disable training randomization on an independent playback config."""
        # Keep playback edits isolated, including nested declarations and Tensor parameters.
        cfg = deepcopy(self)
        # Hold commands between external updates instead of injecting training resamples/hard cases.
        command = cfg.commands["velocity"]
        if not isinstance(command, QuadrupedWalkCommandCfg):
            raise ValueError("Play requires the velocity QuadrupedWalkCommandCfg")
        command.velocity.resampling_seconds_range = None
        command.velocity.hard_case_probability = 0.0
        command.velocity.hard_case_curriculum = ()

        # Inspect the nominal robot without training-only dynamics variation or push disturbances.
        for name in ("randomize_kp", "randomize_damping", "randomize_mass", "push"):
            cfg.events.pop(name, None)
        reset = cfg.events["reset_state"]
        if not isinstance(reset, FuncEventCfg) or reset.func is not reset_walk_state:
            raise ValueError("Play requires reset_state to use reset_walk_state")
        # Start at the declared joint pose with zero velocity; retain terrain-aware spawn placement.
        reset.params.update(
            joint_pos_scale_range=(1.0, 1.0),
            joint_pos_noise=0.0,
            joint_vel_noise=0.0,
            base_lin_vel_noise=torch.zeros(3),
            base_ang_vel_noise=torch.zeros(3),
        )

        # Remove simulated training latency so commands can be inspected without an added delay.
        robot = cfg.scene.objs.robot
        if robot.actuators is not None:
            for actuator in robot.actuators.values():
                actuator.delay_min_lag = 0
                actuator.delay_max_lag = 0

        # Use uncorrupted observations to separate policy behavior from observation-noise augmentation.
        for terms in cfg.observation_cfgs().values():
            for term in terms.values():
                term.noise = None
        return cfg
