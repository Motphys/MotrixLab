# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0


"""Generic quadruped walk task with joystick velocity tracking."""

import math

import gymnasium as gym
import numpy as np
import torch
from motrix_robots.quadruped import QuadrupedRobotCfg

from motrix_env_core.array.env import ArrayEnvState, EnvObs, FinalObs
from motrix_env_core.direct.env import DirectEnv
from motrix_env_core.mdp.action_space import asymmetric_residual_action_space
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim import (
    ActuatorCtrlQuery,
    BodyAngularVelocityWrite,
    BodyJointPositionQuery,
    BodyJointVelocityQuery,
    BodyLinearVelocityWrite,
    BodyPositionWrite,
    BodyRotationWrite,
    DofVelocityQuery,
    GeomFrictionQuery,
    GeomPairCollidingQuery,
    GeomPositionQuery,
    JointPositionQuery,
    JointVelocityQuery,
    LinkCenterOfMassQuery,
    LinkMassQuery,
    LinkPositionQuery,
    SensorValuesQuery,
)
from motrix_env_core.sim.model import (
    ActuatorControlRangeQuery,
    ActuatorDampingQuery,
    ActuatorForceRangeQuery,
    ActuatorKpQuery,
    ActuatorType,
    ActuatorTypeQuery,
    InitialBasePositionQuery,
    InitialBaseQuaternionQuery,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector, GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.write import (
    ActuatorDampingWrite,
    ActuatorKpWrite,
    CtrlTargetsWrite,
    GeomFrictionWrite,
    JointPositionWrite,
    JointVelocityWrite,
    LinkComWrite,
    LinkMassWrite,
)
from motrix_envs.locomotion.quadruped.walk.cfg import QuadrupedWalkEnvCfg
from motrix_envs.locomotion.quadruped.walk.velocity_command import RandomPlanarVelocityBinding


def _torch_uniform(rng: torch.Generator, low, high, size) -> torch.Tensor:
    """Sample float32 uniform values in ``[low, high)`` from one torch stream."""
    low = torch.as_tensor(low, dtype=torch.float32)
    high = torch.as_tensor(high, dtype=torch.float32)
    return low + (high - low) * torch.rand(size, generator=rng)


def _sim_data_queries(cfg: QuadrupedWalkEnvCfg):
    robot = cfg.scene.objs.robot
    scene_sensor_names = {name for name, _ in cfg.scene.iter_sensors()}

    def resolve_sensor_name(name: str) -> str:
        return name if name in scene_sensor_names else robot.resolve_name(name)

    queries = {
        "joint_dof_pos": BodyJointPositionQuery(selection=BodySelector("robot")),
        "joint_dof_vel": BodyJointVelocityQuery(selection=BodySelector("robot")),
        "dof_vel": DofVelocityQuery(),
        "actuator_ctrls": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None)),
        "local_linvel": SensorValuesQuery(
            selection=SensorSelector(names=(resolve_sensor_name(cfg.sensor.local_linvel),))
        ),
        "gyro": SensorValuesQuery(selection=SensorSelector(names=(resolve_sensor_name(cfg.sensor.gyro),))),
        "upvector": SensorValuesQuery(selection=SensorSelector(names=(resolve_sensor_name(cfg.sensor.upvector),))),
        "base_pos": LinkPositionQuery(selection=RootLinkSelector("robot")),
        "front_left_contact": SensorValuesQuery(selection=SensorSelector(names=("front_left_contact",))),
        "front_right_contact": SensorValuesQuery(selection=SensorSelector(names=("front_right_contact",))),
        "rear_left_contact": SensorValuesQuery(selection=SensorSelector(names=("rear_left_contact",))),
        "rear_right_contact": SensorValuesQuery(selection=SensorSelector(names=("rear_right_contact",))),
        "FL_pos": SensorValuesQuery(
            selection=SensorSelector(names=(resolve_sensor_name(cfg.sensor.foot_positions[0]),))
        ),
        "FR_pos": SensorValuesQuery(
            selection=SensorSelector(names=(resolve_sensor_name(cfg.sensor.foot_positions[1]),))
        ),
        "RL_pos": SensorValuesQuery(
            selection=SensorSelector(names=(resolve_sensor_name(cfg.sensor.foot_positions[2]),))
        ),
        "RR_pos": SensorValuesQuery(
            selection=SensorSelector(names=(resolve_sensor_name(cfg.sensor.foot_positions[3]),))
        ),
    }
    if isinstance(robot, QuadrupedRobotCfg):
        foot_geom_names = robot.foot_contact_geom_names
        for key, geom_name in zip(("FL_world_pos", "FR_world_pos", "RL_world_pos", "RR_world_pos"), foot_geom_names):
            if geom_name is None:
                raise ValueError("Quadruped walk requires a resolved foot contact geom name")
            queries[key] = GeomPositionQuery(selection=GeomSelector(entity=None, names=(geom_name,)))
    return queries


_CONTROL_RANGE = ActuatorControlRangeQuery(selection=ActuatorSelector(entity=None))
_FORCE_RANGE = ActuatorForceRangeQuery(selection=ActuatorSelector(entity=None))
_ACTUATOR_TYPES = ActuatorTypeQuery(selection=ActuatorSelector(entity=None))
_ACTUATOR_KP = ActuatorKpQuery(selection=ActuatorSelector(entity=None))
_ACTUATOR_DAMPING = ActuatorDampingQuery(selection=ActuatorSelector(entity=None))
_INITIAL_BASE_POSITION = InitialBasePositionQuery(selection=BodySelector("robot"))
_INITIAL_BASE_QUATERNION = InitialBaseQuaternionQuery(selection=BodySelector("robot"))


_FOOTPRINT = torch.tensor(
    [[dx, dy] for dx in (-0.25, 0.0, 0.25) for dy in (-0.15, 0.0, 0.15)],
    dtype=torch.float32,
)


def _resolve_key_pose(
    robot: QuadrupedRobotCfg,
    actuator_joint_names: tuple[str, ...],
    pose_name: str,
) -> torch.Tensor:
    if pose_name not in robot.key_pose.poses:
        raise ValueError(f"Quadruped robot does not define key pose {pose_name!r}")
    positions = {
        robot.resolve_name(name): value
        for name, value in zip(robot.key_pose.joint_names, robot.key_pose.poses[pose_name])
    }
    missing = sorted(set(actuator_joint_names).difference(positions))
    extra = sorted(set(positions).difference(actuator_joint_names))
    if missing or extra:
        raise ValueError(
            f"Quadruped robot key pose {pose_name!r} must match actuator joint targets exactly: "
            f"missing={missing}, extra={extra}"
        )
    return torch.tensor([positions[name] for name in actuator_joint_names], dtype=torch.float32)


class QuadrupedWalkTask(DirectEnv[QuadrupedWalkEnvCfg]):
    """Base quadruped walk task driven by a :class:`QuadrupedRobotCfg`."""

    # Keep the nominal posture constraints intact for standing and sagittal
    # walking, while making them a soft constraint for lateral/yaw commands.
    # These are implementation constants rather than user-facing reward
    # hyperparameters: the command envelope is already part of the task
    # contract and we do not want another tuning surface for this correction.
    _POSTURE_GATE_START = 0.1
    _POSTURE_GATE_END = 0.5
    _POSTURE_GATE_FLOOR = 0.40

    # Static-stance foot anchoring is deliberately kept as implementation
    # policy rather than another public reward/configuration knob.  The
    # deadband filters simulator/contact noise; beyond it, 5 mm corresponds
    # to a small but meaningful penalty.  The rational barrier approaches the
    # existing saturation value 4.0 without becoming flat at a finite error,
    # so accumulated creep continues to receive a learning signal.
    _STATIC_ANCHOR_DEADBAND = 0.001
    _STATIC_ANCHOR_SATURATION_SCALE = 0.02

    # Dynamic COM envelope used by the existing base_com_position term.  A
    # moving quadruped needs a small forward COM shift to accelerate, but the
    # allowed shift must remain bounded so the body cannot progressively
    # pitch/translate ahead of the stance feet.
    # Nominal dynamic-COM envelope used by the earlier regular recipe. Keep
    # the default handoff COM as the target while allowing bounded motion.
    _DYNAMIC_COM_FORWARD_ALLOWANCE = 0.02
    _DYNAMIC_COM_BACKWARD_ALLOWANCE = 0.025

    def __init__(
        self,
        cfg: QuadrupedWalkEnvCfg,
        num_envs=1,
        backend: str | None = None,
        **kwargs,
    ):
        robot = cfg.scene.objs.robot
        if not isinstance(robot, QuadrupedRobotCfg):
            raise TypeError(f"Quadruped walk scene robot must be QuadrupedRobotCfg, got {type(robot).__name__}")
        legs = (
            robot.legs.front_left,
            robot.legs.front_right,
            robot.legs.rear_left,
            robot.legs.rear_right,
        )
        if any(leg.contact_geom_name is None for leg in legs):
            raise ValueError("Quadruped walk requires a contact geom name for every leg")
        foot_position_sensors = cfg.sensor.foot_positions
        if len(foot_position_sensors) != len(legs) or any(not name for name in foot_position_sensors):
            raise ValueError("Quadruped walk requires one non-empty foot position sensor name per leg")
        if len(set(foot_position_sensors)) != len(foot_position_sensors):
            raise ValueError("Quadruped walk foot position sensor names must be unique")

        super().__init__(cfg, num_envs, backend=backend, **kwargs)
        base_mass = LinkMassQuery(selection=LinkSelector(entity=None, names=robot.resolved_base_link_name))
        base_com = LinkCenterOfMassQuery(selection=LinkSelector(entity=None, names=robot.resolved_base_link_name))
        ground_friction = GeomFrictionQuery(selection=GeomSelector(entity=None, names=cfg.ground_geom_name))
        self.model = self.sim.compile_model(
            (
                _CONTROL_RANGE,
                _FORCE_RANGE,
                _ACTUATOR_TYPES,
                _ACTUATOR_KP,
                _ACTUATOR_DAMPING,
                _INITIAL_BASE_POSITION,
                _INITIAL_BASE_QUATERNION,
                base_mass,
                base_com,
                ground_friction,
            )
        )
        self._actuator_ctrl_range = _CONTROL_RANGE.resolve(self.model, context=type(self).__name__)
        self._actuator_types = _ACTUATOR_TYPES.resolve(self.model, context=type(self).__name__)
        self._actuator_kp = _ACTUATOR_KP.resolve(self.model, context=type(self).__name__)
        self._actuator_damping = _ACTUATOR_DAMPING.resolve(self.model, context=type(self).__name__)
        self._base_mass = base_mass.resolve(self.model, context=type(self).__name__)
        self._base_com = base_com.resolve(self.model, context=type(self).__name__)
        self._ground_friction = ground_friction.resolve(self.model, context=type(self).__name__)
        self._init_base_pose = torch.cat(
            (
                _INITIAL_BASE_POSITION.resolve(self.model, context=type(self).__name__),
                _INITIAL_BASE_QUATERNION.resolve(self.model, context=type(self).__name__),
            )
        )
        self.sim_data = self.sim.compile_reads(_sim_data_queries(cfg))
        self._ctrl_writes = self.sim.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))})
        self._base_link_name = robot.resolved_base_link_name
        self._reset_program = self.sim.compile_writes(
            {
                "base_position": BodyPositionWrite(selection=BodySelector(entity=None, names=(self._base_link_name,))),
                "base_rotation": BodyRotationWrite(selection=BodySelector(entity=None, names=(self._base_link_name,))),
                "base_linear_velocity": BodyLinearVelocityWrite(
                    selection=BodySelector(entity=None, names=(self._base_link_name,))
                ),
                "base_angular_velocity": BodyAngularVelocityWrite(
                    selection=BodySelector(entity=None, names=(self._base_link_name,))
                ),
                "joints_position": JointPositionWrite(selection=JointSelector("robot")),
                "joints_velocity": JointVelocityWrite(selection=JointSelector("robot")),
            },
            reset=True,
        )
        self._reset_position = self._reset_program.buffer("base_position")[:, 0]
        self._reset_rotation = self._reset_program.buffer("base_rotation")[:, 0]
        self._reset_linear_velocity = self._reset_program.buffer("base_linear_velocity")[:, 0]
        self._reset_angular_velocity = self._reset_program.buffer("base_angular_velocity")[:, 0]
        self._reset_joint_position = self._reset_program.buffer("joints_position")
        self._reset_joint_velocity = self._reset_program.buffer("joints_velocity")
        self._num_action = self.num_actuators
        self._num_feet = len(legs)
        self._feet_contact_sensors = (
            "front_left_contact",
            "front_right_contact",
            "rear_left_contact",
            "rear_right_contact",
        )
        self._feet_position_sensors = foot_position_sensors
        velocity_cfg = cfg.commands.velocity
        # Two independent torch streams derived from one root seed drawn from
        # the global torch RNG (training frameworks seed torch, so runs stay
        # reproducible under their seeding).
        root_seed = int(torch.randint(0, 2**32 - 1, (1,)).item())
        self._command_rng = torch.Generator()
        self._command_rng.manual_seed(root_seed)
        self._randomization_rng = torch.Generator()
        self._randomization_rng.manual_seed(root_seed + 1)
        # Episode-level standing sampling already zeroes the command for the
        # whole episode in reset(); keep the per-command standing draw disabled
        # so the two mechanisms do not compound into a higher standing rate.
        self._velocity_command_binding = RandomPlanarVelocityBinding(
            torch.as_tensor(velocity_cfg.lower, dtype=torch.float32),
            torch.as_tensor(velocity_cfg.upper, dtype=torch.float32),
            rng=self._command_rng,
            standing_probability=(0.0 if velocity_cfg.standing_episode else velocity_cfg.standing_probability),
            hard_case_probability=velocity_cfg.hard_case_probability,
            hard_cases=velocity_cfg.hard_cases,
        )
        if not math.isfinite(velocity_cfg.standing_threshold) or velocity_cfg.standing_threshold < 0.0:
            raise ValueError(
                f"standing_threshold must be finite and non-negative, got {velocity_cfg.standing_threshold}"
            )

        actuator_names = self.model.entity_map.actuator_names
        actuator_joint_targets = self.model.entity_map.actuator_joint_targets
        actuator_joint_names = tuple(actuator_joint_targets[name] for name in actuator_names)
        self.default_angles = _resolve_key_pose(robot, actuator_joint_names, cfg.key_pose_name)
        if self.default_angles.shape != (self._num_action,):
            raise ValueError(
                "Quadruped default joint positions must match actuator count: "
                f"got {tuple(self.default_angles.shape)}, expected {(self._num_action,)}"
            )
        ctrl_ranges = self._actuator_ctrl_range
        self._joint_position_lower = ctrl_ranges[:, 0]
        self._joint_position_upper = ctrl_ranges[:, 1]
        self._init_action_space()
        self._init_observation_spec()

        self._init_base_pose[:3] = torch.tensor(cfg.initial_base_position, dtype=torch.float32)
        self._init_joint_position = self.default_angles.clone()
        self._hip_indices = torch.tensor(
            [index for index, name in enumerate(actuator_joint_names) if "hip" in name],
            dtype=torch.int64,
        )

        has_non_position_actuator = any(
            actuator_type is not ActuatorType.POSITION for actuator_type in self._actuator_types
        )
        if cfg.randomization.enabled and has_non_position_actuator:
            raise TypeError("Quadruped PD randomization requires position actuators")
        self._randomize_action_delay = cfg.randomization.enabled and any(cfg.randomization.action_delay_steps)
        # Declare the enabled override writes once and batch every reset's
        # randomization into a single program execution.
        randomize_writes = {}
        self._randomize_kp = cfg.randomization.enabled and cfg.randomization.kp_scale_range != (1.0, 1.0)
        self._randomize_damping = cfg.randomization.enabled and cfg.randomization.damping_scale_range != (1.0, 1.0)
        self._randomize_friction = cfg.randomization.enabled and cfg.randomization.sliding_friction_range is not None
        self._randomize_base_mass = cfg.randomization.enabled and (
            cfg.randomization.base_mass_scale_range != (1.0, 1.0) or any(cfg.randomization.base_mass_offset_range)
        )
        self._randomize_base_com = cfg.randomization.enabled and any(cfg.randomization.base_com_offset_noise)
        if self._randomize_kp:
            randomize_writes["kp"] = ActuatorKpWrite(selection=ActuatorSelector(entity=None, names=actuator_names))
        if self._randomize_damping:
            randomize_writes["damping"] = ActuatorDampingWrite(
                selection=ActuatorSelector(entity=None, names=actuator_names)
            )
        if self._randomize_friction:
            randomize_writes["friction"] = GeomFrictionWrite(
                selection=GeomSelector(entity=None, names=(cfg.ground_geom_name,))
            )
        if self._randomize_base_mass:
            randomize_writes["mass"] = LinkMassWrite(selection=LinkSelector(entity=None, names=(self._base_link_name,)))
        if self._randomize_base_com:
            randomize_writes["com"] = LinkComWrite(selection=LinkSelector(entity=None, names=(self._base_link_name,)))
        self._randomize_writes = self.sim.compile_writes(randomize_writes) if randomize_writes else None

        self.feet_contact = torch.zeros((num_envs, self._num_feet), dtype=torch.bool)
        self._last_feet_contact = torch.zeros((num_envs, self._num_feet), dtype=torch.bool)
        self.feet_pos = torch.zeros((num_envs, self._num_feet, 3), dtype=torch.float32)
        self._last_feet_pos = torch.zeros_like(self.feet_pos)
        self.feet_world_pos = torch.zeros_like(self.feet_pos)
        self._last_feet_world_pos = torch.zeros_like(self.feet_world_pos)
        self._static_anchor_pos = torch.zeros((num_envs, self._num_feet, 2), dtype=torch.float32)
        self._static_anchor_valid = torch.zeros((num_envs, self._num_feet), dtype=torch.bool)
        self._last_joint_vel = torch.zeros((num_envs, self._num_action), dtype=torch.float32)
        self._default_feet_width: torch.Tensor | None = None
        self._default_base_com_forward_offset: torch.Tensor | None = None

        # Episode-scoped task state: full-batch buffers, reset writes the done
        # rows in place.
        self._commands = torch.zeros((num_envs, 3), dtype=torch.float32)
        self._command_resampling_time = torch.full((num_envs,), torch.inf, dtype=torch.float32)
        self._command_control_steps = 0
        self._phase = torch.zeros(num_envs, dtype=torch.float32)
        self._feet_phase = torch.zeros((num_envs, self._num_feet), dtype=torch.float32)
        self._gait_schedule_alpha = torch.zeros(num_envs, dtype=torch.float32)
        self._gait_frequency = torch.full((num_envs,), float(cfg.gait_frequency), dtype=torch.float32)
        self._swing_fraction = torch.full((num_envs,), float(cfg.reward_config.swing_fraction), dtype=torch.float32)
        self._current_actions = torch.zeros((num_envs, self._num_action), dtype=torch.float32)
        self._last_actions = torch.zeros((num_envs, self._num_action), dtype=torch.float32)
        self._action_delay_steps = torch.zeros(num_envs, dtype=torch.int64)
        self._set_hard_case_probability(0)

        observation_cfg = cfg.observation
        self._gyro_scale = float(observation_cfg.gyro)
        self._joint_velocity_scale = float(observation_cfg.joint_velocity)
        self._command_scale = torch.tensor(observation_cfg.command, dtype=torch.float32)
        self._linvel_scale = float(observation_cfg.linvel)

        # Applied joint targets and PD gains are kept as tensors so the torque
        # penalty uses the same values the position servos actually received.
        self._applied_targets = self.default_angles.expand(num_envs, -1).clone()
        self._kp = self._actuator_kp.expand(num_envs, -1).clone()
        self._kd = self._actuator_damping.expand(num_envs, -1).clone()
        force_range = _FORCE_RANGE.resolve(self.model, context=type(self).__name__)
        self._torque_lower = force_range[:, 0]
        self._torque_upper = force_range[:, 1]
        self.torques = torch.zeros((num_envs, self._num_action), dtype=torch.float32)
        self._pd_reads = None
        self._substep_error_codes = None
        if cfg.reward_config.scales.torques != 0.0:
            joint_selection = JointSelector(entity=None, names=actuator_joint_names)
            self._pd_reads = self.sim.compile_reads(
                {
                    "position": JointPositionQuery(selection=joint_selection),
                    "velocity": JointVelocityQuery(selection=joint_selection),
                }
            )
            self._substep_error_codes = torch.zeros_like(self.engine_error_codes)

        self._standing_episode = torch.zeros(num_envs, dtype=torch.bool)
        self._termination_reads = None
        if cfg.termination_geom_names:
            self._termination_reads = self.sim.compile_reads(
                {
                    "contact": GeomPairCollidingQuery(
                        selection=GeomPairSelector(
                            pairs=tuple(
                                (robot.resolve_name(name), cfg.ground_geom_name) for name in cfg.termination_geom_names
                            )
                        )
                    )
                }
            )
        randomization_cfg = cfg.randomization
        self._push_writes = None
        if (
            randomization_cfg.enabled
            and randomization_cfg.push_interval_steps > 0
            and randomization_cfg.push_velocity_xy > 0.0
        ):
            self._push_writes = self.sim.compile_writes(
                {
                    "velocity": BodyLinearVelocityWrite(
                        selection=BodySelector(entity=None, names=(self._base_link_name,))
                    )
                },
                forward_kinematics=False,
            )

    # ---- obs/action space plumbing ----------------------------------------

    def _policy_obs_dim(self) -> int:
        # gyro(3) + gravity(3) + dof_diff(A) + dof_vel(A) + last_actions(A)
        # + command(3) + feet_phase(num_feet)
        return 3 + 3 + 3 * self._num_action + 3 + self._num_feet

    def _value_obs_dim(self) -> int:
        return self._policy_obs_dim() + 3  # + local linvel(3)

    def _init_action_space(self):
        self._action_space = asymmetric_residual_action_space(
            torch.stack((self._joint_position_lower, self._joint_position_upper)),
            self.default_angles,
            self.cfg.control_config.action_scale,
        )

    def _init_observation_spec(self) -> None:
        self._observation_spec = ObservationSpec(
            {
                "policy": ObservationGroupSpec(
                    gym.spaces.Box(-np.inf, np.inf, (self._policy_obs_dim(),), dtype=np.float32)
                ),
                "value": ObservationGroupSpec(
                    gym.spaces.Box(-np.inf, np.inf, (self._value_obs_dim(),), dtype=np.float32)
                ),
            }
        )

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    # ---- state accessors --------------------------------------------------

    def get_dof_pos(self) -> torch.Tensor:
        return self.sim_data["joint_dof_pos"]

    def get_dof_vel(self) -> torch.Tensor:
        return self.sim_data["joint_dof_vel"]

    def get_local_linvel(self) -> torch.Tensor:
        return self.sim_data["local_linvel"]

    def get_gyro(self) -> torch.Tensor:
        return self.sim_data["gyro"]

    def get_gravity(self) -> torch.Tensor:
        return self.sim_data["upvector"]

    # ---- contact / phase helpers -----------------------------------------

    def _obs_noise(self, data: torch.Tensor, scale: float) -> torch.Tensor:
        level = float(self.cfg.noise_config.level)
        if level <= 0.0:
            return data
        noise = torch.rand(data.shape, dtype=torch.float32) * 2.0 - 1.0
        return data + level * scale * noise

    def _read_feet_contact(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        rows = slice(None) if env_ids is None else env_ids
        inputs = self.sim_data
        contacts = torch.zeros((self._num_envs, self._num_feet), dtype=torch.bool)
        threshold = float(self.cfg.scene.contact_force_threshold)
        for i, name in enumerate(self._feet_contact_sensors):
            if threshold > 0.0:
                # Contact-frame force reports found, force(xyz), ...; x is
                # the normal component.
                contacts[rows, i] = inputs[name][rows, 1] > threshold
            else:
                contacts[rows, i] = inputs[name][rows, 0] > 0.0
        return contacts

    def _update_feet_buffers(self, env_ids: torch.Tensor | None = None) -> None:
        contacts = self._read_feet_contact(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self._last_feet_contact[rows, :] = self.feet_contact[rows, :]
        self.feet_contact[rows, :] = contacts[rows, :]
        for i, name in enumerate(self._feet_position_sensors):
            self.feet_pos[rows, i, :] = self.sim_data[name][rows]
        for i, name in enumerate(("FL_world_pos", "FR_world_pos", "RL_world_pos", "RR_world_pos")):
            self.feet_world_pos[rows, i, :] = self.sim_data[name][:, 0][rows]

    def _advance_phase(self):
        commands = self._commands
        if self.cfg.gait_schedule_enabled:
            # Anchor the schedule to the measured forward gaits. Lateral and
            # yaw commands map to equivalent sagittal speeds so they do not
            # remain trapped in the measured low-speed anchors.
            speed = torch.maximum(
                torch.maximum(
                    torch.abs(commands[:, 0]),
                    float(self.cfg.gait_schedule_lateral_weight) * torch.abs(commands[:, 1]),
                ),
                float(self.cfg.gait_schedule_yaw_weight) * torch.abs(commands[:, 2]),
            )
            speed_low = float(self.cfg.gait_schedule_speed_low)
            speed_high = float(self.cfg.gait_schedule_speed_high)
            target_alpha = torch.clamp((speed - speed_low) / (speed_high - speed_low), 0.0, 1.0)
            alpha_rate = self.cfg.ctrl_dt / float(self.cfg.gait_schedule_smoothing_time_s)
            delta = target_alpha - self._gait_schedule_alpha
            self._gait_schedule_alpha += torch.sign(delta) * torch.clamp(torch.abs(delta), max=alpha_rate)
            self._gait_frequency[:] = float(self.cfg.gait_schedule_frequency_low) + self._gait_schedule_alpha * (
                float(self.cfg.gait_schedule_frequency_high) - float(self.cfg.gait_schedule_frequency_low)
            )
            self._swing_fraction[:] = float(self.cfg.gait_schedule_swing_fraction_low) + self._gait_schedule_alpha * (
                float(self.cfg.gait_schedule_swing_fraction_high) - float(self.cfg.gait_schedule_swing_fraction_low)
            )
        else:
            self._gait_schedule_alpha.zero_()
            self._gait_frequency.fill_(float(self.cfg.gait_frequency))
            self._swing_fraction.fill_(float(self.cfg.reward_config.swing_fraction))
        if bool(torch.any((self._swing_fraction <= 0.0) | (self._swing_fraction >= 1.0))):
            raise ValueError("scheduled swing fraction must lie strictly inside (0, 1)")

        standing = torch.linalg.vector_norm(commands, dim=1) < self.cfg.commands.velocity.standing_threshold
        phase = self._phase
        # Freeze the hidden clock while standing; movement resumes from the
        # phase where the robot stopped instead of restarting at zero.
        phase[:] = torch.where(
            standing,
            phase,
            torch.remainder(phase + self.cfg.ctrl_dt * self._gait_frequency, 1.0),
        )
        # Standing observations keep the per-foot trot offsets at clock zero so
        # the policy still sees the scheduled leg order while standing.
        observed_phase = torch.where(standing, torch.zeros_like(phase), phase)
        feet_phase = self._feet_phase
        # Each trot pair swings together; pair ``n`` is offset by half a cycle
        # relative to pair ``n-1``.
        for pair_idx, (i, j) in enumerate(self.cfg.trot_pairs):
            value = torch.remainder(observed_phase + 0.5 * pair_idx, 1.0)
            feet_phase[:, i] = value
            feet_phase[:, j] = value

    # ---- env loop ---------------------------------------------------------

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        actions = torch.as_tensor(actions, dtype=torch.float32)
        self._last_actions.copy_(self._current_actions)
        self._current_actions.copy_(actions)
        if self._randomize_action_delay:
            use_last = self._action_delay_steps == 1
            exec_actions = torch.where(use_last[:, None], self._last_actions, actions)
        else:
            exec_actions = self._last_actions if self.cfg.control_config.simulate_action_latency else actions
        targets = exec_actions * self.cfg.control_config.action_scale + self.default_angles
        self._applied_targets.copy_(targets)
        self._ctrl_writes.buffer("ctrl").copy_(targets)
        self._ctrl_writes.execute()
        return None

    def _build_observation(self) -> EnvObs:
        """Read refreshed task inputs without publishing or advancing task state."""
        noise_cfg = self.cfg.noise_config
        diff = self.get_dof_pos() - self.default_angles
        noisy_gyro = self._obs_noise(self.get_gyro(), noise_cfg.scale_gyro)
        noisy_gravity = self._obs_noise(self.get_gravity(), noise_cfg.scale_gravity)
        noisy_diff = self._obs_noise(diff, noise_cfg.scale_joint_angle)
        noisy_dof_vel = self._obs_noise(self.get_dof_vel(), noise_cfg.scale_joint_vel)
        noisy_linvel = self._obs_noise(self.get_local_linvel(), noise_cfg.scale_linvel)
        command = self._commands
        last_actions = self._current_actions
        feet_phase = self._feet_phase

        policy = torch.cat(
            [
                noisy_gyro * self._gyro_scale,
                -noisy_gravity,
                noisy_diff,
                noisy_dof_vel * self._joint_velocity_scale,
                last_actions,
                command * self._command_scale,
                feet_phase,
            ],
            dim=1,
        )
        if self.cfg.observation.value_linvel_first:
            noisy = self.cfg.noise_config.apply_to_value
            value = torch.cat(
                [
                    (noisy_linvel if noisy else self.get_local_linvel()) * self._linvel_scale,
                    (noisy_gyro if noisy else self.get_gyro()) * self._gyro_scale,
                    -(noisy_gravity if noisy else self.get_gravity()),
                    noisy_diff if noisy else diff,
                    (noisy_dof_vel if noisy else self.get_dof_vel()) * self._joint_velocity_scale,
                    last_actions,
                    command * self._command_scale,
                    feet_phase,
                ],
                dim=1,
            )
        else:
            linvel_obs = noisy_linvel if self.cfg.noise_config.apply_to_value else self.get_local_linvel()
            value = torch.cat([policy, linvel_obs * self._linvel_scale], dim=1)
        expected_policy = self._policy_obs_dim()
        expected_value = self._value_obs_dim()
        if policy.shape[1] != expected_policy or value.shape[1] != expected_value:
            raise ValueError(
                f"Unexpected quadruped obs shapes: policy={tuple(policy.shape)}, "
                f"expected policy[{expected_policy}]; value={tuple(value.shape)}, "
                f"expected value[{expected_value}]"
            )
        return EnvObs({"policy": policy, "value": value})

    def compute_observation(self, state: ArrayEnvState) -> None:
        observation = self._build_observation()
        state.obs.policy.copy_(observation.policy)
        state.obs.value.copy_(observation.value)

    def _capture_final_obs(self, env_ids: torch.Tensor) -> FinalObs:
        # Use the same pre-reset inputs and default noise stream as normal
        # observation publication, but never write its alternating buffers.
        observation = self._build_observation()
        return FinalObs(env_ids.clone(), EnvObs({name: rows[env_ids] for name, rows in observation.groups.items()}))

    def compute_transition(self, state: ArrayEnvState) -> None:
        self.sim_data.execute()
        self._command_control_steps += 1
        self._set_hard_case_probability(
            self._command_control_steps // self.cfg.commands.velocity.hard_case_curriculum_steps_per_iteration
        )
        self._update_commands()
        self._advance_phase()
        self._update_feet_buffers()

        terminated = torch.zeros((self._num_envs,), dtype=torch.bool)
        if self.cfg.termination_use_up_z:
            terminated = self.get_gravity()[:, 2] <= self.cfg.termination_min_up_z
        if self._termination_reads is not None:
            self._termination_reads.execute()
            terminated = terminated | self._termination_reads["contact"].any(dim=1)
        reward = self._compute_reward(state, self.get_local_linvel(), self.get_gyro(), self.get_dof_pos())
        self._last_feet_pos.copy_(self.feet_pos)
        self._last_feet_world_pos.copy_(self.feet_world_pos)
        self._last_joint_vel.copy_(self.get_dof_vel())
        state.reward.copy_(reward)
        state.terminated.copy_(terminated)
        self._apply_push()

    def physics_step(self) -> None:
        """Advance physics, estimating PD torque per substep when enabled."""
        if self._pd_reads is None:
            super().physics_step()
            return
        self.engine_error_codes.zero_()
        for _ in range(self.cfg.sim_substeps):
            self._pd_reads.execute()
            torque = (
                self._kp * (self._applied_targets - self._pd_reads["position"])
                - self._kd * (self._pd_reads["velocity"])
            )
            self.torques.copy_(torch.clamp(torque, self._torque_lower, self._torque_upper))
            self.sim.step(1, result=self._substep_error_codes)
            self.engine_error_codes.copy_(
                torch.where(self.engine_error_codes == 0, self._substep_error_codes, self.engine_error_codes)
            )

    def _apply_push(self) -> None:
        cfg = self.cfg.randomization
        if self._push_writes is None or self._command_control_steps % cfg.push_interval_steps != 0:
            return
        velocity = (torch.rand((self._num_envs, 3), dtype=torch.float32) * 2.0 - 1.0) * cfg.push_velocity_xy
        velocity[:, 2] = 0.0
        self._push_writes.buffer("velocity")[:, 0] = velocity
        self._push_writes.execute()

    def _compute_reward(
        self, state: ArrayEnvState, linvel: torch.Tensor, gyro: torch.Tensor, dof_pos: torch.Tensor
    ) -> torch.Tensor:
        reward = torch.zeros((self._num_envs,), dtype=torch.float32)
        reward_cfg = self.cfg.reward_config
        reward_fns = {
            "tracking_lin_vel": self._reward_tracking_lin_vel,
            "tracking_ang_vel": self._reward_tracking_ang_vel,
            "lin_vel_z": self._reward_lin_vel_z,
            "ang_vel_xy": self._reward_ang_vel_xy,
            "base_height": self._reward_base_height,
            "action_rate": self._reward_action_rate,
            "similar_to_default": self._reward_similar_to_default,
            "feet_spacing": self._reward_feet_spacing,
            "contact": self._reward_contact,
            "swing_feet_z": self._reward_swing_feet_z,
            "swing_contact": self._reward_swing_contact,
            "touchdown_velocity": self._reward_touchdown_velocity,
            "flat_orientation": self._reward_flat_orientation,
            "dof_acc": self._reward_dof_acc,
            "hip_position": self._reward_hip_position,
            "base_com_position": self._reward_base_com_position,
            "hip_pos": self._reward_hip_pos,
            "torques": self._reward_torques,
            "dof_vel": self._reward_dof_vel,
            "feet_slip": self._reward_feet_slip,
        }
        reward_items = {}
        for name, reward_fn in reward_fns.items():
            scale = getattr(reward_cfg.scales, name)
            if scale == 0:
                continue
            rew = reward_fn(linvel, gyro, dof_pos)
            weighted = rew * scale
            reward += weighted
            reward_items[name] = weighted

        if reward_cfg.only_positive_rewards:
            reward = reward.clamp(min=0.0)
        state.reward_terms.update(reward_items)
        return reward * self.cfg.ctrl_dt

    def reset(self, env_ids: torch.Tensor) -> None:
        num_reset = env_ids.numel()
        if self._default_feet_width is None and (
            self.cfg.reward_config.scales.feet_spacing != 0.0 or self.cfg.reward_config.scales.base_com_position != 0.0
        ):
            self._capture_default_feet_width(env_ids)

        base_pose = self._init_base_pose.repeat(num_reset, 1)
        base_linear_velocity = torch.zeros((num_reset, 3), dtype=torch.float32)
        base_angular_velocity = torch.zeros((num_reset, 3), dtype=torch.float32)
        joint_position = self._init_joint_position.repeat(num_reset, 1)
        joint_velocity = torch.zeros((num_reset, self._reset_joint_velocity.shape[1]), dtype=torch.float32)
        self._randomize_dof_noise(env_ids, base_linear_velocity, base_angular_velocity, joint_position, joint_velocity)

        spawn_range = self.cfg.spawn_xy_range
        if spawn_range > 0.0:
            xy = (torch.rand(num_reset, 2, dtype=torch.float32) * 2.0 - 1.0) * spawn_range
            ground_height = (
                self.sim.sample_terrain_height(self.cfg.ground_geom_name, env_ids, xy[:, None, :] + _FOOTPRINT)
                .max(dim=1)
                .values
            )
            base_pose[:, :2] = xy
            base_pose[:, 2] = self._init_base_pose[2] + ground_height

        _reset_pose = base_pose
        self._reset_position[env_ids] = _reset_pose[:, :3]
        self._reset_rotation[env_ids] = _reset_pose[:, 3:7]
        self._reset_linear_velocity[env_ids] = base_linear_velocity
        self._reset_angular_velocity[env_ids] = base_angular_velocity
        self._reset_joint_position[env_ids] = joint_position
        self._reset_joint_velocity[env_ids] = joint_velocity
        self._reset_program.execute(env_ids)
        self._randomize_params(env_ids)

        self.sim_data.execute(env_ids)
        self._last_feet_contact[env_ids] = False
        self.feet_contact[env_ids] = False
        self._static_anchor_valid[env_ids] = False
        self._update_feet_buffers(env_ids)
        self._last_feet_pos[env_ids] = self.feet_pos[env_ids]
        self._last_feet_world_pos[env_ids] = self.feet_world_pos[env_ids]
        self._last_joint_vel[env_ids] = self.get_dof_vel()[env_ids]

        velocity_cfg = self.cfg.commands.velocity
        if velocity_cfg.standing_episode:
            self._standing_episode[env_ids] = (
                torch.rand(num_reset, generator=self._command_rng) < velocity_cfg.standing_probability
            )
        self._commands[env_ids] = torch.as_tensor(self.resample_commands(num_reset), dtype=torch.float32)
        if velocity_cfg.standing_episode:
            self._commands[env_ids[self._standing_episode[env_ids]]] = 0.0
        self._command_resampling_time[env_ids] = self._sample_command_resampling_time(num_reset)
        self._phase[env_ids] = 0.0
        self._feet_phase[env_ids] = 0.0
        self._gait_schedule_alpha[env_ids] = 0.0
        if self.cfg.gait_schedule_enabled:
            self._gait_frequency[env_ids] = float(self.cfg.gait_schedule_frequency_low)
            self._swing_fraction[env_ids] = float(self.cfg.gait_schedule_swing_fraction_low)
        else:
            self._gait_frequency[env_ids] = float(self.cfg.gait_frequency)
            self._swing_fraction[env_ids] = float(self.cfg.reward_config.swing_fraction)
        self._current_actions[env_ids] = 0.0
        self._last_actions[env_ids] = 0.0

    def _set_hard_case_probability(self, iteration: int) -> None:
        """Apply the configured command curriculum for the current train step."""
        velocity_cfg = self.cfg.commands.velocity
        curriculum = velocity_cfg.hard_case_curriculum
        if not curriculum:
            probability = velocity_cfg.hard_case_probability
        elif iteration <= curriculum[0][0]:
            probability = curriculum[0][1]
        elif iteration >= curriculum[-1][0]:
            probability = curriculum[-1][1]
        else:
            probability = curriculum[-1][1]
            for (left_iteration, left_probability), (right_iteration, right_probability) in zip(
                curriculum, curriculum[1:]
            ):
                if left_iteration <= iteration <= right_iteration:
                    fraction = (iteration - left_iteration) / (right_iteration - left_iteration)
                    probability = left_probability + fraction * (right_probability - left_probability)
                    break
        self._velocity_command_binding.set_hard_case_probability(probability)

    def _capture_default_feet_width(self, env_ids: torch.Tensor) -> None:
        """Read the nominal front and rear foot widths from the default pose."""
        num_reset = env_ids.numel()
        base_pose = self._init_base_pose.repeat(num_reset, 1)
        joint_position = self._init_joint_position.repeat(num_reset, 1)
        joint_velocity = torch.zeros((num_reset, self._reset_joint_velocity.shape[1]), dtype=torch.float32)

        self._reset_position[env_ids] = base_pose[:, :3]
        self._reset_rotation[env_ids] = base_pose[:, 3:7]
        self._reset_linear_velocity[env_ids] = 0.0
        self._reset_angular_velocity[env_ids] = 0.0
        self._reset_joint_position[env_ids] = joint_position
        self._reset_joint_velocity[env_ids] = joint_velocity
        self._reset_program.execute(env_ids)
        self.sim_data.execute(env_ids)
        self._last_feet_contact[env_ids] = False
        self.feet_contact[env_ids] = False
        self._static_anchor_valid[env_ids] = False
        self._update_feet_buffers(env_ids)
        self._last_feet_world_pos[env_ids] = self.feet_world_pos[env_ids]

        front_width = self.feet_pos[env_ids, 0, 1] - self.feet_pos[env_ids, 1, 1]
        rear_width = self.feet_pos[env_ids, 2, 1] - self.feet_pos[env_ids, 3, 1]
        self._default_feet_width = torch.stack([front_width, rear_width], dim=1).mean(dim=0)
        base_com_x = float(self._base_com[0])
        self._default_base_com_forward_offset = float(
            torch.mean(base_com_x - torch.mean(self.feet_pos[env_ids, :, 0], dim=1))
        )

    def resample_commands(self, num_envs: int) -> torch.Tensor:
        return self._velocity_command_binding.read_command(batch_size=num_envs).values

    def _sample_command_resampling_time(self, num_envs: int) -> torch.Tensor:
        interval = self.cfg.commands.velocity.resampling_seconds_range
        if interval is None:
            return torch.full((num_envs,), torch.inf, dtype=torch.float32)
        low, high = interval
        return _torch_uniform(self._command_rng, low, high, (num_envs,))

    def _update_commands(self) -> None:
        if self.cfg.commands.velocity.resampling_seconds_range is None:
            return
        remaining = self._command_resampling_time
        remaining -= self.cfg.ctrl_dt
        due = remaining <= 0.0
        num_due = int(due.sum())
        if num_due:
            self._commands[due] = torch.as_tensor(self.resample_commands(num_due), dtype=torch.float32)
            if self.cfg.commands.velocity.standing_episode:
                self._commands[due & self._standing_episode] = 0.0
            remaining[due] = self._sample_command_resampling_time(num_due)

    def _randomize_dof_noise(
        self,
        env_ids: torch.Tensor,
        base_linear_velocity: torch.Tensor,
        base_angular_velocity: torch.Tensor,
        joint_position: torch.Tensor,
        joint_velocity: torch.Tensor,
    ) -> None:
        num_reset = env_ids.numel()
        randomization = self.cfg.randomization
        if not randomization.enabled:
            return
        rng = self._randomization_rng
        num_action = self._num_action

        if randomization.joint_pos_scale_range != (1.0, 1.0):
            scale = _torch_uniform(rng, *randomization.joint_pos_scale_range, (num_reset, num_action))
            joint_position[:, -num_action:] *= scale
        if randomization.joint_pos_noise > 0.0:
            joint_position[:, -num_action:] += _torch_uniform(
                rng, -randomization.joint_pos_noise, randomization.joint_pos_noise, (num_reset, num_action)
            )
            joint_position[:, -num_action:] = torch.clamp(
                joint_position[:, -num_action:],
                min=self._joint_position_lower,
                max=self._joint_position_upper,
            )
        if randomization.joint_vel_noise > 0.0:
            joint_velocity[:, -num_action:] += _torch_uniform(
                rng, -randomization.joint_vel_noise, randomization.joint_vel_noise, (num_reset, num_action)
            )

        if any(randomization.base_lin_vel_noise):
            noise = torch.as_tensor(randomization.base_lin_vel_noise, dtype=torch.float32)
            base_linear_velocity += _torch_uniform(rng, -noise, noise, (num_reset, 3))
        if any(randomization.base_ang_vel_noise):
            noise = torch.as_tensor(randomization.base_ang_vel_noise, dtype=torch.float32)
            base_angular_velocity += _torch_uniform(rng, -noise, noise, (num_reset, 3))

    def _randomize_params(self, env_ids: torch.Tensor) -> None:
        num_reset = env_ids.numel()
        randomization = self.cfg.randomization
        if not randomization.enabled:
            return
        rng = self._randomization_rng
        num_action = self._num_action

        if self._randomize_action_delay:
            delay_low, delay_high = randomization.action_delay_steps
            if delay_low == delay_high:
                self._action_delay_steps[env_ids] = delay_low
            else:
                self._action_delay_steps[env_ids] = torch.randint(
                    delay_low, delay_high + 1, (num_reset,), generator=rng
                )

        # All override writes for this reset batch into one program execution.
        program = self._randomize_writes
        if program is None:
            return

        if self._randomize_kp:
            kp_scale = _torch_uniform(rng, *randomization.kp_scale_range, (num_reset, num_action))
            self._kp[env_ids] = self._actuator_kp * kp_scale
            program.buffer("kp")[env_ids] = self._kp[env_ids]
        if self._randomize_damping:
            damping_scale = _torch_uniform(rng, *randomization.damping_scale_range, (num_reset, num_action))
            self._kd[env_ids] = self._actuator_damping * damping_scale
            program.buffer("damping")[env_ids] = self._kd[env_ids]
        if self._randomize_friction:
            friction = self._ground_friction.repeat(num_reset, 1)
            friction_low, friction_high = self.cfg.randomization.sliding_friction_range
            # Keep the configured range unchanged while exposing the policy to
            # the high-traction end more often.  The square-root transform
            # raises the probability of mu >= 1.2 from about 25% to about 45%,
            # targeting the forward/reverse failures seen in the audit without
            # adding a new reward or randomization field.
            friction_u = _torch_uniform(rng, 0.0, 1.0, (num_reset,))
            if self.cfg.randomization.sliding_friction_high_traction_sampling:
                friction_u = torch.sqrt(friction_u)
            friction[:, 0] = friction_low + (friction_high - friction_low) * friction_u
            program.buffer("friction")[env_ids, 0] = friction
        if self._randomize_base_mass:
            mass_scale = _torch_uniform(rng, *randomization.base_mass_scale_range, (num_reset,))
            mass_offset = _torch_uniform(rng, *randomization.base_mass_offset_range, (num_reset,))
            program.buffer("mass")[env_ids, 0] = self._base_mass * mass_scale + mass_offset
        if self._randomize_base_com:
            noise = torch.as_tensor(self.cfg.randomization.base_com_offset_noise, dtype=torch.float32)
            base_com_offset = _torch_uniform(rng, -noise, noise, (num_reset, 3))
            program.buffer("com")[env_ids, 0] = self._base_com + base_com_offset
        program.execute(env_ids)

    # ---- reward functions -------------------------------------------------

    def _reward_tracking_lin_vel(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del gyro, dof_pos
        reward_cfg = self.cfg.reward_config
        commands = self._commands
        error = torch.square(commands[:, :2] - linvel[:, :2])
        sigma = torch.full(
            (self._num_envs, 2),
            float(reward_cfg.tracking_lin_vel_sigma),
            dtype=torch.float32,
        )
        forward_sigma = reward_cfg.tracking_lin_vel_forward_sigma
        if forward_sigma is not None:
            sigma[:, 0] = torch.where(
                commands[:, 0] > 0.0,
                float(forward_sigma),
                float(reward_cfg.tracking_lin_vel_sigma),
            )
        lateral_sigma = reward_cfg.tracking_lin_vel_lateral_sigma
        if lateral_sigma is not None:
            sigma[:, 1] = float(lateral_sigma)
        return torch.exp(-torch.sum(error / sigma, dim=1))

    def _reward_tracking_ang_vel(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, dof_pos
        commands = self._commands
        error = torch.square(commands[:, 2] - gyro[:, 2])
        return torch.exp(-error / self.cfg.reward_config.tracking_ang_vel_sigma)

    def _reward_lin_vel_z(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del gyro, dof_pos
        return torch.square(linvel[:, 2])

    def _reward_ang_vel_xy(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, dof_pos
        return torch.sum(torch.square(gyro[:, :2]), dim=1)

    def _reward_base_height(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro, dof_pos
        base_pos = self.sim_data["base_pos"]
        env_ids = torch.arange(self._num_envs, dtype=torch.int64)
        ground_height = self.sim.sample_terrain_height(self.cfg.ground_geom_name, env_ids, base_pos[:, None, :2])[:, 0]
        base_height = base_pos[:, 2].to(torch.float32) - ground_height
        return torch.square(base_height - self.cfg.reward_config.base_height_target)

    def _reward_action_rate(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro, dof_pos
        current = self._current_actions
        last = self._last_actions
        return torch.sum(torch.square(current - last), dim=1)

    def _reward_similar_to_default(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro
        error = torch.sum(torch.abs(dof_pos - self.default_angles), dim=1)
        standing = torch.linalg.vector_norm(self._commands, dim=1) < self.cfg.commands.velocity.standing_threshold
        gain = 1.0 + (float(self.cfg.reward_config.standing_similar_to_default_gain) - 1.0) * standing
        return error * gain

    def _posture_constraint_scale(self) -> torch.Tensor:
        """Scale posture constraints down only for lateral/yaw commands.

        Standing and pure forward/backward commands retain full strength.  A
        smooth minimum of the lateral and yaw command magnitudes transitions
        the scale from 1.0 to a non-zero floor, so the constraints remain
        stabilizing during sidestepping and turning without dictating their
        nominal leg geometry.
        """
        activity = torch.maximum(torch.abs(self._commands[:, 1]), torch.abs(self._commands[:, 2]))
        progress = torch.clamp(
            (activity - self._POSTURE_GATE_START) / (self._POSTURE_GATE_END - self._POSTURE_GATE_START),
            0.0,
            1.0,
        )
        smooth = torch.square(progress) * (3.0 - 2.0 * progress)
        return 1.0 - (1.0 - self._POSTURE_GATE_FLOOR) * smooth

    def _reward_feet_spacing(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro, dof_pos
        if self._default_feet_width is None:
            return torch.zeros((self._num_envs,), dtype=torch.float32)

        front_width = self.feet_pos[:, 0, 1] - self.feet_pos[:, 1, 1]
        rear_width = self.feet_pos[:, 2, 1] - self.feet_pos[:, 3, 1]
        target_width = self._default_feet_width.to(torch.float32)
        reward_cfg = self.cfg.reward_config
        pair_widths = torch.stack([front_width, rear_width], dim=1)
        errors = torch.abs(pair_widths - target_width)
        excess = torch.clamp(errors - reward_cfg.feet_spacing_tolerance, min=0.0)
        pair_rewards = torch.exp(-torch.square(excess / reward_cfg.feet_spacing_sigma))
        return torch.mean(pair_rewards, dim=1) * self._posture_constraint_scale()

    def _reward_swing_feet_z(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro, dof_pos
        feet_phase = self._feet_phase
        contacts = self.feet_contact
        reward_cfg = self.cfg.reward_config
        # feet_pos is body-relative (framepos with ref=imu). The foot lifts
        # `target_height` above its stance position. Convert that world-frame
        # lift into the sensor frame using the configured base-to-sensor offset.
        swing_fraction = self._swing_fraction[:, None]
        swing_start = 1.0 - swing_fraction
        standing = torch.linalg.vector_norm(self._commands, dim=1) < self.cfg.commands.velocity.standing_threshold
        if reward_cfg.swing_feet_z_penalty:
            # World-frame lift target: penalize the squared height error of feet
            # that should be in swing. Standing rows and static commands are
            # excluded because their stance target is the ground itself.
            expected_contact = (feet_phase < swing_start) | standing[:, None]
            moving = (
                torch.linalg.vector_norm(self._commands[:, :2], dim=1) > self.cfg.commands.velocity.standing_threshold
            )
            height_error = torch.square(self.feet_world_pos[:, :, 2] - reward_cfg.target_foot_height)
            return torch.sum(height_error * ~expected_contact, dim=1) * (moving & ~standing)
        valid_swing = (feet_phase >= swing_start) & ~contacts
        sensor_ground_z = -reward_cfg.base_height_target - reward_cfg.foot_height_reference_offset
        target_z = sensor_ground_z + reward_cfg.target_foot_height
        if reward_cfg.swing_feet_z_sinusoidal:
            # Shape the vertical trajectory instead of holding the peak for the
            # entire swing.  The final part of the gait cycle is swing, so map
            # it to a smooth lift-and-place arc.  Rise and plateau fractions are
            # normalized by swing duration and make velocity zero at endpoints.
            swing_progress = torch.clamp((feet_phase - swing_start) / swing_fraction, 0.0, 1.0)
            rise_fraction = float(reward_cfg.swing_rise_fraction)
            plateau_fraction = float(reward_cfg.swing_plateau_fraction)
            if not 0.0 < rise_fraction < 1.0 or plateau_fraction < 0.0 or rise_fraction + plateau_fraction >= 1.0:
                raise ValueError("swing rise and plateau fractions must lie strictly inside the swing phase")
            plateau_start = rise_fraction
            descent_start = rise_fraction + plateau_fraction
            target_profile = torch.empty_like(swing_progress)
            rising = swing_progress < plateau_start
            plateauing = (swing_progress >= plateau_start) & (swing_progress < descent_start)
            descending = swing_progress >= descent_start
            target_profile[rising] = 0.5 * (1.0 - torch.cos(math.pi * swing_progress[rising] / rise_fraction))
            target_profile[plateauing] = 1.0
            descent_progress = (swing_progress[descending] - descent_start) / (1.0 - descent_start)
            target_profile[descending] = 0.5 * (1.0 + torch.cos(math.pi * descent_progress))
            target_z = sensor_ground_z + reward_cfg.target_foot_height * target_profile
        height_error = torch.square(self.feet_pos[:, :, 2] - target_z)
        sigma_sq = reward_cfg.swing_feet_height_sigma**2
        swing_rew = torch.exp(-height_error / sigma_sq) * valid_swing
        return torch.sum(swing_rew, dim=1) / self._num_feet

    def _reward_touchdown_velocity(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro, dof_pos
        reward_cfg = self.cfg.reward_config
        current_height = self.feet_pos[:, :, 2]
        previous_height = self._last_feet_pos[:, :, 2]
        vertical_speed = (current_height - previous_height) / max(float(self.cfg.ctrl_dt), 1e-6)
        sensor_ground_z = (
            reward_cfg.touchdown_height_threshold
            - reward_cfg.base_height_target
            - reward_cfg.foot_height_reference_offset
        )
        near_ground = (current_height < sensor_ground_z) & (vertical_speed < 0.0)
        normalized_speed = torch.clamp(
            torch.abs(vertical_speed) / reward_cfg.touchdown_speed_sigma,
            max=float(reward_cfg.touchdown_speed_clip),
        )
        return torch.mean(torch.square(normalized_speed) * near_ground, dim=1)

    def _reward_contact(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro, dof_pos
        res = torch.zeros((self._num_envs,), dtype=torch.float32)
        feet_phase = self._feet_phase
        contacts = self.feet_contact
        swing_start = 1.0 - self._swing_fraction
        for i in range(self._num_feet):
            target_contact = feet_phase[:, i] < swing_start
            res += (contacts[:, i] == target_contact).to(torch.float32)
        return res / self._num_feet

    def _reward_swing_contact(self, linvel, gyro, dof_pos) -> torch.Tensor:
        """Penalize contact most strongly during the middle of swing.

        Brief contact at lift-off and touchdown is a normal transition in a
        discrete-time simulator.  Weighting the interior of swing more
        strongly targets sustained dragging without adding another tuning
        parameter or changing the average penalty for a foot that remains in
        contact throughout swing.
        """
        del linvel, gyro, dof_pos
        swing_fraction = self._swing_fraction[:, None]
        swing_start = 1.0 - swing_fraction
        is_swing = self._feet_phase >= swing_start
        swing_contacts = self.feet_contact & is_swing
        if not self.cfg.reward_config.swing_contact_slip_penalty:
            return torch.sum(swing_contacts.to(torch.float32), dim=1) / self._num_feet

        swing_progress = torch.clamp(
            (self._feet_phase - swing_start) / swing_fraction,
            0.0,
            1.0,
        )
        phase_weight = 2.0 * torch.square(torch.sin(math.pi * swing_progress))
        weighted_contacts = swing_contacts.to(torch.float32) * phase_weight

        # Once a foot has remained in contact for two consecutive control
        # ticks, its horizontal displacement is ground slip rather than a
        # touchdown transition.  Keep the existing linear velocity penalty
        # for moving commands; static commands use the position anchor below
        # so slow creep cannot accumulate for free.
        consecutive_stance = self.feet_contact & self._last_feet_contact & ~is_swing
        horizontal_displacement = torch.linalg.vector_norm(
            self.feet_world_pos[:, :, :2] - self._last_feet_world_pos[:, :, :2], dim=2
        )
        horizontal_speed = horizontal_displacement / max(float(self.cfg.ctrl_dt), 1e-6)
        standing = torch.linalg.vector_norm(self._commands, dim=1) < self.cfg.commands.velocity.standing_threshold
        stance_motion = torch.clamp(6.0 * horizontal_speed, max=4.0) * consecutive_stance

        # In static stance, latch the world-frame contact point once contact
        # is confirmed for two consecutive ticks.  The latch is released on
        # command motion or liftoff, so it cannot constrain walking, turning,
        # or a normal swing/landing transition.
        static_stance = consecutive_stance & standing[:, None]
        self._static_anchor_valid &= standing[:, None] & self.feet_contact
        new_anchors = static_stance & ~self._static_anchor_valid
        self._static_anchor_pos[new_anchors] = self.feet_world_pos[:, :, :2][new_anchors]
        self._static_anchor_valid[new_anchors] = True
        anchor_error = torch.linalg.vector_norm(
            self.feet_world_pos[:, :, :2] - self._static_anchor_pos,
            dim=2,
        )
        anchor_excess = torch.clamp(anchor_error - self._STATIC_ANCHOR_DEADBAND, min=0.0)
        anchor_penalty = 4.0 * anchor_excess / (anchor_excess + self._STATIC_ANCHOR_SATURATION_SCALE)
        anchor_motion = anchor_penalty * self._static_anchor_valid * standing[:, None] * self.feet_contact
        stance_motion = torch.maximum(stance_motion, anchor_motion)
        raw_penalty = torch.sum(weighted_contacts + stance_motion, dim=1) / self._num_feet
        forward_scale = self.cfg.reward_config.swing_contact_forward_scale
        if forward_scale is None:
            return raw_penalty
        # The low-damping policy can evade speed tracking by keeping feet on
        # the ground and dragging.  Low-speed forward gait is especially prone
        # to that shortcut, so ramp this existing penalty with forward command
        # magnitude only.  Reverse, lateral, yaw, and standing commands retain
        # the nominal scale until they receive dedicated diagnostic evidence.
        direction_scale = 1.0 + (float(forward_scale) - 1.0) * torch.clamp(self._commands[:, 0], 0.0, 1.0)
        return raw_penalty * direction_scale

    def _reward_flat_orientation(self, linvel, gyro, dof_pos) -> torch.Tensor:
        """Penalize roll/pitch tilt while leaving yaw unconstrained."""
        del linvel, gyro, dof_pos
        upvector = self.get_gravity()
        return torch.sum(torch.square(upvector[:, :2]), dim=1)

    def _reward_dof_acc(self, linvel, gyro, dof_pos) -> torch.Tensor:
        """Penalize joint acceleration estimated from velocity changes."""
        del linvel, gyro, dof_pos
        joint_vel = self.get_dof_vel()
        acceleration = (joint_vel - self._last_joint_vel) / max(float(self.cfg.ctrl_dt), 1e-6)
        squared = torch.square(acceleration)
        if self.cfg.reward_config.dof_acc_reduction == "sum":
            return torch.sum(squared, dim=1)
        return torch.amax(squared, dim=1)

    def _reward_hip_position(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro
        if self._hip_indices.size == 0:
            return torch.zeros((self._num_envs,), dtype=torch.float32)

        reward_cfg = self.cfg.reward_config
        hip_error = torch.abs(dof_pos[:, self._hip_indices] - self.default_angles[self._hip_indices])
        excess = torch.clamp(hip_error - reward_cfg.hip_position_tolerance, min=0.0)
        normalized = torch.clamp(excess / reward_cfg.hip_position_sigma, max=3.0)
        return torch.mean(torch.square(normalized), dim=1) * self._posture_constraint_scale()

    def _reward_base_com_position(self, linvel, gyro, dof_pos) -> torch.Tensor:
        """Keep COM inside the standing or motion-specific envelope.

        Zero command retains the nominal handoff posture.  During motion the
        target remains the nominal handoff COM relative to the mean of all
        four feet, with a bounded command-dependent envelope.
        """
        del linvel, gyro, dof_pos
        reward_cfg = self.cfg.reward_config
        if self._default_base_com_forward_offset is None:
            return torch.zeros((self._num_envs,), dtype=torch.float32)

        base_com_x = float(self._base_com[0])
        # Keep the training reference identical to the audit metric:
        # COM x relative to the mean x of all four feet.  Using only the
        # currently contacting feet makes the reference jump every half gait
        # cycle and lets the policy evade the dynamic COM constraint while
        # still showing a large measured forward extension.
        all_feet_center = torch.mean(self.feet_pos[:, :, 0], dim=1)
        current_offset = base_com_x - all_feet_center

        commands = self._commands
        standing = torch.linalg.vector_norm(commands, dim=1) < self.cfg.commands.velocity.standing_threshold
        forward_speed = torch.clamp(commands[:, 0], 0.0, 1.0)
        backward_speed = torch.clamp(-commands[:, 0], 0.0, 1.0)
        upper_allowance = self._DYNAMIC_COM_FORWARD_ALLOWANCE * forward_speed
        lower_allowance = self._DYNAMIC_COM_BACKWARD_ALLOWANCE * backward_speed
        target = self._default_base_com_forward_offset
        upper = target + upper_allowance
        lower = target - lower_allowance
        excess = torch.clamp(torch.maximum(current_offset - upper, lower - current_offset), min=0.0)
        # Standing remains a symmetric nominal-position constraint; movement
        # uses the one-sided dynamic envelope above.
        standing_error = torch.abs(current_offset - self._default_base_com_forward_offset)
        excess = torch.where(standing, standing_error, excess)
        excess = torch.clamp(excess - reward_cfg.base_com_position_tolerance, min=0.0)
        normalized = excess / reward_cfg.base_com_position_sigma
        dynamic_scale = self._posture_constraint_scale()
        return torch.square(normalized) * torch.where(standing, 1.0, dynamic_scale)

    def _reward_hip_pos(self, linvel, gyro, dof_pos) -> torch.Tensor:
        """Squared hip offset, relaxed for lateral commands."""
        del linvel, gyro
        if self._hip_indices.size == 0:
            return torch.zeros((self._num_envs,), dtype=torch.float32)
        hip_error = dof_pos[:, self._hip_indices] - self.default_angles[self._hip_indices]
        lateral_gate = 0.8 - torch.abs(self._commands[:, 1])
        return lateral_gate * torch.sum(torch.square(hip_error), dim=1)

    def _reward_torques(self, linvel, gyro, dof_pos) -> torch.Tensor:
        """Penalize the PD torque estimate applied at the last control step."""
        del linvel, gyro, dof_pos
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_dof_vel(self, linvel, gyro, dof_pos) -> torch.Tensor:
        del linvel, gyro, dof_pos
        return torch.sum(torch.square(self.get_dof_vel()), dim=1)

    def _reward_feet_slip(self, linvel, gyro, dof_pos) -> torch.Tensor:
        """Penalize horizontal world-frame foot motion while in contact."""
        del linvel, gyro, dof_pos
        displacement = (self.feet_world_pos - self._last_feet_world_pos) / max(float(self.cfg.ctrl_dt), 1e-6)
        speed_squared = torch.sum(torch.square(displacement), dim=-1)
        return torch.sum(speed_squared * self.feet_contact, dim=-1)


__all__ = ["QuadrupedWalkTask"]
