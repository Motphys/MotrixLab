# Copyright Motphys Technology Co., Ltd. 2025, 2026


import gymnasium as gym
import numpy as np
import torch

from motrix_env_core import registry
from motrix_env_core.array.env import ArrayEnvState
from motrix_env_core.direct.env import DirectEnv
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim import (
    DofPositionLimitsQuery,
    GeomPairCollidingQuery,
    JointPositionQuery,
    JointPositionWrite,
    JointVelocityQuery,
    SensorValuesQuery,
    SitePositionQuery,
    SiteQuaternionQuery,
)
from motrix_env_core.sim.model import ActuatorControlRangeQuery, BodyJointNamesQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.geom import GeomPairSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_env_core.sim.write import (
    CtrlTargetsWrite,
    JointVelocityWrite,
    KinematicBodyPositionWrite,
    KinematicBodyRotationWrite,
)
from motrix_env_core.torch import reward as reward_utils
from motrix_envs.basic.manipulator.cfg import BringBallCfg

_ARM_JOINTS = (
    "arm_root",
    "arm_shoulder",
    "arm_elbow",
    "arm_wrist",
    "finger",
    "fingertip",
    "thumb",
    "thumbtip",
)

_TOUCH_SENSORS = ("palm_touch", "finger_touch", "thumb_touch", "fingertip_touch", "thumbtip_touch")

_HAND_GEOMS = (
    "hand",
    "palm1",
    "palm2",
    "thumb1",
    "thumb2",
    "thumbtip1",
    "thumbtip2",
    "finger1",
    "finger2",
    "fingertip1",
    "fingertip2",
)

_HAND_OBJECT_PAIRS = tuple((name, "ball") for name in _HAND_GEOMS)

_SIM_DATA_QUERIES = {
    "arm_pos": JointPositionQuery(
        selection=JointSelector(
            entity=None,
            names=("arm_root", "arm_shoulder", "arm_elbow", "arm_wrist", "thumb", "thumbtip", "finger", "fingertip"),
        )
    ),
    "arm_vel": JointVelocityQuery(
        selection=JointSelector(
            entity=None,
            names=("arm_root", "arm_shoulder", "arm_elbow", "arm_wrist", "thumb", "thumbtip", "finger", "fingertip"),
        )
    ),
    "grasp_pos": SitePositionQuery(selection=SiteSelector(entity=None, names=("grasp",))),
    "grasp_quat": SiteQuaternionQuery(selection=SiteSelector(entity=None, names=("grasp",))),
    "ball_pos": SitePositionQuery(selection=SiteSelector(entity=None, names=("ball",))),
    "target_pos": SitePositionQuery(selection=SiteSelector(entity=None, names=("target_ball",))),
    "fingertip_pos": SitePositionQuery(selection=SiteSelector(entity=None, names=("fingertip_touch",))),
    "thumbtip_pos": SitePositionQuery(selection=SiteSelector(entity=None, names=("thumbtip_touch",))),
    # Columns follow the declared sensors order (_TOUCH_SENSORS).
    "touch": SensorValuesQuery(selection=SensorSelector(names=_TOUCH_SENSORS)),
    "hand_object_colliding": GeomPairCollidingQuery(selection=GeomPairSelector(pairs=_HAND_OBJECT_PAIRS)),
}
_ACTUATOR_CONTROL_RANGE_QUERY = ActuatorControlRangeQuery(selection=ActuatorSelector(entity=None))
_DOF_POSITION_LIMITS_QUERY = DofPositionLimitsQuery()
_ARM_JOINT_NAMES_QUERY = BodyJointNamesQuery(selection=BodySelector(entity=None, names="upper_arm"))
_SIM_MODEL_QUERIES = (
    _ACTUATOR_CONTROL_RANGE_QUERY,
    _DOF_POSITION_LIMITS_QUERY,
    _ARM_JOINT_NAMES_QUERY,
)


def _sanitize_joint_limits(position_limits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    low, high = position_limits[:, 0], position_limits[:, 1]
    low = torch.where(torch.isfinite(low), low, torch.full_like(low, -torch.pi))
    high = torch.where(torch.isfinite(high), high, torch.full_like(high, torch.pi))
    return low.to(torch.float32), high.to(torch.float32)


def _quat_from_y_angle(angle: torch.Tensor) -> torch.Tensor:
    half = angle * 0.5
    zeros = torch.zeros_like(half)
    return torch.stack([zeros, torch.sin(half), zeros, torch.cos(half)], dim=-1)


def _quat_to_z_axis(quat: torch.Tensor) -> torch.Tensor:
    axis = torch.tensor([0.0, 0.0, 1.0], dtype=quat.dtype)
    w = quat[..., 3:4]
    im = quat[..., :3]
    t = 2.0 * torch.cross(im, axis.expand_as(im), dim=-1)
    return axis + w * t + torch.cross(im, t, dim=-1)


def _tolerance(
    x: torch.Tensor,
    *,
    bounds: tuple[float, float] = (0.0, 0.0),
    margin: float = 0.0,
    sigmoid: str = "gaussian",
    value_at_margin: float = 0.1,
) -> torch.Tensor:
    """Vectorized tolerance reward (ported from dm_control-style reward_utils)."""
    return reward_utils.tolerance(x, bounds=bounds, margin=margin, sigmoid=sigmoid, value_at_margin=value_at_margin)


class ManipulatorBase(DirectEnv):
    _cfg: BringBallCfg
    _observation_spec: ObservationSpec
    _action_space: gym.spaces.Box

    def __init__(
        self,
        cfg: BringBallCfg,
        num_envs=1,
        backend: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, num_envs, backend=backend, **kwargs)
        self.model = self.sim.compile_model(_SIM_MODEL_QUERIES)
        self._actuator_ctrl_range = _ACTUATOR_CONTROL_RANGE_QUERY.resolve(self.model, context=type(self).__name__)
        self.sim_data = self.sim.compile_reads(_SIM_DATA_QUERIES)
        self._target_writes = self.sim.compile_writes(
            {
                "target_pos": KinematicBodyPositionWrite(selection=BodySelector(entity=None, names=("target_ball",))),
                "target_rot": KinematicBodyRotationWrite(selection=BodySelector(entity=None, names=("target_ball",))),
            }
        )
        self._ctrl_writes = self.sim.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))})
        object_joints = ("ball_x", "ball_z", "ball_y")
        self._reset_program = self.sim.compile_writes(
            {
                "arm_position": JointPositionWrite(selection=JointSelector(entity=None, names=_ARM_JOINTS)),
                "arm_velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=_ARM_JOINTS)),
                "object_position": JointPositionWrite(selection=JointSelector(entity=None, names=object_joints)),
                "object_velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=object_joints)),
            },
            reset=True,
        )
        self._arm_reset_position = self._reset_program.buffer("arm_position")
        self._arm_reset_velocity = self._reset_program.buffer("arm_velocity")
        self._object_reset_position = self._reset_program.buffer("object_position")
        self._object_reset_velocity = self._reset_program.buffer("object_velocity")
        arm_joint_names = _ARM_JOINT_NAMES_QUERY.resolve(self.model, context=type(self).__name__)
        self._arm_joint_order = tuple(arm_joint_names.index(name) for name in _ARM_JOINTS)
        self._cfg = cfg

        position_limits = _DOF_POSITION_LIMITS_QUERY.resolve(self.model, context=type(self).__name__)
        self._joint_limit_low, self._joint_limit_high = _sanitize_joint_limits(position_limits)

        # Canonical actuator order comes from the scene routing.
        actuator_indices = {name: index for index, name in enumerate(self.model.entity_map.actuator_names)}
        self._grasp_act_i = int(actuator_indices["grasp"])

        self._init_action_space()
        self._init_observation_spec()

        # Episode-scoped action history: full-batch buffers, reset writes the
        # done rows in place.
        self._actions = torch.zeros((self._num_envs, self.num_actuators), dtype=torch.float32)
        self._last_actions = torch.zeros((self._num_envs, self.num_actuators), dtype=torch.float32)
        self._prev_move_dist = torch.zeros(self._num_envs, dtype=torch.float32)

    def _init_action_space(self):
        ctrl_ranges = self._actuator_ctrl_range
        self._action_space = gym.spaces.Box(
            ctrl_ranges[:, 0].cpu().numpy(), ctrl_ranges[:, 1].cpu().numpy(), (self.num_actuators,), dtype=np.float32
        )
        self._act_low = ctrl_ranges[:, 0]
        self._act_high = ctrl_ranges[:, 1]

    def _init_observation_spec(self) -> None:
        # arm_pos(sin,cos)=16 + arm_vel=8 + touch=5 + hand=3 + object=3 + target=3 + rel=3
        self._observation_spec = ObservationSpec(
            {"policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (41,), dtype=np.float32))}
        )

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        # Enforce actuator control limits to avoid out-of-range impulses.
        actions = torch.clamp(actions, self._act_low, self._act_high).to(torch.float32)
        self._last_actions.copy_(self._actions)
        self._actions.copy_(actions)
        ctrl = self._ctrl_writes.buffer("ctrl")
        ctrl.copy_(actions)
        self._ctrl_writes.execute()
        return None

    def _touch_raw(self, rows) -> torch.Tensor:
        # Columns follow the declared sensors order in the cfg.
        return self.sim_data["touch"][rows]

    def _touch_log(self, rows) -> torch.Tensor:
        return torch.log1p(self._touch_raw(rows))

    def _hand_pos(self, rows) -> torch.Tensor:
        return self.sim_data["grasp_pos"][:, 0][rows]

    def _object_pos(self, rows) -> torch.Tensor:
        return self.sim_data["ball_pos"][:, 0][rows]

    def _target_pos(self, rows) -> torch.Tensor:
        return self.sim_data["target_pos"][:, 0][rows]

    def _contact_with_object(self, rows) -> torch.Tensor:
        colliding = self.sim_data["hand_object_colliding"][rows]
        return colliding.any(dim=-1)

    def compute_observation(self, state: ArrayEnvState) -> None:
        inputs = self.sim_data
        qpos = inputs["arm_pos"][:, self._arm_joint_order]
        arm_pos = torch.stack([torch.sin(qpos), torch.cos(qpos)], dim=-1).reshape(-1, 16)
        arm_vel = inputs["arm_vel"][:, self._arm_joint_order]
        touch = self._touch_log(slice(None))

        hand_pos = self._hand_pos(slice(None))
        object_pos = self._object_pos(slice(None))
        target_pos = self._target_pos(slice(None))
        rel = object_pos - target_pos

        obs = torch.cat([arm_pos, arm_vel, touch, hand_pos, object_pos, target_pos, rel], dim=-1)
        assert obs.shape[1] == self._observation_spec.policy.space.shape[0]
        state.obs.policy.copy_(obs)

    def _sample_arm_joint_angles(self, num: int) -> torch.Tensor:
        low = self._joint_limit_low[: len(_ARM_JOINTS)]
        high = self._joint_limit_high[: len(_ARM_JOINTS)]
        return torch.rand(num, len(_ARM_JOINTS), dtype=torch.float32) * (high - low) + low

    def _sample_target_pose(self, num: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self._cfg
        target_x = torch.empty(num, dtype=torch.float32).uniform_(
            float(cfg.target_x_range[0]), float(cfg.target_x_range[1])
        )
        target_z = torch.empty(num, dtype=torch.float32).uniform_(
            float(cfg.target_z_range[0]), float(cfg.target_z_range[1])
        )
        target_angle = torch.empty(num, dtype=torch.float32).uniform_(
            float(cfg.target_angle_range[0]), float(cfg.target_angle_range[1])
        )
        return target_x, target_z, target_angle

    def _set_target_mocap(
        self, env_ids: torch.Tensor, target_x: torch.Tensor, target_z: torch.Tensor, target_angle: torch.Tensor
    ):
        num = env_ids.numel()
        pose = torch.zeros((num, 7), dtype=torch.float32)
        pose[:, 0] = target_x
        pose[:, 1] = float(self._cfg.target_y)
        pose[:, 2] = target_z
        pose[:, 3:7] = _quat_from_y_angle(target_angle)
        self._target_writes.buffer("target_pos")[env_ids, 0] = pose[:, :3]
        self._target_writes.buffer("target_rot")[env_ids, 0] = pose[:, 3:7]
        self._target_writes.execute(env_ids)

    def _set_object_state(
        self,
        dof_pos: torch.Tensor,
        dof_vel: torch.Tensor,
        target_x: torch.Tensor,
        target_z: torch.Tensor,
        target_angle: torch.Tensor,
        grasp_pos: torch.Tensor,
    ):
        cfg = self._cfg
        num = dof_pos.shape[0]

        # Default: uniform in workspace.
        object_x = torch.empty(num, dtype=torch.float32).uniform_(
            float(cfg.object_x_range[0]), float(cfg.object_x_range[1])
        )
        object_z = torch.empty(num, dtype=torch.float32).uniform_(
            float(cfg.object_z_range[0]), float(cfg.object_z_range[1])
        )
        object_angle = torch.empty(num, dtype=torch.float32).uniform_(
            float(cfg.object_angle_range[0]), float(cfg.object_angle_range[1])
        )

        # dm_control-style object init distribution.
        r = torch.rand(num, dtype=torch.float32)
        in_hand = r < float(cfg.p_in_hand)
        in_target = (r >= float(cfg.p_in_hand)) & (r < float(cfg.p_in_hand + cfg.p_in_target))
        uniform = ~(in_hand | in_target)

        # Avoid initializing the object too close to the hand to prevent interpenetration / impulse explosions.
        min_dist = float(getattr(cfg, "min_object_hand_dist", 0.0))
        if min_dist > 0.0 and uniform.any():
            min_dist_sq = min_dist * min_dist
            max_attempts = 50
            pending = uniform.clone()
            for _ in range(max_attempts):
                if not pending.any():
                    break
                dx = object_x - grasp_pos[:, 0]
                dz = object_z - grasp_pos[:, 2]
                too_close = (dx * dx + dz * dz) < min_dist_sq
                pending = pending & too_close
                if not pending.any():
                    break
                n = int(pending.sum())
                object_x[pending] = torch.empty(n, dtype=torch.float32).uniform_(
                    float(cfg.object_x_range[0]), float(cfg.object_x_range[1])
                )
                object_z[pending] = torch.empty(n, dtype=torch.float32).uniform_(
                    float(cfg.object_z_range[0]), float(cfg.object_z_range[1])
                )

        object_x[in_target] = target_x[in_target]
        object_z[in_target] = target_z[in_target]
        object_angle[in_target] = target_angle[in_target]

        object_x[in_hand] = grasp_pos[in_hand, 0]
        object_z[in_hand] = grasp_pos[in_hand, 2]
        object_angle[in_hand] = 0.0

        dof_pos[:] = torch.stack([object_x, object_z, object_angle], dim=-1)

        dof_vel[:] = 0.0
        if uniform.any():
            dof_vel[uniform, 0] = torch.empty(int(uniform.sum()), dtype=torch.float32).uniform_(
                float(cfg.object_x_vel_range[0]), float(cfg.object_x_vel_range[1])
            )

    def initialize_episode(self, env_ids: torch.Tensor) -> None:
        """Episode initialization: direct state construction, no physics stepping."""
        num = env_ids.numel()
        arm_pos = torch.zeros((num, len(_ARM_JOINTS)), dtype=torch.float32)
        arm_vel = torch.zeros_like(arm_pos)
        object_pos = torch.zeros((num, 3), dtype=torch.float32)
        object_vel = torch.zeros((num, 3), dtype=torch.float32)

        # Optionally randomize arm joint angles and symmetrize the hand.
        if getattr(self._cfg, "randomize_arm", True):
            arm_pos[:] = self._sample_arm_joint_angles(num)
        arm_pos[:, _ARM_JOINTS.index("finger")] = arm_pos[:, _ARM_JOINTS.index("thumb")]
        arm_pos[:, _ARM_JOINTS.index("fingertip")] = arm_pos[:, _ARM_JOINTS.index("thumbtip")]

        self._arm_reset_position[env_ids] = arm_pos
        self._arm_reset_velocity[env_ids] = arm_vel
        self._object_reset_position[env_ids] = object_pos
        self._object_reset_velocity[env_ids] = object_vel
        self._reset_program.execute(env_ids)
        self.sim_data.execute(env_ids)

        target_x, target_z, target_angle = self._sample_target_pose(num)
        grasp_pos = self.sim_data["grasp_pos"][:, 0][env_ids].clone()
        self._set_object_state(object_pos, object_vel, target_x, target_z, target_angle, grasp_pos)
        self._object_reset_position[env_ids] = object_pos
        self._object_reset_velocity[env_ids] = object_vel
        self._reset_program.execute(env_ids)
        self.sim_data.execute(env_ids)

        # The mocap target is written after the last row reset (a reset restores
        # the default mocap pose).
        self._set_target_mocap(env_ids, target_x, target_z, target_angle)
        self.sim_data.execute(env_ids)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.initialize_episode(env_ids)

        # Write episode-scoped state for the reset rows
        self._actions[env_ids] = 0.0
        self._last_actions[env_ids] = 0.0
        self._prev_move_dist[env_ids] = 0.0


@registry.env("dm-manipulator-bring-ball")
class BringBall(ManipulatorBase):
    _cfg: BringBallCfg

    def _compute_hand_direction(self, rows) -> torch.Tensor:
        """Calculates the Z-axis vector of the hand (grasp site)."""
        grasp_quat = self.sim_data["grasp_quat"][:, 0][rows]
        return _quat_to_z_axis(grasp_quat)

    def _get_tip_positions(self, rows) -> tuple[torch.Tensor, torch.Tensor]:
        fingertip_pos = self.sim_data["fingertip_pos"][:, 0][rows]
        thumbtip_pos = self.sim_data["thumbtip_pos"][:, 0][rows]
        return fingertip_pos, thumbtip_pos

    def _compute_aim_direction(self, object_pos: torch.Tensor, grasp_pos: torch.Tensor) -> torch.Tensor:
        vec_to_aim = object_pos - grasp_pos
        dist_to_aim = torch.norm(vec_to_aim, dim=-1, keepdim=True)
        return vec_to_aim / (dist_to_aim + 1e-6)

    def _strict_grasp_condition(self, rows, object_pos: torch.Tensor) -> torch.Tensor:
        cfg = self._cfg
        height_ok = object_pos[:, 2] > float(cfg.lift_height_threshold)
        all_touch = self._touch_raw(rows)

        touch_threshold = float(cfg.touch_threshold)

        touch_ok = (
            (all_touch[..., 0] > touch_threshold)
            | (all_touch[..., 3] > touch_threshold)
            | (all_touch[..., 4] > touch_threshold)
        )

        object_contact_ok = self._contact_with_object(rows)
        return height_ok & touch_ok & object_contact_ok

    def compute_transition(self, state: ArrayEnvState) -> None:
        self.sim_data.execute()
        cfg = self._cfg

        # 1. Positions
        object_pos = self._object_pos(slice(None))
        target_pos = self._target_pos(slice(None))
        grasp_pos = self._hand_pos(slice(None))

        # 2. Terminate on non-finite simulator quantities
        inputs = self.sim_data
        terminated = (
            inputs["arm_pos"].isnan().any(dim=-1)
            | inputs["arm_vel"].isnan().any(dim=-1)
            | inputs["touch"].isnan().any(dim=-1)
            | grasp_pos.isnan().any(dim=-1)
            | object_pos.isnan().any(dim=-1)
            | target_pos.isnan().any(dim=-1)
        )

        # 3. Kinematics
        fingertip_pos, thumbtip_pos = self._get_tip_positions(slice(None))
        dist_finger = torch.norm(fingertip_pos - object_pos, dim=-1)
        dist_thumb = torch.norm(thumbtip_pos - object_pos, dim=-1)
        avg_tip_dist = (dist_finger + dist_thumb) / 2.0
        move_dist = torch.norm(object_pos - target_pos, dim=-1)

        # 4. Dynamics
        arm_vel = self.sim_data["arm_vel"][:, :4]
        arm_speed = torch.norm(arm_vel, dim=-1)
        arm_speed_step = arm_speed * float(cfg.ctrl_dt)

        # 5. Logic Checks
        is_grasped = self._strict_grasp_condition(slice(None), object_pos)
        contact_with_obj = self._contact_with_object(slice(None))
        hover_threshold = float(cfg.hover_close_threshold)
        is_close_to_ball = (avg_tip_dist < hover_threshold).to(torch.float32)
        grasp_mask = is_grasped.to(torch.float32)
        post_grasp_scale = 1.0 - grasp_mask * float(cfg.post_grasp_discount)

        # --- Rewards ---

        # R1: Reach
        r_reach = _tolerance(avg_tip_dist, bounds=(0.0, 0.02), margin=0.25, sigmoid="linear")
        r_reach = r_reach * post_grasp_scale

        # R2: Orient
        hand_dir = self._compute_hand_direction(slice(None))
        unit_vec_to_aim = self._compute_aim_direction(object_pos, grasp_pos)
        pointing_dot = torch.sum(hand_dir * unit_vec_to_aim, dim=-1)

        # Dynamic tolerance
        dist_from_base = torch.norm(object_pos[:, :2], dim=-1)
        orient_bound_lower = 0.95 * (dist_from_base / 0.5).clamp(0.0, 1.0)

        r_orient_raw = 1.0 - orient_bound_lower + pointing_dot
        r_orient = r_orient_raw.clamp(0.0, 1.0)
        r_orient = r_orient * post_grasp_scale

        # R3: Pause
        r_pause = _tolerance(arm_speed_step, bounds=(0.0, 0.05), margin=0.3, sigmoid="linear") * is_close_to_ball
        r_pause = r_pause * post_grasp_scale

        # R4: Close
        grasp_action = self._actions[:, self._grasp_act_i]
        r_close_intent = _tolerance(grasp_action, bounds=(0.8, 1.0), margin=1.0, sigmoid="linear", value_at_margin=0.01)

        r_approach_grasp = r_close_intent * is_close_to_ball * r_orient * r_pause * contact_with_obj.to(torch.float32)
        r_sustain_grasp = r_close_intent * grasp_mask
        r_close = r_approach_grasp * (1.0 - grasp_mask) + r_sustain_grasp

        # R5: Lift & Transport
        lift_h = float(cfg.lift_height_threshold)
        ball_z = object_pos[:, 2]
        r_lift_height = (
            _tolerance(ball_z, bounds=(lift_h, lift_h + 0.15), margin=0.02, sigmoid="linear", value_at_margin=0.01)
            * grasp_mask
        )
        r_transport = _tolerance(move_dist, bounds=(0.0, 0.01), margin=0.3, sigmoid="linear") * grasp_mask
        r_precision = (
            _tolerance(
                move_dist,
                bounds=(0.0, 0.0),
                margin=float(cfg.precision_margin),
                sigmoid="gaussian",
                value_at_margin=float(cfg.precision_value_at_margin),
            )
            * grasp_mask
        )
        lift_height_weight = float(cfg.lift_height_weight)
        transport_weight = float(cfg.transport_weight)
        lift_norm = max(lift_height_weight + transport_weight, 1e-6)
        r_lift = (lift_height_weight * r_lift_height + transport_weight * r_transport) / lift_norm

        first_step = state.episode_steps == 0
        prev_move_dist = torch.where(first_step, move_dist, self._prev_move_dist)
        progress_clip = float(cfg.transport_progress_clip)
        progress = (prev_move_dist - move_dist) / max(progress_clip, 1e-6)
        progress = progress.clamp(-1.0, 1.0)
        r_progress = progress * float(cfg.transport_progress_scale) * grasp_mask
        self._prev_move_dist[:] = move_dist

        # --- Penalties ---
        all_touch = self._touch_raw(slice(None))
        side_touch_sum = all_touch[..., 1] + all_touch[..., 2]
        penalty_side = -float(cfg.side_penalty_scale) * torch.tanh(side_touch_sum * float(cfg.side_penalty_tanh_scale))

        hover_phase = (is_close_to_ball > 0.5) & (~contact_with_obj)
        penalty_hover = -float(cfg.hover_penalty_scale) * hover_phase.to(torch.float32)

        # --- Total ---
        reach_w = float(cfg.reach_weight)
        orient_w = float(cfg.orient_weight)
        pause_w = float(cfg.pause_weight)
        close_w = float(cfg.close_weight)
        lift_w = float(cfg.lift_reward_weight)
        precision_w = float(cfg.precision_weight)
        weight_sum = max(reach_w + orient_w + pause_w + close_w + lift_w + precision_w, 1e-6)
        reward = (
            (
                reach_w * r_reach
                + orient_w * r_orient
                + pause_w * r_pause
                + close_w * r_close
                + lift_w * r_lift
                + precision_w * r_precision
            )
            / weight_sum
            + penalty_side
            + penalty_hover
            + r_progress
        )

        reward = torch.where(terminated, torch.zeros_like(reward), reward)

        state.reward_terms.update(
            {
                "reach": r_reach,
                "orient": r_orient,
                "close": r_close,
                "lift": r_lift,
                "transport": r_transport,
                "precision": r_precision,
                "progress": r_progress,
                "total": reward,
            }
        )

        state.metrics.update(
            {
                "pointing_dot": pointing_dot,
                "is_grasped": is_grasped.to(torch.float32),
                "avg_tip_dist": avg_tip_dist,
                "move_dist": move_dist,
                "transport_reward": r_transport,
                "precision_reward": r_precision,
                "progress_reward": r_progress,
            }
        )

        state.reward[:] = reward
        state.terminated[:] = terminated
        return None
