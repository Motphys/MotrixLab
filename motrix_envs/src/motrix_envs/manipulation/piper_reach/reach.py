# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import math

import gymnasium as gym
import numpy as np
import torch
from motrix_robots.piper import ARM_JOINTS

from motrix_env_core import registry
from motrix_env_core.array.env import ArrayEnvState
from motrix_env_core.direct.env import DirectEnv
from motrix_env_core.math.interpolation import distance_action_scale
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim.backend import RecordConfig
from motrix_env_core.sim.model import LinkMassQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector
from motrix_envs.manipulation.piper_reach.cfg import PiperReachCfg

_JOINTS = (*ARM_JOINTS, "joint7", "joint8")


@registry.env("piper-reach")
class PiperReach(DirectEnv[PiperReachCfg]):
    """Six-joint Piper reaching with residual position commands."""

    def __init__(
        self,
        cfg: PiperReachCfg,
        num_envs: int = 1,
        backend: str | None = None,
        *,
        headless: bool = False,
        record: RecordConfig | None = None,
    ) -> None:
        super().__init__(cfg, num_envs, backend, headless=headless, record=record)
        arm = JointSelector(names=ARM_JOINTS)
        limits = arm.default_position_limits
        joints = JointSelector(names=_JOINTS)
        dynamics_links = LinkSelector(names=tuple(f"link{i}" for i in range(1, 9)))
        damping_query = joints.default_damping
        friction_query = joints.default_friction_loss
        mass_query = LinkMassQuery(selection=dynamics_links)
        model = self.sim.compile_model((limits, damping_query, friction_query, mass_query))
        self._joint_low, self._joint_high = limits.resolve(model, context="PiperReach").T
        self._reads = self.sim.compile_reads(
            {
                "qpos": arm.position,
                "qvel": arm.velocity,
                "tool": SiteSelector(names=("ee_site",)).position,
                "target": SiteSelector(entity=None, names=("target",)).position,
            }
        )
        self._qpos = self._reads["qpos"]
        self._qvel = self._reads["qvel"]
        self._tool = self._reads["tool"][:, 0]
        self._target = self._reads["target"][:, 0]
        self._ctrl_writes = self.sim.compile_writes(
            {"ctrl": ActuatorSelector(names=_JOINTS).write.ctrl}, forward_kinematics=False
        )
        self._controls = self._ctrl_writes.buffer("ctrl")
        self._controls[:, 6] = 0.02
        self._controls[:, 7] = -0.02
        self._reset_writes = self.sim.compile_writes({"position": joints.write.position}, reset=True)
        self._reset_position = self._reset_writes.buffer("position")
        self._target_writes = self.sim.compile_writes(
            {
                "position": BodySelector(entity=None, names="target").write.kinematic_position,
            }
        )
        self._target_position = self._target_writes.buffer("position")

        self._nominal_damping = damping_query.resolve(model, context="PiperReach")
        self._nominal_friction = friction_query.resolve(model, context="PiperReach")
        self._nominal_mass = mass_query.resolve(model, context="PiperReach")
        self._dynamics_writes = self.sim.compile_writes(
            {
                "damping": joints.write.damping,
                "friction": joints.write.friction_loss,
                "mass": dynamics_links.write.mass,
            }
        )
        self._damping = self._dynamics_writes.buffer("damping")
        self._friction = self._dynamics_writes.buffer("friction")
        self._mass = self._dynamics_writes.buffer("mass")

        self._rng = torch.Generator(device=self.device)
        if cfg.seed is None:
            self._rng.seed()
        else:
            self._rng.manual_seed(cfg.seed)
        self._rows = torch.arange(num_envs, device=self.device)
        self._curriculum_resets = 0
        self._action_delay_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        delay_min_steps = math.ceil(float(cfg.action_delay_min_ms) / 1000.0 / float(cfg.ctrl_dt))
        delay_max_steps = math.floor(float(cfg.action_delay_max_ms) / 1000.0 / float(cfg.ctrl_dt))
        if delay_min_steps < 0 or delay_max_steps < delay_min_steps:
            raise ValueError("PiperReach action delay range must satisfy 0 <= min <= max")
        self._delay_min_steps = delay_min_steps
        self._delay_max_steps = delay_max_steps
        self._action_buffers = torch.zeros((num_envs, delay_max_steps + 1, 6), dtype=torch.float32, device=self.device)
        self._previous_action = torch.zeros((num_envs, 6), dtype=torch.float32, device=self.device)
        self._action_delta = torch.zeros_like(self._previous_action)
        self._action_scale = torch.ones(num_envs, dtype=torch.float32, device=self.device)
        self._tool_observation_offset = torch.zeros((num_envs, 3), dtype=torch.float32, device=self.device)
        self._target_lower = torch.tensor(
            (self._cfg.target_x_range[0], self._cfg.target_y_range[0], self._cfg.target_z_range[0]),
            dtype=torch.float32,
            device=self.device,
        )
        self._target_upper = torch.tensor(
            (self._cfg.target_x_range[1], self._cfg.target_y_range[1], self._cfg.target_z_range[1]),
            dtype=torch.float32,
            device=self.device,
        )
        self._table_target_min_z = float(self._cfg.table_top_z) + 0.02
        self._success_hold_steps = int(self._cfg.success_hold_steps)
        self._previous_distance = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self._success_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        nominal = torch.tensor((0.0, 1.0, -1.2, 0.0, 0.0, 0.0), dtype=torch.float32, device=self.device)
        half_range = torch.tensor((0.45, 0.55, 0.55, 0.45, 0.35, 0.55), dtype=torch.float32, device=self.device)
        self._reset_low = torch.maximum(self._joint_low + 0.08, nominal - half_range)
        self._reset_high = torch.minimum(self._joint_high - 0.08, nominal + half_range)
        self._action_space = gym.spaces.Box(-1.0, 1.0, (6,), dtype=np.float32)
        self._observation_spec = ObservationSpec(
            {
                "policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (33,), dtype=np.float32)),
            }
        )

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    def _table_violation(self, ee: torch.Tensor) -> torch.Tensor:
        table_min_x = self._cfg.table_x_range[0] + self._cfg.table_safety_margin
        table_max_x = self._cfg.table_x_range[1] - self._cfg.table_safety_margin
        table_min_y = self._cfg.table_y_range[0] + self._cfg.table_safety_margin
        table_max_y = self._cfg.table_y_range[1] - self._cfg.table_safety_margin
        return (
            (ee[:, 2] < float(self._cfg.table_top_z) - 0.005)
            | (ee[:, 0] < table_min_x)
            | (ee[:, 0] > table_max_x)
            | (ee[:, 1] < table_min_y)
            | (ee[:, 1] > table_max_y)
        )

    def _clip_targets(self, targets: torch.Tensor) -> torch.Tensor:
        targets = torch.maximum(torch.minimum(targets, self._target_upper), self._target_lower)
        targets[:, 2] = targets[:, 2].clamp_min(self._table_target_min_z)
        return targets

    def _policy_observation(self) -> torch.Tensor:
        qpos, qvel = self._qpos, self._qvel
        ee, target = self._tool + self._tool_observation_offset, self._target
        delta = target - ee
        return torch.cat(
            [
                torch.sin(qpos),
                torch.cos(qpos),
                qvel / float(self._cfg.joint_velocity_scale),
                ee,
                target,
                delta,
                self._previous_action,
            ],
            dim=-1,
        )

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        raw_actions = actions.clamp(-1.0, 1.0)
        if self._cfg.domain_randomization:
            noise = torch.rand((), generator=self._rng, device=self.device) * (
                float(self._cfg.action_noise_max) - float(self._cfg.action_noise_min)
            ) + float(self._cfg.action_noise_min)
            raw_actions = (
                raw_actions + torch.randn(raw_actions.shape, generator=self._rng, device=self.device) * noise
            ).clamp(-1.0, 1.0)
            self._action_buffers[:, 1:] = self._action_buffers[:, :-1]
            self._action_buffers[:, 0] = raw_actions
            raw_actions = self._action_buffers[self._rows, self._action_delay_steps]
        previous = self._previous_action
        smoothing = float(self._cfg.action_smoothing)
        executed = previous + smoothing * (raw_actions - previous)
        qpos, ee, target = self._qpos, self._tool, self._target
        distance = torch.linalg.vector_norm(target - ee, dim=-1)
        action_scale = distance_action_scale(
            distance,
            stop_tolerance_m=float(self._cfg.stop_action_tolerance_m),
            slowdown_radius_m=float(self._cfg.slowdown_radius_m),
            exponent=float(self._cfg.slowdown_exponent),
        )
        executed = executed * action_scale.unsqueeze(-1)
        targets = torch.maximum(
            torch.minimum(qpos + float(self._cfg.action_scale) * executed, self._joint_high),
            self._joint_low,
        )
        self._controls[:, :6] = targets
        self._ctrl_writes.execute()
        self._action_delta[:] = executed - previous
        self._previous_action[:] = executed
        self._action_scale[:] = action_scale

    def compute_transition(self, state: ArrayEnvState) -> None:
        self._reads.execute()
        previous_action = self._previous_action
        ee, target = self._tool, self._target
        distance = torch.linalg.vector_norm(target - ee, dim=-1)
        qvel = self._qvel
        speed = torch.linalg.vector_norm(qvel, dim=-1)
        reached = distance < float(self._cfg.target_tolerance)
        hold = reached & (speed < float(self._cfg.hold_speed_threshold))
        success_steps = torch.where(
            hold,
            (self._success_steps + 1).clamp_max(self._success_hold_steps),
            torch.zeros_like(self._success_steps),
        )
        success = success_steps >= self._success_hold_steps
        table_violation = self._table_violation(ee)
        progress = self._previous_distance - distance
        self._previous_distance[:] = distance
        proximity = torch.exp(-distance / float(self._cfg.fine_distance_reward_scale))
        reward = torch.exp(-distance / float(self._cfg.distance_reward_scale))
        reward += float(self._cfg.fine_distance_reward_weight) * proximity
        reward += float(self._cfg.progress_reward_weight) * progress.clamp(-0.02, 0.02)
        reward += float(self._cfg.reach_reward) * reached.float()
        reward += float(self._cfg.hold_reward) * hold.float()
        reward += float(self._cfg.success_bonus) * success.float()
        unstable_near = reached & ~hold
        reward -= float(self._cfg.unstable_near_target_penalty) * unstable_near.float()
        reward -= float(self._cfg.table_violation_penalty) * table_violation.float()
        action_energy = torch.sum(previous_action**2, dim=-1)
        action_weight = float(self._cfg.action_penalty) + float(self._cfg.near_target_action_penalty) * proximity
        reward -= action_weight * action_energy
        reward -= float(self._cfg.action_rate_penalty) * torch.sum(self._action_delta**2, dim=-1)
        velocity_weight = float(self._cfg.velocity_penalty) + float(self._cfg.near_target_velocity_penalty) * proximity
        reward -= velocity_weight * torch.sum(qvel**2, dim=-1)
        invalid = (
            torch.isnan(self._qpos).any(dim=-1)
            | torch.isnan(qvel).any(dim=-1)
            | torch.isnan(ee).any(dim=-1)
            | torch.isnan(target).any(dim=-1)
            | torch.isnan(previous_action).any(dim=-1)
            | ~torch.isfinite(reward)
        )
        # Continue rewarding holds during training. Play mode resamples on success.
        terminated = invalid | table_violation | (success & bool(self._cfg.resample_on_success))
        reward = torch.where(invalid, torch.zeros_like(reward), reward)
        self._success_steps[:] = success_steps
        state.reward.copy_(reward)
        state.terminated.copy_(terminated)
        state.metrics.update(
            distance=distance,
            progress=progress,
            reached=reached,
            hold=hold,
            success=success,
            table_violation=table_violation,
            action_scale=self._action_scale,
        )

    def compute_observation(self, state: ArrayEnvState) -> None:
        state.obs.policy.copy_(self._policy_observation())

    def _reset_pose_valid(self, ee: torch.Tensor) -> torch.Tensor:
        margin = 0.05
        return (
            ~self._table_violation(ee)
            & (ee[:, 0] >= self._cfg.target_x_range[0] - margin)
            & (ee[:, 0] <= self._cfg.target_x_range[1] + margin)
            & (ee[:, 1] >= self._cfg.target_y_range[0] - margin)
            & (ee[:, 1] <= self._cfg.target_y_range[1] + margin)
            & (ee[:, 2] <= self._cfg.target_z_range[1] + margin)
        )

    def _sample_targets(self, ee: torch.Tensor) -> torch.Tensor:
        count = ee.shape[0]
        targets = torch.zeros((count, 3), dtype=torch.float32, device=self.device)
        accepted = torch.zeros(count, dtype=torch.bool, device=self.device)
        base = torch.tensor((0.0, 0.0, self._cfg.table_top_z), dtype=torch.float32, device=self.device)
        curriculum = min(1.0, self._curriculum_resets / max(1, int(self._cfg.curriculum_reset_count)))
        near_fraction = (
            float(self._cfg.curriculum_start_fraction)
            + (float(self._cfg.near_target_fraction) - float(self._cfg.curriculum_start_fraction)) * curriculum
        )
        full_move_max = (
            float(self._cfg.near_target_move_distance_max)
            + (float(self._cfg.target_move_distance_max) - float(self._cfg.near_target_move_distance_max)) * curriculum
        )
        sample_near = torch.rand(count, generator=self._rng, device=self.device) < near_fraction
        for attempt in range(256):
            indices = torch.nonzero(~accepted, as_tuple=True)[0]
            if not indices.numel():
                break
            # Some reset poses require searching beyond the local curriculum radius.
            if attempt == 128:
                sample_near[indices] = False
            candidates = torch.stack(
                [
                    torch.rand(indices.numel(), generator=self._rng, device=self.device) * (high - low) + low
                    for low, high in (self._cfg.target_x_range, self._cfg.target_y_range, self._cfg.target_z_range)
                ],
                dim=-1,
            )
            base_distance = torch.linalg.vector_norm(candidates - base, dim=-1)
            move_distance = torch.linalg.vector_norm(candidates - ee[indices], dim=-1)
            move_distance_max = torch.where(
                sample_near[indices],
                float(self._cfg.near_target_move_distance_max),
                full_move_max,
            )
            valid = (
                (base_distance >= float(self._cfg.target_base_radius_min))
                & (base_distance <= float(self._cfg.target_base_radius_max))
                & (move_distance >= float(self._cfg.target_move_distance_min))
                & (move_distance <= move_distance_max)
            )
            targets[indices] = candidates
            accepted[indices[valid]] = True
        if not torch.all(accepted):
            raise RuntimeError("failed to sample reachable Piper targets")
        return targets

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        if not env_ids.numel():
            return
        self._curriculum_resets += 1
        rows = env_ids
        count = env_ids.numel()
        qpos = torch.zeros((count, 8), dtype=torch.float32, device=self.device)
        qpos[:, 6] = 0.02
        qpos[:, 7] = -0.02
        pending = torch.ones(count, dtype=torch.bool, device=self.device)
        for _ in range(64):
            indices = torch.nonzero(pending, as_tuple=True)[0]
            if not indices.numel():
                break
            qpos[indices, :6] = (
                torch.rand((indices.numel(), 6), generator=self._rng, device=self.device)
                * (self._reset_high - self._reset_low)
                + self._reset_low
            )
            selected = env_ids[indices]
            self._reset_position[rows[indices]] = qpos[indices]
            self._reset_writes.execute(selected)
            self._reads.execute(selected)
            ee = self._tool[rows]
            pending = ~self._reset_pose_valid(ee)
        if torch.any(pending):
            raise RuntimeError("failed to sample safe Piper reset poses")
        targets = self._sample_targets(ee)
        if self._cfg.domain_randomization:
            sigma = torch.rand((count, 1), generator=self._rng, device=self.device) * (
                float(self._cfg.target_noise_max_m) - float(self._cfg.target_noise_min_m)
            ) + float(self._cfg.target_noise_min_m)
            targets = targets + torch.randn(targets.shape, generator=self._rng, device=self.device) * sigma
            targets = self._clip_targets(targets)
            # Keep noisy targets within reachability bounds.
            base_point = torch.tensor((0.0, 0.0, self._cfg.table_top_z), dtype=torch.float32, device=self.device)
            for center, lower, upper in (
                (base_point, float(self._cfg.target_base_radius_min), float(self._cfg.target_base_radius_max)),
                (ee, float(self._cfg.target_move_distance_min), float(self._cfg.target_move_distance_max)),
            ):
                delta = targets - center
                distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
                safe_distance = distance.clamp(lower + 1e-5, upper - 1e-5)
                targets = center + torch.where(
                    distance > 1e-8, delta * (safe_distance / distance.clamp_min(1e-8)), delta
                )
            targets = self._clip_targets(targets)
            self._action_delay_steps[rows] = torch.randint(
                self._delay_min_steps,
                self._delay_max_steps + 1,
                (count,),
                generator=self._rng,
                device=self.device,
            )
            self._tool_observation_offset[rows] = torch.randn(
                (count, 3), generator=self._rng, device=self.device
            ) * float(self._cfg.handeye_translation_noise_m)
            damping_scale = (
                1.0
                - float(self._cfg.joint_damping_randomization)
                + torch.rand((count, self._nominal_damping.shape[-1]), generator=self._rng, device=self.device)
                * (2.0 * float(self._cfg.joint_damping_randomization))
            )
            friction_scale = (
                1.0
                - float(self._cfg.joint_friction_randomization)
                + torch.rand((count, self._nominal_friction.shape[-1]), generator=self._rng, device=self.device)
                * (2.0 * float(self._cfg.joint_friction_randomization))
            )
            mass_scale = (
                1.0
                - float(self._cfg.mass_randomization)
                + torch.rand((count, self._nominal_mass.shape[-1]), generator=self._rng, device=self.device)
                * (2.0 * float(self._cfg.mass_randomization))
            )
            self._damping[rows] = self._nominal_damping * damping_scale
            self._friction[rows] = self._nominal_friction * friction_scale
            self._mass[rows] = self._nominal_mass * mass_scale
        else:
            self._action_delay_steps[rows] = 0
            self._tool_observation_offset[rows] = 0.0
        self._action_buffers[rows] = 0
        if self._cfg.domain_randomization:
            self._dynamics_writes.execute(env_ids)
        self._target_position[rows] = targets
        self._target_writes.execute(env_ids)
        self._reads.execute(env_ids)
        self._previous_action[rows] = 0
        self._action_delta[rows] = 0
        self._action_scale[rows] = 1
        self._previous_distance[rows] = torch.linalg.vector_norm(targets - ee, dim=-1)
        self._success_steps[rows] = 0
