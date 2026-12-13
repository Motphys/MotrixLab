# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Whole-batch velocity commands and gait clocks for quadruped ManagerEnv tasks."""

import math
from dataclasses import dataclass

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.commands import CommandCfg as BaseCommandCfg
from motrix_env_core.manager.commands import CommandTerm as BaseCommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.sim.read import SimDataQuery


@dataclass(frozen=True, slots=True)
class FootState:
    """Walk-owned snapshots and history, updated before rewards and advanced afterward."""

    feet_pos: torch.Tensor
    feet_world_pos: torch.Tensor
    last_feet_pos: torch.Tensor
    last_feet_world_pos: torch.Tensor
    feet_contact: torch.Tensor
    last_feet_contact: torch.Tensor
    last_joint_vel: torch.Tensor
    anchor_pos: torch.Tensor
    anchor_valid: torch.Tensor
    fresh: torch.Tensor
    contact_force_threshold: float
    standing_threshold: float

    def update(self, sim: dict[str, torch.Tensor], command: torch.Tensor) -> None:
        positions = torch.stack(tuple(sim[f"position_{i}"] for i in range(4)), dim=1)
        self.feet_pos.copy_(positions)
        self.feet_world_pos.copy_(sim["world_positions"])
        component = 1 if self.contact_force_threshold > 0.0 else 0
        contacts = torch.stack(tuple(sim[f"contact_{i}"][:, component] for i in range(4)), dim=1)
        self.feet_contact.copy_(contacts > self.contact_force_threshold)
        self.last_feet_pos.copy_(torch.where(self.fresh[:, None, None], self.feet_pos, self.last_feet_pos))
        self.last_feet_world_pos.copy_(
            torch.where(self.fresh[:, None, None], self.feet_world_pos, self.last_feet_world_pos)
        )
        self.last_joint_vel.copy_(torch.where(self.fresh[:, None], sim["joint_velocity"], self.last_joint_vel))
        self.last_feet_contact.copy_(
            torch.where(self.fresh[:, None], torch.zeros_like(self.feet_contact), self.last_feet_contact)
        )
        standing = torch.linalg.vector_norm(command, dim=1) < self.standing_threshold
        # Release anchors on motion or lift-off. Latch only confirmed stance.
        self.anchor_valid.logical_and_(standing[:, None] & self.feet_contact)
        latch = self.feet_contact & self.last_feet_contact & standing[:, None] & ~self.anchor_valid
        self.anchor_pos.copy_(torch.where(latch[:, :, None], self.feet_world_pos[:, :, :2], self.anchor_pos))
        self.anchor_valid.logical_or_(latch)
        self.fresh.fill_(False)

    def advance(self, sim: dict[str, torch.Tensor]) -> None:
        self.last_feet_pos.copy_(self.feet_pos)
        self.last_feet_world_pos.copy_(self.feet_world_pos)
        self.last_feet_contact.copy_(self.feet_contact)
        self.last_joint_vel.copy_(sim["joint_velocity"])

    def reset(self, env_ids: torch.Tensor) -> None:
        self.fresh[env_ids] = True
        self.anchor_valid[env_ids] = False
        self.last_feet_contact[env_ids] = False

    def bootstrap(self, sim: dict[str, torch.Tensor]) -> None:
        """Seed reset rows from refreshed reads before their first physics step."""
        positions = torch.stack(tuple(sim[f"position_{i}"] for i in range(4)), dim=1)
        self.last_feet_pos.copy_(torch.where(self.fresh[:, None, None], positions, self.last_feet_pos))
        self.last_feet_world_pos.copy_(
            torch.where(self.fresh[:, None, None], sim["world_positions"], self.last_feet_world_pos)
        )
        self.last_joint_vel.copy_(torch.where(self.fresh[:, None], sim["joint_velocity"], self.last_joint_vel))
        self.fresh.fill_(False)


@configclass
class VelocityCommandCfg:
    lower: tuple[float, float, float] = (0.5, 0.0, 0.0)
    upper: tuple[float, float, float] = (0.5, 0.0, 0.0)
    standing_probability: float = 0.0
    hard_case_probability: float = 0.0
    hard_cases: tuple[tuple[float, float, float], ...] = ()
    # Optional linear curriculum for hard-case command sampling. Each point
    # is (training_iteration, probability); values outside the range hold
    # the nearest endpoint.
    hard_case_curriculum: tuple[tuple[int, float], ...] = ()
    hard_case_curriculum_steps_per_iteration: int = 24
    standing_threshold: float = 0.05
    # A standing episode stays standing across command resampling.
    standing_episode: bool = False
    resampling_seconds_range: tuple[float, float] | None = None

    def validate(self) -> None:
        for name, probability in (
            ("standing_probability", self.standing_probability),
            ("hard_case_probability", self.hard_case_probability),
        ):
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be finite and inside [0, 1], got {probability}")
        if self.hard_case_probability > 0.0 and not self.hard_cases:
            raise ValueError("hard_case_probability requires at least one hard case")
        for hard_case in self.hard_cases:
            if len(hard_case) != 3 or not all(math.isfinite(component) for component in hard_case):
                raise ValueError(f"hard case must contain three finite values, got {hard_case}")
        if self.hard_case_curriculum_steps_per_iteration <= 0:
            raise ValueError("hard_case_curriculum_steps_per_iteration must be positive")
        previous_iteration = -1
        for point in self.hard_case_curriculum:
            if len(point) != 2:
                raise ValueError(f"hard-case curriculum point must be (iteration, probability), got {point}")
            iteration, probability = point
            if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
                raise ValueError(f"hard-case curriculum iteration must be a non-negative integer, got {iteration}")
            if iteration <= previous_iteration:
                raise ValueError("hard-case curriculum iterations must be strictly increasing")
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError(f"hard-case curriculum probability must be inside [0, 1], got {probability}")
            previous_iteration = iteration
        if self.hard_case_curriculum and not self.hard_cases:
            raise ValueError("hard_case_curriculum requires at least one hard case")
        if self.resampling_seconds_range is not None:
            low, high = self.resampling_seconds_range
            if not math.isfinite(low) or not math.isfinite(high) or low <= 0.0 or low > high:
                raise ValueError(
                    "resampling_seconds_range must be a finite positive ordered range, "
                    f"got {self.resampling_seconds_range}"
                )


@dataclass(frozen=True, slots=True)
class QuadrupedWalkCommand(BaseCommandTerm):
    """Own command state without retaining configuration or simulator handles.

    ``mark_control_step`` arms ``pending`` in a step event before physics.
    ``update`` runs before rewards and consumes that gate; initialization-only
    updates never advance commands or phase, including repeated initialization.
    ``advance`` clears the gate, so observation publication (including final
    observations) cannot move commands or phase after rewards.
    Reset rows publish *all-zero* foot phases until their next evaluate update.
    Standing freezes the hidden ``phase`` but publishes trot offsets at zero.

    Per-row state uses shape ``(N,)`` except ``command`` (N, 3) and
    ``feet_phase`` (N, 4). Curriculum time and lifecycle gates are 0-d tensors;
    neither episode nor simulator-only reset rewinds the global control clock.
    """

    feet: FootState
    lower: torch.Tensor
    upper: torch.Tensor
    hard_cases: torch.Tensor
    curriculum_iterations: torch.Tensor
    curriculum_probabilities: torch.Tensor
    curriculum_steps_per_iteration: int
    standing_probability: float
    standing_threshold: float
    standing_episode_enabled: bool
    resampling_enabled: bool
    resampling_low: float
    resampling_high: float
    gait_schedule_enabled: bool
    base_frequency: float
    base_swing_fraction: float
    speed_low: float
    speed_high: float
    frequency_low: float
    frequency_high: float
    swing_fraction_low: float
    swing_fraction_high: float
    smoothing_time: float
    lateral_weight: float
    yaw_weight: float
    foot_offsets: torch.Tensor

    remaining: torch.Tensor
    standing_episode: torch.Tensor
    phase: torch.Tensor
    feet_phase: torch.Tensor
    gait_schedule_alpha: torch.Tensor
    gait_frequency: torch.Tensor
    swing_fraction: torch.Tensor
    control_steps: torch.Tensor
    hard_case_probability: torch.Tensor
    pending: torch.Tensor

    def _sample(self, ctx: ManagerContext, standing_episode: torch.Tensor) -> torch.Tensor:
        count = standing_episode.numel()
        u = ctx.rand.uniform((count, 3), dtype=self.command.dtype, device=self.command.device)
        values = self.lower + (self.upper - self.lower) * u
        if self.hard_cases.shape[0]:
            hard = ctx.rand.uniform((count,), device=values.device) < self.hard_case_probability
            choices = (ctx.rand.uniform((count,), device=values.device) * self.hard_cases.shape[0]).to(torch.int64)
            values = torch.where(hard[:, None], self.hard_cases[choices], values)
        # Standing is applied last: hard cases must not overwrite a standing draw.
        if self.standing_episode_enabled:
            standing = standing_episode
        else:
            standing = ctx.rand.uniform((count,), device=values.device) < self.standing_probability
        return torch.where(standing[:, None], torch.zeros_like(values), values)

    def _sample_remaining(self, ctx: ManagerContext, count: int) -> torch.Tensor:
        if not self.resampling_enabled:
            return torch.full((count,), torch.inf, dtype=self.command.dtype, device=self.command.device)
        u = ctx.rand.uniform((count,), dtype=self.command.dtype, device=self.command.device)
        return self.resampling_low + (self.resampling_high - self.resampling_low) * u

    def _update_curriculum(self) -> None:
        if self.curriculum_iterations.numel():
            iteration = torch.div(self.control_steps, self.curriculum_steps_per_iteration, rounding_mode="floor")
            probability = self.curriculum_probabilities[0]
            # A fixed number of curriculum segments, never an environment loop.
            for index in range(self.curriculum_iterations.numel() - 1):
                left = self.curriculum_iterations[index]
                right = self.curriculum_iterations[index + 1]
                fraction = ((iteration - left) / (right - left)).clamp(0.0, 1.0)
                value = self.curriculum_probabilities[index] + fraction * (
                    self.curriculum_probabilities[index + 1] - self.curriculum_probabilities[index]
                )
                probability = torch.where(iteration >= left, value, probability)
            self.hard_case_probability.copy_(probability)

    def _resample(self, ctx: ManagerContext) -> None:
        active = self.pending
        if self.resampling_enabled:
            remaining = self.remaining - active.to(self.remaining.dtype) * ctx.dt
            due = active & (remaining <= 0.0)
            sampled = self._sample(ctx, self.standing_episode)
            self.command.copy_(torch.where(due[:, None], sampled, self.command))
            self.remaining.copy_(torch.where(due, self._sample_remaining(ctx, self.remaining.numel()), remaining))

    def _update_gait(self, ctx: ManagerContext) -> None:
        active = self.pending
        if self.gait_schedule_enabled:
            speed = torch.maximum(
                torch.maximum(self.command[:, 0].abs(), self.lateral_weight * self.command[:, 1].abs()),
                self.yaw_weight * self.command[:, 2].abs(),
            )
            target = ((speed - self.speed_low) / (self.speed_high - self.speed_low)).clamp(0.0, 1.0)
            delta = (target - self.gait_schedule_alpha).clamp(
                min=-ctx.dt / self.smoothing_time, max=ctx.dt / self.smoothing_time
            )
            alpha = self.gait_schedule_alpha + delta
            frequency = self.frequency_low + alpha * (self.frequency_high - self.frequency_low)
            swing_fraction = self.swing_fraction_low + alpha * (self.swing_fraction_high - self.swing_fraction_low)
        else:
            alpha = torch.zeros_like(self.gait_schedule_alpha)
            frequency = torch.full_like(self.gait_frequency, self.base_frequency)
            swing_fraction = torch.full_like(self.swing_fraction, self.base_swing_fraction)
        self.gait_schedule_alpha.copy_(torch.where(active, alpha, self.gait_schedule_alpha))
        self.gait_frequency.copy_(torch.where(active, frequency, self.gait_frequency))
        self.swing_fraction.copy_(torch.where(active, swing_fraction, self.swing_fraction))
        standing = torch.linalg.vector_norm(self.command, dim=1) < self.standing_threshold
        phase = torch.remainder(self.phase + ctx.dt * self.gait_frequency, 1.0)
        self.phase.copy_(torch.where(active & ~standing, phase, self.phase))
        observed = torch.where(standing, torch.zeros_like(self.phase), self.phase)
        feet_phase = torch.remainder(observed[:, None] + self.foot_offsets, 1.0)
        self.feet_phase.copy_(torch.where(active, feet_phase, self.feet_phase))

    def update(self, ctx: ManagerContext) -> None:
        self.control_steps.add_(self.pending.to(self.control_steps.dtype))
        self._update_curriculum()
        self._resample(ctx)
        self._update_gait(ctx)
        self.feet.update(self.sim, self.command)
        self.pending.fill_(False)

    def advance(self, ctx: ManagerContext) -> None:
        self.feet.advance(self.sim)
        self.pending.fill_(False)

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        # Both reset kinds reset command state; neither changes global time.
        # The next real step event, not an initialization update, rearms it.
        self.pending.fill_(False)
        self.feet.reset(env_ids)
        count = env_ids.numel()
        standing = torch.zeros((count,), dtype=torch.bool, device=self.command.device)
        if self.standing_episode_enabled:
            standing = ctx.rand.uniform((count,), device=self.command.device) < self.standing_probability
        self.standing_episode[env_ids] = standing
        self.command[env_ids] = self._sample(ctx, standing)
        self.remaining[env_ids] = self._sample_remaining(ctx, count)
        self.phase[env_ids] = 0.0
        self.feet_phase[env_ids] = 0.0
        self.gait_schedule_alpha[env_ids] = 0.0
        self.gait_frequency[env_ids] = self.frequency_low if self.gait_schedule_enabled else self.base_frequency
        self.swing_fraction[env_ids] = (
            self.swing_fraction_low if self.gait_schedule_enabled else self.base_swing_fraction
        )


def mark_control_step(ctx: ManagerContext, env_ids: torch.Tensor) -> None:
    """Arm the velocity clock from a ``mode='step'`` event before physics.

    The standard step event runs once for the entire batch. Keeping this marker
    outside ``update`` distinguishes an actual transition from ManagerEnv's
    initialization update without reading actions or private lifecycle state.
    """
    walk = ctx.commands["velocity"]
    walk.feet.bootstrap(walk.sim)
    walk.pending.fill_(True)


@configclass(kw_only=True)
class FootTrackingCfg:
    """Live dependencies and state allocation for walk-owned foot history.

    ``num_joints`` is the width of the selected joint-velocity query. Command
    runtimes are constructed before live reads bind, so that width is explicit
    rather than inferred through model access or deferred runtime construction.
    """

    contacts: tuple[SimDataQuery, ...]
    feet_positions: tuple[SimDataQuery, ...]
    world_positions: SimDataQuery
    joint_velocity: SimDataQuery
    num_joints: int = 12
    contact_force_threshold: float = 0.0

    @property
    def simbinding(self) -> dict[str, SimDataQuery]:
        return {
            **{f"contact_{i}": query for i, query in enumerate(self.contacts)},
            **{f"position_{i}": query for i, query in enumerate(self.feet_positions)},
            "world_positions": self.world_positions,
            "joint_velocity": self.joint_velocity,
        }

    def build(self, num_envs: int, standing_threshold: float) -> FootState:
        """Allocate a complete task-local state without touching model or read bindings."""
        return FootState(
            feet_pos=torch.zeros((num_envs, 4, 3)),
            feet_world_pos=torch.zeros((num_envs, 4, 3)),
            last_feet_pos=torch.zeros((num_envs, 4, 3)),
            last_feet_world_pos=torch.zeros((num_envs, 4, 3)),
            feet_contact=torch.zeros((num_envs, 4), dtype=torch.bool),
            last_feet_contact=torch.zeros((num_envs, 4), dtype=torch.bool),
            last_joint_vel=torch.zeros((num_envs, self.num_joints)),
            anchor_pos=torch.zeros((num_envs, 4, 2)),
            anchor_valid=torch.zeros((num_envs, 4), dtype=torch.bool),
            fresh=torch.ones(num_envs, dtype=torch.bool),
            contact_force_threshold=self.contact_force_threshold,
            standing_threshold=standing_threshold,
        )


@configclass(kw_only=True)
class QuadrupedWalkCommandCfg(BaseCommandCfg):
    """Construct velocity/gait state and explicitly composed foot tracking.

    ``velocity`` owns the velocity sampling recipe. Gait parameters are explicit
    scalars copied from task configuration at assembly, not a retained env cfg.
    Control dt comes exclusively from ``ManagerContext.dt``.
    """

    feet: FootTrackingCfg
    velocity: VelocityCommandCfg = VelocityCommandCfg()
    trot_pairs: tuple[tuple[int, int], ...] = ((0, 3), (1, 2))
    gait_frequency: float = 2.0
    swing_fraction: float = 0.4
    gait_schedule_enabled: bool = False
    gait_schedule_speed_low: float = 0.2
    gait_schedule_speed_high: float = 0.8
    gait_schedule_frequency_low: float = 1.05
    gait_schedule_frequency_high: float = 2.14
    gait_schedule_swing_fraction_low: float = 0.368
    gait_schedule_swing_fraction_high: float = 0.500
    gait_schedule_smoothing_time_s: float = 0.60
    gait_schedule_yaw_weight: float = 0.80
    gait_schedule_lateral_weight: float = 1.00

    @property
    def simbinding(self) -> dict[str, SimDataQuery]:
        return self.feet.simbinding

    def __call__(self, ctx: BuildContext) -> QuadrupedWalkCommand:
        velocity = self.velocity
        velocity.validate()
        if not math.isfinite(velocity.standing_threshold) or velocity.standing_threshold < 0.0:
            raise ValueError("standing_threshold must be finite and non-negative")
        if (
            len(velocity.lower) != 3
            or len(velocity.upper) != 3
            or any(
                not math.isfinite(low) or not math.isfinite(high) or low > high
                for low, high in zip(velocity.lower, velocity.upper)
            )
        ):
            raise ValueError("velocity bounds must contain three finite ordered ranges")
        if any(
            not low <= value <= high
            for case in velocity.hard_cases
            for value, low, high in zip(case, velocity.lower, velocity.upper)
        ):
            raise ValueError("hard-case commands must lie inside the configured velocity bounds")
        if sorted(index for pair in self.trot_pairs for index in pair) != list(range(4)):
            raise ValueError("trot_pairs must partition the four feet")
        if not math.isfinite(self.gait_frequency) or self.gait_frequency <= 0.0:
            raise ValueError("gait_frequency must be finite and positive")
        if not 0.0 < self.swing_fraction < 1.0:
            raise ValueError("swing_fraction must lie strictly inside (0, 1)")
        if self.gait_schedule_enabled:
            if not (
                math.isfinite(self.gait_schedule_speed_low)
                and math.isfinite(self.gait_schedule_speed_high)
                and self.gait_schedule_speed_low < self.gait_schedule_speed_high
            ):
                raise ValueError("gait schedule speed anchors must be finite and strictly increasing")
            for value in (
                self.gait_schedule_frequency_low,
                self.gait_schedule_frequency_high,
                self.gait_schedule_smoothing_time_s,
            ):
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError("gait schedule frequencies and smoothing time must be finite and positive")
            for value in (self.gait_schedule_swing_fraction_low, self.gait_schedule_swing_fraction_high):
                if not 0.0 < value < 1.0:
                    raise ValueError("gait schedule swing fractions must lie strictly inside (0, 1)")
            for value in (self.gait_schedule_lateral_weight, self.gait_schedule_yaw_weight):
                if not math.isfinite(value) or value < 0.0:
                    raise ValueError("gait schedule speed weights must be finite and non-negative")
        offsets = torch.zeros(4, dtype=torch.float32)
        for pair_index, pair in enumerate(self.trot_pairs):
            offsets[list(pair)] = 0.5 * pair_index
        interval = velocity.resampling_seconds_range
        count = ctx.num_envs
        return QuadrupedWalkCommand(
            command=torch.zeros((count, 3), dtype=torch.float32),
            feet=self.feet.build(count, float(velocity.standing_threshold)),
            lower=torch.tensor(velocity.lower, dtype=torch.float32),
            upper=torch.tensor(velocity.upper, dtype=torch.float32),
            hard_cases=torch.tensor(velocity.hard_cases, dtype=torch.float32).reshape(-1, 3),
            curriculum_iterations=torch.tensor(
                [point[0] for point in velocity.hard_case_curriculum], dtype=torch.int64
            ),
            curriculum_probabilities=torch.tensor(
                [point[1] for point in velocity.hard_case_curriculum], dtype=torch.float32
            ),
            curriculum_steps_per_iteration=velocity.hard_case_curriculum_steps_per_iteration,
            standing_probability=float(velocity.standing_probability),
            standing_threshold=float(velocity.standing_threshold),
            standing_episode_enabled=velocity.standing_episode,
            resampling_enabled=interval is not None,
            resampling_low=float(interval[0]) if interval is not None else 0.0,
            resampling_high=float(interval[1]) if interval is not None else 0.0,
            gait_schedule_enabled=self.gait_schedule_enabled,
            base_frequency=float(self.gait_frequency),
            base_swing_fraction=float(self.swing_fraction),
            speed_low=float(self.gait_schedule_speed_low),
            speed_high=float(self.gait_schedule_speed_high),
            frequency_low=float(self.gait_schedule_frequency_low),
            frequency_high=float(self.gait_schedule_frequency_high),
            swing_fraction_low=float(self.gait_schedule_swing_fraction_low),
            swing_fraction_high=float(self.gait_schedule_swing_fraction_high),
            smoothing_time=float(self.gait_schedule_smoothing_time_s),
            lateral_weight=float(self.gait_schedule_lateral_weight),
            yaw_weight=float(self.gait_schedule_yaw_weight),
            foot_offsets=offsets,
            remaining=torch.full((count,), torch.inf, dtype=torch.float32),
            standing_episode=torch.zeros(count, dtype=torch.bool),
            phase=torch.zeros(count, dtype=torch.float32),
            feet_phase=torch.zeros((count, 4), dtype=torch.float32),
            gait_schedule_alpha=torch.zeros(count, dtype=torch.float32),
            gait_frequency=torch.full((count,), self.gait_frequency, dtype=torch.float32),
            swing_fraction=torch.full((count,), self.swing_fraction, dtype=torch.float32),
            control_steps=torch.zeros((), dtype=torch.int64),
            hard_case_probability=torch.tensor(
                velocity.hard_case_curriculum[0][1]
                if velocity.hard_case_curriculum
                else velocity.hard_case_probability,
                dtype=torch.float32,
            ),
            pending=torch.zeros((), dtype=torch.bool),
        )
