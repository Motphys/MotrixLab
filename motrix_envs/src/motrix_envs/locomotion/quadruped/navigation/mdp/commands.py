# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Pose-navigation command term for the generic quadruped navigation task."""

import math
from dataclasses import dataclass, replace

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager import ManagerContext, metric
from motrix_env_core.manager.commands import CommandCfg, CommandTerm
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.math.quaternion import get_yaw
from motrix_env_core.math.rotation import wrap_to_pi
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.link import RootLinkSelector


@dataclass(frozen=True, slots=True)
class NavigationCommand(CommandTerm):
    """Per-environment navigation target and derived desired-velocity command.

    The reset hook samples each lane's world-frame spawn position and target
    pose; the sim-reset term reads ``spawn_xy`` to place the robot. ``update``
    derives the navigation state from the declared ``root_pos``/``root_quat``
    snapshot and writes the P-controller desired planar velocity into the
    ``command`` goal vector, so core velocity-tracking reward terms and
    ``FuncObservationCfg`` with ``command_obs`` consume the command without
    task-specific plumbing.

    Attributes:
        spawn_half_width: Half-width of the uniform world-xy spawn range.
        offset_low: Target-position offset lower bounds ``(dx, dy)`` relative
            to the spawn position.
        offset_high: Target-position offset upper bounds ``(dx, dy)``.
        yaw_low: Target absolute yaw lower bound.
        yaw_high: Target absolute yaw upper bound.
        position_threshold: Distance below which the target counts as reached.
        heading_threshold: Wrapped heading error below which the target
            orientation counts as reached.
        yaw_deadband: Desired yaw-rate deadband in radians.
        target: World-frame target pose ``(x, y, yaw)``, ``(N, 3)``.
        spawn_xy: World-frame spawn position sampled at episode reset,
            ``(N, 2)``; read by the navigation sim-reset term.
        min_distance: Historical minimum distance to the target, ``(N,)``.
        ever_reached: Whether the lane has ever reached the target, ``(N,)``.
        arrival: One-hot first-reach marker of the current frame, ``(N,)``;
            consumed by the arrival-bonus reward and cleared in ``update``.
        approach: Distance improvement of the current frame against the
            historical minimum, clamped to ``[-1, 1]``, ``(N,)``.
        position_error: World-frame position error to the target ``(x, y)``,
            ``(N, 2)``.
        heading_error: Wrapped heading error to the target yaw, ``(N,)``.
        command: Desired planar velocity ``(vx, vy, wz)`` in the base frame —
            the world-frame desired direction is rotated by the inverse base
            yaw — ``(N, 3)``.
        curriculum_seconds: Ramp length in simulation seconds; 0 disables the
            offset-range curriculum.
        curriculum_start_scale: Offset-range scale at the start of the ramp.
        clock_seconds: Batch-level simulation clock advanced in ``update``,
            0-d tensor.
        range_scale: Current offset-range multiplier applied when sampling
            target offsets, 0-d tensor in ``[curriculum_start_scale, 1]``.
        distance: Distance to the target metric, ``(N,)``.
        reached: Whether the target is currently reached, ``(N,)``.
    """

    spawn_half_width: float
    offset_low: torch.Tensor
    offset_high: torch.Tensor
    yaw_low: float
    yaw_high: float
    position_threshold: float
    heading_threshold: float
    yaw_deadband: float

    target: torch.Tensor
    spawn_xy: torch.Tensor
    min_distance: torch.Tensor
    ever_reached: torch.Tensor
    arrival: torch.Tensor
    approach: torch.Tensor
    position_error: torch.Tensor
    heading_error: torch.Tensor
    command: torch.Tensor
    curriculum_seconds: float
    curriculum_start_scale: float
    clock_seconds: torch.Tensor
    range_scale: torch.Tensor
    offset_scale_metric: torch.Tensor = metric(name="offset_range_scale", scalar=True)
    distance: torch.Tensor = metric(name="target_distance", dtype=torch.float32)
    reached: torch.Tensor = metric(name="target_reached", dtype=torch.float32)
    # Diagnostic split of the conjunctive reached condition: which component
    # of (position, heading) fails when the target is not reached.
    position_reached: torch.Tensor = metric(name="target_position_reached", dtype=torch.float32)
    heading_reached: torch.Tensor = metric(name="target_heading_reached", dtype=torch.float32)

    def slice_rows(self: "NavigationCommand", env_ids: torch.Tensor) -> "NavigationCommand":
        return replace(
            self,
            command=self.command[env_ids],
            sim={key: value[env_ids] for key, value in self.sim.items()},
            target=self.target[env_ids],
            spawn_xy=self.spawn_xy[env_ids],
            min_distance=self.min_distance[env_ids],
            ever_reached=self.ever_reached[env_ids],
            arrival=self.arrival[env_ids],
            approach=self.approach[env_ids],
            position_error=self.position_error[env_ids],
            heading_error=self.heading_error[env_ids],
            distance=self.distance[env_ids],
            reached=self.reached[env_ids],
            position_reached=self.position_reached[env_ids],
            heading_reached=self.heading_reached[env_ids],
        )

    def update(self, ctx: ManagerContext) -> None:
        root_pos = self.sim["root_pos"]
        root_quat = self.sim["root_quat"]
        if self.curriculum_seconds > 0.0:
            # Pure tensor math: data-dependent scalar reads (float(item)) or
            # Python branches would break the compiled step/reset kernels.
            self.clock_seconds.add_(ctx.dt)
            progress = (self.clock_seconds / self.curriculum_seconds).clamp(max=1.0, min=0.0)
            start = self.curriculum_start_scale
            self.range_scale.copy_(start + (1.0 - start) * progress)
        self.offset_scale_metric.copy_(self.range_scale)
        self.arrival.zero_()
        self.approach.zero_()
        self._refresh(root_pos[:, :2], get_yaw(root_quat))

    def advance(self: "NavigationCommand", ctx: ManagerContext) -> None:
        return None

    def reset(
        self: "NavigationCommand", ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor
    ) -> None:
        """Sample spawns while preserving sim-only lanes' episode state.

        Episode-reset lanes also receive a new target and clear their progress.
        Sim-only lanes keep the target, historical minimum, and first-arrival
        bookkeeping; their pose-derived state follows the rewritten spawn.
        Transient reward markers are cleared for both kinds of reset.
        """
        count = env_ids.numel()
        dtype = self.target.dtype
        spawn = (2.0 * ctx.rand.uniform((count, 2), dtype=dtype) - 1.0) * self.spawn_half_width
        offset_low = self.offset_low * self.range_scale
        offset_high = self.offset_high * self.range_scale
        offset = offset_low + (offset_high - offset_low) * ctx.rand.uniform((count, 2), dtype=dtype)
        yaw = self.yaw_low + (self.yaw_high - self.yaw_low) * ctx.rand.uniform((count,), dtype=dtype)
        target = torch.cat((spawn + offset, yaw[:, None]), dim=-1)
        self.target[env_ids] = torch.where(episode_reset[:, None], target, self.target[env_ids])
        self.spawn_xy[env_ids] = spawn
        self.ever_reached[env_ids] = torch.where(episode_reset, 0.0, self.ever_reached[env_ids])
        min_distance = self.min_distance[env_ids]
        self.arrival[env_ids] = 0.0
        self.approach[env_ids] = 0.0
        # Post-reset pose is exactly the spawn pose with the default (yaw-free)
        # base orientation, so the derived quantities follow analytically.
        self._refresh(spawn, torch.zeros_like(yaw), env_ids)
        self.min_distance[env_ids] = torch.where(episode_reset, self.distance[env_ids], min_distance)

    def _refresh(
        self,
        position: torch.Tensor,
        heading: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """Derive the navigation state and desired velocity from a base pose.

        Whole-batch call from ``update``; the reset path passes the pass's
        compact rows and scatters back.
        """
        target = self.target if env_ids is None else self.target[env_ids]
        position_error = target[:, :2] - position
        distance = torch.linalg.vector_norm(position_error, dim=1)
        heading_error = wrap_to_pi(target[:, 2] - heading)
        position_ok = distance < self.position_threshold
        heading_ok = heading_error.abs() < self.heading_threshold
        reached = position_ok & heading_ok
        desired_xy = torch.clamp(position_error, -1.0, 1.0)
        desired_xy = torch.where(reached[:, None], torch.zeros_like(desired_xy), desired_xy)
        desired_yaw_rate = torch.clamp(heading_error, -1.0, 1.0)
        deadband = torch.abs(heading_error) < self.yaw_deadband
        desired_yaw_rate = torch.where(deadband | reached, torch.zeros_like(desired_yaw_rate), desired_yaw_rate)
        # The position error is a world-frame direction; rotate it into the
        # base frame so velocity-tracking consumers compare like with like.
        cos_h = torch.cos(heading)[:, None]
        sin_h = torch.sin(heading)[:, None]
        x, y = desired_xy[:, 0:1], desired_xy[:, 1:2]
        desired_xy = torch.cat((x * cos_h + y * sin_h, -x * sin_h + y * cos_h), dim=-1)
        command = torch.cat((desired_xy, desired_yaw_rate[:, None]), dim=-1)

        if env_ids is None:
            self.command.copy_(command)
            self.position_error.copy_(position_error)
            self.heading_error.copy_(heading_error)
            self.distance.copy_(distance)
            self.reached.copy_(reached.to(command.dtype))
            self.position_reached.copy_(position_ok.to(command.dtype))
            self.heading_reached.copy_(heading_ok.to(command.dtype))
            self.approach.copy_(torch.clamp(self.min_distance - distance, -1.0, 1.0))
            arrival = reached & (self.ever_reached < 0.5)
            self.ever_reached.copy_(torch.where(reached, torch.ones_like(self.ever_reached), self.ever_reached))
            self.arrival.copy_(arrival.to(self.arrival.dtype))
            torch.minimum(self.min_distance, distance, out=self.min_distance)
        else:
            self.command[env_ids] = command
            self.position_error[env_ids] = position_error
            self.heading_error[env_ids] = heading_error
            self.distance[env_ids] = distance
            self.reached[env_ids] = reached.to(command.dtype)
            self.position_reached[env_ids] = position_ok.to(command.dtype)
            self.heading_reached[env_ids] = heading_ok.to(command.dtype)
            self.min_distance[env_ids] = distance


@configclass(kw_only=True)
class NavigationCommandCfg(CommandCfg):
    """Sampling parameters of the pose-navigation command term.

    ``command_range`` holds ``[dx_min, dy_min, yaw_min, dx_max, dy_max,
    yaw_max]``: the target position is sampled as an offset relative to the
    lane's spawn position and the target yaw is sampled as an absolute
    horizontal heading.

    The offset range supports a linear curriculum: with
    ``offset_curriculum_seconds > 0`` the sampled offset scale ramps from
    ``offset_curriculum_start`` to 1.0 over that much simulation time,
    measured by a batch-level clock advanced in ``update``. Early training
    samples nearby targets so the position signal is reachable within the
    episode; full-range sampling is restored once the ramp completes.
    """

    spawn_xy_range: float = 10.0
    command_range: tuple[float, float, float, float, float, float] = (-5.0, -5.0, -math.pi, 5.0, 5.0, math.pi)
    position_threshold: float = 0.3
    heading_threshold_deg: float = 15.0
    yaw_deadband_deg: float = 8.0
    offset_curriculum_start: float = 1.0
    offset_curriculum_seconds: float = 0.0

    @property
    def simbinding(self) -> dict[str, SimDataQuery]:
        root = RootLinkSelector("robot")
        return {"root_pos": root.position, "root_quat": root.quaternion}

    def __call__(self, ctx: BuildContext) -> NavigationCommand:
        dx_min, dy_min, yaw_min, dx_max, dy_max, yaw_max = self.command_range
        num_envs = ctx.num_envs
        seconds = float(self.offset_curriculum_seconds)
        if seconds < 0.0:
            raise ValueError(f"offset_curriculum_seconds must be non-negative, got {seconds}")
        start = float(self.offset_curriculum_start)
        if not 0.0 <= start <= 1.0:
            raise ValueError(f"offset_curriculum_start must be inside [0, 1], got {start}")
        return NavigationCommand(
            spawn_half_width=float(self.spawn_xy_range),
            offset_low=torch.tensor((dx_min, dy_min), dtype=torch.float32),
            offset_high=torch.tensor((dx_max, dy_max), dtype=torch.float32),
            yaw_low=float(yaw_min),
            yaw_high=float(yaw_max),
            position_threshold=float(self.position_threshold),
            heading_threshold=math.radians(self.heading_threshold_deg),
            yaw_deadband=math.radians(self.yaw_deadband_deg),
            curriculum_seconds=seconds,
            curriculum_start_scale=start,
            clock_seconds=torch.zeros((), dtype=torch.float64),
            range_scale=torch.tensor(max(start, 1.0) if seconds == 0.0 else start, dtype=torch.float32),
            target=torch.zeros((num_envs, 3), dtype=torch.float32),
            spawn_xy=torch.zeros((num_envs, 2), dtype=torch.float32),
            min_distance=torch.full((num_envs,), float("inf"), dtype=torch.float32),
            ever_reached=torch.zeros((num_envs,), dtype=torch.float32),
            arrival=torch.zeros((num_envs,), dtype=torch.float32),
            approach=torch.zeros((num_envs,), dtype=torch.float32),
            position_error=torch.zeros((num_envs, 2), dtype=torch.float32),
            heading_error=torch.zeros((num_envs,), dtype=torch.float32),
            command=torch.zeros((num_envs, 3), dtype=torch.float32),
        )


__all__ = ["NavigationCommand", "NavigationCommandCfg"]
