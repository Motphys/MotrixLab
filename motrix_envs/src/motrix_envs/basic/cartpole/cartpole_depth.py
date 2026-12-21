# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import os

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core import registry
from motrix_env_core.array.env import ArrayEnvState, EnvObs, FinalObs
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg, SystemCameraCfg
from motrix_env_core.config.scene.base import SceneSensorsCfg
from motrix_env_core.config.scene.sensor import PinholeCameraCfg, RaycastCameraSensorCfg
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim import DofPositionQuery, DofVelocityQuery, RaycastCameraImageQuery
from motrix_env_core.sim.selection.sensor import SensorSelector

from .cartpole import CartPoleEnv
from .cfg import CartPoleEnvCfg

_IMAGE_SIZE = 96
_DEPTH_MODEL_FILE = os.path.dirname(__file__) + "/cartpole_depth.xml"
_DEPTH_DATA_QUERIES = {
    "dof_pos": DofPositionQuery(),
    "dof_vel": DofVelocityQuery(),
    "depth": RaycastCameraImageQuery(selection=SensorSelector(names="depth")),
}


@configclass
class DepthSensors(SceneSensorsCfg):
    depth: RaycastCameraSensorCfg = RaycastCameraSensorCfg(
        site="depth_mount",
        width=_IMAGE_SIZE,
        height=_IMAGE_SIZE,
        near=0.1,
        far=20.0,
        exclude="none",
        include_geom_groups=[1],
        update_period=0.0,
        projection=PinholeCameraCfg(fx=109.94989, fy=109.94989, cx=48, cy=48),
    )


@registry.envcfg("cartpole-depth")
@configclass
class CartPoleDepthCfg(CartPoleEnvCfg):
    """Balance the pole using two consecutive depth images.

    zh_CN: 使用连续两张深度图保持倒立摆直立。
    """

    scene: SceneCfg = SceneCfg(
        file=_DEPTH_MODEL_FILE,
        sensors=DepthSensors(),
        system_camera=SystemCameraCfg(distance=9.0, elevation=-30.0, azimuth=90.0),
    )
    max_episode_seconds: float = 20.0
    reset_cart_pos_range: float = 0.3
    reset_pole_angle_range: float = 0.1
    reset_cart_vel_range: float = 0.2
    reset_pole_vel_range: float = 0.25
    pole_angle_penalty: float = 2.5
    pole_speed_penalty: float = 0.04
    cart_position_penalty: float = 0.7
    failure_penalty: float = 10.0


@registry.env("cartpole-depth")
class CartPoleDepthEnv(CartPoleEnv):
    _cfg: CartPoleDepthCfg

    def __init__(self, cfg: CartPoleDepthCfg, num_envs=1, backend: str | None = None, **kwargs):
        if backend not in (None, "motrixsim"):
            raise ValueError("cartpole-depth requires the MotrixSim backend")
        super().__init__(cfg, num_envs, backend="motrixsim", **kwargs)
        self.sim_data = self.sim.compile_reads(_DEPTH_DATA_QUERIES)
        self._reset_rng = torch.Generator(device="cpu")
        if cfg.seed is None:
            self._reset_rng.seed()
        else:
            self._reset_rng.manual_seed(cfg.seed)
        self._reset_pos_scale = torch.tensor(
            [cfg.reset_cart_pos_range, cfg.reset_pole_angle_range], dtype=torch.float32
        )
        self._reset_vel_scale = torch.tensor([cfg.reset_cart_vel_range, cfg.reset_pole_vel_range], dtype=torch.float32)

        self._observation_spec = ObservationSpec(
            {"policy": ObservationGroupSpec(gym.spaces.Box(0, 20, (2, _IMAGE_SIZE, _IMAGE_SIZE), np.float32))}
        )
        self._frames = torch.empty(self.num_envs, *self.observation_spec.policy.space.shape)
        self._prev_frame = torch.empty(self.num_envs, _IMAGE_SIZE, _IMAGE_SIZE)

    def _read_depth(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
        depth = self.sim_data["depth"]
        if env_ids is not None:
            depth = depth[env_ids]
        return torch.where(depth > 0, depth, 0.0)

    def _reset_task(self, env_ids: torch.Tensor) -> None:
        rows = env_ids.numel()
        self._reset_position[env_ids] = (
            torch.rand(rows, 2, dtype=torch.float32, generator=self._reset_rng) * 2.0 - 1.0
        ) * self._reset_pos_scale
        self._reset_velocity[env_ids] = (
            torch.rand(rows, 2, dtype=torch.float32, generator=self._reset_rng) * 2.0 - 1.0
        ) * self._reset_vel_scale
        self._reset_program.execute(env_ids)
        self.sim_data.execute(env_ids)
        first = self._read_depth(env_ids)
        self._frames[env_ids] = first.unsqueeze(1)
        self._prev_frame[env_ids] = first

    def compute_transition(self, state: ArrayEnvState) -> None:
        super().compute_transition(state)
        cart_pos = self.sim_data["dof_pos"][:, 0].numpy()
        angle = self.sim_data["dof_pos"][:, 1].numpy()
        angle = np.arctan2(np.sin(angle), np.cos(angle))
        angular_speed = np.abs(self.sim_data["dof_vel"][:, 1].numpy())
        center_cost = np.minimum(np.abs(cart_pos) / 0.8, 1.0)
        cfg = self._cfg
        # Accumulate the failure term in float64 and round once after time scaling.
        reward = (
            1.0
            - cfg.failure_penalty * state.terminated.numpy()
            - cfg.pole_angle_penalty * angle**2
            - cfg.pole_speed_penalty * angular_speed
            - cfg.cart_position_penalty * center_cost
        ) * cfg.ctrl_dt
        reward = torch.from_numpy(reward.astype(np.float32))
        invalid_reward = ~torch.isfinite(reward)
        state.terminated.logical_or_(invalid_reward)
        failure_reward = (1.0 - cfg.failure_penalty) * cfg.ctrl_dt
        state.reward.copy_(torch.where(invalid_reward, failure_reward, reward))
        self._frames[:, 0].copy_(self._prev_frame)
        self._prev_frame.copy_(self._frames[:, 1])
        self._frames[:, 1].copy_(self._read_depth())

    def compute_observation(self, state: ArrayEnvState) -> None:
        state.obs.policy.copy_(self._frames)

    def _capture_final_obs(self, env_ids: torch.Tensor) -> FinalObs:
        return FinalObs(env_ids, EnvObs({"policy": self._frames[env_ids]}))
