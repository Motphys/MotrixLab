# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core import registry
from motrix_env_core.array.env import ArrayEnvState
from motrix_env_core.direct.env import DirectEnv
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim import (
    DofPositionQuery,
    DofVelocityQuery,
    JointPositionWrite,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, JointVelocityWrite

from .cfg import CartPoleEnvCfg

_SIM_DATA_QUERIES = {
    "dof_pos": DofPositionQuery(),
    "dof_vel": DofVelocityQuery(),
}


@registry.env("cartpole")
class CartPoleEnv(DirectEnv):
    _cfg: CartPoleEnvCfg

    def __init__(
        self,
        cfg: CartPoleEnvCfg,
        num_envs=1,
        backend: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, num_envs, backend=backend, **kwargs)
        self.model = self.sim.compile_model(())
        self.sim_data = self.sim.compile_reads(_SIM_DATA_QUERIES)
        self._ctrl_writes = self.sim.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))})
        self._reset_program = self.sim.compile_writes(
            {
                "cartpole_position": JointPositionWrite(
                    selection=JointSelector(entity=None, names=("slider", "hinge"))
                ),
                "cartpole_velocity": JointVelocityWrite(
                    selection=JointSelector(entity=None, names=("slider", "hinge"))
                ),
            },
            reset=True,
        )
        self._reset_position = self._reset_program.buffer("cartpole_position")
        self._reset_velocity = self._reset_program.buffer("cartpole_velocity")
        self._action_space = gym.spaces.Box(-3.0, 3.0, (1,), dtype=np.float32)
        self._observation_spec = ObservationSpec(
            {"policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32))}
        )

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def action_space(self):
        return self._action_space

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState):
        self._ctrl_writes.buffer("ctrl").copy_(actions)
        self._ctrl_writes.execute()
        return None

    def compute_transition(self, state: ArrayEnvState):
        self.sim_data.execute()
        inputs = self.sim_data
        dof_pos = inputs["dof_pos"]

        cart_pos = dof_pos[:, 0]
        angle = dof_pos[:, 1]
        terminated = angle.isnan() | (angle.abs() > 0.2)
        terminated = terminated | (cart_pos < -0.8)
        terminated = terminated | (cart_pos > 0.8)

        state.reward[:] = 1.0
        state.terminated[:] = terminated
        return None

    def compute_observation(self, state: ArrayEnvState):
        obs = torch.cat([self.sim_data["dof_pos"], self.sim_data["dof_vel"]], dim=-1)
        assert obs.shape == (self._num_envs, 4)
        state.obs.policy.copy_(obs)

    def reset(self, env_ids: torch.Tensor) -> None:
        cfg: CartPoleEnvCfg = self._cfg
        rows = env_ids.numel()
        scale = cfg.reset_noise_scale
        dof_pos = (torch.rand(rows, 2, dtype=torch.float32) * 2.0 - 1.0) * scale
        dof_vel = (torch.rand(rows, 2, dtype=torch.float32) * 2.0 - 1.0) * scale

        self._reset_position[env_ids] = dof_pos
        self._reset_velocity[env_ids] = dof_vel
        self._reset_program.execute(env_ids)
        self.sim_data.execute(env_ids)
