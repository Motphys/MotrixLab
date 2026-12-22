# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.utils.tensorboard
from motrix_rl_builtin.fastsac.config import FastSacAgentCfg, FastSacCfg, FastSacTrainerCfg

from motrix_env_core.array.env import ArrayEnv, ArrayEnvState
from motrix_env_core.base import EnvCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim.backend import RenderConfig, SimRenderer
from motrix_rl import checkpoints
from motrix_rl.config import CheckpointConfig, LoggingConfig
from motrix_rl.contracts import TrainerContext


class _ProgressEnv(ArrayEnv):
    """Minimal ArrayEnv exposing common_steps in observations for trainer resume tests."""

    def __init__(self, num_envs: int = 2) -> None:
        super().__init__(EnvCfg(scene=SceneCfg(), ctrl_dt=1.0, max_episode_seconds=10.0), num_envs=num_envs)
        self._observation_spec = ObservationSpec(
            {"policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32))}
        )
        self._action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self._reward = torch.zeros(num_envs, dtype=torch.float32)
        self._terminated = torch.zeros(num_envs, dtype=torch.bool)
        self._obs = self._zeros_obs(self._observation_spec)
        self.reset_seen_common_steps: list[int] = []
        self.initial_obs_snapshots: list[torch.Tensor] = []

    @property
    def state(self) -> ArrayEnvState:
        return ArrayEnvState(
            obs=self._obs,
            reward=self._reward,
            terminated=self._terminated,
            truncated=self._truncated,
            episode_steps=self._episode_steps,
            reward_terms={},
            metrics=self._metrics,
        )

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_space

    def _init_owned_state(self) -> None:
        self._obs = self._zeros_obs(self._observation_spec)
        self._reward.zero_()
        self._terminated.zero_()

    def _clear_failed_rewards(self) -> None:
        self._reward.masked_fill_(self.engine_error_mask, 0.0)

    def _execute_reset(self, env_ids: torch.Tensor) -> None:
        self.reset_seen_common_steps.append(int(self.common_steps.item()))
        self._episode_steps.index_fill_(0, env_ids, 0)

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        return None

    def physics_step(self) -> None:
        self.engine_error_codes.zero_()

    def compute_transition(self, state: ArrayEnvState) -> None:
        state.reward.fill_(1.0)
        state.terminated.fill_(False)

    def compute_observation(self, state: ArrayEnvState) -> None:
        state.obs.policy[:, 0] = self.common_steps.float()
        state.obs.policy[:, 1] = self._episode_steps.float()
        if not self.is_initialized:
            self.initial_obs_snapshots.append(state.obs.policy.clone())

    def create_renderer(self, config: RenderConfig) -> SimRenderer:
        raise NotImplementedError("ProgressEnv has no renderer")


def _tiny_fastsac_cfg(num_iterations: int) -> FastSacCfg:
    return FastSacCfg(
        device="cpu",
        asynchronous=False,
        agent=FastSacAgentCfg(
            actor_learning_rate=1e-3,
            critic_learning_rate=1e-3,
            alpha_learning_rate=1e-3,
            weight_decay=0.0,
            max_grad_norm=0.0,
            actor_hidden_dim=8,
            critic_hidden_dim=8,
            num_q_networks=2,
            use_layer_norm=False,
            use_tanh=True,
            log_std_max=2.0,
            log_std_min=-5.0,
            num_atoms=5,
            v_min=-1.0,
            v_max=1.0,
            gamma=0.99,
            tau=0.05,
            alpha_init=0.2,
            use_autotune=False,
            target_entropy_ratio=0.0,
            buffer_size=16,
            num_steps=1,
            batch_size=2,
            learning_starts=1,
            policy_frequency=1,
            num_updates=1,
            obs_normalization=False,
            compile=False,
            amp=False,
            amp_dtype="fp32",
        ),
        trainer=FastSacTrainerCfg(num_learning_iterations=num_iterations),
    )


def _sync_context(
    run_dir: Path,
    *,
    num_iterations: int,
    save_interval: int,
    resume_from: str | None = None,
) -> TrainerContext[FastSacCfg]:
    return TrainerContext(
        run=None,
        env_name="progress-test",
        run_dir=run_dir,
        checkpoint_dir=run_dir / "checkpoints",
        sim=None,
        checkpoint_format="pt",
        num_envs=2,
        play_num_envs=1,
        seed=7,
        rl_cfg=_tiny_fastsac_cfg(num_iterations),
        logging=LoggingConfig(backend="tensorboard", interval=10),
        checkpoint=CheckpointConfig(interval=save_interval),
        resume_from=resume_from,
    )


def test_sync_train_closes_tensorboard_writer_when_training_fails(tmp_path, monkeypatch):
    from motrix_rl_builtin.fastsac.sync.train import Trainer

    writer = Mock()
    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", Mock(return_value=writer))
    env = Mock()
    env.env.device_context.side_effect = lambda: torch.device("cpu")
    env.reset.return_value = (Mock(), Mock())
    monkeypatch.setattr("motrix_rl_builtin.fastsac.sync.train.FastSacEnvWrap", Mock(return_value=env))

    def make_agent(self, wrapped_env):
        wrapped_env.reset.assert_called_once_with()
        return SimpleNamespace(device="cpu", global_step=0)

    monkeypatch.setattr(Trainer, "_make_agent", make_agent)

    def fail_after_logging(self, agent, env, training_log, **kwargs):
        assert (kwargs["obs"], kwargs["critic_obs"]) == env.reset.return_value
        env.reset.assert_called_once_with()
        training_log.advance(env_steps=1)
        training_log.record({"train/qf_loss": 1.0})
        training_log.flush(force=True)  # opens TensorBoard
        raise RuntimeError("training failed")

    monkeypatch.setattr(Trainer, "_run_loop", fail_after_logging)
    context = TrainerContext(
        run=None,
        env_name="cartpole",
        run_dir=tmp_path,
        checkpoint_dir=tmp_path / "checkpoints",
        sim=None,
        checkpoint_format="pt",
        num_envs=1,
        play_num_envs=1,
        seed=None,
        rl_cfg=SimpleNamespace(device="cpu", trainer=SimpleNamespace(num_learning_iterations=1)),
        logging=LoggingConfig(backend="tensorboard", interval=1),
        checkpoint=CheckpointConfig(interval=0),
    )

    with pytest.raises(RuntimeError, match="training failed"):
        Trainer(context=context).train()

    writer.close.assert_called_once_with()
    env.close.assert_called_once_with()


def test_sync_fastsac_saves_and_restores_common_steps_across_periodic_and_final_checkpoints(tmp_path, monkeypatch):
    from motrix_rl_builtin.fastsac.sync.train import Trainer

    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", Mock(return_value=Mock()))
    created_envs: list[_ProgressEnv] = []

    def make_env(*, num_envs: int, **_kwargs) -> _ProgressEnv:
        env = _ProgressEnv(num_envs=num_envs)
        created_envs.append(env)
        return env

    monkeypatch.setattr(TrainerContext, "resolve_env", lambda self: SimpleNamespace(sim_device="cpu", make=make_env))

    run1 = tmp_path / "run1"
    (run1 / "checkpoints").mkdir(parents=True)
    Trainer(context=_sync_context(run1, num_iterations=4, save_interval=2)).train()

    periodic_path = run1 / "checkpoints" / "model_0000002.pt"
    final_path = run1 / "checkpoints" / "latest.pt"
    periodic_ckpt = torch.load(periodic_path, map_location="cpu", weights_only=False)
    final_ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
    assert periodic_ckpt["global_step"] == 2
    assert periodic_ckpt[checkpoints.ENV_COMMON_STEPS_KEY] == 2
    assert final_ckpt["global_step"] == 4
    assert final_ckpt[checkpoints.ENV_COMMON_STEPS_KEY] == 4

    # Resume from the periodic checkpoint onto a brand-new environment.
    run2 = tmp_path / "run2"
    (run2 / "checkpoints").mkdir(parents=True)
    Trainer(
        context=_sync_context(run2, num_iterations=3, save_interval=0, resume_from=str(periodic_path)),
    ).train()

    periodic_env = created_envs[-1]
    assert periodic_env.reset_seen_common_steps == [2]
    assert periodic_env.initial_obs_snapshots[0][:, 0].tolist() == [2.0, 2.0]
    assert periodic_env.initial_obs_snapshots[0][:, 1].tolist() == [0.0, 0.0]
    assert periodic_env.common_steps.item() == 3
    assert periodic_env.state.episode_steps.tolist() == [1, 1]
    resumed_periodic_final = torch.load(run2 / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert resumed_periodic_final[checkpoints.ENV_COMMON_STEPS_KEY] == 3

    # Resume from the final checkpoint onto a brand-new environment.
    run3 = tmp_path / "run3"
    (run3 / "checkpoints").mkdir(parents=True)
    Trainer(
        context=_sync_context(run3, num_iterations=5, save_interval=0, resume_from=str(final_path)),
    ).train()

    final_env = created_envs[-1]
    assert final_env.reset_seen_common_steps == [4]
    assert final_env.initial_obs_snapshots[0][:, 0].tolist() == [4.0, 4.0]
    assert final_env.initial_obs_snapshots[0][:, 1].tolist() == [0.0, 0.0]
    assert final_env.common_steps.item() == 5
    resumed_final = torch.load(run3 / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert resumed_final[checkpoints.ENV_COMMON_STEPS_KEY] == 5


def test_sync_fastsac_resumes_legacy_checkpoint_with_warning_and_zero_common_steps(
    tmp_path, monkeypatch, caplog, capsys
):
    from motrix_rl_builtin.fastsac.sync.train import Trainer

    monkeypatch.setattr(torch.utils.tensorboard, "SummaryWriter", Mock(return_value=Mock()))
    created_envs: list[_ProgressEnv] = []

    def make_env(*, num_envs: int, **_kwargs) -> _ProgressEnv:
        env = _ProgressEnv(num_envs=num_envs)
        created_envs.append(env)
        return env

    monkeypatch.setattr(TrainerContext, "resolve_env", lambda self: SimpleNamespace(sim_device="cpu", make=make_env))

    source_run = tmp_path / "source"
    (source_run / "checkpoints").mkdir(parents=True)
    Trainer(context=_sync_context(source_run, num_iterations=2, save_interval=0)).train()

    # Strip env_common_steps to simulate a legacy checkpoint produced before this change.
    legacy_path = tmp_path / "legacy.pt"
    legacy_ckpt = torch.load(source_run / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    legacy_ckpt.pop(checkpoints.ENV_COMMON_STEPS_KEY)
    torch.save(legacy_ckpt, legacy_path)

    resumed_run = tmp_path / "resumed"
    (resumed_run / "checkpoints").mkdir(parents=True)
    capsys.readouterr()
    with caplog.at_level("WARNING", logger="motrix_rl.checkpoints"):
        Trainer(
            context=_sync_context(resumed_run, num_iterations=3, save_interval=0, resume_from=str(legacy_path)),
        ).train()

    resumed_env = created_envs[-1]
    assert resumed_env.reset_seen_common_steps == [0]
    assert resumed_env.initial_obs_snapshots[0][:, 0].tolist() == [0.0, 0.0]
    assert resumed_env.common_steps.item() == 1
    assert any(checkpoints.ENV_COMMON_STEPS_KEY in rec.getMessage() for rec in caplog.records)
    stdout = capsys.readouterr().out
    assert "WARNING" in stdout
    assert checkpoints.ENV_COMMON_STEPS_KEY in stdout
    new_ckpt = torch.load(resumed_run / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert new_ckpt[checkpoints.ENV_COMMON_STEPS_KEY] == 1
