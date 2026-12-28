# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch.utils.tensorboard

from motrix_rl.config import CheckpointConfig, LoggingConfig
from motrix_rl.contracts import TrainerContext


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
