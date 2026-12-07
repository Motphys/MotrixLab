# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from motrix_rl_skrl.ppo import SkrlPpoTrainerBase, add_runtime_config, ppo_memory_size

from motrix_rl.config import CheckpointConfig, LoggingConfig


class Scheduler:
    pass


class Scaler:
    pass


@dataclass
class DummyEnv:
    observation_space: str = "obs-space"
    state_space: str = "state-space"
    device: str = "cpu"


@pytest.mark.parametrize("device", ["cpu", SimpleNamespace(type="mps")])
def test_add_runtime_config_for_training(device):
    cfg = {
        "learning_rate_scheduler": "KLAdaptiveLR",
        "rewards_shaper_scale": 2.0,
        "mixed_precision": True,
    }

    result = add_runtime_config(
        cfg,
        DummyEnv(device=device),
        scheduler_cls=Scheduler,
        scaler_cls=Scaler,
        run_dir="runs/cartpole/skrl/torch/ppo/26-07-24_12-00-00-000000",
        logging=LoggingConfig(backend="tensorboard", interval=17),
        checkpoint=CheckpointConfig(interval=23),
        remove_mixed_precision=True,
    )

    assert result is cfg
    assert result["learning_rate_scheduler"] is Scheduler
    assert "mixed_precision" not in result
    assert result["rewards_shaper"](3.0, 0, 0) == 6.0
    assert result["observation_preprocessor"] is Scaler
    assert result["observation_preprocessor_kwargs"] == {"size": "obs-space", "device": device}
    assert result["state_preprocessor"] is Scaler
    assert result["state_preprocessor_kwargs"] == {"size": "state-space", "device": device}
    assert result["value_preprocessor"] is Scaler
    assert result["value_preprocessor_kwargs"] == {"size": 1, "device": device}
    assert result["experiment"]["write_interval"] == 17
    assert result["experiment"]["checkpoint_interval"] == 23
    assert result["experiment"]["directory"] == "runs/cartpole/skrl/torch/ppo"
    assert result["experiment"]["experiment_name"] == "26-07-24_12-00-00-000000"


def test_add_runtime_config_for_play_disables_logging():
    cfg = {
        "learning_rate_scheduler": None,
        "rewards_shaper_scale": 1.0,
    }

    result = add_runtime_config(
        cfg,
        DummyEnv(),
        scheduler_cls=Scheduler,
        scaler_cls=Scaler,
        logging=LoggingConfig(backend="tensorboard", interval=100),
        checkpoint=CheckpointConfig(interval=0),
    )

    assert result["learning_rate_scheduler"] is None
    assert result["rewards_shaper"] is None
    assert "rewards_shaper_scale" not in result
    assert result["experiment"]["write_interval"] == 0
    assert result["experiment"]["checkpoint_interval"] == 0
    assert result["experiment"]["directory"] == ""
    assert result["experiment"]["experiment_name"] == ""


def test_ppo_memory_size_uses_rollouts_for_auto_size():
    assert ppo_memory_size(-1, {"rollouts": 32}) == 32
    assert ppo_memory_size(128, {"rollouts": 32}) == 128


@pytest.mark.parametrize(
    ("entrypoint", "args", "num_envs", "mode"),
    (
        ("train", (), 2, "train"),
        ("play", ("policy.pt",), 3, "play"),
    ),
)
def test_trainer_sets_seed_before_creating_environment(entrypoint, args, num_envs, mode):
    class StopAfterMakeEnv(Exception):
        pass

    calls = []
    trainer = object.__new__(SkrlPpoTrainerBase)
    trainer._rlcfg = object()
    trainer._context = SimpleNamespace(seed=17, num_envs=2, play_num_envs=3)
    trainer._set_seed = lambda seed: calls.append(("seed", seed))

    def make_env(*, num_envs, mode):
        calls.append(("make_env", num_envs, mode))
        raise StopAfterMakeEnv

    trainer._make_env = make_env

    with pytest.raises(StopAfterMakeEnv):
        getattr(trainer, entrypoint)(*args)

    assert calls == [("seed", 17), ("make_env", num_envs, mode)]


def test_add_runtime_config_resolves_disabled_preprocessors():
    cfg = {
        "learning_rate_scheduler": "KLAdaptiveLR",
        "rewards_shaper_scale": 1.0,
        "observation_preprocessor": None,
        "state_preprocessor": None,
        "value_preprocessor": "RunningStandardScaler",
    }

    result = add_runtime_config(
        cfg,
        DummyEnv(),
        scheduler_cls=Scheduler,
        scaler_cls=Scaler,
        run_dir="runs/cartpole-depth/skrl/torch/ppo/26-07-24_12-00-00-000000",
        logging=LoggingConfig(backend="tensorboard", interval=10),
        checkpoint=CheckpointConfig(interval=10),
    )

    assert result["observation_preprocessor"] is None
    assert result["state_preprocessor"] is None
    assert result["value_preprocessor"] is Scaler


def test_add_runtime_config_rejects_unknown_preprocessor():
    cfg = {
        "learning_rate_scheduler": "KLAdaptiveLR",
        "rewards_shaper_scale": 1.0,
        "observation_preprocessor": "UnknownScaler",
    }

    with pytest.raises(ValueError, match="Unsupported SKRL preprocessor"):
        add_runtime_config(
            cfg,
            DummyEnv(),
            scheduler_cls=Scheduler,
            scaler_cls=Scaler,
            run_dir="runs/cartpole-depth/skrl/torch/ppo/26-07-24_12-00-00-000000",
            logging=LoggingConfig(backend="tensorboard", interval=10),
            checkpoint=CheckpointConfig(interval=10),
        )


def test_skrl_torch_wrap_forwards_final_obs():
    import torch
    from motrix_rl_skrl.torch.wrap import SkrlTorchEnvWrap

    final_policy = torch.arange(2 * 2 * 2, dtype=torch.float32).reshape(2, 2, 2)
    final_obs = SimpleNamespace(
        env_ids=torch.tensor([1, 3], dtype=torch.long),
        obs=SimpleNamespace(policy=final_policy, value_or_policy=final_policy + 1.0),
    )
    step_state = SimpleNamespace(
        obs=SimpleNamespace(policy=torch.zeros(4, 2, 2)),
        reward=torch.ones(4),
        terminated=torch.zeros(4, dtype=torch.bool),
        truncated=torch.tensor([False, True, False, True]),
        reward_terms={},
        process_metrics=lambda: {},
        final_obs=final_obs,
    )

    wrap = object.__new__(SkrlTorchEnvWrap)
    wrap._env = SimpleNamespace(step=lambda actions: step_state)
    wrap._device = torch.device("cpu")

    _, _, _, _, infos = wrap.step(torch.zeros(4, 1))
    assert "final_obs" in infos
    env_ids, obs_flat, states_flat = infos["final_obs"]
    torch.testing.assert_close(env_ids, torch.tensor([1, 3], dtype=torch.long))
    torch.testing.assert_close(obs_flat, final_policy.flatten(1))
    torch.testing.assert_close(states_flat, (final_policy + 1.0).flatten(1))


def test_ppo_record_transition_uses_final_obs_for_truncation_bootstrap(monkeypatch):
    import torch
    from motrix_rl_skrl.torch.train.ppo import PPO
    from skrl.agents.torch.ppo import PPO as BasePPO

    captured: dict[str, torch.Tensor] = {}

    def fake_record(self, **kwargs):
        captured["next_observations"] = kwargs["next_observations"].clone()
        captured["next_states"] = kwargs["next_states"].clone()

    monkeypatch.setattr(BasePPO, "record_transition", fake_record)

    agent = object.__new__(PPO)
    agent.training = True
    agent.cfg = SimpleNamespace(time_limit_bootstrap=True)
    agent.device = torch.device("cpu")

    next_obs = torch.zeros(3, 4)
    next_states = torch.zeros(3, 4)
    final_obs = torch.full((1, 4), 7.0)
    final_states = torch.full((1, 4), 9.0)
    agent.record_transition(
        observations=torch.zeros(3, 4),
        states=torch.zeros(3, 4),
        actions=torch.zeros(3, 1),
        rewards=torch.zeros(3, 1),
        next_observations=next_obs,
        next_states=next_states,
        terminated=torch.zeros(3, 1, dtype=torch.bool),
        truncated=torch.tensor([[False], [True], [False]]),
        infos={"final_obs": (torch.tensor([1]), final_obs, final_states)},
        timestep=0,
        timesteps=10,
    )

    torch.testing.assert_close(captured["next_observations"][1], final_obs[0])
    torch.testing.assert_close(captured["next_observations"][0], torch.zeros(4))
    torch.testing.assert_close(captured["next_states"][1], final_states[0])
    torch.testing.assert_close(next_obs, torch.zeros(3, 4))


def test_shared_image_model_mirror_symmetry_is_odd_policy_and_even_value():
    import gymnasium as gym
    import numpy as np
    import torch
    from motrix_rl_skrl.config import SkrlCfg, SkrlModelsCfg, SkrlPolicyCfg, SkrlValueCfg
    from motrix_rl_skrl.torch.train.ppo import _shared_image_model

    obs_space = gym.spaces.Box(0.0, 20.0, (2, 96, 96), np.float32)
    act_space = gym.spaces.Box(-3.0, 3.0, (1,), np.float32)
    env = SimpleNamespace(
        observation_space=obs_space,
        state_space=obs_space,
        action_space=act_space,
        device=torch.device("cpu"),
    )
    rlcfg = SkrlCfg(
        models=SkrlModelsCfg(
            separate=False,
            shared_image_encoder=True,
            image_mirror_symmetry=True,
            policy=SkrlPolicyCfg(
                clip_actions=False,
                clip_log_std=True,
                initial_log_std=0.0,
                min_log_std=-20.0,
                max_log_std=2.0,
                reduction="sum",
                hiddens=[64],
                hidden_activation=["elu"],
            ),
            value=SkrlValueCfg(
                clip_actions=False,
                hiddens=[64],
                hidden_activation=["elu"],
            ),
        )
    )
    models = _shared_image_model(env, rlcfg)
    model = models["policy"]
    assert models["value"] is model
    model.eval()

    torch.manual_seed(0)
    img = torch.rand(4, 2, 96, 96)
    img_flip = torch.flip(img, dims=(-1,))
    img_sym = 0.5 * (img + img_flip)

    with torch.no_grad():
        mean_orig, _ = model.compute({"observations": img.flatten(1)}, role="policy")
        mean_flip, _ = model.compute({"observations": img_flip.flatten(1)}, role="policy")
        mean_sym, _ = model.compute({"observations": img_sym.flatten(1)}, role="policy")
        val_orig, _ = model.compute({"observations": img.flatten(1)}, role="value")
        val_flip, _ = model.compute({"observations": img_flip.flatten(1)}, role="value")

    torch.testing.assert_close(mean_orig, -mean_flip, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mean_sym, torch.zeros_like(mean_sym), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(val_orig, val_flip, atol=1e-5, rtol=1e-5)
