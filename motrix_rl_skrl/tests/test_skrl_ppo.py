# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from motrix_rl_skrl.ppo import SkrlPpoTrainerBase, add_runtime_config, ppo_memory_size

from motrix_env_core.rl.metrics import EpisodeMetricBatch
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


@pytest.mark.parametrize("entrypoint", ["train", "play"])
def test_trainer_resets_before_building_models(entrypoint: str) -> None:
    from contextlib import nullcontext
    from unittest.mock import Mock

    class StopAfterModel(Exception):
        pass

    env = Mock()
    env.reset.return_value = ("initial-observation", {})
    trainer = object.__new__(SkrlPpoTrainerBase)
    trainer._rlcfg = object()
    trainer._context = SimpleNamespace(run=None, seed=17, num_envs=2, play_num_envs=3)
    trainer._render = None
    trainer._set_seed = Mock()
    trainer._policy_context = lambda device: nullcontext()
    trainer._make_env = Mock(return_value=env)
    trainer._wrap_env = Mock(return_value=env)

    def make_model(env, cfg):
        env.reset.assert_called_once_with()
        raise StopAfterModel

    trainer._make_model = make_model
    with pytest.raises(StopAfterModel):
        if entrypoint == "train":
            trainer.train()
        else:
            trainer.play("policy.pt")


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
        run_dir="runs/dummy-env/skrl/torch/ppo/26-07-24_12-00-00-000000",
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
            run_dir="runs/dummy-env/skrl/torch/ppo/26-07-24_12-00-00-000000",
            logging=LoggingConfig(backend="tensorboard", interval=10),
            checkpoint=CheckpointConfig(interval=10),
        )


def test_skrl_torch_wrap_flattens_observations_and_restores_device():
    import torch
    from motrix_rl_skrl.torch.wrap import SkrlTorchEnvWrap

    step_state = SimpleNamespace(
        obs=SimpleNamespace(policy=torch.arange(16, dtype=torch.float32).reshape(4, 2, 2)),
        reward=torch.ones(4),
        terminated=torch.zeros(4, dtype=torch.bool),
        truncated=torch.tensor([False, True, False, True]),
        reward_terms={},
        process_metrics=lambda: {"step/value": 2.0},
        episode_metrics={"score": EpisodeMetricBatch(torch.tensor([3.0], dtype=torch.float64), torch.tensor([1]))},
    )

    wrap = object.__new__(SkrlTorchEnvWrap)

    def step(actions):
        assert torch.empty(0).device == actions.device == torch.device("cpu")
        return step_state

    wrap._env = SimpleNamespace(step=step, device=torch.device("cpu"), device_context=lambda: torch.device("cpu"))
    wrap._device = torch.device("cpu")

    actions = torch.zeros(4, 1)
    with torch.device("meta"):
        obs, _, _, truncated, infos = wrap.step(actions)
        assert torch.empty(0).device.type == "meta"
    assert infos["metrics"] == {"step/value": 2.0}
    assert infos["episode_metrics"] is step_state.episode_metrics
    assert infos["Reward"] is step_state.reward_terms
    torch.testing.assert_close(obs, step_state.obs.policy.flatten(1))
    torch.testing.assert_close(truncated, step_state.truncated[:, None])


@pytest.mark.parametrize("backend", ["torch", "jax"])
def test_skrl_wrap_forwards_borrowed_episode_metrics_only_on_step(backend):
    import torch

    from motrix_env_core.observations import EnvObs
    from motrix_env_core.rl.env import ArrayEnvState

    if backend == "jax":
        jnp = pytest.importorskip("jax.numpy")
        from motrix_rl_skrl.jax.wrap import SkrlJaxEnvWrap

        wrapper_type = SkrlJaxEnvWrap
        actions = jnp.zeros((2, 1), dtype=jnp.float32)
    else:
        from motrix_rl_skrl.torch.wrap import SkrlTorchEnvWrap

        wrapper_type = SkrlTorchEnvWrap
        actions = torch.zeros(2, 1)

    state = ArrayEnvState(
        obs=EnvObs({"policy": torch.zeros(2, 1)}),
        reward=torch.ones(2),
        terminated=torch.zeros(2, dtype=torch.bool),
        truncated=torch.zeros(2, dtype=torch.bool),
        episode_steps=torch.ones(2, dtype=torch.long),
        metrics={"step/value": 2.0},
        episode_metrics={
            "score": EpisodeMetricBatch(torch.tensor([7.0, 0.0], dtype=torch.float64), torch.tensor([1, 0]))
        },
        reward_terms={"alive": torch.ones(2)},
    )
    wrap = object.__new__(wrapper_type)
    wrap._env = SimpleNamespace(
        reset=lambda: state,
        step=lambda actions: state,
        device=torch.device("cpu"),
        device_context=lambda: torch.device("cpu"),
    )
    wrap._device = actions.device

    _, reset_infos = wrap.reset()
    assert reset_infos["metrics"] == {"step/value": 2.0}
    assert "episode_metrics" not in reset_infos
    first = wrap.step(actions)[-1]
    second = wrap.step(actions)[-1]
    assert first["metrics"] == {"step/value": 2.0}
    assert second["metrics"] == first["metrics"]
    assert first["episode_metrics"] is state.episode_metrics
    assert second["episode_metrics"] is state.episode_metrics
    assert first["Reward"] is state.reward_terms


@pytest.mark.parametrize("bootstrap,random_timesteps", [(False, 0), (True, 0), (True, 1)])
def test_ppo_record_transition_bootstraps_once_from_pre_action_value(bootstrap: bool, random_timesteps: int) -> None:
    import gymnasium as gym
    import numpy as np
    import torch
    import torch.nn as nn
    from motrix_rl_skrl.torch.train.ppo import PPO
    from skrl.memories.torch import RandomMemory
    from skrl.models.torch import DeterministicMixin, GaussianMixin, Model

    class ConstantPolicy(GaussianMixin, Model):
        def __init__(self, observation_space, state_space, action_space, device):
            Model.__init__(
                self,
                observation_space=observation_space,
                state_space=state_space,
                action_space=action_space,
                device=device,
            )
            GaussianMixin.__init__(self, clip_actions=False, clip_log_std=True)
            self.scale = nn.Parameter(torch.zeros(1))
            self.log_std_parameter = nn.Parameter(torch.zeros(self.num_actions))

        def compute(self, inputs, role):
            mean = inputs["observations"][:, : self.num_actions] * self.scale
            return mean, {"log_std": self.log_std_parameter}

    class SumStateValue(DeterministicMixin, Model):
        def __init__(self, observation_space, state_space, action_space, device):
            Model.__init__(
                self,
                observation_space=observation_space,
                state_space=state_space,
                action_space=action_space,
                device=device,
            )
            DeterministicMixin.__init__(self, clip_actions=False)
            self.dummy = nn.Parameter(torch.ones(1))

        def compute(self, inputs, role):
            return inputs["states"].sum(dim=-1, keepdim=True) * self.dummy, {}

    device = torch.device("cpu")
    obs_space = gym.spaces.Box(-100.0, 100.0, (4,), np.float32)
    act_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
    policy = ConstantPolicy(obs_space, obs_space, act_space, device)
    value = SumStateValue(obs_space, obs_space, act_space, device)
    memory = RandomMemory(memory_size=1, num_envs=3, device=device)

    cfg = {
        "discount_factor": 0.9,
        "time_limit_bootstrap": bootstrap,
        "random_timesteps": random_timesteps,
        "rewards_shaper": lambda rewards, timestep, timesteps: 2 * rewards,
        "learning_epochs": 1,
        "mini_batches": 1,
        "observation_preprocessor": None,
        "state_preprocessor": None,
        "value_preprocessor": None,
        "experiment": {"write_interval": 0, "checkpoint_interval": 0, "directory": ""},
    }

    agent = PPO(
        models={"policy": policy, "value": value},
        memory=memory,
        cfg=cfg,
        observation_space=obs_space,
        state_space=obs_space,
        action_space=act_space,
        device=device,
    )
    agent.init(trainer_cfg=None)
    agent.enable_training_mode(True)

    obs = torch.zeros(3, 4)
    states = torch.full((3, 4), 10.0)
    with torch.no_grad():
        actions, _ = agent.act(obs, states, timestep=0, timesteps=1)

    rewards = torch.tensor([[1.0], [2.0], [3.0]])
    next_obs = torch.ones(3, 4)
    next_states = torch.ones(3, 4)
    terminated = torch.tensor([[False], [False], [True]])
    # A simultaneous terminal signal must suppress the timeout bootstrap on row 2.
    truncated = torch.tensor([[False], [True], [True]])

    agent.record_transition(
        observations=obs,
        states=states,
        actions=actions,
        rewards=rewards,
        next_observations=next_obs,
        next_states=next_states,
        terminated=terminated,
        truncated=truncated,
        infos={},
        timestep=0,
        timesteps=1,
    )

    stored_rewards = memory.get_tensor_by_name("rewards").squeeze(0)
    # Shape the raw reward first. Only the pure timeout uses V(s_t)=40, never V(reset)=4.
    expected_rewards = torch.tensor([[2.0], [4.0 + (0.9 * 40.0 if bootstrap else 0.0)], [6.0]])
    torch.testing.assert_close(stored_rewards, expected_rewards)
    torch.testing.assert_close(rewards, torch.tensor([[1.0], [2.0], [3.0]]))
    if not random_timesteps:
        agent.update(timestep=0, timesteps=1)
        expected_returns = expected_rewards.clone()
        expected_returns[0] += 0.9 * 4.0
        torch.testing.assert_close(memory.get_tensor_by_name("returns").squeeze(0), expected_returns)
    torch.testing.assert_close(next_obs, torch.ones(3, 4))
    torch.testing.assert_close(next_states, torch.ones(3, 4))


def _make_vision_cfg(
    target: str,
    *,
    policy_hiddens: list[int] | None = None,
    policy_activations: list[str] | None = None,
    value_hiddens: list[int] | None = None,
    value_activations: list[str] | None = None,
):
    from motrix_rl_skrl.config import SkrlCfg, SkrlModelsCfg, SkrlPolicyCfg, SkrlValueCfg

    return SkrlCfg(
        models=SkrlModelsCfg(
            separate=False,
            factory={"_target_": target},
            policy=SkrlPolicyCfg(
                clip_actions=False,
                clip_log_std=True,
                initial_log_std=0.0,
                min_log_std=-20.0,
                max_log_std=2.0,
                reduction="sum",
                hiddens=policy_hiddens or [64],
                hidden_activation=policy_activations or ["elu"],
            ),
            value=SkrlValueCfg(
                clip_actions=False,
                hiddens=value_hiddens or [64],
                hidden_activation=value_activations or ["elu"],
            ),
        )
    )


def test_trainer_instantiates_generic_shared_image_model_with_independent_heads():
    import gymnasium as gym
    import numpy as np
    import torch
    import torch.nn as nn
    from motrix_rl_skrl.torch.models import SharedImageModel
    from motrix_rl_skrl.torch.train.ppo import Trainer

    obs_space = gym.spaces.Box(0.0, 20.0, (2, 96, 96), np.float32)
    act_space = gym.spaces.Box(-3.0, 3.0, (4,), np.float32)
    env = SimpleNamespace(
        observation_space=obs_space,
        state_space=obs_space,
        action_space=act_space,
        device=torch.device("cpu"),
    )
    rlcfg = _make_vision_cfg(
        "motrix_rl_skrl.torch.models.make_shared_image_models",
        policy_hiddens=[64, 32],
        policy_activations=["elu", "relu"],
        value_hiddens=[48],
        value_activations=["tanh"],
    )

    trainer = object.__new__(Trainer)
    models = trainer._make_model(env, rlcfg)
    model = models["policy"]
    assert models["value"] is model
    assert type(model) is SharedImageModel
    assert isinstance(model.policy_net[0], nn.Linear) and model.policy_net[0].out_features == 64
    assert isinstance(model.policy_net[1], nn.ELU)
    assert isinstance(model.policy_net[2], nn.Linear) and model.policy_net[2].out_features == 32
    assert isinstance(model.policy_net[3], nn.ReLU)
    assert model.mean_layer.in_features == 32 and model.mean_layer.out_features == 4
    assert isinstance(model.value_net[0], nn.Linear) and model.value_net[0].out_features == 48
    assert isinstance(model.value_net[1], nn.Tanh)
    assert model.value_layer.in_features == 48 and model.value_layer.out_features == 1

    model.eval()
    torch.manual_seed(0)
    img = torch.rand(2, 2, 96, 96)
    img_flip = torch.flip(img, dims=(-1,))
    with torch.no_grad():
        mean_orig, _ = model.compute({"observations": img.flatten(1)}, role="policy")
        mean_flip, _ = model.compute({"observations": img_flip.flatten(1)}, role="policy")
    assert mean_orig.shape == (2, 4)
    assert not torch.allclose(mean_orig, -mean_flip, atol=1e-4, rtol=1e-4)


def test_horizontal_flip_odd_action_image_model_is_odd_policy_and_even_value():
    import gymnasium as gym
    import numpy as np
    import torch
    from motrix_rl_skrl.torch.models import HorizontalFlipOddActionImageModel
    from motrix_rl_skrl.torch.train.ppo import Trainer

    obs_space = gym.spaces.Box(0.0, 20.0, (2, 96, 96), np.float32)
    act_space = gym.spaces.Box(-3.0, 3.0, (1,), np.float32)
    env = SimpleNamespace(
        observation_space=obs_space,
        state_space=obs_space,
        action_space=act_space,
        device=torch.device("cpu"),
    )
    rlcfg = _make_vision_cfg("motrix_rl_skrl.torch.models.make_horizontal_flip_odd_action_image_models")

    trainer = object.__new__(Trainer)
    models = trainer._make_model(env, rlcfg)
    model = models["policy"]
    assert models["value"] is model
    assert isinstance(model, HorizontalFlipOddActionImageModel)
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


def test_horizontal_flip_odd_action_image_model_rejects_multi_action_space():
    import gymnasium as gym
    import numpy as np
    import torch
    from hydra.errors import InstantiationException
    from motrix_rl_skrl.torch.train.ppo import Trainer

    obs_space = gym.spaces.Box(0.0, 20.0, (2, 96, 96), np.float32)
    act_space = gym.spaces.Box(-3.0, 3.0, (2,), np.float32)
    env = SimpleNamespace(
        observation_space=obs_space,
        state_space=obs_space,
        action_space=act_space,
        device=torch.device("cpu"),
    )
    rlcfg = _make_vision_cfg("motrix_rl_skrl.torch.models.make_horizontal_flip_odd_action_image_models")

    trainer = object.__new__(Trainer)
    with pytest.raises(InstantiationException, match="1D action space") as exc_info:
        trainer._make_model(env, rlcfg)
    assert isinstance(exc_info.value.__cause__, ValueError)


def _dummy_minimal_model_factory(observation_space, state_space, action_space, device, tag: str = "default"):
    return {"policy": (observation_space, action_space, device, tag), "value": (state_space, device, tag)}


def test_instantiate_models_supports_minimal_factory_and_validates_contract():
    from motrix_rl_skrl.ppo import instantiate_models

    models = instantiate_models(
        {"_target_": f"{__name__}._dummy_minimal_model_factory", "tag": "custom"},
        observation_space="obs",
        state_space="state",
        action_space="act",
        device="cpu",
        models_cfg=SimpleNamespace(),
    )
    assert models == {"policy": ("obs", "act", "cpu", "custom"), "value": ("state", "cpu", "custom")}

    with pytest.raises(ValueError, match="_target_"):
        instantiate_models(
            {},
            observation_space="obs",
            state_space="state",
            action_space="act",
            device="cpu",
        )

    with pytest.raises(TypeError, match="'policy' and 'value'"):
        instantiate_models(
            {"_target_": "builtins.dict"},
            observation_space="obs",
            state_space="state",
            action_space="act",
            device="cpu",
        )


@pytest.mark.parametrize(
    "target",
    [
        "motrix_rl_skrl.torch.models.make_shared_image_models",
        "motrix_rl_skrl.torch.models.make_horizontal_flip_odd_action_image_models",
    ],
)
def test_vision_models_feature_cache_contract(target):
    import gymnasium as gym
    import numpy as np
    import torch
    from motrix_rl_skrl.torch.train.ppo import Trainer

    obs_space = gym.spaces.Box(0.0, 20.0, (2, 96, 96), np.float32)
    act_space = gym.spaces.Box(-3.0, 3.0, (1,), np.float32)
    env = SimpleNamespace(
        observation_space=obs_space,
        state_space=obs_space,
        action_space=act_space,
        device=torch.device("cpu"),
    )
    rlcfg = _make_vision_cfg(target)

    trainer = object.__new__(Trainer)
    model = trainer._make_model(env, rlcfg)["policy"]
    model.train()

    encode_calls = 0
    original_encode = model._encode_obs

    def counting_encode(obs: torch.Tensor) -> torch.Tensor:
        nonlocal encode_calls
        encode_calls += 1
        return original_encode(obs)

    model._encode_obs = counting_encode

    torch.manual_seed(0)
    batch_a = torch.zeros(3, 2 * 96 * 96)
    batch_b = torch.rand(3, 2 * 96 * 96) * 5.0 + 1.0

    with torch.no_grad():
        val_a, _ = model.compute({"observations": batch_a}, role="value")
        val_b_direct, _ = model.compute({"observations": batch_b}, role="value")

        # 1. Paired policy(A) -> value(A.clone()) in same mode reuses cached features once.
        encode_calls = 0
        model.compute({"observations": batch_a}, role="policy")
        val_a_paired, _ = model.compute({"observations": batch_a.clone()}, role="value")
        assert encode_calls == 1
        torch.testing.assert_close(val_a_paired, val_a)

        # 2. Second value call consumes no cache and re-encodes.
        val_a_second, _ = model.compute({"observations": batch_a.clone()}, role="value")
        assert encode_calls == 2
        torch.testing.assert_close(val_a_second, val_a)

        # 3. Same-shape different batch B after policy(A) never reuses A's features.
        encode_calls = 0
        model.compute({"observations": batch_a}, role="policy")
        val_b_after_policy, _ = model.compute({"observations": batch_b}, role="value")
        assert encode_calls == 2
        torch.testing.assert_close(val_b_after_policy, val_b_direct)
        assert not torch.allclose(val_a, val_b_direct)

        # 4. Explicit states=B overrides observations=A on value call.
        encode_calls = 0
        model.compute({"observations": batch_a}, role="policy")
        val_from_states, _ = model.compute({"observations": batch_a, "states": batch_b}, role="value")
        assert encode_calls == 2
        torch.testing.assert_close(val_from_states, val_b_direct)

        # 5. In-place mutation of cached tensor invalidates the cache via _version.
        mutable = batch_a.clone()
        encode_calls = 0
        model.compute({"observations": mutable}, role="policy")
        mutable.copy_(batch_b)
        val_mutated, _ = model.compute({"observations": mutable}, role="value")
        assert encode_calls == 2
        torch.testing.assert_close(val_mutated, val_b_direct)

    # 6. Cache populated under no_grad is not reused when value needs gradients.
    encode_calls = 0
    with torch.no_grad():
        model.compute({"observations": batch_b}, role="policy")
    model.zero_grad()
    val_with_grad, _ = model.compute({"observations": batch_b}, role="value")
    assert encode_calls == 2
    val_with_grad.sum().backward()
    assert model.encoder[0].weight.grad is not None


def test_skrl_ppo_base_config_supports_model_factory_and_disabled_preprocessors():
    from pathlib import Path

    from motrix_rl_skrl.config import SkrlCfg
    from omegaconf import OmegaConf

    repo_root = Path(__file__).resolve().parents[2]
    base_cfg = OmegaConf.load(repo_root / "motrix_rl/src/motrix_rl/configs/algo_base/skrl.ppo.yaml")
    base_cfg = OmegaConf.create({k: v for k, v in base_cfg.items() if k != "defaults"})
    override = OmegaConf.create(
        {
            "models": {
                "factory": {
                    "_target_": "motrix_rl_skrl.torch.models.make_horizontal_flip_odd_action_image_models",
                }
            },
            "agent": {
                "observation_preprocessor": None,
                "state_preprocessor": None,
            },
        }
    )
    merged = OmegaConf.merge(OmegaConf.structured(SkrlCfg), base_cfg, override)
    algo = OmegaConf.to_object(merged)

    assert isinstance(algo, SkrlCfg)
    assert algo.models.factory == {
        "_target_": "motrix_rl_skrl.torch.models.make_horizontal_flip_odd_action_image_models"
    }
    assert algo.agent.observation_preprocessor is None
    assert algo.agent.state_preprocessor is None
    assert algo.agent.value_preprocessor == "RunningStandardScaler"
