# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable

import pytest
import torch
from motrix_rl_appo.config import AlgorithmCfg, AppoCfg, NetworkCfg
from motrix_rl_appo.execution import SamplingExecution
from motrix_rl_appo.networks import EmpiricalNormalization, build_actor, build_critic
from torch.distributions import Normal


def test_pooled_moments_include_between_batch_variance() -> None:
    normalizer = EmpiricalNormalization(2)
    samples = torch.tensor([[1.0, 5.0], [3.0, 7.0], [10.0, 1.0], [14.0, 3.0], [20.0, 9.0]])
    normalizer.update(samples[:2])
    normalizer.update(samples[2:])
    torch.testing.assert_close(normalizer._mean[0], samples.mean(0))
    torch.testing.assert_close(normalizer._var[0], samples.var(0, correction=0))
    torch.testing.assert_close(
        normalizer(samples), (samples - samples.mean(0)) / (samples.std(0, correction=0) + normalizer.epsilon)
    )
    normalizer(samples)
    assert normalizer.count.item() == len(samples)


def test_tensor_sampling_preserves_gaussian_moments_and_detached_actions() -> None:
    torch.manual_seed(23)
    actor = build_actor(NetworkCfg(hidden_dims=[8]), 3, 2)
    obs = torch.zeros(32768, 3)
    actions, logp, sampled_mean = actor.sample(obs)
    torch.testing.assert_close(sampled_mean, actor.mean(obs))
    distribution = Normal(actor.mean(obs), actor.log_std.clamp(-20, 2).exp())
    standardized = (actions - distribution.mean.detach()) / distribution.stddev.detach()
    torch.testing.assert_close(standardized.mean(0), torch.zeros(2), atol=0.025, rtol=0)
    torch.testing.assert_close(standardized.var(0), torch.ones(2), atol=0.035, rtol=0)
    torch.testing.assert_close(logp, distribution.log_prob(actions).sum(-1))
    assert not actions.requires_grad
    assert logp.requires_grad


@pytest.mark.integration
@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_compiled_sample_restores_rng_and_reads_updated_weights(device: str) -> None:
    if device != "cpu":
        available = torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()
        if not available:
            pytest.skip(f"{device} unavailable")
    random = torch if device == "cpu" else (torch.cuda if device == "cuda" else torch.mps)
    actor = build_actor(NetworkCfg(hidden_dims=[8]), 3, 2).to(device)
    obs = torch.zeros(64, 3, device=device)
    sample = torch.compile(actor.sample, fullgraph=True)
    with torch.no_grad():
        sample(obs)  # Compilation/warmup is not part of the RNG round trip.
        rng = random.get_rng_state()
        actions, logp, _ = sample(obs)
        end_rng = random.get_rng_state()
        random.set_rng_state(rng)
        restored_actions, restored_logp, _ = sample(obs)
        torch.testing.assert_close(restored_actions, actions, rtol=0, atol=0)
        torch.testing.assert_close(restored_logp, logp, rtol=0, atol=0)
        assert torch.equal(random.get_rng_state(), end_rng)
        torch.testing.assert_close(
            logp,
            Normal(actor.mean(obs), actor.log_std.clamp(-20, 2).exp()).log_prob(actions).sum(-1),
            rtol=1e-4,
            atol=1e-4,
        )
        actor.mlp[-1].bias.add_(1)
        random.set_rng_state(rng)
        updated_actions, _, _ = sample(obs)
        torch.testing.assert_close(updated_actions, actions + 1, rtol=1e-5, atol=1e-5)


@pytest.mark.integration
def test_captured_sample_advances_rng_and_reads_updated_snapshot() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = torch.device("cuda:0")
    actor = build_actor(NetworkCfg(hidden_dims=[8]), 3, 2).to(device).eval()
    sample = SamplingExecution(actor, "cuda_graph", device)
    obs = torch.randn(64, 3, device=device)
    with torch.no_grad():
        initial_mean = actor.mean(obs).clone()
        rng = torch.cuda.get_rng_state(device)
        actions, logp, _ = sample(obs)
        actions, logp = actions.clone(), logp.clone()
        end_rng = torch.cuda.get_rng_state(device)
        assert not torch.equal(rng, end_rng)
        torch.cuda.set_rng_state(rng, device)
        repeated, repeated_logp, _ = sample(obs)
        torch.testing.assert_close(repeated, actions, rtol=0, atol=0)
        torch.testing.assert_close(repeated_logp, logp, rtol=0, atol=0)
        assert torch.equal(end_rng, torch.cuda.get_rng_state(device))
        next_actions, _, _ = sample(obs)
        assert not torch.equal(next_actions, actions)
        actor.mlp[-1].bias.add_(1)
        actor.obs_normalizer.update(torch.randn(128, 3, device=device) + 2)
        updated_mean = actor.mean(obs)
        torch.cuda.set_rng_state(rng, device)
        updated, updated_logp, sampled_mean = sample(obs)
        torch.testing.assert_close(sampled_mean, updated_mean, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(
            updated_logp,
            Normal(updated_mean, actor.log_std.clamp(-20, 2).exp()).log_prob(updated).sum(-1),
            rtol=1e-4,
            atol=1e-4,
        )
        torch.testing.assert_close(updated - updated_mean, actions - initial_mean, rtol=1e-4, atol=1e-5)
        assert not torch.equal(updated, actions)


def test_scalar_std_is_direct_and_stays_positive_after_projection() -> None:
    actor = build_actor(NetworkCfg(hidden_dims=[8], std_type="scalar", init_noise_std=0.4), 3, 2)
    torch.testing.assert_close(actor.std, torch.full((2,), 0.4))
    with torch.no_grad():
        actor.std.copy_(torch.tensor([-0.1, 0.7]))
    actor.project_std()
    assert actor.std[0] > 0
    assert actor.std[1].item() == pytest.approx(0.7)
    actor.distribution_params(torch.zeros(1, 3))[1].sum().backward()
    torch.testing.assert_close(actor.std.grad, torch.ones(2))


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_global_std_can_recover_from_both_configured_bounds(std_type: str) -> None:
    cfg = NetworkCfg(hidden_dims=[], std_type=std_type, std_range=(0.25, 1.25))
    actor = build_actor(cfg, 1, 2)
    obs = torch.zeros(1, 1)
    optimizer = torch.optim.SGD(actor.parameters(), lr=1.0)
    _, std = actor.distribution_params(obs)
    (10 * (std[0] - std[1])).backward()
    optimizer.step()
    actor.project_std()
    _, bounded = actor.distribution_params(obs)
    torch.testing.assert_close(bounded, torch.tensor([0.25, 1.25]))

    # A forward-only clamp would leave the parameters stuck outside gradient support.
    optimizer.zero_grad()
    (0.1 * (bounded[1] - bounded[0])).backward()
    optimizer.step()
    actor.project_std()
    _, recovered = actor.distribution_params(obs)
    assert ((recovered > 0.25) & (recovered < 1.25)).all()


@pytest.mark.parametrize("std_type", ["scalar", "log"])
def test_observation_dependent_std_is_initialized_and_bounded(std_type: str) -> None:
    cfg = NetworkCfg(
        hidden_dims=[], normalize_observations=False, std_type=std_type, state_dependent_std=True, std_range=(0.2, 1.5)
    )
    actor = build_actor(cfg, 1, 2)
    obs = torch.tensor([[[-10.0], [0.0], [10.0]]])
    mean, std = actor.distribution_params(obs)
    torch.testing.assert_close(std, torch.full_like(mean, 0.5))
    with torch.no_grad():
        actor.mlp[-1].weight[2:, 0].fill_(1.0)
    actions, logp, sampled_mean = actor.sample(obs)
    torch.testing.assert_close(sampled_mean, actor.mean(obs))
    expected = torch.tensor([0.2, 0.5, 1.5]).view(1, 3, 1).expand_as(mean)
    torch.testing.assert_close(actor.distribution_params(obs)[1], expected)
    torch.testing.assert_close(actor(obs), mean)
    torch.testing.assert_close(logp, Normal(mean, expected).log_prob(actions).sum(-1))


def test_policy_logp_and_time_major_shapes() -> None:
    cfg = NetworkCfg(hidden_dims=[8])
    actor = build_actor(cfg, 3, 2)
    obs = torch.randn(4, 5, 3)
    actions, logp, sampled_mean = actor.sample(obs)
    torch.testing.assert_close(sampled_mean, actor.mean(obs))
    assert actions.shape == (4, 5, 2)
    assert logp.shape == (4, 5)
    torch.testing.assert_close(
        Normal(actor.mean(obs), actor.log_std.clamp(-20, 2).exp()).log_prob(actions).sum(-1), logp
    )
    assert build_critic(cfg, 3)(obs).shape == (4, 5)
    with torch.no_grad():
        actor.log_std.fill_(-100)
    assert (Normal(actor.mean(obs), actor.log_std.clamp(-20, 2).exp()).scale > 0).all()


@pytest.mark.parametrize(
    "factory",
    [
        lambda: NetworkCfg(init_noise_std=0),
        lambda: NetworkCfg(std_type="invalid"),
        lambda: NetworkCfg(std_range=(0.0, 1.0)),
        lambda: NetworkCfg(std_range=(0.6, 1.0)),
        lambda: NetworkCfg(std_range=(0.1, float("inf"))),
        lambda: NetworkCfg(hidden_dims=[0]),
        lambda: NetworkCfg(activation="invalid"),
        lambda: AlgorithmCfg(gamma=1.1),
        lambda: AlgorithmCfg(target_update_interval=0),
        lambda: AppoCfg(queue_chunks=0),
    ],
)
def test_invalid_config_rejected(factory: Callable[[], NetworkCfg | AlgorithmCfg | AppoCfg]) -> None:
    with pytest.raises(ValueError):
        factory()
