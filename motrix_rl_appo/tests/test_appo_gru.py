# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import os
from copy import deepcopy

import pytest
import torch
from motrix_rl_appo.config import AlgorithmCfg, AppoCfg, NetworkCfg
from motrix_rl_appo.learner import APPOLearner
from motrix_rl_appo.networks import Actor, RecurrentActor, build_actor


@pytest.mark.parametrize(
    "resets",
    [
        [],
        [(1, 0)],
        [(0, 0), (1, 0), (1, 2)],
        # The reset on the last step only clears live memory; it cuts no replayed transition.
        [(t, 0) for t in range(5)],
        # Dense resets: every lane restarts at t=0, and interleaved lanes restart on most steps.
        [(0, lane) for lane in range(3)],
        [(0, 0), (0, 2), (1, 1), (2, 0), (3, 2), (4, 1), (5, 0)],
    ],
)
def test_sequence_matches_steps_and_gradients(resets: list[tuple[int, int]]) -> None:
    torch.manual_seed(3)
    actor = build_actor(NetworkCfg(hidden_dims=[8], gru_hidden_dim=5), 3, 2).double()
    obs = torch.randn(6, 3, 3, dtype=torch.float64, requires_grad=True)
    initial = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)
    done = torch.zeros(6, 3, dtype=torch.bool)
    for t, lane in resets:
        done[t, lane] = True
    means = actor.sequence_params(obs, initial, done)[0]
    hidden = initial
    expected = []
    for frame, mask in zip(obs, done, strict=True):
        value, hidden = actor.mean_step(frame, hidden)
        expected.append(value)
        hidden = hidden.masked_fill(mask[:, None], 0.0)
    reference = torch.stack(expected)
    torch.testing.assert_close(means, reference)
    params = (obs, initial, *actor.gru.parameters(), *actor.mlp.parameters())
    grad = torch.randn_like(means)
    actual = torch.autograd.grad(means, params, grad)
    target = torch.autograd.grad(reference, params, grad)
    for a, b in zip(actual, target, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("dependent_std", [False, True])
def test_gru_replays_behaviour_across_resets_and_learns_from_whole_lanes(dependent_std: bool) -> None:
    torch.manual_seed(9)
    cfg = AppoCfg(
        actor=NetworkCfg(
            hidden_dims=[8],
            gru_hidden_dim=5,
            state_dependent_std=dependent_std,
            std_range=(0.2, 50.0) if dependent_std else None,
        ),
        critic=NetworkCfg(hidden_dims=[8]),
        algorithm=AlgorithmCfg(num_learning_epochs=2, num_mini_batches=2, target_update_interval=2),
    )
    learner = APPOLearner(cfg, 3, 4, 2, "cpu")
    obs = torch.randn(4, 3, 3)
    initial = torch.randn(3, 5)
    dones = torch.eye(4, 3, dtype=torch.bool)
    actions, logps = [], []
    hidden = initial.clone()
    with torch.no_grad():
        for frame, done in zip(obs, dones, strict=True):
            action, logp, hidden, _ = learner.actor.sample_step(frame, hidden)
            actions.append(action)
            logps.append(logp)
            hidden[done] = 0
    batch = dict(
        obs=obs,
        actions=torch.stack(actions),
        behaviour_logp=torch.stack(logps),
        initial_hidden=initial,
        dones=dones,
        rewards=torch.randn(4, 3),
        critic_obs=torch.randn(4, 3, 4),
        last_critic_obs=torch.randn(3, 4),
    )
    prepared = learner.process(batch)
    torch.testing.assert_close(prepared.target_logp, batch["behaviour_logp"])
    assert prepared.returns.shape == (4, 3)
    before = learner.actor.gru.weight_hh_l0.detach().clone()
    stats = learner.update(batch)
    assert torch.isfinite(torch.tensor(list(stats.values()))).all()
    assert not torch.equal(before, learner.actor.gru.weight_hh_l0)
    torch.testing.assert_close(learner.target_actor.gru.weight_hh_l0, before)
    assert learner.global_step == 12
    restored = APPOLearner(cfg, 3, 4, 2, "cpu")
    restored.load_state_dict(learner.state_dict())
    torch.testing.assert_close(restored.process(batch).old_mean, learner.process(batch).old_mean)
    torch.testing.assert_close(restored.process(batch).target_logp, prepared.target_logp)
    cfg.algorithm.num_mini_batches = 4
    with pytest.raises(ValueError, match="environments"):
        learner.update(batch)


def test_invalid_gru_config_rejected() -> None:
    with pytest.raises(ValueError, match="actor"):
        AppoCfg(critic=NetworkCfg(gru_hidden_dim=8))
    with pytest.raises(ValueError, match="nonnegative"):
        NetworkCfg(gru_hidden_dim=-1)


def test_actor_class_is_selected_by_the_factory_and_memory_free_calls_are_rejected() -> None:
    feed_forward = build_actor(NetworkCfg(hidden_dims=[8]), 3, 2)
    recurrent = build_actor(NetworkCfg(hidden_dims=[8], gru_hidden_dim=5), 3, 2)

    assert type(feed_forward) is Actor and not feed_forward.is_recurrent and feed_forward.memory_size == 0
    assert type(recurrent) is RecurrentActor and recurrent.is_recurrent and recurrent.memory_size == 5
    # Both classes share one checkpoint layout for the head and the scale parameter.
    assert {"mlp.0.weight", "log_std"} <= set(feed_forward.state_dict()) & set(recurrent.state_dict())
    assert "gru.weight_ih_l0" in recurrent.state_dict()
    for memory_free in (recurrent.mean, recurrent.sample, recurrent.distribution_params, recurrent.forward):
        with pytest.raises(ValueError, match="needs the memory"):
            memory_free(torch.zeros(2, 3))


def test_recurrent_actor_rejects_a_zero_memory_width() -> None:
    with pytest.raises(ValueError, match="positive gru_hidden_dim"):
        RecurrentActor(NetworkCfg(hidden_dims=[8]), 3, 2)


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("APPO_TEST_CUDA") != "1" or not torch.cuda.is_available(), reason="opt-in CUDA")
@pytest.mark.parametrize("dependent_std", [False, True])
def test_cuda_snapshot_replay_matches_bptt_without_mutating_memory(dependent_std: bool) -> None:
    torch.manual_seed(43)
    actor = build_actor(NetworkCfg(hidden_dims=[16], gru_hidden_dim=16, state_dependent_std=dependent_std), 5, 3).cuda()
    lanes = 1031  # Two full replay tiles and a partial tail.
    obs = torch.randn(lanes, 8, 5, device="cuda").transpose(0, 1)
    initial = torch.randn(lanes, 16, device="cuda")
    saved = initial.clone()
    dones = torch.zeros(8, lanes, device="cuda", dtype=torch.bool)
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for count in (0, 3, lanes, 7 * lanes):
            dones.zero_()
            dones.view(-1)[torch.randperm(7 * lanes, device="cuda")[:count]] = True
            dones[-1] = True
            expected = actor.sequence_params(obs, initial, dones)
            with torch.no_grad():
                actual = actor.sequence_params(obs, initial, dones)
            torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
            torch.testing.assert_close(initial, saved, atol=0, rtol=0)


@pytest.mark.integration
@pytest.mark.skipif(os.environ.get("APPO_TEST_CUDA") != "1" or not torch.cuda.is_available(), reason="opt-in CUDA")
@pytest.mark.parametrize("execution", ["compile", "cuda_graph"])
def test_gru_updates_match_eager_across_boundaries_and_checkpoint(execution: str) -> None:
    def make(mode: str) -> APPOLearner:
        cfg = AppoCfg(
            actor=NetworkCfg(hidden_dims=[16], gru_hidden_dim=16),
            critic=NetworkCfg(hidden_dims=[16]),
            algorithm=AlgorithmCfg(
                execution=mode,
                fused_optimizer=True,
                num_mini_batches=2,
                num_learning_epochs=2,
                schedule="fixed",
                separate_grad_clip=True,
            ),
        )
        return APPOLearner(cfg, 5, 7, 3, "cuda")

    torch.manual_seed(5)
    eager, accelerated = make("eager"), make(execution)
    accelerated.load_state_dict(eager.state_dict())
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        for index, resets in enumerate(([], [0], list(range(7)), [1, 3], [])):
            obs = torch.randn(8, 6, 5, device="cuda")
            hidden = torch.randn(6, 16, device="cuda")
            dones = torch.zeros(8, 6, dtype=torch.bool, device="cuda")
            dones[resets, :] = True
            dones[-1] = True
            if index == 3:
                # Loading replaces optimizer storage and invalidates captured pointers.
                accelerated.load_state_dict(deepcopy(eager.state_dict()))
                dones[:, 1:] = False
            with torch.no_grad():
                mean, std = eager.actor.sequence_params(obs, hidden, dones)
                distribution = torch.distributions.Normal(mean, std)
                actions = distribution.sample()
            data = dict(
                obs=obs,
                critic_obs=torch.randn(8, 6, 7, device="cuda"),
                last_critic_obs=torch.randn(6, 7, device="cuda"),
                initial_hidden=hidden,
                dones=dones,
                actions=actions,
                behaviour_logp=distribution.log_prob(actions).sum(-1),
                rewards=torch.randn(8, 6, device="cuda"),
            )
            rng = torch.cuda.get_rng_state()
            expected = eager.update(data)
            expected_rng = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(rng)
            actual = accelerated.update(data)
            assert torch.equal(torch.cuda.get_rng_state(), expected_rng)
            assert actual == pytest.approx(expected, abs=3e-5, rel=3e-4)
            for key in ("actor", "critic", "target_actor", "optimizer"):
                torch.testing.assert_close(accelerated.state_dict()[key], eager.state_dict()[key], atol=3e-6, rtol=3e-5)
