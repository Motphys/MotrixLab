# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Update-gating and timing-helpers tests for the FastSAC agent/learner."""

from types import SimpleNamespace


def _tiny_agent_cfg(**overrides):
    """Minimal valid FastSacAgentCfg namespace for a real (tiny) CUDA agent."""
    values = dict(
        actor_hidden_dim=16,
        critic_hidden_dim=16,
        num_q_networks=2,
        actor_learning_rate=1e-3,
        critic_learning_rate=1e-3,
        alpha_learning_rate=1e-3,
        weight_decay=0.0,
        max_grad_norm=0.0,
        use_layer_norm=False,
        use_tanh=True,
        log_std_max=0.0,
        log_std_min=-5.0,
        num_atoms=5,
        v_min=-20.0,
        v_max=20.0,
        gamma=0.97,
        tau=0.125,
        alpha_init=0.001,
        use_autotune=True,
        target_entropy_ratio=0.0,
        buffer_size=64,
        num_steps=1,
        batch_size=8,
        learning_starts=1,
        policy_frequency=4,
        num_updates=4,
        obs_normalization=True,
        compile=True,
        amp=True,
        amp_dtype="bf16",
        device=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_terminal_critic_target_ignores_simultaneous_truncation() -> None:
    import torch
    from motrix_rl_builtin.fastsac.agent import FastSacAgent

    agent = FastSacAgent(
        obs_dim=5,
        critic_obs_dim=7,
        act_dim=3,
        num_envs=2,
        cfg=_tiny_agent_cfg(amp=False, compile=False),
        device=torch.device("cpu"),
    )
    batch = {
        "critic_obs": torch.zeros(2, 7),
        "actions": torch.zeros(2, 3),
        "next_obs": torch.ones(2, 5),
        "next_critic_obs": torch.ones(2, 7),
        "rewards": torch.tensor([1.0, 2.0]),
        "effective_n_steps": torch.ones(2),
        "dones": torch.ones(2, dtype=torch.long),
        "truncations": torch.tensor([0, 1]),
    }
    _, _, maximum, minimum = agent._critic_backward(batch)
    torch.testing.assert_close(maximum, torch.tensor(2.0))
    torch.testing.assert_close(minimum, torch.tensor(1.0))


def test_policy_frequency_gating_spans_update_calls() -> None:
    """Actor updates exactly every policy_frequency-th gradient step, across calls.

    Gating reads the persistent ``update_idx`` counter, so the actor/Q ratio is
    exactly ``1 / policy_frequency`` across update() calls, not just within one
    (e.g. frequency 2: 4 steps -> 2 actor calls, 3 steps -> 1).
    """
    import torch
    from motrix_rl_builtin.fastsac.agent import FastSacAgent

    n_env, obs, cri, act = 8, 5, 7, 3
    agent = FastSacAgent(
        obs_dim=obs,
        critic_obs_dim=cri,
        act_dim=act,
        num_envs=n_env,
        cfg=_tiny_agent_cfg(policy_frequency=2, amp=False, compile=False),
        device=torch.device("cpu"),
    )
    for _ in range(4):
        agent.rb.extend(
            torch.randn(n_env, obs),
            torch.randn(n_env, cri),
            torch.randn(n_env, act),
            torch.randn(n_env),
            torch.zeros(n_env, dtype=torch.long),
            torch.zeros(n_env, dtype=torch.long),
        )
    agent._update_main = lambda b: None
    actor_calls: list[int] = []
    agent._update_pol = lambda b: actor_calls.append(1)

    agent.update(4)  # update_idx 0 -> 4: actor gates at steps 0, 2
    assert len(actor_calls) == 2
    agent.update(4)  # update_idx 4 -> 8: actor gates at steps 4, 6
    assert len(actor_calls) == 4
    agent.update(3)  # update_idx 8 -> 11: actor gates at steps 8, 10
    assert len(actor_calls) == 6
    assert agent.update_idx == 11


def test_learner_timing_payload_preserves_explicit_and_unknown_parent_durations() -> None:
    from queue import Queue

    from motrix_rl_builtin.fastsac.async_impl.stats import (
        AsyncTrainingStatsAggregator,
        AsyncTrainingStatsSource,
        metric_values,
    )

    from motrix_env_core.metrics import CollectedMetrics
    from motrix_rl.log.collector_stats import CollectorStats
    from motrix_rl.log.timing import TimingReport, TimingScope

    timings = TimingReport(
        (
            TimingScope(
                "learner",
                0.010,
                1,
                (
                    TimingScope(
                        "update",
                        0.009,
                        1,
                        (
                            TimingScope("critic", 0.006, 1, (TimingScope("backward", 0.004, 1),)),
                            TimingScope("actor", 0.005, 1, (TimingScope("forward", 0.005, 1),)),
                        ),
                    ),
                ),
            ),
        )
    )
    source = AsyncTrainingStatsSource(
        collector_data_queues=[],
        learner_data_queue=Queue(),
        control=SimpleNamespace(collector_steps=1),
        num_envs=1,
        num_collectors=1,
        num_learners=1,
        num_iterations=2,
        resume_step=0,
        per_collector_stats={
            0: CollectorStats(
                collector_id=0,
                mean_return=None,
                mean_episode_length=None,
                episodes=0,
                reward_terms={},
                env_metrics=CollectedMetrics(),
                diagnostics={"policy_lag": 0.0},
                timings=TimingReport(),
            )
        },
        learner_payloads={
            0: {
                "rank": 0,
                "training_started": True,
                "updates": 1,
                "learn_ms": 10.0,
                "learn_pct": 50.0,
                "learner_timing": timings,
                "buffer_size": 1,
                "buffer_capacity": 2,
                "metrics": None,
            }
        },
    )

    import copy

    before = copy.deepcopy(source.learner_payloads)
    expected = metric_values(
        source, iteration=1, warming=False, updates=1, updates_per_second=None, publishes_per_iteration=None
    )
    assert (
        metric_values(
            source, iteration=1, warming=False, updates=1, updates_per_second=None, publishes_per_iteration=None
        )
        == expected
    )
    assert source.learner_payloads == before
    source.learner_data_queue.put(source.learner_payloads[0])
    aggregator = AsyncTrainingStatsAggregator(learning_starts=0)
    sample = aggregator.collect(source)
    assert sample is not None
    assert sample.timings == timings
    # A cached observation must never count as another timing sample.
    assert aggregator.collect(source).timings == TimingReport()
