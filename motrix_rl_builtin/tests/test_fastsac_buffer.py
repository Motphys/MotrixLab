# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Behavioral contract tests for the FastSAC replay buffer.

The buffer shares observation storage across time steps (``next_obs`` of step
``t`` normally uses the stored observation of step ``t + 1``). These tests verify sampled
transitions against an independently computed ground truth: n-step returns,
effective step counts, terminal flags and next observations must match the
original transition sequence even after the ring has wrapped several times.
"""

from unittest import mock

import pytest
import torch
from motrix_rl_builtin.fastsac.buffer import EmpiricalNormalization, SimpleReplayBuffer

N_ENV = 3
N_OBS = 4
N_ACT = 2
N_CRITIC_OBS = 5
BUFFER_SIZE = 6
GAMMA = 0.97


def _fill(rb, times, dones_by_t, truncs_by_t, rewards=None):
    """Feed transitions t=0..times-1 with obs[t] scalar-encoded along dim 0."""
    for t in range(times):
        obs = torch.full((N_ENV, N_OBS), float(t))
        critic_obs = torch.full((N_ENV, N_CRITIC_OBS), float(100 + t))
        actions = torch.full((N_ENV, N_ACT), float(t))
        rew = torch.full((N_ENV,), float(t)) if rewards is None else rewards[t]
        dones = torch.full((N_ENV,), dones_by_t[t], dtype=torch.long)
        truncs = torch.full((N_ENV,), truncs_by_t[t], dtype=torch.long)
        rb.extend(obs, critic_obs, actions, rew, dones, truncs)
    return times


def _expected_n_step(t0, last, n_steps, dones_by_t, truncs_by_t):
    """Ground truth for a window starting at ``t0`` (mirrors SAC semantics).

    ``last`` is the index of the newest complete transition (the buffer lags
    one step behind ingestion because a transition's next observation is the
    following step's stored observation). Rewards are accumulated until the
    first done (exclusive shift: the reward leading into a terminal step
    counts) and capped at that newest transition; ``final`` additionally stops
    at the first truncation.
    """
    max_off = min(n_steps - 1, last - t0)
    first_done = next((k for k in range(n_steps) if k <= max_off and dones_by_t[t0 + k]), n_steps - 1)
    first_trunc = next((k for k in range(n_steps) if k <= max_off and truncs_by_t[t0 + k]), n_steps - 1)
    final = min(first_done, first_trunc, max_off)
    ret, eff = 0.0, 0
    for k in range(n_steps):
        if k > max_off:
            break
        if k > 0 and (dones_by_t[t0 + k - 1] or truncs_by_t[t0 + k - 1]):
            break
        ret += (GAMMA**k) * float(t0 + k)
        eff += 1
    return ret, eff, final


def _sample_all(rb, batch_size):
    """Sample with a deterministic randint returning the full index range."""
    with mock.patch.object(
        torch,
        "randint",
        side_effect=lambda low, high, size, device=None: (
            torch.arange(low, high)[: size[1]].repeat(size[0], 1).to(device)
        ),
    ):
        return rb.sample(batch_size)


@pytest.mark.parametrize(
    "batches",
    [
        [torch.tensor([[0.0]]), torch.tensor([[10.0]])],
        [
            torch.tensor([[0.0, 2.0], [0.0, 4.0]]),
            torch.tensor([[8.0, -2.0], [10.0, -4.0], [12.0, -6.0]]),
            torch.tensor([[-3.0, 9.0]]),
        ],
        [torch.full((n, 2), 5.0) for n in (1, 3, 2)],
    ],
    ids=["two-singletons", "unequal-batches", "constant-features"],
)
def test_normalizer_streaming_statistics_match_concatenated_samples(batches: list[torch.Tensor]) -> None:
    """Partitioning samples preserves their population statistics and local sums."""
    normalizer = EmpiricalNormalization(batches[0].shape[1], device="cpu")
    normalizer.seed_local_accumulators()
    seen = []
    for batch in batches:
        seen.append(batch)
        normalizer.update(batch)
        samples = torch.cat(seen)
        mean = samples.mean(dim=0, keepdim=True)
        variance = samples.var(dim=0, keepdim=True, unbiased=False)
        assert normalizer.count.item() == len(samples)
        torch.testing.assert_close(normalizer._mean, mean)
        torch.testing.assert_close(normalizer._var, variance)
        torch.testing.assert_close(normalizer._std, variance.sqrt())
        sufficient_stats = normalizer.local_sufficient_stats_flat()
        expected = torch.cat(
            (
                torch.tensor([len(samples)], dtype=torch.float64),
                samples.double().sum(dim=0),
                samples.double().square().sum(dim=0),
            )
        )
        torch.testing.assert_close(sufficient_stats, expected)


def test_normalizer_preserves_variance_when_new_mean_rounds_to_batch_mean() -> None:
    """One zero and many ones retain nonzero variance despite float32 mean rounding."""
    normalizer = EmpiricalNormalization(1, device="cpu")
    normalizer.seed_local_accumulators()
    normalizer.update(torch.zeros(1, 1))
    batch_size = 2**24
    # A stride-zero batch avoids allocating millions of identical samples.
    normalizer.update(torch.ones(1, 1).expand(batch_size, 1))
    # Bernoulli population with one zero and batch_size ones, calculated in Python float64.
    expected_variance = batch_size / (batch_size + 1) ** 2
    assert normalizer._mean.item() == 1.0
    torch.testing.assert_close(
        normalizer._var,
        torch.tensor([[expected_variance]]),
        rtol=1e-6,
        atol=0,
    )
    torch.testing.assert_close(
        normalizer._local_var,
        torch.tensor([expected_variance], dtype=torch.float64),
        rtol=1e-12,
        atol=0,
    )


def test_observations_stored_once_per_timestep():
    rb = SimpleReplayBuffer(N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, device="cpu")
    assert rb.observations.shape == (N_ENV, BUFFER_SIZE + 1, N_OBS)
    assert rb.critic_observations.shape == (N_ENV, BUFFER_SIZE + 1, N_CRITIC_OBS)
    assert not hasattr(rb, "next_observations") and not hasattr(rb, "next_critic_observations")


def test_sample_rejects_empty_buffer_and_keeps_effective_n_steps_integer():
    empty = SimpleReplayBuffer(N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, device="cpu")
    with pytest.raises(RuntimeError):
        empty.sample(4)
    # with a single ingested step there is no complete transition yet either
    # (its next observation is the following step's stored observation); this
    # previously let the n-step branch fabricate next_obs from slot garbage
    for n_steps in (1, 3):
        single = SimpleReplayBuffer(
            N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, n_steps=n_steps, gamma=GAMMA, device="cpu"
        )
        _fill(single, 1, [0], [0])
        with pytest.raises(RuntimeError):
            single.sample(4)
    # the n-step branch must return the same dtype as the 1-step branch
    for n_steps in (1, 3):
        rb = SimpleReplayBuffer(
            N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, n_steps=n_steps, gamma=GAMMA, device="cpu"
        )
        _fill(rb, BUFFER_SIZE + 2, [0] * (BUFFER_SIZE + 2), [0] * (BUFFER_SIZE + 2))
        batch = _sample_all(rb, rb.num_stored)
        assert batch["effective_n_steps"].dtype == torch.long


def test_one_step_samples_after_wrap():
    rb = SimpleReplayBuffer(N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, gamma=GAMMA, device="cpu")
    total = _fill(rb, BUFFER_SIZE * 3 + 2, [0] * (BUFFER_SIZE * 3 + 2), [0] * (BUFFER_SIZE * 3 + 2))
    batch = _sample_all(rb, rb.num_stored)
    for row in range(batch["obs"].shape[0]):
        t0 = int(batch["obs"][row, 0])
        # the newest transition (t = total - 1) waits for its successor obs
        assert 0 <= t0 <= total - 2
        assert int(batch["next_obs"][row, 0]) == t0 + 1
        assert int(batch["next_critic_obs"][row, 0]) == 100 + t0 + 1
        assert float(batch["rewards"][row]) == t0
        assert batch["effective_n_steps"][row] == 1


@pytest.mark.parametrize("n_steps", [1, 2, 3])
def test_n_step_matches_ground_truth_with_terminations(n_steps):
    total = BUFFER_SIZE * 2 + 4
    dones = [1 if t % 5 == 4 else 0 for t in range(total)]
    truncs = [1 if t % 7 == 6 else 0 for t in range(total)]
    rb = SimpleReplayBuffer(N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, n_steps=n_steps, gamma=GAMMA, device="cpu")
    _fill(rb, total, dones, truncs)
    batch = _sample_all(rb, rb.num_stored)
    flat = batch["obs"].shape[0]
    for row in range(flat):
        t0 = int(batch["obs"][row, 0])
        ret, eff, final = _expected_n_step(t0, total - 2, n_steps, dones, truncs)
        assert batch["rewards"][row] == pytest.approx(ret, abs=1e-5), f"t0={t0}"
        assert int(batch["effective_n_steps"][row]) == eff, f"t0={t0}"
        endpoint = t0 + final
        expected = endpoint if truncs[endpoint] else endpoint + 1
        assert int(batch["next_obs"][row, 0]) == expected
        assert int(batch["next_critic_obs"][row, 0]) == 100 + expected
        assert int(batch["dones"][row]) == dones[t0 + final], f"t0={t0}"
        assert int(batch["truncations"][row]) == truncs[t0 + final], f"t0={t0}"


def test_n_step_window_clamped_at_newest_transition():
    # Full ring, no dones/truncs: windows starting near the newest transition
    # must not read stale slots from a cycle earlier.
    total = BUFFER_SIZE * 4
    rb = SimpleReplayBuffer(N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, n_steps=3, gamma=GAMMA, device="cpu")
    _fill(rb, total, [0] * total, [0] * total)
    batch = _sample_all(rb, rb.num_stored)
    for row in range(batch["obs"].shape[0]):
        t0 = int(batch["obs"][row, 0])
        ret, eff, final = _expected_n_step(t0, total - 2, 3, [0] * total, [0] * total)
        assert batch["rewards"][row] == pytest.approx(ret, abs=1e-5)
        assert int(batch["next_obs"][row, 0]) == t0 + final + 1
        assert t0 + final + 1 <= total - 1


def test_partial_buffer_n_step_only_full_windows():
    rb = SimpleReplayBuffer(N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, n_steps=3, gamma=GAMMA, device="cpu")
    total = 4  # < buffer_size: only full windows within complete transitions
    _fill(rb, total, [0] * total, [0] * total)
    batch = _sample_all(rb, max(1, total - 3))
    for row in range(batch["obs"].shape[0]):
        t0 = int(batch["obs"][row, 0])
        assert t0 <= total - 3
        assert int(batch["effective_n_steps"][row]) == 3


def test_extend_batch_matches_extend_across_wrap():
    """Batched multi-slot ingest must be indistinguishable from per-slot extend.

    Covers chunk sizes that split the (k, n_env, ·) span across the buffer's
    physical wrap and spans longer than the capacity.
    """
    for total, chunk in (
        (BUFFER_SIZE * 3, 2),
        (BUFFER_SIZE * 3, BUFFER_SIZE - 1),
        (BUFFER_SIZE * 4 + 3, BUFFER_SIZE + 2),
    ):
        per_slot = SimpleReplayBuffer(N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, device="cpu")
        batched = SimpleReplayBuffer(N_ENV, BUFFER_SIZE, N_OBS, N_ACT, N_CRITIC_OBS, device="cpu")
        dones = [1 if t % 4 == 3 else 0 for t in range(total)]
        truncs = [1 if t % 5 == 4 else 0 for t in range(total)]
        _fill(per_slot, total, dones, truncs)
        for start in range(0, total, chunk):
            n = min(chunk, total - start)
            fields = (
                torch.full((n, N_ENV, N_OBS), float(0)),
                torch.full((n, N_ENV, N_CRITIC_OBS), float(0)),
                torch.full((n, N_ENV, N_ACT), float(0)),
                torch.full((n, N_ENV), float(0)),
                torch.zeros(n, N_ENV, dtype=torch.long),
                torch.zeros(n, N_ENV, dtype=torch.long),
            )
            for i, t in enumerate(range(start, start + n)):
                fields[0][i] = float(t)
                fields[1][i] = float(100 + t)
                fields[2][i] = float(t)
                fields[3][i] = float(t)
                fields[4][i] = dones[t]
                fields[5][i] = truncs[t]
            batched.extend_batch(*fields)
        assert batched.ptr == per_slot.ptr
        for name in ("observations", "critic_observations", "actions", "rewards", "dones", "truncations"):
            assert torch.equal(getattr(batched, name), getattr(per_slot, name))


def test_ring_read_span_fifo_and_no_wrap():
    """Contiguous-run consumption is FIFO, in-order, and never crosses the wrap."""
    from motrix_rl_builtin.fastsac.async_impl.transport import HostTransitionRing, fastsac_transition_schema

    capacity, num_envs, obs_dim, act_dim = 5, 3, 4, 2

    def push(ring, t):
        return ring.push(
            {
                "obs": torch.full((num_envs, obs_dim), float(t)),
                "critic_obs": torch.full((num_envs, obs_dim), float(t)),
                "actions": torch.full((num_envs, act_dim), float(t)),
                "rewards": torch.full((num_envs,), float(t)),
                "dones": torch.full((num_envs,), t % 2, dtype=torch.long),
                "truncations": torch.full((num_envs,), t % 3 == 0, dtype=torch.long),
            }
        )

    ring = HostTransitionRing(fastsac_transition_schema(obs_dim, obs_dim, act_dim), capacity, num_envs)
    next_expected = 0
    for t in range(capacity * 4):
        assert push(ring, t)
        # consume at varying granularity; each run's views must carry the
        # oldest unread values in push order
        k = min((t % 3) + 1, ring.size())
        if k:
            count, views = ring.read_span()
            assert count >= k
            assert 1 <= count <= capacity - (ring.read_completed_count % capacity)  # no wrap
            for i in range(k):
                assert torch.all(views["obs"][i] == next_expected + i)
                assert torch.all(views["critic_obs"][i] == next_expected + i)  # critic dim reuse ok
                assert torch.all(views["actions"][i] == next_expected + i)
                assert torch.all(views["rewards"][i] == next_expected + i)
                assert torch.all(views["dones"][i] == (next_expected + i) % 2)
                assert torch.all(views["truncations"][i] == ((next_expected + i) % 3 == 0))
            ring.commit_reads(k)
            next_expected += k
    # drain the remainder
    while ring.has_next():
        count, views = ring.read_span()
        for i in range(count):
            assert torch.all(views["obs"][i] == next_expected + i)
        ring.commit_reads(count)
        next_expected += count
    assert next_expected == capacity * 4
    assert ring.size() == 0


def test_shared_ring_counts_are_cumulative_and_synchronous_across_wraps():
    from motrix_rl_builtin.fastsac.async_impl.transport import HostTransitionRing, fastsac_transition_schema

    capacity = 3
    ring = HostTransitionRing(fastsac_transition_schema(1, 1, 1), capacity, 1)
    writes = reads = 0

    def assert_counts():
        assert ring.write_issued_count == ring.write_completed_count == writes
        assert ring.read_issued_count == ring.read_completed_count == reads
        assert ring.cursors.write_completed_count == writes
        assert ring.cursors.read_completed_count == reads
        assert ring.size() == writes - reads

    def push(tag):
        value = torch.tensor([[float(tag)]])
        flags = torch.zeros(1, dtype=torch.long)
        return ring.push(
            {
                "obs": value,
                "critic_obs": value,
                "actions": value,
                "rewards": value[:, 0],
                "dones": flags,
                "truncations": flags,
            }
        )

    assert_counts()
    for _ in range(4):
        while not ring.is_full():
            assert push(writes)
            writes += 1
            assert_counts()
        assert not push(writes)
        assert_counts()
        # Partially acknowledge each run, including runs split at the wrap.
        for _ in range(2):
            count, views = ring.read_span()
            assert count == min(writes - reads, capacity - reads % capacity)
            assert float(views["obs"][0, 0, 0]) == reads
            assert_counts()  # borrowing views does not issue an acknowledgement
            ring.commit_reads(1)
            reads += 1
            assert_counts()

    while ring.has_next():
        count, views = ring.read_span()
        torch.testing.assert_close(views["obs"][:, 0, 0], torch.arange(reads, reads + count, dtype=torch.float32))
        ring.commit_reads(count)
        reads += count
        assert_counts()
    assert reads == writes > 2 * capacity
