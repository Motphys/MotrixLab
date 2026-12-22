# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Only compact healthy transitions may affect normalization or optimization."""

import copy
from pathlib import Path

import pytest
import torch
from _helpers import ingest_toy_steps, make_toy, make_toy_task
from motrix_rl_supermimic.config import AgentCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.learner import Learner
from motrix_rl_supermimic.replay import ReplayBuffer
from motrix_rl_supermimic.transitions import Transitions
from motrix_rl_supermimic.wm_graph import FlattenFullLoss, WMLossGraph
from test_normalization_compile import make_model


def _config(optimizer: str = "adam") -> SuperMimicCfg:
    return SuperMimicCfg(
        agent=AgentCfg(hidden=8, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            wm_opt=optimizer,
            buffer_steps=3,
            wm_batch=2,
            wm_window=2,
            amp="none",
            compile_wm_norms=False,
            compile_actor_kernel=False,
            compile_wm_kernel=False,
            cuda_graph_wm_loss=False,
            cuda_graph_actor_loss=False,
            cuda_graph_critic_step=False,
            overlap_wm=False,
        ),
    )


@pytest.mark.parametrize("bad", [1e8, float("nan"), float("inf")])
def test_compact_ingest_matches_dense_healthy_only_statistics(tmp_path: Path, bad: float) -> None:
    env = make_toy(4)
    learner = Learner(_config(), make_toy_task(), 4, env.cfg.ctrl_dt, "cpu", tmp_path / "compact", seed=7)
    reference = Learner(_config(), make_toy_task(), 2, env.cfg.ctrl_dt, "cpu", tmp_path / "healthy", seed=7)
    parameters = [p.detach().clone() for module in (learner.pi, learner.wm) for p in module.parameters()]
    valid = torch.tensor([0, 2])
    for _ in range(2):
        result = env.step(torch.zeros(4, env.action_space.shape[0]))
        raw = {name: value.clone() for name, value in env.snapshot_transition(result).items()}
        raw["s1"][[1, 3]] = bad
        healthy = {name: value[valid] for name, value in raw.items()}
        # The toy observation head injects noise; use identical draws in both paths.
        rng = torch.get_rng_state()
        learner.ingest_step(Transitions.from_dict(healthy), env_ids=(0, 2))
        torch.set_rng_state(rng)
        reference.ingest_step(Transitions.from_dict(healthy))
    for actual_norm, expected_norm in (
        (learner.pi.obs_norm, reference.pi.obs_norm),
        (learner.pi.goal_norm, reference.pi.goal_norm),
        (learner.wm.in_norm, reference.wm.in_norm),
        (learner.wm.out_norm, reference.wm.out_norm),
        (learner.wm.inc_norm, reference.wm.inc_norm),
    ):
        for actual, expected in zip(actual_norm.buffers(), expected_norm.buffers(), strict=True):
            torch.testing.assert_close(actual, expected)
    current_parameters = (p for module in (learner.pi, learner.wm) for p in module.parameters())
    assert all(torch.equal(p, old) for p, old in zip(current_parameters, parameters, strict=True))
    assert learner.buffer.num_samples == 4
    assert learner.buffer.occupied[:2].tolist() == [[True, False, True, False]] * 2


@pytest.mark.parametrize("bad", [1e8, float("nan"), float("inf")])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")],
        ),
    ],
)
def test_replay_holes_are_sanitized_before_loss_and_backward(bad: float, device: str) -> None:
    replay = ReplayBuffer(3, 1, state_dim=5, context_dim=2, action_dim=2)
    row = Transitions(
        state=torch.zeros(1, 5),
        next_state=torch.full((1, 5), 0.1),
        action=torch.ones(1, 2),
        previous_action=torch.zeros(1, 2),
        context=torch.zeros(1, 2),
        reward=torch.zeros(1),
        frame=torch.zeros(1, dtype=torch.long),
        episode_step=torch.zeros(1, dtype=torch.int32),
        done=torch.zeros(1, dtype=torch.bool),
    )
    replay.add(row)
    empty = Transitions.from_dict({name: value[:0] for name, value in row.to_dict().items()})
    replay.add(empty, env_ids=torch.empty(0, dtype=torch.long))
    replay.add(row)
    # Even stale/nonfinite storage behind a hole must not reach numerical consumers.
    for name in ("s", "s1", "a", "xi"):
        replay.data[name][1].fill_(bad)
    assert replay.window_start_count(3) == 1
    batch = replay.sample_windows(1, 3)
    assert batch["mask"].tolist() == [[1.0, 0.0, 0.0]]
    assert all(torch.isfinite(value).all() for value in batch.values())
    model = make_model().to(device)
    batch = {key: value.to(device) for key, value in batch.items()}
    floor = torch.ones(5, device=device)
    if device == "cuda":
        loss_module = WMLossGraph(model, floor, lambda x: x, 3, 1)
    else:
        loss_module = FlattenFullLoss(model, floor, 3, 1, lambda x: x)
    loss = loss_module(batch["s"][:, 0], batch["a"], batch["xi"], batch["s1"], batch["mask"])
    if device == "cuda":
        loss = loss.squeeze()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("optimizer", ["adam", "muon"])
def test_empty_ingest_records_gap_without_advancing_norms_or_optimizer(tmp_path: Path, optimizer: str) -> None:
    env = make_toy(2)
    learner = Learner(_config(optimizer), make_toy_task(), 2, env.cfg.ctrl_dt, "cpu", tmp_path)
    ingest_toy_steps(learner, env, 3)
    learner.wm_update()
    parameters = [p.detach().clone() for p in learner.wm.parameters()]
    buffers = [b.clone() for module in (learner.pi, learner.wm) for b in module.buffers()]
    before = copy.deepcopy(learner.opt_wm.state_dict())
    initial_steps = learner.sim_steps
    empty = Transitions.from_dict({name: value[0, :0].clone() for name, value in learner.buffer.data.items()})
    # Empty steps evict old rows, rather than copying failed targets or stopping time.
    for _ in range(learner.buffer.T):
        assert learner.ingest_step(empty, env_ids=()).item() == 0.0
    assert learner.sim_steps == initial_steps + learner.buffer.T * learner.buffer.N
    assert learner.buffer.size == learner.buffer.T
    assert learner.buffer.num_samples == learner.buffer.window_start_count(2) == 0
    assert not learner.buffer.occupied.any()
    assert all(
        torch.equal(b, old)
        for b, old in zip((b for module in (learner.pi, learner.wm) for b in module.buffers()), buffers, strict=True)
    )
    with pytest.raises(RuntimeError, match="no occupied starts"):
        learner.buffer.sample_windows(2, 2)
    assert learner.wm_update().item() == 0.0
    assert all(torch.equal(p, old) for p, old in zip(learner.wm.parameters(), parameters, strict=True))
    after = learner.opt_wm.state_dict()

    def equal_state(a, b):
        if isinstance(a, torch.Tensor):
            return torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)):
            return len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b, strict=True))
        return a == b

    assert equal_state(before, after)
