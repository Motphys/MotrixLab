# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Sparse replay pauses only policy learning until episode history is available."""

import copy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from _helpers import make_toy
from _supermimic_toy import ToyEnvCfg
from motrix_rl_supermimic.config import AgentCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.env import SuperMimicEnv
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.learner import Learner
from motrix_rl_supermimic.replay import ReplayNotReady
from motrix_rl_supermimic.transitions import Transitions

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda:0",
        marks=[pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")],
    ),
]


def _make_learner(device: str, output: Path) -> tuple[Learner, SuperMimicEnv]:
    env_cfg = ToyEnvCfg(goal_frames=2)
    env_cfg.observations["policy"].history_length = 3
    env = make_toy(num_envs=1, cfg=env_cfg)
    env.initialize()
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=8, z_dim=4, wm_hidden=8, pi_ref_skip=False, wm_mirror=0.0, pi_ema=0.9),
        trainer=TrainerCfg(
            buffer_steps=8,
            horizon=2,
            wm_window=2,
            wm_batches=1,
            wm_batch=2,
            pi_batch=2,
            critic_epochs=1,
            critic_minibatches=1,
            pi_opt="adam",
            wm_opt="adam",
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
    learner = Learner(cfg, ImaginedTask(env_cfg.for_imagined(), device), 1, env_cfg.ctrl_dt, device, output, seed=7)
    return learner, env


def _step(env: SuperMimicEnv) -> dict[str, torch.Tensor]:
    """Capture owned real transitions; zero action keeps the toy from terminating."""
    with torch.no_grad():
        result = env.step(torch.zeros(env.num_envs, env.action_space.shape[0]))
        return env.snapshot_transition(result)


@pytest.mark.parametrize("device", _DEVICES)
def test_actor_history_gap_skips_policy_then_recovers(device: str, tmp_path: Path) -> None:
    learner, env = _make_learner(device, tmp_path)
    for step in range(8):
        snapshot = _step(env)
        assert snapshot["ep_step"].item() == step
        assert not snapshot["done"].any()
        learner.ingest_step(Transitions.from_dict(snapshot))

    # Populate optimizer moments first, so a skipped update must preserve existing
    # state rather than merely leave an uninitialized optimizer empty.
    learner.train_iteration()
    assert learner.opt_pi.state and learner.opt_v.state and learner.opt_wm.state
    empty = Transitions.from_dict({name: value[:0] for name, value in snapshot.items()})
    for _ in range(7):
        learner.ingest_step(empty, env_ids=())

    assert learner.buffer.num_samples == 1
    assert learner.buffer.window_start_count(2) == 1
    oldest = (learner.buffer.ptr - learner.buffer.size) % learner.buffer.T
    assert learner.buffer.occupied[oldest, 0]
    assert learner.buffer.data["ep_step"][oldest, 0].item() == 7
    with pytest.raises(ReplayNotReady):
        learner.starts()

    assert learner.pi_avg is not None
    pi_before = copy.deepcopy(learner.pi.state_dict())
    critic_before = copy.deepcopy(learner.critic.state_dict())
    ema_before = copy.deepcopy(learner.pi_avg.state_dict())
    # LR scheduling still runs each iteration; optimizer moments/counters, not
    # scheduled param-group metadata, are the state that must remain untouched.
    opt_pi_before = copy.deepcopy(learner.opt_pi.state_dict()["state"])
    opt_v_before = copy.deepcopy(learner.opt_v.state_dict()["state"])
    wm_steps = [state["step"].clone() for state in learner.opt_wm.state.values()]
    iteration = learner.iteration
    with patch.object(learner, "wm_update", wraps=learner.wm_update) as wm_update:
        wm_loss, policy_row = learner.train_iteration()
    assert wm_update.call_count == 1
    assert torch.isfinite(wm_loss)
    assert policy_row == (0.0, 0.0, 0.0, 0.0)
    assert learner.iteration == iteration + 1
    for before, state in zip(wm_steps, learner.opt_wm.state.values(), strict=True):
        assert state["step"] > before
    for actual, expected in (
        (learner.pi.state_dict(), pi_before),
        (learner.critic.state_dict(), critic_before),
        (learner.pi_avg.state_dict(), ema_before),
        (learner.opt_pi.state_dict()["state"], opt_pi_before),
        (learner.opt_v.state_dict()["state"], opt_v_before),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # A genuine reset supplies the actual first episode frame. No synthetic
    # history or copy of replay's continuity algorithm is needed to recover.
    env.reset(torch.tensor([0]))
    reset = _step(env)
    assert reset["ep_step"].item() == 0
    assert not reset["done"].any()
    learner.ingest_step(Transitions.from_dict(reset))
    _, history = learner.starts()
    assert history["s"].shape[:2] == (2, 3)
    pi_parameters = [parameter.detach().clone() for parameter in learner.pi.parameters()]
    critic_parameters = [parameter.detach().clone() for parameter in learner.critic.parameters()]
    ema_updates = learner.pi_avg.n_averaged.clone()
    _, recovered_policy = learner.train_iteration()
    assert all(torch.isfinite(torch.as_tensor(value)) for value in recovered_policy)
    assert any(
        not torch.equal(before, after) for before, after in zip(pi_parameters, learner.pi.parameters(), strict=True)
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(critic_parameters, learner.critic.parameters(), strict=True)
    )
    for optimizer, before in ((learner.opt_pi, opt_pi_before), (learner.opt_v, opt_v_before)):
        for key, state in optimizer.state_dict()["state"].items():
            assert state["step"] > before[key]["step"]
    assert learner.pi_avg.n_averaged == ema_updates + 1


def test_unrelated_sampling_runtime_error_is_not_swallowed(tmp_path: Path) -> None:
    learner, env = _make_learner("cpu", tmp_path)
    for _ in range(3):
        learner.ingest_step(Transitions.from_dict(_step(env)))
    failure = RuntimeError("invalid task reference frames")
    with patch.object(learner, "starts", side_effect=failure):
        with pytest.raises(RuntimeError, match="invalid task reference frames") as caught:
            learner.train_iteration()
    assert caught.value is failure
