# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Real, replay and imagined policies consume oldest-first frame histories."""

import pytest
import torch
from _helpers import ingest_toy_steps, make_toy
from _supermimic_toy import ToyEnvCfg, _policy_term
from motrix_rl_supermimic.config import AgentCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.learner import Learner
from motrix_rl_supermimic.networks import Policy

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import ManagerObservationGroupCfg, ObservationTermCfg, ObsTerm
from motrix_env_core.sim.read import DofPositionQuery, DofVelocityQuery


def _policy_part(
    ctx: ManagerContext, position: torch.Tensor, velocity: torch.Tensor, start: int, stop: int
) -> torch.Tensor:
    return _policy_term(ctx, position, velocity)[:, start:stop]


@configclass(kw_only=True)
class _PolicyPartCfg(ObservationTermCfg):
    start: int
    stop: int

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(_policy_part, DofPositionQuery(), DofVelocityQuery(), self.start, self.stop)


@configclass
class _FramePolicyCfg(ManagerObservationGroupCfg):
    flatten_history_dim: bool = False
    terms: dict[str, ObservationTermCfg] = {
        "position": _PolicyPartCfg(start=0, stop=2),
        "velocity_action": _PolicyPartCfg(start=2, stop=4),
    }


@pytest.mark.parametrize("history_length", [1, 3])
def test_multiterm_frame_history_matches_replay_and_rolls_during_imagination(tmp_path, history_length: int) -> None:
    env_cfg = ToyEnvCfg(goal_frames=2)
    env_cfg.observations["policy"] = _FramePolicyCfg(history_length=history_length)
    env = make_toy(num_envs=2, cfg=env_cfg)
    env.initialize()
    task = ImaginedTask(env.cfg.for_imagined(), "cpu")
    spec = task.heads.observation_spec.policy
    assert spec.frame_space.shape == (4,)
    assert spec.space.shape == (history_length, 4)
    assert spec.history_length == history_length
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=8, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            buffer_steps=8,
            pi_batch=4,
            horizon=3,
            critic_epochs=1,
            critic_minibatches=1,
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
    learner = Learner(cfg, task, env.num_envs, env.cfg.ctrl_dt, "cpu", tmp_path)
    initial = env.state.obs["policy"].clone()
    assert initial.shape == (2, history_length, 4)
    torch.testing.assert_close(initial, initial[:, -1:].expand_as(initial))
    result = env.step(torch.full((2, 1), 0.1))
    if history_length > 1:
        torch.testing.assert_close(result.obs["policy"][:, :-1], initial[:, 1:])
    frame = torch.cat((env.sim.position.sin(), env.sim.position.cos(), env.sim.velocity, torch.full((2, 1), 0.1)), -1)
    torch.testing.assert_close(result.obs["policy"][:, -1], frame)
    # A replay start owns raw state/action frames, not pre-flattened term windows.
    ingest_toy_steps(learner, env, 5)
    _, history = learner.starts()
    reconstructed = learner.observation_history(history)
    state, action = history["s"], history["a_prev"]
    expected = torch.cat((state[..., :1].sin(), state[..., :1].cos(), state[..., 1:], action), -1)
    torch.testing.assert_close(reconstructed, expected.gather(1, history["index"][..., None].expand_as(expected)))
    assert reconstructed.shape == (cfg.trainer.pi_batch, history_length, 4)
    assert learner.pi.obs_norm.mean.shape == (4,)

    seen = []

    def capture_history(module: Policy, args: tuple[torch.Tensor, ...]) -> None:
        seen.append(args[0].detach().clone())

    handle = learner.pi.register_forward_pre_hook(capture_history)
    try:
        losses = learner.policy_update()
    finally:
        handle.remove()
    assert all(torch.isfinite(value) for value in losses)
    assert len(seen) == cfg.trainer.horizon
    for previous, current in zip(seen, seen[1:]):
        assert current.shape == reconstructed.shape
        torch.testing.assert_close(current[:, :-1], previous[:, 1:])


def test_policy_normalizes_each_frame_before_frame_major_flattening() -> None:
    policy = Policy(2, 1, 1, hist=3, hidden=(4,))
    with torch.no_grad():
        policy.obs_norm.mean.copy_(torch.tensor([2.0, -3.0]))
        policy.obs_norm.var.copy_(torch.tensor([4.0, 9.0]))
    history = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
    goal = torch.ones(2, 1)
    inputs = []
    handle = policy.dec.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach().clone()))
    try:
        policy(history, goal)
    finally:
        handle.remove()
    expected = ((history - policy.obs_norm.mean) / policy.obs_norm.std()).reshape(2, 6)
    torch.testing.assert_close(inputs[0][:, -6:], expected)
