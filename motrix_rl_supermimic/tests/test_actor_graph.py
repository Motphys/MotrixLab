# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Actor capture contracts: live policy weights, private norms and replay gradients."""

import copy

import pytest
import torch
from _helpers import make_toy_task
from _supermimic_toy import ToyEnvCfg
from motrix_rl_supermimic.actor import ActorLoss, ActorModels, process_actor_gradients
from motrix_rl_supermimic.actor_graph import ActorGradients, ActorLossGraph
from motrix_rl_supermimic.config import TrainerCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.networks import Critic, Policy, WorldModel


def actor_inputs(
    device: str,
    *,
    clamp: bool = False,
) -> tuple[Policy, ActorModels, ImaginedTask, TrainerCfg, tuple[torch.Tensor, ...]]:
    task = make_toy_task(device, cfg=ToyEnvCfg(goal_frames=2, clamp_policy_actions=clamp))
    cfg = TrainerCfg(horizon=2, pi_batch=3)
    pi = Policy(
        task.heads.observation_dim,
        task.heads.goal_dim,
        task.heads.action_dim,
        hist=task.heads.observation_spec.policy.history_length,
        hidden=(8,),
    ).to(device)
    wm = WorldModel(task.world_state, task.world_context.size, hidden=(8,), action_dim=task.heads.action_dim).to(device)
    critic = Critic(task.heads.critic_observation_dim + task.heads.goal_dim, hidden=(8,)).to(device)
    wm.requires_grad_(False)
    critic.requires_grad_(False)
    state = torch.zeros(3, task.world_state.size, device=device)
    xi = torch.zeros(3, 0, device=device)
    frame = torch.zeros(3, dtype=torch.long, device=device)
    previous = torch.zeros(3, 1, device=device)
    obs = (
        task.heads.observation(task.contexts.context(frame, state=state, action=previous, previous=previous, xi=xi))[
            :, None
        ]
        .expand(-1, 2, -1)
        .contiguous()
    )
    reference_frames = frame[None, :] + torch.arange(cfg.horizon + 1, device=device)[:, None]
    goals = task.heads.goal(task.contexts.reference_context(reference_frames)).reshape(
        cfg.horizon + 1, cfg.pi_batch, task.heads.goal_dim
    )
    return pi, ActorModels(wm, critic), task, cfg, (state, xi, frame, previous, obs, goals)


@pytest.mark.parametrize("clamp", [False, True])
def test_imagined_step_uses_task_action_bounds(clamp: bool) -> None:
    pi, models, task, cfg, args = actor_inputs("cpu", clamp=clamp)
    state, xi, frame, previous, obs, goals = args
    with torch.no_grad():
        pi.dec[-1].weight.zero_()
        pi.dec[-1].bias.fill_(2.0)
    rollout = ActorLoss(pi, models, task, cfg).rollout
    successor, action, _, _, _ = rollout.step(
        task.world_state.unpack(state),
        obs,
        xi,
        task.heads.normalize_context(xi),
        frame,
        goals[0],
        previous,
        pi.encode_goal(goals[0]),
        None,
    )
    torch.testing.assert_close(action, torch.full_like(previous, 1.0 if clamp else 2.0))
    torch.testing.assert_close(task.world_state.pack(successor), models.wm.step(state, action, xi))


def test_eager_actor_uses_live_norms_and_registers_only_policy():
    pi, models, task, cfg, args = actor_inputs("cpu")
    module = ActorLoss(pi, models, task, cfg)
    assert list(module.parameters()) == list(pi.parameters())
    pi.obs_norm.update(torch.randn(8, pi.obs_norm.mean.numel()))
    assert module.rollout.pi.obs_norm is pi.obs_norm
    assert module.rollout.wm.in_norm is models.wm.in_norm
    assert module.models.critic.norm is models.critic.norm
    module(*args)[0].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pi.parameters())
    assert all(p.grad is None for p in models.wm.parameters())
    assert all(p.grad is None for p in models.critic.parameters())


def test_batched_goal_encoding_matches_per_step_loss_and_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    pi, models, task, cfg, args = actor_inputs("cpu")
    direct = ActorLoss(pi, models, task, cfg)
    encode_goal = direct.pi.encode_goal

    def encode_per_step(goals: torch.Tensor) -> torch.Tensor:
        return torch.stack([encode_goal(step_goals) for step_goals in goals])

    batched_pi = copy.deepcopy(pi)
    monkeypatch.setattr(direct.pi, "encode_goal", encode_per_step)
    batched = ActorLoss(batched_pi, models, task, cfg)
    rng = torch.get_rng_state()
    expected = direct(*args)
    assert len(expected) == 5
    assert expected[1].shape == (cfg.horizon + 1, cfg.pi_batch, task.heads.critic_observation_dim + task.heads.goal_dim)
    assert not expected[1].requires_grad
    torch.set_rng_state(rng)
    actual = batched(*args)
    torch.testing.assert_close(actual[0], expected[0])
    expected[0].backward()
    actual[0].backward()
    for parameter, reference in zip(batched_pi.parameters(), pi.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, reference.grad)


def test_actor_loss_uses_supplied_goal_sequence() -> None:
    pi, models, task, cfg, args = actor_inputs("cpu")
    module = ActorLoss(pi, models, task, cfg)
    goals = args[-1] + 0.25

    outputs = module(*args[:-1], goals)

    torch.testing.assert_close(outputs[1][..., -goals.shape[-1] :], goals)
    assert torch.isfinite(outputs[0])


def test_actor_loss_uses_configured_reward_term_and_preserves_action_gradients() -> None:
    from motrix_env_core.manager.context import ManagerContext
    from motrix_env_core.manager.resolver import ManagerTermResolver
    from motrix_env_core.manager.rewards import RewardTerm

    pi, models, task, cfg, _ = actor_inputs("cpu")

    def reward(ctx: ManagerContext) -> torch.Tensor:
        return ctx.actions["velocity"].current().sum(-1) + 3

    task.heads.reward_call = ManagerTermResolver().resolve_reward("configured", RewardTerm(reward))
    module = ActorLoss(pi, models, task, cfg)
    state = torch.zeros(3, task.world_state.size)
    frame = torch.zeros(3, dtype=torch.long)
    action = torch.ones(3, task.heads.action_dim, requires_grad=True)
    rewards, _, _ = module.rollout.evaluate(
        task.world_state.unpack(state.repeat(2, 1, 1)),
        frame.repeat(2),
        action,
        torch.zeros_like(action),
        torch.empty(3, 0),
        torch.empty(3, 0),
        torch.zeros(2, 3, task.heads.goal_dim),
    )
    scale = task.heads.reward_weight * task.heads.dt
    torch.testing.assert_close(rewards, torch.full_like(rewards, 4 * scale))
    torch.testing.assert_close(torch.autograd.grad(rewards.sum(), action)[0], torch.full_like(action, scale))


@pytest.mark.integration
def test_actor_graph_matches_direct_loss_and_gradients():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(37)
    pi, models, task, cfg, args = actor_inputs("cuda")
    direct_pi = copy.deepcopy(pi)
    direct = ActorLoss(direct_pi, models, task, cfg)
    nonfinite = torch.zeros((), device="cuda")
    graph = ActorLossGraph(pi, models, task, cfg, nonfinite=nonfinite)
    # Repeated calls include capture, replay, live-weight and norm updates.
    for _ in range(2):
        observations = torch.randn(8, 4, device="cuda")
        pi.obs_norm.update(observations)
        direct_pi.obs_norm.update(observations)
        for norm in (models.wm.in_norm, models.wm.out_norm, models.critic.norm):
            norm.update(torch.randn(8, norm.mean.numel(), device="cuda"))
        torch.cuda.manual_seed(51)
        expected = direct(*args)
        expected[0].backward()
        expected_norm = torch.nn.utils.clip_grad_norm_(direct_pi.parameters(), 1.0)
        torch.nn.utils.clip_grad_value_(direct_pi.parameters(), 0.1)
        gradients = [p.grad.clone() for p in direct_pi.parameters()]
        direct_pi.zero_grad(set_to_none=True)
        torch.cuda.manual_seed(51)
        actual = graph(*args)
        torch.testing.assert_close(actual.loss, expected[0])
        torch.testing.assert_close(actual.critic_features, expected[1])
        torch.testing.assert_close(actual.rewards, expected[-3])
        torch.testing.assert_close(actual.terminations, expected[-2])
        assert nonfinite == 0
        norm = graph.backward(actual.loss)
        torch.testing.assert_close(norm, expected_norm)
        for parameter, gradient in zip(pi.parameters(), gradients):
            torch.testing.assert_close(parameter.grad, gradient)
        with torch.no_grad():
            for parameter, reference in zip(pi.parameters(), direct_pi.parameters()):
                parameter.add_(parameter.grad, alpha=-0.01)
                reference.copy_(parameter)

    with pytest.raises(RuntimeError, match="signature changed"):
        graph(*(x[:1] for x in args))


@pytest.mark.parametrize("scale", [0.0, 1e-5, 1.0, 1e20, float("inf"), float("nan")])
def test_actor_gradient_processing_matches_native_clip_and_guard(scale: float) -> None:
    parameters = tuple(torch.nn.Parameter(torch.zeros(4)) for _ in range(3))
    references = tuple(torch.nn.Parameter(torch.zeros(4)) for _ in range(3))
    counter = torch.zeros(())
    processing = ActorGradients(parameters, counter)
    gradients = (torch.tensor([1.0, -2.0, 3.0, -4.0]) * scale, torch.ones(4) * scale, None)
    for parameter, gradient in zip(references, gradients, strict=True):
        parameter.grad = None if gradient is None else gradient.clone()
    norm = torch.nn.utils.clip_grad_norm_(references, 1.0)
    torch.nn.utils.clip_grad_value_(references, 0.1)
    eager = tuple(torch.nn.Parameter(torch.zeros(4)) for _ in gradients)
    for parameter, gradient in zip(eager, gradients, strict=True):
        parameter.grad = None if gradient is None else gradient.clone()
    eager_counter = torch.zeros(())
    eager_norm = process_actor_gradients(eager, eager_counter)
    torch.testing.assert_close(eager_norm, norm, equal_nan=True)
    assert eager_counter == int(not torch.isfinite(norm))
    processing(gradients)
    assert counter == 0  # Capture preparation never counts an update.
    for live, captured in zip(eager, parameters, strict=True):
        torch.testing.assert_close(live.grad, captured.grad, rtol=0, atol=0)
    addresses = [None if p.grad is None else p.grad.data_ptr() for p in parameters]
    processing.count_enabled.fill_(1)
    processing(gradients)
    processing(gradients)
    torch.testing.assert_close(processing.norm, norm, equal_nan=True)
    assert counter == 2 * int(not torch.isfinite(norm))
    for parameter, reference, address in zip(parameters, references, addresses, strict=True):
        if reference.grad is None:
            assert parameter.grad is None
        else:
            expected = torch.where(torch.isfinite(reference.grad), reference.grad, 0)
            torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)
            assert parameter.grad.data_ptr() == address


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_actor_graph_partial_update_native_optimizer_ema_and_reset() -> None:
    torch.manual_seed(9)
    pi, models, task, cfg, args = actor_inputs("cuda")
    reference = copy.deepcopy(pi)
    unused = torch.nn.Parameter(torch.ones(2, device="cuda"))
    pi.register_parameter("unused", unused)
    reference.register_parameter("unused", copy.deepcopy(unused))
    direct = ActorLoss(reference, models, task, cfg)
    counter = torch.zeros((), device="cuda")
    graph = ActorLossGraph(pi, models, task, cfg, nonfinite=counter)
    optimizers = [torch.optim.Adam(model.parameters(), lr=1e-3) for model in (pi, reference)]
    averages = [torch.optim.swa_utils.AveragedModel(model) for model in (pi, reference)]
    addresses = None
    old_norm = old_value = None
    for step, lr in enumerate((1e-3, 0.0, 3e-4)):
        if step == 2:
            graph.reset()
        for optimizer in optimizers:
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.manual_seed(19 + step)
        expected = direct(*args)[0]
        expected.backward()
        expected_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        torch.nn.utils.clip_grad_value_(reference.parameters(), 0.1)
        before = [p.detach().clone() for p in pi.parameters()]
        torch.cuda.manual_seed(19 + step)
        actual = graph(*args)
        assert all(p.grad is None for p in pi.parameters())
        assert not optimizers[0].state if step == 0 else True
        assert averages[0].n_averaged == step
        norm = graph.backward(actual.loss)
        if old_norm is not None:
            torch.testing.assert_close(old_norm, old_value)
        old_norm, old_value = norm, norm.clone()
        torch.testing.assert_close(norm, expected_norm)
        current = [None if p.grad is None else p.grad.data_ptr() for p in pi.parameters()]
        if step == 1:
            assert current == addresses
        addresses = current
        assert unused.grad is None
        for parameter, target in zip(pi.parameters(), reference.parameters(), strict=True):
            if target.grad is not None:
                torch.testing.assert_close(parameter.grad, target.grad)
        for model, optimizer, average in zip((pi, reference), optimizers, averages, strict=True):
            optimizer.step()
            average.update_parameters(model)
        for parameter, target, original in zip(pi.parameters(), reference.parameters(), before, strict=True):
            torch.testing.assert_close(parameter, target)
            if lr == 0:
                torch.testing.assert_close(parameter, original, rtol=0, atol=0)
        for actual_avg, expected_avg in zip(averages[0].parameters(), averages[1].parameters(), strict=True):
            torch.testing.assert_close(actual_avg, expected_avg)
    assert counter == 0
