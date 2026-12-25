# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Task-owned state composition preserves capture order and differentiable dynamics."""

import weakref
from collections.abc import Mapping
from dataclasses import dataclass

import pytest
import torch
from motrix_rl_supermimic.networks import WorldModel, run_mlp
from motrix_rl_supermimic.wm_graph import FlattenFullLoss
from motrix_rl_supermimic.world_state import (
    DeterministicState,
    EuclideanState,
    StateRepresentation,
    StateStatistics,
    StateTerm,
    WorldStateManager,
    map_state,
    select_active,
    stack_states,
)

from motrix_env_core.manager.resolver import ManagerTermResolver
from motrix_env_core.sim.read import DofPositionQuery, DofVelocityQuery, SimDataQuery

STATE_QUERY = DofPositionQuery()


def capture_state(state: torch.Tensor) -> torch.Tensor:
    return state


class ParticleCodec(StateRepresentation[torch.Tensor]):
    """Small task with passive drift and different raw/feature widths."""

    def unpack(self, flat: torch.Tensor) -> torch.Tensor:
        return flat

    def pack(self, state: torch.Tensor) -> torch.Tensor:
        return state

    size = 2
    feature_dim = 3
    prediction_dim = 2

    def features(self, state: torch.Tensor) -> torch.Tensor:
        return torch.cat((state, state[..., 1:].square()), -1)

    def delta(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        return next_state - state

    def _targets(self, state: torch.Tensor, delta: torch.Tensor, structured: bool, dt: float) -> torch.Tensor:
        if not structured:
            return delta
        return torch.cat((delta[..., :1] - state[..., 1:] * dt, delta[..., 1:]), -1)

    def targets(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        return self._targets(state, self.delta(state, next_state), structured, dt)

    def statistics(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> StateStatistics:
        delta = self.delta(state, next_state)
        return StateStatistics(self.features(state), self._targets(state, delta, structured, dt), delta)

    def integrate(
        self, state: torch.Tensor, prediction: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        drift = state[..., 1:] * dt if structured else torch.zeros_like(state[..., 1:])
        return torch.cat((state[..., :1] + prediction[..., :1] + drift, state[..., 1:] + prediction[..., 1:]), -1)

    def error(self, pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        return self.delta(truth, pred)

    def error_floor(self, device: str | torch.device) -> torch.Tensor:
        return torch.full((2,), 0.01, device=device)


def composed_state() -> WorldStateManager:
    return WorldStateManager(
        {
            "agent": StateTerm(capture_state, STATE_QUERY, representation=EuclideanState(2, error_scale=0.1)),
            "object": StateTerm(capture_state, STATE_QUERY, representation=EuclideanState(3, error_scale=0.2)),
        }
    )


def test_capture_binds_queries_inside_nested_mapping() -> None:
    def capture_nested(inputs: Mapping[str, Mapping[str, torch.Tensor]]) -> torch.Tensor:
        return inputs["joint"]["position"]

    world = WorldStateManager(
        {"state": StateTerm(capture_nested, {"joint": {"position": STATE_QUERY}}, representation=EuclideanState(2))}
    )
    position = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    world.resolve_capture(ManagerTermResolver({STATE_QUERY: "position"}))
    captured = torch.empty_like(position)
    world.capture(captured, sim_states={"position": position})
    torch.testing.assert_close(captured, position)


def test_capture_binds_explicit_tensor_args_and_preserves_term_order() -> None:
    velocity_query = DofVelocityQuery()

    def offset_position(position: torch.Tensor, scale: float, *, velocity: torch.Tensor) -> torch.Tensor:
        return position + velocity * scale

    world = WorldStateManager(
        {
            "offset": StateTerm(
                offset_position,
                STATE_QUERY,
                0.5,
                representation=EuclideanState(2),
                kwargs={"velocity": velocity_query},
            ),
            "velocity": StateTerm(capture_state, velocity_query, representation=EuclideanState(2)),
        }
    )
    position = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    velocity = torch.tensor([[2.0, 4.0], [6.0, 8.0]])
    world.resolve_capture(ManagerTermResolver({STATE_QUERY: "position", velocity_query: "velocity"}))
    captured = torch.empty(2, 4)
    for _ in range(2):
        world.capture(captured, sim_states={"position": position, "velocity": velocity})
        torch.testing.assert_close(captured, torch.cat((position + velocity * 0.5, velocity), -1))
        position.add_(1)
        velocity.mul_(2)


def test_resolved_capture_uses_current_mapping_and_tensor_for_values_and_gradients() -> None:
    def scaled_position(inputs: Mapping[str, Mapping[str, torch.Tensor]], *, scale: float) -> torch.Tensor:
        return inputs["joint"]["position"].square() * scale

    world = WorldStateManager(
        {
            "state": StateTerm(
                scaled_position,
                {"joint": {"position": STATE_QUERY}},
                representation=EuclideanState(2),
                kwargs={"scale": 0.5},
            )
        }
    )
    world.resolve_capture(ManagerTermResolver({STATE_QUERY: "position"}))

    # Shape-probing execution must not pin its borrowed tensor in the resolved call.
    probe = torch.zeros(2, 2)
    probe_ref = weakref.ref(probe)
    probe_output = torch.empty_like(probe)
    world.capture(probe_output, sim_states={"position": probe})
    del probe, probe_output
    assert probe_ref() is None

    first = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    second = torch.tensor([[5.0, 6.0], [7.0, 8.0]], requires_grad=True)
    replacement = torch.tensor([[9.0, 10.0], [11.0, 12.0]], requires_grad=True)
    first_map, second_map = {"position": first}, {"position": second}
    executions = ((first_map, first), (second_map, second), (first_map, replacement))
    for sim_states, current in executions:
        sim_states["position"] = current
        captured = torch.empty_like(current)
        world.capture(captured, sim_states=sim_states)
        torch.testing.assert_close(captured, current.square() * 0.5)
        gradients = torch.autograd.grad(captured.sum(), (first, second, replacement), allow_unused=True)
        for tensor, gradient in zip((first, second, replacement), gradients, strict=True):
            if tensor is current:
                torch.testing.assert_close(gradient, current)
            else:
                assert gradient is None


@pytest.mark.parametrize("shape", [(3, 1), (2,)])
def test_capture_rejects_broadcastable_result_shape(shape: tuple[int, ...]) -> None:
    world = WorldStateManager({"state": StateTerm(capture_state, STATE_QUERY, representation=EuclideanState(2))})
    world.resolve_capture(ManagerTermResolver({STATE_QUERY: "state"}))
    captured = torch.full((3, 2), -1.0)
    with pytest.raises(ValueError, match="shape"):
        world.capture(captured, sim_states={"state": torch.ones(shape)})
    torch.testing.assert_close(captured, torch.full((3, 2), -1.0))


@pytest.mark.parametrize("structured", [False, True])
def test_composed_euclidean_model_features_dynamics_and_loss_vjp(structured: bool) -> None:
    world = composed_state()
    assert world.slices == {"agent": slice(0, 2), "object": slice(2, 5)}
    assert world.size == world.feature_dim == world.prediction_dim == 5
    torch.testing.assert_close(world.error_floor("cpu"), torch.tensor([0.1, 0.1, 0.2, 0.2, 0.2]))
    model = WorldModel(world, context_dim=1, hidden=(8,), structured=structured, action_dim=2)
    state = torch.randn(3, 5, requires_grad=True)
    action, context = torch.randn(3, 2), torch.randn(3, 1)
    torch.testing.assert_close(model.inputs(state, action, context), torch.cat((state, action, context), -1))
    increment = torch.randn(5) * 0.1
    with torch.no_grad():
        model.out_norm.mean.copy_(increment)
    torch.testing.assert_close(model.predict(state, action, context), increment.expand_as(state))
    predicted = model.step(state, action, context)
    torch.testing.assert_close(predicted, state + increment)
    torch.testing.assert_close(model.delta(state, predicted), increment.expand_as(state))
    torch.testing.assert_close(model.targets(state, predicted), increment.expand_as(state))
    torch.testing.assert_close(torch.autograd.grad(predicted.sum(), state)[0], torch.ones_like(state))
    targets = torch.randn(3, 2, 5)
    actions, contexts = torch.randn(3, 2, 2), torch.randn(3, 2, 1)
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    floor = world.error_floor("cpu")
    kernel = FlattenFullLoss(model, floor, 2, 3, normalize_context=lambda value: value)
    kernel.sync_norms(floor)
    current, predictions = state, []
    for step in range(2):
        current = model.step(current, actions[:, step], contexts[:, step])
        predictions.append(current)
    error = model.state_error(torch.stack(predictions, 1), targets)
    expected = ((error / torch.maximum(model.inc_norm.std(), floor)).square().mean(-1) * mask).sum() / 3
    actual = kernel(state, actions, contexts, targets, mask)
    torch.testing.assert_close(actual, expected)
    variables = (state, *model.parameters())
    reference_vjp = torch.autograd.grad(expected, variables)
    actual_vjp = torch.autograd.grad(actual, variables)
    for actual_grad, expected_grad in zip(actual_vjp, reference_vjp, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_duplicate_sim_view_keys_are_rejected() -> None:
    """Two terms claiming the same sim view key never produced a consistent capture."""

    class SharedKeyState(EuclideanState):
        def views(self, state: torch.Tensor) -> Mapping[SimDataQuery, torch.Tensor]:
            return {STATE_QUERY: state}

    combined = WorldStateManager(
        {
            "first": StateTerm(capture_state, STATE_QUERY, representation=SharedKeyState(4)),
            "second": StateTerm(capture_state, STATE_QUERY, representation=SharedKeyState(4)),
        }
    )
    with pytest.raises(ValueError, match="duplicate sim view"):
        combined.views(combined.unpack(torch.zeros(2, 8)))


@pytest.mark.parametrize("structured", [False, True])
def test_mixed_state_model_step_matches_flat_path_and_compiles(structured: bool) -> None:
    particle = ParticleCodec()
    world = WorldStateManager(
        {
            "particle": StateTerm(capture_state, STATE_QUERY, representation=particle),
            "object": StateTerm(capture_state, STATE_QUERY, representation=EuclideanState(3)),
        }
    )
    model = WorldModel(world, context_dim=1, hidden=(8,), structured=structured, action_dim=2)
    with torch.no_grad():
        model.net[-1].weight.normal_(0, 0.01)
        model.out_norm.mean.normal_(0, 0.01)
    state = torch.randn(2, world.size)
    state.requires_grad_()
    action = torch.randn(2, 2, requires_grad=True)
    context = torch.randn(2, 1)
    inputs = model.inputs(state, action, context)
    prediction = run_mlp(model.net, model.in_norm(inputs)) * model.out_norm.std() + model.out_norm.mean
    expected = world.pack(world.integrate(world.unpack(state), prediction, structured=structured, dt=model.dt))
    actual = torch.compile(model.step, backend="aot_eager", fullgraph=True)(state, action, context)
    torch.testing.assert_close(actual, expected)
    assert actual.shape == state.shape
    weight = torch.randn_like(actual)
    variables = (state, action, *model.parameters())
    expected_gradients = torch.autograd.grad(expected, variables, weight)
    actual_gradients = torch.autograd.grad(actual, variables, weight)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("structured", [False, True])
def test_combined_world_model_statistics_preserve_normalizer_updates(structured: bool) -> None:
    import copy

    particle = ParticleCodec()
    world = WorldStateManager(
        {
            "particle": StateTerm(capture_state, STATE_QUERY, representation=particle),
            "object": StateTerm(capture_state, STATE_QUERY, representation=EuclideanState(3)),
        }
    )
    model = WorldModel(world, context_dim=1, hidden=(8,), structured=structured, action_dim=2)
    expected = copy.deepcopy(model)
    # Two updates protect ordered accumulation, not just one batch's moments.
    for _ in range(2):
        state = torch.randn(2, 3, world.size)
        next_state = world.pack(
            world.integrate(world.unpack(state), torch.randn(2, 3, world.prediction_dim) * 0.01, structured=structured)
        )
        action, context = torch.randn(2, 3, 2), torch.randn(2, 3, 1)
        expected.in_norm.update(expected.inputs(state, action, context))
        expected.out_norm.update(expected.targets(state, next_state))
        expected.inc_norm.update(expected.delta(state, next_state))
        model.update_norms(state, next_state, action, context)
    for name in ("in_norm", "out_norm", "inc_norm"):
        actual_buffers = dict(model.get_submodule(name).named_buffers())
        expected_buffers = dict(expected.get_submodule(name).named_buffers())
        for key, value in actual_buffers.items():
            torch.testing.assert_close(value, expected_buffers[key])


@dataclass(frozen=True)
class ParticleState:
    position: torch.Tensor
    velocity: torch.Tensor


def test_mixed_recurrence_masks_lanes_and_preserves_time_major_gradients() -> None:
    # A scalar and a matrix per lane need different mask broadcasting.
    x = torch.arange(8.0).view(2, 2, 2).requires_grad_()
    v = torch.tensor([1.0, 2.0], requires_grad=True)
    initial = {"particle": ParticleState(x, v), "bias": v[:, None]}
    predicted = map_state(lambda leaf: leaf * 3, initial)
    following = select_active(torch.tensor([True, False]), predicted, initial)
    trajectory = stack_states([initial, following], dim=0)
    flat = map_state(lambda leaf: leaf.flatten(0, 1), trajectory)
    torch.testing.assert_close(flat["particle"].position, torch.stack((x[0], x[1], 3 * x[0], x[1])))
    torch.testing.assert_close(flat["particle"].velocity, torch.tensor([1.0, 2.0, 3.0, 2.0]))
    torch.testing.assert_close(flat["bias"].squeeze(-1), flat["particle"].velocity)
    dx, dv = torch.autograd.grad(flat["particle"].position.sum() + flat["bias"].sum(), (x, v))
    torch.testing.assert_close(dv, torch.tensor([4.0, 2.0]))
    torch.testing.assert_close(dx, dv[:, None, None].expand_as(x))


@dataclass(frozen=True)
class HeldTargetCodec(DeterministicState):
    """Deterministic action-driven state term updated from (action, context)."""

    def advance(
        self,
        state: torch.Tensor,
        prediction: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        *,
        structured: bool = False,
        dt: float = 0.02,
    ) -> torch.Tensor:
        del state, prediction, structured, dt
        return action.clamp(-1.0, 1.0) - context[..., : self.size]


def test_deterministic_state_term_updates_from_action_and_context_without_prediction_loss() -> None:
    with pytest.raises(ValueError, match="at least one predicted term"):
        WorldStateManager({"held": StateTerm(capture_state, STATE_QUERY, representation=HeldTargetCodec(size=2))})

    world = WorldStateManager(
        {
            "body": StateTerm(capture_state, STATE_QUERY, representation=EuclideanState(3, error_scale=0.1)),
            "held": StateTerm(capture_state, STATE_QUERY, representation=HeldTargetCodec(size=2)),
        }
    )
    assert world.size == 5
    assert world.feature_dim == 5
    assert world.prediction_dim == 3
    assert world.regression_width == 3
    assert world.prediction_slices == {"body": slice(0, 3), "held": slice(3, 3)}
    torch.testing.assert_close(world.error_floor("cpu"), torch.full((3,), 0.1))

    model = WorldModel(world, context_dim=2, hidden=(8,), action_dim=2)
    assert model.in_dim == 5 + 2 + 2
    assert model.out_dim == 3

    state = torch.randn(4, 5)
    next_state = torch.randn(4, 5)
    action = torch.randn(4, 2)
    context = torch.randn(4, 2)

    # Normalizer updates consume all features (5) but only predicted targets/deltas (3).
    model.update_norms(state, next_state, action, context)
    assert model.in_norm.mean.shape == (9,)
    assert model.out_norm.mean.shape == (3,)
    assert model.inc_norm.mean.shape == (3,)

    # Two-step rollout: different first action produces different second-step WorldModel.inputs().
    a0_left = torch.tensor([[0.8, -0.4]])
    a0_right = torch.tensor([[-0.6, 0.9]])
    a1 = torch.tensor([[0.2, 0.2]])
    s0 = torch.zeros(1, 5)
    ctx = torch.tensor([[0.1, -0.2]])

    s1_left = model.step(s0, a0_left, ctx)
    s1_right = model.step(s0, a0_right, ctx)
    torch.testing.assert_close(s1_left[:, 3:], a0_left.clamp(-1.0, 1.0) - ctx)
    torch.testing.assert_close(s1_right[:, 3:], a0_right.clamp(-1.0, 1.0) - ctx)
    assert not torch.allclose(model.inputs(s1_left, a1, ctx), model.inputs(s1_right, a1, ctx))

    # Multi-step FlattenFullLoss advances deterministic state and excludes it from loss.
    loss_fn = FlattenFullLoss(model, world.error_floor("cpu"), window=3, batch=4, normalize_context=lambda x: x)
    actions = torch.randn(4, 3, 2, requires_grad=True)
    xis = torch.randn(4, 3, 2)
    targets = torch.randn(4, 3, 5)
    mask = torch.ones(4, 3)

    loss_base = loss_fn(state, actions, xis, targets, mask)
    # Perturbing the deterministic slice in targets must not affect the dynamics loss.
    targets_perturbed = targets.clone()
    targets_perturbed[..., 3:] += 100.0
    loss_perturbed = loss_fn(state, actions, xis, targets_perturbed, mask)
    torch.testing.assert_close(loss_base, loss_perturbed)

    grads = torch.autograd.grad(loss_base, (actions, *model.parameters()))
    assert all(torch.isfinite(g).all() for g in grads)
