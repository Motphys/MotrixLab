# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Observation transforms belong to each term, before publication and history."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace

import pytest
import torch
from test_functional_terms import _context
from test_manager_env import _CounterCommandCfg, _ManagerEnvCfg
from test_manager_sim_backend import _core_model, _FakeBackend, _FakeManagerCfg

from motrix_env_core.array.env import EnvObs
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg, ManagerEnv
from motrix_env_core.manager.executor import TorchManagerExecutor
from motrix_env_core.manager.observations import (
    FuncObservationCfg,
    ManagerObservationGroupCfg,
    ObservationTermCfg,
    ObsTerm,
    UniformNoiseCfg,
    assemble_observation_terms,
    create_observation_groups,
)
from motrix_env_core.manager.resolver import resolve_observation_calls
from motrix_env_core.manager.shared import SharedData, SharedDataCfg
from motrix_env_core.mdp.observations import actions_obs
from motrix_env_core.sim.model import ActuatorKpQuery, ModelQuery, SimModel
from motrix_env_core.sim.read import DofPositionQuery, SimDataQuery


def _copy_source(ctx: ManagerContext, source: torch.Tensor) -> torch.Tensor:
    return source[:, :]


@configclass(kw_only=True)
class _SourceCfg(ObservationTermCfg):
    source: torch.Tensor

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(_copy_source, self.source)


def _env(groups: dict[str, ManagerObservationGroupCfg]) -> ManagerEnv:
    # Reuse the existing physics-less action/command fixture, not a second backend.
    env = ManagerEnv(_ManagerEnvCfg(observations=groups, rewards={}, terminations={}), num_envs=2)
    env.physics_step = lambda: None
    env.initialize()
    return env


@pytest.fixture(params=[False, True], ids=["eager", "fullgraph-eager"])
def cheap_compile(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    # Each test owns a different fixed program over the same production kernel code.
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile

    def compile_kernel(fn: Callable, **kwargs: object) -> Callable:
        if request.param:
            return compile_torch(fn, backend="eager", fullgraph=True, dynamic=kwargs["dynamic"])
        return fn

    monkeypatch.setattr(torch, "compile", compile_kernel)


def test_sparse_observations_gather_live_inputs_and_share_model_values(
    cheap_compile: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    query = ActuatorKpQuery()
    # A shared model vector can have the same length as the environment batch.
    gain = torch.arange(1.0, 9.0)

    def compile_model(self: _FakeBackend, queries: Iterable[ModelQuery]) -> SimModel:
        assert tuple(queries) == (query,)
        model = _core_model()
        model.query_values[query] = gain
        return model

    class CounterCfg(_CounterCommandCfg):
        @property
        def simbinding(self) -> dict[str, SimDataQuery]:
            return {"position": DofPositionQuery()}

    @dataclass(frozen=True, slots=True)
    class _SharedPair(SharedData):
        per_env: torch.Tensor
        gain: torch.Tensor
        bias: float

        def slice_rows(self, env_ids: torch.Tensor) -> "_SharedPair":
            return replace(self, per_env=self.per_env[env_ids])

    @configclass(kw_only=True)
    class _SharedPairCfg(SharedDataCfg):
        def __call__(self, ctx: BuildContext) -> SharedData:
            return _SharedPair(
                per_env=torch.arange(ctx.num_envs, dtype=torch.float32)[:, None],
                gain=torch.arange(1.0, ctx.num_envs + 1.0),
                bias=0.5,
            )

    def observe(ctx: ManagerContext, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        counter = ctx.commands["counter"]
        pair = ctx.shared["pair"]
        return torch.cat(
            (
                inputs["position"][:, :1] * inputs["gain"],
                ctx.env_id[:, None],
                ctx.actions["ctrl"].current(),
                counter.command,
                counter.sim["position"],
                (pair.per_env + pair.bias) * pair.gain,
                ctx.metrics["double"].reshape(-1, 1) + ctx.metrics["counter_step_sum"],
                ctx.terminated[:, None],
                ctx.reward[:, None],
                ctx.sim_reset_requested,
            ),
            dim=1,
        )

    monkeypatch.setattr(_FakeBackend, "_compile_model", compile_model)
    term = FuncObservationCfg(func=observe, params={"inputs": {"position": DofPositionQuery(), "gain": query}})
    cfg = _FakeManagerCfg(
        shared={"pair": _SharedPairCfg()},
        commands={"counter": CounterCfg()},
        observations={"policy": {"sensor": term}},
    )
    env = ManagerEnv(cfg, num_envs=8, backend="fake-manager")
    env.initialize()
    env.sim.dof_pos[:, 0].copy_(gain)
    env.step(gain[:, None] / 8)
    ctx = env._manager_context
    ctx.commands["counter"].command[:, 0].copy_(gain)
    ctx.metrics["double"].copy_(gain.reshape_as(ctx.metrics["double"]))
    ctx.reward.copy_(-gain)
    ctx.terminated[6] = True
    ctx.sim_reset_requested[0] = True
    manager = env._observation_manager
    expected = manager.preview(torch.arange(8)).obs.policy
    for ids in (torch.tensor([6, 0]), torch.tensor([3])):
        before = manager.observation.policy.clone()
        assert torch.equal(manager.preview(ids).obs.policy, expected[ids])
        assert torch.equal(manager.observation.policy, before)
        manager.publish_reset(ids)
        before[ids] = expected[ids]
        assert torch.equal(manager.observation.policy, before)


def test_sparse_preview_does_not_mis_slice_ambiguous_shared_gain(cheap_compile: None) -> None:
    @configclass(kw_only=True)
    class _SharedGainCfg(SharedDataCfg):
        def __call__(self, ctx: BuildContext) -> torch.Tensor:
            return torch.arange(1.0, ctx.num_envs + 1.0)

    def observe(ctx: ManagerContext, position: torch.Tensor = DofPositionQuery()) -> torch.Tensor:
        return position[:, :1] * ctx.shared["gain"]

    cfg = _FakeManagerCfg(
        shared={"gain": _SharedGainCfg()},
        observations={"policy": {"sensor": FuncObservationCfg(func=observe)}},
    )
    env = ManagerEnv(cfg, num_envs=8, backend="fake-manager")
    env.initialize()
    env.sim.dof_pos[:, 0].copy_(torch.arange(1.0, 9.0))
    env._refresh_sim_reads()
    manager = env._observation_manager
    expected = manager.preview(torch.arange(8)).obs.policy
    ids = torch.tensor([3])
    assert torch.equal(manager.preview(ids).obs.policy, expected[ids])


def test_sparse_preview_handles_per_env_constant_bias_with_sim_query(cheap_compile: None) -> None:
    bias = torch.arange(8, dtype=torch.float32)[:, None] * 10.0
    sparse_batches = []

    def biased(ctx: ManagerContext, position: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return position[:, :1] + bias

    def pure(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
        sparse_batches.append(position.shape[0])
        return position[:, :1]

    cfg = _FakeManagerCfg(
        observations={
            "policy": {
                "biased": FuncObservationCfg(func=biased, params={"position": DofPositionQuery(), "bias": bias}),
                "pure": FuncObservationCfg(func=pure, params={"position": DofPositionQuery()}),
            }
        }
    )
    env = ManagerEnv(cfg, num_envs=8, backend="fake-manager")
    env.initialize()
    env.sim.dof_pos[:, 0].copy_(torch.arange(1.0, 9.0))
    env._refresh_sim_reads()
    manager = env._observation_manager
    expected = manager.preview(torch.arange(8)).obs.policy
    sparse_batches.clear()
    ids = torch.tensor([6, 1])
    assert torch.equal(manager.preview(ids).obs.policy, expected[ids])
    assert sparse_batches == [2]


def test_sparse_constant_batch_preserves_history_and_borrowed_source(cheap_compile: None) -> None:
    source = torch.arange(8)[:, None]
    term = _SourceCfg(source=source, scale=2.0, history_length=2)
    cfg = _ManagerEnvCfg(observations={"policy": {"signal": term}}, rewards={}, terminations={})
    env = ManagerEnv(cfg, num_envs=8)
    env.initialize()
    manager = env._observation_manager
    ids = torch.tensor([7, 2])
    source.add_(10)
    preview = manager.preview(ids)
    expected = torch.stack((ids, ids + 10), dim=1).float() * 2
    torch.testing.assert_close(preview.obs.policy, expected)
    manager.publish_reset(ids)
    torch.testing.assert_close(manager.observation.policy[ids], expected[:, -1:].expand(-1, 2))
    source.zero_()
    torch.testing.assert_close(preview.obs.policy, expected)


def test_sparse_noise_clip_scale_own_borrowed_views(cheap_compile: None) -> None:
    source = torch.tensor([[-1.0, 0.0, 0.49, 1.0]])
    original = source.clone()

    def observe(ctx: ManagerContext, source: torch.Tensor) -> torch.Tensor:
        return source.expand(ctx.env_id.numel(), -1)

    term = FuncObservationCfg(
        func=observe, params={"source": source}, noise=UniformNoiseCfg(amplitude=0.05), clip=(-0.5, 0.5), scale=-3.0
    )
    group = ManagerObservationGroupCfg(terms={"signal": term}, enable_corruption=True)
    env = ManagerEnv(_ManagerEnvCfg(observations={"policy": group}, rewards={}, terminations={}), num_envs=8)
    env.initialize()
    manager = env._observation_manager
    ids = torch.tensor([5, 1])
    preview = manager.preview(ids).obs.policy
    manager.publish_reset(ids)
    reset = manager.observation.policy[ids]
    for values in (preview, reset):
        assert values.shape == (2, 4)
        assert bool((values >= (original + 0.05).clamp(-0.5, 0.5) * -3.0).all())
        assert bool((values <= (original - 0.05).clamp(-0.5, 0.5) * -3.0).all())
    assert not torch.equal(preview, reset)
    assert torch.equal(source, original)


def test_sparse_capture_only_evaluates_truncated_simulator_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    batches = []

    def observe(ctx: ManagerContext, position: torch.Tensor = DofPositionQuery()) -> torch.Tensor:
        batches.append(position.shape[0])
        return position

    term = FuncObservationCfg(func=observe, scale=3.0)
    cfg = _FakeManagerCfg(observations={"policy": {"signal": term}}, max_episode_seconds=0.03)
    env = ManagerEnv(cfg, num_envs=16, backend="fake-manager")
    env.initialize()
    env.state.episode_steps[9] = cfg.max_episode_steps - 1
    batches.clear()
    state = env.step(torch.zeros(16, 1))
    assert batches == [1, 16]
    assert state.final_obs is not None
    torch.testing.assert_close(state.final_obs.env_ids, torch.tensor([9]))
    torch.testing.assert_close(state.final_obs.obs.policy, state.obs.policy[[0]])


def test_noise_then_clip_then_scale_without_mutating_source(cheap_compile: None) -> None:
    source = torch.tensor([[-0.4, 0.4, 1.0], [-1.0, 0.0, 0.25]])
    original = source.clone()
    term = _SourceCfg(source=source, noise=UniformNoiseCfg(amplitude=0.8), clip=(-0.5, 0.5), scale=-3.0)
    group = ManagerObservationGroupCfg(terms={"state": term}, enable_corruption=True)
    env = _env({"policy": group})
    seed = 42
    torch.manual_seed(seed)
    # Independent seeded draws distinguish clipping before noise and scaling before clipping.
    draws = torch.rand_like(source)
    expected = (source + (draws * 2 - 1) * 0.8).clamp(-0.5, 0.5) * -3.0
    torch.manual_seed(seed)
    env.compute_observation(env.state)
    torch.testing.assert_close(env.state.obs.policy, expected)
    torch.testing.assert_close(source, original, rtol=0, atol=0)
    first = env.state.obs.policy.clone()
    env.compute_observation(env.state)
    assert not torch.equal(first, env.state.obs.policy)
    torch.testing.assert_close(source, original, rtol=0, atol=0)


@pytest.mark.parametrize("amplitude,enabled", [(0.0, True), (2.0, False), (2.0, None)])
def test_group_noise_switch_retains_clip_scale_and_does_not_draw(
    cheap_compile: None, amplitude: float, enabled: bool | None
) -> None:
    source = torch.tensor([[-3.0, 0.25], [2.0, -0.25]])
    original = source.clone()
    group = ManagerObservationGroupCfg(
        terms={
            "state": _SourceCfg(source=source, noise=UniformNoiseCfg(amplitude=amplitude), clip=(-1.0, 1.0), scale=2.0)
        }
    )
    if enabled is not None:
        group.enable_corruption = enabled
    env = _env({"policy": group})
    before = torch.get_rng_state().clone()
    env.compute_observation(env.state)
    torch.testing.assert_close(env.state.obs.policy, torch.tensor([[-2.0, 0.5], [2.0, -0.5]]))
    assert torch.equal(before, torch.get_rng_state())
    torch.testing.assert_close(source, original, rtol=0, atol=0)


def test_noise_switch_is_local_to_each_group(cheap_compile: None) -> None:
    source = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    original = source.clone()
    term = _SourceCfg(source=source, noise=UniformNoiseCfg(amplitude=0.5), scale=2.0)
    env = _env(
        {
            "policy": ManagerObservationGroupCfg(terms={"state": term}, enable_corruption=True),
            "value": ManagerObservationGroupCfg(terms={"state": term}, enable_corruption=False),
        }
    )
    torch.testing.assert_close(env.state.obs["value"], original * 2.0)
    assert not torch.equal(env.state.obs.policy, env.state.obs["value"])
    assert bool(((env.state.obs.policy - original * 2.0).abs() <= 1.0).all())
    torch.testing.assert_close(source, original, rtol=0, atol=0)


def test_groups_transform_independently_and_history_preview_partial_reset(cheap_compile: None) -> None:
    source = torch.tensor([[-2.0, 0.25], [0.5, 2.0]])
    term = _SourceCfg(source=source, clip=(-1.0, 1.0), scale=-3.0)
    env = _env(
        {
            "policy": ManagerObservationGroupCfg(terms={"state": term}, history_length=3, flatten_history_dim=False),
            "value": ManagerObservationGroupCfg(terms={"state": _SourceCfg(source=source, scale=-1.0)}),
        }
    )
    first = torch.tensor([[3.0, -0.75], [-1.5, -3.0]])
    expected = first[:, None].expand(-1, 3, -1).clone()
    torch.testing.assert_close(env.state.obs.policy, expected)
    torch.testing.assert_close(env.state.obs["value"], -source)
    source.copy_(torch.tensor([[0.25, -0.5], [-0.25, 0.5]]))
    second = torch.tensor([[-0.75, 1.5], [0.75, -1.5]])
    preview = env._observation_manager.preview(torch.tensor([1]))
    torch.testing.assert_close(preview.obs.policy, torch.stack((first[1], first[1], second[1]))[None])
    torch.testing.assert_close(env.state.obs.policy, expected)
    state = env.step(torch.zeros(2, 1))
    expected = torch.stack((first, first, second), dim=1)
    torch.testing.assert_close(state.obs.policy, expected)
    held_preview = preview.obs.policy.clone()
    source[0].copy_(torch.tensor([3.0, -3.0]))
    env.reset(torch.tensor([0]))
    env.reset_observation(env.state, env_ids=torch.tensor([0]))
    expected[0] = torch.tensor([-3.0, 3.0]).expand(3, -1)
    torch.testing.assert_close(env.state.obs.policy, expected)
    torch.testing.assert_close(preview.obs.policy, held_preview)
    torch.testing.assert_close(source, torch.tensor([[3.0, -3.0], [-0.25, 0.5]]))
    published = env.state.obs.policy.clone()
    env.reset(torch.empty(0, dtype=torch.long), sim_reset_ids=torch.tensor([1]))
    torch.testing.assert_close(env.state.obs.policy, published)
    source[1].copy_(torch.tensor([0.5, -0.5]))
    state = env.step(torch.zeros(2, 1))
    torch.testing.assert_close(state.obs.policy[:, :-1], published[:, 1:])
    torch.testing.assert_close(state.obs.policy[1, -1], torch.tensor([-1.5, 1.5]))


@pytest.mark.parametrize(
    "options,error,match",
    [
        ({"noise": UniformNoiseCfg(amplitude=-0.1)}, ValueError, "noise.amplitude.*non-negative"),
        ({"noise": UniformNoiseCfg(amplitude=float("nan"))}, ValueError, "noise.amplitude.*finite"),
        ({"noise": UniformNoiseCfg(amplitude=float("inf"))}, ValueError, "noise.amplitude.*finite"),
        ({"noise": UniformNoiseCfg(amplitude=True)}, ValueError, "noise.amplitude.*finite"),
        ({"noise": 0.1}, TypeError, "noise must be UniformNoiseCfg"),
        ({"clip": (1.0, -1.0)}, ValueError, "clip minimum"),
        ({"clip": (0.0,)}, ValueError, "clip must be"),
        ({"clip": (-1.0, 0.0, 1.0)}, ValueError, "clip must be"),
        ({"clip": (-float("inf"), 1.0)}, ValueError, "clip.*finite"),
        ({"clip": (0.0, float("nan"))}, ValueError, "clip.*finite"),
        ({"scale": (1.0,)}, ValueError, "scale.*finite"),
        ({"scale": (1.0, float("nan"))}, ValueError, "scale.*finite"),
        ({"scale": float("inf")}, ValueError, "scale.*finite"),
        ({"scale": True}, ValueError, "scale.*finite"),
    ],
)
def test_invalid_postprocessing_rejected_at_build(options: dict, error: type[Exception], match: str) -> None:
    cfg = ManagerBasedEnvCfg(
        observations={
            "policy": ManagerObservationGroupCfg(terms={"state": _SourceCfg(source=torch.zeros(2, 2), **options)})
        }
    )
    ctx = BuildContext(cfg=cfg, actions={}, commands={}, num_envs=2, seed=0)
    with pytest.raises(error, match=match):
        create_observation_groups(cfg, _context(), resolve_observation_calls(assemble_observation_terms(cfg, ctx)))


def test_invalid_group_switch_rejected_at_build() -> None:
    cfg = ManagerBasedEnvCfg(
        observations={
            "policy": ManagerObservationGroupCfg(
                terms={"state": _SourceCfg(source=torch.zeros(2, 2))}, enable_corruption=1
            )
        }
    )
    ctx = BuildContext(cfg=cfg, actions={}, commands={}, num_envs=2, seed=0)
    with pytest.raises(TypeError, match="enable_corruption must be a bool"):
        create_observation_groups(cfg, _context(), resolve_observation_calls(assemble_observation_terms(cfg, ctx)))


def test_action_config_executes_postprocessing(cheap_compile: None) -> None:
    term = FuncObservationCfg(
        func=actions_obs,
        params={"action_name": "test"},
        noise=UniformNoiseCfg(amplitude=0.0),
        clip=(-0.2, 0.2),
        scale=-2.0,
    )
    env = ManagerEnv(_ManagerEnvCfg(observations={"policy": {"action": term}}, rewards={}, terminations={}), num_envs=2)
    env.physics_step = lambda: None
    env.initialize()
    state = env.step(torch.tensor([[0.5], [-0.1]]))
    torch.testing.assert_close(state.obs.policy, torch.tensor([[-0.4], [0.2]]))


@pytest.mark.parametrize("flatten", [True, False])
@pytest.mark.parametrize("backend", ["eager", pytest.param("inductor", marks=pytest.mark.slow)])
def test_fused_history_publication_reuses_fullgraph_across_slots_and_resets(
    flatten: bool, backend: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """Publication stays in each group's graph across borrowed slots and masks."""
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    groups = {
        name: ManagerObservationGroupCfg(
            terms={
                "long": _SourceCfg(source=source, history_length=3, flatten_history_dim=flatten),
                "short": _SourceCfg(
                    source=source[:, :1], history_length=1 if flatten else 3, flatten_history_dim=flatten
                ),
            }
        )
        for name in ("policy", "value")
    }
    env = _env(groups)
    manager = env._observation_manager
    from torch._dynamo.backends.registry import lookup_backend

    compiled_graphs = []
    compile_backend = lookup_backend(backend)

    def counted_backend(graph: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable:
        compiled_graphs.append(graph)
        return compile_backend(graph, inputs)

    monkeypatch.setattr(
        torch, "compile", lambda fn, **kwargs: compile_torch(fn, backend=counted_backend, fullgraph=True, dynamic=False)
    )
    runtime = TorchManagerExecutor(
        env._compiled_manager_program,
        reward_weights=env._torch_executor.reward_weights,
        action_manager=env._action_manager,
        event_manager=env._event_manager,
        observation_manager=env._observation_manager,
    )
    manager.bind_observe_kernel(runtime.observe, publish_kernel=runtime.publish_observation)
    long = source[:, None].expand(-1, 3, -1).clone()
    short = source[:, None, :1].expand(-1, 1 if flatten else 3, -1).clone()
    for step in range(4):
        held = manager.observation
        saved = {name: held[name].clone() for name in groups}
        source.add_(10)
        manager.begin_step()
        reset_ids = torch.tensor([step % 2])
        manager.reset(reset_ids)
        manager.commit()
        long = torch.cat((long[:, 1:], source[:, None]), dim=1)
        short = torch.cat((short[:, 1:], source[:, None, :1]), dim=1)
        long[reset_ids] = source[reset_ids, None]
        short[reset_ids] = source[reset_ids, None, :1]
        expected = (
            torch.cat((long.flatten(1), short.flatten(1)), dim=-1) if flatten else torch.cat((long, short), dim=-1)
        )
        for name in groups:
            torch.testing.assert_close(manager.observation[name], expected)
            torch.testing.assert_close(held[name], saved[name])
        assert not manager._history_reset.any()
    assert len(compiled_graphs) == 2
    # Both history append/reset selection and publication must be traced, not
    # silently run after a graph break in an eager manager post-pass.
    for graph in compiled_graphs:
        assert any(node.target is torch.where for node in graph.graph.nodes)


@pytest.mark.slow
def test_inductor_fullgraph_group_reuses_graph_for_inplace_source_updates(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    from torch._dynamo.backends.registry import lookup_backend

    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    compile_torch = torch.compile
    # Initialize lifecycle fixtures eagerly; only the real observation group is compiled below.
    monkeypatch.setattr(torch, "compile", lambda fn, **kwargs: fn)
    source = torch.tensor([[-2.0, 0.0], [0.5, 2.0]])
    env = _env(
        {
            "policy": ManagerObservationGroupCfg(
                terms={
                    "state": _SourceCfg(
                        source=source, noise=UniformNoiseCfg(amplitude=0.25), clip=(-1.0, 1.0), scale=-3.0
                    )
                },
                enable_corruption=True,
            )
        }
    )
    compile_count = 0
    inductor = lookup_backend("inductor")

    def counted_backend(graph: torch.fx.GraphModule, inputs: list[torch.Tensor]) -> Callable:
        nonlocal compile_count
        compile_count += 1
        return inductor(graph, inputs)

    monkeypatch.setattr(
        torch, "compile", lambda fn, **kwargs: compile_torch(fn, backend=counted_backend, fullgraph=True, dynamic=False)
    )
    runtime = TorchManagerExecutor(
        env._compiled_manager_program,
        reward_weights=env._torch_executor.reward_weights,
        action_manager=env._action_manager,
        event_manager=env._event_manager,
        observation_manager=env._observation_manager,
    )
    output = EnvObs({"policy": torch.empty_like(source)})
    pointer = source.data_ptr()
    for shift in (0.0, 0.1, -0.3, 0.4):
        source.add_(shift)
        original = source.clone()
        runtime.observe(output)
        # Inductor RNG is not required to equal eager RNG: protect the transform envelope.
        low = (source - 0.25).clamp(-1.0, 1.0) * -3.0
        high = (source + 0.25).clamp(-1.0, 1.0) * -3.0
        assert bool((output.policy >= torch.minimum(low, high) - 1e-6).all())
        assert bool((output.policy <= torch.maximum(low, high) + 1e-6).all())
        torch.testing.assert_close(source, original, rtol=0, atol=0)
        assert source.data_ptr() == pointer
    assert compile_count == 1
