# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Observation transforms belong to each term, before publication and history."""

from collections.abc import Callable

import pytest
import torch
from omegaconf import OmegaConf
from test_functional_terms import _context
from test_manager_env import _ManagerEnvCfg

from motrix_env_core.array.env import EnvObs
from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg, ManagerEnv
from motrix_env_core.manager.observations import (
    ManagerObservationGroupCfg,
    ObservationTermCfg,
    ObsTerm,
    UniformNoiseCfg,
    assemble_observation_terms,
    create_observation_groups,
)
from motrix_env_core.mdp.observations import ActionsObsCfg
from motrix_env_core.torch_manager.runtime import TorchManagerRuntime


def _copy_source(ctx: ManagerContext, source: torch.Tensor) -> torch.Tensor:
    return source[:, :]


@configclass(kw_only=True)
class _SourceCfg(ObservationTermCfg):
    source: torch.Tensor

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(_copy_source, self.source)


@configclass(kw_only=True)
class _GroupCfg(ManagerObservationGroupCfg):
    state: _SourceCfg


def _env(groups: dict[str, _GroupCfg]) -> ManagerEnv:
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
            return compile_torch(fn, backend="eager", fullgraph=True, dynamic=False)
        return fn

    monkeypatch.setattr(torch, "compile", compile_kernel)


def test_noise_then_clip_then_scale_without_mutating_source(cheap_compile: None) -> None:
    source = torch.tensor([[-0.4, 0.4, 1.0], [-1.0, 0.0, 0.25]])
    original = source.clone()
    term = _SourceCfg(source=source, noise=UniformNoiseCfg(amplitude=0.8), clip=(-0.5, 0.5), scale=-3.0)
    env = _env({"policy": _GroupCfg(state=term, enable_corruption=True)})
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
    group = _GroupCfg(
        state=_SourceCfg(source=source, noise=UniformNoiseCfg(amplitude=amplitude), clip=(-1.0, 1.0), scale=2.0)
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
            "policy": _GroupCfg(state=term, enable_corruption=True),
            "value": _GroupCfg(state=term, enable_corruption=False),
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
            "policy": _GroupCfg(state=term, history_length=3, flatten_history_dim=False),
            "value": _GroupCfg(state=_SourceCfg(source=source, scale=-1.0)),
        }
    )
    first = torch.tensor([[3.0, -0.75], [-1.5, -3.0]])
    expected = first[:, None].expand(-1, 3, -1).clone()
    torch.testing.assert_close(env.state.obs.policy, expected)
    torch.testing.assert_close(env.state.obs["value"], -source)
    source.copy_(torch.tensor([[0.25, -0.5], [-0.25, 0.5]]))
    second = torch.tensor([[-0.75, 1.5], [0.75, -1.5]])
    preview = env.observation_manager.preview(torch.tensor([1]))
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
    cfg = ManagerBasedEnvCfg(observations={"policy": _GroupCfg(state=_SourceCfg(source=torch.zeros(2, 2), **options))})
    ctx = BuildContext(cfg=cfg, actions={}, commands={}, num_envs=2, seed=0)
    with pytest.raises(error, match=match):
        create_observation_groups(cfg, _context(), assemble_observation_terms(cfg, ctx))


def test_invalid_group_switch_rejected_at_build() -> None:
    cfg = ManagerBasedEnvCfg(
        observations={"policy": _GroupCfg(state=_SourceCfg(source=torch.zeros(2, 2)), enable_corruption=1)}
    )
    ctx = BuildContext(cfg=cfg, actions={}, commands={}, num_envs=2, seed=0)
    with pytest.raises(TypeError, match="enable_corruption must be a bool"):
        create_observation_groups(cfg, _context(), assemble_observation_terms(cfg, ctx))


def test_structured_config_roundtrip_executes_postprocessing(cheap_compile: None) -> None:
    # Tensor-free public configs must survive the Hydra/OmegaConf boundary.
    term = OmegaConf.to_object(
        OmegaConf.structured(
            ActionsObsCfg(action_name="test", noise=UniformNoiseCfg(amplitude=0.0), clip=(-0.2, 0.2), scale=-2.0)
        )
    )
    env = ManagerEnv(_ManagerEnvCfg(observations={"policy": {"action": term}}, rewards={}, terminations={}), num_envs=2)
    env.physics_step = lambda: None
    env.initialize()
    state = env.step(torch.tensor([[0.5], [-0.1]]))
    torch.testing.assert_close(state.obs.policy, torch.tensor([[-0.4], [0.2]]))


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
            "policy": _GroupCfg(
                state=_SourceCfg(source=source, noise=UniformNoiseCfg(amplitude=0.25), clip=(-1.0, 1.0), scale=-3.0),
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
    runtime = TorchManagerRuntime(env, env._compiled_manager_program)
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
