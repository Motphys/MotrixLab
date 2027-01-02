# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Episode reductions and per-boundary raw outputs without a simulator runtime."""

from typing import Literal

import pytest
import torch

from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.metrics import FuncMetricCfg, MetricsManager


def _sample(ctx: ManagerContext, scale: float = 2.0) -> torch.Tensor:
    return ctx.env_id.to(torch.float32) * scale


def _manager(reduction: Literal["mean", "sum", "last", "max"]) -> MetricsManager:
    context = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=4, seed=1)
    manager = MetricsManager(4)
    manager.build_terms({"score": FuncMetricCfg(func=_sample, reduce=reduction)}, context)
    return manager


def _assert_ended(manager: MetricsManager, total: float, count: int) -> None:
    ended = manager.episode_metrics["score"]
    assert ended.total.shape == ended.count.shape == (4,)
    assert ended.total.dtype == torch.float64
    assert ended.count.dtype == torch.int64
    assert ended.total.sum().item() == total
    assert ended.count.sum().item() == count
    assert set(manager.metrics) == {"step/score"}


def _assert_empty(manager: MetricsManager) -> None:
    _assert_ended(manager, 0.0, 0)


@pytest.mark.parametrize(
    ("reduction", "first_total", "remaining_total"),
    [("mean", 35.0, -8.0), ("sum", 70.0, -24.0), ("last", 30.0, -4.0), ("max", 50.0, -4.0)],
)
def test_episode_reductions_gather_selected_rows_and_keep_unreset_episodes(
    reduction: Literal["mean", "sum", "last", "max"], first_total: float, remaining_total: float
) -> None:
    manager = _manager(reduction)
    assert set(manager.metrics) == {"step/score"}
    _assert_empty(manager)
    # Initialization and repeated zero-step resets must not create episodes.
    assert manager.reset(torch.tensor([3, 1])) is None
    assert manager.reset(torch.empty(0, dtype=torch.long)) is None
    _assert_empty(manager)

    manager.accumulate("score", torch.tensor([-2.0, 10.0, -4.0, 30.0]))
    manager.accumulate("score", torch.tensor([-6.0, 20.0, -8.0, 10.0]))
    step_view = manager.metrics["step/score"]
    assert manager.reset(torch.tensor([3, 1])) is None
    assert manager.reset(torch.tensor([1, 3])) is None
    _assert_ended(manager, first_total, 2)
    assert manager.metrics["step/score"] is step_view
    torch.testing.assert_close(step_view, torch.tensor([-6.0, 20.0, -8.0, 10.0]))

    manager.begin_step()
    _assert_empty(manager)
    manager.accumulate("score", torch.tensor([-1.0, 7.0, -3.0, 4.0]))
    # A new step must not clear unfinished lanes 0/2, including negative maxima.
    manager.reset(torch.tensor([2, 0]))
    _assert_ended(manager, remaining_total, 2)
    manager.begin_step()
    # Lanes 1 and 3 started fresh after the first partial reset.
    manager.reset(torch.tensor([1, 3]))
    _assert_ended(manager, 11.0, 2)


def test_same_boundary_mean_weights_episodes_across_reset_batches_and_reused_lanes() -> None:
    manager = _manager("mean")
    manager.accumulate("score", torch.tensor([2.0, 10.0, 20.0, 30.0]))
    manager.reset(torch.tensor([0]))
    manager.accumulate("score", torch.tensor([6.0, 14.0, 24.0, 34.0]))
    manager.reset(torch.tensor([3, 1, 2]))
    # Episode means are 2, 12, 22, 32. A mean of reset batches or
    # pooling timestep samples would give a different result.
    # Reusing lane 0 in the same boundary preserves its earlier completion.
    manager.reset(torch.tensor([0, 1, 2, 3]))
    _assert_ended(manager, 74.0, 5)
    manager.begin_step()
    manager.reset(torch.arange(4))
    _assert_empty(manager)


def test_reset_stages_outputs_without_batch_reduction_or_host_scalar_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _manager("mean")
    manager.accumulate("score", torch.tensor([2.0, 10.0, 20.0, 30.0]))

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("reset must not reduce a batch or read a host scalar")

    with monkeypatch.context() as hooks:
        hooks.setattr(torch.Tensor, "item", forbidden)
        for method in ("sum", "mean", "max"):
            hooks.setattr(torch.Tensor, method, forbidden)
            hooks.setattr(torch, method, forbidden)
        manager.reset(torch.tensor([3, 1]))
        manager.reset(torch.empty(0, dtype=torch.long))
    _assert_ended(manager, 40.0, 2)


@pytest.mark.parametrize("reduction", ["mean", "sum", "last", "max"])
def test_accumulate_remains_fullgraph_compilable(
    reduction: Literal["mean", "sum", "last", "max"], request: pytest.FixtureRequest
) -> None:
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    manager = _manager(reduction)
    accumulate = torch.compile(lambda value: manager.accumulate("score", value), backend="eager", fullgraph=True)
    accumulate(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    accumulate(torch.tensor([3.0, 4.0, 5.0, 6.0]))
    manager.reset(torch.tensor([3, 1]))
    expected = {"mean": 8.0, "sum": 16.0, "last": 10.0, "max": 10.0}
    _assert_ended(manager, expected[reduction], 2)


@pytest.mark.parametrize("shape", [(), (1,), (4, 1), (3,)])
def test_metric_samples_must_have_one_scalar_per_environment(shape: tuple[int, ...]) -> None:
    manager = _manager("mean")
    with pytest.raises(ValueError, match=r"score.*shape|shape.*score"):
        manager.accumulate("score", torch.zeros(shape))
    torch.testing.assert_close(manager.metrics["step/score"], torch.zeros(4))
    assert manager.reset(torch.arange(4)) is None
    _assert_empty(manager)


def test_metric_samples_reject_non_tensors_before_mutating_state() -> None:
    manager = _manager("mean")
    with pytest.raises(TypeError, match=r"score.*Tensor|Tensor.*score"):
        manager.accumulate("score", [1.0, 2.0, 3.0, 4.0])
    assert manager.reset(torch.arange(4)) is None
    torch.testing.assert_close(manager.metrics["step/score"], torch.zeros(4))
    _assert_empty(manager)


def test_registered_metrics_borrow_storage_and_reserve_one_namespace() -> None:
    manager = MetricsManager(4)
    backing = torch.arange(4, dtype=torch.float32)
    manager.register({"command/value": backing})
    assert manager.metrics["command/value"] is backing
    manager.reserve(("termination/fall",))
    with pytest.raises(ValueError, match="Duplicate metric name"):
        manager.register({"termination/fall": torch.zeros(4)})
    assert "termination/fall" not in manager.metrics
    # A rejected declaration must not partially register earlier names.
    with pytest.raises(ValueError, match="Duplicate metric name"):
        manager.register({"fresh": torch.zeros(4), "command/value": torch.zeros(4)})
    manager.register({"fresh": torch.ones(4)})
    backing.add_(1)
    torch.testing.assert_close(manager.metrics["command/value"], backing)


def test_functional_metric_binds_explicit_and_default_parameters() -> None:
    context = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, num_envs=4, seed=1)
    manager = MetricsManager(4)
    manager.build_terms(
        {"default": FuncMetricCfg(func=_sample), "explicit": FuncMetricCfg(func=_sample, params={"scale": 3.0})},
        context,
    )
    assert set(manager.terms) == {"default", "explicit"}
    assert manager.terms["default"].kwargs == {"scale": 2.0}
    assert manager.terms["explicit"].kwargs == {"scale": 3.0}
