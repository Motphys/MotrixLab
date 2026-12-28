# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Low-cost control delay contracts without simulator dependencies."""

import torch

from motrix_env_core.manager.control_delay import ActuatorDelayGroup, ActuatorDelayRuntime, ControlBinding


def _runtime(
    rows: int = 2,
    groups: tuple[ActuatorDelayGroup, ...] | None = None,
    columns: int = 1,
) -> ActuatorDelayRuntime:
    if groups is None:
        groups = (ActuatorDelayGroup("motor", torch.tensor([0]), 2, 2),)
    delay = ActuatorDelayRuntime(rows, columns, groups)
    delay.reset(None, torch.zeros(rows, columns), {})
    return delay


def _request(delay: ActuatorDelayRuntime, values: list[list[float]]) -> torch.Tensor:
    tensor = torch.tensor(values, dtype=torch.float32)
    controls = {"ctrl": ControlBinding(torch.arange(tensor.shape[1]), tensor)}
    delay.write(None, controls)
    return tensor


def _timeline(delay: ActuatorDelayRuntime, ticks: int) -> torch.Tensor:
    result = []
    for _ in range(ticks):
        delay.advance()
        result.append(delay.applied.clone())
    return torch.stack(result)


def test_history_spans_policy_writes_without_requeuing_applied_values() -> None:
    delay = _runtime()
    values = _request(delay, [[3], [4]])
    torch.testing.assert_close(
        _timeline(delay, 4)[:, :, 0], torch.tensor([[0.0, 0.0], [0.0, 0.0], [3.0, 4.0], [3.0, 4.0]])
    )
    _request(delay, [[5], [6]])
    torch.testing.assert_close(
        _timeline(delay, 4)[:, :, 0], torch.tensor([[3.0, 4.0], [3.0, 4.0], [5.0, 6.0], [5.0, 6.0]])
    )
    torch.testing.assert_close(values, torch.tensor([[3.0], [4.0]]))


def test_sampling_is_seeded_shared_per_group_independent_and_reset_fixed() -> None:
    groups = (
        ActuatorDelayGroup("pair", torch.tensor([0, 1]), 0, 3),
        ActuatorDelayGroup("other", torch.tensor([2]), 0, 3),
    )
    torch.manual_seed(42)
    delay = _runtime(64, groups, 3)
    _request(delay, [[1, 1, 1]] * 64)
    timeline = _timeline(delay, 4)
    torch.testing.assert_close(timeline[:, :, 0], timeline[:, :, 1])
    assert torch.any(timeline[:, :, 1] != timeline[:, :, 2])
    assert torch.all(timeline.diff(dim=0) >= 0)
    assert len(torch.unique(timeline[:, :, 0].argmax(dim=0))) > 1
    torch.manual_seed(42)
    delay.reset(None, torch.zeros(64, 3), {})
    _request(delay, [[1, 1, 1]] * 64)
    torch.testing.assert_close(_timeline(delay, 4), timeline)


def test_partial_reset_preserves_other_rows_and_control_clock() -> None:
    delay = _runtime()
    _request(delay, [[3], [4]])
    delay.advance()
    delay.reset(torch.tensor([0]), torch.zeros(2, 1), {})
    torch.testing.assert_close(_timeline(delay, 2)[:, :, 0], torch.tensor([[0.0, 0.0], [0.0, 4.0]]))
    torch.testing.assert_close(delay.requested[:, 0], torch.tensor([0.0, 4.0]))


def test_full_actuator_initial_controls_explicit_precedence_and_history_backfill() -> None:
    delay = _runtime(columns=3, groups=(ActuatorDelayGroup("pair", torch.tensor([0, 1]), 2, 2),))
    initial = torch.tensor([[0.3, 8.0, 9.0], [0.4, 11.0, 12.0]])
    delay.reset(None, initial, {})
    torch.testing.assert_close(delay.applied, initial)
    overrides = (
        ControlBinding(torch.tensor([0, 2]), torch.tensor([[0.5, 15.0], [0.7, 16.0]])),
        ControlBinding(torch.tensor([0]), torch.tensor([[0.6], [0.8]])),
    )
    delay.reset_bindings(torch.tensor([0]), initial, overrides)
    expected = torch.tensor([[0.6, 8.0, 15.0], [0.4, 11.0, 12.0]])
    torch.testing.assert_close(delay.requested, expected)
    torch.testing.assert_close(_timeline(delay, 4), expected.expand(4, -1, -1))
    torch.testing.assert_close(initial, torch.tensor([[0.3, 8.0, 9.0], [0.4, 11.0, 12.0]]))


def test_partial_write_uses_original_rows_and_updates_only_immediate_columns() -> None:
    delay = _runtime(rows=4, columns=3)
    values = torch.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
    delay.write_bindings(torch.tensor([3, 1]), (ControlBinding(torch.tensor([0, 2]), values),))
    torch.testing.assert_close(
        delay.requested, torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 20.0], [0.0, 0.0, 0.0], [4.0, 0.0, 40.0]])
    )
    expected = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 20.0], [0.0, 0.0, 0.0], [0.0, 0.0, 40.0]])
    torch.testing.assert_close(delay.applied, expected)
    torch.testing.assert_close(_timeline(delay, 2), expected.expand(2, -1, -1))
    delay.advance()
    torch.testing.assert_close(delay.applied, delay.requested)


def test_partial_reset_samples_only_selected_rows_and_preserves_other_lags() -> None:
    groups = (ActuatorDelayGroup("motor", torch.tensor([0]), 0, 3),)
    torch.manual_seed(17)
    delay = _runtime(rows=64, groups=groups)
    torch.manual_seed(17)
    reference = _runtime(rows=64, groups=groups)
    rows = torch.tensor([61, 7, 32])
    initial = torch.arange(64, dtype=torch.float32).unsqueeze(1)
    torch.manual_seed(42)
    delay.reset_bindings(rows, initial, ())
    after_reset_rng = torch.get_rng_state()
    torch.manual_seed(42)
    torch.randint(0, 4, (len(rows),))
    assert torch.equal(torch.get_rng_state(), after_reset_rng)
    untouched = torch.ones(64, dtype=torch.bool)
    untouched[rows] = False
    torch.testing.assert_close(delay.applied[rows], initial[rows])
    _request(delay, [[100]] * 64)
    _request(reference, [[100]] * 64)
    actual = _timeline(delay, 4)
    expected = _timeline(reference, 4)
    torch.testing.assert_close(actual[:, untouched], expected[:, untouched])
