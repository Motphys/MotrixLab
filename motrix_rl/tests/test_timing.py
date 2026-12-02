# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from types import MappingProxyType

import pytest

from motrix_env_core.perf import Perf
from motrix_rl.console.panel import TimingNode
from motrix_rl.console.timing import PerfTimingWindow, timing_metrics, timing_nodes_from_paths


def test_empty_timing_paths() -> None:
    assert timing_nodes_from_paths({}) == ()


@pytest.mark.parametrize("parent_first", [True, False])
def test_explicit_parent_duration_is_independent_of_children(parent_first: bool) -> None:
    parent = ("learner", 0.0)
    children = [("learner.update", 3.0), ("learner.update.critic", 8.0)]
    values = dict([parent, *children] if parent_first else [*children, parent])

    assert timing_nodes_from_paths(values) == (
        TimingNode("learner", 0.0, (TimingNode("update", 3.0, (TimingNode("critic", 8.0),)),)),
    )


def test_implicit_parents_have_no_inferred_duration() -> None:
    values = {"collector.step.physics": 4.0, "collector.step.reset": 2.0}

    assert timing_nodes_from_paths(values) == (
        TimingNode(
            "collector",
            None,
            (TimingNode("step", None, (TimingNode("physics", 4.0), TimingNode("reset", 2.0))),),
        ),
    )


def test_roots_and_siblings_keep_first_seen_order() -> None:
    values = MappingProxyType(
        {
            "learner.update.actor": 1.0,
            "collector.step": 4.0,
            "learner.drain": 0.5,
            "learner.update.critic": 2.0,
            "learner.update": 3.0,
            "collector": 5.0,
        }
    )

    assert timing_nodes_from_paths(values) == (
        TimingNode(
            "learner",
            None,
            (
                TimingNode("update", 3.0, (TimingNode("actor", 1.0), TimingNode("critic", 2.0))),
                TimingNode("drain", 0.5),
            ),
        ),
        TimingNode("collector", 5.0, (TimingNode("step", 4.0),)),
    )


def test_total_is_an_ordinary_path_segment() -> None:
    assert timing_nodes_from_paths({"learner.total": 2.0, "learner": 5.0}) == (
        TimingNode("learner", 5.0, (TimingNode("total", 2.0),)),
    )


def test_timing_metrics_preserves_parent_and_nested_durations() -> None:
    nodes = [
        TimingNode(
            "update",
            12.0,
            (TimingNode("critic", 5.0, (TimingNode("backward", 2.0),)), TimingNode("actor", 0.0)),
        ),
        TimingNode("drain", 1.5),
    ]
    original = deepcopy(nodes)

    assert timing_metrics(nodes, prefix="timing/learner") == {
        "timing/learner/update_s": 0.012,
        "timing/learner/update/critic_s": 0.005,
        "timing/learner/update/critic/backward_s": 0.002,
        "timing/learner/update/actor_s": 0.0,
        "timing/learner/drain_s": 0.0015,
    }
    assert nodes == original


def test_timing_metrics_keeps_organizational_paths_and_literal_names() -> None:
    nodes = (
        TimingNode(
            "step",
            None,
            (TimingNode("physics.solve", 4.0), TimingNode("total", 2.0), TimingNode("empty", None)),
        ),
        TimingNode("total", 8.0),
    )

    assert timing_metrics(nodes, prefix="timing/collector") == {
        "timing/collector/step/physics.solve_s": 0.004,
        "timing/collector/step/total_s": 0.002,
        "timing/collector/total_s": 0.008,
    }
    assert timing_metrics((), prefix="timing/collector") == {}


@pytest.mark.parametrize("enabled", [False, True])
def test_perf_window_preserves_nested_scopes_and_restores_enabled_state(enabled) -> None:
    perf = Perf(enabled=enabled, clock=iter((0, 1_000_000, 2_000_000, 4_000_000, 6_000_000, 9_000_000)).__next__)
    window = PerfTimingWindow(perf)
    window.start()
    with perf.scope("step"):
        with perf.scope("physics"):
            with perf.scope("read"):
                pass
    children = window.snapshot()
    assert children == (TimingNode("physics", 5.0, (TimingNode("read", 2.0),)),)
    assert perf.snapshot() == () and perf.enabled
    assert window.snapshot() == ()
    window.close()
    assert perf.enabled == enabled
    window.close()


def test_perf_tracker_keeps_outer_wall_duration_as_parent_denominator() -> None:
    import torch

    from motrix_rl.log.collector_stats import CollectorStatsTracker

    perf = Perf(clock=iter((0, 1_000_000, 3_000_000, 4_000_000)).__next__)
    window = PerfTimingWindow(perf)
    tracker = CollectorStatsTracker(0, num_envs=1, device=torch.device("cpu"), perf_window=window)
    window.start()
    with perf.scope("step"):
        with perf.scope("physics"):
            pass
    tracker.record_timings({"env_step": 0.010})
    snapshot = tracker.snapshot()
    assert snapshot.timings == (TimingNode("env_step", 10.0, (TimingNode("physics", 2.0),)),)
    assert tracker.snapshot().timings == (TimingNode("env_step", 0.0),)
    window.close()
