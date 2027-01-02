# Copyright Motphys Technology Co., Ltd. 2025
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_control.planning import PlanResult
from motrix_control.trajectory import CubicSegment, JointPositionTracker


def test_tracker_issues_endpoint_between_ticks_then_holds_and_restarts() -> None:
    tracker = JointPositionTracker(0.1)
    start, end = torch.tensor([1.0, 2.0]), torch.tensor([-2.0, 4.0])
    segment = CubicSegment(start, end, 0.15)
    tracker.start(segment)
    torch.testing.assert_close(tracker.step(), start)
    intermediate = tracker.step()
    assert end[0] < intermediate[0] < start[0]
    assert not tracker.finished
    torch.testing.assert_close(tracker.step(), end)
    assert tracker.finished
    torch.testing.assert_close(tracker.step(), end)
    tracker.start(segment)
    assert not tracker.finished
    torch.testing.assert_close(tracker.step(), start)
    tracker.reset()
    with pytest.raises(RuntimeError, match="Start"):
        tracker.step()


def test_segment_velocity_matches_motion_and_stops_at_endpoints() -> None:
    segment = CubicSegment(torch.zeros(2), torch.tensor([2.0, -1.0]), 2.0)
    for t in (0.0, segment.duration):
        torch.testing.assert_close(segment.sample(t).velocity, torch.zeros(2))
    velocity = (segment.sample(1.01).position - segment.sample(0.99).position) / 0.02
    torch.testing.assert_close(segment.sample(1.0).velocity, velocity, atol=1e-4, rtol=0)


def test_failed_plan_cannot_carry_a_stale_trajectory() -> None:
    assert not PlanResult(failure_reason="unreachable").success
    with pytest.raises(ValueError, match="exactly one"):
        PlanResult(CubicSegment(torch.zeros(1), torch.ones(1), 1.0), "collision")
