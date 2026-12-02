# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from motrix_rl.log.schedule import IterationLogSchedule


def test_skipped_boundaries_emit_current_window_once() -> None:
    schedule = IterationLogSchedule(20)
    assert not schedule.due(19)
    assert schedule.due(23)
    schedule.mark_logged(23)
    assert not schedule.due(23)
    assert not schedule.due(39)
    assert schedule.due(81)
    schedule.mark_logged(81)
    assert not schedule.due(81)
    assert not schedule.due(99)
    assert schedule.due(100)


def test_resume_starts_after_baseline() -> None:
    schedule = IterationLogSchedule(20, initial_iteration=45)
    assert not schedule.due(45)
    assert not schedule.due(59)
    assert schedule.due(60)
