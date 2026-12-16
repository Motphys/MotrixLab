# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import torch

from motrix_rl.log.reward_diagnostics import RewardDiagnostics


def test_reward_diagnostics_own_totals_and_completed_reductions() -> None:
    diagnostics = RewardDiagnostics()
    value = torch.tensor([2.0, 4.0], requires_grad=True)
    first = diagnostics.record_step({"term": value}, torch.tensor([False, False]))
    assert not first.completed
    assert not first.instant["term"].mean.requires_grad
    with torch.no_grad():
        value.fill_(1.0)
    second = diagnostics.record_step({"term": value}, torch.tensor([True, False]))
    assert second.completed["term"].mean == 3.0
    third = diagnostics.record_step({"term": value}, torch.tensor([True, True]))
    assert third.completed["term"].mean == 3.5
    assert third.completed["term"].min == 1.0
    assert third.completed["term"].max == 6.0
    assert second.completed["term"].mean == 3.0
