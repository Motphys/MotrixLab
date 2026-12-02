# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_rl.log.tensor_window import TensorMetricWindow


def test_tensor_metric_window_owns_samples_and_counts_each_key_independently(monkeypatch):
    window = TensorMetricWindow({"loss": "mean", "entropy": "range"})
    value = torch.tensor(2.0, requires_grad=True)
    original_item = torch.Tensor.item

    def forbid_host_conversion(self):
        raise AssertionError("record must not synchronize a tensor to the host")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", forbid_host_conversion)
        window.record("loss", value)
        window.record("loss", torch.tensor(6.0))
        window.record("entropy", torch.tensor(9.0))
        window.record("entropy", torch.tensor(1.0))
    assert torch.Tensor.item is original_item
    with torch.no_grad():
        value.fill_(100)
    assert window.stats_and_reset() == {"loss": 4.0, "entropy": 5.0, "entropy_min": 1.0, "entropy_max": 9.0}
    assert window.stats_and_reset() == {}
    window.record("loss", torch.tensor(7.0))
    assert window.stats_and_reset() == {"loss": 7.0}


def test_tensor_metric_window_requires_declared_reductions():
    with pytest.raises(ValueError, match="Unsupported tensor metric reduction"):
        TensorMetricWindow({"loss": "sum"})
    with pytest.raises(KeyError, match="unknown"):
        TensorMetricWindow({"loss": "mean"}).record("unknown", torch.tensor(1.0))


def test_dynamic_keys_use_explicit_construction_default_and_drain_independently():
    window = TensorMetricWindow({}, default_reduction="mean")
    window.record("alive", torch.tensor(1.0))
    window.record("alive", torch.tensor(3.0))
    assert window.stats_and_reset() == {"alive": 2.0}
    window.record("contact", torch.tensor(0.5))
    assert window.stats_and_reset() == {"contact": 0.5}
