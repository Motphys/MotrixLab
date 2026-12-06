# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from motrix_rl_skrl.torch.preprocessing import DeviceRunningStandardScaler
from skrl.resources.preprocessors.torch import RunningStandardScaler


def _check_scaler(device: str, dtype: torch.dtype) -> None:
    scaler = DeviceRunningStandardScaler(size=4, device=device)
    reference = RunningStandardScaler(size=4, device="cpu")
    generator = torch.Generator().manual_seed(17)
    for shape in ((32, 4), (8, 16, 4), (64, 4)):
        batch = torch.randn(shape, generator=generator) * 3 + 2
        actual = scaler(batch.to(device), train=True)
        expected = reference(batch, train=True)
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-5, rtol=2e-5)
    for name, buffer in scaler.named_buffers():
        assert buffer.dtype == dtype
        assert buffer.device.type == torch.device(device).type
        torch.testing.assert_close(buffer.cpu().double(), reference.state_dict()[name], atol=2e-5, rtol=2e-5)

    inputs = torch.randn((16, 4), generator=generator).to(device)
    before = {name: value.clone() for name, value in scaler.state_dict().items()}
    expected = scaler(inputs)
    torch.testing.assert_close(
        scaler(inputs, inverse=True).cpu(), reference(inputs.cpu(), inverse=True), atol=2e-5, rtol=2e-5
    )
    for name, value in scaler.state_dict().items():
        torch.testing.assert_close(value, before[name], atol=0, rtol=0)

    restored = DeviceRunningStandardScaler(size=4, device=device)
    restored.load_state_dict(before)
    torch.testing.assert_close(restored(inputs), expected, atol=0, rtol=0)
    # A CPU-loaded state_dict must cast into the target buffers. SKRL's
    # agent-level loading of float64 files directly onto MPS is separate.
    restored.load_state_dict(reference.state_dict())
    assert all(value.dtype == dtype for value in restored.buffers())
    torch.testing.assert_close(restored(inputs).cpu(), reference(inputs.cpu()), atol=2e-5, rtol=2e-5)
    assert scaler(None) is None


def test_cpu_scaler_preserves_upstream_precision() -> None:
    _check_scaler("cpu", torch.float64)


@pytest.mark.integration
@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_gpu_scaler_statistics_and_checkpoint(device: str) -> None:
    available = torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()
    if not available:
        pytest.skip(f"{device} unavailable")
    _check_scaler(device, torch.float32 if device == "mps" else torch.float64)
