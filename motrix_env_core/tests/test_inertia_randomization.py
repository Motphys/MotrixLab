# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_env_core.math.inertia import (
    prepare_inertia_randomization,
    randomize_inertia,
    validate_inertia_randomization_ranges,
)
from motrix_env_core.math.rotation import quat_to_mat


def _pack(matrix: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            matrix[..., 0, 0],
            matrix[..., 1, 1],
            matrix[..., 2, 2],
            matrix[..., 0, 1],
            matrix[..., 0, 2],
            matrix[..., 1, 2],
        ),
        dim=-1,
    )


def _reconstruct(sample: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    moments, axes = sample
    rotation = quat_to_mat(axes)
    return rotation @ torch.diag_embed(moments) @ rotation.mT


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_perturbation_preserves_rotated_tensor(dtype):
    # Rotation around z of a non-isotropic physically realizable inertia.
    rotation = torch.tensor([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]], dtype=dtype)
    nominal = _pack(rotation @ torch.diag(torch.tensor([3.0, 4.0, 5.0], dtype=dtype)) @ rotation.T)
    moment = prepare_inertia_randomization(nominal)
    result = _pack(_reconstruct(randomize_inertia(moment, torch.zeros(2, 3, dtype=dtype), torch.zeros(3, dtype=dtype))))
    torch.testing.assert_close(result, nominal.expand(2, 6))
    assert result.dtype == dtype
    assert result.device == nominal.device


def test_half_precision_inertia_preserves_dtype_and_nominal_tensor() -> None:
    nominal = torch.tensor([2, 2, 2, 0, 0, 0], dtype=torch.float16)
    moment = prepare_inertia_randomization(nominal)
    validate_inertia_randomization_ranges(moment, (0.0, 0.0), (0.0, 0.0))
    zeros = nominal.new_zeros(3)
    moments, axes = randomize_inertia(moment, zeros, zeros)
    assert moments.dtype == axes.dtype == nominal.dtype
    torch.testing.assert_close(_pack(_reconstruct((moments.float(), axes.float()))), nominal.float())


def test_isotropic_scale_and_analytic_shear():
    # C=diag(1,2,3), hence I=diag(5,4,3).
    nominal = torch.tensor([5.0, 4.0, 3.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    moment = prepare_inertia_randomization(nominal)
    log_scale = torch.full((3,), 0.2, dtype=torch.float64)
    result = _pack(_reconstruct(randomize_inertia(moment, log_scale, torch.zeros_like(log_scale))))
    torch.testing.assert_close(result, nominal * torch.exp(torch.tensor(0.4, dtype=torch.float64)))
    # x'=x+0.5y: Cxx=1.5, Cxy=1, Cyy=2, Czz=3.
    result = _pack(_reconstruct(randomize_inertia(moment, torch.zeros_like(log_scale), torch.tensor([0.5, 0.0, 0.0]))))
    torch.testing.assert_close(result, torch.tensor([5.0, 4.5, 3.5, -1.0, 0.0, 0.0], dtype=torch.float64))


def test_batched_perturbations_preserve_physical_invariants():
    generator = torch.Generator().manual_seed(92)
    nominal = torch.tensor([[5.0, 4.0, 3.0, 0.0, 0.0, 0.0], [4.0, 5.0, 6.0, 0.3, -0.2, 0.1]], dtype=torch.float64)
    moment = prepare_inertia_randomization(nominal)
    log_scale = torch.rand(16, 2, 3, generator=generator, dtype=torch.float64) - 0.5
    shear = torch.rand(16, 2, 3, generator=generator, dtype=torch.float64) * 0.4 - 0.2
    result = _reconstruct(randomize_inertia(moment, log_scale, shear))
    torch.testing.assert_close(result, result.mT)
    eigenvalues = torch.linalg.eigvalsh(result)
    assert (eigenvalues > 0).all()
    assert (eigenvalues.sum(-1, keepdim=True) - 2 * eigenvalues > 0).all()
    central = result.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * torch.eye(3) * 0.5 - result
    assert (torch.linalg.eigvalsh(central) > 0).all()


@pytest.mark.parametrize(
    "nominal",
    [
        [1.0, 1.0, 3.0, 0.0, 0.0, 0.0],  # SPD inertia is not sufficient.
        [1.0, 1.0, 2.0, 0.0, 0.0, 0.0],  # Planar/semidefinite boundary.
        [-1.0, -1.0, -1.0, 0.0, 0.0, 0.0],
        [float("nan"), 1.0, 1.0, 0.0, 0.0, 0.0],
        [float("inf"), 1.0, 1.0, 0.0, 0.0, 0.0],
    ],
)
def test_prepare_rejects_nonphysical_or_nonfinite_nominal(nominal):
    with pytest.raises(RuntimeError):
        prepare_inertia_randomization(torch.tensor(nominal))


@pytest.mark.parametrize("nominal", [torch.ones(3), torch.ones(6, dtype=torch.int64)])
def test_prepare_validates_public_tensor_contract(nominal):
    with pytest.raises(ValueError):
        prepare_inertia_randomization(nominal)


def test_reasonable_ranges_pass_stability_boundary():
    nominal = torch.tensor([5.0, 4.0, 3.0, 0.0, 0.0, 0.0])
    moment = prepare_inertia_randomization(nominal)
    validate_inertia_randomization_ranges(moment, (0.0, 0.0), (0.0, 0.0))
    validate_inertia_randomization_ranges(moment, (-0.3, 0.3), (-0.1, 0.1))


@pytest.mark.parametrize(
    "log_range,shear_range,error",
    [
        ((-1000.0, 1000.0), (0.0, 0.0), ValueError),
        ((-10.0, 10.0), (0.0, 0.0), RuntimeError),
        ((0.0, 0.0), (-1e20, 1e20), RuntimeError),
        ((0.0, float("inf")), (0.0, 0.0), ValueError),
        ((1.0, -1.0), (0.0, 0.0), ValueError),
    ],
)
def test_unsafe_ranges_rejected(log_range, shear_range, error):
    moment = prepare_inertia_randomization(torch.tensor([5.0, 4.0, 3.0, 0.0, 0.0, 0.0]))
    with pytest.raises(error):
        validate_inertia_randomization_ranges(moment, log_range, shear_range)


@pytest.mark.parametrize(
    "moment",
    [
        torch.diag(torch.tensor([1e-8, 1.0, 1.0])),
        torch.eye(3) * 1e-39,
        torch.eye(3) * 1e37,
    ],
)
def test_nominal_conditioning_and_scale_rejected(moment):
    with pytest.raises(RuntimeError):
        validate_inertia_randomization_ranges(moment, (0.0, 0.0), (0.0, 0.0))


def test_runtime_compiles_fullgraph():
    nominal = torch.tensor([[5.0, 4.0, 3.0, 0.0, 0.0, 0.0], [4.0, 5.0, 6.0, 0.3, -0.2, 0.1]])
    moment = prepare_inertia_randomization(nominal)
    log_scale = torch.full((4, 2, 3), 0.1)
    shear = torch.tensor([0.1, -0.1, 0.2])
    compiled = torch.compile(randomize_inertia, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(moment, log_scale, shear), randomize_inertia(moment, log_scale, shear))
