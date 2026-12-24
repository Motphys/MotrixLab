# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Physically realizable, batched COM inertia perturbations in link-local axes."""

from __future__ import annotations

import math

import torch

from motrix_env_core.math.rotation import mat_to_quat


def prepare_inertia_randomization(inertia: torch.Tensor) -> torch.Tensor:
    """Validate nominal ``(..., 6)`` inertia and return its central second moment.

    Components are ``[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]``: actual symmetric
    tensor entries, expressed in link-local axes about the current COM.
    Validation and conversion use float64; the result retains the input dtype
    and device. This validation boundary rejects non-finite inputs and the
    semidefinite boundary (including ideal planar or linear mass distributions).

    For ``C = tr(I) / 2 * eye - I``, strict ``C > 0`` is equivalent to strict
    principal-moment triangle inequalities, and also implies ``I > 0``.
    No mass or COM value is needed or changed.
    """
    if inertia.ndim < 1 or inertia.shape[-1] != 6:
        raise ValueError("Inertia must have shape (..., 6).")
    if not inertia.is_floating_point():
        raise ValueError("Inertia must have a floating-point dtype.")
    torch._assert_async(torch.isfinite(inertia).all(), "Nominal inertia must contain only finite values.")
    xx, yy, zz, xy, xz, yz = inertia.to(dtype=torch.float64).unbind(-1)
    second_moment = torch.stack(
        (
            (yy + zz - xx) * 0.5,
            -xy,
            -xz,
            -xy,
            (xx + zz - yy) * 0.5,
            -yz,
            -xz,
            -yz,
            (xx + yy - zz) * 0.5,
        ),
        dim=-1,
    ).reshape(inertia.shape[:-1] + (3, 3))
    torch._assert_async(
        (torch.linalg.eigvalsh(second_moment) > 0).all(),
        "Nominal inertia must have a positive-definite central second moment "
        "(strict principal-moment triangle inequalities).",
    )
    return second_moment.to(dtype=inertia.dtype)


def validate_inertia_randomization_ranges(
    second_moment: torch.Tensor,
    log_range: tuple[float, float],
    shear_range: tuple[float, float],
) -> None:
    """Conservatively reject ranges unsafe for the runtime floating-point dtype.

    For every allowed transform, ``||A||_2 <= B`` and ``||A^-1||_2 <= H``
    follow from Frobenius norm bounds. Thus transformed eigenvalues lie in
    ``[lambda_min(C)/H**2, B**2*lambda_max(C)]`` and the condition number is
    at most ``(B*H)**2 * kappa(C)``. These bounds deliberately overestimate
    conditioning (even identity ranges have ``B*H=3``); rejection does not
    mean every sample would fail. A 64-epsilon margin protects strict physical
    inequalities against roundoff, and eigenvalue bounds avoid overflow and
    subnormal values. This is validation, not a projection of sampled values.
    """
    if any(not math.isfinite(v) for v in (*log_range, *shear_range)):
        raise ValueError("Inertia randomization ranges must be finite.")
    if log_range[0] > log_range[1] or shear_range[0] > shear_range[1]:
        raise ValueError("Inertia randomization ranges must be ordered.")
    try:
        minimum = math.exp(log_range[0])
        maximum = math.exp(log_range[1])
        shear = max(abs(shear_range[0]), abs(shear_range[1]))
        bound = math.sqrt(3 * maximum**2 + 3 * shear**2)
        inverse_bound = math.sqrt(
            3 / minimum**2 + 2 * shear**2 / minimum**4 + (shear**2 / minimum**3 + shear / minimum**2) ** 2
        )
        condition_factor = (bound * inverse_bound) ** 2
    except (OverflowError, ZeroDivisionError):
        raise ValueError("Inertia randomization ranges are too large for stable sampling.") from None
    if not math.isfinite(condition_factor):
        raise ValueError("Inertia randomization ranges are too large for stable sampling.")
    eigenvalues = torch.linalg.eigvalsh(second_moment.to(dtype=torch.float64))
    smallest = eigenvalues[..., 0]
    largest = eigenvalues[..., -1]
    limits = torch.finfo(second_moment.dtype)
    condition_bound = condition_factor * largest / smallest
    torch._assert_async(
        (64 * limits.eps * condition_bound < 1).all(),
        "Inertia randomization ranges are too large or nominal inertia is "
        "ill-conditioned for the runtime dtype (conservative SPD margin).",
    )
    representable = (smallest / inverse_bound**2 >= limits.tiny) & (bound**2 * largest <= limits.max / 64)
    torch._assert_async(
        representable.all(),
        "Inertia randomization ranges or nominal scale exceed the runtime dtype's stable normal-value range.",
    )


def randomize_inertia(
    second_moment: torch.Tensor,
    log_scale: torch.Tensor,
    shear: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return principal moments ``(..., 3)`` and principal-to-link xyzw axes ``(..., 4)``.

    ``second_moment`` is the prepared nominal ``(..., 3, 3)`` tensor.
    ``log_scale`` and ``shear`` have shape ``(..., 3)`` with broadcastable batch
    dimensions. Shear order is ``xy, xz, yz``. All inputs share dtype/device.
    Sampling is the caller's responsibility; three equal distribution bounds
    do not imply isotropic scaling unless the same sample is shared.

    With upper-triangular ``A = [[exp(d0), s0, s1], [0, exp(d1), s2],
    [0, 0, exp(d2)]]``, compute ``C' = A C A.T`` and ``I' = tr(C') eye - C'``.
    In exact arithmetic this preserves strict physical realizability. Callers
    must bound parameters to avoid floating-point overflow/underflow and severe
    ill-conditioning.
    Mass and COM are independent; no parallel-axis shift is applied.
    """
    d0, d1, d2 = log_scale.exp().unbind(-1)
    s0, s1, s2 = shear.unbind(-1)
    d0, d1, d2, s0, s1, s2 = torch.broadcast_tensors(d0, d1, d2, s0, s1, s2)
    zero = torch.zeros_like(d0)
    transform = torch.stack((d0, s0, s1, zero, d1, s2, zero, zero, d2), dim=-1).reshape(d0.shape + (3, 3))
    moment = transform @ second_moment @ transform.mT
    # C' and I' share eigenvectors. Pairwise sums avoid subtracting nearly equal values.
    # eigh needs at least float32; keep the principal frame at that precision too.
    if moment.dtype in (torch.float16, torch.bfloat16):
        moment = moment.float()
    eigenvalues, axes = torch.linalg.eigh(moment)
    x, y, z = eigenvalues.unbind(-1)
    moments = torch.stack((y + z, x + z, x + y), dim=-1)
    # Eigenvector signs are arbitrary; form a right-handed principal frame.
    first, second, _ = axes.unbind(-1)
    rotation = torch.stack((first, second, torch.linalg.cross(first, second)), dim=-1)
    return moments.to(second_moment.dtype), mat_to_quat(rotation).to(second_moment.dtype)
