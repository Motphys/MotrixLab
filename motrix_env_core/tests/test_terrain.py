# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Terrain interpolation keeps shared precision and edge-cell semantics."""

import torch

from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup


def test_heightfield_lookup_bilinear_translation_and_edge_clamping() -> None:
    grid = HeightFieldGrid(
        heights=torch.tensor([[0.0, 2.0], [4.0, 6.0]], dtype=torch.float64),
        origin=torch.tensor([2.0, 3.0], dtype=torch.float64),
        spacing=torch.tensor([4.0, 2.0], dtype=torch.float64),
        z0=torch.tensor([0.5], dtype=torch.float64),
        constant=0.0,
        enabled=True,
    )
    x = torch.tensor([-100.0, 2.0, 4.0, 6.0, 100.0], dtype=torch.float64)
    y = torch.tensor([-100.0, 3.0, 4.0, 5.0, 100.0], dtype=torch.float64)
    result = heightfield_lookup(grid, x, y)
    # Upper boundary deliberately stays 1e-6 inside the last cell.
    expected = torch.tensor([0.5, 0.5, 3.5, 6.5 - 6e-6, 6.5 - 6e-6], dtype=torch.float64)
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-12)


def test_flat_height_lookup_uses_constant_not_grid_samples() -> None:
    grid = HeightFieldGrid(
        heights=torch.empty((0, 0), dtype=torch.float64),
        origin=torch.empty(0, dtype=torch.float64),
        spacing=torch.empty(0, dtype=torch.float64),
        z0=torch.empty(0, dtype=torch.float64),
        constant=0.75,
        enabled=False,
    )
    xy = torch.tensor([-100.0, 0.0, 100.0])
    torch.testing.assert_close(heightfield_lookup(grid, xy, xy), torch.full((3,), 0.75, dtype=torch.float64))
