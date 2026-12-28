# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Model compiler SPI: terrain queries extract native plane and hfield data."""

import motrixsim as mtx
import pytest
import torch

from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import TerrainHeightQuery
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.terrain import HeightFieldGrid, heightfield_lookup
from motrix_env_motrixsim_common.model import MotrixSimModelCompiler


def _compile(geom: str, asset: str = "") -> HeightFieldGrid:
    native = mtx.load_mjcf_str(f"<mujoco>{asset}<worldbody>{geom}</worldbody></mujoco>")
    query = TerrainHeightQuery(selection=GeomSelector(entity=None, names="terrain"))
    model = MotrixSimModelCompiler(native, SceneEntityMap()).compile(SceneCfg(), [query])
    grid = query.resolve(model, context="terrain consumer")
    assert (
        TerrainHeightQuery(selection=GeomSelector(entity=None, names="terrain")).resolve(
            model, context="second consumer"
        )
        is grid
    )
    return grid


@pytest.mark.parametrize("size", ["0 0 0.1", "2 3 0.1"])
@pytest.mark.parametrize("quat", ["1 0 0 0", "0.70710678 0 0 0.70710678", "0 1 0 0"])
def test_plane_terrain_height_is_constant_for_horizontal_normal(size: str, quat: str) -> None:
    grid = _compile(f'<geom name="terrain" type="plane" size="{size}" pos="1 2 0.75" quat="{quat}"/>')
    assert not grid.enabled
    assert grid.constant == pytest.approx(0.75)
    xy = torch.tensor([-10.0, 0.0, 10.0])
    result = heightfield_lookup(grid, xy, xy)
    torch.testing.assert_close(result, torch.full((3,), 0.75, dtype=torch.float64))


@pytest.mark.parametrize("size", ["0 0 0.1", "2 3 0.1"])
def test_plane_terrain_rejects_tilt_instead_of_returning_constant(size: str) -> None:
    with pytest.raises(ValueError, match="TerrainHeightQuery.*terrain.*horizontal"):
        _compile(f'<geom name="terrain" type="plane" size="{size}" euler="15 0 0"/>')


_HFIELD = '<asset><hfield name="heights" nrow="2" ncol="2" size="2 3 6 0.1" elevation="2 3 0 1"/></asset>'


def test_hfield_terrain_exports_translated_float64_grid_and_bilinear_height() -> None:
    grid = _compile('<geom name="terrain" type="hfield" hfield="heights" pos="4 5 0.5"/>', _HFIELD)
    assert grid.enabled
    for value in (grid.heights, grid.origin, grid.spacing, grid.z0):
        assert value.dtype == torch.float64
        assert value.is_contiguous()
    # XML rows run top-to-bottom; native samples run from -Y to +Y.
    torch.testing.assert_close(grid.heights, torch.tensor([[0.0, 2.0], [4.0, 6.0]], dtype=torch.float64))
    torch.testing.assert_close(grid.origin, torch.tensor([2.0, 2.0], dtype=torch.float64))
    torch.testing.assert_close(grid.spacing, torch.tensor([4.0, 6.0], dtype=torch.float64))
    xy = torch.tensor([4.0])
    torch.testing.assert_close(
        heightfield_lookup(grid, xy, torch.tensor([5.0])), torch.tensor([3.5], dtype=torch.float64)
    )


@pytest.mark.parametrize("nrow,ncol", [(1, 1), (1, 2), (2, 1)])
def test_hfield_terrain_rejects_grid_without_bilinear_cells(nrow: int, ncol: int) -> None:
    # The native loader logs InvalidResolution but still exposes these assets.
    elevation = " ".join(str(index) for index in range(nrow * ncol))
    asset = (
        f'<asset><hfield name="heights" nrow="{nrow}" ncol="{ncol}" size="2 3 6 0.1" elevation="{elevation}"/></asset>'
    )
    with pytest.raises(ValueError, match="TerrainHeightQuery.*terrain.*at least 2 rows and 2 columns"):
        _compile('<geom name="terrain" type="hfield" hfield="heights"/>', asset)


def test_hfield_terrain_rejects_nonidentity_rotation() -> None:
    with pytest.raises(ValueError, match="TerrainHeightQuery.*terrain.*world-aligned"):
        _compile('<geom name="terrain" type="hfield" hfield="heights" euler="0 0 10"/>', _HFIELD)


def test_terrain_query_rejects_unsupported_geometry() -> None:
    with pytest.raises(ValueError, match="TerrainHeightQuery.*terrain.*horizontal plane.*height field"):
        _compile('<geom name="terrain" type="box" size="1 1 0.1"/>')
