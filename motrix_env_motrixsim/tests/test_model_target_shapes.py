# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Model facts distinguish scalar targets from ordered target collections."""

import gc

import motrixsim as mtx
import pytest
import torch

from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import (
    GeomContactImpedanceQuery,
    GeomContactResponseQuery,
    GeomFrictionQuery,
    GeomSpecsQuery,
    InitialLinkQuaternionQuery,
    LinkCenterOfMassQuery,
    LinkInertiaQuery,
    LinkMassQuery,
    TerrainHeightQuery,
)
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_motrixsim_common.model import MotrixSimModelCompiler

pytestmark = pytest.mark.integration


def _compiler() -> MotrixSimModelCompiler:
    native = mtx.load_mjcf_str("""<mujoco><worldbody>
      <geom name="ground" type="plane" size="2 2 0.1"/>
      <body name="base"><freejoint/>
        <geom name="base_geom" type="sphere" size="0.1" mass="2" pos="0.1 0 0"
              friction="0.6 0.02 0.003" solref="0.02 1"/>
        <body name="tip" pos="0 0 0.3"><joint name="hinge"/>
          <geom name="tip_geom" type="box" size="0.1 0.2 0.3" mass="3" pos="0 0.2 0"
                friction="0.8 0.03 0.004" solref="0.03 0.8"/>
        </body>
      </body></worldbody></mujoco>""")
    return MotrixSimModelCompiler(native, SceneEntityMap(entities={}))


@pytest.fixture
def compiler() -> MotrixSimModelCompiler:
    return _compiler()


@pytest.mark.parametrize(
    "query_type,selector_type,first,second,width",
    [
        (LinkMassQuery, LinkSelector, "tip", "base", ()),
        (LinkCenterOfMassQuery, LinkSelector, "tip", "base", (3,)),
        (LinkInertiaQuery, LinkSelector, "tip", "base", (6,)),
        (InitialLinkQuaternionQuery, LinkSelector, "tip", "base", (4,)),
        (GeomFrictionQuery, GeomSelector, "tip_geom", "base_geom", (3,)),
        (GeomContactResponseQuery, GeomSelector, "tip_geom", "base_geom", (2,)),
        (GeomContactImpedanceQuery, GeomSelector, "tip_geom", "base_geom", (5,)),
    ],
)
def test_numeric_model_target_shapes_and_order(compiler, query_type, selector_type, first, second, width) -> None:
    scalar = query_type(selector_type(entity=None, names=first))
    other = query_type(selector_type(entity=None, names=second))
    singleton = query_type(selector_type(entity=None, names=(first,)))
    collection = query_type(selector_type(entity=None, names=(first, second)))
    model = compiler.compile(SceneCfg(), [scalar, other, singleton, collection])
    value = scalar.resolve(model, context="scalar")
    one = singleton.resolve(model, context="singleton")
    many = collection.resolve(model, context="collection")
    assert isinstance(value, torch.Tensor)
    assert value.dtype == torch.float32
    assert value.shape == width
    assert one.shape == (1, *width)
    assert many.shape == (2, *width)
    torch.testing.assert_close(one[0], value)
    torch.testing.assert_close(many, torch.stack((value, other.resolve(model, context="other"))))


def test_mass_com_and_friction_values(compiler) -> None:
    mass = compiler.compile_link_mass(("tip", "base"))
    torch.testing.assert_close(mass, torch.tensor([3.0, 2.0]))
    torch.testing.assert_close(compiler.compile_link_center_of_mass("tip"), torch.tensor([0.0, 0.2, 0.0]))
    torch.testing.assert_close(compiler.compile_geom_friction("tip_geom"), torch.tensor([0.8, 0.03, 0.004]))


def test_geom_metadata_accepts_scalar_but_terrain_requires_scalar(compiler) -> None:
    specs = GeomSpecsQuery(GeomSelector(entity=None, names="tip_geom"))
    terrain = TerrainHeightQuery(GeomSelector(entity=None, names="ground"))
    model = compiler.compile(SceneCfg(), [specs, terrain])
    assert tuple(specs.resolve(model, context="specs")) == ("tip_geom",)
    assert specs.resolve(model, context="specs")["tip_geom"].geom_type == "box"
    assert terrain.resolve(model, context="terrain").constant == 0.0
    with pytest.raises(ValueError, match="terrain selection requires names as a single string"):
        compiler.compile(SceneCfg(), [TerrainHeightQuery(GeomSelector(entity=None, names=("ground",)))])


def test_nominal_tensors_own_memory_after_native_compiler_release() -> None:
    compiler = _compiler()
    queries = [
        LinkCenterOfMassQuery(LinkSelector(entity=None, names="tip")),
        LinkInertiaQuery(LinkSelector(entity=None, names="tip")),
        GeomFrictionQuery(GeomSelector(entity=None, names="tip_geom")),
        GeomContactResponseQuery(GeomSelector(entity=None, names="tip_geom")),
        GeomContactImpedanceQuery(GeomSelector(entity=None, names="tip_geom")),
        InitialLinkQuaternionQuery(LinkSelector(entity=None, names="tip")),
    ]
    model = compiler.compile(SceneCfg(), queries)
    snapshots = {query: query.resolve(model, context="snapshot").clone() for query in queries}
    # Recompilation releases native default buffers, and deleting the compiler
    # releases the in-memory native scene. Compiled facts must outlive both.
    compiler.compile(SceneCfg(), [])
    del compiler
    gc.collect()
    for query, expected in snapshots.items():
        torch.testing.assert_close(query.resolve(model, context="retained"), expected)
