# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Entity-local names remain isolated after decorated model attachment."""

from pathlib import Path

import pytest

from motrix_env_core.config import configclass
from motrix_env_core.config.scene.base import BodyCfg, SceneCfg, SceneObjsCfg
from motrix_env_core.config.scene.geometry import FlatTerrainCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.entity_map import EntityNames
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.selection.site import SiteSelector

pytest.importorskip("motrixsim")

from motrix_env_motrixsim.runtime import MotrixSimBackend  # noqa: E402


def test_entity_geoms_follow_body_ownership_and_standalone_floor(tmp_path: Path) -> None:
    source = tmp_path / "body.xml"
    source.write_text("""<mujoco><worldbody>
      <body name="base"><freejoint/>
        <site name="root_marker" size="0.01"/>
        <site size="0.01"/>
        <geom name="root_geom" type="sphere" size="0.1" mass="1"/>
        <geom type="sphere" size="0.05" mass="1"/>
        <body name="tip" pos="0 0 1">
          <joint name="hinge" type="hinge" axis="0 1 0"/>
          <site name="tip_marker" size="0.01"/>
          <geom name="tip_geom" type="sphere" size="0.1" mass="1"/>
        </body>
      </body>
    </worldbody></mujoco>""")
    model_file = MjcfFileCfg(file=source)

    @configclass
    class Objects(SceneObjsCfg):
        first: BodyCfg = BodyCfg(model=model_file, base_link_name="base", prefix="left_", suffix="_a")
        second: BodyCfg = BodyCfg(model=model_file, base_link_name="base", prefix="right_", suffix="_b")
        floor: FlatTerrainCfg = FlatTerrainCfg()

    scene = SceneCfg(objs=Objects())
    model = MotrixSimBackend(scene, SimCfg(), 1).compile_model([])

    assert model.entity_map.entities == {
        "first": EntityNames(
            joints={"hinge": "left_hinge_a"},
            links={"base": "left_base_a", "tip": "left_tip_a"},
            geoms={"root_geom": "left_root_geom_a", "tip_geom": "left_tip_geom_a"},
            sites={"root_marker": "left_root_marker_a", "tip_marker": "left_tip_marker_a"},
        ),
        "second": EntityNames(
            joints={"hinge": "right_hinge_b"},
            links={"base": "right_base_b", "tip": "right_tip_b"},
            geoms={"root_geom": "right_root_geom_b", "tip_geom": "right_tip_geom_b"},
            sites={"root_marker": "right_root_marker_b", "tip_marker": "right_tip_marker_b"},
        ),
        "floor": EntityNames(geoms={"floor": "floor"}),
    }
    for entity, prefix, suffix in (("first", "left_", "_a"), ("second", "right_", "_b")):
        assert SiteSelector(entity=entity, patterns=(".*_marker",)).resolve(model.entity_map) == (
            f"{prefix}root_marker{suffix}",
            f"{prefix}tip_marker{suffix}",
        )
        assert SiteSelector(entity=entity, names=("tip_marker", "root_marker")).resolve(model.entity_map) == (
            f"{prefix}tip_marker{suffix}",
            f"{prefix}root_marker{suffix}",
        )
        assert JointSelector(entity=entity, names=("hinge",)).resolve(model.entity_map) == (f"{prefix}hinge{suffix}",)
        assert LinkSelector(entity=entity, patterns=("tip",)).resolve(model.entity_map) == (f"{prefix}tip{suffix}",)
        assert GeomSelector(entity=entity, patterns=(".*_geom",)).resolve(model.entity_map) == (
            f"{prefix}root_geom{suffix}",
            f"{prefix}tip_geom{suffix}",
        )
    assert GeomSelector(entity="floor", patterns=("floor",)).resolve(model.entity_map) == ("floor",)
