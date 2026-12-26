# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene.base import SceneCfg, SceneSensorsCfg
from motrix_env_core.config.scene.sensor import (
    ContactMatchKind,
    ContactReportField,
    ContactSensorCfg,
    ContactSensorReduce,
)
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.read import SensorValuesQuery
from motrix_env_core.sim.selection.sensor import SensorSelector
from motrix_env_motrixsim.runtime import MotrixSimBackend

pytestmark = pytest.mark.integration

# palm and thumb_tip penetrate the floor by 0.01, palm_b by 0.006
# and far_tip never touches. thumb is a child link of hand, far is a grandchild.
_HAND_XML = """<mujoco><option gravity="0 0 -9.81"/>
<worldbody>
<body name="ground"><geom name="floor" type="plane" size="2 2 .1"/></body>
<body name="hand" pos="0 0 0.09">
  <joint name="slide" type="slide" axis="0 0 1"/>
  <geom name="palm" type="sphere" size=".1"/>
  <geom name="palm_b" type="sphere" size=".1" pos="0.3 0 0.004"/>
  <body name="thumb" pos="0 0.3 0">
    <joint name="thumb" type="hinge" axis="0 0 1"/>
    <geom name="thumb_tip" type="sphere" size=".1"/>
  </body>
  <body name="far" pos="0 -0.3 1.0"><geom name="far_tip" type="sphere" size=".1"/></body>
</body>
</worldbody></mujoco>"""

_POS_NORMAL = [ContactReportField.found, ContactReportField.dist, ContactReportField.pos, ContactReportField.normal]
_SLOT = 7  # dist(1) + pos(3) + normal(3)
_NAMES = ("link", "subtree", "swapped", "geom", "truncated", "nearest", "net")


@configclass
class _Sensors(SceneSensorsCfg):
    link: ContactSensorCfg = ContactSensorCfg(
        kind=ContactMatchKind.link, name1="hand", name2="ground", num=4, data=_POS_NORMAL
    )
    subtree: ContactSensorCfg = ContactSensorCfg(
        kind=ContactMatchKind.subtree, name1="hand", name2="ground", num=4, data=_POS_NORMAL
    )
    swapped: ContactSensorCfg = ContactSensorCfg(
        kind=ContactMatchKind.subtree, name1="ground", name2="hand", num=4, data=_POS_NORMAL
    )
    geom: ContactSensorCfg = ContactSensorCfg(
        kind=ContactMatchKind.geom, name1="palm", name2="floor", num=4, data=_POS_NORMAL
    )
    truncated: ContactSensorCfg = ContactSensorCfg(
        kind=ContactMatchKind.subtree,
        name1="hand",
        name2="ground",
        num=2,
        data=[ContactReportField.found, ContactReportField.dist],
    )
    nearest: ContactSensorCfg = ContactSensorCfg(
        kind=ContactMatchKind.subtree,
        name1="hand",
        name2="ground",
        num=2,
        data=[ContactReportField.found, ContactReportField.dist],
        reduce=ContactSensorReduce.mindist,
    )
    net: ContactSensorCfg = ContactSensorCfg(
        kind=ContactMatchKind.subtree,
        name1="hand",
        name2="ground",
        data=[ContactReportField.found, ContactReportField.force],
        reduce=ContactSensorReduce.netforce,
    )


def _hand_contact_values(tmp_path: Path) -> dict[str, torch.Tensor]:
    path = tmp_path / "hand.xml"
    path.write_text(_HAND_XML)
    backend = MotrixSimBackend(SceneCfg(file=path, sensors=_Sensors()), SimCfg(dt=0.001), 2)
    reads = backend.compile_reads({name: SensorValuesQuery(selection=SensorSelector((name,))) for name in _NAMES})
    backend.step(2)
    reads.execute()
    return {name: reads[name] for name in _NAMES}


def _slots(values: torch.Tensor) -> torch.Tensor:
    return values[:, 1:].reshape(values.shape[0], 4, _SLOT)


def test_link_kind_matches_own_geoms_and_subtree_kind_adds_descendants(tmp_path: Path) -> None:
    values = _hand_contact_values(tmp_path)

    # Both kinds share the fixed layout: one count followed by num slots of the requested fields.
    assert values["link"].shape == values["subtree"].shape == (2, 1 + 4 * _SLOT)
    assert values["link"][:, 0].tolist() == [2.0, 2.0]
    assert values["subtree"][:, 0].tolist() == [3.0, 3.0]
    assert values["geom"][:, 0].tolist() == [1.0, 1.0]

    # Every filled slot reports penetration and a world-frame normal pointing down to the ground;
    # unused slots are zero.
    for name in ("link", "subtree"):
        slots = _slots(values[name])
        count = int(values[name][0, 0])
        assert torch.all(slots[:, :count, 0] < 0)
        assert torch.all(slots[:, :count, 3] < -0.005)
        torch.testing.assert_close(slots[:, :count, 4:6], torch.zeros(2, count, 2), atol=1e-6, rtol=0)
        torch.testing.assert_close(slots[:, :count, 6], -torch.ones(2, count), atol=1e-6, rtol=0)
        assert torch.all(slots[:, count:] == 0)


def test_swapping_subtree_targets_keeps_count_and_flips_normal(tmp_path: Path) -> None:
    values = _hand_contact_values(tmp_path)

    slots = _slots(values["swapped"])
    assert values["swapped"][:, 0].tolist() == [3.0, 3.0]
    # The ground is now the first target: points lie on the plane and normals point back up.
    assert torch.all(slots[:, :3, 3].abs() < 1e-6)
    torch.testing.assert_close(slots[:, :3, 6], torch.ones(2, 3), atol=1e-6, rtol=0)


def test_grouped_contacts_report_truncation_reduction_and_net_force(tmp_path: Path) -> None:
    values = _hand_contact_values(tmp_path)

    # The count keeps every matched contact while only num slots are returned.
    assert values["truncated"].shape == (2, 3)
    assert values["truncated"][:, 0].tolist() == [3.0, 3.0]
    assert torch.all(values["truncated"][:, 1:] < 0)

    # mindist orders the deepest contacts first: palm and thumb_tip precede the raised palm_b.
    nearest = values["nearest"][:, 1:]
    assert torch.all(nearest[:, 0] < nearest[:, 1])
    assert torch.all(nearest[:, 1] < 0)

    # netforce aggregates all three contacts into one contact-frame force after the count.
    assert values["net"].shape == (2, 4)
    assert values["net"][:, 0].tolist() == [3.0, 3.0]
    assert torch.all(values["net"][:, 1] > 0)
