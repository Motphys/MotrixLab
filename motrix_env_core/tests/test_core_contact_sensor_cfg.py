# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest

from motrix_env_core.config.scene.sensor import ContactMatchKind, ContactSensorCfg


@pytest.mark.parametrize("kind", list(ContactMatchKind))
def test_contact_sensor_keeps_the_declared_match_kind(kind: ContactMatchKind) -> None:
    cfg = ContactSensorCfg(name1="hand", name2="ground", kind=kind)
    cfg.validate("contact")

    assert cfg.kind is kind
    assert (cfg.name1, cfg.name2) == ("hand", "ground")


def test_contact_sensor_matches_geoms_by_default() -> None:
    cfg = ContactSensorCfg(name1="floor", name2="foot")
    cfg.validate("contact")

    assert cfg.kind is ContactMatchKind.geom


@pytest.mark.parametrize(
    "cfg",
    [
        ContactSensorCfg(name1="", name2="ground"),
        ContactSensorCfg(name1="hand", name2=""),
        ContactSensorCfg(name1="hand", name2="ground", num=0),
        ContactSensorCfg(name1="hand", name2="ground", data=[]),
        ContactSensorCfg(name1="hand", name2="ground", data=["unknown"]),
    ],
)
def test_contact_sensor_rejects_invalid_targets_and_options(cfg: ContactSensorCfg) -> None:
    with pytest.raises(ValueError, match="name1 and name2|num must be positive|report field|unsupported fields"):
        cfg.validate("contact")
