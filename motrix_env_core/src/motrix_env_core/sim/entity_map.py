# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Scene-owned target names, independent of numerical model metadata."""

from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EntityNames:
    """Entity-local names mapped to engine names in backend model order."""

    joints: Mapping[str, str] = field(default_factory=dict)
    links: Mapping[str, str] = field(default_factory=dict)
    geoms: Mapping[str, str] = field(default_factory=dict)
    sites: Mapping[str, str] = field(default_factory=dict)
    actuators: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneEntityMap:
    """Backend-owned routing shared by selectors and compiled model inputs.

    ``entities`` is keyed by scene object name, including standalone geoms.
    ``root_links`` maps body entities to engine root link names.
    ``actuator_names`` retains the whole scene's backend actuator order,
    including actuators outside configured entities. ``sensor_names`` retains
    compiled engine sensor names in backend order for pattern selection.
    Consumers borrow these mappings without mutation for the lifetime of the
    compiled scene.
    """

    entities: Mapping[str, EntityNames] = field(default_factory=dict)
    root_links: Mapping[str, str] = field(default_factory=dict)
    actuator_names: tuple[str, ...] = ()
    sensor_names: tuple[str, ...] = ()
    # Engine actuator -> engine JOINT; non-joint transmissions are absent.
    actuator_joint_targets: Mapping[str, str] = field(default_factory=dict)
