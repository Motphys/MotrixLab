# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Explicit entity naming metadata for backend-neutral model fixtures."""

from motrix_env_core.sim.entity_map import EntityNames


def identity_entity_names(*, joints: tuple[str, ...] = (), links: tuple[str, ...] = ()) -> EntityNames:
    """Declare fixtures whose local joint/link names equal their engine names."""
    return EntityNames(joints={name: name for name in joints}, links={name: name for name in links})
