# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Construction-time normalization of native manager declaration groups."""

from dataclasses import fields
from typing import TypeVar

_CfgT = TypeVar("_CfgT")


def manager_group_to_dict(
    value: object,
    group_type: type | None,
    item_type: type[_CfgT],
    *,
    label: str,
    option_fields: tuple[str, ...] = (),
) -> dict[str, _CfgT]:
    """Validate ordered declarations, omitting disabled terms without mutating cfg.

    Only the supplied native group type and dictionaries are accepted. Known
    group options are excluded from field discovery, not from dictionary terms.
    This helper never constructs terms or enters the numerical execution path.
    """
    if isinstance(value, dict):
        items = value.items()
    elif group_type is not None and isinstance(value, group_type):
        items = (
            (item_field.name, getattr(value, item_field.name))
            for item_field in fields(value)
            if item_field.name not in option_fields
        )
    else:
        expected = "a dict" if group_type is None else f"a dict or {group_type.__name__}"
        raise TypeError(f"Manager {label} config must be {expected}, got {type(value).__name__}.")

    configs: dict[str, _CfgT] = {}
    for name, config in items:
        if config is None:
            continue
        if not isinstance(config, item_type):
            raise TypeError(f"Manager {label} {name!r} must be a {item_type.__name__}, got {type(config).__name__}.")
        configs[name] = config
    return configs
