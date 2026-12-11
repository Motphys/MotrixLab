# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time names selections and declarations."""

from __future__ import annotations

import re


def _resolve_names(
    available: tuple[str, ...],
    names: tuple[str, ...] | None,
    patterns: tuple[str, ...] | None,
    preserve_order: bool,
    *,
    context: str,
) -> tuple[str, ...]:
    if names is not None and patterns is not None:
        raise ValueError(f"{context}: names and patterns are mutually exclusive.")
    if names is not None:
        if not names:
            raise ValueError(f"{context}: names must not be empty.")
        seen: set[str] = set()
        for name in names:
            if name not in available:
                raise ValueError(f"{context}: unknown name {name!r} in the selected entity.")
            if name in seen:
                raise ValueError(f"{context}: duplicate name {name!r}.")
            seen.add(name)
        return names
    if patterns is None:
        if not available:
            raise ValueError(f"{context}: the selected entity has no selectable names.")
        return available
    if not patterns:
        raise ValueError(f"{context}: patterns must not be empty.")
    selected: list[str] = []
    matched: set[str] = set()
    for pattern in patterns:
        try:
            regex = re.compile(pattern)
        except re.error as error:
            raise ValueError(f"{context}: invalid regex {pattern!r}: {error}.") from error
        group = tuple(name for name in available if regex.fullmatch(name) is not None)
        if not group:
            raise ValueError(f"{context}: pattern {pattern!r} matches no names in the selected entity.")
        overlap = matched.intersection(group)
        if overlap:
            raise ValueError(f"{context}: pattern {pattern!r} overlaps previously matched names: {sorted(overlap)}.")
        selected.extend(group)
        matched.update(group)
    if preserve_order:
        return tuple(selected)
    return tuple(name for name in available if name in matched)


def _resolve_engine_names(
    names: tuple[str, ...] | None,
    patterns: tuple[str, ...] | None,
    *,
    context: str,
) -> tuple[str, ...]:
    if names is None or patterns is not None:
        raise ValueError(f"{context}: entity=None requires explicit engine names and does not support patterns.")
    return _resolve_names(names, names, None, False, context=context)
