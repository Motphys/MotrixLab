# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Traversal of fixed, string-keyed manager parameter mappings only."""

from collections.abc import Iterator, Mapping
from typing import Any


def parameter_path(path: str, key: str) -> str:
    """Encode a mapping entry unambiguously for diagnostics and write bindings."""
    return f"{path}[{key!r}]"


def iter_parameter_leaves(value: Any, *, path: str) -> Iterator[tuple[str, Any]]:
    """Visit Mapping leaves, without traversing tuples, lists or carrier objects."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path}: mapping keys must be strings, got {key!r}.")
            yield from iter_parameter_leaves(child, path=parameter_path(path, key))
    else:
        yield path, value
