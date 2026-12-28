# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Structured values passed directly to manager kernels.

Kernel data is made of frozen dataclasses, mapping containers, tensors,
numeric scalar leaves, and fixed tuples of numeric scalars (static
constants that fold at compile time). This module validates that structure
at construction time; it does not build a runtime lookup or resolved tree.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

import numpy as np
import torch

from motrix_env_core.sim.read import SimDataQuery

KernelDataType = TypeVar("KernelDataType")
_SCALAR_TYPES = {"bool": bool, "int": int, "float": float}


def is_kernel_data_type(value_type: object) -> bool:
    """Return whether a type is a concrete kernel-data dataclass."""
    return isinstance(value_type, type) and is_dataclass(value_type)


def is_kernel_data(value: object) -> bool:
    """Return whether a value is a kernel-data dataclass instance."""
    return (
        is_dataclass(value)
        and not isinstance(value, (np.ndarray, torch.Tensor))
        and not isinstance(value, SimDataQuery)
    )


def leaf_value_type(annotation: Any) -> type | None:
    """Return the concrete value type accepted for one leaf annotation."""
    if annotation is torch.Tensor:
        return annotation
    if annotation in {bool, int, float}:
        return annotation
    args = get_args(annotation)
    if get_origin(annotation) is tuple and args and all(arg in {bool, int, float} for arg in args):
        return tuple
    return None


def iter_leaves(value: Any) -> Iterator[tuple[tuple[str, ...], Any, Any]]:
    """Yield ``(path, annotation, value)`` leaves from one kernel-data value.

    The structure is walked live in dataclass field order and mapping iteration
    order. Structural mismatches raise ``TypeError`` for wrong nested classes,
    invalid mapping values, and class cycles.
    """
    if not is_kernel_data(value):
        raise TypeError(f"KernelData root must be a dataclass value, got {type(value).__name__}.")
    yield from _iter_class_leaves(type(value), value, (), ())


@torch.compiler.assume_constant_result
def _class_fields(value_type: type) -> tuple[tuple[str, Any, bool, bool, str], ...]:
    """Resolve and classify static annotations without tracing Python type introspection.

    Builtin scalar types are restored from module globals by the walker: Dynamo
    cannot install builtin identity guards on an assume-constant result's items.
    Only class metadata is constant; instances and mapping contents stay live.
    """
    hints = get_type_hints(value_type, include_extras=True)
    return tuple(
        (
            data_field.name,
            None if hints[data_field.name] in (bool, int, float) else hints[data_field.name],
            hints[data_field.name] in (Mapping, dict) or get_origin(hints[data_field.name]) in (Mapping, dict),
            is_kernel_data_type(hints[data_field.name]),
            hints[data_field.name].__name__ if hints[data_field.name] in (bool, int, float) else "",
        )
        for data_field in fields(value_type)
    )


def _iter_class_leaves(
    declared_type: type,
    value: Any,
    path: tuple[str, ...],
    stack: tuple[type, ...],
) -> Iterator[tuple[tuple[str, ...], Any, Any]]:
    if declared_type in stack or type(value) in stack:
        chain = " -> ".join(item.__name__ for item in (*stack, declared_type))
        raise TypeError(f"KernelData cycle detected: {chain}.")
    if not isinstance(value, declared_type):
        raise TypeError(f"KernelData value must be {declared_type.__name__}, got {type(value).__name__}.")
    value_type = type(value)
    stack = (*stack, value_type)
    for field_name, annotation, is_mapping, is_nested, scalar_name in _class_fields(value_type):
        if scalar_name:
            annotation = _SCALAR_TYPES[scalar_name]
        field_path = (*path, field_name)
        field_value = getattr(value, field_name)
        if is_mapping:
            if not isinstance(field_value, Mapping):
                raise TypeError(f"KernelData {declared_type.__name__}.{'.'.join(field_path)} requires a Mapping value.")
            yield from _iter_map_leaves(field_value, field_path, stack)
        elif is_nested:
            yield from _iter_class_leaves(annotation, field_value, field_path, stack)
        else:
            yield field_path, annotation, field_value


def _iter_map_leaves(
    value: Mapping[str, Any],
    path: tuple[str, ...],
    stack: tuple[type, ...],
) -> Iterator[tuple[tuple[str, ...], Any, Any]]:
    for key, entry_value in value.items():
        entry_path = (*path, key)
        if isinstance(entry_value, Mapping):
            yield from _iter_map_leaves(entry_value, entry_path, stack)
        elif is_kernel_data(entry_value):
            yield from _iter_class_leaves(type(entry_value), entry_value, entry_path, stack)
        else:
            yield entry_path, type(entry_value), entry_value


def validate_kernel_data(value: KernelDataType, *, context: str) -> KernelDataType:
    """Validate one kernel-data value against the read-only term contract."""
    if not is_kernel_data(value):
        raise TypeError(f"{context} must return a concrete kernel-data dataclass, got {type(value).__name__}.")
    for leaf_path, annotation, _leaf_value in iter_leaves(value):
        if leaf_value_type(annotation) is None:
            raise TypeError(
                f"{context} KernelData {'.'.join(leaf_path)} expected a tensor, a numeric scalar, or a numeric tuple."
            )
    return value


__all__ = [
    "is_kernel_data",
    "is_kernel_data_type",
    "iter_leaves",
    "leaf_value_type",
    "validate_kernel_data",
]
