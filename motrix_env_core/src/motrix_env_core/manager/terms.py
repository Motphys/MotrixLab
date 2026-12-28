# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, fields
from typing import Any, Generic, TypeVar

import torch

from motrix_env_core.manager.kernel_data import is_kernel_data, validate_kernel_data
from motrix_env_core.manager.parameter_tree import parameter_path
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite

# Static term-argument leaves accepted as-is; anything else is a cfg-authoring
# error caught at term construction.
_STATIC_LEAVES = (bool, int, float, str)


def materialize_parameter(value: Any, device: torch.device) -> Any:
    """Place prebuilt parameter tensors once, preserving already-bound objects."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        items = {key: materialize_parameter(child, device) for key, child in value.items()}
        return items if any(items[key] is not child for key, child in value.items()) else value
    if is_kernel_data(value):
        placed_value = value
        for field in fields(value):
            child = getattr(value, field.name)
            placed = materialize_parameter(child, device)
            if placed is not child:
                if placed_value is value:
                    placed_value = copy(value)
                # Migrate frozen fields on the copy without rerunning init=False factories.
                object.__setattr__(placed_value, field.name, placed)
        return placed_value
    return value


def validate_model_declaration_value(value: Any, *, context: str) -> Any:
    """Numerical bindings contain tensors or validated kernel-data carriers only."""
    if isinstance(value, torch.Tensor):
        return value
    if is_kernel_data(value):
        return validate_kernel_data(value, context=context)
    raise TypeError(f"{context}: model input must resolve to Tensor or kernel-data, got {type(value).__name__}.")


def validate_input_annotation(value: Any, annotation: Any, *, context: str) -> None:
    """Keep tensor queries strict and carrier bindings concretely annotated."""
    if isinstance(value, SimDataQuery):
        if annotation is not torch.Tensor:
            raise TypeError(f"{context}: typed sim input requires annotation Tensor.")
    elif isinstance(value, SimModelDeclaration):
        raise TypeError(f"{context}: model input requires a resolved binding before annotation validation.")
    elif isinstance(value, torch.Tensor):
        if annotation is not torch.Tensor:
            raise TypeError(f"{context}: typed sim input requires annotation Tensor.")
    elif not isinstance(annotation, type) or annotation is Any or type(value) is not annotation:
        raise TypeError(f"{context}: model input requires concrete annotation {type(value).__name__}.")


def _canonicalize_parameter(value: Any, *, context: str, allow_sim_writes: bool) -> Any:
    if isinstance(value, Mapping):
        result = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{context}: mapping keys must be strings, got {key!r}.")
            result[key] = _canonicalize_parameter(
                child, context=parameter_path(context, key), allow_sim_writes=allow_sim_writes
            )
        return result
    if isinstance(value, (SimDataQuery, SimModelDeclaration)):
        return value
    if isinstance(value, SimWrite):
        if not allow_sim_writes:
            raise TypeError(f"{context}: SimWrite parameters are only supported by events.")
        return value
    if is_kernel_data(value):
        return materialize_parameter(validate_kernel_data(value, context=context), torch.get_default_device())
    if isinstance(value, torch.Tensor):
        return materialize_parameter(value, torch.get_default_device())
    if isinstance(value, _STATIC_LEAVES):
        return value
    if isinstance(value, tuple) and all(isinstance(item, (bool, int, float)) for item in value):
        return value
    raise TypeError(
        f"{context} must be a scalar, a scalar tuple, a tensor, a string-key Mapping, "
        f"a kernel-data dataclass, or a simulator data query/input"
        f"{'/write' if allow_sim_writes else ''}; got {type(value).__name__}."
    )


def canonicalize_term_args(args: tuple[Any, ...], *, context: str, allow_sim_writes: bool = False) -> tuple[Any, ...]:
    """Validate leaves and recursively snapshot fixed string-key mappings."""
    return tuple(
        _canonicalize_parameter(value, context=f"{context} args[{index}]", allow_sim_writes=allow_sim_writes)
        for index, value in enumerate(args)
    )


def canonicalize_term_kwargs(
    kwargs: Mapping[str, Any], *, context: str, allow_sim_writes: bool = False
) -> dict[str, Any]:
    """Snapshot keyword values with the positional parameter-tree contract."""
    return _canonicalize_parameter(kwargs, context=f"{context} params", allow_sim_writes=allow_sim_writes)


_Dispatch = TypeVar("_Dispatch")


@dataclass(slots=True, init=False)
class BaseTerm(Generic[_Dispatch]):
    """Host-side dispatch arguments, fixed by convention after construction.

    Descriptors remain mutable for normal initialization; managers and resolvers
    treat their fields and keyword mappings as read-only once built.
    """

    dispatch: _Dispatch
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    def __init__(self, dispatch: _Dispatch, *args: Any, kwargs: dict[str, Any] | None = None) -> None:
        self.dispatch = dispatch
        self.args = args
        self.kwargs = {} if kwargs is None else dict(kwargs)
        self.__post_init__()

    def __post_init__(self) -> None:
        if not inspect.isfunction(self.dispatch):
            raise TypeError(f"Term dispatch must be a Python function, got {type(self.dispatch).__name__}.")
        if not isinstance(self.args, tuple):
            raise TypeError("Term invocation args must be a tuple.")


__all__ = [
    "BaseTerm",
    "canonicalize_term_args",
    "canonicalize_term_kwargs",
]
