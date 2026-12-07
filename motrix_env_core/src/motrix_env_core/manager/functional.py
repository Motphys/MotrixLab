# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time binding for stateless scalar manager functions."""

import inspect
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any


def bind_functional_params(func: Callable[..., Any], params: Mapping[str, Any]) -> dict[str, Any]:
    """Bind ``func(ctx, **params)`` and copy omitted defaults once at build time.

    Managers validate argument values and the resolver checks annotations;
    neither signature binding nor default handling runs in the numerical schedule.
    """
    if not inspect.isfunction(func):
        raise TypeError("func must be an ordinary Python function, not a callable class or bound method.")
    if inspect.iscoroutinefunction(func) or inspect.isgeneratorfunction(func) or inspect.isasyncgenfunction(func):
        raise TypeError("func must be a synchronous numerical function, not a coroutine or generator.")
    if not isinstance(params, Mapping) or any(not isinstance(key, str) for key in params):
        raise TypeError("params must be a mapping with string parameter names.")
    signature = inspect.signature(func)
    parameters = tuple(signature.parameters.values())
    if not parameters or parameters[0].kind not in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        raise TypeError("func must take a positional ManagerContext parameter first.")
    if parameters[0].name in params:
        raise TypeError(f"params.{parameters[0].name}: the context is supplied by the manager.")
    for parameter in parameters[1:]:
        if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            raise TypeError(f"params.{parameter.name}: configuration parameters must accept keyword arguments.")
    bound = signature.bind(None, **params)
    keywords: dict[str, Any] = {}
    for parameter in parameters[1:]:
        if parameter.name in bound.arguments:
            keywords[parameter.name] = bound.arguments[parameter.name]
        else:
            try:
                keywords[parameter.name] = deepcopy(parameter.default)
            except (TypeError, RuntimeError) as error:
                raise TypeError(f"params.{parameter.name}: default value cannot be copied: {error}") from error
    return keywords
