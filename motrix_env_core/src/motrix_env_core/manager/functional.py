# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Build-time binding for stateless numerical manager functions."""

import inspect
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import Any


def bind_functional_params(
    func: Callable[..., Any], params: Mapping[str, Any], *, runtime_parameters: int = 1
) -> dict[str, Any]:
    """Bind static keywords after runtime arguments and copy omitted defaults once.

    Numerical scalar terms receive one runtime argument (ctx); event terms
    receive two (ctx, env_ids); writes are bound through configured parameters.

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
    if len(parameters) < runtime_parameters or any(
        parameter.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for parameter in parameters[:runtime_parameters]
    ):
        raise TypeError(
            f"func must take {runtime_parameters} positional runtime parameters first, starting with ManagerContext."
        )
    for parameter in parameters[:runtime_parameters]:
        if parameter.name in params:
            raise TypeError(f"params.{parameter.name}: the runtime argument is supplied by the manager.")
    for parameter in parameters[runtime_parameters:]:
        if parameter.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            raise TypeError(f"params.{parameter.name}: configuration parameters must accept keyword arguments.")
    bound = signature.bind(*(None,) * runtime_parameters, **params)
    keywords: dict[str, Any] = {}
    for parameter in parameters[runtime_parameters:]:
        if parameter.name in bound.arguments:
            keywords[parameter.name] = bound.arguments[parameter.name]
        else:
            try:
                keywords[parameter.name] = deepcopy(parameter.default)
            except (TypeError, RuntimeError) as error:
                raise TypeError(f"params.{parameter.name}: default value cannot be copied: {error}") from error
    return keywords
