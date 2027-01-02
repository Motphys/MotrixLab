# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Name-keyed simulator registry with entry-point discovery.

A simulator registers once via :func:`register_sim_backend` — either
programmatically (tests may stub a backend under a real backend's name) or
through the ``motrix_env.sim_backends`` entry-point group declared by an
installed backend distribution such as ``motrix-env-motrixsim``. Factories
stay lazy so importing this package — and discovery itself — never pulls in a
native simulator.
"""

from collections.abc import Callable
from importlib.metadata import entry_points

import torch

from motrix_env_core.sim.backend import SimBackend

SimBackendLoader = Callable[[], type[SimBackend]]

SIM_BACKEND_ENTRY_POINT_GROUP = "motrix_env.sim_backends"

_sim_backends: dict[str, SimBackendLoader] = {}
_default_sim_backend: str | None = None
_discovered = False
_discovering = False


def register_sim_backend(
    name: str,
    factory: SimBackendLoader,
    *,
    default: bool = False,
) -> None:
    """Register a :class:`SimBackend` factory under a simulator name.

    Args:
        name: Simulator name, such as ``"motrixsim"``.
        factory: Builds the backend carrying the simulator's capabilities.
        default: Designates this simulator as the one used when none is
            configured explicitly.
    """
    global _default_sim_backend
    if not name:
        raise ValueError("Sim backend name must not be empty")
    if name in _sim_backends:
        if _discovering:
            # Entry-point discovery never overrides an explicit registration;
            # tests stub real backend names this way.
            return
        raise ValueError(f"Sim backend {name!r} is already registered")
    if default:
        if _default_sim_backend is not None:
            raise ValueError(f"Default sim backend is already set to {_default_sim_backend!r}")
        _default_sim_backend = name
    _sim_backends[name] = factory


def default_sim_backend_name() -> str:
    """Return the simulator used when none is configured explicitly."""
    _discover()
    if _default_sim_backend is None:
        raise ValueError("No default sim backend registered; install a backend package such as motrix-env-motrixsim.")
    return _default_sim_backend


def get_sim_backend_type(name: str) -> type[SimBackend]:
    """Return the :class:`SimBackend` subclass registered for ``name``.

    Backends are constructed with ``(scene, sim, num_envs)`` — scene
    compilation is the backend's internal affair — so the registry hands
    out the backend class, never an instance.
    """
    factory = _lookup(name)()
    if not (isinstance(factory, type) and issubclass(factory, SimBackend)):
        raise TypeError(f"Sim backend factory for {name!r} returned {type(factory).__name__}")
    return factory


def resolve_env_backend(name: str | None) -> type[SimBackend]:
    """Load an environment-capable backend for the active construction device."""
    factory = get_sim_backend_type(default_sim_backend_name() if name is None else name)
    if not factory.capabilities.env_creation:
        raise ValueError(
            f"Backend {factory.name!r} cannot create a DirectRLEnv or ManagerBasedRLEnv. "
            f"{factory.capabilities.env_creation_unavailable_reason}"
        )
    device = torch.get_default_device()
    if device.type != factory.device_type:
        raise ValueError(
            f"Sim backend {factory.name!r} requires a {factory.device_type} construction context, got {device}"
        )
    return factory


def list_sim_backends() -> tuple[str, ...]:
    """Return registered simulator names in registration order."""
    _discover()
    return tuple(_sim_backends)


def _lookup(name: str) -> SimBackendLoader:
    _discover()
    try:
        return _sim_backends[name]
    except KeyError:
        _raise_unknown(name)


def _raise_unknown(name: str) -> None:
    available = sorted(_sim_backends)
    raise ValueError(f"Unknown sim backend {name!r}; available backends: {available}")


def _discover() -> None:
    """Load backend registrations advertised by installed distributions.

    Runs at most once per process, and only when a registry lookup needs it.
    """
    global _discovered, _discovering
    if _discovered:
        return
    _discovered = True
    _discovering = True
    try:
        for entry_point in entry_points(group=SIM_BACKEND_ENTRY_POINT_GROUP):
            register = entry_point.load()
            if not callable(register):
                raise TypeError(f"Sim backend entry point {entry_point.name!r} must load a callable")
            register()
    finally:
        _discovering = False


def resolve_sim_placement(name: str | None, device: torch.device | str | None = None) -> tuple[str, torch.device]:
    """Place the selected simulator on the execution role's requested device."""
    if name is None:
        name = default_sim_backend_name()
    device_type = get_sim_backend_type(name).device_type
    try:
        placement = torch.device(device if device is not None else device_type)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid sim_device {device!r}") from exc
    if placement.type != device_type:
        raise ValueError(f"Sim backend {name!r} does not support simulation on sim_device={placement}")
    return name, placement


__all__ = [
    "SIM_BACKEND_ENTRY_POINT_GROUP",
    "SimBackendLoader",
    "get_sim_backend_type",
    "default_sim_backend_name",
    "list_sim_backends",
    "register_sim_backend",
    "resolve_sim_placement",
]
