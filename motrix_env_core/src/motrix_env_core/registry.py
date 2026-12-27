# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import copy
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import EntryPoint, entry_points
from typing import TYPE_CHECKING, Any, get_type_hints

import torch

from motrix_env_core.base import ABEnv, EnvCfg
from motrix_env_core.config.scene import RobotCfg
from motrix_env_core.sim.backend import RecordConfig
from motrix_env_core.sim.device import execution_device_context
from motrix_env_core.sim.registry import default_sim_backend_name, get_sim_backend_type

if TYPE_CHECKING:
    from motrix_env_core.array.env import ArrayEnv

EnvCfgFactory = Callable[[], EnvCfg]
RobotCfgFactory = Callable[[], RobotCfg]


@dataclass
class EnvMeta:
    env_cfg_cls: type[EnvCfg]
    env_cfg_factory: EnvCfgFactory
    env_cls: type[ABEnv] | None = None
    description: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvBuildSpec:
    """Resolved, spawn-safe environment construction metadata."""

    env_cls: type[ABEnv]
    env_cfg: EnvCfg
    sim: str | None = None
    requested_sim_device: str | None = None

    @property
    def sim_device(self) -> str:
        """Resolved training placement used by the worker topology."""
        return str(_env_device(self.env_cfg, self.sim, self.requested_sim_device))

    def make(
        self,
        *,
        num_envs: int = 1,
        mode: str = "train",
        seed: int | None = None,
        headless: bool = False,
        record: RecordConfig | None = None,
    ) -> "ArrayEnv":
        """Construct the environment. Use ``env.device_context()`` for initialization and rollout."""
        env_cfg = copy.deepcopy(self.env_cfg)
        if mode == "play":
            env_cfg.max_common_steps = 0
            env_cfg = env_cfg.for_play()
        env_cfg.validate()
        with execution_device_context(_env_device(env_cfg, self.sim, self.requested_sim_device)):
            return _construct_env(self.env_cls, env_cfg, num_envs, self.sim, seed, headless=headless, record=record)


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


def _env_device(cfg: EnvCfg, sim: str | None, sim_device: str | None) -> torch.device:
    _, device = resolve_sim_placement(sim if sim is not None else cfg.backend, sim_device)
    return device


def _construct_env(
    env_cls: type[ABEnv],
    env_cfg: EnvCfg,
    num_envs: int,
    sim: str | None,
    seed: int | None = None,
    *,
    headless: bool = False,
    record: RecordConfig | None = None,
) -> "ArrayEnv":
    """Instantiate ``env_cls``, passing ``sim`` through to the env constructor.

    ``sim=None`` lets the constructor fall back to the registered default
    simulator.
    """
    from motrix_env_core.direct.env import DirectEnv, DirectEnvCfg
    from motrix_env_core.manager.env import ManagerEnv

    output_kwargs = {"headless": headless, "record": record} if headless or record is not None else {}
    if issubclass(env_cls, ManagerEnv):
        return env_cls(env_cfg, num_envs=num_envs, backend=sim, seed=seed, **output_kwargs)
    if issubclass(env_cls, DirectEnv):
        if seed is not None and isinstance(env_cfg, DirectEnvCfg):
            env_cfg.seed = seed
        return env_cls(env_cfg, num_envs=num_envs, backend=sim, **output_kwargs)
    raise TypeError(f"Unsupported environment class '{env_cls.__name__}': must inherit DirectEnv or ManagerEnv.")


ENV_ENTRY_POINT_GROUP = "motrix_env_core.envs"

_envs: dict[str, EnvMeta] = {}
_envs_discovered = False
_envs_discovering = False
_env_entry_points: tuple[EntryPoint, ...] | None = None
_completed_env_entry_points = 0


def _discover_envs() -> None:
    """Invoke installed environment registration callbacks on the first query.

    Provider names must be unique. Completed callbacks are not repeated if a
    later load/callback fails; failures propagate and retry on the next query.
    Failed callbacks retain any registration side effects, so providers own
    recovery from partial registration. Reentrant queries see registrations
    completed so far without starting another discovery pass.
    """
    global _envs_discovered, _envs_discovering, _env_entry_points, _completed_env_entry_points
    if _envs_discovered or _envs_discovering:
        return
    _envs_discovering = True
    try:
        if _env_entry_points is None:
            providers = tuple(sorted(entry_points(group=ENV_ENTRY_POINT_GROUP), key=lambda ep: (ep.name, ep.value)))
            names = set()
            for provider in providers:
                if provider.name in names:
                    raise ValueError(
                        f"Duplicate environment provider name {provider.name!r} in entry point group "
                        f"{ENV_ENTRY_POINT_GROUP!r}"
                    )
                names.add(provider.name)
            _env_entry_points = providers
        for entry_point in _env_entry_points[_completed_env_entry_points:]:
            register = entry_point.load()
            if not callable(register):
                raise TypeError(f"Environment entry point {entry_point.name!r} must load a callable")
            register()
            _completed_env_entry_points += 1
        _envs_discovered = True
    finally:
        _envs_discovering = False


@dataclass
class RobotMeta:
    robot_cfg_cls: type[RobotCfg]
    robot_cfg_factory: RobotCfgFactory


ROBOT_ENTRY_POINT_GROUP = "motrix_env_core.robots"

_robots: dict[str, RobotMeta] = {}
_robots_discovered = False
_robots_discovering = False
_robot_entry_points: tuple[EntryPoint, ...] | None = None
_completed_robot_entry_points = 0


def _discover_robots() -> None:
    """Invoke installed robot registration callbacks on the first query.

    Completed callbacks are not repeated if a later entry point fails. Failed
    loads/callbacks propagate and are retried on the next query; any registration
    side effects of a failed callback remain. Reentrant queries see the registry
    as populated so far, without starting another discovery pass.
    """
    global _robots_discovered, _robots_discovering, _robot_entry_points, _completed_robot_entry_points
    if _robots_discovered or _robots_discovering:
        return
    _robots_discovering = True
    try:
        if _robot_entry_points is None:
            _robot_entry_points = tuple(
                sorted(entry_points(group=ROBOT_ENTRY_POINT_GROUP), key=lambda ep: (ep.name, ep.value))
            )
        for entry_point in _robot_entry_points[_completed_robot_entry_points:]:
            register = entry_point.load()
            if not callable(register):
                raise TypeError(f"Robot entry point {entry_point.name!r} must load a callable")
            register()
            _completed_robot_entry_points += 1
        _robots_discovered = True
    finally:
        _robots_discovering = False


def _get_env_meta(name: str) -> EnvMeta:
    _discover_envs()
    try:
        return _envs[name]
    except KeyError:
        raise ValueError(f"Environment '{name}' is not registered.") from None


def _env_cls_or_raise(name: str, meta: EnvMeta) -> type[ABEnv]:
    """Return the registered environment class for ``name``."""
    if meta.env_cls is None:
        raise ValueError(f"Environment '{name}' has no registered environment class.")
    return meta.env_cls


def contains(name: str) -> bool:
    """Discover installed environment plugins and check for a registered config."""
    _discover_envs()
    return name in _envs


def _description_from_docstring(env_cfg_provider: type[EnvCfg] | EnvCfgFactory) -> dict[str, str]:
    docstring = inspect.getdoc(env_cfg_provider)
    if not docstring:
        return {}

    lines = [line.strip() for line in docstring.splitlines() if line.strip()]
    descriptions = {"en": lines[0]}
    for line in lines[1:]:
        if line.startswith("zh_CN:"):
            description = line.removeprefix("zh_CN:").strip()
            if description:
                descriptions["zh_CN"] = description
            break
    return descriptions


def register_env_config(
    name: str,
    env_cfg_provider: type[EnvCfg] | EnvCfgFactory,
    *,
    cfg_type: type[EnvCfg] | None = None,
):
    """Register an environment config class or a typed zero-argument factory."""
    if name in _envs.keys():
        raise ValueError(f"Environment '{name}' is already registered.")

    if isinstance(env_cfg_provider, type):
        if not issubclass(env_cfg_provider, EnvCfg):
            raise TypeError(f"Environment config class must inherit EnvCfg, got {env_cfg_provider!r}")
        if cfg_type is not None and cfg_type is not env_cfg_provider:
            raise TypeError("cfg_type must not differ from the registered environment config class")
        cfg_type = env_cfg_provider
    else:
        if cfg_type is None:
            cfg_type = get_type_hints(env_cfg_provider).get("return")
        if cfg_type is None:
            raise TypeError("Environment config factory requires a return type annotation or explicit cfg_type")
        if not isinstance(cfg_type, type) or not issubclass(cfg_type, EnvCfg):
            raise TypeError(f"Environment config factory type must inherit EnvCfg, got {cfg_type!r}")

    _envs[name] = EnvMeta(
        env_cfg_cls=cfg_type,
        env_cfg_factory=env_cfg_provider,
        description=_description_from_docstring(env_cfg_provider),
    )


def envcfg(
    name: str,
    *,
    cfg_type: type[EnvCfg] | None = None,
) -> Callable[[Any], Any]:
    """
    Decorator to register an environment configuration class with a name.

    Usage:
        @envcfg("my-env")
        @configclass
        class MyEnvCfg(EnvCfg):
            ...

        @envcfg("my-preset")
        def make_my_preset() -> MyEnvCfg:
            return MyEnvCfg(...)
    """

    def decorator(provider: Any) -> Any:
        register_env_config(name, provider, cfg_type=cfg_type)
        return provider

    return decorator


def register_robot_config(
    name: str,
    robot_cfg_provider: type[RobotCfg] | RobotCfgFactory,
    *,
    cfg_type: type[RobotCfg] | None = None,
) -> None:
    """Register a robot config class or a typed zero-argument factory."""
    if name in _robots:
        raise ValueError(f"Robot '{name}' is already registered.")

    if isinstance(robot_cfg_provider, type):
        if not issubclass(robot_cfg_provider, RobotCfg):
            raise TypeError(f"Robot config class must inherit RobotCfg, got {robot_cfg_provider!r}")
        if cfg_type is not None and cfg_type is not robot_cfg_provider:
            raise TypeError("cfg_type must not differ from the registered robot config class")
        cfg_type = robot_cfg_provider
    else:
        if cfg_type is None:
            cfg_type = get_type_hints(robot_cfg_provider).get("return")
        if cfg_type is None:
            raise TypeError("Robot config factory requires a return type annotation or explicit cfg_type")
        if not isinstance(cfg_type, type) or not issubclass(cfg_type, RobotCfg):
            raise TypeError(f"Robot config factory type must inherit RobotCfg, got {cfg_type!r}")

    _robots[name] = RobotMeta(robot_cfg_cls=cfg_type, robot_cfg_factory=robot_cfg_provider)


def robotcfg(name: str, *, cfg_type: type[RobotCfg] | None = None) -> Callable[[Any], Any]:
    """Decorate a robot config class or factory for registration under ``name``."""

    def decorator(provider: Any) -> Any:
        register_robot_config(name, provider, cfg_type=cfg_type)
        return provider

    return decorator


def make_robot_config(name: str) -> RobotCfg:
    """Discover installed robot plugins, then create and validate a fresh config."""
    _discover_robots()
    if name not in _robots:
        raise ValueError(f"Robot '{name}' is not registered.")

    meta = _robots[name]
    robot_cfg = meta.robot_cfg_factory()
    if not isinstance(robot_cfg, meta.robot_cfg_cls):
        raise TypeError(
            f"Robot '{name}' config factory must return {meta.robot_cfg_cls.__name__}, got {type(robot_cfg).__name__}"
        )
    robot_cfg.validate("robot")
    return robot_cfg


def list_registered_robots() -> dict[str, dict[str, Any]]:
    """Discover installed robot plugins and list their registered configs."""
    _discover_robots()
    return {
        name: {
            "config_class": meta.robot_cfg_cls.__name__,
        }
        for name, meta in _robots.items()
    }


def make_env_config(
    name: str,
    env_cfg_override: dict[str, Any] | None = None,
    mode: str = "train",
) -> EnvCfg:
    """Create, override, and validate a fresh config for a registered environment."""
    meta = _get_env_meta(name)
    env_cfg = meta.env_cfg_factory()
    if not isinstance(env_cfg, meta.env_cfg_cls):
        raise TypeError(
            f"Environment '{name}' config factory must return {meta.env_cfg_cls.__name__}, got {type(env_cfg).__name__}"
        )

    if mode == "play":
        env_cfg.max_common_steps = 0
        env_cfg = env_cfg.for_play()
    if env_cfg_override is not None:
        for key, value in env_cfg_override.items():
            if hasattr(env_cfg, key):
                setattr(env_cfg, key, value)
            else:
                raise ValueError(f"Config class '{env_cfg.__class__.__name__}' has no attribute '{key}'")

    env_cfg.validate()
    return env_cfg


def register_env(name: str, env_cls: type[ABEnv]):
    """Register an environment class with a name."""
    from motrix_env_core.array.env import ArrayEnv

    if not issubclass(env_cls, ArrayEnv):
        raise TypeError(f"Environment class '{env_cls.__name__}' must inherit DirectEnv or ManagerEnv.")

    if name not in _envs:
        raise ValueError(f"Environment '{name}' is not registered. Please register the config first.")

    if _envs[name].env_cls is not None:
        raise ValueError(f"Environment '{name}' is already registered.")

    _envs[name].env_cls = env_cls


def env(name: str) -> Callable[[type[ABEnv]], type[ABEnv]]:
    """
    Decorator to register an environment class with a name.

    Usage:
        @registry.env("my-env")
        class MyEnv(DirectEnv):
            ...
    """

    def decorator(cls: type[ABEnv]) -> type[ABEnv]:
        register_env(name, cls)
        return cls

    return decorator


def resolve(
    name: str,
    env_cfg: EnvCfg | None = None,
    sim: str | None = None,
    *,
    sim_device: str | None = None,
) -> EnvBuildSpec:
    """Resolve a registered environment into spawn-safe construction metadata."""

    meta = _get_env_meta(name)
    env_cls = _env_cls_or_raise(name, meta)
    if env_cfg is None:
        env_cfg = make_env_config(name)
    else:
        env_cfg = copy.deepcopy(env_cfg)
        env_cfg.validate()

    if sim_device is not None:
        _env_device(env_cfg, sim, sim_device)
    return EnvBuildSpec(
        env_cls=env_cls,
        env_cfg=env_cfg,
        sim=sim,
        requested_sim_device=sim_device,
    )


def make(
    name: str,
    env_cfg_override: dict[str, Any] | None = None,
    num_envs: int = 1,
    mode: str = "train",
    sim: str | None = None,
    seed: int | None = None,
    *,
    sim_device: str | None = None,
    headless: bool = False,
    record: RecordConfig | None = None,
) -> "ArrayEnv":
    """
    Create an environment instance by name.

    Use ``with env.device_context():`` for initialization, rollout and renderer cleanup.

    Args:
        name: Environment name
        env_cfg_override: Dictionary of config overrides.
        num_envs: Number of environments to create
        mode: Rollout mode, "train" or "play". "play" selects the config's
            ``for_play()`` variant; the environment itself never sees the mode.
        sim: Simulator name resolved through the SimBackend registry
            (:func:`motrix_env_core.sim.registry.get_sim_backend_type`) and
            injected into manager-based environments.
        sim_device: Simulation device override, such as cpu or cuda:0.
        seed: Override the direct task seed or pass a seed to the manager runtime.
        headless: Disable window output independently of the rollout config.
        record: Optional image dimensions and recording settings.
    Returns:
        Environment instance
    """
    meta = _get_env_meta(name)
    env_cfg = make_env_config(
        name,
        env_cfg_override=env_cfg_override,
        mode=mode,
    )
    env_cls = _env_cls_or_raise(name, meta)
    with execution_device_context(_env_device(env_cfg, sim, sim_device)):
        return _construct_env(env_cls, env_cfg, num_envs, sim, seed, headless=headless, record=record)


def list_registered_envs() -> dict[str, dict[str, Any]]:
    """Discover plugins and list environments with localized summaries."""
    _discover_envs()
    result = {}
    for name, meta in _envs.items():
        result[name] = {
            "config_class": meta.env_cfg_cls.__name__,
            "description": dict(meta.description),
        }
    return result
