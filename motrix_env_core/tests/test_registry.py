# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.base import ABEnv
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import MjcfFileCfg, RobotCfg, SceneCfg
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.rl.direct import DirectRLEnv, DirectRLEnvCfg
from motrix_env_core.rl.env import ArrayEnvState
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from motrix_env_core.sim import ModelQuery
from motrix_env_core.sim.backend import RecordConfig, RenderConfig, SimBackend, SimBackendCapabilities
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.read import ReadProgram
from motrix_env_core.sim.registry import register_sim_backend


class _EmptyReadProgram(ReadProgram):
    """Serves an empty declared query set."""

    @property
    def arena_bytes(self) -> int:
        return 0

    @property
    def keys(self) -> tuple[str, ...]:
        return ()

    def query(self, key: str):
        raise KeyError(key)

    def view(self, key: str) -> np.ndarray:
        raise KeyError(key)

    def execute(self, env_ids=None) -> None:
        pass


class _FakeRegistryBackend(SimBackend):
    """Minimal compile-free backend so core tests never need a real simulator."""

    name = "fake-registry"

    def __init__(self, scene, sim, num_envs: int, *, render=None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        self.num_envs = num_envs

    @property
    def entity_map(self) -> SceneEntityMap:
        return SceneEntityMap()

    @property
    def num_dof_pos(self) -> int:
        return 0

    @property
    def num_dof_vel(self) -> int:
        return 0

    @property
    def num_actuators(self) -> int:
        return 0

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        pass

    def _compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        del queries
        return SimModel(entity_map=SceneEntityMap(), query_values={})

    def _compile_reads(self, queries) -> ReadProgram:
        assert not queries
        return _EmptyReadProgram()


register_sim_backend("fake-registry", lambda: _FakeRegistryBackend)


@pytest.fixture(autouse=True)
def _restore_global_registry(monkeypatch):
    """Drop any envs/robots a test registers so they do not leak across tests.

    Several tests below register throwaway env/robot configs into the module-level
    registry. Without cleanup they leak into later tests (e.g. the robot-docs suite
    asserts the registered robot set matches its metadata) and into whole-repo runs.
    """
    # Core unit tests must not discover installed environment/robot distributions.
    monkeypatch.setattr(registry, "_envs", {})
    monkeypatch.setattr(registry, "_envs_discovered", False)
    monkeypatch.setattr(registry, "_envs_discovering", False)
    monkeypatch.setattr(registry, "_env_entry_points", None)
    monkeypatch.setattr(registry, "_completed_env_entry_points", 0)
    monkeypatch.setattr(registry, "entry_points", lambda *, group: ())
    monkeypatch.setattr(registry, "_robots", {})
    monkeypatch.setattr(registry, "_robots_discovered", False)
    monkeypatch.setattr(registry, "_robots_discovering", False)
    monkeypatch.setattr(registry, "_robot_entry_points", None)
    monkeypatch.setattr(registry, "_completed_robot_entry_points", 0)
    envs_before = set(registry._envs)
    robots_before = set(registry._robots)
    yield
    for name in set(registry._envs) - envs_before:
        registry._envs.pop(name, None)
    for name in set(registry._robots) - robots_before:
        registry._robots.pop(name, None)


def test_importing_framework_does_not_import_builtin_environments():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import motrix_env_core; assert 'motrix_envs' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("base_class", [DirectRLEnv, ManagerBasedRLEnv])
def test_environment_registration_requires_supported_base_class(base_class, monkeypatch) -> None:
    class CustomEnvironment(base_class):
        pass

    meta = registry.EnvMeta(env_cfg_cls=registry.EnvCfg, env_cfg_factory=registry.EnvCfg)
    monkeypatch.setitem(registry._envs, "scratch-env", meta)
    registry.register_env("scratch-env", CustomEnvironment)
    assert registry._env_cls_or_raise("scratch-env", meta) is CustomEnvironment

    class UnknownEnv(ABEnv):
        pass

    with pytest.raises(TypeError, match="must inherit DirectRLEnv or ManagerBasedRLEnv"):
        registry.register_env("scratch-env", UnknownEnv)


def test_environment_metadata_requires_a_registered_class() -> None:
    meta = registry.EnvMeta(env_cfg_cls=registry.EnvCfg, env_cfg_factory=registry.EnvCfg)

    with pytest.raises(ValueError, match="has no registered environment class"):
        registry._env_cls_or_raise("test-env", meta)

    meta = registry.EnvMeta(env_cfg_cls=registry.EnvCfg, env_cfg_factory=registry.EnvCfg, env_cls=DirectRLEnv)
    assert registry._env_cls_or_raise("test-env", meta) is DirectRLEnv


def test_manager_seed_is_passed_to_manager_environment():
    captured = {}

    class FakeManagerEnv(ManagerBasedRLEnv):
        def __init__(self, cfg, num_envs=1, backend=None, seed=None):
            captured["seed"] = seed

    cfg = ManagerBasedRLEnvCfg()
    registry._construct_env(FakeManagerEnv, cfg, 1, "fake-registry", 17)

    assert captured["seed"] == 17


@pytest.mark.parametrize("use_spec", [False, True], ids=["registry", "build-spec"])
@pytest.mark.parametrize("mode", ["train", "play"])
@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize("workflow", ["direct", "manager"])
def test_runtime_output_settings_survive_play_variants(use_spec, mode, headless, workflow):
    """Explicit runtime settings apply after play variants, even when they return fresh configs."""
    env_name = "core-test-render-env"
    cfg_base = DirectRLEnvCfg if workflow == "direct" else ManagerBasedRLEnvCfg
    env_base = DirectRLEnv if workflow == "direct" else ManagerBasedRLEnv

    @registry.envcfg(env_name)
    @configclass
    class RenderEnvCfg(cfg_base):
        scene: SceneCfg = SceneCfg()
        max_common_steps: int = 120

        def for_play(self):
            return type(self)(max_episode_seconds=5.0, max_common_steps=self.max_common_steps)

    @registry.env(env_name)
    class RenderEnv(env_base):
        def __init__(self, cfg, num_envs=1, backend=None, seed=None, *, headless=False, record=None):
            self.cfg_at_construction = cfg
            self.output_at_construction = (headless, record)

        observation_spec = property(lambda self: None)
        action_space = property(lambda self: None)

        def apply_action(self, actions, state):
            return state

        def compute_transition(self, state):
            return state

        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            pass

    record = RecordConfig(width=640, height=480)
    spec = registry.resolve(env_name)
    if use_spec:
        env = spec.make(mode=mode, headless=headless, record=record)
    else:
        env = registry.make(env_name, mode=mode, headless=headless, record=record)

    cfg = env.cfg_at_construction
    assert env.output_at_construction == (headless, record)
    assert env.output_at_construction[1] is record
    assert cfg.max_episode_seconds == (5.0 if mode == "play" else None)
    assert cfg.max_common_steps == (0 if mode == "play" else 120)
    assert spec.make().cfg_at_construction.max_common_steps == 120
    # Output requests belong to the rollout, not the reusable spec or task config.
    assert spec.make().output_at_construction == (False, None)
    assert not hasattr(cfg, "headless")


@pytest.mark.parametrize("workflow", ["direct", "manager"])
@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize("record", [None, RecordConfig(width=640, height=480)])
def test_render_config_reaches_backend_construction(workflow, headless, record, monkeypatch):
    from motrix_env_core.sim import registry as sim_registry

    class DirectRenderEnv(DirectRLEnv):
        observation_spec = property(lambda self: None)
        action_space = property(lambda self: None)

        def apply_action(self, actions, state):
            return state

        def compute_transition(self, state):
            return state

        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            pass

    class BackendConstructionReached(Exception):
        pass

    cfg_type = DirectRLEnvCfg if workflow == "direct" else ManagerBasedRLEnvCfg
    cfg = cfg_type(scene=SceneCfg())

    class RenderBackend(_FakeRegistryBackend):
        def __init__(self, scene, sim, num_envs, *, render: RenderConfig):
            assert render == RenderConfig(headless=headless, record=record)
            assert render.record is record
            assert scene is cfg.scene
            raise BackendConstructionReached

    factory = RenderBackend

    monkeypatch.setattr(sim_registry, "get_sim_backend_type", lambda name: factory)
    env_type = DirectRenderEnv if workflow == "direct" else ManagerBasedRLEnv
    with pytest.raises(BackendConstructionReached):
        env_type(cfg, backend="render-test", headless=headless, record=record)


@pytest.mark.parametrize("workflow", ["direct", "manager"])
@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize("use_spec", [False, True], ids=["registry", "build-spec"])
def test_environment_creation_rejects_compile_only_backends(workflow, headless, use_spec, monkeypatch):
    """Reject unsupported runtime selection before constructing or compiling a backend."""
    from motrix_env_core.sim import registry as sim_registry

    class CompileOnlyBackend(_FakeRegistryBackend):
        name = "compile-only"
        capabilities = SimBackendCapabilities(
            env_creation=False,
            env_creation_unavailable_reason="This backend only supports scene compilation.",
        )

        def __init__(self, scene: SceneCfg, sim, num_envs: int) -> None:
            pytest.fail("Compile-only backend must not be constructed by an environment")

    monkeypatch.setitem(sim_registry._sim_backends, "compile-only", lambda: CompileOnlyBackend)
    env_name = "core-test-compile-only-env"
    cfg_type = DirectRLEnvCfg if workflow == "direct" else ManagerBasedRLEnvCfg
    env_base = DirectRLEnv if workflow == "direct" else ManagerBasedRLEnv

    @registry.envcfg(env_name)
    @configclass
    class RuntimeEnvCfg(cfg_type):
        scene: SceneCfg = SceneCfg()

    @registry.env(env_name)
    class RuntimeEnv(env_base):
        observation_spec = property(lambda self: None)
        action_space = property(lambda self: None)

        def apply_action(self, actions, state):
            pass

        def compute_transition(self, state):
            pass

        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            pass

    with pytest.raises(
        ValueError, match="Backend 'compile-only'.*cannot create a DirectRLEnv or ManagerBasedRLEnv"
    ) as exc_info:
        if use_spec:
            registry.resolve(env_name, sim="compile-only").make(headless=headless)
        else:
            registry.make(env_name, sim="compile-only", headless=headless)
    assert CompileOnlyBackend.capabilities.env_creation_unavailable_reason in str(exc_info.value)


def test_custom_environment_can_be_registered_and_created_without_builtins():
    env_name = "core-test-custom-env"

    @registry.envcfg(env_name)
    @configclass
    class CustomEnvCfg(DirectRLEnvCfg):
        """Custom environment used by the registry test.

        zh_CN: Registry 测试使用的自定义环境。
        """

        scene: SceneCfg = SceneCfg()

    @registry.env(env_name)
    class CustomEnv(DirectRLEnv[CustomEnvCfg]):
        def __init__(self, cfg, num_envs=1, backend=None):
            self.constructor_tensor = torch.empty(1)
            super().__init__(cfg, num_envs, backend)
            self.task_tensor = torch.empty(self.num_envs)

        def _init_owned_state(self):
            super()._init_owned_state()
            self.initialization_tensor = torch.empty(1)

        @property
        def observation_spec(self) -> ObservationSpec:
            return ObservationSpec(
                {"policy": ObservationGroupSpec(gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32))}
            )

        @property
        def action_space(self) -> gym.spaces.Box:
            return gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
            return state

        def compute_transition(self, state: ArrayEnvState) -> None:
            return state

        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            pass

    with torch.device("meta"):
        with pytest.raises(RuntimeError, match="rollout interrupted"):
            env = registry.make(env_name, num_envs=2, sim="fake-registry")
            assert torch.empty(0).device.type == "meta"
            with env.device_context():
                env.reset()
                assert torch.empty(0).device == env.device
                raise RuntimeError("rollout interrupted")
        assert torch.empty(0).device.type == "meta"
        assert env.constructor_tensor.device.type == "cpu"
        assert env.initialization_tensor.device.type == "cpu"
        assert env.task_tensor.device.type == "cpu"
        bare_env = registry.EnvBuildSpec(CustomEnv, env.cfg, sim="fake-registry").make(num_envs=2)
        assert bare_env.task_tensor.device.type == "cpu"
        assert torch.empty(1).device.type == "meta"

    assert isinstance(env, CustomEnv)
    assert env.num_envs == 2
    assert registry.list_registered_envs()[env_name]["description"] == {
        "en": "Custom environment used by the registry test.",
        "zh_CN": "Registry 测试使用的自定义环境。",
    }


def test_custom_robot_config_can_be_registered_and_created(tmp_path):
    robot_name = "core-test-custom-robot"
    model_path = tmp_path / "robot.xml"
    model_path.write_text("<mujoco/>", encoding="utf-8")

    @registry.robotcfg(robot_name)
    @configclass(kw_only=True)
    class CustomRobotCfg(RobotCfg):
        model: MjcfFileCfg = MjcfFileCfg(file=model_path)
        base_link_name: str = "base"

    first = registry.make_robot_config(robot_name)
    second = registry.make_robot_config(robot_name)

    assert isinstance(first, CustomRobotCfg)
    assert isinstance(second, CustomRobotCfg)
    assert first is not second
    assert registry.list_registered_robots()[robot_name] == {"config_class": "CustomRobotCfg"}


def test_direct_env_resolves_sim_backend_through_registry():
    env_name = "core-test-direct-env"

    @registry.envcfg(env_name)
    @configclass
    class DirectSimCfg(DirectRLEnvCfg):
        """Direct env used by the registry sim test."""

        scene: SceneCfg = SceneCfg()

    @registry.env(env_name)
    class DirectSimEnv(DirectRLEnv[DirectSimCfg]):
        @property
        def observation_spec(self) -> ObservationSpec:
            return ObservationSpec(
                {"policy": ObservationGroupSpec(gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32))}
            )

        @property
        def action_space(self) -> gym.spaces.Box:
            return gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
            return state

        def compute_transition(self, state: ArrayEnvState) -> None:
            return state

        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            pass

    env = registry.make(env_name, num_envs=2, sim="fake-registry")

    assert isinstance(env, DirectSimEnv)
    assert env.num_envs == 2


@dataclass
class _EnvEntryPoint:
    name: str
    value: str
    callback: object
    loads: int = 0
    load_error: Exception | None = None

    def load(self):
        self.loads += 1
        if self.load_error is not None:
            raise self.load_error
        return self.callback


@configclass
class _PluginEnvCfg(DirectRLEnvCfg):
    scene: SceneCfg = SceneCfg()


class _PluginEnv(DirectRLEnv[_PluginEnvCfg]):
    pass


def _register_plugin_env(name):
    registry.envcfg(name)(_PluginEnvCfg)
    registry.env(name)(_PluginEnv)


def test_resolve_validates_device_override_and_preserves_input(monkeypatch):
    from motrix_env_core.sim import registry as sim_registry

    class AcceleratedBackend(_FakeRegistryBackend):
        device_type = "cuda"

    monkeypatch.setattr(sim_registry, "_discovered", True)
    monkeypatch.setattr(sim_registry, "_default_sim_backend", "fake-registry")
    monkeypatch.setitem(sim_registry._sim_backends, "fake-gpu", lambda: AcceleratedBackend)

    _register_plugin_env("device-override")
    cfg = registry.make_env_config("device-override")
    with pytest.raises(ValueError, match="sim_device"):
        registry.resolve("device-override", cfg, sim_device="cuda:0")
    assert registry.resolve("device-override", cfg, sim_device="cpu").sim_device == "cpu"
    spec = registry.resolve("device-override", cfg, sim="fake-gpu", sim_device="cuda:2")
    assert spec.sim_device == "cuda:2"
    assert cfg.backend is None


@pytest.mark.parametrize("query", ["contains", "config", "resolve", "make", "list"])
def test_env_plugins_are_lazy_sorted_once_at_every_query_boundary(monkeypatch, query):
    calls = []
    metadata_queries = []

    def register(name):
        calls.append(name)
        _register_plugin_env(name)

    a = _EnvEntryPoint("a", "external_a:register", lambda: register("plugin-a"))
    b = _EnvEntryPoint("b", "external_b:register", lambda: register("plugin-b"))

    def entry_points(*, group):
        metadata_queries.append(group)
        return [b, a]

    monkeypatch.setattr(registry, "entry_points", entry_points)
    monkeypatch.setattr(registry, "_construct_env", lambda cls, cfg, *args, **kwargs: (cls, cfg))
    _register_plugin_env("manual")
    assert metadata_queries == []
    if query == "contains":
        assert registry.contains("plugin-a")
    elif query == "config":
        assert isinstance(registry.make_env_config("plugin-a"), _PluginEnvCfg)
    elif query == "resolve":
        assert registry.resolve("plugin-a", env_cfg=_PluginEnvCfg()).env_cls is _PluginEnv
    elif query == "make":
        cls, cfg = registry.make("plugin-a", sim="fake-registry")
        assert cls is _PluginEnv
        assert isinstance(cfg, _PluginEnvCfg)
    else:
        assert "plugin-a" in registry.list_registered_envs()
    first = registry.make_env_config("plugin-a")
    assert first is not registry.make_env_config("plugin-a")
    assert registry.resolve("manual").env_cls is _PluginEnv
    assert set(registry.list_registered_envs()) == {"manual", "plugin-a", "plugin-b"}
    assert registry.contains("manual")
    assert metadata_queries == [registry.ENV_ENTRY_POINT_GROUP]
    assert calls == ["plugin-a", "plugin-b"]
    assert a.loads == b.loads == 1


def test_env_plugin_registration_can_reenter_queries_and_decorators(monkeypatch):
    def register():
        assert registry.list_registered_envs() == {}
        assert not registry.contains("recursive")
        _register_plugin_env("recursive")
        assert registry.contains("recursive")
        assert isinstance(registry.make_env_config("recursive"), _PluginEnvCfg)
        assert registry.resolve("recursive").env_cls is _PluginEnv
        assert "recursive" in registry.list_registered_envs()

    ep = _EnvEntryPoint("recursive", "external:register", register)
    monkeypatch.setattr(registry, "entry_points", lambda *, group: [ep])
    assert registry.contains("recursive")
    assert ep.loads == 1


@pytest.mark.parametrize("failure", ["metadata", "load", "noncallable", "callback"])
def test_env_plugin_errors_propagate_and_retry_even_for_manual_queries(monkeypatch, failure):
    error = RuntimeError("external provider failed")
    _register_plugin_env("manual")

    def fail():
        raise error

    ep = _EnvEntryPoint("broken", "external:register", fail)
    if failure == "load":
        ep.load_error = error
    elif failure == "noncallable":
        ep.callback = object()

    def entry_points(*, group):
        if failure == "metadata":
            raise error
        return [ep]

    monkeypatch.setattr(registry, "entry_points", entry_points)
    for _ in range(2):
        if failure == "noncallable":
            with pytest.raises(TypeError, match="Environment entry point 'broken' must load a callable"):
                registry.contains("manual")
        else:
            with pytest.raises(RuntimeError) as caught:
                registry.contains("manual")
            assert caught.value is error
    if failure != "metadata":
        assert ep.loads == 2
    ep.load_error = None
    ep.callback = lambda: _register_plugin_env("recovered")
    monkeypatch.setattr(registry, "entry_points", lambda *, group: [ep])
    assert registry.contains("recovered")
    assert registry.contains("manual")


def test_env_plugin_retry_does_not_repeat_completed_providers(monkeypatch):
    def fail_after_registering():
        _register_plugin_env("partial")
        raise RuntimeError("retry provider")

    first = _EnvEntryPoint("a", "external_a:register", lambda: _register_plugin_env("first"))
    second = _EnvEntryPoint("b", "external_b:register", fail_after_registering)
    monkeypatch.setattr(registry, "entry_points", lambda *, group: [first, second])
    with pytest.raises(RuntimeError, match="retry provider"):
        registry.list_registered_envs()
    # Side effects are retained, not rolled back; providers own partial recovery.
    with pytest.raises(ValueError, match="Environment 'partial' is already registered"):
        registry.list_registered_envs()
    second.callback = lambda: _register_plugin_env("second")
    assert set(registry.list_registered_envs()) == {"first", "partial", "second"}
    assert first.loads == 1
    assert second.loads == 3


@pytest.mark.parametrize("second_value", ["external_a:register", "external_b:register"])
def test_env_duplicate_provider_names_fail_before_loading(monkeypatch, second_value):
    first = _EnvEntryPoint("duplicate", "external_a:register", lambda: None)
    second = _EnvEntryPoint("duplicate", second_value, lambda: None)
    monkeypatch.setattr(registry, "entry_points", lambda *, group: [first, second])
    for _ in range(2):
        with pytest.raises(ValueError, match="Duplicate environment provider name 'duplicate'"):
            registry.list_registered_envs()
    assert first.loads == second.loads == 0


def test_env_plugin_registration_conflicts_are_not_silently_skipped(monkeypatch):
    _register_plugin_env("manual")
    ep = _EnvEntryPoint("external", "external:register", lambda: _register_plugin_env("manual"))
    monkeypatch.setattr(registry, "entry_points", lambda *, group: [ep])
    with pytest.raises(ValueError, match="Environment 'manual' is already registered"):
        registry.make_env_config("manual")
    assert registry._envs["manual"].env_cfg_cls is _PluginEnvCfg
    assert registry._envs["manual"].env_cls is _PluginEnv
