# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from motrix_robots.unitree import UnitreeGo2Robot
from motrixlab.commands import view
from motrixlab.commands.view import ViewConfig

from motrix_env_core import registry


def test_default_view_target_is_cartpole(monkeypatch):
    env = MagicMock(spec=view.ArrayRLEnv)
    make_calls = []
    run_calls = []

    def make(name, *, num_envs, mode, sim, sim_device):
        make_calls.append((name, num_envs))
        return env

    monkeypatch.setattr(view.registry, "make", make)
    monkeypatch.setattr(view, "_run_env", run_calls.append)

    view.run(ViewConfig())

    assert make_calls == [("cartpole", 1)]
    assert run_calls == [env]


def test_robot_view_uses_registered_robot_config(monkeypatch):
    robot = object()
    make_calls = []
    run_calls = []

    def make_robot_config(name):
        make_calls.append(name)
        return robot

    monkeypatch.setattr(view.registry, "make_robot_config", make_robot_config)
    monkeypatch.setattr(view, "_run_robot", lambda robot, sim: run_calls.append((robot, sim)))

    view.run(ViewConfig(robot="go2"))

    assert make_calls == ["go2"]
    assert run_calls == [(robot, None)]


def test_robot_view_passes_mujoco_backend(monkeypatch):
    robot = object()
    run_calls = []
    monkeypatch.setattr(view.registry, "make_robot_config", lambda _: robot)
    monkeypatch.setattr(view, "_run_robot", lambda robot, sim: run_calls.append((robot, sim)))

    view.run(ViewConfig(robot="go2", sim="mujoco"))

    assert run_calls == [(robot, "mujoco")]


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (ViewConfig(env="cartpole", robot="go2"), "mutually exclusive"),
        (ViewConfig(robot="go2", num_envs=2), "num_envs"),
        (ViewConfig(robot="go2", sim_device="cuda"), "sim_device"),
    ],
)
def test_robot_view_rejects_incompatible_options(cfg, message):
    with pytest.raises(ValueError, match=message):
        view.run(cfg)


def test_motrixsim_robot_view_builds_scene_and_syncs_until_closed(monkeypatch):
    robot = UnitreeGo2Robot()
    from motrix_env_core.sim import app

    backend = MagicMock()
    factory = MagicMock(return_value=backend)
    renderer = backend.create_renderer.return_value
    renderer.is_closed = False
    renderer.render.side_effect = lambda: setattr(renderer, "is_closed", True)
    monkeypatch.setattr(app, "resolve_env_backend", lambda name: factory)

    view._run_robot(robot, "motrixsim")

    assert factory.call_args.args[0].objs.robot is robot
    backend.compile_writes.return_value.execute.assert_called_once()
    backend.step.assert_not_called()
    renderer.render.assert_called_once()
    renderer.close.assert_called_once()


def test_mujoco_robot_view_builds_scene_and_syncs_until_closed(monkeypatch):
    robot = UnitreeGo2Robot()
    model = object()
    data = object()
    compiled_scenes = []
    forward_calls = []
    launch_calls = []

    class FakeCompiler:
        def compile(self, scene, sim):
            compiled_scenes.append((scene, sim))
            return model

    class FakeCamera:
        def __init__(self):
            self.lookat = [0.0, 0.0, 0.0]
            self.distance = 0.0
            self.elevation = 0.0
            self.azimuth = 0.0

    class FakeLock:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc_val, exc_tb):
            return None

    class FakeViewer:
        def __init__(self):
            self.cam = FakeCamera()
            self.running = True
            self.sync_calls = 0
            self.exit_calls = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.exit_calls += 1

        def is_running(self):
            return self.running

        def lock(self):
            return FakeLock()

        def sync(self):
            self.sync_calls += 1
            self.running = False

    viewer = FakeViewer()
    fake_mujoco = SimpleNamespace(MjData=lambda model_arg: data, mj_forward=lambda *args: forward_calls.append(args))
    fake_viewer_module = SimpleNamespace(
        launch_passive=lambda *args: launch_calls.append(args) or viewer,
    )
    fake_mujoco.viewer = fake_viewer_module
    monkeypatch.setitem(sys.modules, "mujoco", fake_mujoco)
    monkeypatch.setitem(sys.modules, "mujoco.viewer", fake_viewer_module)
    fake_compiler_module = SimpleNamespace(MuJoCoSceneCompiler=lambda: FakeCompiler())
    monkeypatch.setitem(sys.modules, "motrix_env_mujoco.compiler", fake_compiler_module)
    monkeypatch.setattr(view.time, "sleep", lambda _: None)

    view._run_robot(robot, "mujoco")

    scene, sim = compiled_scenes[0]
    assert scene.objs.robot is robot
    assert isinstance(sim, view.SimCfg)
    assert forward_calls == [(model, data)]
    assert launch_calls == [(model, data)]
    assert viewer.cam.lookat == [0.0, 0.0, 0.75]
    assert viewer.cam.distance == 3.0
    assert viewer.cam.elevation == -20.0
    assert viewer.cam.azimuth == 180.0
    assert viewer.sync_calls == 1
    assert viewer.exit_calls == 1


def test_robot_view_rejects_unknown_backend():
    with pytest.raises(ValueError, match="sim"):
        view._run_robot(UnitreeGo2Robot(), "np")


def test_builtin_go2_is_available_to_view():
    assert isinstance(registry.make_robot_config("go2"), UnitreeGo2Robot)
