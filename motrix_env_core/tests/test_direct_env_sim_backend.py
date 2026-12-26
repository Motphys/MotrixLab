# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fake-backend tests for the DirectEnv SimBackend boundary."""

import subprocess
import sys
from collections.abc import Iterable

import gymnasium as gym
import numpy as np
import pytest
import torch

from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.config.scene.actuator import ActuatorCfg, MotorActuatorCfg, RefActuatorCfg
from motrix_env_core.config.scene.base import BodyCfg, SceneObjsCfg
from motrix_env_core.config.scene.mjcf import MjcfFileCfg
from motrix_env_core.direct.env import ArrayEnvState, DirectEnv, DirectEnvCfg
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim import (
    ActuatorCtrlQuery,
    DofPositionQuery,
    DofVelocityQuery,
    ModelQuery,
    ReadProgram,
)
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.registry import register_sim_backend
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, JointPositionWrite, JointVelocityWrite, WriteProgram


def _core_model() -> SimModel:
    """The required core layout every backend must surface as ``env.model``."""
    return SimModel(entity_map=SceneEntityMap(actuator_names=("a", "b")), query_values={})


class _FakeWriteProgram(WriteProgram):
    def __init__(self, backend: "_FakeBackend", writes, reset: bool) -> None:
        self._backend = backend
        self._reset = reset
        self._buffers = {}
        for name, write in writes.items():
            if isinstance(write, CtrlTargetsWrite):
                self._buffers[name] = np.zeros((backend.num_envs, backend.num_actuators), dtype=np.float32)
            elif isinstance(write, JointPositionWrite):
                self._buffers[name] = np.zeros_like(backend.dof_pos)
            elif isinstance(write, JointVelocityWrite):
                self._buffers[name] = np.zeros_like(backend.dof_vel)

    def buffer(self, name: str) -> np.ndarray:
        return self._buffers[name]

    def execute(self, env_ids=None) -> None:
        ids = np.arange(self._backend.num_envs, dtype=np.int64) if env_ids is None else env_ids.cpu().numpy()
        if self._reset:
            self._backend.reset_calls.append((ids.copy(), self.buffer("state_position")[ids].copy()))
            self._backend.dof_pos[ids] = self.buffer("state_position")[ids]
            self._backend.dof_vel[ids] = self.buffer("state_velocity")[ids]
            self._backend.actuator_ctrls[ids] = 0.0
        if "ctrl" in self._buffers:
            self._backend.ctrl_writes += 1
            self._backend.actuator_ctrls[ids] = self.buffer("ctrl")[ids]


class _FakeWriteCompiler:
    def __init__(self, backend: "_FakeBackend") -> None:
        self._backend = backend

    def compile(self, writes, *, reset: bool = False, forward_kinematics: bool = True) -> WriteProgram:
        del forward_kinematics
        return _FakeWriteProgram(self._backend, writes, reset)


class _FakeReadProgram(ReadProgram):
    """Owns one contiguous buffer with one region per whole-space runtime key."""

    def __init__(self, backend: "_FakeBackend", queries: dict) -> None:
        self._backend = backend
        self._keys = tuple(queries)
        self._queries = dict(queries)
        keys = self._keys
        widths = tuple(getattr(backend, key).shape[1] for key in keys)
        self.storage = np.zeros((backend.num_envs, sum(widths)), dtype=np.float32)
        self._views: dict[str, np.ndarray] = {}
        offset = 0
        for key, width in zip(keys, widths):
            view = self.storage[:, offset : offset + width]
            view.flags.writeable = False
            self._views[key] = view
            offset += width

    @property
    def arena_bytes(self) -> int:
        return int(self.storage.nbytes)

    def view(self, key: str) -> np.ndarray:
        return self._views[key]

    @property
    def keys(self) -> tuple[str, ...]:
        return self._keys

    def query(self, key: str):
        return self._queries[key]

    def execute(self, env_ids=None) -> None:
        offset = 0
        for key in self._keys:
            values = getattr(self._backend, key)
            columns = slice(offset, offset + values.shape[1])
            if env_ids is None:
                self.storage[:, columns] = values
            else:
                self.storage[env_ids, columns] = values[env_ids]
            offset += values.shape[1]


class _FakeBackend(SimBackend):
    name = "fake"

    last: "_FakeBackend | None" = None

    def __init__(self, scene, sim, num_envs: int, *, render=None) -> None:
        super().__init__(scene, sim, num_envs, render=render)
        self.num_envs = num_envs
        self.dof_pos = np.zeros((num_envs, self.num_dof_pos), dtype=np.float32)
        self.dof_vel = np.zeros((num_envs, self.num_dof_vel), dtype=np.float32)
        self.actuator_ctrls = np.zeros((num_envs, self.num_actuators), dtype=np.float32)
        self.step_calls: list[int] = []
        self.reset_calls: list[tuple[np.ndarray, np.ndarray]] = []
        self.ctrl_writes = 0
        self._write_compiler = _FakeWriteCompiler(self)
        _FakeBackend.last = self

    @property
    def entity_map(self) -> SceneEntityMap:
        return _core_model().entity_map

    @property
    def num_dof_pos(self) -> int:
        return 2

    @property
    def num_dof_vel(self) -> int:
        return 2

    @property
    def num_actuators(self) -> int:
        return 2

    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        self.step_calls.append(substeps)
        self.dof_pos += self.dof_vel * np.float32(substeps)

    def _compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        del queries
        return _core_model()

    def _compile_reads(self, queries) -> ReadProgram:
        return _FakeReadProgram(self, queries)

    def _compile_writes(self, writes, *, reset: bool, reset_overrides: bool, forward_kinematics: bool) -> WriteProgram:
        return self._write_compiler.compile(writes, reset=reset, forward_kinematics=forward_kinematics)


register_sim_backend("fake-direct", lambda: _FakeBackend)


@configclass
class _FakeDirectCfg(DirectEnvCfg):
    scene: SceneCfg = SceneCfg()


class _FakeDirectEnv(DirectEnv[_FakeDirectCfg]):
    def __init__(self, cfg: _FakeDirectCfg, num_envs: int, backend: str | None = None) -> None:
        super().__init__(cfg, num_envs, backend=backend)
        self.sim_data = self.sim.compile_reads(
            {
                "dof_pos": DofPositionQuery(),
                "dof_vel": DofVelocityQuery(),
                "actuator_ctrls": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None)),
            }
        )
        self._ctrl_writes = self.sim.compile_writes({"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))})
        self._reset_program = self.sim.compile_writes(
            {
                "state_position": JointPositionWrite(selection=JointSelector(entity=None, names=("j0", "j1"))),
                "state_velocity": JointVelocityWrite(selection=JointSelector(entity=None, names=("j0", "j1"))),
            },
            reset=True,
        )
        self._action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self._observation_spec = ObservationSpec(
            {"policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32))}
        )

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def action_space(self):
        return self._action_space

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        ctrl = self._ctrl_writes.buffer("ctrl")
        ctrl[:] = actions.detach().cpu().numpy().astype(np.float32, copy=False)
        self._ctrl_writes.execute()
        return None

    def compute_transition(self, state: ArrayEnvState) -> None:
        self.sim_data.execute()
        state.reward.fill_(1.0)
        state.terminated.fill_(False)

    def compute_observation(self, state: ArrayEnvState) -> None:
        inputs = self.sim_data
        state.obs.policy.copy_(
            torch.from_numpy(np.concatenate([inputs["dof_pos"], inputs["dof_vel"], inputs["actuator_ctrls"]], axis=-1))
        )

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        rows = len(env_ids)
        dof_pos = np.full((rows, self.num_dof_pos), 2.0, dtype=np.float32)
        dof_vel = np.full((rows, self.num_dof_vel), 1.0, dtype=np.float32)
        self._reset_program.buffer("state_position")[env_ids] = dof_pos
        self._reset_program.buffer("state_velocity")[env_ids] = dof_vel
        self._reset_program.execute(env_ids)
        self.sim_data.execute(env_ids)


def _make_env(num_envs: int = 3) -> _FakeDirectEnv:
    return _FakeDirectEnv(_FakeDirectCfg(), num_envs, backend="fake-direct")


def test_direct_partial_reset_restarts_only_selected_episode_clocks() -> None:
    lengths: list[list[int]] = []

    class ClockEnv(_FakeDirectEnv):
        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            lengths.append(self.state.episode_steps[env_ids].tolist())
            super()._reset_idx(env_ids)

    cfg = _FakeDirectCfg(ctrl_dt=0.01, max_episode_seconds=0.02)
    env = ClockEnv(cfg, 2, backend="fake-direct")
    actions = torch.zeros(2, 2)
    obs = env.step(actions).obs.policy.clone()

    state = env.reset(torch.tensor([1]))
    assert state.episode_steps.tolist() == [1, 0]
    assert env.common_steps.item() == 1
    torch.testing.assert_close(state.obs.policy[0], obs[0])
    torch.testing.assert_close(state.obs.policy[1, :2], torch.full((2,), 2.0))

    state = env.step(actions)
    assert state.truncated.tolist() == [True, False]
    assert state.episode_steps.tolist() == [0, 1]
    assert env.reset().episode_steps.tolist() == [0, 0]
    assert env.common_steps.item() == 2
    assert lengths == [[0, 0], [1], [2], [0, 1]]


@pytest.mark.parametrize("seconds", [None, 0.0, 0.02])
def test_direct_truncation_capability_matches_step_limit(seconds: float | None) -> None:
    cfg = _FakeDirectCfg(ctrl_dt=0.01, max_episode_seconds=seconds)
    env = _FakeDirectEnv(cfg, 2, backend="fake-direct")
    assert env.has_truncation is (seconds == 0.02)
    env.reset()
    env.state.episode_steps[0] = 1
    state = env.step(torch.zeros(2, 2))
    assert state.truncated.tolist() == [env.has_truncation, False]
    assert state.episode_steps.tolist() == [0 if env.has_truncation else 2, 1]


@configclass
class _ActuatedSceneObjsCfg(SceneObjsCfg):
    prop: BodyCfg | None = None


@pytest.mark.parametrize(
    "actuator",
    [RefActuatorCfg(delay_max_lag=1), MotorActuatorCfg(joint_name="hinge", delay_max_lag=1)],
)
def test_direct_env_rejects_actuator_delay_before_backend_creation(
    actuator: ActuatorCfg, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_FakeBackend, "last", None)
    cfg = _FakeDirectCfg(
        scene=SceneCfg(
            objs=_ActuatedSceneObjsCfg(
                prop=BodyCfg(model=MjcfFileCfg(file="unused.xml"), base_link_name="base", actuators={"all": actuator})
            )
        )
    )

    with pytest.raises(ValueError, match="ManagerEnv only"):
        _FakeDirectEnv(cfg, 1, backend="fake-direct")

    assert _FakeBackend.last is None


def test_direct_env_accepts_zero_actuator_delay() -> None:
    cfg = _FakeDirectCfg(
        scene=SceneCfg(
            objs=_ActuatedSceneObjsCfg(
                prop=BodyCfg(
                    model=MjcfFileCfg(file="unused.xml"), base_link_name="base", actuators={"all": RefActuatorCfg()}
                )
            )
        )
    )
    env = _FakeDirectEnv(cfg, 1, backend="fake-direct")
    assert env.sim is _FakeBackend.last


def test_direct_env_spec_describes_one_policy_frame() -> None:
    env = _make_env()
    env.reset()
    spec = env.observation_spec
    state = env.state
    assert spec.policy.history_length == 1
    assert state.obs.policy.shape[1:] == spec.policy.space.shape
    assert spec.policy.frame_space is spec.policy.space
    assert spec.value is None
    assert spec.value_or_policy is spec.policy


def test_direct_env_step_writes_ctrl_and_reads_inputs() -> None:
    env = _make_env()
    runtime = _FakeBackend.last

    state = env.step(torch.full((3, 2), 0.5, dtype=torch.float32))

    assert runtime.step_calls == [env.cfg.sim_substeps]
    assert runtime.ctrl_writes == 1
    np.testing.assert_allclose(runtime.actuator_ctrls, 0.5)
    # Publication uses the simulator snapshot refreshed after physics.
    np.testing.assert_allclose(state.obs.policy[:, 0:2], 2.0 + env.cfg.sim_substeps)
    np.testing.assert_allclose(state.obs.policy[:, 2:4], 1.0)
    np.testing.assert_allclose(state.obs.policy[:, 4:6], 0.5)


def test_direct_observations_survive_the_next_step() -> None:
    """Borrowed CPU observations remain valid through transition recording."""

    env = _make_env(num_envs=2)
    previous = env.reset().obs.policy.to("cpu")
    for _ in range(3):
        snapshot = previous.clone()
        current = env.step(torch.full((2, 2), 0.5)).obs.policy.to("cpu")
        torch.testing.assert_close(previous, snapshot)
        assert not torch.equal(previous, current)
        previous = current


def test_direct_env_compiles_empty_read_program() -> None:
    class EmptyReadEnv(_FakeDirectEnv):
        def __init__(self, cfg, num_envs, backend: str | None = None):
            DirectEnv.__init__(self, cfg, num_envs, backend=backend)
            self.sim_data = self.sim.compile_reads({})

    env = EmptyReadEnv(_FakeDirectCfg(), num_envs=2, backend="fake-direct")

    assert env.sim_data.keys == ()
    assert env.sim_data.arena_bytes == 0
    env.sim_data.execute()


def test_direct_env_partial_reset_passes_canonical_rows() -> None:
    env = _make_env()
    runtime = _FakeBackend.last

    env.reset()
    runtime.reset_calls.clear()
    env._terminated[:] = torch.tensor([False, True, False])
    env._reset_done_envs()

    assert len(runtime.reset_calls) == 1
    env_ids, dof_pos = runtime.reset_calls[0]
    np.testing.assert_array_equal(env_ids, [1])
    np.testing.assert_allclose(dof_pos, [[2.0, 2.0]])
    # reset 后部分 read 已刷新 sim inputs
    np.testing.assert_allclose(env.sim_data["dof_pos"][1], [2.0, 2.0])
    # reset 清 ctrl
    np.testing.assert_allclose(runtime.actuator_ctrls[1], 0.0)


def test_direct_env_renderer_delegates_to_backend() -> None:
    env = _make_env()
    with pytest.raises(NotImplementedError, match="does not provide rendering"):
        env.create_renderer(None)


def test_direct_frontend_does_not_import_motrixsim() -> None:
    code = "import sys\nimport motrix_env_core.direct.env\nsys.exit(0 if 'motrixsim' not in sys.modules else 1)\n"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_direct_env_clears_metrics_between_steps() -> None:
    """Per-step metrics semantics: no write, no stale leak.

    The pipeline clears the owner metrics dict before each step, so a task
    that skips (or partially performs) its metrics write publishes an empty
    view instead of the previous step's values, and content writes start
    from a clean dict without a manual clear.
    """

    class _MetricEnv(_FakeDirectEnv):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self.transitions = 0

        def compute_transition(self, state: ArrayEnvState) -> None:
            super().compute_transition(state)
            self.transitions += 1
            if self.transitions == 1:
                state.metrics.update({"first": torch.ones(self.num_envs)})
                state.reward_terms.update({"first": torch.ones(self.num_envs)})
            elif self.transitions == 2:
                state.metrics["second"] = torch.zeros(self.num_envs)
                state.reward_terms["second"] = torch.zeros(self.num_envs)

    env = _MetricEnv(_FakeDirectCfg(), 3, backend="fake-direct")
    actions = torch.zeros(3, env.action_space.shape[0])
    first = env.step(actions)
    assert set(first.metrics) == {"first"}
    assert set(first.reward_terms) == {"first"}
    second = env.step(actions)
    assert set(second.metrics) == {"second"}
    assert set(second.reward_terms) == {"second"}
    third = env.step(actions)
    assert third.metrics == {}
    assert third.reward_terms == {}


def test_direct_failure_clears_rewards_without_mutating_borrowed_terms() -> None:
    borrowed = torch.tensor([1.0, float("nan"), 3.0])

    class FailedRowEnv(_FakeDirectEnv):
        def physics_step(self) -> None:
            super().physics_step()
            self.engine_error_codes[1] = 2

        def compute_transition(self, state: ArrayEnvState) -> None:
            super().compute_transition(state)
            state.reward.copy_(borrowed)
            state.reward_terms.update({"score": borrowed, "column": borrowed[:, None]})
            state.terminated[2] = True

    env = FailedRowEnv(_FakeDirectCfg(), 3, backend="fake-direct")
    state = env.step(torch.zeros(3, 2))
    expected = torch.tensor([1.0, 0.0, 3.0])
    torch.testing.assert_close(state.reward, expected)
    torch.testing.assert_close(state.reward_terms["score"], expected)
    torch.testing.assert_close(state.reward_terms["column"], expected[:, None])
    assert torch.isnan(borrowed[1])


def test_direct_initialize_clears_previous_transition_diagnostics() -> None:
    class MetricEnv(_FakeDirectEnv):
        def compute_transition(self, state: ArrayEnvState) -> None:
            super().compute_transition(state)
            state.metrics["progress"] = torch.ones(self.num_envs)
            state.reward_terms["source"] = torch.ones(self.num_envs)

    env = MetricEnv(_FakeDirectCfg(), 2, backend="fake-direct")
    first = env.reset()
    assert first.metrics == {}
    assert first.reward_terms == {}
    stepped = env.step(torch.zeros(2, env.action_space.shape[0]))
    assert stepped.metrics
    assert stepped.reward_terms

    restarted = env.reset()
    assert restarted.metrics == {}
    assert restarted.reward_terms == {}
    torch.testing.assert_close(restarted.reward, torch.zeros(2))


def test_direct_env_uses_configured_backend_with_explicit_override() -> None:
    assert isinstance(_FakeDirectEnv(_FakeDirectCfg(backend="fake-direct"), 2).sim, _FakeBackend)
    cfg = _FakeDirectCfg(backend="not-registered")
    assert isinstance(_FakeDirectEnv(cfg, 2, backend="fake-direct").sim, _FakeBackend)


def test_direct_env_restores_common_steps_before_first_reset() -> None:
    reset_seen: list[int] = []

    class ProgressDirectEnv(_FakeDirectEnv):
        def _reset_idx(self, env_ids: torch.Tensor) -> None:
            reset_seen.append(int(self.common_steps.item()))
            super()._reset_idx(env_ids)

        def compute_observation(self, state: ArrayEnvState) -> None:
            super().compute_observation(state)
            state.obs.policy[:, 0] = self.common_steps.float()

    env = ProgressDirectEnv(_FakeDirectCfg(), 3, backend="fake-direct")
    clock = env.common_steps
    env.set_common_steps(100_000)
    assert env.common_steps is clock

    initial = env.reset()
    assert reset_seen == [100_000]
    assert initial.episode_steps.tolist() == [0, 0, 0]
    assert initial.obs.policy[:, 0].tolist() == [100_000.0] * 3

    stepped = env.step(torch.zeros(3, 2))
    assert clock.item() == 100_001
    assert stepped.episode_steps.tolist() == [1, 1, 1]
    assert stepped.obs.policy[:, 0].tolist() == [100_001.0] * 3

    env.reset(torch.tensor([1]))
    assert clock.item() == 100_001
    assert env.state.episode_steps.tolist() == [1, 0, 1]
