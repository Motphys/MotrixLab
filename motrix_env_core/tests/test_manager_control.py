# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Manager control routing contracts with native I/O represented by tensor programs."""

from collections.abc import Mapping
from unittest.mock import Mock

import pytest
import torch

from motrix_env_core.config.scene.actuator import ActuatorCfg, RefActuatorCfg
from motrix_env_core.config.scene.base import ModelFileCfg, RobotCfg, SceneCfg, SceneObjsCfg
from motrix_env_core.manager.control import ActuatorControlManager
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.read import ActuatorCtrlQuery, ReadProgram, SimDataQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, SimWrite, WriteProgram


class NativeState:
    def __init__(self) -> None:
        self.controls = torch.tensor([[0.0, 7.0, 9.0], [0.0, 7.0, 9.0], [0.0, 7.0, 9.0]])
        self.position = torch.zeros(3, 1)
        self.entity_map = SceneEntityMap(
            entities={"robot": EntityNames(actuators={"a": "engine/a", "b": "engine/b", "c": "engine/c"})},
            actuator_names=("engine/a", "engine/b", "engine/c"),
        )
        self.backend = Mock(spec=SimBackend)
        self.backend.entity_map = self.entity_map
        self.backend.compile_writes.side_effect = self.compile_writes
        self.backend.compile_reads.side_effect = self.compile_reads
        self.reads = 0
        self.submissions = 0
        self.executions = 0

    def compile_writes(
        self,
        writes: Mapping[str, SimWrite],
        *,
        reset: bool = False,
        reset_overrides: bool = True,
        forward_kinematics: bool = True,
    ) -> WriteProgram:
        return NativeWrites(self, writes, reset)

    def compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        return NativeReads(self, queries)


class NativeWrites(WriteProgram):
    def __init__(self, state: NativeState, writes: Mapping[str, SimWrite], reset: bool) -> None:
        self.state = state
        self.writes = writes
        self.reset = reset
        self.indices = {}
        self.buffers = {}
        for name, write in writes.items():
            if isinstance(write, CtrlTargetsWrite):
                targets = write.selection.resolve(state.entity_map)
                self.indices[name] = [state.entity_map.actuator_names.index(target) for target in targets]
                self.buffers[name] = torch.zeros(3, len(targets))
            else:
                self.buffers[name] = torch.zeros(3, 1)

    def buffer(self, name: str) -> torch.Tensor:
        return self.buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        self.state.executions += 1
        rows = torch.arange(3) if env_ids is None else env_ids
        if self.reset:
            self.state.controls[rows] = torch.tensor([0.0, 7.0, 9.0])
        for name, values in self.buffers.items():
            if name in self.indices:
                self.state.controls[rows[:, None], self.indices[name]] = values[rows]
                self.state.submissions += 1
            else:
                self.state.position[rows] = values[rows]


class NativeReads(ReadProgram):
    def __init__(self, state: NativeState, queries: Mapping[str, SimDataQuery]) -> None:
        self.state = state
        self.queries = queries
        self.values = {name: torch.zeros_like(state.controls) for name in queries}

    @property
    def arena_bytes(self) -> int:
        return sum(value.numel() * value.element_size() for value in self.values.values())

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(self.queries)

    def query(self, key: str) -> SimDataQuery:
        return self.queries[key]

    def view(self, key: str) -> torch.Tensor:
        return self.values[key]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        rows = torch.arange(3) if env_ids is None else env_ids
        for value in self.values.values():
            value[rows] = self.state.controls[rows]
        self.state.reads += 1


def selector(*names: str) -> ActuatorSelector:
    return ActuatorSelector(names=names)


def scene(actuators: dict[str, ActuatorCfg]) -> SceneCfg:
    return SceneCfg(
        objs=SceneObjsCfg(
            robot=RobotCfg(model=ModelFileCfg(file="unused.xml"), base_link_name="root", actuators=actuators)
        )
    )


def manager(state: NativeState, *, compile: bool = False) -> ActuatorControlManager:
    control = ActuatorControlManager(
        state.backend,
        scene({"motor": RefActuatorCfg(names=("a",), delay_min_lag=2, delay_max_lag=2)}),
        3,
        compile=compile,
    )
    control.reset()
    return control


@pytest.mark.parametrize("minimum,maximum", [(-1, 0), (2, 1), (0, -1)])
def test_delay_bounds_reject_invalid_ranges(minimum: int, maximum: int) -> None:
    with pytest.raises(ValueError, match="0 <= delay_min_lag <= delay_max_lag"):
        RefActuatorCfg(names=("a",), delay_min_lag=minimum, delay_max_lag=maximum).validate()


@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_delay_bounds_require_integers(value: int) -> None:
    with pytest.raises(TypeError, match="integers"):
        RefActuatorCfg(names=("a",), delay_max_lag=value).validate()


def test_mutated_config_is_validated_at_manager_construction() -> None:
    state = NativeState()
    cfg = RefActuatorCfg(names=("a",))
    cfg.delay_min_lag = -1
    with pytest.raises(ValueError, match="0 <= delay_min_lag"):
        ActuatorControlManager(state.backend, scene({"motor": cfg}), 3)


def test_empty_scene_delay_selection_rejected() -> None:
    state = NativeState()
    state.backend.entity_map = SceneEntityMap(entities={"robot": EntityNames()})
    with pytest.raises(ValueError, match="no selectable names"):
        ActuatorControlManager(state.backend, scene({"motor": RefActuatorCfg(delay_max_lag=1)}), 3)


def test_group_overlap_rejected_even_for_zero_lag_group() -> None:
    state = NativeState()
    with pytest.raises(ValueError, match="overlaps"):
        ActuatorControlManager(
            state.backend,
            scene({"first": RefActuatorCfg(names=("a",)), "second": RefActuatorCfg(names=("a",))}),
            3,
        )


def test_zero_lag_is_native_program_and_buffer_without_extra_io() -> None:
    state = NativeState()
    control = ActuatorControlManager(state.backend, scene({"motor": RefActuatorCfg(names=("a",))}), 3)
    program = control.bind_prephysics_writes({"target": selector("a").write.ctrl}, forward_kinematics=False)
    assert isinstance(program, NativeWrites)
    program.buffer("target").fill_(4)
    program.execute()
    control.advance()
    control.reset()
    torch.testing.assert_close(state.controls[:, 0], torch.full((3,), 4.0))
    state.backend.compile_reads.assert_not_called()
    assert state.backend.compile_writes.call_count == 1
    assert state.submissions == 1


@pytest.mark.parametrize("patterns", [None, ("a|b",)])
def test_imported_groups_exclude_new_keys_and_use_canonical_columns(patterns: tuple[str, ...] | None) -> None:
    state = NativeState()
    state.backend.entity_map = SceneEntityMap(
        entities={"robot": EntityNames(actuators={"c": "engine/c", "b": "engine/b", "a": "engine/a"})},
        actuator_names=state.entity_map.actuator_names,
    )
    control = ActuatorControlManager(
        state.backend,
        scene(
            {
                "imported": RefActuatorCfg(patterns=patterns, delay_min_lag=1, delay_max_lag=1),
                "c": ActuatorCfg(),
            }
        ),
        3,
        compile=False,
    )
    control.reset()
    program = control.bind_prephysics_writes({"targets": selector("c", "a", "b").write.ctrl})
    program.buffer("targets").copy_(torch.tensor([[30.0, 10.0, 20.0]] * 3))
    program.execute()
    torch.testing.assert_close(state.controls, torch.tensor([[0.0, 7.0, 9.0]] * 3))
    control.advance()
    torch.testing.assert_close(state.controls, torch.tensor([[0.0, 7.0, 30.0]] * 3))
    control.advance()
    torch.testing.assert_close(state.controls, torch.tensor([[10.0, 20.0, 30.0]] * 3))


def test_ref_cannot_select_new_actuator_as_imported() -> None:
    state = NativeState()
    with pytest.raises(ValueError, match="unknown name 'c'"):
        ActuatorControlManager(state.backend, scene({"imported": RefActuatorCfg(names=("c",)), "c": ActuatorCfg()}), 3)


def test_new_actuator_key_must_exist_in_entity_mapping() -> None:
    state = NativeState()
    with pytest.raises(ValueError, match="unknown actuator names"):
        ActuatorControlManager(state.backend, scene({"missing": ActuatorCfg()}), 3)


def test_delay_target_must_exist_in_canonical_actuator_columns() -> None:
    state = NativeState()
    state.backend.entity_map = SceneEntityMap(
        entities={"robot": EntityNames(actuators={"a": "missing"})},
        actuator_names=state.entity_map.actuator_names,
    )
    with pytest.raises(ValueError, match="unknown canonical actuator names"):
        ActuatorControlManager(state.backend, scene({"imported": RefActuatorCfg()}), 3)


def test_scene_without_actuator_declarations_keeps_native_io() -> None:
    state = NativeState()
    control = ActuatorControlManager(state.backend, SceneCfg(), 3)
    program = control.bind_prephysics_writes({"target": selector("a").write.ctrl})
    assert isinstance(program, NativeWrites)
    program.buffer("target").fill_(4)
    program.execute()
    control.advance()
    control.reset()
    torch.testing.assert_close(state.controls[:, 0], torch.full((3,), 4.0))
    state.backend.compile_reads.assert_not_called()


def test_requests_are_program_buffers_and_queries_observe_applied_controls() -> None:
    state = NativeState()
    control = manager(state)
    program = control.bind_prephysics_writes({"target": selector("a").write.ctrl})
    requested = program.buffer("target")
    requested.fill_(4)
    program.execute()
    query = state.backend.compile_reads({"observed": ActuatorCtrlQuery(selection=ActuatorSelector(entity=None))})
    query.execute()
    torch.testing.assert_close(query.view("observed")[:, 0], torch.zeros(3))
    for _ in range(2):
        control.advance()
        torch.testing.assert_close(state.controls[:, 0], torch.zeros(3))
    control.advance()
    query.execute()
    torch.testing.assert_close(query.view("observed")[:, 0], torch.full((3,), 4.0))
    torch.testing.assert_close(requested, torch.full((3, 1), 4.0))


def test_partial_staging_preserves_other_rows_and_unselected_controls() -> None:
    state = NativeState()
    control = manager(state)
    program = control.bind_prephysics_writes({"a": selector("a").write.ctrl, "bc": selector("c", "b").write.ctrl})
    program.buffer("a").copy_(torch.tensor([[1.0], [2.0], [3.0]]))
    program.buffer("bc").copy_(torch.tensor([[30.0, 20.0]] * 3))
    program.execute(torch.tensor([2, 0]))
    program.buffer("a").fill_(99)
    program.buffer("bc").fill_(99)
    for _ in range(3):
        control.advance()
    torch.testing.assert_close(state.controls, torch.tensor([[1.0, 20.0, 30.0], [0.0, 7.0, 9.0], [3.0, 20.0, 30.0]]))
    program.execute(torch.tensor([1]))
    for _ in range(3):
        control.advance()
    torch.testing.assert_close(state.controls, torch.tensor([[1.0, 20.0, 30.0], [99.0, 99.0, 99.0], [3.0, 20.0, 30.0]]))


def test_overlapping_control_writes_fail_within_one_program() -> None:
    state = NativeState()
    control = manager(state)
    with pytest.raises(ValueError, match="conflicting actuator targets"):
        control.bind_prephysics_writes(
            {"all": ActuatorSelector(entity=None).write.ctrl, "one": selector("a").write.ctrl}
        )


def test_reset_reads_actual_controls_after_native_reset_without_resubmission() -> None:
    # Native controls, not joint pose or a model-derived q*gear value, seed history.
    state = NativeState()
    control = manager(state)
    reset = state.backend.compile_writes(
        {"q": JointSelector(names=("joint",)).write.position, "target": selector("a").write.ctrl}, reset=True
    )
    reset.buffer("q").fill_(0.4)
    reset.buffer("target").fill_(0.8)
    before = state.executions
    rows = torch.tensor([2, 0])
    reset.execute(rows)
    control.reset(rows)
    assert state.executions == before + 1
    torch.testing.assert_close(state.position[:, 0], torch.tensor([0.4, 0.0, 0.4]))
    expected = torch.tensor([0.8, 0.0, 0.8])
    torch.testing.assert_close(state.controls[:, 0], expected)
    for _ in range(4):
        control.advance()
        torch.testing.assert_close(state.controls[:, 0], expected)


def test_partial_reset_does_not_erase_other_rows_pending_requests() -> None:
    state = NativeState()
    control = manager(state)
    writes = control.bind_prephysics_writes({"target": selector("a").write.ctrl})
    writes.buffer("target").fill_(5)
    writes.execute()
    control.advance()
    state.backend.compile_writes({}, reset=True).execute(torch.tensor([1]))
    control.reset(torch.tensor([1]))
    control.advance()
    control.advance()
    torch.testing.assert_close(state.controls[:, 0], torch.tensor([5.0, 0.0, 5.0]))


def test_manager_construction_does_not_consume_random_draws() -> None:
    state = NativeState()
    before = torch.random.get_rng_state()
    ActuatorControlManager(state.backend, scene({"motor": RefActuatorCfg(names=("a",), delay_max_lag=3)}), 3)
    torch.testing.assert_close(torch.random.get_rng_state(), before)


def test_only_reset_samples_lags_and_only_for_selected_rows() -> None:
    state = NativeState()
    control = ActuatorControlManager(
        state.backend,
        scene({"motor": RefActuatorCfg(names=("a",), delay_min_lag=1, delay_max_lag=3)}),
        3,
        compile=False,
    )
    program = control.bind_prephysics_writes({"target": selector("a").write.ctrl})
    with torch.random.fork_rng():
        torch.manual_seed(17)
        control.reset()
        before = torch.random.get_rng_state()
        torch.randint(1, 4, (2,))
        expected = torch.random.get_rng_state()
        torch.random.set_rng_state(before)
        control.reset(torch.tensor([2, 0]))
        torch.testing.assert_close(torch.random.get_rng_state(), expected)
        program.buffer("target").fill_(6)
        for _ in range(5):
            program.execute()
            control.advance()
        torch.testing.assert_close(torch.random.get_rng_state(), expected)
        torch.testing.assert_close(state.controls[:, 0], torch.full((3,), 6.0))


def test_compiled_route_and_control_clock_match_eager() -> None:
    state = NativeState()
    control = manager(state, compile=True)
    program = control.bind_prephysics_writes({"target": selector("a").write.ctrl})
    program.buffer("target").fill_(6)
    program.execute(torch.tensor([2, 0]))
    for _ in range(3):
        control.advance()
    torch.testing.assert_close(state.controls[:, 0], torch.tensor([6.0, 0.0, 6.0]))
    state.backend.compile_writes({}, reset=True).execute(torch.tensor([0]))
    control.reset(torch.tensor([0]))
    control.advance()
    torch.testing.assert_close(state.controls[:, 0], torch.tensor([0.0, 0.0, 6.0]))


@pytest.mark.parametrize("compile", [False, True])
def test_prephysics_fuses_noncontrols_and_final_applied_controls_once(compile: bool) -> None:
    state = NativeState()
    control = manager(state, compile=compile)
    step = control.bind_prephysics_writes(
        {
            "a": selector("a").write.ctrl,
            "bc": selector("b", "c").write.ctrl,
            "q": JointSelector(names=("joint",)).write.position,
        }
    )
    step.buffer("a").fill_(4)
    step.buffer("bc").copy_(torch.tensor([[20.0, 30.0]] * 3))
    step.buffer("q").fill_(0.4)
    interval = state.backend.compile_writes({"q": JointSelector(names=("joint",)).write.position})
    interval.buffer("q").fill_(0.9)
    interval.execute()
    before = state.executions
    step.execute()
    assert state.executions == before
    torch.testing.assert_close(state.position, torch.full((3, 1), 0.9))
    control.advance()
    assert state.executions == before + 1
    torch.testing.assert_close(state.position, torch.full((3, 1), 0.4))
    torch.testing.assert_close(state.controls, torch.tensor([[0.0, 20.0, 30.0]] * 3))
    for _ in range(2):
        step.execute()
        control.advance()
    assert state.executions == before + 3
    torch.testing.assert_close(state.controls[:, 0], torch.full((3,), 4.0))
    torch.testing.assert_close(step.buffer("a"), torch.full((3, 1), 4.0))
    # Reset uses a dedicated native plan, never replays step state writes.
    state.position.fill_(8)
    control.reset()
    torch.testing.assert_close(state.position, torch.full((3, 1), 8.0))


def test_prephysics_plan_can_only_be_bound_once() -> None:
    state = NativeState()
    control = manager(state)
    control.bind_prephysics_writes({})
    with pytest.raises(ValueError, match="only be bound once"):
        control.bind_prephysics_writes({})


def test_zero_lag_prephysics_remains_single_native_submission() -> None:
    state = NativeState()
    control = ActuatorControlManager(state.backend, SceneCfg(), 3)
    step = control.bind_prephysics_writes({"a": selector("a").write.ctrl})
    assert isinstance(step, NativeWrites)
    step.buffer("a").fill_(4)
    step.execute()
    control.advance()
    assert state.executions == 1
    torch.testing.assert_close(state.controls[:, 0], torch.full((3,), 4.0))
