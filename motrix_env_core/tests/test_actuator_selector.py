# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Actuator declarations compile local names to exact control targets."""

from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest

from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import SimModel
from motrix_env_core.sim.read import ActuatorCtrlQuery, SimDataQueryCompiler
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.write import ActuatorDampingWrite, ActuatorKpWrite, CtrlTargetsWrite, SimWriteCompiler


@pytest.fixture
def model() -> SimModel:
    return SimModel(
        entity_map=SceneEntityMap(
            entities={
                "robot": EntityNames(
                    actuators={"hip": "robot/hip:drive", "knee": "robot/knee:drive", "ankle": "robot/ankle:drive"}
                ),
                "empty": EntityNames(actuators={}),
            },
            actuator_names=("outside/drive", "robot/hip:drive", "robot/knee:drive", "robot/ankle:drive"),
        ),
        query_values={},
    )


@pytest.mark.parametrize(
    "selection,expected",
    [
        (ActuatorSelector(), ("robot/hip:drive", "robot/knee:drive", "robot/ankle:drive")),
        (ActuatorSelector(names=("ankle", "hip")), ("robot/ankle:drive", "robot/hip:drive")),
        (
            ActuatorSelector(patterns=("ankle", "hip|knee")),
            ("robot/hip:drive", "robot/knee:drive", "robot/ankle:drive"),
        ),
        (
            ActuatorSelector(patterns=("ankle", "hip|knee"), preserve_order=True),
            ("robot/ankle:drive", "robot/hip:drive", "robot/knee:drive"),
        ),
    ],
)
def test_selector_orders_local_keys_and_preserves_declaration(
    model: SimModel, selection: ActuatorSelector, expected: tuple[str, ...]
) -> None:
    original_hash = hash(selection)
    assert selection.resolve(model.entity_map, context="action.drive") == expected
    assert selection.resolve(model.entity_map, context="again") == expected
    assert hash(selection) == original_hash
    with pytest.raises(FrozenInstanceError):
        selection.entity = "other"


@pytest.mark.parametrize(
    "selection,message",
    [
        (ActuatorSelector(entity="missing"), "unknown entity"),
        (ActuatorSelector(entity="empty"), "no selectable names"),
        (ActuatorSelector(names=()), "names must not be empty"),
        (ActuatorSelector(patterns=()), "patterns must not be empty"),
        (ActuatorSelector(names=("hip",), patterns=("hip",)), "mutually exclusive"),
        (ActuatorSelector(names=("hip", "hip")), "duplicate name"),
        (ActuatorSelector(names=("robot/hip:drive",)), "unknown name"),
        (ActuatorSelector(patterns=("missing",)), "matches no names"),
        (ActuatorSelector(patterns=("[",)), "invalid regex"),
        (ActuatorSelector(patterns=("hip", ".*")), "overlaps"),
    ],
)
def test_selector_rejects_invalid_targets_with_context(
    model: SimModel, selection: ActuatorSelector, message: str
) -> None:
    with pytest.raises(ValueError, match=f"action.drive.*{message}"):
        selection.resolve(model.entity_map, context="action.drive")


def test_ctrl_declarations_compile_immutably_in_exact_order(model: SimModel) -> None:
    selection = ActuatorSelector(names=("ankle", "hip"))
    query = selection.ctrl
    write = selection.write.ctrl
    assert query == ActuatorCtrlQuery(selection=selection)
    assert write == CtrlTargetsWrite(selection=selection)
    original_hashes = hash(query), hash(write)
    exact = ("robot/ankle:drive", "robot/hip:drive")
    reads = Mock(spec=SimDataQueryCompiler)
    writes = Mock(spec=SimWriteCompiler)
    reads.entity_map = writes.entity_map = model.entity_map
    query.compile_with(reads, key="ctrl")
    write.compile_with(writes, "ctrl")
    reads.compile_actuator_ctrl.assert_called_once_with("ctrl", exact)
    writes.compile_ctrl_targets.assert_called_once_with("ctrl", exact)
    assert (hash(query), hash(write)) == original_hashes


@pytest.mark.parametrize("names", [None, ("robot/ankle:drive", "outside/drive")])
def test_ctrl_exact_and_all_scene_modes_stay_concrete(model: SimModel, names: tuple[str, ...] | None) -> None:
    selection = ActuatorSelector(entity=None, names=names)
    write = CtrlTargetsWrite(selection=selection)
    writes = Mock(spec=SimWriteCompiler)
    writes.entity_map = model.entity_map
    write.compile_with(writes, "ctrl")
    expected = model.entity_map.actuator_names if names is None else names
    writes.compile_ctrl_targets.assert_called_once_with("ctrl", expected)


def test_ctrl_all_scene_selection_allows_zero_actuators() -> None:
    writes = Mock(spec=SimWriteCompiler)
    writes.entity_map = SceneEntityMap()
    CtrlTargetsWrite(selection=ActuatorSelector(entity=None)).compile_with(writes, "ctrl")
    writes.compile_ctrl_targets.assert_called_once_with("ctrl", ())


def test_ctrl_compilation_validates_targets_before_dispatch(model: SimModel) -> None:
    reads = Mock(spec=SimDataQueryCompiler)
    writes = Mock(spec=SimWriteCompiler)
    reads.entity_map = writes.entity_map = model.entity_map
    selection = ActuatorSelector(names=("missing",))
    with pytest.raises(ValueError, match="ctrl.*unknown name"):
        selection.ctrl.compile_with(reads, key="ctrl")
    with pytest.raises(ValueError, match="ctrl.*unknown name"):
        selection.write.ctrl.compile_with(writes, "ctrl")
    reads.compile_actuator_ctrl.assert_not_called()
    writes.compile_ctrl_targets.assert_not_called()


@pytest.mark.parametrize(
    "kind,hook",
    [(ActuatorKpWrite, "compile_actuator_kp"), (ActuatorDampingWrite, "compile_actuator_damping")],
)
def test_actuator_parameter_writes_compile_exact_selection_and_scene(
    model: SimModel, kind: type[ActuatorKpWrite | ActuatorDampingWrite], hook: str
) -> None:
    selection = ActuatorSelector(names=("ankle", "hip"))
    for write, expected in [
        (kind(selection=selection), ("robot/ankle:drive", "robot/hip:drive")),
        (kind(selection=ActuatorSelector(entity=None)), model.entity_map.actuator_names),
        (
            kind(selection=ActuatorSelector(entity=None, names=("robot/ankle:drive", "outside/drive"))),
            ("robot/ankle:drive", "outside/drive"),
        ),
    ]:
        original_hash = hash(write)
        compiler = Mock(spec=SimWriteCompiler)
        compiler.entity_map = model.entity_map
        write.compile_with(compiler, "parameter")
        getattr(compiler, hook).assert_called_once_with("parameter", expected)
        assert hash(write) == original_hash


@pytest.mark.parametrize("kind", [ActuatorKpWrite, ActuatorDampingWrite])
def test_actuator_parameter_writes_validate_before_dispatch(model: SimModel, kind: type) -> None:
    compiler = Mock(spec=SimWriteCompiler)
    compiler.entity_map = model.entity_map
    with pytest.raises(ValueError, match="parameter.*names must not be empty"):
        kind(selection=ActuatorSelector(entity=None, names=())).compile_with(compiler, "parameter")
    compiler.compile_actuator_kp.assert_not_called()
    compiler.compile_actuator_damping.assert_not_called()
