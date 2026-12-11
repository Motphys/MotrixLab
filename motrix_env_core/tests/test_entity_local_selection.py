# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Local selection and engine tensor columns stay aligned under scene affixes."""

from unittest.mock import Mock

import pytest
import torch

from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.input import JointValuesBinding
from motrix_env_core.sim.model import InitialJointPositionQuery, JointPositionLimitsQuery, SimModel
from motrix_env_core.sim.read import JointPositionQuery, JointVelocityQuery, SimDataQueryCompiler
from motrix_env_core.sim.selection.geom import GeomSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.selection.link import LinkSelector


@pytest.fixture
def prefixed_model() -> SimModel:
    joints = {name: f"robot/{name}_v1" for name in ("left_knee", "right_hip", "left_hip")}
    links = {name: f"robot/{name}_v1" for name in ("root", "left", "right")}
    geoms = {name: f"robot/{name}_v1" for name in ("base", "left", "right")}

    return SimModel(
        entity_map=SceneEntityMap(entities={"robot": EntityNames(joints=joints, links=links, geoms=geoms)}),
        query_values={
            InitialJointPositionQuery(JointSelector(names=("left_hip", "left_knee"))): torch.tensor([1.5, 0.25]),
            JointPositionLimitsQuery(JointSelector(names=("left_hip", "left_knee"))): torch.tensor(
                [[-3.0, 3.0], [-1.0, 1.0]]
            ),
        },
    )


@pytest.mark.parametrize("selector", [JointSelector, LinkSelector, GeomSelector])
def test_local_explicit_and_regex_order(
    prefixed_model: SimModel, selector: type[JointSelector | LinkSelector | GeomSelector]
) -> None:
    first, second = ("left_hip", "left_knee") if selector is JointSelector else ("right", "left")
    engine = (f"robot/{first}_v1", f"robot/{second}_v1")
    assert selector(names=(first, second)).resolve(prefixed_model.entity_map) == engine
    assert selector(patterns=(first, second), preserve_order=True).resolve(prefixed_model.entity_map) == engine
    assert selector(patterns=(first, second)).resolve(prefixed_model.entity_map) == engine[::-1]
    with pytest.raises(ValueError, match="consumer.*unknown name"):
        selector(names=(engine[0],)).resolve(prefixed_model.entity_map, context="consumer")
    with pytest.raises(ValueError, match="consumer.*matches no names"):
        selector(patterns=(engine[0],)).resolve(prefixed_model.entity_map, context="consumer")


@pytest.mark.parametrize("query_type", [JointPositionQuery, JointVelocityQuery])
def test_selected_queries_compile_engine_targets_without_mutation(
    prefixed_model: SimModel, query_type: type[JointPositionQuery | JointVelocityQuery]
) -> None:
    selection = JointSelector(names=("left_hip", "left_knee"))
    query = query_type(selection=selection)
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = prefixed_model.entity_map
    query.compile_with(compiler, key="position")
    hook = "compile_joints_position" if query_type is JointPositionQuery else "compile_joints_velocity"
    getattr(compiler, hook).assert_called_once_with("position", ("robot/left_hip_v1", "robot/left_knee_v1"))


def test_defaults_limits_and_local_values_share_query_columns(prefixed_model: SimModel) -> None:
    selection = JointSelector(names=("left_hip", "left_knee"))
    compiler = Mock(spec=SimDataQueryCompiler)
    compiler.entity_map = prefixed_model.entity_map
    selection.position.compile_with(compiler, key="query")
    compiler.compile_joints_position.assert_called_once_with("query", ("robot/left_hip_v1", "robot/left_knee_v1"))
    defaults = InitialJointPositionQuery(selection).resolve(prefixed_model, context="defaults")
    bounds = JointPositionLimitsQuery(selection).resolve(prefixed_model, context="limits")
    values = JointValuesBinding(
        selection=selection, values={"left_knee": 20.0, "right_hip": 30.0, "left_hip": 10.0}
    ).resolve(prefixed_model, context="values")
    torch.testing.assert_close(defaults, torch.tensor([1.5, 0.25]))
    torch.testing.assert_close(bounds, torch.tensor([[-3.0, 3.0], [-1.0, 1.0]]))
    torch.testing.assert_close(values, torch.tensor([10.0, 20.0]))
    with pytest.raises(KeyError, match="values.*missing"):
        JointValuesBinding(selection=selection, values={"robot/left_hip_v1": 10.0, "robot/left_knee_v1": 20.0}).resolve(
            prefixed_model, context="values"
        )


@pytest.mark.parametrize("selector", [JointSelector, GeomSelector])
def test_exact_engine_selection_preserves_names_without_scene_discovery(
    selector: type[JointSelector | GeomSelector],
) -> None:
    targets = ("robot/right_v1", "robot/left_v1")
    exact = selector(entity=None, names=targets)
    assert exact.resolve(SceneEntityMap(), context="engine targets") == targets
    with pytest.raises(ValueError, match="engine targets.*explicit engine names"):
        selector(entity=None).resolve(SceneEntityMap(), context="engine targets")
    with pytest.raises(ValueError, match="engine targets.*explicit engine names"):
        selector(entity=None, patterns=(".*",)).resolve(SceneEntityMap(), context="engine targets")


def test_compiler_dispatch_accepts_explicit_engine_joint_targets() -> None:
    compiler = Mock(spec=SimDataQueryCompiler)
    JointPositionQuery(selection=JointSelector(entity=None, names=("robot/hip_v1",))).compile_with(
        compiler, key="position"
    )
    compiler.compile_joints_position.assert_called_once_with("position", ("robot/hip_v1",))
