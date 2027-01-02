# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Selected actuator facts are compiled independently and borrowed by declaration."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.rl.manager.resolver import RLManagerTermResolver
from motrix_env_core.rl.manager.rewards import RewardTerm
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import (
    ActuatorControlRangeQuery,
    ActuatorDampingQuery,
    ActuatorForceRangeQuery,
    ActuatorJointPositionQuery,
    ActuatorKpQuery,
    ActuatorType,
    ActuatorTypeQuery,
    SimModel,
    SimModelCompiler,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector

ActuatorFieldQuery = (
    ActuatorKpQuery | ActuatorDampingQuery | ActuatorControlRangeQuery | ActuatorForceRangeQuery | ActuatorTypeQuery
)


@pytest.fixture
def actuator_model() -> SimModel:
    return SimModel(
        entity_map=SceneEntityMap(
            entities={
                "robot": EntityNames(actuators={"right": "robot/right_v1", "left": "robot/left_v1"}),
                "tool": EntityNames(actuators={"motor": "scene_motor"}),
            },
            actuator_names=("scene_motor", "robot/right_v1", "robot/left_v1"),
            actuator_joint_targets={
                "scene_motor": "scene_joint",
                "robot/right_v1": "robot/hip_v1",
                "robot/left_v1": "robot/knee_v1",
            },
        ),
        query_values={},
    )


@pytest.mark.parametrize(
    "query_type,hook,value",
    [
        (ActuatorKpQuery, "compile_actuator_kp", torch.tensor([30.0, 20.0])),
        (ActuatorDampingQuery, "compile_actuator_damping", torch.tensor([3.0, 2.0])),
        (
            ActuatorControlRangeQuery,
            "compile_actuator_control_range",
            torch.tensor([[-torch.inf, torch.inf], [-2.0, 3.0]]),
        ),
        (ActuatorForceRangeQuery, "compile_actuator_force_range", torch.tensor([[-7.0, 9.0], [-torch.inf, torch.inf]])),
        (ActuatorTypeQuery, "compile_actuator_types", (ActuatorType.ADHESION, ActuatorType.POSITION)),
    ],
)
def test_selected_fields_compile_order_and_borrow_original_declaration(
    actuator_model: SimModel,
    query_type: type[ActuatorFieldQuery],
    hook: str,
    value: torch.Tensor | tuple[ActuatorType, ...],
) -> None:
    selection = ActuatorSelector(names=("left", "right"))
    query = query_type(selection)
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = actuator_model.entity_map
    query.compile_with(compiler)
    getattr(compiler, hook).assert_called_once_with(("robot/left_v1", "robot/right_v1"))
    model = replace(actuator_model, query_values={query: value})
    assert query_type(selection).resolve(model, context="nominal") is value
    if isinstance(value, torch.Tensor):

        def dispatch(ctx: ManagerContext, nominal: torch.Tensor) -> torch.Tensor:
            return nominal

        call = RLManagerTermResolver(sim_model_params={query: value}).resolve_reward(
            "nominal", RewardTerm(dispatch, query)
        )
        assert call.args[0].value is value
    with pytest.raises(KeyError, match="missing.*not declared"):
        query.resolve(actuator_model, context="missing")


@pytest.mark.parametrize(
    "query_type,hook",
    [
        (ActuatorKpQuery, "compile_actuator_kp"),
        (ActuatorDampingQuery, "compile_actuator_damping"),
        (ActuatorControlRangeQuery, "compile_actuator_control_range"),
        (ActuatorForceRangeQuery, "compile_actuator_force_range"),
        (ActuatorTypeQuery, "compile_actuator_types"),
    ],
)
def test_field_queries_default_to_robot_and_require_explicit_whole_scene(
    actuator_model: SimModel, query_type: type[ActuatorFieldQuery], hook: str
) -> None:
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = actuator_model.entity_map
    query_type().compile_with(compiler)
    getattr(compiler, hook).assert_called_once_with(("robot/right_v1", "robot/left_v1"))
    compiler.reset_mock()
    query_type(ActuatorSelector(entity=None)).compile_with(compiler)
    getattr(compiler, hook).assert_called_once_with(actuator_model.entity_map.actuator_names)
    with pytest.raises(ValueError, match="Model query.*unknown name"):
        query_type(ActuatorSelector(names=("robot/left_v1",))).compile_with(compiler)


def test_actuator_joint_position_compiles_selected_targets_and_borrows_fact(actuator_model: SimModel) -> None:
    selection = ActuatorSelector(names=("left", "right"))
    query = ActuatorJointPositionQuery(selection, key_pose="stand")
    compiler = Mock(spec=SimModelCompiler)
    compiler.entity_map = actuator_model.entity_map
    values = torch.tensor([0.2, 0.1])
    compiler.compile_actuator_joint_position.return_value = values
    assert query.compile_with(compiler) is values
    compiler.compile_actuator_joint_position.assert_called_once_with(("robot/left_v1", "robot/right_v1"), "stand")
    model = replace(actuator_model, query_values={query: values})
    assert ActuatorJointPositionQuery(selection, key_pose="stand").resolve(model, context="reference") is values
