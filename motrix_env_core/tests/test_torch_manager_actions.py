# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Action history and delayed targets on the live manager action term."""

from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import pytest
import torch
from test_manager_numerical import _context

from motrix_env_core.base import EnvCfg
from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import (
    ActionCfg,
    ActionManager,
    ActionTerm,
    collect_action_simbindings,
)
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.mdp.action import JointPositionActionCfg, JointPositionActionTerm
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import (
    ActuatorControlRangeQuery,
    ActuatorForceRangeQuery,
    ActuatorJointPositionQuery,
    ActuatorKpQuery,
    SimModel,
    SimModelDeclaration,
)
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.write import CtrlTargetsWrite


def _manager(
    cfgs: dict[str, ActionCfg],
    context: BuildContext,
) -> ActionManager:
    inputs = {name: collect_action_simbindings(cfg, context=f"action.{name}") for name, cfg in cfgs.items()}
    model = context.model
    assert model is not None
    sim_model_params = {
        name: {
            key: declaration.resolve(model, context=f"action.{name}.{key}")
            for key, declaration in declarations.items()
            if isinstance(declaration, SimModelDeclaration)
        }
        for name, declarations in inputs.items()
    }
    return ActionManager(cfgs, context, model.entity_map, sim_model_params)


def _process(manager: ActionManager, actions: torch.Tensor) -> torch.Tensor:
    term = manager.terms["position"]
    if "ctrl" not in term.sim:
        term.sim["ctrl"] = torch.empty_like(actions)
    original = actions.clone()
    manager.process_actions(_context(actions.shape[0]), actions)
    torch.testing.assert_close(actions, original)
    return term.sim["ctrl"]


@pytest.mark.parametrize("indices", [None, (1, 0), (1,)])
@pytest.mark.parametrize("effort_scaled", [False, True])
def test_joint_position_factory_aligns_model_inputs_to_actuator_order(
    indices: tuple[int, ...] | None, effort_scaled: bool
) -> None:
    context = BuildContext(
        cfg=EnvCfg(),
        model=SimModel(
            entity_map=SceneEntityMap(
                entities={
                    "robot": EntityNames(
                        joints={"a": "a", "b": "b"},
                        links={"base": "base"},
                        actuators={"b": "b_motor", "a": "a_motor"},
                    )
                },
                actuator_names=("b_motor", "a_motor"),
                actuator_joint_targets={"b_motor": "b", "a_motor": "a"},
            ),
            query_values={},
        ),
        actions={},
        commands={},
        num_envs=2,
        seed=17,
    )
    config = JointPositionActionCfg(action_scale=0.5, action_scales_by_effort_limit_over_p_gain=effort_scaled)
    if indices is not None:
        config.actuators = ActuatorSelector("robot", names=tuple(("b", "a")[i] for i in indices))
    order = torch.tensor(indices if indices is not None else (0, 1))
    context.model.query_values.update(
        {
            ActuatorJointPositionQuery(config.actuators): torch.tensor([-0.2, 0.1])[order],
            ActuatorControlRangeQuery(config.actuators): torch.tensor([[-3.0, 4.0], [-0.5, 0.75]])[order],
            ActuatorKpQuery(config.actuators): torch.tensor([4.0, 0.0])[order],
            ActuatorForceRangeQuery(config.actuators): torch.tensor([[-4.0, 8.0], [-2.0, 3.0]])[order],
        }
    )
    manager = _manager({"position": config}, context)
    term = manager.terms["position"]
    order = torch.tensor(indices if indices is not None else (0, 1))
    assert isinstance(term, JointPositionActionTerm)
    torch.testing.assert_close(term.action_offsets, torch.tensor([-0.2, 0.1])[order])
    torch.testing.assert_close(_process(manager, torch.zeros(2, order.numel())), term.action_offsets.expand(2, -1))
    assert config.simbinding["ctrl_range"] == ActuatorControlRangeQuery(selection=config.actuators)
    torch.testing.assert_close(term.ctrl_range, torch.tensor([[-3.0, 4.0], [-0.5, 0.75]])[order])
    expected_scales = torch.tensor([1.0, 0.0]) if effort_scaled else torch.tensor([0.5, 0.5])
    torch.testing.assert_close(term.action_scales, expected_scales[order])
    expected_bounds = torch.tensor([4.2, 0.0]) if effort_scaled else torch.tensor([8.4, 1.3])
    np.testing.assert_allclose(manager.space.high, expected_bounds[order].numpy())
    np.testing.assert_allclose(manager.space.low, -expected_bounds[order].numpy())
    assert config.simbinding["ctrl"] == CtrlTargetsWrite(selection=config.actuators)
    torch.testing.assert_close(
        _process(manager, torch.ones(2, order.numel())),
        (term.action_offsets + expected_scales[order]).expand(2, -1),
    )
    # Both raw signs exceed every selected policy bound. Saturation follows the
    # actuator range, not the wider/narrower joint limits.
    actions = torch.tensor([[100.0, 100.0], [-100.0, -100.0]])[:, order]
    expected_ctrl = (
        torch.tensor([[4.0, 0.1], [-3.0, 0.1]]) if effort_scaled else torch.tensor([[4.0, 0.75], [-3.0, -0.5]])
    )
    torch.testing.assert_close(_process(manager, actions), expected_ctrl[:, order])
    torch.testing.assert_close(term.current(), actions)


@pytest.mark.parametrize("use_default_offset", [True, False])
def test_position_action_subset_does_not_require_unselected_motor_metadata(use_default_offset: bool) -> None:

    model = SimModel(
        entity_map=SceneEntityMap(
            entities={"robot": EntityNames(joints={"joint": "joint"}, actuators={"selected": "servo"})},
            actuator_names=("motor", "servo"),
            actuator_joint_targets={"servo": "joint"},
        ),
        query_values={},
    )
    ctx = BuildContext(cfg=EnvCfg(), model=model, actions={}, commands={}, num_envs=2, seed=17)
    cfg = JointPositionActionCfg(action_scale=0.5, use_default_offset=use_default_offset, offset=-0.5)
    cfg.actuators = ActuatorSelector("robot", names=("selected",))
    model.query_values[ActuatorControlRangeQuery(cfg.actuators)] = torch.tensor([[-1.0, 2.0]])
    if use_default_offset:
        model.query_values[ActuatorJointPositionQuery(cfg.actuators)] = torch.tensor([0.25])
    manager = _manager({"position": cfg}, ctx)
    term = manager.terms["position"]
    assert isinstance(term, JointPositionActionTerm)
    torch.testing.assert_close(term.action_offsets, torch.tensor([0.25 if use_default_offset else -0.5]))
    assert cfg.simbinding["ctrl_range"] == ActuatorControlRangeQuery(selection=cfg.actuators)
    torch.testing.assert_close(term.ctrl_range, torch.tensor([[-1.0, 2.0]]))
    np.testing.assert_allclose(manager.space.high, [3.5 if use_default_offset else 5.0])
    torch.testing.assert_close(
        _process(manager, torch.ones(2, 1)), torch.full((2, 1), 0.75 if use_default_offset else 0.0)
    )
    torch.testing.assert_close(_process(manager, torch.tensor([[100.0], [-100.0]])), torch.tensor([[2.0], [-1.0]]))
    assert cfg.simbinding["ctrl"] == CtrlTargetsWrite(selection=cfg.actuators)


def test_explicit_position_offset_broadcasts_without_joint_pose_metadata() -> None:
    model = SimModel(
        entity_map=SceneEntityMap(
            entities={"robot": EntityNames(actuators={"left": "left", "right": "right"})},
            actuator_names=("left", "right"),
        ),
        query_values={ActuatorControlRangeQuery(): torch.tensor([[-2.0, 3.0], [-1.0, 2.0]])},
    )
    ctx = BuildContext(cfg=EnvCfg(), model=model, actions={}, commands={}, num_envs=2, seed=17)
    cfg = JointPositionActionCfg(use_default_offset=False, offset=0.5, action_scale=2.0)
    manager = _manager({"position": cfg}, ctx)
    term = manager.terms["position"]
    assert isinstance(term, JointPositionActionTerm)
    offsets = term.action_offsets
    space = manager.space
    # Configuration is captured at build time and finalized only once.
    cfg.offset = -3.0
    assert term.action_offsets is offsets
    assert manager.space is space
    torch.testing.assert_close(offsets, torch.tensor([0.5, 0.5]))
    assert offsets.device == term.ctrl_range.device
    torch.testing.assert_close(
        _process(manager, torch.tensor([[0.0, 0.25], [-0.25, 0.0]])), torch.tensor([[0.5, 1.0], [0.0, 0.5]])
    )
    np.testing.assert_allclose(manager.space.high, [1.25, 0.75])
    np.testing.assert_allclose(manager.space.low, [-1.25, -0.75])


@pytest.mark.parametrize("action_scale", [0.0, -1.0, float("inf"), float("-inf"), float("nan")])
def test_position_action_requires_positive_finite_scale(action_scale: float) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        JointPositionActionCfg(action_scale=action_scale).action_space(model={})


def _single_position_manager(
    *, force_range: tuple[float, float] | None, effort_scaled: bool = False, kp: float = 2.0
) -> ActionManager:
    model = SimModel(
        entity_map=SceneEntityMap(
            entities={"robot": EntityNames(actuators={"selected": "selected"})},
            actuator_names=("selected",),
        ),
        query_values={
            ActuatorControlRangeQuery(): torch.tensor([[-1.0, 1.0]]),
            ActuatorKpQuery(): torch.tensor([kp]),
            ActuatorForceRangeQuery(): torch.tensor(
                [force_range if force_range is not None else (-torch.inf, torch.inf)]
            ),
        },
    )
    ctx = BuildContext(cfg=EnvCfg(), model=model, actions={}, commands={}, num_envs=2, seed=17)
    cfg = JointPositionActionCfg(
        use_default_offset=False, action_scale=0.5, action_scales_by_effort_limit_over_p_gain=effort_scaled
    )
    return _manager({"position": cfg}, ctx)


@pytest.mark.parametrize(
    ("force_range", "error"),
    [
        (None, "two finite values"),
        ((float("-inf"), 2.0), "two finite values"),
        ((-2.0, float("nan")), "two finite values"),
        ((0.0, 0.0), "positive effort limit"),
    ],
)
def test_effort_normalized_action_requires_finite_positive_effort(
    force_range: tuple[float, float] | None, error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        _single_position_manager(force_range=force_range, effort_scaled=True)


def test_effort_scaling_and_action_space_are_finalized_once_from_nominal_inputs() -> None:
    cfg = JointPositionActionCfg(
        use_default_offset=False, action_scale=0.5, action_scales_by_effort_limit_over_p_gain=True
    )
    ctx = BuildContext(cfg=EnvCfg(), actions={}, commands={}, num_envs=2, seed=17)
    model = {
        "ctrl_range": torch.tensor([[-1.0, 1.0]]),
        "kp": torch.tensor([2.0]),
        "force_range": torch.tensor([[-8.0, 4.0]]),
    }
    manager = ActionManager(
        {"position": cfg},
        ctx,
        SceneEntityMap(entities={"robot": EntityNames(actuators={"servo": "servo"})}, actuator_names=("servo",)),
        {"position": model},
    )
    space = manager.space
    np.testing.assert_allclose(space.high, [0.5])
    # Model leaves are borrowed constants. Even if the producer changes the
    # source tensor later, finalized action policy scaling must not be recomputed.
    model["kp"].fill_(100.0)
    model["force_range"].fill_(0.0)
    assert manager.space is space
    torch.testing.assert_close(_process(manager, torch.tensor([[0.25], [-0.25]])), torch.tensor([[0.5], [-0.5]]))


@dataclass(frozen=True)
class _RouteActionTerm(ActionTerm):
    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        self.sim["ctrl"].copy_(actions * 2.0)


@configclass
class _RouteActionCfg(ActionCfg):
    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | CtrlTargetsWrite]:
        return {
            "bounds": ActuatorControlRangeQuery(selection=self.actuators),
            "ctrl": CtrlTargetsWrite(selection=self.actuators),
        }

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        bounds = model["bounds"].numpy()
        return gym.spaces.Box(bounds[:, 0], bounds[:, 1])

    def __call__(self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]) -> ActionTerm:
        return _RouteActionTerm()


@pytest.fixture
def action_route_context() -> BuildContext:
    return BuildContext(
        cfg=EnvCfg(),
        model=SimModel(
            entity_map=SceneEntityMap(
                entities={
                    "robot": EntityNames(actuators={"hip": "robot/hip_v1", "knee": "robot/knee_v1"}),
                    "auxiliary": EntityNames(actuators={"ankle": "robot/ankle_v1"}),
                },
                actuator_names=("robot/hip_v1", "robot/knee_v1", "robot/ankle_v1"),
            ),
            query_values={
                ActuatorControlRangeQuery(): torch.tensor([[-1.0, 1.0], [-2.0, 2.0]]),
                ActuatorControlRangeQuery(ActuatorSelector(names=("knee", "hip"))): torch.tensor(
                    [[-2.0, 2.0], [-1.0, 1.0]]
                ),
                ActuatorControlRangeQuery(ActuatorSelector("auxiliary", names=("ankle",))): torch.tensor([[-3.0, 3.0]]),
                ActuatorControlRangeQuery(ActuatorSelector(names=("hip",))): torch.tensor([[-1.0, 1.0]]),
            },
        ),
        actions={},
        commands={},
        num_envs=2,
        seed=17,
    )


def test_action_selector_routes_local_names_and_action_slices(action_route_context: BuildContext) -> None:
    model = action_route_context.model
    assert model is not None
    selected = _RouteActionCfg(actuators=ActuatorSelector(names=("knee", "hip")))
    exact = _RouteActionCfg(actuators=ActuatorSelector("auxiliary", names=("ankle",)))
    manager = _manager(
        {"selected": selected, "exact": exact},
        action_route_context,
    )

    assert manager.actuators["selected"] == ("robot/knee_v1", "robot/hip_v1")
    assert selected.simbinding["ctrl"] == CtrlTargetsWrite(selection=selected.actuators)
    assert exact.simbinding["ctrl"] == CtrlTargetsWrite(selection=exact.actuators)
    assert selected.actuators == ActuatorSelector(names=("knee", "hip"))
    assert manager.slices == {"selected": slice(0, 2), "exact": slice(2, 3)}
    np.testing.assert_array_equal(manager.space.high, [2.0, 1.0, 3.0])
    buffers = {"selected": torch.empty(2, 2), "exact": torch.empty(2, 1)}
    actions = torch.tensor([[0.1, 0.2, 0.3], [-0.4, -0.5, -0.6]])
    for name, term in manager.terms.items():
        term.sim["ctrl"] = buffers[name]
    manager.process_actions(_context(action_route_context.num_envs), actions)
    torch.testing.assert_close(buffers["selected"], actions[:, :2] * 2)
    torch.testing.assert_close(buffers["exact"], actions[:, 2:] * 2)
    torch.testing.assert_close(manager.terms["selected"].current(), actions[:, :2])
    torch.testing.assert_close(manager.terms["exact"].current(), actions[:, 2:])


def test_action_history_windows_are_independent(action_route_context: BuildContext) -> None:
    manager = _manager(
        {
            "robot": _RouteActionCfg(),
            "ankle": _RouteActionCfg(actuators=ActuatorSelector("auxiliary", names=("ankle",)), history_length=3),
        },
        action_route_context,
    )
    robot, ankle = manager.terms["robot"], manager.terms["ankle"]
    robot.sim["ctrl"] = torch.empty(2, 2)
    ankle.sim["ctrl"] = torch.empty(2, 1)
    actions = torch.arange(1, 25, dtype=torch.float32).reshape(4, 2, 3)
    ctx = _context(action_route_context.num_envs)
    manager.process_actions(ctx, actions[0])
    torch.testing.assert_close(ankle.history(2), torch.zeros(2, 1))
    for step in actions[1:]:
        manager.process_actions(ctx, step)
    torch.testing.assert_close(robot.previous(), actions[-2, :, :2])
    torch.testing.assert_close(ankle.history(2), actions[-3, :, 2:])
    for offset in (-1, 2):
        with pytest.raises(ValueError, match="offset"):
            robot.history(offset)


@pytest.mark.parametrize("length", [1, 2.5])
def test_invalid_action_history_length(action_route_context: BuildContext, length: int | float) -> None:
    with pytest.raises(ValueError, match=r"robot\.history_length"):
        _manager({"robot": _RouteActionCfg(history_length=length)}, action_route_context)


def test_action_default_route_selects_only_robot(action_route_context: BuildContext) -> None:
    model = action_route_context.model
    assert model is not None
    config = _RouteActionCfg()
    manager = _manager({"robot": config}, action_route_context)
    assert manager.actuators["robot"] == ("robot/hip_v1", "robot/knee_v1")
    assert config.simbinding["ctrl"] == CtrlTargetsWrite(selection=ActuatorSelector("robot"))
    assert config.actuators == ActuatorSelector("robot")


def test_action_selectors_cannot_share_ownership(action_route_context: BuildContext) -> None:
    model = action_route_context.model
    assert model is not None
    cfgs = {
        "selected": _RouteActionCfg(actuators=ActuatorSelector(names=("hip",))),
        "exact": _RouteActionCfg(actuators=ActuatorSelector("robot", names=("hip",))),
    }
    with pytest.raises(ValueError, match="both control actuator 'robot/hip_v1'"):
        _manager(cfgs, action_route_context)


def _history_manager(width: int) -> ActionManager:
    num_envs, num_actions = width + 1, 3
    queue = torch.arange(num_envs * width * num_actions, dtype=torch.float32).reshape(num_envs, width, num_actions) / 8
    ctx = BuildContext(cfg=EnvCfg(), actions={}, commands={}, num_envs=num_envs, seed=17)
    cfg = JointPositionActionCfg(action_scale=0.5, action_scales_by_effort_limit_over_p_gain=True, history_length=width)
    names = ("a", "b", "c")
    entities = SceneEntityMap(entities={"robot": EntityNames(actuators={n: n for n in names})}, actuator_names=names)
    model = {
        "default_position": torch.tensor([0.25, -2.0, 0.75]),
        "kp": torch.tensor([1.0, 0.25, 0.0]),
        "force_range": torch.tensor([[-1.0, 1.0]]).expand(num_actions, -1),
        "ctrl_range": torch.tensor([[-torch.inf, torch.inf]]).expand(num_actions, -1),
    }
    manager = ActionManager({"position": cfg}, ctx, entities, {"position": model})
    term = manager.terms["position"]
    # Seed the history ring explicitly to cover wraparound at arbitrary widths.
    term.raw_history.action_queue.copy_(queue)
    term.raw_history.action_ptr.fill_(width - 1)
    return manager


def _check_process(width: int, compiled: bool) -> None:
    manager = _history_manager(width)
    term = manager.terms["position"]
    state = term.raw_history
    term.sim["ctrl"] = torch.empty(term.current().shape)
    ctx = _context(term.current().shape[0])

    def control(actions: torch.Tensor) -> torch.Tensor:
        manager.process_actions(ctx, actions)
        return term.history(width - 1)

    process = torch.compile(control, backend="inductor", fullgraph=True) if compiled else control
    history = state.action_queue.clone()
    generator = torch.Generator().manual_seed(17)

    for step in range(2 * width + 1):
        actions = torch.rand(state.current().shape, generator=generator)
        slot = step % width
        history[:, slot] = actions
        expected = term.action_offsets + actions * torch.tensor([0.5, 2.0, 0.0])

        original = actions.clone()
        oldest = process(actions)
        torch.testing.assert_close(oldest, history[:, (slot + 1) % width])
        torch.testing.assert_close(actions, original)
        torch.testing.assert_close(term.sim["ctrl"], expected)
        torch.testing.assert_close(state.current(), actions)
        torch.testing.assert_close(state.previous(), history[:, (slot - 1) % width])
        torch.testing.assert_close(state.action_queue, history)
        torch.testing.assert_close(state.action_ptr, torch.tensor([slot]))


@pytest.mark.parametrize("width", [2, 5])
def test_joint_position_action_history_and_targets(width: int) -> None:
    _check_process(width, compiled=False)


@pytest.mark.slow
def test_joint_position_action_compiles_fullgraph() -> None:
    _check_process(4, compiled=True)


def test_reset_action_history_is_lane_local() -> None:
    manager = _history_manager(4)
    state = manager.terms["position"].raw_history
    selected = torch.tensor([1, 3])
    remaining = torch.tensor([0, 2, 4])
    history = state.action_queue.clone()
    pointer = state.action_ptr.clone()

    manager.reset(selected)

    torch.testing.assert_close(state.action_queue[selected], torch.zeros_like(history[selected]))
    torch.testing.assert_close(state.action_queue[remaining], history[remaining])
    torch.testing.assert_close(state.action_ptr, pointer)
