# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Compact reset contract for the ball-balance simulator reset terms.

Sim reset terms draw only the reset pass's compact rows before writing the
``(K, ...)`` staging buffers. These tests reproduce the partial-reset shape
failure directly at the term-function level, without a simulator.
"""

from unittest.mock import Mock

import pytest
import torch
from motrix_robots.microduck import Microduck

from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.reset import ResetManager, SimResetTerm
from motrix_env_core.manager.resolver import (
    ConstantArg,
    ResolvedResetProgram,
    ResolvedSimReset,
    SimResetTermCall,
    WriteArg,
)
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnvCfg
from motrix_env_core.rl.manager.metrics import MetricsManager
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.entity_map import EntityNames, SceneEntityMap
from motrix_env_core.sim.model import JointPositionLimitsQuery, SimModel
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import JointQuaternionWrite, WriteProgram
from motrix_envs.locomotion.ball_balance.mdp.reset import (
    _reset_ball,
    reset_body_dof_pos,
    reset_body_lin_vel,
    reset_body_pos,
    reset_body_rot,
    reset_body_rot_vel,
)
from motrix_envs.locomotion.ball_balance.microduck import make_ball_balance_cfg

_NUM_ENVS = 4
_RESET_IDS = torch.tensor([1, 3])
_SEED = 11


@pytest.fixture(autouse=True)
def _training_seed() -> None:
    torch.manual_seed(_SEED)


def _ctx() -> ManagerContext:
    return RLManagerContext(
        rand=RandomSource(),
        env_id=torch.arange(_NUM_ENVS, dtype=torch.int64),
        actions={},
        commands={},
        metrics={},
        dt=0.02,
        sim_reset_requested=torch.zeros((_NUM_ENVS, 1), dtype=torch.bool),
        terminated=torch.zeros(_NUM_ENVS, dtype=torch.bool),
        truncated=torch.zeros(_NUM_ENVS, dtype=torch.bool),
        sim_failed=torch.zeros(_NUM_ENVS, dtype=torch.bool),
        episode_steps=torch.zeros(_NUM_ENVS, dtype=torch.int64),
        common_steps=torch.zeros((), dtype=torch.int64),
        max_episode_steps=0,
        reward=torch.zeros(_NUM_ENVS, dtype=torch.float32),
    )


def test_ball_balance_contact_penalty_excludes_support_feet_with_scene_prefix() -> None:
    robot = Microduck()
    cfg = make_ball_balance_cfg(robot)
    reward = cfg.rewards["undesired_contacts"]
    left, right = robot.left_foot_link_name, robot.right_foot_link_name
    local_names = (left, "trunk", right)
    entity_map = SceneEntityMap(entities={"robot": EntityNames(links={name: f"robot/{name}" for name in local_names})})
    query = reward.params["undesired_contact_forces"]
    selected = query.selection.resolve(entity_map, context="ball-balance contacts")
    forces = torch.zeros(2, len(local_names), 6)
    forces[:, 0, 2] = 10.0
    forces[:, 2, 2] = 10.0
    forces[1, 1, 2] = 10.0
    indices = tuple(local_names.index(name.removeprefix("robot/")) for name in selected)

    penalty = reward.func(_ctx(), threshold=reward.params["threshold"], undesired_contact_forces=forces[:, indices])

    torch.testing.assert_close(penalty, torch.tensor([0.0, 1.0]))


def _fresh_draws(count: int) -> torch.Tensor:
    """Reference the training-seeded default stream without changing its state."""
    with torch.random.fork_rng():
        torch.manual_seed(_SEED)
        return 2 * torch.rand((len(_RESET_IDS), count)) - 1


def _writes(spec: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
    return {name: torch.empty((len(_RESET_IDS), *shape)) for name, shape in spec.items()}


AMP = torch.tensor([0.1, 0.1, 0.05])
VEL_AMP = torch.tensor([0.05, 0.05, 0.0])
SPAWN = torch.tensor([0.0, 0.0, 1.0])


@pytest.mark.parametrize(
    ("term", "writes_spec", "args"),
    [
        (reset_body_pos, {"position": (3,)}, (SPAWN, AMP)),
        (reset_body_lin_vel, {"linear_velocity": (3,)}, (AMP,)),
        (reset_body_rot_vel, {"angular_velocity": (3,)}, (AMP,)),
    ],
)
@pytest.mark.parametrize("noise_scale", [0.0, 0.5, 1.0])
def test_partial_reset_noise_terms_write_compact_rows(term, writes_spec, args, noise_scale: float) -> None:
    ctx = _ctx()
    writes = _writes(writes_spec)
    term(ctx, _RESET_IDS, next(iter(writes.values())), *args, noise_scale)
    after = torch.get_rng_state().clone()
    buffer = next(iter(writes.values()))
    noise = _fresh_draws(3)
    offset = SPAWN if "position" in writes else torch.zeros(3)
    torch.testing.assert_close(buffer, offset + noise * (AMP * noise_scale))
    with torch.random.fork_rng():
        torch.manual_seed(_SEED)
        torch.rand((len(_RESET_IDS), 3))
        assert torch.equal(after, torch.get_rng_state())


def test_partial_reset_body_rot_normalizes_compact_quaternions() -> None:
    ctx = _ctx()
    writes = _writes({"rotation": (4,)})
    reset_body_rot(ctx, _RESET_IDS, writes["rotation"], AMP, 1.0)
    quat = writes["rotation"]
    torch.testing.assert_close(quat.norm(dim=-1), torch.ones(len(_RESET_IDS)))
    # Reference via the shared euler helper on the same gathered draws.
    from motrix_env_core.math.quaternion import from_euler

    noise = _fresh_draws(3)
    expected = from_euler(noise * AMP)
    torch.testing.assert_close(quat, expected / expected.norm(dim=-1, keepdim=True))


def test_partial_reset_dof_positions_write_compact_rows() -> None:
    dof = 5
    default_pos = torch.linspace(-0.1, 0.1, dof)
    ctx = _ctx()
    writes = _writes({"position": (dof,), "velocity": (dof,)})
    reset_body_dof_pos(
        ctx,
        _RESET_IDS,
        writes=writes,
        default_pos=default_pos,
        position_limits=torch.tensor([[-1.0, 1.0]]).expand(dof, 2),
        noise=0.05,
        noise_scale=1.0,
    )
    after = torch.get_rng_state().clone()
    samples = _fresh_draws(dof)
    torch.testing.assert_close(writes["position"], default_pos + samples * 0.05)
    assert not writes["velocity"].any()
    with torch.random.fork_rng():
        torch.manual_seed(_SEED)
        torch.rand((len(_RESET_IDS), dof))
        assert torch.equal(after, torch.get_rng_state())


def test_dof_reset_binds_reference_and_limits_in_selected_order() -> None:
    robot = Microduck()
    robot.key_pose.joint_names = ["second", "first"]
    robot.key_pose.poses["default"] = [-0.9, 0.9]
    cfg = make_ball_balance_cfg(robot).events["body_dof_pos"]
    cfg.params["noise"] = 0.6
    cfg.params["noise_scale"] = 0.5
    joints = cfg.params["default_pos"].selection
    model = SimModel(
        entity_map=SceneEntityMap(
            entities={"robot": EntityNames(joints={"first": "robot_first", "second": "robot_second"})}
        ),
        query_values={
            JointPositionLimitsQuery(selection=joints): torch.tensor([[-0.8, 0.6], [-0.7, 0.8]]),
        },
    )
    ctx = BuildContext(cfg=ManagerBasedRLEnvCfg(), actions={}, commands={}, model=model, num_envs=_NUM_ENVS, seed=_SEED)
    term = cfg(ctx)
    assert term.kwargs["writes"] == {
        "position": joints.write.position,
        "velocity": joints.write.velocity,
    }
    writes = _writes({"position": (2,), "velocity": (2,)})
    term.dispatch(
        _ctx(),
        _RESET_IDS,
        writes=writes,
        default_pos=term.kwargs["default_pos"].resolve(model, context="reset reference"),
        position_limits=term.kwargs["position_limits"].resolve(model, context="reset limits"),
        noise=term.kwargs["noise"],
        noise_scale=term.kwargs["noise_scale"],
    )
    expected = torch.tensor([-0.9, 0.9]) + _fresh_draws(2) * 0.3
    torch.testing.assert_close(
        writes["position"], expected.clamp(min=torch.tensor([-0.8, -0.7]), max=torch.tensor([0.6, 0.8]))
    )
    assert not writes["velocity"].any()


def test_partial_reset_ball_interleaves_position_and_velocity_draws() -> None:
    ctx = _ctx()
    writes = _writes({"position": (3,), "linear_velocity": (3,), "angular_velocity": (3,)})
    _reset_ball(
        ctx,
        _RESET_IDS,
        writes["position"],
        writes["linear_velocity"],
        writes["angular_velocity"],
        SPAWN,
        AMP,
        VEL_AMP,
        1.0,
    )
    samples = _fresh_draws(6)
    torch.testing.assert_close(writes["position"], SPAWN + samples[:, 0::2] * AMP)
    torch.testing.assert_close(writes["linear_velocity"], samples[:, 1::2] * VEL_AMP)
    assert not writes["angular_velocity"].any()


def test_compiled_compact_reset_keeps_fixed_quaternion_width_across_batch_sizes(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    # K=4 equals the quaternion width; dynamic tracing must not infer their
    # dimensions as the same symbol and reject a later K=2 reset.
    compile_torch = torch.compile
    compile_reset = Mock(
        side_effect=lambda fn, **kwargs: compile_torch(
            fn, backend="eager", fullgraph=True, dynamic=kwargs.get("dynamic")
        )
    )
    monkeypatch.setattr(torch, "compile", compile_reset)
    torch._dynamo.reset()
    request.addfinalizer(torch._dynamo.reset)
    sim = Mock(spec=SimBackend)
    backend_program = Mock(spec=WriteProgram)
    buffer = torch.full((_NUM_ENVS, 4), -99.0)
    backend_program.buffer.return_value = buffer
    sim.compile_writes.return_value = backend_program
    term = SimResetTerm(
        reset_body_rot, writes={"rotation": JointQuaternionWrite(selection=JointSelector(entity=None, names=("body",)))}
    )
    call = SimResetTermCall(reset_body_rot, (WriteArg("rotation"), ConstantArg(AMP), ConstantArg(1.0)))
    program = ResolvedResetProgram(
        context=_ctx(),
        sim_states={},
        command_updates=(),
        episode_reset_calls=(),
        command_reset_hooks=(),
        sim_reset_terms=(ResolvedSimReset(call, "rotation_writes", 0, 1),),
    )
    manager = ResetManager(
        {"rotation": term}, sim, program, reset_metrics=MetricsManager(program.context.env_id.numel()).reset
    )
    reference_ctx = _ctx()
    default_before = torch.get_rng_state().clone()
    for ids in (torch.arange(4), torch.tensor([1, 3]), torch.tensor([2]), torch.tensor([0, 1, 3])):
        count = ids.numel()
        before = buffer.clone()
        writes = {"rotation": torch.empty(count, 4)}
        draw_state = torch.get_rng_state().clone()
        reset_body_rot(reference_ctx, ids, writes["rotation"], AMP, 1.0)
        expected_after = torch.get_rng_state().clone()
        torch.set_rng_state(draw_state)
        manager.reset_sim(ids, torch.ones(count, dtype=torch.bool))
        # Independent compact scratch commits only selected original rows.
        expected = before.clone()
        expected[ids] = writes["rotation"]
        torch.testing.assert_close(buffer, expected)
        backend_program.execute.assert_called_with(ids)
        assert torch.equal(expected_after, torch.get_rng_state())
    assert not torch.equal(default_before, torch.get_rng_state())
    # Changing compact K must reuse the schedule captured over the same buffers.
    assert compile_reset.call_count == 1
