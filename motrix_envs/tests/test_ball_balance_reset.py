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

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.resolver import ConstantArg, ResolvedResetProgram, ResolvedSimReset, SimResetTermCall
from motrix_env_core.manager.sim_reset import ResetManager, ResetTerm
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.write import JointQuaternionWrite, WriteProgram
from motrix_envs.locomotion.ball_balance.mdp.reset import (
    DofResetParams,
    _reset_ball,
    _reset_body_dof_pos,
    _reset_body_lin_vel,
    _reset_body_pos,
    _reset_body_rot,
    _reset_body_rot_vel,
)

_NUM_ENVS = 4
_RESET_IDS = torch.tensor([1, 3])
_SEED = 11


@pytest.fixture(autouse=True)
def _training_seed() -> None:
    torch.manual_seed(_SEED)


def _ctx() -> ManagerContext:
    return ManagerContext(
        rand=RandomSource(),
        env_id=torch.arange(_NUM_ENVS, dtype=torch.int64),
        actions={},
        commands={},
        metrics={},
        sim={},
        dt=0.02,
        sim_reset_requested=torch.zeros((_NUM_ENVS, 1), dtype=torch.bool),
        terminated=torch.zeros(_NUM_ENVS, dtype=torch.bool),
        reward=torch.zeros(_NUM_ENVS, dtype=torch.float32),
    )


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
        (_reset_body_pos, {"position": (1, 3)}, (SPAWN, AMP)),
        (_reset_body_lin_vel, {"linear_velocity": (1, 3)}, (AMP,)),
        (_reset_body_rot_vel, {"angular_velocity": (1, 3)}, (AMP,)),
    ],
)
def test_partial_reset_noise_terms_write_compact_rows(term, writes_spec, args) -> None:
    ctx = _ctx()
    writes = _writes(writes_spec)
    term(ctx, _RESET_IDS, writes, *args)
    buffer = next(iter(writes.values()))
    noise = _fresh_draws(3)
    offset = SPAWN if "position" in writes else torch.zeros(3)
    torch.testing.assert_close(buffer[:, 0], offset + noise * AMP)


def test_partial_reset_body_rot_normalizes_compact_quaternions() -> None:
    ctx = _ctx()
    writes = _writes({"rotation": (1, 4)})
    _reset_body_rot(ctx, _RESET_IDS, writes, AMP)
    quat = writes["rotation"][:, 0]
    torch.testing.assert_close(quat.norm(dim=-1), torch.ones(len(_RESET_IDS)))
    # Reference via the shared euler helper on the same gathered draws.
    from motrix_env_core.math.quaternion import from_euler

    noise = _fresh_draws(3)
    expected = from_euler(noise * AMP)
    torch.testing.assert_close(quat, expected / expected.norm(dim=-1, keepdim=True))


def test_partial_reset_dof_positions_write_compact_rows() -> None:
    dof = 5
    params = DofResetParams(
        default_pos=torch.linspace(-0.1, 0.1, dof),
        joint_lower=torch.full((dof,), -1.0),
        joint_upper=torch.full((dof,), 1.0),
        noise_scale=0.05,
    )
    ctx = _ctx()
    writes = _writes({"position": (dof,), "velocity": (dof,)})
    _reset_body_dof_pos(ctx, _RESET_IDS, writes, params)
    noise = _fresh_draws(dof)
    torch.testing.assert_close(writes["position"], params.default_pos + noise * params.noise_scale)
    assert not writes["velocity"].any()


def test_partial_reset_ball_interleaves_position_and_velocity_draws() -> None:
    ctx = _ctx()
    writes = _writes({"position": (1, 3), "linear_velocity": (1, 3), "angular_velocity": (3,)})
    _reset_ball(ctx, _RESET_IDS, writes, SPAWN, AMP, VEL_AMP)
    samples = _fresh_draws(6)
    torch.testing.assert_close(writes["position"][:, 0], SPAWN + samples[:, 0::2] * AMP)
    torch.testing.assert_close(writes["linear_velocity"][:, 0], samples[:, 1::2] * VEL_AMP)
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
    buffer = torch.full((_NUM_ENVS, 1, 4), -99.0)
    backend_program.buffer.return_value = buffer
    sim.compile_writes.return_value = backend_program
    term = ResetTerm(_reset_body_rot, AMP, writes={"rotation": JointQuaternionWrite(joints=("body",))})
    call = SimResetTermCall(_reset_body_rot, (ConstantArg(AMP),))
    program = ResolvedResetProgram(
        context=_ctx(),
        command_updates=(),
        command_reset_hooks=(),
        sim_reset_terms=(ResolvedSimReset(call, "rotation_writes", 0, 1),),
    )
    manager = ResetManager({"rotation": term}, sim, program)
    reference_ctx = _ctx()
    default_before = torch.get_rng_state().clone()
    for ids in (torch.arange(4), torch.tensor([1, 3]), torch.tensor([2]), torch.tensor([0, 1, 3])):
        count = ids.numel()
        before = buffer.clone()
        writes = {"rotation": torch.empty(count, 1, 4)}
        draw_state = torch.get_rng_state().clone()
        _reset_body_rot(reference_ctx, ids, writes, AMP)
        expected_after = torch.get_rng_state().clone()
        torch.set_rng_state(draw_state)
        manager.reset(ids, torch.ones(count, dtype=torch.bool))
        # Staging occupies the prefix, then selected original rows are scattered.
        expected = before.clone()
        expected[:count] = writes["rotation"]
        expected[ids] = writes["rotation"]
        torch.testing.assert_close(buffer, expected)
        backend_program.execute.assert_called_with(ids)
        assert torch.equal(expected_after, torch.get_rng_state())
    assert not torch.equal(default_before, torch.get_rng_state())
    # Changing compact K must reuse the schedule captured over the same buffers.
    assert compile_reset.call_count == 1
