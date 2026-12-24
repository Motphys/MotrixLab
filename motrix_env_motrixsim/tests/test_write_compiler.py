# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Execution-level behavior of compiled MotrixSim write programs."""

from pathlib import Path

import numpy as np
import pytest
import torch

from motrix_env_core.config.scene.base import SceneCfg
from motrix_env_core.config.sim import SimCfg
from motrix_env_core.sim.selection.body import BodySelector
from motrix_env_core.sim.selection.link import LinkSelector
from motrix_env_core.sim.write import AddBodyLinearVelocityWrite, BodyLinearVelocityWrite
from motrix_env_motrixsim.runtime import MotrixSimBackend
from motrix_env_motrixsim.write_compiler import _MotrixSimWriteProgram


class _Data:
    shape = (3,)


class _NativeProgram:
    def __init__(self) -> None:
        self.execute_calls = []

    def execute(self, data, env_ids=None) -> None:
        self.execute_calls.append((data, None if env_ids is None else tuple(env_ids)))


def _program(native: _NativeProgram | None = None, data: _Data | None = None) -> _MotrixSimWriteProgram:
    return _MotrixSimWriteProgram(data if data is not None else _Data(), {}, native)


def test_write_program_executes_native_program_with_selected_ids() -> None:
    native = _NativeProgram()
    data = _Data()
    program = _program(native, data)

    program.execute(torch.tensor([2, 0], dtype=torch.int64))

    assert len(native.execute_calls) == 1
    executed_data, selected_ids = native.execute_calls[0]
    assert executed_data is data
    assert selected_ids is not None
    assert len(selected_ids) == 2
    assert set(selected_ids) == {0, 2}


def test_write_program_executes_full_batch_without_env_ids() -> None:
    native = _NativeProgram()
    data = _Data()
    program = _program(native, data)

    program.execute()

    assert native.execute_calls == [(data, None)]


def test_write_program_without_native_plan_is_a_no_op() -> None:
    program = _program()

    program.execute(torch.tensor([0, 1], dtype=torch.int64))


@pytest.mark.parametrize(
    "env_ids",
    [
        torch.tensor([0], dtype=torch.float32),
        torch.tensor([[0, 1]], dtype=torch.int64),
        [0, 1],
    ],
)
def test_write_program_rejects_non_integer_1d_ids(env_ids) -> None:
    with pytest.raises(TypeError, match="integer tensor|one-dimensional"):
        _program().execute(env_ids)


def test_write_program_rejects_out_of_range_ids() -> None:
    with pytest.raises(IndexError, match="out of range"):
        _program().execute(torch.tensor([3], dtype=torch.int64))


def test_write_program_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        _program().execute(torch.tensor([0, 0], dtype=torch.int64))


def test_write_program_skips_empty_selection() -> None:
    native = _NativeProgram()
    _program(native).execute(torch.tensor([], dtype=torch.int64))

    assert native.execute_calls == []


@pytest.fixture
def floating_backend(tmp_path: Path) -> MotrixSimBackend:
    scene_file = tmp_path / "floating.xml"
    scene_file.write_text("""<mujoco><worldbody>
      <body name="first" pos="0 0 2"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
        <body name="arm" pos="0 0 0.3">
          <joint name="hinge" type="hinge"/>
          <geom type="sphere" size="0.1" mass="1"/>
        </body>
      </body>
      <body name="second" pos="2 0 2"><freejoint/>
        <geom type="sphere" size="0.1" mass="1"/>
      </body>
      <body name="fixed" pos="4 0 2">
        <geom type="sphere" size="0.1"/>
      </body>
    </worldbody></mujoco>""")
    return MotrixSimBackend(SceneCfg(file=scene_file), SimCfg(gravity=(0, 0, 0)), 4)


@pytest.mark.integration
def test_add_body_linear_velocity_accumulates_only_selected_rows_and_dofs(floating_backend: MotrixSimBackend) -> None:
    backend = floating_backend
    data = backend._data
    initial_pos = data.dof_pos.copy()
    initial_vel = np.arange(data.dof_vel.size, dtype=np.float32).reshape(data.dof_vel.shape) / 10
    data.set_dof_vel(initial_vel)
    # Reverse model order to protect the declared body-to-buffer-column mapping.
    bodies = ("second", "first")
    program = backend.compile_writes(
        {"kick": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=bodies))}
    )
    buffer = program.buffer("kick")
    assert buffer.shape == (4, 2, 3)
    deltas = torch.arange(1, buffer.numel() + 1, dtype=torch.float32).reshape(buffer.shape) / 8
    buffer.copy_(deltas)
    selected = torch.tensor([3, 1], dtype=torch.int64)
    expected_vel = initial_vel.copy()

    for _ in range(2):
        program.execute(selected)
        for column, name in enumerate(bodies):
            indices = backend._model.get_body(name).floatingbase.dof_vel_indices[:3]
            expected_vel[np.ix_([1, 3], indices)] += deltas[[1, 3], column].numpy()
        # Comparing the full state also protects unselected rows, angular DOFs,
        # and articulated-joint velocities from unintended changes.
        np.testing.assert_allclose(data.dof_vel, expected_vel)
        np.testing.assert_array_equal(data.dof_pos, initial_pos)
        torch.testing.assert_close(buffer, deltas)


@pytest.mark.integration
def test_add_body_linear_velocity_reset_applies_delta_after_defaults(floating_backend: MotrixSimBackend) -> None:
    backend = floating_backend
    data = backend._data
    default_pos = data.dof_pos.copy()
    default_vel = data.dof_vel.copy()
    initial_pos = default_pos.copy()
    base = backend._model.get_body("first").floatingbase
    initial_pos[:, base.dof_pos_indices[:3]] += 0.5
    initial_vel = np.full_like(default_vel, 3.0)
    data.reset(backend._model, initial_pos, initial_vel)
    program = backend.compile_writes(
        {"kick": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("first",)))}, reset=True
    )
    program.buffer("kick").fill_(0.25)
    expected_pos = initial_pos.copy()
    expected_pos[[1, 3]] = default_pos[[1, 3]]
    expected_vel = initial_vel.copy()
    expected_vel[[1, 3]] = default_vel[[1, 3]]
    expected_vel[np.ix_([1, 3], base.dof_vel_indices[:3])] += 0.25

    # Repeated reset-enabled execution must not accumulate onto the prior kick.
    for _ in range(2):
        program.execute(torch.tensor([3, 1]))
        np.testing.assert_array_equal(data.dof_pos, expected_pos)
        np.testing.assert_allclose(data.dof_vel, expected_vel)


@pytest.mark.integration
@pytest.mark.parametrize(
    "other",
    [
        BodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("first",))),
        AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("first",))),
    ],
)
@pytest.mark.parametrize("add_first", [False, True])
def test_add_body_linear_velocity_rejects_overlapping_writes(
    floating_backend: MotrixSimBackend,
    other: BodyLinearVelocityWrite | AddBodyLinearVelocityWrite,
    add_first: bool,
) -> None:
    writes = {"kick": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=("first",))), "other": other}
    if not add_first:
        writes = dict(reversed(writes.items()))
    with pytest.raises(ValueError, match="conflict on DOF velocity index"):
        floating_backend.compile_writes(writes)


@pytest.mark.integration
@pytest.mark.parametrize("bodies", [(), ("first", "first"), ("missing",), ("fixed",)])
def test_add_body_linear_velocity_rejects_invalid_targets(
    floating_backend: MotrixSimBackend, bodies: tuple[str, ...]
) -> None:
    with pytest.raises((ValueError, KeyError)):
        floating_backend.compile_writes(
            {"kick": AddBodyLinearVelocityWrite(selection=BodySelector(entity=None, names=bodies))}
        )


@pytest.mark.integration
def test_link_wrench_persists_until_zero_or_partial_reset(floating_backend: MotrixSimBackend) -> None:
    backend = floating_backend
    links = LinkSelector(entity=None, names=("second", "arm"))
    obj = LinkSelector(entity=None, names="second")
    arm = LinkSelector(entity=None, names="arm")
    reads = backend.compile_reads({"v": obj.linear_velocity, "spin": arm.angular_velocity})
    program = backend.compile_writes({"load": links.write.external_wrench})
    load = program.buffer("load")
    assert load.shape == (4, 2, 6)
    load.zero_()
    load[:, 0, 0] = torch.arange(1, 5)
    load[:, 1, 5] = 0.01
    program.execute(torch.tensor([3, 1]))
    backend.step(1)
    reads.execute()
    initial = reads["v"].clone()
    assert initial[1, 0] > 0
    torch.testing.assert_close(initial[3], 2 * initial[1])
    torch.testing.assert_close(initial[[0, 2]], torch.zeros(2, 3))
    assert (reads["spin"][[1, 3], 2] > 0).all()
    backend.step(3)
    reads.execute()
    torch.testing.assert_close(reads["v"], 4 * initial)

    backend.compile_writes({}, reset=True, reset_overrides=False).execute(torch.tensor([1]))
    backend.step(1)
    reads.execute()
    torch.testing.assert_close(reads["v"][1], torch.zeros(3))
    torch.testing.assert_close(reads["v"][3], 5 * initial[3])
    clear = backend.compile_writes({"load": obj.write.external_wrench})
    assert clear.buffer("load").shape == (4, 6)
    clear.buffer("load").zero_()
    clear.execute()
    backend.step(2)
    reads.execute()
    torch.testing.assert_close(reads["v"][3], 5 * initial[3])


@pytest.mark.integration
def test_link_wrench_rejects_world_fixed_target(floating_backend: MotrixSimBackend) -> None:
    fixed = LinkSelector(entity=None, names="fixed")
    with pytest.raises(ValueError):
        floating_backend.compile_writes({"load": fixed.write.external_wrench})
