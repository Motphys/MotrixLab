# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Bind MotrixSim Warp writes to persistent device storage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from motrix_env_core.math.quaternion import rotate_inverse
from motrix_env_core.sim.write import ParameterOverrideWrite, WriteProgram
from motrix_env_motrixsim.write_compiler import MotrixWriteCompiler, ResolvedWrite

if TYPE_CHECKING:
    from motrix_env_motrixsim.warp_runtime import MotrixSimWarpBackend


@dataclass
class _Channel:
    slot: int
    target: torch.Tensor
    columns: torch.Tensor | None
    quaternion: bool
    additive: bool
    angular_reference: torch.Tensor | None


class WarpWriteCompiler(MotrixWriteCompiler):
    def __init__(self, backend: MotrixSimWarpBackend) -> None:
        super().__init__(backend.host_model)
        self.backend = backend

    def _reject_parameter_write(self, name: str, write: ParameterOverrideWrite) -> None:
        raise NotImplementedError(f"MotrixSim Warp backend write {name!r} does not support {type(write).__name__}.")

    # Only actuator gains have a device-side write path in MotrixSim GPU 1.0.0: mass and COM
    # setters recompute the derived inertia on the host, and the friction setter takes a scalar.
    compile_link_mass = _reject_parameter_write
    compile_link_com = _reject_parameter_write
    compile_geom_friction = _reject_parameter_write
    compile_geom_size = _reject_parameter_write

    def allocate(self, *, reset: bool, refresh: bool) -> WriteProgram:
        with self.backend.physics_stream():
            return WarpWrites(self.backend, self._pending, reset, refresh)


class WarpWrites(WriteProgram):
    def __init__(
        self,
        backend: MotrixSimWarpBackend,
        fields: list[tuple[str, ResolvedWrite]],
        reset: bool,
        refresh: bool,
    ) -> None:
        self._backend = backend
        self._reset = reset
        self._refresh = refresh
        self._buffers: dict[str, torch.Tensor] = {}
        self._channels: list[_Channel] = []
        mocaps: dict[str, list] = {}
        for slot, (name, field) in enumerate(fields):
            if field.channel in backend.gain_overrides:
                width = self._bind_gain(slot, name, field)
                self._buffers[name] = backend.position.new_zeros((backend.data.num_worlds, width))
                continue
            for indices, target in (
                (field.ctrl_indices, backend.control),
                (field.pos_indices, backend.position),
                (field.vel_indices, backend.velocity),
            ):
                if indices is None:
                    continue
                shape = indices.shape
                flat = indices.ravel()
                if flat.size == 0:
                    break
                quaternion = field.quaternion
                angular_reference = (
                    torch.as_tensor(field.angular_reference_pos_indices, device=backend.device)
                    if field.angular_reference_pos_indices is not None
                    else None
                )
                additive = field.additive
                if np.array_equal(flat, np.arange(flat[0], flat[0] + flat.size)):
                    selected = target[:, int(flat[0]) : int(flat[-1]) + 1]
                    self._channels.append(_Channel(slot, selected, None, quaternion, additive, angular_reference))
                else:
                    self._channels.append(
                        _Channel(
                            slot,
                            target,
                            torch.as_tensor(flat, device=backend.device),
                            quaternion,
                            additive,
                            angular_reference,
                        )
                    )
                break
            else:
                # Mocap channels address a body pose instead of DOF or control columns.
                rotation = field.channel == "kinematic_rotation"
                shape = (len(field.targets), 4 if rotation else 3)
                components = slice(3, 7) if rotation else slice(3)
                for column, body in enumerate(field.targets):
                    mocaps.setdefault(body, []).append((slot, column, components))
            self._buffers[name] = backend.position.new_zeros((backend.data.num_worlds, *shape))
        self._mocap_fields = tuple((backend.model.get_body(body).mocap, fields) for body, fields in mocaps.items())
        self._values = tuple(self._buffers.values())

    def _bind_gain(self, slot: int, name: str, field: ResolvedWrite) -> int:
        # The override columns are joint-actuator slots in model order; tendon, adhesion and
        # floating-base actuators have no column. This is not Actuator.index, which counts every
        # actuator: an earlier tendon actuator shifts every index but no column.
        joint_slots: dict[str, int] = {}
        next_slot = 0
        for actuator in self._backend.model.actuators:
            if actuator.target_type != "joint":
                continue
            if actuator.name is not None:
                joint_slots[actuator.name] = next_slot
            next_slot += 1
        columns = []
        for target in field.targets:
            if target not in joint_slots:
                raise NotImplementedError(
                    f"MotrixSim Warp backend write {name!r} needs a joint actuator override column for {target!r}."
                )
            columns.append(joint_slots[target])
        index = torch.tensor(columns, dtype=torch.long, device=self._backend.device)
        self._channels.append(_Channel(slot, self._backend.gain_overrides[field.channel], index, False, False, None))
        return len(columns)

    def buffer(self, name: str) -> torch.Tensor:
        return self._buffers[name]

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        backend = self._backend
        channels = self._channels
        ids = None if env_ids is None else backend.selected_world_ids(env_ids)
        if ids is not None and not ids.numel():
            return
        if not (self._reset or self._refresh or channels or self._mocap_fields):
            return

        with backend.physics_stream():
            rows = slice(None) if ids is None else ids
            if self._reset:
                backend.position[rows] = backend._initial_position
                # Scalar row fills: `tensor[ids] = 0.0` stages the scalar on the host and synchronizes.
                for target in (backend.velocity, backend.control):
                    if ids is None:
                        target.zero_()
                    else:
                        target.index_fill_(0, ids, 0.0)
            for channel in channels:
                values = self._values[channel.slot][rows]
                if channel.angular_reference is not None:
                    # The native write program reads the base orientation at this field in declaration order.
                    rotations = backend.position[rows if ids is None else ids[:, None, None], channel.angular_reference]
                    values = rotate_inverse(rotations, values)
                if channel.quaternion or channel.additive:
                    if channel.columns is None:
                        previous = channel.target[rows]
                    else:
                        row_index = rows if ids is None else ids[:, None]
                        previous = channel.target[row_index, channel.columns]
                    previous = previous.reshape_as(values)
                    values = _normalized_rotation(values, previous) if channel.quaternion else values + previous
                self._update_columns(channel.target, channel.columns, ids, values.flatten(1))
            warp_mask = wp.from_torch(backend.world_mask(ids)) if ids is not None and self._mocap_fields else None
            for mocap, fields in self._mocap_fields:
                warp_poses = mocap.get_pose(backend.data)
                poses = wp.to_torch(warp_poses)
                for slot, column, components in fields:
                    target = poses[:, components]
                    values = self._values[slot][rows, column]
                    if components.start == 3:
                        values = _normalized_rotation(values, target[rows])
                    self._update_columns(target, None, ids, values)
                mocap.set_pose(backend.data, warp_poses, world_mask=warp_mask)
            if self._refresh:
                # SDK 1.0.0 only exposes a whole-batch kinematics refresh.
                backend.model.forward_kinematic(backend.data)

    @staticmethod
    def _update_columns(
        target: torch.Tensor, columns: torch.Tensor | None, ids: torch.Tensor | None, values: torch.Tensor
    ) -> None:
        if columns is None:
            if ids is None:
                target.copy_(values)
            else:
                target[ids] = values
        elif ids is None:
            target.index_copy_(1, columns, values)
        else:
            target[ids[:, None], columns] = values


def _normalized_rotation(values: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    # Match the float32 norm and near-zero cutoff of MotrixSim 1.0.0's native rotation writes.
    x2, y2, z2, w2 = values.square().unbind(-1)
    squared_norm = (x2 + y2 + z2 + w2).unsqueeze(-1)
    valid = values.isfinite().all(dim=-1, keepdim=True) & (squared_norm >= 1e-12)
    return torch.where(valid, values / squared_norm.sqrt(), previous)
