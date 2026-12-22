# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector-owned single-copy CPU-to-CUDA inference inputs."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

from motrix_rl.transport.schema import TransitionField


@dataclass(frozen=True)
class InferenceInputs:
    """Borrowed endpoint tensors, valid until the next transfer."""

    frame: torch.Tensor
    goal: torch.Tensor
    episode_reset: torch.Tensor
    perception: Mapping[str, torch.Tensor] = field(default_factory=dict)


def pack_cpu_inputs(
    staging: torch.Tensor, frame: torch.Tensor, goal: torch.Tensor, episode_reset: torch.Tensor
) -> None:
    """Pack policy features, goal and an exact float reset bit into the row prefix."""
    frame_dim = frame.shape[1]
    end = frame_dim + goal.shape[1]
    staging[:, :frame_dim].copy_(frame)
    staging[:, frame_dim:end].copy_(goal)
    staging[:, end].copy_(episode_reset)


class CollectorInputs:
    """Own typed views of one pinned staging allocation and one persistent CUDA output."""

    def __init__(
        self,
        num_envs: int,
        frame_dim: int,
        goal_dim: int,
        device: torch.device,
        *,
        inference_fields: tuple[TransitionField, ...] = (),
    ) -> None:
        if device.type != "cuda":
            raise ValueError("CollectorInputs requires CUDA inference and CPU endpoint inputs")
        self._device = device
        goal_end = frame_dim + goal_dim
        # Align each payload to its own dtype. The float32 prefix keeps the common
        # policy and goal views directly consumable by the policy.
        layout = []
        end = (goal_end + 1) * 4
        alignment = 4
        for f in inference_fields:
            size = f.dtype.itemsize
            alignment = max(alignment, size)
            start = (end + size - 1) // size * size
            end = start + f.per_env_numel * size
            layout.append((f, start, end))
        width = (end + alignment - 1) // alignment * alignment
        self._staging = torch.empty((num_envs, width), dtype=torch.uint8, device="cpu", pin_memory=True)
        self._gpu = torch.empty_like(self._staging, device=device)
        self._prefix = self._staging[:, : (goal_end + 1) * 4].view(torch.float32)
        prefix = self._gpu[:, : (goal_end + 1) * 4].view(torch.float32)
        self._reset_float = prefix[:, -1]

        def payloads(storage: torch.Tensor) -> dict[str, torch.Tensor]:
            return {
                f.name: storage[:, start:end].view(f.dtype).view(num_envs, *f.per_env_shape) for f, start, end in layout
            }

        self._payloads = payloads(self._staging)
        self._inputs = InferenceInputs(
            prefix[:, :frame_dim],
            prefix[:, frame_dim:goal_end],
            torch.empty(num_envs, dtype=torch.bool, device=device),
            payloads(self._gpu),
        )
        with torch.cuda.device(device):
            self._copied = torch.cuda.Event(enable_timing=False)
        self._pending = False

    def transfer(
        self,
        frame: torch.Tensor,
        goal: torch.Tensor,
        episode_reset: torch.Tensor,
        *,
        perception: Mapping[str, torch.Tensor] | None = None,
    ) -> InferenceInputs:
        if self._pending and not self._copied.query():
            self._copied.synchronize()
        pack_cpu_inputs(self._prefix, frame, goal, episode_reset)
        for key, target in self._payloads.items():
            target.copy_(perception[key])
        self._gpu.copy_(self._staging, non_blocking=True)
        self._copied.record(torch.cuda.current_stream(self._device))
        self._pending = True
        torch.gt(self._reset_float, 0, out=self._inputs.episode_reset)
        return self._inputs

    def finish(self) -> None:
        if self._pending:
            self._copied.synchronize()
            self._pending = False
