# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Collector-owned single-copy CPU-to-CUDA inference inputs, not transport."""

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
    """Pack float32 CPU features and bool reset into the staging prefix.

    Staging is [N, frameD + goalD + 1]; bool conversion is exactly float 0/1.
    CPU inputs can be borrowed noncontiguous views and are never modified.
    """
    frame_dim = frame.shape[1]
    staging[:, :frame_dim].copy_(frame)
    staging[:, frame_dim:-1].copy_(goal)
    staging[:, -1].copy_(episode_reset)


class CollectorInputs:
    """Own pinned staging and persistent CUDA output on the caller's stream.

    All GPU consumers and subsequent transfers must use the same current stream.
    CPU packing and the event guard run outside any CUDA graph capture.
    """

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
        """Enqueue one H2D copy after guarding pinned storage against reuse.

        The event protects CPU staging, not GPU consumer lifetime: same-stream
        ordering protects output reuse. Do not rely on action.to(CPU) as a fence.
        """
        if self._pending and not self._copied.query():
            self._copied.synchronize()
        pack_cpu_inputs(self._prefix, frame, goal, episode_reset)
        for key, target in self._payloads.items():
            target.copy_(perception[key])
        stream = torch.cuda.current_stream(self._device)
        self._gpu.copy_(self._staging, non_blocking=True)
        self._copied.record(stream)
        self._pending = True
        torch.gt(self._reset_float, 0, out=self._inputs.episode_reset)
        return self._inputs

    def finish(self) -> None:
        """Complete the final H2D reader before releasing owned pinned storage."""
        if self._pending:
            self._copied.synchronize()
            self._pending = False
