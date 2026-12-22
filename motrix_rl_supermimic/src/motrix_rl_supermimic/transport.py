# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Host rings and CUDA storage descriptors for collector startup."""

from dataclasses import dataclass

import torch

from motrix_rl.transport.common import bind_flat_params
from motrix_rl.transport.gpu_ipc_ring import GpuIpcTransitionRing
from motrix_rl.transport.ring import HostTransitionRing, RingCursors
from motrix_rl.transport.schema import TransitionSchema
from motrix_rl.transport.weight_channel import GpuIpcWeightReceiver, WeightReceiver
from motrix_rl_supermimic.networks import NormStatsView, PolicyBase


@dataclass(frozen=True)
class GpuRingConnection:
    schema: TransitionSchema
    slots: torch.Tensor
    cursors: RingCursors


RingConnection = HostTransitionRing | GpuRingConnection


def connect_producer(connection: RingConnection) -> HostTransitionRing | GpuIpcTransitionRing:
    """Use the shared host ring or construct a process-local CUDA endpoint."""
    if isinstance(connection, HostTransitionRing):
        return connection
    return GpuIpcTransitionRing(
        connection.cursors,
        connection.slots,
        connection.schema,
        connection.slots.shape[0],
        connection.slots.shape[1],
    )


def release_reads(ring: HostTransitionRing | GpuIpcTransitionRing) -> None:
    """Publish consumed slots so the collector refills the ring while the learner trains.

    A host ring releases slots on commit. A CUDA-IPC ring releases them only when this endpoint
    flushes its completed commit events, which otherwise happens at the next ``has_next`` poll,
    after the whole learner update; the collector then sees a full ring for that entire time.
    """
    if isinstance(ring, GpuIpcTransitionRing):
        # Poll commit events recorded immediately after replay copies, before
        # encoder and normalizer work, without draining learner compute.
        ring.has_next()


class EncoderPublication:
    """Expose encoder weights and buffers to the existing parameter-only snapshot channel.

    Buffer bytes travel as exact values in the channel's float32 slots. A collector
    with bound CUDA parameters installs the received buffer bytes on each new version.
    """

    def __init__(self, encoder: torch.nn.Module) -> None:
        self.encoder = encoder
        self.modules = {"perception_encoder": encoder} if any(True for _ in encoder.parameters()) else {}
        self.buffers = torch.nn.ParameterList(
            [
                torch.nn.Parameter(b.detach().contiguous().reshape(-1).view(torch.uint8), requires_grad=False)
                for b in encoder.buffers()
            ]
        )
        if self.buffers:
            self.modules["perception_buffers"] = self.buffers

    def prepare(self) -> None:
        for source, payload in zip(self.encoder.buffers(), self.buffers, strict=True):
            payload.copy_(source.detach().contiguous().reshape(-1).view(torch.uint8))

    def install(self) -> None:
        for target, payload in zip(self.encoder.buffers(), self.buffers, strict=True):
            # Packed payloads can start at any byte offset. View the aligned destination as bytes instead.
            contiguous = target.contiguous()
            contiguous.reshape(-1).view(torch.uint8).copy_(payload)
            if contiguous is not target:
                target.copy_(contiguous)


class CollectorWeights:
    """Commit policy and encoder state together after the channel verifies its snapshot."""

    def __init__(self, receiver: WeightReceiver, policy: PolicyBase, encoder: torch.nn.Module | None) -> None:
        self.receiver = receiver
        self.modules: dict[str, torch.nn.Module] = {"policy": policy}
        self.publication = EncoderPublication(encoder) if encoder is not None else None
        if self.publication is not None:
            self.modules.update(self.publication.modules)
        self.norms = {k: NormStatsView(norm) for k, norm in policy.normalizers().items()}
        self.bound = (
            {name: bind_flat_params(module) for name, module in self.modules.items()}
            if next(policy.parameters()).is_cuda
            else {}
        )
        # CUDA IPC writes its destination before checking the sequence again. Host
        # receivers already stage weights, and both paths stage normalizer stats.
        self.staging = (
            {name: torch.empty_like(param) for name, param in self.bound.items()}
            if isinstance(receiver, GpuIpcWeightReceiver)
            else {}
        )

    def load(self) -> bool:
        previous = self.receiver.loaded_version
        version, *_ = self.receiver.maybe_load(self.modules, self.norms, self.staging or self.bound or None)
        if version == previous:
            return False
        for name, param in self.staging.items():
            self.bound[name].copy_(param)
        if self.publication is not None:
            self.publication.install()
        return True
