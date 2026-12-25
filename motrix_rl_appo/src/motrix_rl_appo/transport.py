# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""One fixed rollout chunk per host/IPC ring slot; private ownership before release."""

from dataclasses import dataclass

import torch
from torch import nn

from motrix_rl.topology import same_cuda_device
from motrix_rl.transport.gpu_ipc_ring import GpuIpcTransitionRing
from motrix_rl.transport.inference_bundle import InferenceBundleSpec, ModuleSection, NormalizerSection
from motrix_rl.transport.ring import HostTransitionRing, RingCursors
from motrix_rl.transport.schema import TransitionField, TransitionSchema
from motrix_rl.transport.weight_channel import WeightChannelShared
from motrix_rl_appo.history import ChunkHistory


@dataclass(frozen=True)
class CollectorMetadata:
    """Full network input widths plus declared observation history lengths."""

    obs_dim: int
    critic_dim: int
    action_dim: int
    obs_history: int = 1
    critic_history: int = 1
    critic_uses_policy: bool = False

    def __post_init__(self) -> None:
        for dim, history in ((self.obs_dim, self.obs_history), (self.critic_dim, self.critic_history)):
            if history < 1 or dim < 1 or dim % history:
                raise ValueError("APPO observation dimensions must be positive multiples of history length")
        if self.critic_uses_policy and (self.obs_dim, self.obs_history) != (self.critic_dim, self.critic_history):
            raise ValueError("APPO policy fallback requires matching actor and critic observation metadata")


@dataclass(frozen=True)
class GpuRingConnection:
    """IPC handles only; CUDA events belong to each process-local endpoint."""

    cursors: RingCursors
    slots: torch.Tensor
    schema: TransitionSchema
    capacity: int
    num_envs: int

    def endpoint(self) -> GpuIpcTransitionRing:
        return GpuIpcTransitionRing(self.cursors, self.slots, self.schema, self.capacity, self.num_envs)


@dataclass(frozen=True)
class CollectorConnection:
    ring: HostTransitionRing | GpuRingConnection
    weights: WeightChannelShared
    weight_params: list[torch.Tensor]
    chunk_device: str = "cpu"


def chunk_schema(
    steps: int,
    frame_dim: int,
    critic_frame_dim: int,
    action_dim: int,
    *,
    critic_history: int = 1,
    critic_uses_policy: bool = False,
    memory_size: int = 0,
) -> TransitionSchema:
    """Build transport fields from single-frame dimensions, not network input widths.

    Only the endpoint critic observation retains its full history window.
    """
    fields = [TransitionField("obs", (steps, frame_dim), torch.float32)]
    if not critic_uses_policy:
        fields.append(TransitionField("critic_obs", (steps, critic_frame_dim), torch.float32))
    fields.extend(
        (
            TransitionField("actions", (steps, action_dim), torch.float32),
            TransitionField("rewards", (steps,), torch.float32),
            TransitionField("dones", (steps,), torch.bool),
            TransitionField("behaviour_logp", (steps,), torch.float32),
            TransitionField("last_critic_obs", (critic_frame_dim * critic_history,), torch.float32),
        )
    )
    if memory_size > 0:
        fields.append(TransitionField("initial_hidden", (memory_size,), torch.float32))
    return TransitionSchema(tuple(fields))


def inference_spec(actor: nn.Module, critic: nn.Module, dims: CollectorMetadata) -> InferenceBundleSpec:
    return InferenceBundleSpec(
        modules=tuple(
            ModuleSection(name, sum(p.numel() for p in module.parameters()))
            for name, module in (("actor", actor), ("critic", critic))
        ),
        normalizers=(NormalizerSection("actor_norm", dims.obs_dim), NormalizerSection("critic_norm", dims.critic_dim)),
    )


def resolve_transport(mode: str, learner: torch.device, collector: torch.device) -> str:
    """Resolve transition or weight transport independently with the same GPU rule."""
    if mode not in ("auto", "host", "cuda_ipc"):
        raise ValueError("transport must be auto, host or cuda_ipc")
    if mode == "host":
        return "host"
    available = same_cuda_device(learner, collector) and torch.cuda.is_available()
    if available:
        learner_index = learner.index if learner.index is not None else 0
        available = learner_index < torch.cuda.device_count()
    if mode == "cuda_ipc" and not available:
        raise ValueError(
            "cuda_ipc transport requires learner and collector inference on the same available CUDA device"
        )
    return "cuda_ipc" if available else "host"


def take_chunk(
    ring: HostTransitionRing | GpuIpcTransitionRing, device: torch.device, history: ChunkHistory
) -> dict[str, torch.Tensor]:
    """Consume one slot into owned, typed, time-major contiguous tensors."""
    count, views = ring.read_span()
    if count == 0:
        raise RuntimeError("Cannot consume an empty rollout ring")
    batch = {}
    for field in ring.schema.fields:
        # IPC fields are flattened float32 views, including bool dones.
        # copy=True also prevents aliasing when consuming a host ring on CPU.
        value = views[field.name][0].to(device=device, dtype=field.dtype, copy=True)
        value = value.reshape(ring.schema.slot_shape(field, ring.num_envs))
        # Chunk boundary states have an environment axis but no time axis.
        if field.name not in ("last_critic_obs", "initial_hidden"):
            value = value.transpose(0, 1).contiguous()
        batch[field.name] = value
    history.reconstruct(batch)
    # All reads and reconstruction precede the IPC commit event on this stream.
    ring.commit_reads(1)
    return batch
