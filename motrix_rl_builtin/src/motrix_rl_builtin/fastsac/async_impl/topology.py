# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""FastSAC-specific transport policy layered on generic RL topology."""

from __future__ import annotations

import logging
from dataclasses import replace

import torch

from motrix_rl.topology import (
    AsyncTrainerTopology,
    ChannelSpec,
    CollectorInfo,
    LearnerInfo,
    resolve_collector_inference_devices,
    resolve_learner_devices,
    same_cuda_device,
    split_num_envs,
)
from motrix_rl_builtin.fastsac.config import FastSacAsyncOptionsCfg

logger = logging.getLogger(__name__)


# These names remain imported from this module for existing FastSAC callers.
__all__ = [
    "CollectorInfo",
    "LearnerInfo",
    "AsyncTrainerTopology",
    "ChannelSpec",
    "resolve_collector_inference_devices",
    "resolve_learner_devices",
    "with_fastsac_transports",
    "same_cuda_device",
    "split_num_envs",
    "use_ipc_transition_ring",
    "use_ipc_weight_channel",
]


def use_ipc_transition_ring(
    opts: FastSacAsyncOptionsCfg, learner_device: torch.device, collector_device: torch.device
) -> bool:
    """Return whether a collector's transition ring should use CUDA IPC.

    Args:
        opts: FastSAC asynchronous transport options.
        learner_device: Device used by the owning learner.
        collector_device: Device supplying transition data.

    Returns:
        ``True`` when both workers use the same CUDA GPU and the configured
        mode permits CUDA IPC.
    """
    mode = getattr(opts, "transition_ipc", "auto")
    if isinstance(mode, bool):
        mode = "on" if mode else "off"
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"async_options.transition_ipc must be auto, on or off, got {mode!r}")
    same_gpu = same_cuda_device(learner_device, collector_device)
    if mode == "off":
        return False
    if mode == "on" and not same_gpu:
        reason = (
            "collector transition source is not CUDA"
            if collector_device.type != "cuda"
            else f"learner device {learner_device} and collector device {collector_device} are different GPUs"
            if learner_device.type == "cuda"
            else "learner device is not CUDA"
        )
        logger.warning(
            "async_options.transition_ipc=on requires learner and collector transition source on the same GPU, "
            "but %s; falling back to the host shared-memory transition ring",
            reason,
        )
    return same_gpu


def use_ipc_weight_channel(
    opts: FastSacAsyncOptionsCfg,
    learner_device: torch.device,
    collector_device: torch.device,
    actor_param_numel: int,
) -> bool:
    """Return whether a collector's weight channel should use CUDA IPC.

    Weight transport has an independent policy from transition transport.
    """
    mode = getattr(opts, "weight_ipc", "auto")
    if isinstance(mode, bool):
        mode = "on" if mode else "off"
    if mode not in ("auto", "on", "off"):
        raise ValueError(f"async_options.weight_ipc must be auto, on or off, got {mode!r}")
    if mode == "off":
        return False
    same_gpu = same_cuda_device(learner_device, collector_device)
    if mode == "on" and not same_gpu:
        logger.warning(
            "async_options.weight_ipc=on requires learner and collector inference on the same GPU; "
            "falling back to host shared-memory weights"
        )
    if not same_gpu:
        return False
    return mode == "on" or actor_param_numel * 4 >= getattr(opts, "weight_ipc_min_bytes", 16 * 1024 * 1024)


def with_fastsac_transports(
    topology: AsyncTrainerTopology, async_options: FastSacAsyncOptionsCfg, actor_param_numel: int
) -> AsyncTrainerTopology:
    """Apply the FastSAC transport policy to an already resolved worker layout."""
    channels = tuple(
        replace(
            channel,
            use_cuda_ipc=use_ipc_transition_ring(
                async_options,
                topology.learners[channel.consumer_id].device,
                collector.sim_device if collector.sim_device.type == "cuda" else collector.infer_device,
            ),
        )
        for channel, collector in zip(topology.transition_channels, topology.collectors)
    )
    weight_channels = tuple(
        replace(
            channel,
            use_cuda_ipc=use_ipc_weight_channel(
                async_options,
                topology.learners[channel.producer_id].device,
                topology.collectors[index].infer_device,
                actor_param_numel,
            ),
        )
        for index, channel in enumerate(topology.weight_channels)
    )
    return replace(topology, transition_channels=channels, weight_channels=weight_channels)
