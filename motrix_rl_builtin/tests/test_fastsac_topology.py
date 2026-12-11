# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from motrix_rl_builtin.fastsac.async_impl.topology import with_fastsac_transports
from motrix_rl_builtin.fastsac.config import FastSacAsyncOptionsCfg

from motrix_rl.topology import resolve_async_trainer_topology


@pytest.mark.parametrize(
    ("sim_device", "inference_device", "expected_ipc"),
    [
        ("cpu", "cuda", (True, True)),
        ("cpu", "cpu", (False, False)),
        ("cuda", "cpu", (True, True)),
        ("cuda:0", "cuda", (True, False)),
        ("cuda:1", "cuda", (False, True)),
    ],
)
def test_fastsac_transition_transport_respects_simulation_placement(
    sim_device, inference_device, expected_ipc, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    topology = resolve_async_trainer_topology(
        num_envs=8,
        num_collectors=2,
        num_learners=2,
        learner_device_specs=["cuda:0", "cuda:1"],
        collector_inference_device=inference_device,
        default_device=torch.device("cuda:0"),
        sim_device=sim_device,
    )
    topology = with_fastsac_transports(topology, FastSacAsyncOptionsCfg(), actor_param_numel=0)
    assert tuple(channel.use_cuda_ipc for channel in topology.transition_channels) == expected_ipc
