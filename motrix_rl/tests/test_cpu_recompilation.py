# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Sampling affinity does not intercept ordinary Dynamo recompilation."""

import subprocess
import sys


def test_pinned_primary_preserves_cache_miss_compilation() -> None:
    script = """
import os
import torch
from unittest.mock import patch
from motrix_rl.cpu_scheduling import CpuPlacement, pinned_primary
allowed=tuple(sorted(os.sched_getaffinity(0)))
placement=CpuPlacement(allowed[0], (), allowed)
compilations=[]
def backend(graph, inputs):
    compilations.append(1)
    return graph.forward
@torch.compile(backend=backend, dynamic=False)
def kernel(x):
    x.add_(1)
    return x
kernel(torch.zeros(4))
initial=len(compilations)
with patch('motrix_rl.cpu_scheduling.validate_gnu_runtime'):
    with pinned_primary(placement):
        x=torch.zeros(4)
        assert torch.equal(kernel(x),torch.ones(4))
        assert len(compilations)==initial
        x=torch.zeros(1)
        assert torch.equal(kernel(x),torch.ones(1))
        assert len(compilations)==initial+1
        x=torch.zeros(1)
        assert torch.equal(kernel(x),torch.ones(1))
        assert len(compilations)==initial+1
assert os.sched_getaffinity(0)==set(allowed)
"""
    subprocess.run([sys.executable, "-c", script], check=True)
