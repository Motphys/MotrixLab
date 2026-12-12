# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Public compiler stance must not replay work or compile new branches."""

import subprocess
import sys


def test_eager_fallback_executes_once_without_compiling_new_shapes() -> None:
    # Keep native compiler imports isolated from test modules mocking runtimes.
    script = """
import torch
compilations=[]
executions=[]
def backend(graph, inputs):
    compilations.append(1)
    return graph.forward
@torch.compile(backend=backend)
def kernel(x):
    return x + 1
kernel(torch.ones(4))
initial=len(compilations)
with torch.compiler.set_stance("eager_on_recompile"):
    for size in (4, 1, 7):
        x=torch.zeros(size)
        y=kernel(x)
        executions.append(size)
        assert torch.equal(y, torch.ones(size))
    @torch.compile(backend=backend)
    def cold(x): return x * 2
    assert torch.equal(cold(torch.ones(3)),torch.full((3,),2.))
assert len(compilations)==initial
assert executions==[4,1,7]
"""
    subprocess.run([sys.executable, "-c", script], check=True)
