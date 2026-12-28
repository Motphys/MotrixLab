# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from motrix_env_core import registry
from motrix_env_core.sim.registry import get_sim_backend_type
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import JointVelocityWrite


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("provide_result", [True, False])
def test_warp_step_reports_failing_world(provide_result):
    pytest.importorskip("motrix_env_motrixsim_warp.register")
    from motrixsim import gpu

    cfg = registry.make_env_config("cartpole")
    with torch.device("cuda:0"):
        backend = get_sim_backend_type("motrixsim-warp")(cfg.scene, cfg.sim, 3)
    assert backend.name == "motrixsim-warp"

    writes = backend.compile_writes(
        {"velocity": JointVelocityWrite(JointSelector(entity=None, names=("slider", "hinge")))}
    )
    writes.buffer("velocity")[1].fill_(1e8)
    writes.execute()
    if not provide_result:
        with pytest.raises(RuntimeError, match="physics step failed"):
            backend.step(4)
        return

    result = torch.full((3,), -1, dtype=torch.int32, device="cuda:0")

    backend.step(4, result=result)
    healthy_first, failed, healthy_last = result.tolist()
    assert healthy_first == healthy_last == 0
    assert gpu.StepError(failed) & gpu.StepError.LARGE_VELOCITY

    backend.step(0, result=result)
    assert result.tolist() == [0, 0, 0]
