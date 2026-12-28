# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Critic fit state contracts; CUDA execution is explicit integration coverage."""

import copy
import time

import pytest
import torch
from _helpers import make_toy_task
from motrix_rl_supermimic.config import AgentCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.critic_graph import CriticFitGraph
from motrix_rl_supermimic.learner import Learner
from motrix_rl_supermimic.networks import Critic, run_mlp
from torch import nn


def make_learner(tmp_path, device="cpu", captured=False):
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=8, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            buffer_steps=4,
            critic_epochs=5,
            critic_minibatches=4,
            cuda_graph_critic_step=captured,
            amp="none",
            compile_wm_norms=False,
            compile_actor_kernel=False,
            compile_wm_kernel=False,
            cuda_graph_wm_loss=False,
            cuda_graph_actor_loss=False,
            overlap_wm=False,
        ),
    )
    return Learner(cfg, make_toy_task(device), 1, 0.02, device, tmp_path)


def reference_fit(learner, x, y, cached):
    z = learner.critic.norm(x).detach() if cached else None
    loss = x.new_zeros(())
    for _ in range(5):
        for ids in torch.randperm(len(y), device=x.device).tensor_split(4):
            if not len(ids):
                continue
            prediction = (
                run_mlp(learner.critic.net, z[ids], learner.critic.amp_dtype).squeeze(-1)
                if cached
                else learner.critic(x[ids])
            )
            loss = (prediction - y[ids]).square().mean()
            learner.opt_v.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(learner.critic.parameters(), 1.0)
            learner.opt_v.step()
    return loss.detach()


def compare(a, b, rtol=1e-6, atol=1e-7):
    for name, value in a.critic.state_dict().items():
        torch.testing.assert_close(value, b.critic.state_dict()[name], rtol=rtol, atol=atol)
    sa, sb = a.opt_v.state_dict(), b.opt_v.state_dict()
    for key in sa["state"]:
        for name, value in sa["state"][key].items():
            other = sb["state"][key][name]
            if name == "step":
                assert value.item() == other.item()
            else:
                torch.testing.assert_close(value, other, rtol=rtol, atol=atol)


def test_critic_capture_requires_cuda(tmp_path):
    with pytest.raises(ValueError, match="cuda_graph_critic_step requires a CUDA"):
        make_learner(tmp_path, captured=True)


@pytest.mark.parametrize("n", [12, 10, 3])
@pytest.mark.parametrize("cached", [False, True])
def test_extracted_fit_preserves_full_adam_state(tmp_path, n, cached):
    torch.manual_seed(19)
    a = make_learner(tmp_path)
    assert a.opt_v.param_groups[0]["capturable"] is False
    dim = a.critic.norm.mean.numel()
    x, y = torch.randn(n, dim), torch.randn(n) * 4
    a.critic.norm.update(torch.randn(29, dim) * 3 + 2)
    reference_fit(a, x, y, cached)
    b = copy.deepcopy(a)
    norm_before = copy.deepcopy(b.critic.norm.state_dict())
    for iteration in (4, 13):
        a.iteration = b.iteration = iteration
        a._apply_lr()
        b._apply_lr()
        rng = torch.get_rng_state()
        expected = reference_fit(a, x, y, cached)
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        actual = b._critic_fit(x, y, b.critic.norm(x).detach() if cached else None)
        assert torch.equal(expected_rng, torch.get_rng_state())
        torch.testing.assert_close(expected, actual)
        compare(a, b)
    for name, value in norm_before.items():
        torch.testing.assert_close(value, b.critic.norm.state_dict()[name], rtol=0, atol=0)
    assert {int(s["step"]) for s in b.opt_v.state.values()} == {15 * min(n, 4)}


def test_plain_checkpoint_restores_state_and_discards_graph_cache(tmp_path):
    a = make_learner(tmp_path / "source")
    x = torch.randn(12, a.critic.norm.mean.numel())
    y = torch.randn(12)
    a._critic_fit(x, y, None)
    a.save(time.monotonic())
    ck = torch.load(a.output / "last.pt", weights_only=False)
    # A graph checkpoint uses the same schema; only execution flags/LR differ.
    group = ck["opt_v"]["param_groups"][0]
    group.update(fused=True, capturable=True, foreach=None, lr=torch.tensor(group["lr"]))
    b = make_learner(tmp_path / "destination")
    b._critic_fit_graph = object()
    b.load_checkpoint(ck)
    assert b._critic_fit_graph is None
    assert b.opt_v.param_groups[0]["capturable"] is False
    assert isinstance(b.opt_v.param_groups[0]["lr"], float)
    compare(a, b, 0, 0)
    rng = torch.get_rng_state()
    expected = a._critic_fit(x, y, None)
    torch.set_rng_state(rng)
    actual = b._critic_fit(x, y, None)
    torch.testing.assert_close(expected, actual)
    compare(a, b)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("fused", [False, True])
def test_cuda_adam_shared_gradient_oracle(fused):
    """Compare each optimizer kernel to fp64 math, without network feedback."""
    parameter = nn.Parameter(torch.tensor([0.7, -0.4, 0.03], device="cuda"))
    lr = torch.tensor(0.001, device="cuda") if fused else 0.001
    optimizer = torch.optim.Adam([parameter], lr=lr, fused=fused, capturable=fused, foreach=False)
    optimizer.state[parameter] = {
        "step": torch.tensor(4.0, device="cuda" if fused else "cpu"),
        "exp_avg": torch.tensor([0.1, -0.2, 0.003], device="cuda"),
        "exp_avg_sq": torch.tensor([0.05, 0.03, 0.001], device="cuda"),
    }
    expected = parameter.detach().double().clone()
    m = optimizer.state[parameter]["exp_avg"].double().clone()
    v = optimizer.state[parameter]["exp_avg_sq"].double().clone()
    for index in range(40):
        rate = 0.001 if index < 20 else 0.00017
        if fused:
            optimizer.param_groups[0]["lr"].fill_(rate)
        else:
            optimizer.param_groups[0]["lr"] = rate
        parameter.grad = torch.tensor([0.02, -0.03, 0.004], device="cuda") * (index + 1)
        nn.utils.clip_grad_norm_([parameter], 1.0)
        gradient = parameter.grad.double()
        m = 0.9 * m + 0.1 * gradient
        v = 0.999 * v + 0.001 * gradient.square()
        counter = index + 5
        expected -= rate * (m / (1 - 0.9**counter)) / ((v / (1 - 0.999**counter)).sqrt() + 1e-8)
        optimizer.step()
        # Fixed-gradient float32 rounding is bounded independently of capture.
        torch.testing.assert_close(parameter.double(), expected, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(optimizer.state[parameter]["exp_avg"].double(), m, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(optimizer.state[parameter]["exp_avg_sq"].double(), v, rtol=2e-6, atol=2e-7)
        assert optimizer.state[parameter]["step"].item() == counter


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("amp_dtype,rtol,atol", [(None, 2e-5, 2e-6), (torch.bfloat16, 5e-3, 5e-4)])
@pytest.mark.parametrize("n,cached", [(1024, True), (1023, False), (3, True)])
def test_cuda_fit_capture_lr_and_checkpoint(tmp_path, amp_dtype, rtol, atol, n, cached):
    """BF16 has separate explicit bounds; it never relaxes the FP32 comparison."""
    if amp_dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unsupported")
    torch.manual_seed(23)
    # Isolate capture from optimizer implementation: both execute fused Adam.
    # Ordinary-vs-fused roundoff is checked separately with shared gradients.
    a = make_learner(tmp_path / "eager", "cuda", True)
    b = make_learner(tmp_path / "graph", "cuda", True)
    # Larger observation width and 20 real steps per fit, still bounded test cost.
    a.critic = Critic(914, (256, 128), amp_dtype=amp_dtype).cuda()
    b.critic = copy.deepcopy(a.critic)
    a.opt_v = torch.optim.Adam(
        a.critic.parameters(), lr=torch.tensor(0.001, device="cuda"), fused=True, capturable=True
    )
    b.opt_v = torch.optim.Adam(
        b.critic.parameters(), lr=torch.tensor(0.001, device="cuda"), fused=True, capturable=True
    )
    x, y = torch.randn(n, 914, device="cuda"), torch.randn(n, device="cuda")
    a.critic.norm.update(x * 3 + 2)
    reference_fit(a, x, y, True)
    b.critic.load_state_dict(a.critic.state_dict())
    state = copy.deepcopy(a.opt_v.state_dict())
    state["param_groups"][0].update(fused=True, foreach=None, capturable=True, lr=torch.tensor(0.001, device="cuda"))
    b.opt_v.load_state_dict(state)
    z = b.critic.norm(x).detach()
    before = copy.deepcopy(b.opt_v.state_dict())
    model_before = copy.deepcopy(b.critic.state_dict())
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    # Capture must preserve both absent gradients and existing gradient storage.
    for index, p in enumerate(b.critic.parameters()):
        p.grad = torch.full_like(p, 0.25) if index % 2 else None
    grads_before = [(p.grad, p.grad.clone() if p.grad is not None else None) for p in b.critic.parameters()]
    graph = CriticFitGraph(b.critic, b.opt_v, z, y, 5, 4)
    for p, (original, saved) in zip(b.critic.parameters(), grads_before, strict=True):
        assert p.grad is original
        if saved is not None:
            torch.testing.assert_close(p.grad, saved, rtol=0, atol=0)
    for name, value in model_before.items():
        torch.testing.assert_close(value, b.critic.state_dict()[name], rtol=0, atol=0)
    for key, values in before["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(value, b.opt_v.state_dict()["state"][key][name], rtol=0, atol=0)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(gpu_rng, torch.cuda.get_rng_state())
    b._critic_fit_graph = graph
    lr_ptr = b.opt_v.param_groups[0]["lr"].data_ptr()
    for iteration in (8, 31):
        a.iteration = b.iteration = iteration
        a._apply_lr()
        b._apply_lr()
        assert b.opt_v.param_groups[0]["lr"].data_ptr() == lr_ptr
        rng = torch.cuda.get_rng_state()
        expected = reference_fit(a, x, y, True)
        expected_rng = torch.cuda.get_rng_state()
        next_expected = torch.rand(7, device="cuda")
        cpu_rng = torch.get_rng_state()
        torch.cuda.set_rng_state(rng)
        actual = b._critic_fit(x, y, b.critic.norm(x).detach() if cached else None)
        assert torch.equal(expected_rng, torch.cuda.get_rng_state())
        assert torch.equal(cpu_rng, torch.get_rng_state())
        assert torch.equal(next_expected, torch.rand(7, device="cuda"))
        torch.testing.assert_close(expected, actual, rtol=rtol, atol=atol)
        compare(a, b, rtol, atol)
        x, y = x.roll(1, 0) + 0.01, y.roll(1) - 0.02
    # Exercise both checkpoint execution modes without conflating an optimizer
    # kernel change with graph replay: state transfer is exact, continuation is
    # compared against eager using the DESTINATION optimizer implementation.
    for captured in (False, True):
        b.save(time.monotonic())
        ck = torch.load(b.output / "last.pt", map_location="cuda", weights_only=False)
        destination = make_learner(tmp_path / f"resume-{captured}", "cuda", captured)
        destination.critic = copy.deepcopy(b.critic)
        destination.opt_v = torch.optim.Adam(destination.critic.parameters(), lr=0.001)
        destination.load_checkpoint(ck)
        assert destination._critic_fit_graph is None
        compare(b, destination, 0, 0)
        group = destination.opt_v.param_groups[0]
        assert group["capturable"] == captured
        eager = copy.deepcopy(destination)
        rng = torch.cuda.get_rng_state()
        expected = reference_fit(eager, x, y, True)
        torch.cuda.set_rng_state(rng)
        actual = destination._critic_fit(x, y, destination.critic.norm(x).detach())
        torch.testing.assert_close(expected, actual, rtol=rtol, atol=atol)
        compare(eager, destination, rtol, atol)
        if not captured:
            # Ordinary -> graph migration retains every moment and counter.
            destination.save(time.monotonic())
            ordinary_ck = torch.load(destination.output / "last.pt", map_location="cuda", weights_only=False)
            b.load_checkpoint(ordinary_ck)
            assert b._critic_fit_graph is None
            compare(destination, b, 0, 0)
