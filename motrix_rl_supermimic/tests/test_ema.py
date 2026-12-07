# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Policy EMA contracts: averaging, checkpoint layout, and resume."""

import torch
from _helpers import ingest_toy_steps, make_toy
from _supermimic_toy import ToyEnvCfg
from _supermimic_toy import register as register_toy
from motrix_rl_supermimic.config import AgentCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.learner import Learner


def test_ema_averages_and_checkpoints(tmp_path):
    register_toy()
    torch.manual_seed(0)
    env = make_toy(num_envs=8, cfg=ToyEnvCfg(goal_frames=2))
    env.initialize()
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=32, pi_ema=0.995, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            iterations=6,
            buffer_steps=64,
            utd=0.5,
            horizon=4,
            wm_window=2,
            wm_batches=1,
            wm_batch=64,
            pi_batch=64,
            warmup_steps=8,
            wm_only_iters=2,
            critic_epochs=1,
            critic_minibatches=2,
            lr=3e-3,
            log_every=2,
            ckpt_every=6,
            amp="none",
            compile_wm_norms=False,
            compile_actor_kernel=False,
            compile_wm_kernel=False,
            cuda_graph_wm_loss=False,
            cuda_graph_actor_loss=False,
            cuda_graph_critic_step=False,
            overlap_wm=False,
        ),
    )
    learner = Learner(cfg, ImaginedTask(env.cfg.for_imagined(), "cpu"), env.num_envs, env.cfg.ctrl_dt, "cpu", tmp_path)
    assert learner.pi_avg is not None
    for live, averaged in zip(learner.pi.parameters(), learner.pi_avg.module.parameters()):
        torch.testing.assert_close(averaged, live)

    before = torch.cat([p.flatten() for p in learner.pi.parameters()])
    ingest_toy_steps(learner, env, 8)
    for _ in range(4):
        learner.wm_update()
    learner.policy_update()  # moves pi and updates the average

    after = torch.cat([p.flatten() for p in learner.pi.parameters()])
    avg = torch.cat([p.flatten() for p in learner.pi_avg.module.parameters()])
    assert not torch.allclose(before, after)
    # The average moves toward the live policy but is strictly between the two.
    moved = (avg - before).abs().max()
    live_moved = (after - before).abs().max()
    assert 0 < float(moved) <= float(live_moved) + 1e-6

    learner.iteration = cfg.trainer.iterations
    learner.save(0.0)
    ck = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    assert set(ck) >= {"pi", "pi_live", "pi_avg", "pi_avg_n_averaged"}
    live = torch.cat([p.flatten() for p in ck["pi_live"].values() if p.is_floating_point()])
    avg_ck = torch.cat([v.flatten() for k, v in ck["pi_avg"].items() if v.is_floating_point()])
    assert not torch.allclose(live[: avg_ck.numel()], avg_ck[: live.numel()])
    # 'pi' stores the live weights (the task-compatible layout); the average
    # lives under 'pi_avg' with its own counter.
    pi_ck = torch.cat([v.flatten() for v in ck["pi"].values() if v.is_floating_point()])
    torch.testing.assert_close(pi_ck, live)

    # Resume restores both the live policy and the EMA continuation state.
    fresh = Learner(
        cfg,
        ImaginedTask(env.cfg.for_imagined(), "cpu"),
        env.num_envs,
        env.cfg.ctrl_dt,
        "cpu",
        tmp_path / "fresh",
    )
    fresh.load_checkpoint(torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False))
    assert fresh.pi_avg is not None
    assert int(fresh.pi_avg.n_averaged) > 0
    for a, b in zip(learner.pi.parameters(), fresh.pi.parameters()):
        torch.testing.assert_close(a, b)


def test_ema_can_be_disabled(tmp_path):
    register_toy()
    env = make_toy(num_envs=4, cfg=ToyEnvCfg(goal_frames=2))
    env.initialize()
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=16, pi_ema=0.0, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            iterations=2,
            buffer_steps=32,
            utd=0.5,
            horizon=2,
            wm_window=2,
            wm_batches=1,
            wm_batch=16,
            pi_batch=16,
            warmup_steps=4,
            wm_only_iters=1,
            critic_epochs=1,
            critic_minibatches=1,
            log_every=1,
            ckpt_every=2,
            amp="none",
            compile_wm_norms=False,
            compile_actor_kernel=False,
            compile_wm_kernel=False,
            cuda_graph_wm_loss=False,
            cuda_graph_actor_loss=False,
            cuda_graph_critic_step=False,
            overlap_wm=False,
        ),
    )
    learner = Learner(cfg, ImaginedTask(env.cfg.for_imagined(), "cpu"), env.num_envs, env.cfg.ctrl_dt, "cpu", tmp_path)
    assert learner.pi_avg is None
    learner.save(0.0)
    ck = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False)
    assert "pi_avg" not in ck
