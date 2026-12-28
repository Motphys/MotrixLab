# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Learner update contracts using the async transition ingestion path."""

import copy
import time

import pytest
import torch
from _helpers import ReferenceContextCfg, ingest_toy_steps, make_toy, make_toy_task
from _supermimic_toy import ToyEnvCfg
from motrix_rl_supermimic.config import AgentCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.learner import Learner
from motrix_rl_supermimic.networks import PolicyBase
from motrix_rl_supermimic.transitions import Transitions


def test_positional_agent_config_preserves_residual_and_mirror_options():
    agent = AgentCfg(0, 32, 0.995, True, 1024, False, 0.0)
    assert agent.pi_ref_skip is False
    assert agent.wm_mirror == 0.0


def test_critic_history_is_rejected_at_assembly_boundary(tmp_path):
    from dataclasses import replace

    import pytest
    from _helpers import make_toy_task

    task = make_toy_task()
    task.heads.observation_spec = replace(
        task.heads.observation_spec,
        groups={
            **task.heads.observation_spec.groups,
            "value": replace(task.heads.observation_spec.value, history_length=2),
        },
    )
    with pytest.raises(ValueError, match="value history_length=1"):
        Learner(SuperMimicCfg(), task, 1, 0.02, "cpu", tmp_path)


def test_observe_consumes_selected_steps_and_advances_normalizers(tmp_path):
    """Only the supplied span enters replay and normalizer statistics."""
    torch.manual_seed(0)
    env = make_toy(num_envs=2, cfg=ToyEnvCfg(goal_frames=2))
    env.reset()
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=8, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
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
    steps, n = 5, env.num_envs
    views = {
        "s": torch.randn(steps, n, learner.task.world_state.size),
        "s1": torch.randn(steps, n, learner.task.world_state.size),
        "a": torch.randn(steps, n, 1),
        "a_prev": torch.randn(steps, n, 1),
        "xi": torch.zeros(steps, n, 0),
        "r": torch.randn(steps, n),
        "f": torch.zeros(steps, n, dtype=torch.long),
        "ep_step": torch.zeros(steps, n, dtype=torch.int32),
        "done": torch.zeros(steps, n, dtype=torch.bool),
        "obs": torch.randn(steps, n, 4),
        "goal": torch.randn(steps, n, 2),
    }
    span_reward = torch.stack(
        [
            learner.ingest_step(Transitions.from_dict({name: values[step] for name, values in views.items()}))
            for step in range(3)
        ]
    ).mean()

    assert learner.sim_steps == 3 * n
    for norm in (
        learner.pi.obs_norm,
        learner.pi.goal_norm,
        learner.wm.in_norm,
        learner.wm.out_norm,
        learner.wm.inc_norm,
    ):
        assert int(norm.count) == 3 * n
    assert learner.buffer.ptr == 3
    torch.testing.assert_close(learner.buffer.data["s"][2], views["s"][2])
    torch.testing.assert_close(learner.buffer.data["r"][2], views["r"][2])
    expected_span = views["r"][:3].mean() / learner.return_normalizer
    torch.testing.assert_close(span_reward, expected_span)


def test_toy_training_smoke(tmp_path):
    torch.manual_seed(0)
    env = make_toy(num_envs=8, cfg=ToyEnvCfg(goal_frames=2))
    env.reset()
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=32, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            iterations=30,
            buffer_steps=128,
            utd=0.5,
            horizon=4,
            wm_window=2,
            wm_batches=2,
            wm_batch=64,
            pi_batch=64,
            warmup_steps=8,
            wm_only_iters=2,
            critic_epochs=1,
            critic_minibatches=2,
            lr=3e-3,
            log_every=10,
            ckpt_every=15,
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
    env.reset()
    learner = Learner(cfg, ImaginedTask(env.cfg.for_imagined(), "cpu"), env.num_envs, env.cfg.ctrl_dt, "cpu", tmp_path)
    # Async ingestion is the only test feeder; WM loss must decrease.
    ingest_toy_steps(learner, env, 64)
    wm_losses = [learner.wm_update() for _ in range(60)]
    assert wm_losses[-1] < wm_losses[0]

    # Direct updates cover policy/critic finiteness without a sync train loop.
    learner._apply_lr()
    policy = learner.policy_update()
    assert all(torch.isfinite(torch.as_tensor(value)) for value in policy)
    learner.iteration = cfg.trainer.iterations
    learner.save(time.monotonic())
    assert (tmp_path / "last.pt").exists()

    # Resume path round-trips module weights.
    fresh = Learner(
        cfg,
        ImaginedTask(env.cfg.for_imagined(), "cpu"),
        env.num_envs,
        env.cfg.ctrl_dt,
        "cpu",
        tmp_path / "fresh",
    )
    fresh.load_checkpoint(torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=False))
    assert fresh.iteration == learner.iteration
    for key in ("wm", "pi", "critic"):
        for a, b in zip(getattr(learner, key).parameters(), getattr(fresh, key).parameters()):
            torch.testing.assert_close(a, b)


def test_cached_critic_matches_uncached_updates(tmp_path):
    """Caching normalized features preserves losses and optimizer updates."""
    torch.manual_seed(17)
    env = make_toy(num_envs=4, cfg=ToyEnvCfg(goal_frames=2))
    env.reset()
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=16, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            buffer_steps=16,
            horizon=2,
            wm_window=2,
            wm_batch=8,
            pi_batch=8,
            critic_epochs=2,
            critic_minibatches=2,
            cache_critic_features=False,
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
    ingest_toy_steps(learner, env, 8)
    learner.wm_update()
    cached = copy.deepcopy(learner)
    cached.cfg.trainer.cache_critic_features = True
    rng = torch.get_rng_state()
    expected = learner.policy_update()
    torch.set_rng_state(rng)
    actual = cached.policy_update()
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)
    for model in ("pi", "critic"):
        for a, e in zip(getattr(cached, model).parameters(), getattr(learner, model).parameters()):
            torch.testing.assert_close(a, e)


class _SagittalMirror:
    """Reflect physical vectors and a signed joint across the sagittal plane."""

    def state(self, state: torch.Tensor) -> torch.Tensor:
        return -state

    def action(self, action: torch.Tensor) -> torch.Tensor:
        return -action

    def context(self, context: torch.Tensor) -> torch.Tensor:
        return -context


def test_mirror_augmentation_reflects_only_selected_windows(tmp_path) -> None:
    task = make_toy_task(cfg=ToyEnvCfg(world_model_context={"reference": ReferenceContextCfg()}))
    task.imagination.mirror = _SagittalMirror()
    learner = Learner(
        SuperMimicCfg(
            agent=AgentCfg(hidden=8, wm_mirror=0.5, wm_hidden=0, pi_ref_skip=False),
            trainer=TrainerCfg(
                amp="none",
                compile_wm_norms=False,
                compile_actor_kernel=False,
                compile_wm_kernel=False,
                cuda_graph_wm_loss=False,
                cuda_graph_actor_loss=False,
                cuda_graph_critic_step=False,
                overlap_wm=False,
            ),
        ),
        task,
        1,
        0.02,
        "cpu",
        tmp_path,
    )
    state = torch.randn(4, 2, task.world_state.size)
    batch = {
        "s": state,
        "s1": state.clone(),
        "a": torch.randn(4, 2, 1),
        "xi": torch.randn(4, 2, 1),
        "mask": torch.ones(4, 2),
    }
    before = {key: value.clone() for key, value in batch.items()}
    result = learner._mirror_windows(batch, 2)
    for key in ("s", "s1"):
        torch.testing.assert_close(result[key][:2], -batch[key][:2])
    for key in ("a", "xi"):
        torch.testing.assert_close(result[key][:2], -batch[key][:2])
    for key in batch:
        torch.testing.assert_close(result[key][2:], batch[key][2:])
        torch.testing.assert_close(batch[key], before[key])
    restored = learner._mirror_windows(result, 2)
    for key in batch:
        torch.testing.assert_close(restored[key], batch[key])


def test_world_model_mirror_requires_task_capability(tmp_path) -> None:
    with pytest.raises(ValueError, match="wm_mirror requires.*mirror"):
        Learner(
            SuperMimicCfg(
                agent=AgentCfg(hidden=8, wm_mirror=0.5, wm_hidden=0, pi_ref_skip=False),
                trainer=TrainerCfg(
                    amp="none",
                    compile_wm_norms=False,
                    compile_actor_kernel=False,
                    compile_wm_kernel=False,
                    cuda_graph_wm_loss=False,
                    cuda_graph_actor_loss=False,
                    cuda_graph_critic_step=False,
                    overlap_wm=False,
                ),
            ),
            make_toy_task(),
            1,
            0.02,
            "cpu",
            tmp_path,
        )


@pytest.mark.parametrize("normalizer", [None, 0.5])
@pytest.mark.parametrize("metadata", [{}, {"task": "tracking", "clip": 7, "physics_dt": 0.01}])
def test_extension_data_controls_return_scale_and_checkpoint_metadata(tmp_path, normalizer, metadata) -> None:
    task = make_toy_task()
    task.imagination.return_normalizer = normalizer
    task.imagination.evaluation_metadata.update(metadata)
    # Every independently assembled task owns its mutable metadata.
    other_task = make_toy_task()
    assert other_task.imagination.evaluation_metadata == {}
    learner = Learner(
        SuperMimicCfg(
            agent=AgentCfg(hidden=8, wm_hidden=0, pi_ref_skip=False, wm_mirror=0.0),
            trainer=TrainerCfg(
                amp="none",
                compile_wm_norms=False,
                compile_actor_kernel=False,
                compile_wm_kernel=False,
                cuda_graph_wm_loss=False,
                cuda_graph_actor_loss=False,
                cuda_graph_critic_step=False,
                overlap_wm=False,
            ),
        ),
        task,
        1,
        0.02,
        "cpu",
        tmp_path,
    )
    assert learner.return_normalizer == (0.02 if normalizer is None else normalizer)
    learner.save(0.0)
    for name in ("last.pt", "policy_0000000.pt"):
        checkpoint = torch.load(tmp_path / name, map_location="cpu", weights_only=False)
        if metadata:
            assert checkpoint["args"].items() >= metadata.items()
            assert checkpoint["args"]["hidden"] == learner.cfg.agent.hidden
            assert checkpoint["args"]["hist"] == task.heads.observation_spec.policy.history_length
            assert checkpoint["args"]["goal_frames"] == task.heads.goal_frames
        else:
            assert "args" not in checkpoint


class _AuxBufferPolicy(PolicyBase):
    def __init__(self, obs_dim: int, goal_dim: int, action_dim: int, hist: int) -> None:
        super().__init__(obs_dim, goal_dim)
        self.dec = torch.nn.Linear(obs_dim * hist + goal_dim, action_dim)
        self.aux_param = torch.nn.Parameter(torch.tensor([0.5, -0.25]))
        self.register_buffer("index_table", torch.tensor([3, 7], dtype=torch.long))

    def encode_goal(self, goal: torch.Tensor) -> torch.Tensor:
        return self.goal_norm(goal)

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        z: torch.Tensor | None = None,
        latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del latent
        g = self.encode_goal(goal) if z is None else z
        return torch.tanh(self.dec(torch.cat((self.obs_norm(obs_hist).flatten(-2), g), -1)))

    def forward_with_aux(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        z: torch.Tensor | None = None,
        latent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self(obs_hist, goal, z, latent), 0.2 * self.aux_param.square().sum()


def _make_state_dependent_aux_cfg():
    from _supermimic_toy import TARGETS, ToyImaginationCfg, ToyImaginationTerm

    from motrix_env_core.config import configclass
    from motrix_env_core.manager.context import BuildContext, ManagerContext
    from motrix_env_core.manager.observations import ObservationTermCfg, ObsTerm
    from motrix_env_core.observations import ObservationGroupSpec
    from motrix_env_core.sim.read import DofPositionQuery

    @configclass
    class _RelativeGoalCfg(ObservationTermCfg):
        def __call__(self, ctx: BuildContext) -> ObsTerm:
            targets = ctx.commands["reference"].targets

            def observe(runtime: ManagerContext, position: torch.Tensor) -> torch.Tensor:
                target = targets[runtime.commands["reference"].frame % len(TARGETS)][:, None]
                return target - position

            return ObsTerm(observe, DofPositionQuery())

    @configclass
    class _RelativeImaginationCfg(ToyImaginationCfg):
        def __call__(self, ctx: BuildContext) -> ToyImaginationTerm:
            return ToyImaginationTerm(state_dependent_goal=True)

    @configclass
    class _RelativeToyCfg(ToyEnvCfg):
        goal_frames: int = 1
        imagination: ToyImaginationCfg = _RelativeImaginationCfg()

        def __post_init__(self) -> None:
            super().__post_init__()
            self.observations["goal"] = {"relative": _RelativeGoalCfg()}

        def build_policy(
            self,
            agent: AgentCfg,
            policy: ObservationGroupSpec,
            goal_dim: int,
            action_dim: int,
            amp_dtype: torch.dtype | None,
        ) -> PolicyBase:
            del agent, amp_dtype
            return _AuxBufferPolicy(policy.frame_space.shape[0], goal_dim, action_dim, policy.history_length)

    return _RelativeToyCfg()


def test_state_dependent_goal_aux_loss_and_nonfloat_ema(tmp_path) -> None:
    torch.manual_seed(3)
    env_cfg = _make_state_dependent_aux_cfg()
    env = make_toy(num_envs=4, cfg=env_cfg.for_collection())
    env.reset()
    cfg = SuperMimicCfg(
        agent=AgentCfg(hidden=8, wm_hidden=8, pi_ema=0.9, pi_ref_skip=False, wm_mirror=0.0),
        trainer=TrainerCfg(
            pi_opt="adam",
            buffer_steps=16,
            horizon=3,
            wm_window=2,
            wm_batch=4,
            pi_batch=4,
            lr=1e-2,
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
    task = make_toy_task(cfg=env_cfg)
    learner = Learner(cfg, task, env.num_envs, env.cfg.ctrl_dt, "cpu", tmp_path)
    with torch.no_grad():
        # Give the world model nonzero weights so predicted positions move across steps.
        for p in learner.wm.net.parameters():
            p.uniform_(-0.2, 0.2)
    ingest_toy_steps(learner, env, 8)

    # Verify per-step relative goals reflect predicted state movement during rollout.
    initial = torch.tensor([[0.0, 0.2], [1.0, -0.3]])
    xi = torch.zeros(2, 0)
    frame = torch.zeros(2, dtype=torch.long)
    previous = torch.zeros(2, 1)
    obs = torch.zeros(2, 2, task.heads.observation_dim)
    ctx0 = task.contexts.policy_context(task.world_state.unpack(initial), frame, xi, previous, previous)
    goal0 = task.heads.goal(ctx0).unsqueeze(0)
    update = learner.actor(initial, xi, frame, previous, obs, goal0)
    # In ToyEnvCfg, critic observation starts with position (col 0) and ends with goal (last col).
    predicted_positions = update.critic_features[:, :, 0]
    evaluated_goals = update.critic_features[:, :, -1]
    step_targets = torch.tensor([0.0, 0.5, -0.5, 1.0])[:, None].expand(-1, 2)
    torch.testing.assert_close(evaluated_goals, step_targets - predicted_positions)

    # Verify auxiliary loss drives aux_param and non-float buffers copy cleanly under EMA.
    aux_before = learner.pi.aux_param.detach().clone()
    learner._apply_lr()
    learner.policy_update()
    assert not torch.allclose(learner.pi.aux_param, aux_before)

    learner.pi.index_table.copy_(torch.tensor([11, 13], dtype=torch.long))
    learner.policy_update()
    assert torch.equal(learner.pi_avg.module.index_table, torch.tensor([11, 13], dtype=torch.long))
    assert not torch.allclose(learner.pi_avg.module.aux_param, learner.pi.aux_param)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_state_dependent_goal_and_aux_loss_match_cuda_actor_graph() -> None:
    from motrix_rl_supermimic.actor import ActorLoss, ActorModels
    from motrix_rl_supermimic.actor_graph import ActorLossGraph
    from motrix_rl_supermimic.networks import Critic, WorldModel

    torch.manual_seed(11)
    env_cfg = _make_state_dependent_aux_cfg()
    task = make_toy_task("cuda", cfg=env_cfg)
    cfg = TrainerCfg(horizon=2, pi_batch=4, cuda_graph_actor_loss=True, compile_actor_kernel=True)
    pi = env_cfg.build_policy(
        AgentCfg(),
        task.heads.observation_spec.policy,
        task.heads.goal_dim,
        task.heads.action_dim,
        None,
    ).cuda()
    wm = WorldModel(task.world_state, task.dynamics_context_dim, hidden=(8,), action_dim=task.heads.action_dim).cuda()
    critic = Critic(task.heads.critic_observation_dim + task.heads.goal_dim, hidden=(8,)).cuda()
    wm.requires_grad_(False)
    critic.requires_grad_(False)
    models = ActorModels(wm, critic)

    state = torch.zeros(4, task.world_state.size, device="cuda")
    xi = torch.zeros(4, 0, device="cuda")
    frame = torch.zeros(4, dtype=torch.long, device="cuda")
    previous = torch.zeros(4, task.heads.action_dim, device="cuda")
    obs = torch.randn(4, task.heads.observation_spec.policy.history_length, task.heads.observation_dim, device="cuda")
    goals = torch.randn(1, 4, task.heads.goal_dim, device="cuda")
    args = (state, xi, frame, previous, obs, goals)

    direct_pi = copy.deepcopy(pi)
    direct = ActorLoss(direct_pi, models, task, TrainerCfg(horizon=2, pi_batch=4))
    graph = ActorLossGraph(pi, models, task, cfg, nonfinite=torch.zeros((), device="cuda"))

    torch.cuda.manual_seed(19)
    expected = direct(*args)
    expected.loss.backward()
    torch.nn.utils.clip_grad_norm_(direct_pi.parameters(), 1.0)
    torch.nn.utils.clip_grad_value_(direct_pi.parameters(), 0.1)

    torch.cuda.manual_seed(19)
    actual = graph(*args)
    graph.backward(actual.loss)

    torch.testing.assert_close(actual.loss, expected.loss)
    assert pi.aux_param.grad is not None and pi.aux_param.grad.abs().sum() > 0
    for p_graph, p_direct in zip(pi.parameters(), direct_pi.parameters(), strict=True):
        torch.testing.assert_close(p_graph.grad, p_direct.grad)
