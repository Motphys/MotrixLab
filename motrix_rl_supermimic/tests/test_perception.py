# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Named sensor fields across collection, masked dynamics, imagination and restore."""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from _helpers import ingest_toy_steps, make_toy, make_toy_task
from _supermimic_toy import POSITION, ToyEnvCfg, ToyImaginationCfg, ToyImaginationTerm
from _supermimic_toy import register as register_toy
from motrix_rl_supermimic.collector_inputs import CollectorInputs
from motrix_rl_supermimic.config import AgentCfg, PerceptionTrainerCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.env import SuperMimicEnv
from motrix_rl_supermimic.imagination import ContextProbe, bind_dynamics_probe
from motrix_rl_supermimic.learner import Learner
from motrix_rl_supermimic.networks import PolicyBase, WorldModel, mlp
from motrix_rl_supermimic.perception import PerceptionCfg, PerceptionEncoder, PerceptionModel, Raw, sensor_frames
from motrix_rl_supermimic.trainer import SuperMimicTrainer
from motrix_rl_supermimic.transitions import Transitions
from motrix_rl_supermimic.wm_graph import FlattenFullLoss, WMLossGraph
from motrix_rl_supermimic.world_context import WorldContextTerm, WorldContextTermCfg
from motrix_rl_supermimic.world_state import BernoulliState, EuclideanState, StateTerm, WorldStateManager

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import ManagerObservationGroupCfg, ObservationTermCfg, ObsTerm
from motrix_env_core.registry import EnvBuildSpec
from motrix_env_core.sim.read import SimDataQuery
from motrix_rl.contracts import TrainerContext
from motrix_rl.transport.schema import TransitionField


def _image(position: torch.Tensor, offset: float) -> torch.Tensor:
    return (position.sigmoid() + offset).expand(-1, 15)


@configclass
class _ImageTerm(ObservationTermCfg):
    offset: float = 0.0

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        def observe(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
            return _image(position, self.offset)

        return ObsTerm(observe, POSITION)


class _RangeEncoder(PerceptionEncoder):
    def __init__(self, latent_dim: int) -> None:
        super().__init__(latent_dim)
        self.projection = torch.nn.Linear(15, latent_dim)

    def forward(self, raw: Raw) -> torch.Tensor:
        return self.projection(raw["range"].float().flatten(-3))


class _RangeModel(PerceptionModel):
    """Small auxiliary objective independent of the task's actor architecture."""

    def __init__(self, latent_dim: int, needs_window_inputs: bool) -> None:
        super().__init__(_RangeEncoder(latent_dim))
        self.needs_window_inputs = needs_window_inputs
        self.decoder = torch.nn.Linear(latent_dim, 15)

    def backward_representation(self, batch: Raw, *, autocast_dtype: torch.dtype | None) -> torch.Tensor:
        prefix = "" if self.needs_window_inputs else "next_"
        frames = batch[prefix + "range"].flatten(0, 1)
        targets = batch[prefix + "clean"].flatten(0, 1)
        mask = batch["mask"].flatten()
        with torch.autocast("cuda", dtype=autocast_dtype, enabled=frames.is_cuda and autocast_dtype is not None):
            prediction = self.decoder(self.encoder({"range": frames}))
        loss = ((prediction.float() - targets.flatten(1)).square().mean(1) * mask).sum() / mask.sum().clamp_min(1)
        loss.backward()
        return loss.detach()


@configclass
class _Depth(PerceptionCfg):
    needs_window_inputs: bool = False
    queries: tuple[SimDataQuery, ...] = (POSITION,)

    @property
    def storage_fields(self) -> tuple[TransitionField, ...]:
        return tuple(TransitionField(k, (1, 3, 5), torch.float16) for k in ("range", "clean"))

    @property
    def inference_fields(self) -> tuple[str, ...]:
        return ("range",)

    def build_model(self, latent_dim: int) -> PerceptionModel:
        return _RangeModel(latent_dim, self.needs_window_inputs)

    def capture_rows(
        self, sim_views: Mapping[SimDataQuery, torch.Tensor], env_ids: torch.Tensor
    ) -> Mapping[str, torch.Tensor]:
        position = sim_views[POSITION][env_ids]
        return {k: _image(position, offset).reshape(-1, 1, 3, 5) for k, offset in (("range", 0.1), ("clean", 0.0))}


@configclass
class _Frozen(_Depth):
    def build_model(self, latent_dim: int) -> PerceptionModel:
        return PerceptionModel(_RangeEncoder(latent_dim).requires_grad_(False))


class _SensorPolicy(PolicyBase):
    def __init__(self, policy, goal_dim, action_dim, latent_dim):
        super().__init__(policy.frame_space.shape[0], goal_dim)
        width = policy.history_length * policy.frame_space.shape[0] + goal_dim + latent_dim
        self.actor = mlp(width, [16, 16], action_dim)
        self.muon_mlps = (self.actor,)

    def encode_goal(self, goal):
        return self.goal_norm(goal)

    def forward(self, obs_hist, goal, z=None, latent=None):
        command = self.encode_goal(goal) if z is None else z
        return self.actor(torch.cat((self.obs_norm(obs_hist).flatten(-2), command, latent), -1))


@configclass
class _Sensors(ToyEnvCfg):
    perception: _Depth = _Depth()

    def build_policy(self, agent, policy, goal_dim, action_dim, amp_dtype):
        return _SensorPolicy(policy, goal_dim, action_dim, agent.perception_latent_dim)

    def __post_init__(self) -> None:
        super().__post_init__()
        for k, offset in (("range", 0.1), ("clean", 0.0)):
            self.observations[k] = ManagerObservationGroupCfg(
                history_length=1, terms={"image": _ImageTerm(offset=offset)}
            )


def _config() -> SuperMimicCfg:
    return SuperMimicCfg(
        agent=AgentCfg(hidden=16, wm_hidden=16, perception_latent_dim=7, pi_ref_skip=False, wm_mirror=0),
        trainer=TrainerCfg(
            buffer_steps=16,
            horizon=2,
            wm_window=2,
            wm_batch=4,
            pi_batch=4,
            wm_batches=1,
            wm_opt="adam",
            critic_epochs=1,
            critic_minibatches=1,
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


def test_owned_terminal_and_truncation_frames() -> None:
    cfg = _Sensors()
    cfg.max_episode_seconds = cfg.ctrl_dt * 2
    env = make_toy(3, cfg.for_collection())
    env.reset()
    env.step(torch.zeros(3, 1))
    env.state.episode_steps[0] = 0
    env.state.episode_steps[2] = 0
    env.sim.position[2] = 3.0
    result = env.step(torch.tensor([[0.1], [0.2], [0.3]]))
    assert result.terminated.tolist() == [False, False, True]
    assert result.truncated.tolist() == [False, True, False]
    transition = env.snapshot_transition(result)
    env.step(torch.ones(3, 1))
    for key, offset in (("range", 0.1), ("clean", 0.0)):
        torch.testing.assert_close(transition["next_" + key].flatten(1), _image(transition["s1"][:, :1], offset).half())


@pytest.mark.parametrize("joint,mode", [(False, "ema"), (True, "running"), (False, "none")])
def test_training_and_resume(tmp_path: Path, joint: bool, mode: str) -> None:
    torch.manual_seed(1)
    cfg = _Sensors(goal_frames=2)
    env = make_toy(4, cfg.for_collection())
    env.reset()
    config = _config()
    config.trainer.perception = PerceptionTrainerCfg(joint_optimizer=joint, latent_norm=mode)
    config.trainer.save_ema_policy = True
    config.trainer.iterations = 1
    task = make_toy_task(cfg=cfg)
    learner = Learner(config, task, 4, cfg.ctrl_dt, "cpu", tmp_path)
    ingest_toy_steps(learner, env, 8)
    before = deepcopy(learner.perception.encoder.state_dict())
    loss, policy = learner.train_iteration()
    assert all(torch.isfinite(value) for value in (loss, *policy))
    assert any(not torch.equal(p, before[k]) for k, p in learner.perception.encoder.state_dict().items())
    learner.save(0.0)
    policy = torch.load(tmp_path / "policy_ema.pt", weights_only=False)
    torch.testing.assert_close(policy["perception_encoder"], learner.perception.encoder.state_dict())
    torch.testing.assert_close(policy["pi"], learner.pi_avg.module.state_dict())
    restored = Learner(config, task, 4, cfg.ctrl_dt, "cpu", tmp_path)
    checkpoint = torch.load(tmp_path / "last.pt", weights_only=False)
    restored.load_checkpoint(checkpoint)
    # Replay rewarms on resume. Give both learners identical replay and sampling RNG.
    restored.buffer = deepcopy(learner.buffer)
    rng = torch.get_rng_state()
    expected = learner.train_iteration()
    torch.set_rng_state(rng)
    torch.testing.assert_close(restored.train_iteration(), expected)
    for name in ("perception", "wm", "pi", "opt_wm"):
        torch.testing.assert_close(getattr(restored, name).state_dict(), getattr(learner, name).state_dict())
    assert learner.pi.obs_norm.mean.numel() == task.heads.observation_dim


def test_sensor_targets_preserve_batch_and_window() -> None:
    cfg = _Depth()
    model = cfg.build_model(7)
    frames = torch.randn(2, 3, 1, 3, 5).half()
    codes = model.encode_targets({"range": frames})
    assert codes.shape == (2, 3, 7) and not codes.requires_grad
    torch.testing.assert_close(codes[:, -1], model.encoder({"range": frames[:, -1]}))


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_only_inference_fields_cross_to_collector_device() -> None:
    cfg = _Depth()
    transfer = CollectorInputs(2, 4, 1, torch.device("cuda"), inference_fields=cfg.inference_layout)
    frames = torch.randn(2, 1, 3, 5).half()
    raw = sensor_frames({"range": frames, "clean": torch.empty_like(frames)}, cfg.inference_layout)
    assert set(raw) == {"range"}
    result = transfer.transfer(torch.zeros(2, 4), torch.zeros(2, 1), torch.zeros(2, dtype=torch.bool), perception=raw)
    assert set(result.perception) == {"range"}
    torch.testing.assert_close(result.perception["range"].cpu(), frames)
    transfer.finish()


def test_decoder_free_frozen_encoder_trains_dynamics(tmp_path: Path) -> None:
    cfg = _Sensors(goal_frames=2, perception=_Frozen())
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(_config(), make_toy_task(cfg=cfg), 4, cfg.ctrl_dt, "cpu", tmp_path)
    ingest_toy_steps(learner, env, 8)
    before = deepcopy(learner.perception.state_dict())
    wm = learner.wm.net[-1].weight.clone()
    loss, policy = learner.train_iteration()
    assert all(torch.isfinite(v) for v in (loss, *policy))
    assert not torch.equal(wm, learner.wm.net[-1].weight)
    torch.testing.assert_close(before, learner.perception.state_dict())


class _BatchEncoder(PerceptionEncoder):
    def __init__(self, latent_dim: int) -> None:
        super().__init__(latent_dim)
        self.norm = torch.nn.BatchNorm1d(15)
        self.projection = torch.nn.Linear(15, latent_dim)
        self.frozen_dropout = torch.nn.Dropout().eval()

    def forward(self, raw: Mapping[str, torch.Tensor]) -> torch.Tensor:
        frames = raw["range"].float().flatten(-3)
        values = self.norm(frames.reshape(-1, 15))
        return 100 * self.projection(self.frozen_dropout(values)).reshape(*frames.shape[:-1], self.latent_dim)


@configclass
class _BatchSensors(_Depth):
    def build_model(self, latent_dim: int) -> PerceptionModel:
        return PerceptionModel(_BatchEncoder(latent_dim))


def test_decoder_free_training_clips_gradients_and_owns_batch_norm_updates(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = _Sensors(goal_frames=2, perception=_BatchSensors())
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(_config(), make_toy_task(cfg=cfg), 4, cfg.ctrl_dt, "cpu", tmp_path)
    encoder = learner.perception.encoder
    ingest_toy_steps(learner, env, 8)
    assert encoder.norm.num_batches_tracked.item() == 0
    learner.policy_update()
    assert encoder.norm.num_batches_tracked.item() == 0

    learner.wm_update()
    # Only the differentiable initial code trains BatchNorm. Successor targets use inference statistics.
    assert encoder.norm.num_batches_tracked.item() == 1
    assert encoder.norm.training and not encoder.frozen_dropout.training
    grads = torch.cat([p.grad.flatten() for p in encoder.parameters()])
    torch.testing.assert_close(grads.norm(), torch.ones(()))


@pytest.mark.parametrize("latent_dim", [0, 2])
def test_binary_blocks_have_independent_losses_and_biases(latent_dim: int) -> None:
    reps = (
        BernoulliState(1, loss_weight=0.25, initial_logit=-1),
        EuclideanState(2),
        BernoulliState(1, initial_logit=2),
    )
    world = WorldStateManager({str(i): StateTerm(lambda x: x, representation=rep) for i, rep in enumerate(reps)})
    wm = WorldModel(world, 0, hidden=(8,), action_dim=1, latent_dim=latent_dim)
    wm.out_norm.mean.fill_(5)
    wm.out_norm.mean[1:3].zero_()
    initial = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    codes = (torch.zeros(1, 2), torch.zeros(1, 1, 2)) if latent_dim else ()
    loss = FlattenFullLoss(wm, world.error_floor("cpu"), 1, 1, lambda x: x)(
        initial, torch.zeros(1, 1, 1), torch.empty(1, 1, 0), initial[:, None], torch.ones(1, 1), *codes
    )
    logits = torch.tensor([-1.0, 2.0])
    stepped, _, _ = wm.transition(
        world.unpack(initial), torch.zeros(1, 1), torch.empty(1, 0), codes[0] if codes else None
    )
    torch.testing.assert_close(world.pack(stepped)[0, [0, 3]], logits.sigmoid())
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, initial[0, [0, 3]], reduction="none")
    torch.testing.assert_close(loss, expected @ torch.tensor([0.25, 1.0]))
    loss.backward()
    assert wm.net[-1].bias.grad[0] < 0 < wm.net[-1].bias.grad[3]


@configclass
class _Derived(ToyImaginationCfg):
    def __call__(self, ctx: BuildContext) -> ToyImaginationTerm:
        return ToyImaginationTerm(
            dynamics_probes=(lambda s: s["joint"][..., :1].square(), lambda s: s["joint"][..., 1:] * 3)
        )


def test_nonvisual_conditioning_and_perception_option_guard(tmp_path: Path) -> None:
    cfg = ToyEnvCfg(goal_frames=2, imagination=_Derived())
    config = _config()
    env = make_toy(4, cfg.for_collection())
    env.reset()
    task = make_toy_task(cfg=cfg)
    learner = Learner(config, task, 4, cfg.ctrl_dt, "cpu", tmp_path)
    ingest_toy_steps(learner, env, 8)
    loss, policy = learner.train_iteration()
    assert all(torch.isfinite(v) for v in (loss, *policy))
    state = torch.tensor([[2.0, -1.0]], requires_grad=True)
    inputs = learner.wm.inputs(state, torch.zeros(1, task.heads.action_dim), torch.zeros(1, task.world_context.size))
    torch.testing.assert_close(inputs[:, -2:], torch.tensor([[4.0, -3.0]]))
    inputs[:, -2:].sum().backward()
    torch.testing.assert_close(state.grad, torch.tensor([[4.0, 3.0]]))
    bad = deepcopy(config)
    bad.trainer.perception.joint_optimizer = True
    with pytest.raises(ValueError, match="perception"):
        Learner(bad, task, 4, cfg.ctrl_dt, "cpu", tmp_path)


@configclass
class _EpisodeLayoutContextCfg(WorldContextTermCfg):
    dynamics: bool = False
    value: float = 3.0

    def __call__(self, ctx: BuildContext) -> WorldContextTerm:
        def capture(runtime: ManagerContext, out: torch.Tensor) -> None:
            del runtime
            out.fill_(self.value)

        return WorldContextTerm(1, capture, (0.0,), (1.0,), dynamics=self.dynamics)


@configclass
class _ContextDerived(ToyImaginationCfg):
    def __call__(self, ctx: BuildContext) -> ToyImaginationTerm:
        return ToyImaginationTerm(
            dynamics_probes=(
                lambda s: s["joint"][..., :1].square(),
                ContextProbe(lambda s, context: s["joint"][..., 1:] * context[..., :1]),
            )
        )


def test_context_dynamics_probes_and_episode_only_context(tmp_path: Path) -> None:
    cfg = ToyEnvCfg(
        goal_frames=2,
        imagination=_ContextDerived(),
        world_model_context={
            "layout": _EpisodeLayoutContextCfg(dynamics=False, value=3.0),
            "sim": _EpisodeLayoutContextCfg(dynamics=True, value=5.0),
        },
    )
    config = _config()
    env = make_toy(4, cfg.for_collection())
    env.reset()
    task = make_toy_task(cfg=cfg)
    assert task.world_context.size == 2
    assert task.world_context.dynamics_size == 1
    assert task.dynamics_context_dim == 1 + 2
    learner = Learner(config, task, 4, cfg.ctrl_dt, "cpu", tmp_path)
    ingest_toy_steps(learner, env, 8)
    loss, policy = learner.train_iteration()
    assert all(torch.isfinite(v) for v in (loss, *policy))

    state = torch.tensor([[2.0, -1.0]], requires_grad=True)
    context = torch.tensor([[3.0, 5.0]])
    inputs = learner.wm.inputs(state, torch.zeros(1, task.heads.action_dim), context)
    # Only the dynamics=True column (5.0) plus the two probes (4.0, -3.0) follow state+action.
    torch.testing.assert_close(inputs[:, -3:], torch.tensor([[5.0, 4.0, -3.0]]))
    inputs[:, -2:].sum().backward()
    torch.testing.assert_close(state.grad, torch.tensor([[4.0, 3.0]]))

    class _SingleArgModule(torch.nn.Module):
        def forward(self, s: Mapping[str, torch.Tensor]) -> torch.Tensor:
            return s["joint"][..., :1] + 1.0

    class _ContextModule(torch.nn.Module):
        def forward(self, s: Mapping[str, torch.Tensor], ctx: torch.Tensor) -> torch.Tensor:
            return s["joint"][..., :1] + ctx[..., :1]

    def _default_arg_probe(s: Mapping[str, torch.Tensor], scale: float = 2.0) -> torch.Tensor:
        return s["joint"][..., :1] * scale

    def _optional_context_probe(s: Mapping[str, torch.Tensor], ctx: torch.Tensor | None = None) -> torch.Tensor:
        x = s["joint"][..., :1]
        return x if ctx is None else x * ctx[..., :1]

    unpacked = task.world_state.unpack(state.detach())
    other_context = torch.tensor([[5.0, 5.0]])
    torch.testing.assert_close(bind_dynamics_probe(_SingleArgModule())(unpacked, context), torch.tensor([[3.0]]))
    torch.testing.assert_close(
        bind_dynamics_probe(ContextProbe(_ContextModule()))(unpacked, context), torch.tensor([[5.0]])
    )
    torch.testing.assert_close(bind_dynamics_probe(_default_arg_probe)(unpacked, context), torch.tensor([[4.0]]))
    torch.testing.assert_close(bind_dynamics_probe(_default_arg_probe)(unpacked, other_context), torch.tensor([[4.0]]))

    bound_optional = bind_dynamics_probe(ContextProbe(_optional_context_probe))
    torch.testing.assert_close(bound_optional(unpacked, context), torch.tensor([[6.0]]))
    torch.testing.assert_close(bound_optional(unpacked, other_context), torch.tensor([[10.0]]))


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["ema", "running"])
def test_perception_compiled_graph_replay_with_overlap(tmp_path: Path, mode: str) -> None:
    cfg = _Sensors(goal_frames=2, perception=_Depth())
    config = _config()
    t = config.trainer
    t.amp = "bf16"
    t.cuda_graph_wm_loss = t.cuda_graph_actor_loss = t.cuda_graph_critic_step = True
    t.compile_wm_kernel = t.compile_actor_kernel = t.compile_wm_norms = t.overlap_wm = True
    t.perception = PerceptionTrainerCfg(
        joint_optimizer=True,
        latent_norm=mode,
        normalize_latent_loss=True,
        compile_targets=True,
    )
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(config, make_toy_task("cuda", cfg=cfg), 4, cfg.ctrl_dt, "cuda", tmp_path)
    ingest_toy_steps(learner, env, 8)
    for _ in range(2):
        loss, policy = learner.train_iteration()
        assert all(torch.isfinite(v) for v in (loss, *policy))
    assert learner.pi.obs_norm.count.item() == 32
    assert not learner.imag_encoder.training
    if mode == "running":
        live = learner.wm_imag.latent.running
        snapshot = learner.actor.capture.module.models.wm.latent.running
        address = snapshot.mean.data_ptr()
        assert address != live.mean.data_ptr()
        live.mean.add_(1)
        assert not torch.equal(snapshot.mean, live.mean)
        learner.actor.capture.norms.sync()
        torch.testing.assert_close(snapshot.mean, live.mean)
        assert snapshot.mean.data_ptr() == address


def test_buffer_only_pretrained_encoder_snapshot_roundtrip() -> None:
    from motrix_rl_supermimic.transport import EncoderPublication

    from motrix_rl.transport.common import bind_flat_params
    from motrix_rl.transport.inference_bundle import InferenceBundleSpec, ModuleSection
    from motrix_rl.transport.weight_channel import HostWeightReceiver, HostWeightSender, WeightChannelShared

    model = torch.nn.Module()
    model.register_buffer("enabled", torch.tensor([False]))
    model.register_buffer("projection", torch.randn(3, 4).T)
    model.register_buffer("indices", torch.tensor([2**48 + 1], dtype=torch.long))
    source = EncoderPublication(model)
    target = EncoderPublication(deepcopy(model))
    spec = InferenceBundleSpec(
        modules=tuple(ModuleSection(k, sum(p.numel() for p in m.parameters())) for k, m in source.modules.items())
    )
    shared = WeightChannelShared(spec)
    sender = HostWeightSender(shared)
    receiver = HostWeightReceiver(shared, sender.params)
    flat = {k: bind_flat_params(m) for k, m in target.modules.items()}
    for _ in range(2):
        model.enabled.logical_not_()
        model.projection.add_(1)
        model.indices.add_(1)
        source.prepare()
        sender.publish(source.modules)
        receiver.maybe_load(target.modules, flat_params=flat)
        target.install()
        assert torch.equal(target.encoder.enabled, model.enabled)
        torch.testing.assert_close(target.encoder.projection, model.projection, rtol=0, atol=0)
        assert torch.equal(target.encoder.indices, model.indices)


def test_sensor_group_must_publish_one_frame() -> None:
    cfg = _Sensors()
    cfg.observations["range"].history_length = 2
    with pytest.raises(ValueError, match="range.*one frame"):
        make_toy(cfg=cfg.for_collection()).reset()


def test_flattened_term_histories_cannot_impersonate_a_sensor_frame() -> None:
    cfg = _Sensors(goal_frames=2)
    # Three frames of two terms (3 + 2) have the same width as one 15-element image.
    cfg.observations["range"] = ManagerObservationGroupCfg(
        history_length=3, terms={**cfg.observations["value"], **cfg.observations["goal"]}
    )
    with pytest.raises(ValueError, match="range.*one frame"):
        make_toy(cfg=cfg.for_collection()).reset()


def test_replay_uses_current_sensor_frame_with_proprioceptive_history(tmp_path: Path) -> None:
    cfg = _Sensors(goal_frames=2)
    cfg.observations["policy"].history_length = 4
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(_config(), make_toy_task(cfg=cfg), 4, cfg.ctrl_dt, "cpu", tmp_path)
    ingest_toy_steps(learner, env, 10)
    start, history = learner.starts()
    obs = learner.observation_history(history)
    assert obs.shape[1] == 4
    torch.testing.assert_close(start["range"].flatten(1), _image(start["s"][:, :1], 0.1).half())
    learner.wm_update()
    learner.policy_update()


class _PlayFinished(Exception):
    pass


def test_play_encodes_current_frame_across_resets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    register_toy()
    history_length = 4
    cfg = _Sensors(goal_frames=2, perception=_Frozen())
    cfg.max_episode_seconds = 2 * cfg.ctrl_dt
    cfg.observations["policy"].history_length = history_length
    env = SuperMimicEnv(cfg)
    env.reset()
    assert env.observation_spec.policy.history_length == history_length
    assert env.observation_spec["range"].history_length == 1
    algo = _config()
    algo.device = "cpu"
    learner = Learner(algo, make_toy_task(cfg=cfg), 1, cfg.ctrl_dt, "cpu", tmp_path, seed=17)
    # Different from a fresh model: parity below also checks checkpoint encoder loading.
    with torch.no_grad():
        learner.perception.encoder.projection.weight.fill_(0.125)
        learner.perception.encoder.projection.bias.fill_(0.25)
        learner.pi.actor[-1].weight.zero_()
        learner.pi.actor[-1].bias.fill_(0.2)
    learner.save(0.0)

    spec = EnvBuildSpec(SuperMimicEnv, cfg)
    monkeypatch.setattr(TrainerContext, "resolve_env", lambda self: spec)
    monkeypatch.setattr(EnvBuildSpec, "make", lambda self, **kwargs: env)
    import motrix_rl_supermimic.trainer as trainer_module

    monkeypatch.setattr(trainer_module, "create_renderer", lambda *args: None)
    monkeypatch.setattr(trainer_module.time, "sleep", lambda seconds: None)
    context = TrainerContext(
        run=None,
        env_name="supermimic-toy",
        run_dir=tmp_path,
        checkpoint_dir=tmp_path,
        sim=None,
        checkpoint_format="pt",
        num_envs=1,
        play_num_envs=1,
        seed=0,
        rl_cfg=algo,
        logging=None,
        checkpoint=None,
    )
    episode_steps = []
    policy_forward = type(learner.pi).forward

    def compare_latents(policy, obs, goal, *, latent=None):
        episode_steps.append(int(env.state.episode_steps[0]))
        current = env.state.obs["range"].half().reshape(1, 1, 3, 5)
        torch.testing.assert_close(latent, learner.perception.encoder({"range": current}))
        return policy_forward(policy, obs, goal, latent=latent)

    monkeypatch.setattr(type(learner.pi), "forward", compare_latents)
    step_env = env.step
    steps = 0

    def bounded_play(action: torch.Tensor):
        nonlocal steps
        if steps == 5:
            raise _PlayFinished
        steps += 1
        return step_env(action)

    monkeypatch.setattr(env, "step", bounded_play)
    with pytest.raises(_PlayFinished):
        SuperMimicTrainer(context=context).play(str(tmp_path / "last.pt"))
    assert episode_steps == [0, 1, 0, 1, 0, 1]


@pytest.mark.parametrize("env_ids", [None, (2, 0), ()])
def test_ingest_keeps_owned_inputs_after_transport_release(tmp_path: Path, env_ids: tuple[int, ...] | None) -> None:
    cfg = _Sensors(goal_frames=2, perception=_Frozen())
    env = make_toy(3, cfg.for_collection())
    env.reset()
    result = env.step(torch.tensor([[0.1], [0.2], [0.3]]))
    snapshot = env.snapshot_transition(result)
    borrowed = {k: v.clone() if env_ids is None else v[list(env_ids)].clone() for k, v in snapshot.items()}
    reference = Learner(_config(), make_toy_task(cfg=cfg), 3, cfg.ctrl_dt, "cpu", tmp_path, seed=11)
    learner = Learner(_config(), make_toy_task(cfg=cfg), 3, cfg.ctrl_dt, "cpu", tmp_path, seed=11)
    expected = reference.ingest_step(
        Transitions.from_dict(borrowed, perception_fields=reference.buffer.perception_fields), env_ids=env_ids
    )
    released = []

    def release() -> None:
        released.append(True)
        # Simulate immediate producer reuse on the same device, deterministically.
        for value in borrowed.values():
            value.zero_()

    actual = learner.ingest_step(
        Transitions.from_dict(borrowed, perception_fields=learner.buffer.perception_fields),
        env_ids=env_ids,
        on_copied=release,
    )
    assert released == [True]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(learner.buffer.data, reference.buffer.data)
    torch.testing.assert_close(learner.wm.state_dict(), reference.wm.state_dict())


def test_compile_wm_rejects_cuda_graph_loss(tmp_path: Path) -> None:
    config = _config()
    config.trainer.compile_wm = True
    config.trainer.cuda_graph_wm_loss = True
    # Validation runs before CUDA allocation, so this guard also runs on CPU CI.
    with pytest.raises(ValueError, match="mutually exclusive"):
        Learner(config, make_toy_task(), 1, 0.01, "cuda", tmp_path)


@pytest.mark.parametrize(
    "sensors,initial_only", [(_Frozen(), True), (_Depth(needs_window_inputs=True), False), (_Depth(), True)]
)
def test_representation_declares_replay_window_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sensors: PerceptionCfg, initial_only: bool
) -> None:
    cfg = _Sensors(goal_frames=2, perception=sensors)
    config = _config()
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(config, make_toy_task(cfg=cfg), 4, cfg.ctrl_dt, "cpu", tmp_path)
    ingest_toy_steps(learner, env, 4)
    sample_windows = learner.buffer.sample_windows
    sampled = []

    def sample(batch_size: int, window: int, *, initial_perception_only: bool = False):
        sampled.append(initial_perception_only)
        batch = sample_windows(batch_size, window, initial_perception_only=initial_perception_only)
        assert batch["range"].shape[1] == (1 if initial_only else window)
        assert batch["next_range"].shape[1] == window
        return batch

    monkeypatch.setattr(learner.buffer, "sample_windows", sample)
    assert learner.wm_update().isfinite()
    assert sampled == [initial_only]


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_decoder_free_cuda_graph_trains_online_encoder(tmp_path: Path) -> None:
    cfg = _Sensors(goal_frames=2, perception=_BatchSensors())
    config = _config()
    config.trainer.cuda_graph_wm_loss = True
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(config, make_toy_task("cuda", cfg=cfg), 4, cfg.ctrl_dt, "cuda", tmp_path, seed=21)
    ingest_toy_steps(learner, env, 4)
    assert isinstance(learner.wm_loss, WMLossGraph)
    encoder = learner.perception.encoder
    initial_codes_require_grad = []

    def record_code(module, inputs, output):
        if torch.is_grad_enabled():
            initial_codes_require_grad.append(output.requires_grad)

    hook = encoder.register_forward_hook(record_code)
    for _ in range(2):
        before = [p.detach().clone() for p in encoder.parameters()]
        assert learner.wm_update().isfinite()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in encoder.parameters())
        assert sum(p.grad.abs().sum() for p in encoder.parameters()) > 0
        assert any(not torch.equal(p, old) for p, old in zip(encoder.parameters(), before, strict=True))
    assert initial_codes_require_grad == [True, True]
    hook.remove()


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_reconstruction_autocast_covers_encoder_and_decoder(tmp_path: Path) -> None:
    cfg = _Sensors(goal_frames=2)
    config = _config()
    config.trainer.amp = "bf16"
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(config, make_toy_task("cuda", cfg=cfg), 4, cfg.ctrl_dt, "cuda", tmp_path)
    ingest_toy_steps(learner, env, 4)
    encoder_calls, decoder_calls = [], []

    def encoded(module, inputs, output):
        encoder_calls.append((torch.is_autocast_enabled("cuda"), output.dtype))

    def decoded(module, inputs, output):
        decoder_calls.append((torch.is_autocast_enabled("cuda"), output.dtype))

    hooks = [
        learner.perception.encoder.register_forward_hook(encoded),
        learner.perception.decoder.register_forward_hook(decoded),
    ]
    assert learner.wm_update().isfinite()
    assert encoder_calls[0] == (True, torch.bfloat16)
    assert decoder_calls == [(True, torch.bfloat16)]
    for hook in hooks:
        hook.remove()
