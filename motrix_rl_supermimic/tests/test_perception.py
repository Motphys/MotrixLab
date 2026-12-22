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
from motrix_rl_supermimic.collector_history import PerceptionHistoryCache
from motrix_rl_supermimic.collector_inputs import CollectorInputs
from motrix_rl_supermimic.config import AgentCfg, PerceptionTrainerCfg, SuperMimicCfg, TrainerCfg
from motrix_rl_supermimic.env import SuperMimicEnv
from motrix_rl_supermimic.learner import Learner
from motrix_rl_supermimic.networks import WorldModel
from motrix_rl_supermimic.perception import ImagePerceptionCfg, PerceptionEncoder, PerceptionModel, sensor_history
from motrix_rl_supermimic.replay import ReplayBuffer, transition_schema
from motrix_rl_supermimic.trainer import SuperMimicTrainer
from motrix_rl_supermimic.transitions import Transitions
from motrix_rl_supermimic.wm_graph import WMLoss, WMLossGraph
from motrix_rl_supermimic.world_state import BernoulliState, EuclideanState, StateTerm, WorldStateManager

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.observations import ManagerObservationGroupCfg, ObservationTermCfg, ObsTerm
from motrix_env_core.registry import EnvBuildSpec
from motrix_env_core.sim.read import SimDataQuery
from motrix_rl.contracts import TrainerContext


def _image(position: torch.Tensor, offset: float) -> torch.Tensor:
    return (position.sigmoid() + offset).expand(-1, 15)


@configclass
class _ImageTerm(ObservationTermCfg):
    offset: float = 0.0

    def __call__(self, ctx: BuildContext) -> ObsTerm:
        def observe(ctx: ManagerContext, position: torch.Tensor) -> torch.Tensor:
            return _image(position, self.offset)

        return ObsTerm(observe, POSITION)


@configclass
class _Depth(ImagePerceptionCfg):
    shape: tuple[int, int] = (3, 5)
    input_key: str = "range"
    target_key: str = "clean"
    queries: tuple[SimDataQuery, ...] = (POSITION,)

    def capture_rows(
        self, sim_views: Mapping[SimDataQuery, torch.Tensor], env_ids: torch.Tensor
    ) -> Mapping[str, torch.Tensor]:
        position = sim_views[POSITION][env_ids]
        return {k: _image(position, offset).reshape(-1, 1, 3, 5) for k, offset in (("range", 0.1), ("clean", 0.0))}


class _FrozenEncoder(PerceptionEncoder):
    def __init__(self, latent_dim: int) -> None:
        super().__init__(latent_dim)
        self.projection = torch.nn.Linear(15, latent_dim).requires_grad_(False)

    def forward(self, raw: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.projection(raw["range"].float().flatten(-3))


@configclass
class _Frozen(_Depth):
    def build_model(self, latent_dim: int) -> PerceptionModel:
        return PerceptionModel(_FrozenEncoder(latent_dim))


@configclass
class _Sensors(ToyEnvCfg):
    perception: _Depth = _Depth()

    def __post_init__(self) -> None:
        super().__post_init__()
        for k, offset in (("range", 0.1), ("clean", 0.0)):
            self.observations[k] = ManagerObservationGroupCfg(
                history_length=2, terms={"image": _ImageTerm(offset=offset)}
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


@pytest.mark.parametrize("preview", [False, True])
def test_owned_terminal_and_truncation_frames(preview: bool) -> None:
    cfg = _Sensors()
    cfg.max_episode_seconds = cfg.ctrl_dt * 2
    env = make_toy(3, cfg.for_collection())
    env.reset()
    env.step(torch.zeros(3, 1))
    env.state.episode_steps[0] = 0
    env.state.episode_steps[2] = 0
    env.sim.position[2] = 3.0
    result = env.step(torch.tensor([[0.1], [0.2], [0.3]]), capture_final_obs=preview)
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
    config.trainer.perception = PerceptionTrainerCfg(joint_optimizer=joint, latent_norm=mode, recon_budget=3)
    config.trainer.save_ema_policy = True
    config.trainer.iterations = 1
    if joint:
        config.trainer.wm_opt = "adamw"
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


@pytest.mark.parametrize("channels,dtype", [(3, torch.uint8), (4, torch.float16)])
def test_image_channels_and_history(channels: int, dtype: torch.dtype) -> None:
    cfg = ImagePerceptionCfg(shape=(3, 5), input_key="camera", in_channels=channels, dtype=dtype, history_mode="latest")
    model = cfg.build_model(7)
    images = torch.arange(2 * 3 * channels * 15).reshape(2, 3, channels, 3, 5).to(dtype)
    schema = transition_schema(state_dim=1, context_dim=0, action_dim=1, perception=cfg)
    replay = ReplayBuffer(2, 2, state_dim=1, context_dim=0, action_dim=1, perception=cfg)
    row = {f.name: torch.zeros(schema.slot_shape(f, 2), dtype=f.dtype) for f in schema.fields}
    row.update(camera=images[:, 0], next_camera=images[:, 1])
    replay.add(Transitions.from_dict(row))
    torch.testing.assert_close(replay.data["camera"][0], images[:, 0])
    sample = replay.sample_windows(2, 1)
    assert sample["next_camera"].shape == (2, 1, channels, 3, 5)
    raw = {"camera": images}
    encoded = model.encoder.encode_history(raw)
    assert encoded.shape == (2, 1, 7)
    torch.testing.assert_close(encoded, model.encoder({"camera": images[:, -1:]}))
    codes = model.encode_targets(raw)
    assert codes.shape == (2, 3, 7) and not codes.requires_grad
    assert model.decoder(codes[:, 0]).shape == images[:, 0].shape
    loss = model.backward_representation(
        {**raw, "next_camera": images, "mask": torch.ones(2, 3)}, budget=2, autocast_dtype=None
    )
    assert loss.isfinite() and any(p.grad is not None for p in model.encoder.parameters())


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_only_inference_fields_cross_to_collector_device() -> None:
    cfg = ImagePerceptionCfg(shape=(3, 5), input_key="rgb", in_channels=3, dtype=torch.uint8, target_key="clean")
    transfer = CollectorInputs(2, 4, 1, torch.device("cuda"), inference_fields=cfg.inference_layout)
    rgb = torch.randint(256, (2, 3, 3, 5), dtype=torch.uint8)
    raw = sensor_history({"rgb": rgb, "clean": torch.empty_like(rgb)}, cfg.inference_layout)
    assert set(raw) == {"rgb"}
    result = transfer.transfer(
        torch.zeros(2, 4), torch.zeros(2, 1), torch.zeros(2, dtype=torch.bool), perception={"rgb": raw["rgb"][:, 0]}
    )
    assert set(result.perception) == {"rgb"}
    torch.testing.assert_close(result.perception["rgb"].cpu(), rgb)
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
    learner.observation_history(learner.starts()[1])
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
    loss = WMLoss(wm, world.error_floor("cpu"), lambda x: x)(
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
    bad.trainer.perception.recon_budget = 2
    with pytest.raises(ValueError, match="perception"):
        Learner(bad, task, 4, cfg.ctrl_dt, "cpu", tmp_path)


def test_native_camera_vector_channels_match_the_published_frame() -> None:
    cfg = ImagePerceptionCfg(shape=(3, 5), input_key="normal", in_channels=3, queries=(POSITION,))
    hwc = torch.arange(2 * 3 * 5 * 3).reshape(2, 3, 5, 3)
    frame = cfg.capture_rows({POSITION: hwc}, torch.tensor([1]))["normal"]
    torch.testing.assert_close(frame[0, 2], hwc[1, :, :, 2])


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("mode", "history_mode"), [("ema", "latest"), ("running", "all")])
def test_perception_compiled_graph_replay_with_overlap(tmp_path: Path, mode: str, history_mode: str) -> None:
    cfg = _Sensors(goal_frames=2, perception=_Depth(history_mode=history_mode))
    config = _config()
    t = config.trainer
    t.amp = "bf16"
    t.cuda_graph_wm_loss = t.cuda_graph_actor_loss = t.cuda_graph_critic_step = True
    t.compile_wm_kernel = t.compile_actor_kernel = t.compile_wm_norms = t.overlap_wm = True
    t.perception = PerceptionTrainerCfg(
        joint_optimizer=True,
        latent_norm=mode,
        recon_autocast=True,
        recon_budget=3,
        normalize_latent_loss=True,
        target_encoder_fp16=True,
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


def test_denoising_chunks_match_full_clean_target_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    from motrix_rl_supermimic import perception

    monkeypatch.setattr(perception, "_CHUNK", 2)
    cfg = ImagePerceptionCfg(shape=(3, 5), input_key="noisy", target_key="clean")
    actual = cfg.build_model(4)
    reference = deepcopy(actual)
    noisy = torch.rand(2, 3, 1, 3, 5)
    clean = torch.zeros_like(noisy)
    mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    batch = {"next_noisy": noisy, "next_clean": clean, "mask": mask}
    loss = actual.backward_representation(batch, budget=4, autocast_dtype=None)
    prediction = reference.decoder(reference.encoder({"noisy": noisy.flatten(0, 1)[:4]}))
    error = (prediction - clean.flatten(0, 1)[:4]).abs().flatten(1).mean(1)
    weights = mask.flatten()[:4]
    expected = (error * weights).sum() / weights.sum()
    expected.backward()
    torch.testing.assert_close(loss, expected.detach())
    for p, q in zip(actual.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad)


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


def test_training_rejects_mismatched_sensor_history_before_projection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from motrix_rl_supermimic.trainer import SuperMimicTrainer

    from motrix_env_core.registry import EnvBuildSpec
    from motrix_rl.contracts import TrainerContext

    cfg = _Sensors()
    env = make_toy(cfg=cfg)
    cfg.observations["range"].history_length = None  # single frame from the term
    spec = EnvBuildSpec(type(env), cfg)
    monkeypatch.setattr(TrainerContext, "resolve_env", lambda self: spec)
    algo = _config()
    algo.device = "cpu"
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
    with pytest.raises(ValueError, match="range.*policy history_length=2"):
        SuperMimicTrainer(context=context).train()

    cfg.observations["range"].terms["image"].history_length = 2
    cfg.observations["clean"].history_length = 0  # training-only targets need no history
    projected = cfg.for_collection()
    assert projected.observation_cfgs()["range"]["image"].history_length == 1
    make_toy(cfg=cfg).reset()


def test_latest_policy_decouples_latent_history_from_obs_history(tmp_path: Path) -> None:
    cfg = _Sensors(goal_frames=2, perception=_Depth(history_mode="latest"))
    cfg.observations["policy"].history_length = 4
    cfg.observations["range"].history_length = 1
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(_config(), make_toy_task(cfg=cfg), 4, cfg.ctrl_dt, "cpu", tmp_path)
    assert learner.pi.hist == 4
    assert learner.pi.latent_hist == 1
    obs_dim = learner.task.heads.observation_dim
    expected_in = learner.cfg.agent.z_dim + obs_dim * 4 + learner.cfg.agent.perception_latent_dim * 1
    assert learner.pi.dec[0].in_features == expected_in
    ingest_toy_steps(learner, env, 10)
    obs, latent = learner.observation_history(learner.starts()[1])
    assert obs.shape[1] == 4
    assert latent is not None and latent.shape[1] == 1
    learner.wm_update()
    learner.policy_update()


def test_shared_activation_builder_supports_appo_set_and_rejects_unknown() -> None:
    from motrix_rl_supermimic.networks import build_activation, mlp

    for name, expected in (("elu", torch.nn.ELU), ("relu", torch.nn.ReLU), ("tanh", torch.nn.Tanh)):
        assert isinstance(build_activation(name), expected)
        assert isinstance(build_activation(expected), expected)
    net = mlp(4, [8], 2, act="tanh")
    assert isinstance(net[1], torch.nn.Tanh)
    model = ImagePerceptionCfg(shape=(3, 5), input_key="camera", activation="tanh").build_model(4)
    assert any(isinstance(m, torch.nn.Tanh) for m in model.modules())
    with pytest.raises(ValueError, match="Unknown activation"):
        build_activation("swish")  # type: ignore[arg-type]


class _HistoryEncoder(PerceptionEncoder):
    def __init__(self, latent_dim: int, history_mode: str) -> None:
        super().__init__(latent_dim, history_mode)
        self.projection = torch.nn.Linear(15, latent_dim)

    def forward(self, raw: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.projection(raw["range"].float().flatten(-3))


class _TemporalEncoder(_HistoryEncoder):
    def encode_history(self, raw: Mapping[str, torch.Tensor]) -> torch.Tensor:
        # Repeated raw padding has distinct temporal codes: gathering the output
        # a second time would incorrectly repeat the last cumulative value.
        return self(raw).cumsum(dim=1)


@configclass
class _HistoryPerception(_Depth):
    temporal: bool = False

    def build_model(self, latent_dim: int) -> PerceptionModel:
        encoder = _TemporalEncoder if self.temporal else _HistoryEncoder
        return PerceptionModel(encoder(latent_dim, self.history_mode))


class _PlayFinished(Exception):
    pass


@pytest.mark.parametrize("mode", ["latest", "all", "temporal"])
def test_direct_env_and_play_match_learner_and_collector_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    register_toy()
    history_length = 4
    sensors = _HistoryPerception(history_mode="latest" if mode == "latest" else "all", temporal=mode == "temporal")
    cfg = _Sensors(goal_frames=2, perception=sensors)
    cfg.max_episode_seconds = 2 * cfg.ctrl_dt
    cfg.observations["policy"].history_length = history_length
    cfg.observations["range"].history_length = 1 if mode == "latest" else history_length
    cfg.observations["clean"].history_length = 1
    # This exercises finalization without the collector's observation projection.
    env = SuperMimicEnv(cfg)
    env.reset()
    assert env.observation_spec.policy.history_length == history_length
    assert env.observation_spec["range"].history_length == (1 if mode == "latest" else history_length)
    algo = _config()
    algo.device = "cpu"
    learner = Learner(algo, make_toy_task(cfg=cfg), 1, cfg.ctrl_dt, "cpu", tmp_path, seed=17)
    # Different from a fresh model: parity below also checks checkpoint encoder loading.
    with torch.no_grad():
        learner.perception.encoder.projection.weight.fill_(0.125)
        learner.perception.encoder.projection.bias.fill_(0.25)
        learner.pi.dec[-1].weight.zero_()
        learner.pi.dec[-1].bias.fill_(0.2)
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
    cache = None
    episode_steps = []
    encoded_shapes = []
    encoder_forward = _HistoryEncoder.forward

    def record_encoding(encoder: _HistoryEncoder, raw: Mapping[str, torch.Tensor]) -> torch.Tensor:
        encoded_shapes.append(raw["range"].shape)
        return encoder_forward(encoder, raw)

    monkeypatch.setattr(_HistoryEncoder, "forward", record_encoding)
    policy_forward = type(learner.pi).forward

    def compare_latents(policy, obs, goal, *, latent=None):
        nonlocal cache
        # Capture only the production play encoder's work before reference calculations.
        play_shapes = list(encoded_shapes)
        encoded_shapes.clear()
        step = int(env.state.episode_steps[0])
        episode_steps.append(step)
        raw = sensor_history(env.state.obs.groups, sensors.inference_layout)
        raw = {f.name: raw[f.name].to(dtype=f.dtype) for f in sensors.inference_layout}
        current = {k: x[:, -1] for k, x in raw.items()}
        if cache is None:
            cache = PerceptionHistoryCache(learner.perception.encoder, current, history_length)
        else:
            cache.append(current, env.state.done)
        expected = learner.perception.encoder.encode_history(raw)
        torch.testing.assert_close(latent, expected)
        torch.testing.assert_close(cache.window(current), expected)
        positions = torch.arange(history_length)[None]
        history = {
            "s": torch.zeros(1, history_length, learner.task.world_state.size),
            "a_prev": torch.zeros(1, history_length, 1),
            "xi": torch.zeros(1, history_length, learner.task.world_context.size),
            "f": torch.zeros(1, history_length, dtype=torch.long),
            "index": positions.clamp_min(max(0, history_length - 1 - step)),
            **raw,
        }
        _, imagined_latent = learner.observation_history(history)
        torch.testing.assert_close(imagined_latent, latent)
        # Default all-history encoding caches subsequent steps as single frames.
        if mode == "all":
            assert play_shapes == [(1, history_length, 1, 3, 5) if len(episode_steps) == 1 else (1, 1, 3, 5)]
        if mode == "temporal":
            assert not learner.perception.encoder.framewise_history
            assert step < history_length - 1
            assert not torch.equal(latent[:, 0], latent[:, -1])
        encoded_shapes.clear()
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
    cfg = _Sensors(goal_frames=2, perception=_HistoryPerception())
    env = make_toy(3, cfg.for_collection())
    env.reset()
    result = env.step(torch.tensor([[0.1], [0.2], [0.3]]))
    snapshot = env.snapshot_transition(result)
    borrowed = {k: v.clone() if env_ids is None else v[list(env_ids)].clone() for k, v in snapshot.items()}
    reference = Learner(_config(), make_toy_task(cfg=cfg), 3, cfg.ctrl_dt, "cpu", tmp_path, seed=11)
    learner = Learner(_config(), make_toy_task(cfg=cfg), 3, cfg.ctrl_dt, "cpu", tmp_path, seed=11)
    expected = reference.ingest_step(Transitions.from_dict(borrowed), env_ids=env_ids)
    released = []

    def release() -> None:
        released.append(True)
        # Simulate immediate producer reuse on the same device, deterministically.
        for value in borrowed.values():
            value.zero_()

    actual = learner.ingest_step(Transitions.from_dict(borrowed), env_ids=env_ids, on_copied=release)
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


@pytest.mark.parametrize("decoder,budget,initial_only", [(False, 0, True), (True, 0, False), (True, 3, True)])
def test_representation_declares_replay_window_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decoder: bool, budget: int, initial_only: bool
) -> None:
    cfg = _Sensors(goal_frames=2, perception=_Depth() if decoder else _HistoryPerception())
    config = _config()
    config.trainer.perception.recon_budget = budget
    env = make_toy(4, cfg.for_collection())
    env.reset()
    learner = Learner(config, make_toy_task(cfg=cfg), 4, cfg.ctrl_dt, "cpu", tmp_path)
    ingest_toy_steps(learner, env, 4)
    assert learner.perception.needs_window_inputs(budget=budget) is (not initial_only)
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
    cfg = _Sensors(goal_frames=2, perception=_HistoryPerception())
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
    config.trainer.perception = PerceptionTrainerCfg(recon_autocast=True, recon_budget=3)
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
