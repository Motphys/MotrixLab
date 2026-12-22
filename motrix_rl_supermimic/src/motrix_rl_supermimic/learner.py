# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""World-model fit / imagination learner consuming only the TaskMDP ABI.

Imagination is a differentiable loop inside ``policy_update``: the frozen
world model acts as the dynamics while the TaskMDP's analytic heads provide
observations, rewards, and soft termination. Nothing here knows a robot.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch import nn

from motrix_rl_supermimic.actor import ActorLoss, ActorModels, process_actor_gradients
from motrix_rl_supermimic.actor_graph import ActorLossGraph
from motrix_rl_supermimic.config import PerceptionTrainerCfg, SuperMimicCfg
from motrix_rl_supermimic.critic_graph import CriticFitGraph
from motrix_rl_supermimic.imagined_task import ImaginedTask
from motrix_rl_supermimic.networks import (
    Critic,
    WorldModel,
    resolve_amp_dtype,
    run_mlp,
)
from motrix_rl_supermimic.optim import MuonAdam, policy_multiplier
from motrix_rl_supermimic.randomness import derive_seed, model_initialization, resolve_seed
from motrix_rl_supermimic.replay import ReplayBuffer, ReplayNotReady
from motrix_rl_supermimic.transitions import Transitions
from motrix_rl_supermimic.wm_graph import WMLoss, WMLossGraph

__all__ = ["Learner"]


def _requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


@contextmanager
def _evaluating(module: nn.Module) -> Iterator[None]:
    """Run inference and restore the task's training modes, including frozen submodules."""
    modes = [(child, child.training) for child in module.modules()]
    try:
        module.eval()
        with torch.no_grad():
            yield
    finally:
        for child, training in modes:
            if child.training != training:
                child.train(training)


def _make_optimizer(
    opt: str,
    model: nn.Module,
    mlps: list[nn.Module],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.95),
    device: str = "cpu",
) -> torch.optim.Adam | torch.optim.AdamW | MuonAdam:
    on_cuda = torch.device(device).type == "cuda"
    if opt == "muon":
        return MuonAdam(model, mlps, lr=lr, betas=betas, fused=on_cuda)
    if opt == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas, fused=on_cuda)
    if opt == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, weight_decay=0, fused=on_cuda)
    raise ValueError(f"Unknown optimizer {opt!r}; expected 'adam', 'adamw' or 'muon'")


def _lambda_returns(
    rewards: torch.Tensor, terminations: torch.Tensor, values: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    """Time-major detached targets, including the last state's bootstrap value."""
    target = values[-1]
    targets = []
    for step in reversed(range(rewards.shape[0])):
        target = rewards[step].detach() + gamma * (1 - terminations[step].detach()) * (
            (1 - lam) * values[step + 1] + lam * target
        )
        targets.append(target)
    return torch.stack(targets[::-1]).flatten()


class Learner:
    def __init__(
        self,
        cfg: SuperMimicCfg,
        task: ImaginedTask,
        num_envs: int,
        action_dt: float,
        device: str,
        output_dir: Path,
        *,
        seed: int | None = None,
    ) -> None:
        self.cfg, self.task, self.dev = cfg, task, device
        self.root_seed = resolve_seed(seed)
        self.observation_spec = task.heads.observation_spec
        if self.observation_spec.value_or_policy.history_length != 1:
            raise ValueError("SuperMimic critic requires value history_length=1; value history is not supported")
        a, t = cfg.agent, cfg.trainer
        on_cuda = torch.device(device).type == "cuda"
        sensors = task.perception
        pc = t.perception
        graphed = t.cuda_graph_wm_loss or t.cuda_graph_actor_loss
        if graphed and not on_cuda:
            raise ValueError("cuda_graph_wm_loss/cuda_graph_actor_loss require a CUDA device")
        if graphed and (t.compile or t.compile_wm):
            raise ValueError("cuda_graph_wm_loss/cuda_graph_actor_loss are mutually exclusive with compile")
        if sensors is not None:
            if a.wm_mirror:
                raise ValueError("Sensor-conditioned SuperMimic does not support mirroring")
            if a.perception_latent_dim <= 0:
                raise ValueError("perception_latent_dim must be positive")
        if t.cuda_graph_critic_step and not on_cuda:
            raise ValueError("cuda_graph_critic_step requires a CUDA device")
        if sensors is None and pc != PerceptionTrainerCfg():
            raise ValueError("trainer.perception options require a perception task")
        amp_dtype = resolve_amp_dtype(t.amp)
        if t.overlap_wm and not on_cuda:
            raise ValueError("overlap_wm requires a CUDA device")
        if t.compile_actor_kernel and not t.cuda_graph_actor_loss:
            raise ValueError("compile_actor_kernel requires cuda_graph_actor_loss")
        if t.compile_wm_kernel and not t.cuda_graph_wm_loss:
            raise ValueError("compile_wm_kernel requires cuda_graph_wm_loss")
        if pc.recon_budget < 0:
            raise ValueError("perception.recon_budget must be nonnegative")
        latent_dim = a.perception_latent_dim if sensors is not None else 0
        self.goal_dim = task.heads.goal_dim
        wm_width = a.wm_hidden or a.hidden
        wm_kw = {"hidden": (wm_width,) * 3} if wm_width else {}
        with model_initialization(derive_seed(self.root_seed, "model/world_model")):
            self.wm = WorldModel(
                task.world_state,
                task.world_context.size + task.dynamics_feature_dim,
                latent_dim=latent_dim,
                latent_norm=pc.latent_norm,
                structured=a.wm_structured,
                dt=task.heads.dt,
                amp_dtype=amp_dtype,
                action_dim=task.heads.action_dim,
                **wm_kw,
            )
        self.wm = self.wm.to(self.dev)
        self.perception = self.opt_representation = None
        if sensors is not None:
            with model_initialization(derive_seed(self.root_seed, "model/perception")):
                self.perception = sensors.build_model(latent_dim).to(self.dev)
            if self.perception.encoder.history_mode != sensors.history_mode:
                raise ValueError(
                    f"Perception encoder history_mode={self.perception.encoder.history_mode!r} "
                    f"does not match config history_mode={sensors.history_mode!r}"
                )
            self.encoder_trainable = any(p.requires_grad for p in self.perception.encoder.parameters())
            if pc.compile_targets:
                # The successor targets arrive in fixed-size image chunks that share one graph.
                self.perception.encode_targets = torch.compile(self.perception.encode_targets, dynamic=False)
            trainable = [p for p in self.perception.parameters() if p.requires_grad]
            if trainable and not pc.joint_optimizer:
                self.opt_representation = torch.optim.Adam(trainable, lr=t.lr)
        with model_initialization(derive_seed(self.root_seed, "model/policy")):
            self.pi = task.build_policy(
                a, self.observation_spec.policy, self.goal_dim, task.heads.action_dim, amp_dtype
            )
        self.pi = self.pi.to(self.dev)
        with model_initialization(derive_seed(self.root_seed, "model/critic")):
            self.critic = Critic(
                task.heads.critic_observation_dim + self.goal_dim,
                amp_dtype=amp_dtype,
                **({"hidden": (a.hidden,) * 2} if a.hidden else {}),
            )
        self.critic = self.critic.to(self.dev)
        wm_modules = nn.ModuleList([self.wm, self.perception]) if pc.joint_optimizer else self.wm
        self.wm_parameters = list(wm_modules.parameters())
        self.opt_wm = _make_optimizer(t.wm_opt, wm_modules, [self.wm.net], lr=t.lr, betas=(0.9, 0.999), device=device)
        self.opt_pi = _make_optimizer(
            t.pi_opt,
            self.pi,
            [self.pi.enc, self.pi.dec],
            lr=t.lr * t.pi_lr_mult,
            device=device,
        )
        self.pi_ema = a.pi_ema
        self.pi_avg = None
        if self.pi_ema > 0.0:
            self.pi_avg = torch.optim.swa_utils.AveragedModel(
                self.pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(self.pi_ema), use_buffers=True
            )
            # Start averaging from the initial weights so the first actor
            # update lerps instead of copying the live policy.
            self.pi_avg.update_parameters(self.pi)
        if t.cuda_graph_critic_step:
            critic_lr = torch.tensor(t.lr, device=self.dev)
            self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, fused=True, capturable=True)
        else:
            self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=t.lr)
        self._critic_fit_graph: CriticFitGraph | None = None
        # overlap_wm: frozen iteration-start WM for the actor; live WM updates
        # run on a side stream driven by the async loop.
        self.wm_imag = copy.deepcopy(self.wm) if t.overlap_wm else self.wm
        if self.wm_imag is not self.wm:
            for p in self.wm_imag.parameters():
                p.requires_grad_(False)
        self.wm_side = torch.cuda.Stream(device=self.dev) if self.wm_imag is not self.wm else None
        # The input latent must use the same snapshot as the imagined transition.
        self.imag_encoder = None
        if self.wm_side is not None and sensors is not None:
            self.imag_encoder = copy.deepcopy(self.perception.encoder).requires_grad_(False).eval()
        self.buffer = ReplayBuffer(
            t.buffer_steps,
            num_envs,
            self.dev,
            state_dim=task.world_state.size,
            context_dim=task.world_context.size,
            action_dim=task.heads.action_dim,
            perception=sensors,
        )
        valid_starts = self.task.imagination.valid_starts
        horizon = t.horizon
        self._valid_start_frames = lambda frames: valid_starts(frames, horizon)
        self.err_floor = task.world_state.error_floor(self.dev)
        self.mirror = self.task.imagination.mirror
        normalizer = self.task.imagination.return_normalizer
        self.return_normalizer = action_dt if normalizer is None else normalizer
        if a.wm_mirror > 0 and self.mirror is None:
            raise ValueError("agent.wm_mirror requires the task's mirror extension")
        objective = WMLoss(
            self.wm,
            self.err_floor,
            task.heads.normalize_context,
            task.contexts.dynamics_context,
            pc.normalize_latent_loss,
        )
        if t.compile_wm_kernel:
            objective.forward = torch.compile(objective.forward, dynamic=False)
        self.wm_loss = WMLossGraph(objective) if t.cuda_graph_wm_loss else objective
        self._nonfinite_actor = torch.zeros((), device=device)
        actor_models = ActorModels(
            self.wm_imag, self.critic, self.perception.encoder.history_mode if self.perception is not None else "all"
        )
        self.actor: ActorLoss | ActorLossGraph
        if t.cuda_graph_actor_loss:
            self.actor = ActorLossGraph(self.pi, actor_models, task, t, nonfinite=self._nonfinite_actor)
        else:
            self.actor = ActorLoss(self.pi, actor_models, task, t)
        self.iteration = self.sim_steps = 0
        self.decay_at: int | None = None
        self.output = Path(output_dir)
        self._last_imag_survival = torch.zeros(())
        if t.compile or t.compile_wm:
            if not t.compile_wm_kernel:
                self.wm.transition = torch.compile(self.wm.transition)
            if t.overlap_wm and not t.compile_actor_kernel:
                self.wm_imag.transition = torch.compile(self.wm_imag.transition)
        if t.compile:
            self.pi.forward = torch.compile(self.pi.forward)
            # Keep TaskMDP heads compiled as one shared tensor-only boundary;
            # this covers collection, normalization, and imagination instead
            # of compiling only reward here.
            self.task.heads.compile_heads(preserve_observation_rng=t.compile_policy_observation)
        else:
            heads = self.task.heads
            if t.compile_value_heads:
                heads.compile_value_heads()
            if t.compile_policy_observation:
                heads.compile_observation(preserve_rng=True)
        # Install after the imagination WM copy; the compiled callable owns
        # this live model's normalizer storage and must not be deep-copied.
        if t.compile_wm_norms:
            self.wm.compile_norm_updates()
        if on_cuda and t.compile_actor_kernel:
            self._prepare_critic = torch.compile(self._prepare_critic, fullgraph=True, dynamic=False)

    @torch.no_grad()
    def ingest_step(
        self,
        transitions: Transitions,
        *,
        env_ids: tuple[int, ...] | None = None,
        on_copied: Callable[[], None] | None = None,
    ) -> torch.Tensor:
        """Consume one collector step: compact valid samples and original lane ids.

        An empty batch records a replay gap and advances real environment time,
        but contributes neither normalization samples nor synthetic transitions.
        """
        if self.wm_side is not None:
            torch.cuda.current_stream(self.dev).wait_stream(self.wm_side)
        row = transitions.to(self.dev)
        ids = None if env_ids is None else torch.tensor(env_ids, dtype=torch.long, device=self.dev)
        slot = self.buffer.ptr
        self.buffer.add(row, env_ids=ids)
        if on_copied is not None:
            if row.reward.numel() > 0:
                # All subsequent reads must use owned replay storage before the
                # collector can overwrite the borrowed transport slot.
                row = Transitions.from_dict(
                    {k: (v[slot] if ids is None else v[slot, ids]) for k, v in self.buffer.data.items()}
                )
            on_copied()
        self.sim_steps += self.buffer.N
        if row.reward.numel() == 0:
            return torch.zeros((), device=self.dev)
        state = self.task.world_state.unpack(row.state)
        ctx = self.task.contexts.policy_context(
            state,
            row.frame,
            row.context,
            row.previous_action,
            row.previous_action,
        )
        obs = self.task.heads.observation(ctx)
        conditioning = self.task.heads.normalize_context(row.context)
        conditioning = self.task.contexts.dynamics_context(state, conditioning)
        code = None
        if self.perception is not None:
            inputs = {k: row.perception[k] for k in self.task.perception.inference_fields}
            with _evaluating(self.perception):
                code = self.perception.encode_step(inputs)
            if self.pi.latent_norm is not None:
                self.pi.latent_norm.update(code)
        self.pi.obs_norm.update(obs)
        self.pi.goal_norm.update(self.task.heads.goal(ctx))
        if env_ids is None:
            self.wm.update_norms(row.state, row.next_state, row.action, conditioning, code)
        else:
            # Rare compact batches do not specialize the normal fixed-N graph.
            WorldModel.update_norms(self.wm, row.state, row.next_state, row.action, conditioning, code)
        return row.reward.sum() / self.buffer.N / self.return_normalizer

    def sync_imag_wm(self) -> None:
        """Wait for the side-stream WM updates, then copy live WM -> wm_imag.

        Called at iteration start by the async loop; the actor (and its CUDA
        graph, which holds wm_imag parameter storage) then imagines with the
        iteration-start world model."""
        if self.wm_imag is self.wm:
            return
        torch.cuda.current_stream(self.dev).wait_stream(self.wm_side)
        with torch.no_grad():
            torch._foreach_copy_(
                list(self.wm_imag.parameters()) + list(self.wm_imag.buffers()),
                [x.detach() for x in list(self.wm.parameters()) + list(self.wm.buffers())],
            )

            if self.imag_encoder is not None:
                buffers = list(self.imag_encoder.parameters()) + list(self.imag_encoder.buffers())
                if buffers:
                    torch._foreach_copy_(
                        buffers, list(self.perception.encoder.parameters()) + list(self.perception.encoder.buffers())
                    )

    # ------------------------------------------------------------------ world model
    def _mirror_windows(self, batch: dict[str, torch.Tensor], count: int) -> dict[str, torch.Tensor]:
        """Replace the first ``count`` windows with their task-mirror image."""
        result = dict(batch)
        for key in ("s", "s1"):
            mirrored = self.mirror.state(batch[key][:count])
            result[key] = torch.cat((mirrored, batch[key][count:]))
        result["a"] = torch.cat((self.mirror.action(batch["a"][:count]), batch["a"][count:]))
        result["xi"] = torch.cat((self.mirror.context(batch["xi"][:count]), batch["xi"][count:]))
        return result

    def _perception_targets(self, batch: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg.trainer.perception
        if self.opt_representation is not None:
            self.opt_representation.zero_grad(set_to_none=True)
        auxiliary = self.perception.backward_representation(
            batch,
            budget=cfg.recon_budget,
            autocast_dtype=self.wm.amp_dtype if cfg.recon_autocast else None,
        )
        if auxiliary is not None and self.opt_representation is not None:
            nn.utils.clip_grad_norm_((p for p in self.perception.parameters() if p.requires_grad), 1.0)
            self.opt_representation.step()
        raw = {k: batch[k][:, 0] for k in self.task.perception.inference_fields}
        # Without an auxiliary objective a trainable online encoder learns through dynamics.
        latent = self.perception.encode_step(raw) if auxiliary is None and self.encoder_trainable else None
        next_raw = {k: batch["next_" + k] for k in self.task.perception.target_fields}
        with _evaluating(self.perception):
            if latent is None:
                latent = self.perception.encode_step(raw)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.target_encoder_fp16 and latent.is_cuda):
                targets = self.perception.encode_targets(next_raw).float()
        self.wm.latent.update_window(latent, targets, batch["mask"])
        return latent, targets

    def wm_update(self) -> torch.Tensor:
        cfg = self.cfg.trainer
        if self.buffer.window_start_count(cfg.wm_window) == 0:
            return torch.zeros((), device=self.dev)
        batch = self.buffer.sample_windows(
            cfg.wm_batch,
            cfg.wm_window,
            initial_perception_only=(
                self.perception is not None
                and not self.perception.needs_window_inputs(budget=cfg.perception.recon_budget)
            ),
        )
        if self.cfg.agent.wm_mirror > 0:
            batch = self._mirror_windows(batch, int(cfg.wm_batch * self.cfg.agent.wm_mirror))
        self.opt_wm.zero_grad(set_to_none=True)
        codes = self._perception_targets(batch) if self.perception is not None else ()
        loss = self.wm_loss(batch["s"][:, 0], batch["a"], batch["xi"], batch["s1"], batch["mask"], *codes)
        loss.backward()
        if codes and codes[0].requires_grad and self.opt_representation is not None:
            nn.utils.clip_grad_norm_((p for p in self.perception.parameters() if p.requires_grad), 1.0)
            self.opt_representation.step()
        nn.utils.clip_grad_norm_(self.wm_parameters, 1.0)
        self.opt_wm.step()
        return loss.detach() / cfg.wm_window

    # ------------------------------------------------------------------ imagination
    def starts(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        cfg = self.cfg.trainer
        return self.buffer.sample_starts(
            cfg.pi_batch,
            self.observation_spec.policy.history_length,
            valid_frames=self._valid_start_frames,
            latest_perception_only=self.perception is not None and self.perception.encoder.history_mode == "latest",
        )

    def observation_history(self, history: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Reconstruct noisy frames, then repeat the actual episode first frame."""
        previous = history["a_prev"].flatten(0, 1)
        ctx = self.task.contexts.policy_context(
            self.task.world_state.unpack(history["s"].flatten(0, 1)),
            history["f"].flatten(),
            history["xi"].flatten(0, 1),
            previous,
            previous,
        )
        obs = self.task.heads.observation(ctx).reshape(*history["f"].shape, self.task.heads.observation_dim)
        index = history["index"][..., None]
        latent = None
        if self.perception is not None:
            encoder = self.imag_encoder if self.imag_encoder is not None else self.perception.encoder
            raw = {k: history[k] for k in self.task.perception.inference_fields}
            with _evaluating(encoder):
                latent = encoder.encode_history(raw)
            if encoder.history_mode == "all" and encoder.framewise_history:
                latent = latent.gather(1, index.expand_as(latent))
        # Gather after noise so repeated padding shares one noisy realization.
        return obs.gather(1, index.expand_as(obs)), latent

    def _apply_lr(self) -> float:
        """Base cosine on every optimizer; the policy additionally carries the
        multiplier/decay/anneal schedule. Returns the effective policy lr."""
        t = self.cfg.trainer
        lr = t.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(self.iteration / t.lr_decay_iters, 1))))
        optimizers = [self.opt_wm, self.opt_v]
        if self.opt_representation is not None:
            optimizers.append(self.opt_representation)
        for opt in optimizers:
            for group in opt.param_groups:
                if isinstance(group["lr"], torch.Tensor):
                    group["lr"].fill_(lr)
                else:
                    group["lr"] = lr
        pi_lr = lr * policy_multiplier(t, self.iteration, self.decay_at)
        for group in self.opt_pi.param_groups:
            group["lr"] = pi_lr
        return pi_lr

    def train_iteration(self) -> tuple[torch.Tensor, tuple[torch.Tensor | float, ...]]:
        """Run one update iteration: lr schedule, WM batches, optional policy update.

        With ``overlap_wm`` and an imagined-WM snapshot, WM updates run on the
        side stream while the actor BPTT runs on the main stream with the
        iteration-start WM. Returns ``(wm_loss, policy_row)``; the policy row
        stays zeroed until ``wm_only_iters`` is reached.
        """
        t = self.cfg.trainer
        self._apply_lr()
        if t.overlap_wm and self.wm_imag is not self.wm:
            self.sync_imag_wm()
            # Finish replay/normalizer writes and the iteration-start
            # snapshot before the side stream mutates the live WM.
            self.wm_side.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(self.wm_side):
                wm_loss = 0.0
                for _ in range(t.wm_batches):
                    wm_loss = self.wm_update()
        else:
            wm_loss = 0.0
            for _ in range(t.wm_batches):
                wm_loss = self.wm_update()
        policy_row = (0.0, 0.0, 0.0, 0.0)
        if self.iteration >= t.wm_only_iters:
            try:
                policy_row = self.policy_update()
            except ReplayNotReady:
                # Collector failures can evict all complete histories while
                # leaving WM targets. Wait for a new episode without stepping
                # actor/critic optimizers or hiding unrelated sampling errors.
                pass
        if self.imag_encoder is not None:
            # Publishing and saving read the live encoder on the calling stream.
            torch.cuda.current_stream(self.dev).wait_stream(self.wm_side)
        self.iteration += 1
        return wm_loss, policy_row

    def policy_update(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg.trainer
        start, history = self.starts()
        initial = start["s"]
        xi, frame, previous = start["xi"], start["f"], start["a_prev"]
        with torch.no_grad():
            obs, latent = self.observation_history(history)
        # Goals depend only on reference frames; query the complete sequence once
        # and share it with both eager and graphed actor execution.
        step_offsets = torch.arange(cfg.horizon + 1, device=frame.device)
        reference_frames = frame[None, :] + step_offsets[:, None]
        goal_sequence = self.task.heads.goal(self.task.contexts.reference_context(reference_frames)).reshape(
            *reference_frames.shape, self.goal_dim
        )
        _requires_grad(self.wm, False)
        _requires_grad(self.critic, False)
        try:
            result = self.actor(initial, xi, frame, previous, obs, goal_sequence, latent)
            loss, critic_features = result.loss, result.critic_features
            r, d, before = result.rewards, result.terminations, result.survival_before
            if isinstance(self.actor, ActorLossGraph):
                # Partial update graph: backward/clip/guard share one capture.
                # Fixed .grad buffers are overwritten, never accumulated.
                norm = self.actor.backward(loss)
            else:
                self.opt_pi.zero_grad(set_to_none=True)
                loss.backward()
                norm = process_actor_gradients(tuple(self.pi.parameters()), self._nonfinite_actor)
            self.opt_pi.step()
            if self.pi_avg is not None:
                with torch.no_grad():
                    live = list(self.pi.parameters()) + list(self.pi.buffers())
                    avg = list(self.pi_avg.module.parameters()) + list(self.pi_avg.module.buffers())
                    torch._foreach_lerp_(avg, [x.detach() for x in live], 1 - self.pi_ema)
                    self.pi_avg.n_averaged.add_(1)
        finally:
            _requires_grad(self.wm, True)
            _requires_grad(self.critic, True)
        features, targets, normalized_features = self._prepare_critic(critic_features.detach(), r, d)
        value_loss = self._critic_fit(features, targets, normalized_features)
        self._last_imag_survival = before[-1].detach().mean()
        return (
            loss.detach(),
            value_loss.detach(),
            (before * r).detach().mean() / self.return_normalizer,
            norm.detach(),
        )

    @torch.no_grad()
    def _prepare_critic(
        self,
        features: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Update statistics once, then build targets and inputs with those statistics."""
        cfg = self.cfg.trainer
        features = features.detach()
        self.critic.norm.update(features)
        values = self.critic(features)
        targets = _lambda_returns(rewards, terminations, values, cfg.gamma, cfg.lam)
        features = features[:-1].flatten(0, 1)
        normalized_features = self.critic.norm(features) if cfg.cache_critic_features else None
        return features, targets, normalized_features

    def _critic_fit(
        self, features: torch.Tensor, targets: torch.Tensor, normalized_features: torch.Tensor | None
    ) -> torch.Tensor:
        cfg = self.cfg.trainer
        if cfg.cuda_graph_critic_step and normalized_features is None:
            with torch.no_grad():
                normalized_features = self.critic.norm(features).detach()
        if cfg.cuda_graph_critic_step:
            if self._critic_fit_graph is None:
                self._critic_fit_graph = CriticFitGraph(
                    self.critic, self.opt_v, normalized_features, targets, cfg.critic_epochs, cfg.critic_minibatches
                )
            return self._critic_fit_graph(normalized_features, targets)
        value_loss = torch.zeros((), device=self.dev)
        for _ in range(cfg.critic_epochs):
            for ids in torch.randperm(len(targets), device=self.dev).tensor_split(cfg.critic_minibatches):
                if not len(ids):
                    continue
                if normalized_features is not None:
                    prediction = run_mlp(self.critic.net, normalized_features[ids], self.critic.amp_dtype).squeeze(-1)
                else:
                    prediction = self.critic(features[ids])
                value_loss = (prediction - targets[ids]).square().mean()
                self.opt_v.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_v.step()
        return value_loss.detach()

    # ------------------------------------------------------------------ checkpoint
    def save(self, wall_time: float) -> tuple[Path, Path | None]:
        """Return the resumable state and optional final EMA policy for the run manifest."""
        # TODO: persist environment training state through a dedicated API and
        # collector snapshot channel. Sampler state currently restarts fresh.
        if self.wm_side is not None:
            # Pending side-stream WM updates must land before the snapshot.
            torch.cuda.current_stream(self.dev).wait_stream(self.wm_side)
        self.output.mkdir(parents=True, exist_ok=True)
        ck = {
            "wm": self.wm.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_wm": self.opt_wm.state_dict(),
            "opt_pi": self.opt_pi.state_dict(),
            "opt_v": self.opt_v.state_dict(),
            "observation_spec": self.observation_spec,
            "root_seed": self.root_seed,
            "goal_frames": self.task.heads.goal_frames,
        }
        if self.perception is not None:
            ck.update(
                perception=self.perception.state_dict(),
                perception_encoder=self.perception.encoder.state_dict(),
                opt_representation=(
                    self.opt_representation.state_dict() if self.opt_representation is not None else None
                ),
                joint_optimizer=self.cfg.trainer.perception.joint_optimizer,
                latent_norm=self.cfg.trainer.perception.latent_norm,
            )
        ck["pi"] = self.pi.state_dict()
        ck["pi_live"] = ck["pi"]
        if self.pi_avg is not None:
            ck["pi_avg"] = self.pi_avg.module.state_dict()
            ck["pi_avg_n_averaged"] = int(self.pi_avg.n_averaged)
        ck.update(
            iteration=self.iteration,
            sim_steps=self.sim_steps,
            wall_time=wall_time,
            policy_decay_at=self.decay_at,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            replay_resume=(
                "re-warm; replay, simulator, collector exploration and environment RNG state are not checkpointed"
            ),
        )
        evaluation = self.task.imagination.evaluation_metadata
        if evaluation:
            # The task's official evaluator reads config fields from 'args'.
            ck["args"] = {
                "hidden": self.cfg.agent.hidden,
                "hist": self.observation_spec.policy.history_length,
                "goal_frames": self.task.heads.goal_frames,
                "pi_ref_skip": self.cfg.agent.pi_ref_skip,
                "amp": self.cfg.trainer.amp,
                "physics_dt": 0.005,
                **evaluation,
            }
        state_path = self.output / "last.pt"
        temp = state_path.with_suffix(".pt.tmp")
        torch.save(ck, temp)
        temp.replace(state_path)

        metadata = {
            k: ck[k] for k in ("iteration", "sim_steps", "wall_time", "observation_spec", "root_seed", "goal_frames")
        }
        if self.perception is not None:
            metadata["perception_encoder"] = ck["perception_encoder"]
        if "args" in ck:
            metadata["args"] = ck["args"]
        snapshot = {**metadata, **{k: ck[k] for k in ("wm", "pi", "pi_live", "critic")}}
        if self.pi_avg is not None:
            snapshot["pi_avg"] = ck["pi_avg"]
            snapshot["pi_avg_n_averaged"] = ck["pi_avg_n_averaged"]
        torch.save(snapshot, self.output / f"policy_{self.iteration:07d}.pt")

        ema_path = None
        trainer = self.cfg.trainer
        if trainer.save_ema_policy and self.pi_avg is not None and self.iteration == trainer.iterations:
            ema_path = self.output / "policy_ema.pt"
            temp = ema_path.with_suffix(".pt.tmp")
            torch.save({**metadata, "pi": ck["pi_avg"], "ema_iterations": [self.iteration]}, temp)
            temp.replace(ema_path)
        return state_path, ema_path

    def load_checkpoint(self, ck: Mapping[str, Any]) -> None:
        """Restore an already-read checkpoint after construction with its root seed."""
        if ck["goal_frames"] != self.task.heads.goal_frames:
            raise ValueError(
                f"Checkpoint goal_frames={ck['goal_frames']} "
                f"does not match task goal_frames={self.task.heads.goal_frames}"
            )
        if ("perception" in ck) != (self.perception is not None):
            raise ValueError("Checkpoint perception model must match the training configuration")
        self.root_seed = ck.get("root_seed", self.root_seed)
        if self.perception is not None:
            pc = self.cfg.trainer.perception
            if ck["joint_optimizer"] != pc.joint_optimizer or ck["latent_norm"] != pc.latent_norm:
                raise ValueError("Checkpoint perception optimizer and latent normalization must match the trainer")
            self.perception.load_state_dict(ck["perception"])
            if self.opt_representation is not None:
                self.opt_representation.load_state_dict(ck["opt_representation"])
        self.wm.load_state_dict(ck["wm"])
        self.critic.load_state_dict(ck["critic"])
        self.opt_wm.load_state_dict(ck["opt_wm"])
        self.opt_pi.load_state_dict(ck["opt_pi"])
        if isinstance(self.actor, ActorLossGraph):
            self.actor.reset()
        # Execution flags/LR storage belong to the destination learner, while
        # moments, counters and mathematical hyperparameters come from the file.
        critic_state = copy.deepcopy(ck["opt_v"])
        captured = self.cfg.trainer.cuda_graph_critic_step
        for group in critic_state["param_groups"]:
            group.update(fused=True if captured else None, capturable=captured, foreach=None)
            lr = group["lr"]
            group["lr"] = torch.as_tensor(lr, device=self.dev).detach().clone().reshape(()) if captured else float(lr)
        self._critic_fit_graph = None
        self.opt_v.load_state_dict(critic_state)
        self.pi.load_state_dict(ck["pi_live"] if "pi_live" in ck else ck["pi"])
        if self.pi_avg is not None and "pi_avg" in ck:
            self.pi_avg.module.load_state_dict(ck["pi_avg"])
            if "pi_avg_n_averaged" in ck:
                self.pi_avg.n_averaged.fill_(ck["pi_avg_n_averaged"])
        self.iteration, self.sim_steps = ck["iteration"], ck["sim_steps"]
        self.decay_at = ck.get("policy_decay_at")
        # RNG is restored before a fresh replay warmup; resume is not
        # trajectory-exact.
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"].cpu() if ck["torch_rng"].is_cuda else ck["torch_rng"])
        if ck.get("cuda_rng") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
